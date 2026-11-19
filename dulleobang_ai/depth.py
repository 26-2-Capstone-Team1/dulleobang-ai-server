"""Stage 2, depth: PromptDA depth at photo resolution from each photo and its LiDAR frame, then refined across
neighbouring views so the depth maps agree.

    python -m dulleobang_ai.depth promptda_depth --capture C --out depth_pdh
    python -m dulleobang_ai.depth depth_refine --capture C --init depth_pdh --out depth_mvs
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


SCENES = Path(ART + '/scenes')
def main_promptda_depth():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--out', default='depth_pda')
    ap.add_argument('--save-w', type=int, default=512)
    ap.add_argument('--shard', default='0/1', help='k/n: only photos i with i %% n == k (one process per GPU)')
    ap.add_argument('--resume', type=int, default=0, help='1: photos already written are skipped (only when re-running the same settings)')
    ap.add_argument('--model', default='depth-anything/prompt-depth-anything-vitl')
    ap.add_argument('--glass-plane', type=int, default=1, help='1: glass / mirror pixels (SAM 3 masks) get the depth of the pane '
                    'itself - a plane fitted (RANSAC) to the frame round each mask region - so the pane sits where it is in 3D; '
                    'their labels go to <out>_glass/ (1 glass, 2 mirror) for the mesh. A region whose rim is not one plane '
                    '(a free-standing shower screen seen against the room) gets no depth')
    ap.add_argument('--hybrid', type=int, default=1, help='1: high-confidence LiDAR away from its depth edges stays LiDAR (it is the '
                    'more accurate on open surfaces); the model only where LiDAR is missing, low-confidence or at an edge')
    ap.add_argument('--engine', default='promptda', choices=('promptda', 'priorda'), help='priorda: Prior Depth Anything completes the depth from the high-confidence LiDAR returns '
                    '(run in its own environment); promptda: PromptDA (default)')
    a = ap.parse_args()
    t0 = time.time()
    bundle = SCENES / f'{a.capture}_960_rgbd' / 'capture'
    src = Path(json.loads((SCENES / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    masks = SCENES / f'{a.capture}_mesh/ws_scene/masks_sam3'
    rows = json.loads((bundle / 'frames.json').read_text())
    out = bundle / a.out; out.mkdir(exist_ok=True)
    outc = bundle / f'{a.out}_conf'; outc.mkdir(exist_ok=True)
    outg = bundle / f'{a.out}_glass'; outg.mkdir(exist_ok=True)
    K960 = np.load(SCENES / f'{a.capture}_960_rgbd/refine/refined_drop.npz')['K']
    dev = 'cuda'
    if a.engine == 'promptda':
        sys.path.insert(0, ART + '/ext/PromptDA')
        from promptda.promptda import PromptDA
        model = PromptDA.from_pretrained(a.model).to(dev).eval()
    else:
        from prior_depth_anything import PriorDepthAnything
        model = PriorDepthAnything(device=dev)
        tmp = SCENES / f'{a.capture}_960_rgbd' / '_priorda_tmp'; tmp.mkdir(exist_ok=True)
    H_, W_ = 756, 1008
    sw, sh = a.save_w, a.save_w * 3 // 4
    stats = []
    sk, sn = (int(x) for x in a.shard.split('/'))
    for i, row in enumerate(rows):
        if i % sn != sk or (a.resume and (out / f'{i:06d}.png').exists() and (outc / f'{i:06d}.png').exists()):
            continue                                     # another GPU's share, or made by an earlier run
        im = cv2.cvtColor(cv2.imread(str(src / 'frames' / f'{i:06d}.jpg')), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (W_, H_), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        d = cv2.imread(str(bundle / row['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        c = cv2.imread(str(bundle / row['confidence']), cv2.IMREAD_UNCHANGED)
        d_in = d.astype(np.float32)                                     # the model is trained on ARKit's whole depth map
        if a.engine == 'promptda':
            with torch.no_grad():
                x = torch.from_numpy(im).permute(2, 0, 1)[None].to(dev)
                p = torch.from_numpy(d_in)[None, None].to(dev)
                y = model.predict(x, p)[0, 0].float().cpu().numpy()
        else:                                                           # its prior: the confident LiDAR returns, as points
            g = np.where((c >= 2) & (d_in > 0.2) & (d_in < 6), d_in, 0); hl, wl = g.shape
            sp = np.zeros((H_, W_), np.float32); ys_, xs_ = np.nonzero(g)
            sp[((ys_ + .5) * H_ / hl).astype(int), ((xs_ + .5) * W_ / wl).astype(int)] = g[ys_, xs_]
            cv2.imwrite(str(tmp / 'in.png'), cv2.cvtColor((im * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(tmp / 'prior.png'), (sp * 1000).astype(np.uint16))
            try:
                with torch.no_grad():
                    y = model.infer_one_sample(image=str(tmp / 'in.png'), prior=str(tmp / 'prior.png'), visualize=False)
                y = (y.squeeze().float().cpu().numpy() if hasattr(y, 'cpu') else np.asarray(y, np.float32)) / 1000
            except ValueError:                                          # too few confident returns (a photo of a mirror,
                y = cv2.resize(d_in, (W_, H_), interpolation=cv2.INTER_LINEAR)   # the floor at 10 cm): LiDAR as it is
        y = cv2.resize(y, (sw, sh), interpolation=cv2.INTER_NEAREST)
        dl = cv2.resize(d_in, (sw, sh), interpolation=cv2.INTER_NEAREST)
        # LiDAR's value interpolated (for the agreement test between its samples)
        dli = cv2.resize(d_in, (sw, sh), interpolation=cv2.INTER_LINEAR)
        has_l = cv2.resize((d_in > 0.2).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        valid_l = has_l & (cv2.resize(c, (sw, sh), interpolation=cv2.INTER_NEAREST) >= 1)       # LiDAR trusted on its own
        near = cv2.dilate(has_l.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        agree = near & (np.abs(y - dli) < 0.03 + 0.02 * dli)                 # the model within 3 cm + 2 % of LiDAR there
        outd = np.where(agree, y, np.where(valid_l, dl, 0)).astype(np.float32)
        if a.engine == 'priorda' and not a.hybrid:
            outd = np.where(near, y, 0).astype(np.float32)
        elif a.hybrid:
            hi = has_l & (cv2.resize(c, (sw, sh), interpolation=cv2.INTER_NEAREST) >= 2)
            mx = cv2.dilate(dli, np.ones((5, 5), np.uint8)); mn = cv2.erode(np.where(dli > 0, dli, 99).astype(np.float32), np.ones((5, 5), np.uint8))
            edge = (mx - mn) > 0.05 + 0.03 * dli                         # a LiDAR depth edge within 2 px: its values mix both sides
            edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            outd = np.where(hi & ~edge, dl, outd).astype(np.float32)
        see = np.zeros((sh, sw), bool)
        for st in ('glass', 'mirror'):
            m = cv2.imread(str(masks / st / f'{i:04d}.png'), 0)
            if m is not None:
                see |= cv2.resize(m, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
        outd[see] = np.where(valid_l, dl, 0)[see]
        lab_img = np.zeros((sh, sw), np.uint8)
        if a.glass_plane:
            s_ = sw / 960.0
            Kd = K960[i].copy(); Kd[0, 0] *= s_; Kd[1, 1] *= s_; Kd[0, 2] = (Kd[0, 2] + .5) * s_ - .5; Kd[1, 2] = (Kd[1, 2] + .5) * s_ - .5
            for code, st in ((1, 'glass'), (2, 'mirror')):
                mm = cv2.imread(str(masks / st / f'{i:04d}.png'), 0)
                if mm is None:
                    continue
                mm = cv2.resize(mm, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
                n_, comp = cv2.connectedComponents(mm.astype(np.uint8))
                for k in range(1, n_):
                    reg = comp == k
                    if reg.sum() < 200:
                        continue
                    ring = (cv2.dilate(reg.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) &\
                        ~(cv2.dilate(reg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (outd > 0.2) & ~see
                    ys, xs = np.nonzero(ring)
                    if len(ys) < 100:
                        continue
                    zz = outd[ys, xs]
                    Pt = np.stack([(xs - Kd[0, 2]) / Kd[0, 0] * zz, (ys - Kd[1, 2]) / Kd[1, 1] * zz, zz], 1)
                    best = (0, None)
                    rng = np.random.default_rng(i * 31 + k)
                    for _ in range(200):
                        q = Pt[rng.choice(len(Pt), 3, replace=False)]
                        nrm = np.cross(q[1] - q[0], q[2] - q[0]); nn = np.linalg.norm(nrm)
                        if nn < 1e-6:
                            continue
                        nrm /= nn; dd = -nrm @ q[0]
                        inl = np.abs(Pt @ nrm + dd) < 0.015
                        if inl.sum() > best[0]:
                            best = (inl.sum(), (nrm, dd, inl))
                    if best[1] is None or best[0] < 0.6 * len(Pt):
                        outd[reg] = 0                                   # no single frame plane: left empty
                        continue
                    nrm, dd, inl = best[1]
                    q = Pt[inl]; cq = q.mean(0); nrm = np.linalg.svd(q - cq, full_matrices=False)[2][2]; dd = -nrm @ cq
                    ry, rx = np.nonzero(reg)
                    rays = np.stack([(rx - Kd[0, 2]) / Kd[0, 0], (ry - Kd[1, 2]) / Kd[1, 1], np.ones(len(rx))], 1)
                    t = -dd / (rays @ nrm)
                    okr = (t > 0.2) & (t < 6)
                    outd[ry[okr], rx[okr]] = t[okr]
                    lab_img[ry[okr], rx[okr]] = code
            cv2.imwrite(str(outg / f'{i:06d}.png'), lab_img)
        stats.append((agree.mean(), (outd > 0).mean(), valid_l.mean()))
        cv2.imwrite(str(out / f'{i:06d}.png'), np.clip(outd * 1000, 0, 65535).astype(np.uint16))
        cv2.imwrite(str(outc / f'{i:06d}.png'), ((outd > 0) * 2).astype(np.uint8))
        if i % 50 == 0:
            s = np.mean(stats, 0)
            print(f'{i}/{len(rows)}  model kept {s[0]:.3f}, depth coverage {s[1]:.3f} (LiDAR alone {s[2]:.3f})  {time.time() - t0:.0f}s', flush=True)
    if not stats:                                         # an empty shard / everything already written
        print('nothing to do'); return
    s = np.mean(stats, 0)
    print(f'{len(rows)} depth maps {sw} x {sh} -> {out}: model kept {s[0]:.3f}, coverage {s[1]:.3f} (LiDAR alone {s[2]:.3f})  {time.time() - t0:.0f}s')


COMMANDS = {'promptda_depth': main_promptda_depth}


def main():
    """python -m dulleobang_ai.depth COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
