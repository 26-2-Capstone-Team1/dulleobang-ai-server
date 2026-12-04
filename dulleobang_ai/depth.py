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
import torch.nn.functional as F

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


SCENES = Path(ART + '/scenes')
RW, RH = 320, 240
def neighbours(c2w, n=24, bmin=0.05, bmax=1.5, amax=40.0):
    C = c2w[:, :3, 3]
    Z = c2w[:, :3, 2]
    out = []
    for r in range(len(c2w)):
        b = np.linalg.norm(C - C[r], axis=1)
        ang = np.degrees(np.arccos(np.clip(Z @ Z[r], -1, 1)))
        ok = (b > bmin) & (b < bmax) & (ang < amax) & (np.abs(np.arange(len(c2w)) - r) > 2)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            out.append([])
            continue
        score = np.minimum(b[idx], 0.5) / (1 + ang[idx] / 10)           # enough baseline, similar view
        pick = []
        for j in idx[np.argsort(-score)]:                               # spread: not all from one side
            if all(np.linalg.norm(C[j] - C[p]) > 0.05 for p in pick):
                pick.append(int(j))
            if len(pick) == n:
                break
        out.append(pick)
    return out
def zncc(a, b, k=5):
    pad = k // 2
    mu_a, mu_b = F.avg_pool2d(a, k, 1, pad), F.avg_pool2d(b, k, 1, pad)
    va = F.avg_pool2d(a * a, k, 1, pad) - mu_a ** 2
    vb = F.avg_pool2d(b * b, k, 1, pad) - mu_b ** 2
    cov = F.avg_pool2d(a * b, k, 1, pad) - mu_a * mu_b
    return cov / torch.sqrt(va.clamp_min(1e-5) * vb.clamp_min(1e-5))
def main_depth_refine():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--init', default='depth_pdh'); ap.add_argument('--out', default='depth_mvs')
    ap.add_argument('--iters', type=int, default=40); ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--shard', default='0/1', help='k/n: only photos r with r %% n == k (one process per GPU)')
    ap.add_argument('--ba', type=int, default=1, help='1: each photo\'s depth bias (scale, offset) from the BA\'s two-view points first (depth_ba.photo_affine)')
    ap.add_argument('--fine', default='640x480', help='second, finer level of the refinement ("" for one level)')
    ap.add_argument('--w-prior', type=float, default=0.5); ap.add_argument('--w-smooth', type=float, default=0.05)
    a = ap.parse_args()
    t0 = time.time()
    B = SCENES / f'{a.capture}_960_rgbd'
    cap = B / 'capture'
    z = np.load(B / 'refine' / 'refined_drop.npz')
    c2w, K = z['c2w'], z['K']
    rows = json.loads((cap / 'frames.json').read_text())
    out = cap / a.out
    oc = cap / (a.out + '_conf')
    out.mkdir(exist_ok=True); oc.mkdir(exist_ok=True)
    nb = neighbours(c2w)
    dev = 'cuda'
    sx = RW / 960.0
    Ks = torch.tensor(np.stack(K) * np.array([[sx, 1, sx], [1, sx, sx], [1, 1, 1]]), dtype=torch.float32, device=dev)
    Ks[:, 0, 1] = 0; Ks[:, 1, 0] = 0
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)
    c2wt = torch.tensor(c2w, dtype=torch.float32, device=dev)
    ys, xs = torch.meshgrid(torch.arange(RH, device=dev, dtype=torch.float32), torch.arange(RW, device=dev, dtype=torch.float32), indexing='ij')
    stats = []
    sk, sn = (int(x) for x in a.shard.split('/'))
    if a.ba:                                          # ① the BA's missing term, folded in: one scale and offset per photo
        cache_ba = cap / f'{a.init}_ba.npz'           # computed once (shard 0), the other shards read it
        if not cache_ba.exists():
            if sk == 0:
                from .common import photo_affine
                BA_a, BA_b = photo_affine(a.capture, a.init)[:2]
                np.savez(cache_ba, a=BA_a, b=BA_b)
            else:
                while not cache_ba.exists():
                    time.sleep(10)
                time.sleep(2)
        z_ = np.load(cache_ba); BA_a, BA_b = z_['a'], z_['b']
    else:
        BA_a, BA_b = np.ones(len(c2w)), np.zeros(len(c2w))
    levels = [(RW, RH)] + ([tuple(int(x) for x in a.fine.split('x'))] if a.fine else [])
    lv_ctx = {}

    def ctx(W, H):                                    # per level: intrinsics at that size and the pixel grid
        if (W, H) not in lv_ctx:
            sx_ = W / 960.0
            Kl = torch.tensor(np.stack(K) * np.array([[sx_, 1, sx_], [1, sx_, sx_], [1, 1, 1]]), dtype=torch.float32, device=dev)
            Kl[:, 0, 1] = 0; Kl[:, 1, 0] = 0
            yy_, xx_ = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
            lv_ctx[(W, H)] = (Kl, xx_, yy_)
        return lv_ctx[(W, H)]
    gcache = {}

    def gray_at(k, W, H):
        if (k, W) not in gcache:
            im = cv2.imread(str(cap / rows[k]['rgb']), cv2.IMREAD_GRAYSCALE)
            gcache[(k, W)] = torch.tensor(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), dtype=torch.float32, device=dev)[None, None] / 255
            if len(gcache) > 96:
                gcache.pop(next(iter(gcache)))
        return gcache[(k, W)]
    for r in range(0, len(c2w), a.every):
        if r % sn != sk:
            continue
        name = Path(rows[r]['rgb']).stem
        dp = cap / a.init / f'{name}.png'
        if not dp.exists():                              # no PromptDA depth: LiDAR's, low confidence (the TSDF reads every frame)
            lid0 = cv2.imread(str(cap / rows[r]['depth']), cv2.IMREAD_UNCHANGED)
            if lid0 is not None:
                lid0 = cv2.resize(lid0, (512, 384), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(str(out / f'{name}.png'), lid0); cv2.imwrite(str(oc / f'{name}.png'), (lid0 > 0).astype(np.uint8))
            continue
        d_full = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        d_full = np.where(d_full > 0, BA_a[r] * d_full + BA_b[r], 0).astype(np.float32)
        d0 = torch.tensor(cv2.resize(d_full, (RW, RH), interpolation=cv2.INTER_NEAREST), device=dev)
        valid = d0 > 0.1
        if valid.float().mean() < 0.2:                   # too little depth to refine: as it is, low confidence
            cv2.imwrite(str(out / f'{name}.png'), np.clip(d_full * 1000, 0, 65535).astype(np.uint16))
            cv2.imwrite(str(oc / f'{name}.png'), (d_full > 0).astype(np.uint8))
            continue
        Kr = Ks[r]
        ray = torch.stack([(xs - Kr[0, 2]) / Kr[0, 0], (ys - Kr[1, 2]) / Kr[1, 1], torch.ones_like(xs)], -1)
        # the neighbours that actually see this photo's points (its own depth projected), with enough baseline
        with torch.no_grad():
            sel = valid.flatten().nonzero()[:, 0]
            sel = sel[torch.randperm(len(sel), device=dev)[:256]]
            Pw = (ray.reshape(-1, 3)[sel] * d0.flatten()[sel][:, None]) @ c2wt[r][:3, :3].T + c2wt[r][:3, 3]
            scored = []
            for j in nb[r]:
                Q = Pw @ w2c[j][:3, :3].T + w2c[j][:3, 3]
                zq = Q[:, 2].clamp_min(1e-3)
                u = Ks[j][0, 0] * Q[:, 0] / zq + Ks[j][0, 2]; v = Ks[j][1, 1] * Q[:, 1] / zq + Ks[j][1, 2]
                ov = float(((u > 8) & (u < RW - 8) & (v > 8) & (v < RH - 8) & (Q[:, 2] > 0.1)).float().mean())
                b = float(torch.linalg.norm(c2wt[j][:3, 3] - c2wt[r][:3, 3]))
                if ov > 0.6:
                    scored.append((ov * min(b / float(d0[valid].median()), 0.15), j))
        if len(scored) < 2:                              # no neighbour sees it: PromptDA's depth, low confidence
            cv2.imwrite(str(out / f'{name}.png'), np.clip(d_full * 1000, 0, 65535).astype(np.uint16))
            cv2.imwrite(str(oc / f'{name}.png'), (d_full > 0).astype(np.uint8))
            stats.append(dict(frame=r, cost_before=None, cost_after=None, lidar_err_before=None, lidar_err_after=None, trusted=0.0, unrefined=True))
            continue
        src_ids = [j for _, j in sorted(scored, reverse=True)[:4]]
        x_prev = None
        for li, (LW, LH) in enumerate(levels):
            Kl, xl, yl = ctx(LW, LH)
            dl0 = torch.tensor(cv2.resize(d_full, (LW, LH), interpolation=cv2.INTER_NEAREST), device=dev)
            vl = dl0 > 0.1
            Il = gray_at(r, LW, LH)
            gxl = (Il[..., :, 1:] - Il[..., :, :-1]).abs(); gyl = (Il[..., 1:, :] - Il[..., :-1, :]).abs()
            rayl = torch.stack([(xl - Kl[r][0, 2]) / Kl[r][0, 0], (yl - Kl[r][1, 2]) / Kl[r][1, 1], torch.ones_like(xl)], -1)
            srcl = [(j, gray_at(j, LW, LH)) for j in src_ids]
            xl0 = torch.log(dl0.clamp_min(0.1)).detach()
            xinit = xl0.clone() if x_prev is None else torch.where(vl, F.interpolate(x_prev[None, None], size=(LH, LW), mode='bilinear', align_corners=False)[0, 0], xl0)
            x = xinit.clone().requires_grad_(True)

            def cost_of(d):
                Pw = (rayl * d[..., None]) @ c2wt[r][:3, :3].T + c2wt[r][:3, 3]
                cs = []
                for j, J in srcl:
                    Q = Pw @ w2c[j][:3, :3].T + w2c[j][:3, 3]
                    zq = Q[..., 2].clamp_min(1e-3)
                    u = Kl[j][0, 0] * Q[..., 0] / zq + Kl[j][0, 2]; v = Kl[j][1, 1] * Q[..., 1] / zq + Kl[j][1, 2]
                    grid = torch.stack([(u + 0.5) / LW * 2 - 1, (v + 0.5) / LH * 2 - 1], -1)[None]
                    Jw = F.grid_sample(J, grid, mode='bilinear', padding_mode='border', align_corners=False)
                    c = 1 - zncc(Il, Jw, k=5 if li == 0 else 9)[0, 0]          # the same patch on the wall at both levels
                    inside = (u > 2) & (u < LW - 3) & (v > 2) & (v < LH - 3) & (Q[..., 2] > 0.1)
                    cs.append(torch.where(inside, c, torch.full_like(c, 2.0)))
                C = torch.stack(cs)
                return torch.topk(C, k=min(2, len(cs)), dim=0, largest=False).values.mean(0)
            if li == 0:
                with torch.no_grad():
                    c_before = cost_of(torch.exp(x)); valid = vl
            opt = torch.optim.Adam([x], lr=0.01 if li == 0 else 0.005)
            for _ in range(a.iters if li == 0 else max(10, a.iters // 2)):
                opt.zero_grad()
                d = torch.exp(x)
                c = cost_of(d)
                r_ = (x - xl0)
                prior = torch.where(r_.abs() < 0.03, 0.5 * r_ ** 2 / 0.03, r_.abs() - 0.015)          # Huber, 3 % in log depth
                tvx = (x[:, 1:] - x[:, :-1]).abs() * torch.exp(-gxl[0, 0] / 0.05) * (vl[:, 1:] & vl[:, :-1])
                tvy = (x[1:, :] - x[:-1, :]).abs() * torch.exp(-gyl[0, 0] / 0.05) * (vl[1:, :] & vl[:-1, :])
                loss = (c * vl).mean() + a.w_prior * (prior * vl).mean() + a.w_smooth * (tvx.mean() + tvy.mean())
                loss.backward()
                opt.step()
            x_prev = x.detach()
        with torch.no_grad():
            d = torch.exp(x_prev)
            c_after = cost_of(d)
            ratio = torch.where(vl, d / dl0.clamp_min(0.1), torch.ones_like(d))
            ratio = F.avg_pool2d(ratio[None, None], 5, 1, 2, count_include_pad=False)[0, 0]   # smooth; the border not pulled to 0
            if li > 0:
                with torch.no_grad():
                    c_b = c_before
                c_before = F.interpolate(c_b[None, None], size=c_after.shape, mode='bilinear', align_corners=False)[0, 0]
                valid = vl
        H0, W0 = d_full.shape
        ratio_full = cv2.resize(ratio.cpu().numpy(), (W0, H0), interpolation=cv2.INTER_LINEAR)
        d_new = np.where(d_full > 0, d_full * ratio_full, 0)
        cost_full = cv2.resize(c_after.cpu().numpy(), (W0, H0), interpolation=cv2.INTER_LINEAR)
        conf = np.clip(1 - cost_full / 0.6, 0, 1)
        # LiDAR where it has a confident return
        lid = cv2.imread(str(cap / rows[r]['depth']), cv2.IMREAD_UNCHANGED)
        lerr = (None, None)
        if lid is not None:
            lid = lid.astype(np.float32) / 1000
            lc = cv2.imread(str(cap / rows[r].get('confidence', 'confidence/' + Path(rows[r]['depth']).name)), cv2.IMREAD_UNCHANGED)
            if lc is not None:
                lid[lc < 2] = 0
            L = cv2.resize(lid, (W0, H0), interpolation=cv2.INTER_NEAREST)
            has = (L > 0.2) & (d_full > 0)
            if has.sum() > 100:
                tol = 0.03 + 0.02 * L
                agree = np.abs(d_new - L) < tol
                conf = np.where(has, conf * agree, conf * 0.7)
                lerr = (float(np.median(np.abs(d_full - L)[has])), float(np.median(np.abs(d_new - L)[has])))
        lab = np.where(d_new > 0, np.where(conf >= 0.5, 2, np.where(conf >= 0.25, 1, 0)), 0).astype(np.uint8)
        cv2.imwrite(str(out / f'{name}.png'), np.clip(d_new * 1000, 0, 65535).astype(np.uint16))
        cv2.imwrite(str(oc / f'{name}.png'), lab)
        stats.append(dict(frame=r, cost_before=round(float(c_before[valid].median()), 4), cost_after=round(float(c_after[valid].median()), 4),
                          lidar_err_before=lerr[0], lidar_err_after=lerr[1], trusted=round(float((lab == 2).mean()), 3)))
        if len(stats) % 200 == 0:
            s = [q for q in stats[-200:] if not q.get('unrefined')] or [dict(cost_before=np.nan, cost_after=np.nan, lidar_err_before=None, lidar_err_after=None, trusted=0.0)]
            print(f'{r}/{len(c2w)}: cost {np.mean([q["cost_before"] for q in s]):.3f} -> {np.mean([q["cost_after"] for q in s]):.3f}, '
                  f'LiDAR err {np.nanmean([q["lidar_err_before"] or np.nan for q in s]) * 100:.1f} -> '
                  f'{np.nanmean([q["lidar_err_after"] or np.nan for q in s]) * 100:.1f} cm, trusted {np.mean([q["trusted"] for q in s]):.2f}  '
                  f'{time.time() - t0:.0f}s', flush=True)
    (cap / f'{a.out}{"" if sn == 1 else f"_{sk}of{sn}"}.json').write_text(json.dumps(stats))
    print(f'{len(stats)} photos refined -> {out}  {time.time() - t0:.0f}s')


COMMANDS = {'promptda_depth': main_promptda_depth, 'depth_refine': main_depth_refine}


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
