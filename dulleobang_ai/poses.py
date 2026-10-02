"""Stage 2, poses: SuperPoint + LightGlue feature tracks and bundle adjustment of the ARKit camera poses.

    python -m dulleobang_ai.poses refine_poses --capture C --out POSES.npz
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time

from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd
import cv2
import numpy as np
import torch

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


SCENES = Path(ART + '/scenes')
def hat(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1), torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)
def so3_exp(w):
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)[..., None]
    K = hat(w / th[..., 0])
    I = torch.eye(3, dtype=w.dtype, device=w.device).expand(K.shape)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K
def pairs_of(c2w, step=10, near=1.5, angle=40, extra=10):
    C, fwd = c2w[:, :3, 3], c2w[:, :3, 2]
    P = set()
    n = len(c2w)
    for i in range(n):
        for j in range(i + 1, min(i + 1 + step, n)):
            P.add((i, j))
        d = np.linalg.norm(C[:i] - C[i], axis=1)
        cosang = fwd[:i] @ fwd[i]
        cand = np.where((d < near) & (cosang > np.cos(np.radians(angle))) & (np.arange(i) < i - step))[0]
        for j in cand[np.argsort(d[cand])][:extra]:
            P.add((int(j), i))
    return sorted(P)
def main_refine_poses():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--width', type=int, default=1600)
    ap.add_argument('--iters', type=int, default=3000)
    ap.add_argument('--dup', default='drop', choices=['drop', 'first'], help='a track that hits a photo twice: drop it, or keep its first observation there')
    ap.add_argument('--distortion', type=int, default=0, help='1: also fit k1, k2 (the texture and eval use a pinhole, so 0)')
    a = ap.parse_args()
    t0 = time.time()
    bundle = SCENES / f'{a.capture}_960_rgbd'
    source = Path(json.loads((bundle / 'scene.json').read_text())['source'])
    rows = json.loads((bundle / 'capture/frames.json').read_text())
    c2w0 = np.load(bundle / 'capture/device_poses.npy')
    K960 = np.load(bundle / 'capture/intrinsics.npy')
    N = len(rows)
    work = bundle / 'refine'
    work.mkdir(exist_ok=True)
    dev = 'cuda'

    # ---- features
    feat_path = work / 'superpoint.npz'
    s = a.width / 1920
    if feat_path.exists():
        z = np.load(feat_path, allow_pickle=True)
        kps, descs = list(z['kps']), list(z['descs'])
    else:
        ext = SuperPoint(max_num_keypoints=2048).eval().to(dev)
        kps, descs = [], []
        for i in range(N):
            im = cv2.imread(str(source / 'frames' / f'{i:06d}.jpg'), cv2.IMREAD_GRAYSCALE)
            im = cv2.resize(im, (a.width, int(1440 * s)), interpolation=cv2.INTER_AREA)
            with torch.no_grad():
                f = ext({'image': torch.from_numpy(im).float()[None, None].to(dev) / 255})
            kps.append(((f['keypoints'][0].cpu().numpy() + 0.5) / s - 0.5).astype(np.float32))   # 1920x1440 pixels
            descs.append(f['descriptors'][0].half().cpu().numpy())
        np.savez(feat_path, kps=np.array(kps, dtype=object), descs=np.array(descs, dtype=object))
    print(f'features {N} photos, median {np.median([len(k) for k in kps]):.0f} points  {time.time() - t0:.0f}s', flush=True)

    # ---- matching
    match_path = work / 'matches.npz'
    pairs = pairs_of(c2w0)
    if match_path.exists():
        z = np.load(match_path, allow_pickle=True)
        M = dict(zip(map(tuple, z['pairs']), z['matches']))
    else:
        lg = LightGlue(features='superpoint').eval().to(dev)
        M = {}
        size = torch.tensor([[1920.0, 1440.0]], device=dev)
        for n_, (i, j) in enumerate(pairs):
            fi = {'keypoints': torch.from_numpy(kps[i])[None].to(dev), 'descriptors': torch.from_numpy(descs[i]).float()[None].to(dev), 'image_size': size}
            fj = {'keypoints': torch.from_numpy(kps[j])[None].to(dev), 'descriptors': torch.from_numpy(descs[j]).float()[None].to(dev), 'image_size': size}
            with torch.no_grad():
                r = rbd(lg({'image0': fi, 'image1': fj}))
            m = r['matches'].cpu().numpy()
            if len(m) >= 30:
                F, inl = cv2.findFundamentalMat(kps[i][m[:, 0]], kps[j][m[:, 1]], cv2.USAC_MAGSAC, 2.0, 0.999, 5000)
                if inl is not None and inl.sum() >= 30:
                    M[(i, j)] = m[inl[:, 0].astype(bool)].astype(np.int32)
            if n_ % 2000 == 0:
                print(f'matched {n_}/{len(pairs)}  kept {len(M)}  {time.time() - t0:.0f}s', flush=True)
        np.savez(match_path, pairs=np.array(list(M.keys())), matches=np.array(list(M.values()), dtype=object))
    print(f'pairs {len(pairs)}  verified {len(M)}  matches {sum(len(m) for m in M.values())}', flush=True)

    # ---- tracks (union-find over (photo, keypoint))
    offs = np.cumsum([0] + [len(k) for k in kps])
    parent = np.arange(offs[-1])

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (i, j), m in M.items():
        for p, q in zip(offs[i] + m[:, 0], offs[j] + m[:, 1]):
            rp, rq = find(p), find(q)
            if rp != rq:
                parent[rq] = rp
    roots = np.array([find(x) for x in range(offs[-1])])
    img_of = np.repeat(np.arange(N), [len(k) for k in kps])
    uv_all = np.concatenate(kps)
    _, tid, cnt = np.unique(roots, return_inverse=True, return_counts=True)
    keep = cnt[tid] >= 2
    tid, img, uv = tid[keep], img_of[keep], uv_all[keep]
    key = tid.astype(np.int64) * N + img
    if a.dup == 'drop':                                       # a track that hits one photo twice is ambiguous: drop it
        u_, c_ = np.unique(key, return_counts=True)
        bad = np.zeros(tid.max() + 1, bool)
        bad[u_[c_ > 1] // N] = True
        keep = ~bad[tid]
    else:                                                     # keep its first observation in that photo
        _, firstk = np.unique(key, return_index=True)
        keep = np.zeros(len(tid), bool)
        keep[firstk] = True
    tid, img, uv = tid[keep], img[keep], uv[keep]
    cnt = np.bincount(tid)
    keep = cnt[tid] >= 2
    tid, img, uv = tid[keep], img[keep], uv[keep]
    _, tid = np.unique(tid, return_inverse=True)
    T = tid.max() + 1
    order = np.lexsort((img, tid))
    tid, img, uv = tid[order], img[order], uv[order]
    first = np.r_[0, np.where(np.diff(tid))[0] + 1]
    print(f'tracks {T}  observations {len(tid)}  length p50 {np.median(np.bincount(tid)):.0f}', flush=True)

    # ---- anchor depth from LiDAR (256x192, confidence >= 1)
    a_img, a_uv = img[first], uv[first]
    d0 = np.full(T, np.nan)
    for i in np.unique(a_img):
        sel = np.where(a_img == i)[0]
        dep = cv2.imread(str(bundle / 'capture' / rows[i]['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        con = cv2.imread(str(bundle / 'capture' / rows[i]['confidence']), cv2.IMREAD_UNCHANGED)
        dep[con < 1] = 0
        x = np.clip(((a_uv[sel, 0] + 0.5) / 1920 * dep.shape[1]).astype(int), 0, dep.shape[1] - 1)
        y = np.clip(((a_uv[sel, 1] + 0.5) / 1440 * dep.shape[0]).astype(int), 0, dep.shape[0] - 1)
        d0[sel] = np.where(dep[y, x] > 0.1, dep[y, x], np.nan)
    has_d = np.isfinite(d0)
    print(f'tracks with LiDAR depth at the anchor {has_d.mean():.3f}', flush=True)

    # ---- BA
    Tt = lambda x, dt=torch.float64: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
    R0, C0 = Tt(c2w0[:, :3, :3]), Tt(c2w0[:, :3, 3])
    Kf = K960 * 2
    Kf[:, 0, 2], Kf[:, 1, 2] = (K960[:, 0, 2] + 0.5) * 2 - 0.5, (K960[:, 1, 2] + 0.5) * 2 - 0.5
    p = dict(w=torch.zeros(N, 3), C=torch.from_numpy(c2w0[:, :3, 3]).clone(),
             f=torch.tensor([np.median(Kf[:, 0, 0]), np.median(Kf[:, 1, 1])]),
             c=torch.tensor([np.median(Kf[:, 0, 2]), np.median(Kf[:, 1, 2])]), k=torch.zeros(2),
             rho=torch.from_numpy(1 / np.where(has_d, d0, np.nanmedian(d0))))
    p = {k: v.to(dev, torch.float64).requires_grad_(True) for k, v in p.items()}
    o = np.ones(len(tid), bool)
    o[first] = False
    o_t, o_i, o_uv = Tt(tid[o], torch.long), Tt(img[o], torch.long), Tt(uv[o])
    a_i, a_uvt = Tt(a_img, torch.long), Tt(a_uv)
    d0t, hd = Tt(np.nan_to_num(d0)), Tt(has_d, torch.bool)
    w_ok = torch.ones(len(o_t), dtype=torch.float64, device=dev)
    hub = lambda r, d: torch.where(r.abs() < d, 0.5 * r ** 2, d * (r.abs() - 0.5 * d))

    def bearing(u):
        x = (u[:, 0] - p['c'][0]) / p['f'][0]
        y = (u[:, 1] - p['c'][1]) / p['f'][1]
        for _ in range(4):
            r2 = x * x + y * y
            g = 1 + p['k'][0] * r2 + p['k'][1] * r2 * r2
            x, y = (u[:, 0] - p['c'][0]) / p['f'][0] / g, (u[:, 1] - p['c'][1]) / p['f'][1] / g
        return torch.stack([x, y, torch.ones_like(x)], 1)

    sig = 1.0

    def energy(rec=False):
        R = R0 @ so3_exp(p['w'])
        X = p['C'][a_i] + torch.einsum('nij,nj->ni', R[a_i], bearing(a_uvt)) / p['rho'][:, None].clamp_min(1e-4)
        Xc = torch.einsum('nji,nj->ni', R[o_i], X[o_t] - p['C'][o_i])
        z = Xc[:, 2]
        x, y = Xc[:, 0] / z.clamp_min(1e-4), Xc[:, 1] / z.clamp_min(1e-4)
        r2 = x * x + y * y
        g = 1 + p['k'][0] * r2 + p['k'][1] * r2 * r2
        u = torch.stack([p['f'][0] * x * g + p['c'][0], p['f'][1] * y * g + p['c'][1]], 1)
        e = (u - o_uv).norm(dim=1)
        valid = (z > 0.05) & (w_ok > 0)
        E_corr = (0.5 * torch.log1p((e / sig) ** 2) * valid).sum()
        E_pose = (hub(p['w'] / np.radians(0.5), 3.0).sum() + hub((p['C'] - C0) / 0.03, 3.0).sum())
        dz = (1 / p['rho'].clamp_min(1e-4) - d0t)[hd] / 0.03
        E_depth = hub(dz, 3.0).sum() * 0.2
        if rec:
            return e.detach(), valid.detach(), z.detach()
        return E_corr + E_pose + E_depth

    opt = torch.optim.Adam([dict(params=[p['w'], p['C']], lr=2e-4), dict(params=[p['rho']], lr=1e-3),
                            dict(params=[p['f'], p['c']], lr=0.05), dict(params=[p['k']], lr=1e-4 if a.distortion else 0.0)])
    hist = []
    for it in range(a.iters + 1):
        if it % 250 == 0:
            with torch.no_grad():
                e, valid, z = energy(True)
                ev = e[valid]
                sig = max(float(ev.median()) / 1.1774, 0.3)
                if it >= 500:
                    w_ok[(e > 8 * sig) | (z <= 0.05)] = 0
                st = dict(it=it, px_med=float(ev.median()), px_p90=float(ev.quantile(0.9)), inliers=float((w_ok > 0).double().mean()),
                          f=[round(float(x), 2) for x in p['f']], c=[round(float(x), 2) for x in p['c']],
                          k=[float(x) for x in p['k']], rot_deg_p50=float(np.degrees(p['w'].norm(dim=1).median().item())),
                          move_cm_p50=float((p['C'] - C0).norm(dim=1).median() * 100), sec=round(time.time() - t0))
                hist.append(st)
                print(json.dumps(st), flush=True)
        if it == a.iters:
            break
        opt.zero_grad()
        energy().backward()
        opt.step()

    with torch.no_grad():
        R = (R0 @ so3_exp(p['w'])).cpu().numpy()
        c2w = c2w0.copy()
        c2w[:, :3, :3], c2w[:, :3, 3] = R, p['C'].cpu().numpy()
        f, c = p['f'].cpu().numpy(), p['c'].cpu().numpy()
    K = np.tile(np.eye(3), (N, 1, 1))
    K[:, 0, 0], K[:, 1, 1] = f / 2
    K[:, 0, 2], K[:, 1, 2] = (c[0] + 0.5) / 2 - 0.5, (c[1] + 0.5) / 2 - 0.5
    out = Path(a.out) if a.out else work / 'refined.npz'
    np.savez(out, c2w=c2w, K=K, k=p['k'].detach().cpu().numpy(), hist=json.dumps(hist))
    print(f'wrote {out}  {time.time() - t0:.0f}s')


COMMANDS = {'refine_poses': main_refine_poses}


def main():
    """python -m dulleobang_ai.poses COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
