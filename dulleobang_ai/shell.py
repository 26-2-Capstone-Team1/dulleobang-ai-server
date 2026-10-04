"""Stage 3, geometry: the room shell. TSDF fusion of the refined depth, hole filling, floating parts, wall fixtures,
planar snapping, furniture taken out of the shell, long edges split, crumbs removed, openings and furniture boxes cleared.

    python -m dulleobang_ai.shell COMMAND [args]
"""
from pathlib import Path
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


SCENES = Path(ART + '/scenes')
def load_depths(capture, confidence=1, see_through=('mirror', 'glass'), depth_dir=''):
    bundle = SCENES / f'{capture}_960_rgbd' / 'capture'
    rows = json.loads((bundle / 'frames.json').read_text())
    masks = SCENES / f'{capture}_mesh/ws_scene/masks_sam3'
    D = []
    for i, row in enumerate(rows):
        if depth_dir and (bundle / f'{depth_dir}_glass').exists():
            see_through = ()                                        # the panes already carry their own plane's depth
        dp, cp = (bundle / depth_dir / f'{i:06d}.png', bundle / f'{depth_dir}_conf' / f'{i:06d}.png') if depth_dir\
            else (bundle / row['depth'], bundle / row['confidence'])
        d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        cf = cv2.imread(str(cp), cv2.IMREAD_UNCHANGED)
        d[(cf < confidence) | (d < 0.2) | (d > 6)] = 0
        for st in see_through:
            m = cv2.imread(str(masks / st / f'{i:04d}.png'), 0)
            if m is not None:
                d[cv2.resize(m, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST) > 127] = 0
        D.append(d)
    return np.stack(D)
def consistency(D, c2w, K960, views=0, radius=99.0, min_support=0, min_violations=2, dev='cuda'):
    n, h, w = D.shape
    s = w / 960.0
    Dt = torch.from_numpy(D).to(dev)
    C = torch.from_numpy(c2w).to(dev).float()
    K = torch.from_numpy(np.asarray(K960)).to(dev).float()
    W2C = torch.linalg.inv(C)
    yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing='ij')
    cen, fwd = C[:, :3, 3], C[:, :3, 2]
    keep = torch.zeros_like(Dt, dtype=torch.bool)
    sup_all = torch.zeros_like(Dt)
    for i in range(n):
        d = Dt[i]
        ok = d > 0
        x = ((xx + 0.5) / s - 0.5 - K[i, 0, 2]) / K[i, 0, 0] * d
        y = ((yy + 0.5) / s - 0.5 - K[i, 1, 2]) / K[i, 1, 1] * d
        P = torch.stack([x, y, d], -1)[ok] @ C[i, :3, :3].T + C[i, :3, 3]           # world points of frame i
        dist = (cen - cen[i]).norm(dim=1)
        cosang = fwd @ fwd[i]
        cand = torch.nonzero((dist < radius) & (cosang > 0.34) & (torch.arange(n, device=dev) != i)).squeeze(1)
        if views and len(cand) > views:                                                         # spread over time, not only
            cand = cand[torch.linspace(0, len(cand) - 1, views, device=dev).long()]  # the next few frames
        sup = torch.zeros(len(P), device=dev)
        vio = torch.zeros(len(P), device=dev)
        for j in cand.tolist():
            X = P @ W2C[j, :3, :3].T + W2C[j, :3, 3]
            z = X[:, 2]
            u = ((K[j, 0, 0] * X[:, 0] / z + K[j, 0, 2] + 0.5) * s - 0.5).round().long()
            v = ((K[j, 1, 1] * X[:, 1] / z + K[j, 1, 2] + 0.5) * s - 0.5).round().long()
            inb = (z > 0.2) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            dj = torch.zeros_like(z)
            dj[inb] = Dt[j][v[inb], u[inb]]
            seen = inb & (dj > 0)
            tol = 0.03 + 0.02 * dj
            sup += (seen & ((z - dj).abs() < tol)).float()
            vio += (seen & (dj > z + tol)).float()
        k = (sup >= min_support) & ~((vio >= min_violations) & (vio > sup))
        km = torch.zeros_like(ok)
        km[ok] = k
        keep[i] = km
        sm = torch.zeros_like(d)
        sm[ok] = sup
        sup_all[i] = sm
    return keep.cpu().numpy(), sup_all.cpu().numpy()
def main_depth_consistency():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--poses', default=None)
    a = ap.parse_args()
    z = np.load(a.poses or SCENES / f'{a.capture}_960_rgbd/refine/refined_drop.npz')
    D = load_depths(a.capture)
    keep, _ = consistency(D, z['c2w'], z['K'])
    valid = D > 0
    print(f'{keep.sum():,} of {valid.sum():,} LiDAR returns consistent across views ({keep.sum() / valid.sum():.3f})')


COMMANDS = {'depth_consistency': main_depth_consistency}


def main():
    """python -m dulleobang_ai.shell COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
