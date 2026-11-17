"""Stage 3, geometry: the room shell. TSDF fusion of the refined depth, hole filling, floating parts, wall fixtures,
planar snapping, furniture taken out of the shell, long edges split, crumbs removed, openings and furniture boxes cleared.

    python -m dulleobang_ai.shell COMMAND [args]
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import os
import sys
import time

from scipy import ndimage
import cv2
import numpy as np
import nvdiffrast.torch as dr
import open3d as o3d
import open3d.core as o3c
import torch
import trimesh

from .common import floor_plane, planes, clip_matrix, load_mesh
from .util import write_glb, read_glb, split_long, boxes, write_glb_multi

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


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
def main_tsdf_gpu():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--poses', required=True)
    ap.add_argument('--voxel', type=float, default=0.01)
    ap.add_argument('--trunc', type=float, default=5.0, help='truncation in voxels')
    ap.add_argument('--confidence', type=int, default=1)
    ap.add_argument('--drop', default='clutter', help='SAM 3 mask set to leave out: clutter, occluders or none')
    ap.add_argument('--smallest', type=int, default=2000, help='connected pieces with fewer triangles are dropped')
    ap.add_argument('--median', type=int, default=0, help='median filter size on each LiDAR depth map before fusion (0 = off)')
    ap.add_argument('--edge', type=int, default=1, help='1: drop LiDAR pixels on depth edges (flying pixels)')
    ap.add_argument('--min-weight', type=float, default=3.0, help='observations a voxel needs to make surface')
    ap.add_argument('--taubin', type=int, default=5, help='Taubin smoothing iterations (no shrinking; 0 = off)')
    ap.add_argument('--keep-above', type=float, default=0.0,
                    help='masked pixels higher than this above the floor (m) are kept: a projector or lamp on the ceiling is '
                         'part of the room, not furniture to take out (0 = off)')
    ap.add_argument('--glass', type=int, default=0, help='1: RoomPlan windows are glass: a LiDAR ray that crosses one is cut at '
                    'its plane (and a ray that returned nothing through it gets the plane), so the pane is a flat surface '
                    'where the glass is, not the corridor seen through it; 2: only frosted panes, those where LiDAR '
                    'itself returns from the glass often (--frosted share of the rays crossing it); clear glass keeps the '
                    'room behind it, which the photos show with its own parallax')
    ap.add_argument('--recess', type=float, default=0.6, help='windows set up to this far back in the wall are found from the '
                    'LiDAR returns behind the wall face and cut at their glass, so the niche (reveals, sill) stays; 0: off')
    ap.add_argument('--frosted', type=float, default=0.1)
    ap.add_argument('--consistency', type=int, default=0, help='1: drop LiDAR returns other views saw through '
                    '(depth_consistency.py: multi-view free space, before fusion)')
    ap.add_argument('--depth-dir', default='', help='depth maps under the bundle (e.g. depth_pda: promptda_depth.py) instead of '
                    'the raw LiDAR; their confidence from <dir>_conf')
    ap.add_argument('--session', default='', help='merged capture: only this session\'s frames (poses.json session path)')
    ap.add_argument('--skip', default='', help='JSON with a "bad" list of frame indices left out (frame_consistency: photos whose depth '
                    'disagrees with the room)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    t0 = time.time()
    bundle = SCENES / f'{a.capture}_960_rgbd' / 'capture'
    rows = json.loads((bundle / 'frames.json').read_text())
    z = np.load(a.poses)
    c2w, K960 = z['c2w'], z['K']
    masks = SCENES / f'{a.capture}_mesh/ws_scene/masks_sam3' / a.drop if a.drop != 'none' else None
    dev = o3c.Device('CUDA:0')
    floor = 0.0
    if a.keep_above > 0:
        from .bake import lidar_floor
        floor = lidar_floor(SCENES / f'{a.capture}_960_rgbd', c2w, K960)
        print(f'floor {floor:+.3f} m; masks kept above {floor + a.keep_above:+.3f} m')
    panes = []
    if a.glass:
        src = Path(json.loads((SCENES / f'{a.capture}_960_rgbd' / 'scene.json').read_text())['source'])
        A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]                  # ARKit -> bundle
        for o in json.loads((src / 'roomplan.json').read_text()).get('windows', []):
            M = np.array(o['transform']).reshape(4, 4).T
            panes.append((np.linalg.inv(A @ M), np.array(o['dimensions'][:2]) / 2))
        if a.recess and panes:                       # windows set into the wall: RoomPlan puts the pane on the wall face,
            # but the glass sits back in a niche (reveals, a sill); the LiDAR returns behind the wall face show where
            zs = [[] for _ in panes]
            for i in range(0, len(rows), 10):
                d = cv2.imread(str(bundle / rows[i]['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
                s_ = d.shape[1] / 960.0
                yy, xx = np.nonzero(d > 0)
                dd = d[yy, xx]
                P = np.stack([((xx + 0.5) / s_ - 0.5 - K960[i][0, 2]) / K960[i][0, 0] * dd,
                              ((yy + 0.5) / s_ - 0.5 - K960[i][1, 2]) / K960[i][1, 1] * dd, dd, np.ones_like(dd)], 1)
                for k, (Tw, hh) in enumerate(panes):
                    loc = P @ (Tw @ c2w[i]).T
                    ins = (np.abs(loc[:, 0]) < hh[0] - 0.08) & (np.abs(loc[:, 1]) < hh[1] - 0.08) & (np.abs(loc[:, 2]) < a.recess)
                    zs[k].append(loc[ins, 2])
            moved = []
            for k, (Tw, hh) in enumerate(panes):
                z = np.concatenate(zs[k]) if zs[k] else np.zeros(0)
                behind = z[z < -0.06]                                # the room is on +z (checked: every camera)
                if len(z) > 2000 and len(behind) > 0.15 * len(z):
                    h, e = np.histogram(behind, bins=int(a.recess / 0.02), range=(-a.recess, -0.06))
                    zr = float(-(e[np.argmax(h)] + 0.01))             # the densest depth behind the face: the glass
                    S = np.eye(4); S[2, 3] = zr                       # pane frame: plane moved back to z = -zr
                    Tw = S @ Tw
                    print(f'pane {k}: set {zr * 100:.0f} cm back in the wall ({len(behind) / len(z):.2f} of the returns behind its face)', flush=True)
                moved.append((Tw, hh))
            panes = moved
        if a.glass == 2 and panes:                   # which panes are frosted: LiDAR returns at the glass itself
            near_n, all_n = np.zeros(len(panes)), np.zeros(len(panes))
            for i in range(0, len(rows), 10):
                d = cv2.imread(str(bundle / rows[i]['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
                s_ = d.shape[1] / 960.0
                yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
                r = np.stack([((xx + 0.5) / s_ - 0.5 - K960[i][0, 2]) / K960[i][0, 0],
                              ((yy + 0.5) / s_ - 0.5 - K960[i][1, 2]) / K960[i][1, 1], np.ones(d.shape)], -1)
                for k, (Tw, hh) in enumerate(panes):
                    T = Tw @ c2w[i]
                    with np.errstate(divide='ignore', invalid='ignore'):
                        zc = -T[2, 3] / (r @ T[2, :3])
                    lx = zc * (r @ T[0, :3]) + T[0, 3]
                    ly = zc * (r @ T[1, :3]) + T[1, 3]
                    hit = np.isfinite(zc) & (zc > 0.2) & (zc < 6) & (np.abs(lx) < hh[0] - 0.05) & (np.abs(ly) < hh[1] - 0.05) & (d > 0)
                    all_n[k] += hit.sum()
                    near_n[k] += (hit & (np.abs(d - zc) < 0.05)).sum()
            share = near_n / np.maximum(all_n, 1)
            for k, (sh, n) in enumerate(zip(share, all_n)):
                print(f'pane {k}: {sh:.2f} of {int(n)} LiDAR returns at the glass -> {"frosted, cut" if sh > a.frosted else "clear, kept"}', flush=True)
            panes = [p_ for p_, sh in zip(panes, share) if sh > a.frosted]
        print(f'glass: {len(panes)} RoomPlan windows cut', flush=True)
    vbg = o3d.t.geometry.VoxelBlockGrid(attr_names=('tsdf', 'weight'), attr_dtypes=(o3c.float32, o3c.float32),
                                        attr_channels=((1), (1)), voxel_size=a.voxel, block_resolution=16,
                                        block_count=400000, device=dev)
    seen_through = None
    if a.consistency:
        import torch
        from .shell import consistency, load_depths
        D = load_depths(a.capture, depth_dir=a.depth_dir)
        keep, _ = consistency(D, c2w, K960)
        seen_through = (D > 0) & ~keep               # glass and mirror pixels are not judged here (masks, panes)
        del D, keep
        torch.cuda.empty_cache()
        print(f'consistency: {seen_through.sum():,} LiDAR returns seen through by other views, dropped', flush=True)
    only = None
    if a.session:
        src_ = Path(json.loads((bundle.parent / 'scene.json').read_text())['source'])
        only = {k for k, r in enumerate(json.loads((src_ / 'poses.json').read_text())) if r.get('session') == a.session}
        print(f'session {a.session}: {len(only)} frames', flush=True)
    skip = set(json.loads(Path(a.skip).read_text())['bad']) if a.skip else set()
    if skip:
        print(f'{len(skip)} frames left out ({a.skip})', flush=True)
    for i, row in enumerate(rows):
        if (only is not None and i not in only) or i in skip:
            continue
        dp, cp = (bundle / a.depth_dir / f'{i:06d}.png', bundle / f'{a.depth_dir}_conf' / f'{i:06d}.png') if a.depth_dir\
            else (bundle / row['depth'], bundle / row['confidence'])
        d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        cf = cv2.imread(str(cp), cv2.IMREAD_UNCHANGED)
        d[(cf < a.confidence) | (d < 0.2) | (d > 6)] = 0
        if seen_through is not None:
            d[seen_through[i]] = 0
        if a.median:                                 # LiDAR scan noise: median over valid neighbours keeps edges
            dm = cv2.medianBlur(d, a.median) if a.median <= 5 else d
            d = np.where(d > 0, np.where(dm > 0, dm, d), 0).astype(np.float32)
        if a.edge:                                   # a LiDAR pixel on a depth edge mixes both sides: drop it
            valid = d > 0
            near = cv2.erode(np.where(valid, d, np.inf).astype(np.float32), np.ones((3, 3), np.uint8))
            far = cv2.dilate(d, np.ones((3, 3), np.uint8))
            d[valid & (far - near > 0.03 + 0.05 * d)] = 0
        if masks is not None and (masks / f'{i:04d}.png').exists():
            m = cv2.resize(cv2.imread(str(masks / f'{i:04d}.png'), 0), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
            drop = m > 127
            if a.keep_above > 0 and drop.any():
                s_ = d.shape[1] / 960.0
                yy, xx = np.nonzero(drop & (d > 0))
                dd = d[yy, xx]
                x = ((xx + 0.5) / s_ - 0.5 - K960[i][0, 2]) / K960[i][0, 0] * dd
                y = ((yy + 0.5) / s_ - 0.5 - K960[i][1, 2]) / K960[i][1, 1] * dd
                wz = (np.stack([x, y, dd], 1) @ c2w[i][:3, :3].T + c2w[i][:3, 3])[:, 2]
                keep = wz > floor + a.keep_above
                drop[yy[keep], xx[keep]] = False
            d[drop] = 0
        if panes:                                    # glass: cut rays at the pane, fill rays that got nothing back
            s_ = d.shape[1] / 960.0
            yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
            r = np.stack([((xx + 0.5) / s_ - 0.5 - K960[i][0, 2]) / K960[i][0, 0],
                          ((yy + 0.5) / s_ - 0.5 - K960[i][1, 2]) / K960[i][1, 1], np.ones(d.shape)], -1)
            for Tw, hh in panes:
                T = Tw @ c2w[i]                                       # camera -> pane frame (x along, y up, z normal)
                den = r @ T[2, :3]
                with np.errstate(divide='ignore', invalid='ignore'):
                    zc = -T[2, 3] / den                               # camera depth where the ray meets the pane plane
                lx = zc * (r @ T[0, :3]) + T[0, 3]
                ly = zc * (r @ T[1, :3]) + T[1, 3]
                hit = np.isfinite(zc) & (zc > 0.2) & (zc < 6) & (np.abs(lx) < hh[0] - 0.02) & (np.abs(ly) < hh[1] - 0.02)
                cut = hit & ((d == 0) | (d > zc + 0.03))
                d[cut] = zc[cut].astype(np.float32)
        if (d > 0).sum() < 200:                      # everything masked: Open3D aborts on a frame that touches no block
            continue
        s = d.shape[1] / 960.0                                       # depth K = 960x720 K scaled to the depth map
        K = K960[i].copy()
        K[0, 0], K[1, 1] = K[0, 0] * s, K[1, 1] * s
        K[0, 2], K[1, 2] = (K[0, 2] + 0.5) * s - 0.5, (K[1, 2] + 0.5) * s - 0.5
        depth = o3d.t.geometry.Image(o3c.Tensor(d, device=dev))
        intr = o3c.Tensor(K, o3c.float64)
        extr = o3c.Tensor(np.linalg.inv(c2w[i]), o3c.float64)
        coords = vbg.compute_unique_block_coordinates(depth, intr, extr, 1.0, 6.0, a.trunc)
        vbg.integrate(coords, depth, intr, extr, 1.0, 6.0, a.trunc)
        if i % 200 == 0:
            print(f'integrated {i}/{len(rows)}  {time.time() - t0:.0f}s', flush=True)
    mesh = vbg.extract_triangle_mesh(weight_threshold=a.min_weight).to_legacy()
    # marching cubes never makes an edge longer than ~1.7 voxels; longer ones are needles from block borders
    tv, tf = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    e = np.stack([np.linalg.norm(tv[tf[:, i]] - tv[tf[:, (i + 1) % 3]], axis=1) for i in range(3)], 1).max(1)
    mesh.remove_triangles_by_mask(e > 3 * a.voxel)
    print(f'needle triangles removed: {int((e > 3 * a.voxel).sum())}', flush=True)
    tri_clusters, sizes, _ = mesh.cluster_connected_triangles()
    tri_clusters, sizes = np.asarray(tri_clusters), np.asarray(sizes)
    mesh.remove_triangles_by_mask(sizes[tri_clusters] < a.smallest)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    if a.taubin:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=a.taubin)
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    out = WEB / a.capture / (a.out or f'tsdf{int(round(a.voxel * 1000))}mm.glb')
    out.parent.mkdir(parents=True, exist_ok=True)
    write_glb(out, v, f, np.full((len(v), 3), 180.0))
    print(f'wrote {out}: {len(f)} triangles, {len(v)} vertices  {time.time() - t0:.0f}s')


WEB = Path(ART + '/web/pointmesh')
def main_shell_holes():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', type=float, default=0.5)
    a = ap.parse_args()
    v, f, _ = read_glb(WEB / a.capture / a.mesh)
    m = o3d.t.geometry.TriangleMesh(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.int32)))
    filled = m.fill_holes(hole_size=a.size)
    v2, f2 = filled.vertex.positions.numpy(), filled.triangle.indices.numpy()
    write_glb(WEB / a.capture / a.out, v2, f2, np.full((len(v2), 3), 200))       # untextured; the bake paints it
    print(f'wrote {a.out}: {len(f2) - len(f):,} triangles added in holes under {a.size} m')


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
def main_shell_floating():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--touch', type=float, default=0.05)
    ap.add_argument('--share', type=float, default=0.05)
    ap.add_argument('--keep-above', type=float, default=1.9, help='pieces whose lowest point is this high above the floor (m) '
                    'stay: a projector or lamp hangs from the ceiling on a mount too thin for LiDAR, so it looks floating')
    a = ap.parse_args()
    path = WEB / a.capture / a.mesh
    v, f, _ = read_glb(path)
    m = trimesh.Trimesh(v, f, process=False)
    src = Path(json.loads((SCENES / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    rp = json.loads((src / 'roomplan.json').read_text())
    A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]                     # ARKit -> bundle (z up)
    walls = [(np.linalg.inv(A @ np.array(w['transform']).reshape(4, 4).T), np.array(w['dimensions']) / 2) for w in rp['walls']]
    floor, ceil = np.percentile(v[:, 2], 1), np.percentile(v[:, 2], 99)
    near = (np.abs(v[:, 2] - floor) < a.touch) | (np.abs(v[:, 2] - ceil) < a.touch)
    vh = np.c_[v, np.ones(len(v))]
    for Ti, hh in walls:                                              # wall frame: z is the wall's normal
        loc = vh @ Ti.T
        near |= (np.abs(loc[:, 2]) < a.touch) & (np.abs(loc[:, 0]) < hh[0] + 0.1)
    # a window set back in the wall (its glass and reveals behind the wall face) touches no wall plane, but it is the room
    windows = [(np.linalg.inv(A @ np.array(w['transform']).reshape(4, 4).T), np.array(w['dimensions']) / 2)
               for w in rp.get('windows', []) + rp.get('doors', [])]
    in_window = np.zeros(len(v), bool)
    for Ti, hh in windows:
        loc = vh @ Ti.T
        in_window |= (np.abs(loc[:, 0]) < hh[0] + 0.1) & (np.abs(loc[:, 1]) < hh[1] + 0.1) & (loc[:, 2] > -0.7) & (loc[:, 2] < 0.1)
    labels = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    keep = np.ones(len(m.faces), bool)
    dropped = []
    for k in range(labels.max() + 1):
        fk = labels == k
        vk = np.unique(m.faces[fk])
        if near[vk].mean() < a.share and v[vk, 2].min() < floor + a.keep_above and in_window[vk].mean() < 0.3:
            keep[fk] = False
            dropped.append((int(fk.sum()), v[vk].mean(0).round(2).tolist()))
    used, inv = np.unique(f[keep], return_inverse=True)
    out = WEB / a.capture / a.out
    write_glb(out, v[used], inv.reshape(-1, 3), np.full((len(used), 3), 180.0))   # same layout as tsdf_gpu.py writes
    dropped.sort(reverse=True)
    print(f'floor {floor:+.2f} ceiling {ceil:+.2f}; dropped {len(dropped)} floating pieces, {sum(d[0] for d in dropped):,} faces '
          f'(largest {dropped[:4]}) -> {out}: {int(keep.sum()):,} faces')


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
def fit(v, vn, n0, d0, near, cos_min, extent=None):
    """Refine plane n.x + d = 0 on vertices within `near` of it with normals along +-n (and inside `extent`)."""
    n, d = n0 / np.linalg.norm(n0), d0
    sel = None
    for _ in range(2):
        dist = v @ n + d
        sel = (np.abs(dist) < near) & (np.abs(vn @ n) > cos_min)
        if extent is not None:
            sel &= extent
        if sel.sum() < 500:
            return None
        p = v[sel]
        c = p.mean(0)
        _, _, vt = np.linalg.svd(p - c, full_matrices=False)
        m = vt[2] * np.sign(vt[2] @ n)
        n, d = m, -m @ c
    sel = (np.abs(v @ n + d) < near) & (np.abs(vn @ n) > cos_min)
    if extent is not None:
        sel &= extent
    return n, d, sel
def main_shell_planar():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--near', type=float, default=0.03)
    ap.add_argument('--cos', type=float, default=0.8, help='|vertex normal . plane normal| a vertex needs to be flattened')
    a = ap.parse_args()
    v, f, _ = read_glb(WEB / a.capture / a.mesh)
    v = v.astype(np.float64)
    vn = vertex_normals(v, f)
    src = Path(json.loads((SCENES / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    rp = json.loads((src / 'roomplan.json').read_text())
    A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]                     # ARKit -> bundle (z up)
    guesses = [('floor', np.array([0, 0, 1.0]), -np.percentile(v[:, 2], 1), None),
               ('ceiling', np.array([0, 0, 1.0]), -np.percentile(v[:, 2], 99), None)]
    for k, w in enumerate(rp['walls']):
        M = A @ np.array(w['transform']).reshape(4, 4).T
        n = M[:3, 2]; c = M[:3, 3]
        loc = (np.c_[v, np.ones(len(v))] @ np.linalg.inv(M).T)[:, :3]
        hw = np.array(w['dimensions'][:2]) / 2
        extent = (np.abs(loc[:, 0]) < hw[0] + 0.1) & (np.abs(loc[:, 1]) < hw[1] + 0.1)     # this wall, not its neighbour's plane
        guesses.append((f'wall{k}', n, -n @ c, extent))
    fitted = []
    for name, n0, d0, ext in guesses:
        r = fit(v, vn, n0, d0, 0.08, a.cos, ext)                    # wide first catch: RoomPlan walls are cm off
        if r is None:
            print(f'{name}: too few vertices, left as measured')
            continue
        r = fit(v, vn, r[0], r[1], a.near, a.cos, ext)
        if r is not None:
            fitted.append((name, n0, *r))
    # a vertex near two planes (the corner of a wall and the ceiling) is left as measured: pulling it onto either one
    # tears the texture along the corner
    count = np.sum([sel for *_, sel in fitted], axis=0)
    near_any = np.zeros(len(v), int)
    for name, n0, n, d, sel in fitted:
        near_any += (np.abs(v @ n + d) < a.near).astype(int)
    moved = np.zeros(len(v), bool)
    for name, n0, n, d, sel in fitted:
        sel = sel & (count == 1) & (near_any == 1)
        dist = v[sel] @ n + d
        v[sel] -= dist[:, None] * n
        moved |= sel
        tilt = np.degrees(np.arccos(min(1.0, abs(n @ (n0 / np.linalg.norm(n0))))))
        if not sel.any():                               # every vertex of it is near another plane too
            print(f'{name}: nothing flattened (all near another plane)')
            continue
        print(f'{name}: {int(sel.sum()):,} vertices flattened, moved median {np.median(np.abs(dist)) * 1000:.1f} mm, '
              f'p95 {np.percentile(np.abs(dist), 95) * 1000:.1f} mm, plane {tilt:.1f} deg from the first guess')
    # corners: a vertex near two planes goes onto their line, near three onto their point (TSDF leaves a stair along the
    # wall-ceiling edge otherwise; moving it onto either plane alone tore the texture)
    planes_ = [(n, d) for _, _, n, d, _ in fitted]
    nears = np.stack([np.abs(v @ n + d) < a.near for n, d in planes_], 1) if planes_ else np.zeros((len(v), 0), bool)
    edge = (nears.sum(1) == 2)
    snapped = 0
    for i in np.nonzero(edge)[0]:
        j, k = np.nonzero(nears[i])[0]
        (n1, d1), (n2, d2) = planes_[j], planes_[k]
        u = np.cross(n1, n2)
        if np.linalg.norm(u) < 0.5:                                     # nearly parallel planes: no corner between them
            continue
        A_ = np.stack([n1, n2, u]); b_ = np.array([-d1, -d2, u @ v[i]])
        v[i] = np.linalg.solve(A_, b_)                                  # on both planes, the same place along the edge
        snapped += 1
    for i in np.nonzero(nears.sum(1) >= 3)[0]:
        js = np.nonzero(nears[i])[0][:3]
        A_ = np.stack([planes_[j][0] for j in js]); b_ = -np.array([planes_[j][1] for j in js])
        if abs(np.linalg.det(A_)) > 0.3:
            v[i] = np.linalg.solve(A_, b_); snapped += 1
    print(f'corner vertices snapped onto their edge / room corner: {snapped:,}')
    write_glb(WEB / a.capture / a.out, v.astype(np.float32), f, np.full((len(v), 3), 180.0))
    print(f'{int(moved.sum()):,} of {len(v):,} vertices on a plane -> {a.out}')


WEB = Path(ART + '/web/pointmesh')
CLUTTER_VOTE, CLUTTER_SEEN, CLUTTER_PLANE, CLUTTER_LEAST = 0.6, 3, 0.015, 0.02   # vote share, views, plane distance, smallest piece
KEEP_CATS = ('bed', 'storage', 'sink', 'refrigerator', 'washerDryer', 'toilet', 'sofa', 'oven', 'stove', 'bathtub', 'fireplace')
def clutter_faces(capture, v, f, sets, fh, fw, in_open, rp, A_, every=4):
    """    CLUTTER_SEEN, and CLUTTER_VOTE of them, see it inside a mask; off the floor and walls by CLUTTER_PLANE; not inside a
    RoomPlan furniture box (a bed's duvet, a shelf's contents stay with their piece); connected pieces of CLUTTER_LEAST m2."""
    import json as _json
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    S = Path(ART + '/scenes')
    bundle = S / f'{capture}_960_rgbd' / 'capture'
    rows = _json.loads((bundle / 'frames.json').read_text())
    z = np.load(S / f'{capture}_960_rgbd/refine/refined_drop.npz')
    c2w, K960 = z['c2w'], z['K']
    masks = S / f'{capture}_mesh/ws_scene/masks_sam3'
    cen = v[f].mean(1)
    cand = np.flatnonzero((fh > CLUTTER_PLANE) & (fw > CLUTTER_PLANE) & ~in_open[f].any(1))
    fc3 = np.c_[cen[cand], np.ones(len(cand))]
    for o in rp.get('objects', []):
        c_ = next(iter(o['category']))
        if c_ in KEEP_CATS:
            Ti = np.linalg.inv(A_ @ np.array(o['transform']).reshape(4, 4).T); hh = np.array(o['dimensions']) / 2 + 0.03
            ins = np.all(np.abs((fc3 @ Ti.T)[:, :3]) <= hh, 1)
            cand, fc3 = cand[~ins], fc3[~ins]
    P = cen[cand]
    hit, seen = np.zeros(len(P)), np.zeros(len(P))
    for i in range(0, len(rows), every):
        m = None
        for st in sets:
            mm = cv2.imread(str(masks / st / f'{i:04d}.png'), 0)
            if mm is not None:
                m = mm > 127 if m is None else (m | (mm > 127))
        if m is None:
            continue
        d = cv2.imread(str(bundle / rows[i]['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        w2c = np.linalg.inv(c2w[i])
        X = P @ w2c[:3, :3].T + w2c[:3, 3]
        zc = np.maximum(X[:, 2], 1e-3)
        u = K960[i][0, 0] * X[:, 0] / zc + K960[i][0, 2]
        vv = K960[i][1, 1] * X[:, 1] / zc + K960[i][1, 2]
        ok = np.flatnonzero((X[:, 2] > 0.2) & (u >= 0) & (u < 960) & (vv >= 0) & (vv < 720))
        sx, sy = d.shape[1] / 960, d.shape[0] / 720
        dd = d[(vv[ok] * sy).astype(int), (u[ok] * sx).astype(int)]
        ok = ok[np.abs(dd - zc[ok]) < 0.05]
        seen[ok] += 1
        hit[ok] += m[(vv[ok] * m.shape[0] / 720).astype(int), (u[ok] * m.shape[1] / 960).astype(int)]
    chosen = cand[(seen >= CLUTTER_SEEN) & (hit >= CLUTTER_VOTE * np.maximum(seen, 1))]
    out = np.zeros(len(f), bool)
    if not len(chosen):
        return out
    tris = f[chosen]
    r_ = np.repeat(np.arange(len(chosen)), 3)
    g = coo_matrix((np.ones(len(r_)), (r_, tris.ravel())), shape=(len(chosen), len(v))).tocsr()
    lab = connected_components(g @ g.T, directed=False)[1]
    c = v[tris]
    ar = np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) / 2
    big = np.bincount(lab, ar) >= CLUTTER_LEAST
    out[chosen[big[lab]]] = True
    return out
def main_shell_declutter():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-height', type=float, default=1.2)
    ap.add_argument('--floor-tol', type=float, default=0.015)
    ap.add_argument('--wall', type=float, default=0.08)
    ap.add_argument('--min-area', type=float, default=0.002, help='m2: smaller footprints (a crumb) are left')
    ap.add_argument('--cell', type=float, default=0.02)
    ap.add_argument('--platform-area', type=float, default=2.0, help='m2: a level surface this large above the floor (a stage, a '
                    'raised floor) is structure - it, and the vertical faces at its edge (the step), are never cut; 0: off')
    ap.add_argument('--boxes', default='', help='comma-separated RoomPlan categories (and "item"): only what lies inside their '
                    'boxes (+3 cm) is cut; the geometric off-the-wall test is not used (on a room with many short walls it '
                    'took real wall: RoomPlan walls sit cm off the scan)')
    ap.add_argument('--built-in', type=float, default=2.0, help='box mode: a RoomPlan object whose top is this high above the floor (m) is built in and stays')
    ap.add_argument('--box-wall', type=float, default=0.10, help='m: inside a box, faces this close to a wall plane and facing '
                    'along it are the wall (kept): a desk against the wall must not take the wall with it (zone_clear\'s rule)')
    ap.add_argument('--extra-boxes', default='', help='object_list.py OBJECTS.json: its movable detected objects (a basket, a bag '
                    'RoomPlan does not list) are cut like the --boxes')
    ap.add_argument('--clutter', default='', help='team SAM 3 mask sets (e.g. clutter,things): clothes, bags, a drying rack - '
                    'faces most photos that see them call so, off the room planes, in pieces of 0.02 m2 or more, go as '
                    'well (voted on the shell); furniture pieces RoomPlan keeps are not touched')
    ap.add_argument('--floor-grid', type=int, default=1, help='1: the whole floor laid again as one flat grid of --cell '
                    'squares on the fitted plane (hole fills leave long slivers there that stretch the texture into lines)')
    a = ap.parse_args()
    if a.extra_boxes and not a.boxes:
        a.boxes = 'item'                               # --extra-boxes works through the box cut: switch it on
    v, f, col = read_glb(WEB / a.capture / a.mesh)
    v = v.astype(np.float64)
    n, d, e1, e2, _ = floor_plane(v)
    walls = [(nn, dd) for _, _, nn, dd, *_ in planes(v, a.capture, ['walls'])]
    # the floor's height: the plane fit can settle on a lower layer (TSDF skirts, a wet-look reflection); the floor is
    fn0 = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); ar0 = np.linalg.norm(fn0, axis=1) / 2
    fn0 /= np.maximum(2 * ar0, 1e-12)[:, None]; up0 = fn0 @ n > 0.9; h0 = (v @ n + d)[f].mean(1)
    sel0 = up0 & (np.abs(h0) < 0.15)
    if sel0.sum() > 100:
        hist, edges = np.histogram(h0[sel0], bins=np.arange(-0.15, 0.1501, 0.005), weights=ar0[sel0])
        mode = float(edges[np.argmax(hist)] + 0.0025)
        if abs(mode) > 0.005:
            print(f'floor plane moved {mode * 100:+.1f} cm onto the densest floor layer', flush=True)
            d -= mode
    h = v @ n + d
    wd = np.min([np.abs(v @ nn + dd) for nn, dd in walls], axis=0) if walls else np.full(len(v), 9.0)
    fh = h[f].mean(1); fw = wd[f].min(1)
    # windows and glass doors (their panes may sit back in the wall, off the wall plane) are the room, never clutter
    import json as _json
    src = Path(_json.loads((Path(ART + '/scenes') / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    rp = _json.loads((src / 'roomplan.json').read_text())
    A_ = np.eye(4); A_[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    vh = np.c_[v, np.ones(len(v))]
    in_open = np.zeros(len(v), bool)
    for w in rp.get('windows', []) + rp.get('doors', []):
        Ti = np.linalg.inv(A_ @ np.array(w['transform']).reshape(4, 4).T); hh = np.array(w['dimensions']) / 2
        loc = vh @ Ti.T
        in_open |= (np.abs(loc[:, 0]) < hh[0] + 0.1) & (np.abs(loc[:, 1]) < hh[1] + 0.1) & (loc[:, 2] > -0.7) & (loc[:, 2] < 0.1)
    cut = (fh > a.floor_tol) & (fh < a.max_height) & (fw > a.wall) & ~in_open[f].any(1)
    # platforms (a stage): large level surfaces above the floor, their top faces and the step at their edge stay
    platform = np.zeros(len(f), bool)
    furn_xy = None
    try:                                              # RoomPlan's furniture footprints in the (e1, e2) floor frame
        boxes_ = []
        for o in rp.get('objects', []):
            if 'transform' not in o:
                continue
            M_ = A_ @ np.array(o['transform']).reshape(4, 4).T
            hd = np.array(o['dimensions']) / 2
            cs = np.array([[x, y, zz, 1] for x in (-hd[0], hd[0]) for y in (-hd[1], hd[1]) for zz in (-hd[2], hd[2])]) @ M_.T
            boxes_.append(np.c_[cs[:, :3] @ e1, cs[:, :3] @ e2])
        if boxes_:
            from matplotlib.path import Path as _P
            hulls = [_P(b_[cv2.convexHull(b_.astype(np.float32), returnPoints=False).ravel()]) for b_ in boxes_]
            furn_xy = lambda q: np.any([h.contains_points(q) for h in hulls], axis=0)
    except Exception as e:                            # noqa: BLE001
        print(f'furniture footprints unavailable for the platform test: {e}', flush=True)
    if a.platform_area > 0:
        pc2 = np.c_[v[f].mean(1) @ e1, v[f].mean(1) @ e2]; lo2 = pc2.min(0); g2 = ((pc2 - lo2) / 0.05).astype(int); sh2 = g2.max(0) + 1
        upf = up0 & (fh > 0.08) & (fh < a.max_height)
        for lv in np.arange(0.08, a.max_height, 0.04):
            band = upf & (np.abs(fh - lv) < 0.03)
            if band.sum() < 50: continue
            occ = np.zeros(sh2, bool); occ[g2[band, 0], g2[band, 1]] = True
            occ = ndimage.binary_closing(occ, iterations=2); lab2, n2 = ndimage.label(occ)
            for k in range(1, n2 + 1):
                reg = lab2 == k
                if reg.sum() * 0.05 ** 2 < a.platform_area: continue
                inreg = reg[g2[:, 0], g2[:, 1]]
                # a bed, a table, desks pushed together are furniture, not a stage: a level that lies mostly inside
                # RoomPlan's furniture boxes is left to the cut
                if furn_xy is not None:
                    cells = np.argwhere(reg) * 0.05 + lo2 + 0.025
                    if furn_xy(cells).mean() > 0.3:
                        print(f'level {lv * 100:.0f} cm, {reg.sum() * 0.05 ** 2:.1f} m2: inside furniture boxes - not a platform', flush=True)
                        continue
                edge = ndimage.binary_dilation(reg, iterations=2) & ~ndimage.binary_erosion(reg, iterations=2)
                onedge = edge[np.clip(g2[:, 0], 0, sh2[0] - 1), np.clip(g2[:, 1], 0, sh2[1] - 1)]
                top = inreg & up0 & (np.abs(fh - lv) < 0.05)
                step = onedge & (np.abs(fn0 @ n) < 0.5) & (fh > -0.02) & (fh < lv + 0.03)
                if not top[~platform].any(): continue
                platform |= top | step
                print(f'platform at {lv * 100:.0f} cm above the floor: {reg.sum() * 0.05 ** 2:.1f} m2 kept, its step {int(step.sum()):,} faces', flush=True)
        cut &= ~platform
    if a.boxes:
        cats = set(a.boxes.split(','))
        all_cats = 'all' in cats                       # every RoomPlan object
        st = _json.loads((src / "roomplan_structure.json").read_text()) if (src / "roomplan_structure.json").exists() else {}
        objs = list(rp.get('objects', [])) + [o for o in st.get('objects', []) if o.get('category') == 'item' or 'item' in str(o.get('category'))]
        inbox = np.zeros(len(f), bool)
        fc3 = np.c_[v[f].mean(1), np.ones(len(f))]
        ceil_top = np.percentile(fh, 99.5)
        n_built = 0
        for o in objs:
            c_ = o.get('category'); c_ = next(iter(c_)) if isinstance(c_, dict) else c_
            if (not all_cats and c_ not in cats) or 'transform' not in o:
                continue
            M_ = A_ @ np.array(o['transform']).reshape(4, 4).T
            crn = (np.array([[x, y, z_, 1.0] for x in (-1, 1) for y in (-1, 1) for z_ in (-1, 1)]) * np.r_[np.array(o['dimensions']) / 2, 1]) @ M_.T
            if (crn[:, :3] @ n + d).max() > min(a.built_in, ceil_top - 0.15):
                n_built += 1                           # this tall: built in (a closet, a wall panel RoomPlan calls storage)
                continue
            Ti = np.linalg.inv(M_); hh = np.array(o['dimensions']) / 2 + 0.03
            inbox |= np.all(np.abs((fc3 @ Ti.T)[:, :3]) <= hh, 1)
        print(f'{n_built} RoomPlan objects over {a.built_in:.1f} m: built in, kept', flush=True)
        if a.extra_boxes:
            n_x = 0
            for o in _json.loads(Path(a.extra_boxes).read_text()):
                if o.get('source') != 'detected' or o.get('fixed', True):
                    continue
                yaw = np.radians(o.get('yaw_deg', 0.0)); cy, sy = np.cos(yaw), np.sin(yaw)
                R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
                loc = (fc3[:, :3] - np.array(o['centre'])) @ R
                inbox |= np.all(np.abs(loc) <= np.array(o['size']) / 2 + 0.03, 1); n_x += 1
            print(f'{n_x} movable objects from the object list cut too', flush=True)
        # the wall inside a box stays: near a wall plane and parallel to it
        fnorm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); fnorm /= np.maximum(np.linalg.norm(fnorm, axis=1, keepdims=True), 1e-12)
        on_wall = np.zeros(len(f), bool)
        for w_ in rp.get('walls', []):                 # RoomPlan walls with their extent (not the endless plane)
            Mw = A_ @ np.array(w_['transform']).reshape(4, 4).T; hw, hh = np.array(w_['dimensions'][:2]) / 2
            loc = (fc3 @ np.linalg.inv(Mw).T)[:, :3]
            nn = Mw[:3, 2] / np.linalg.norm(Mw[:3, 2])
            on_wall |= (np.abs(loc[:, 2]) < a.box_wall) & (np.abs(loc[:, 0]) < hw + 0.05) & (np.abs(fnorm @ nn) > 0.8)
        ceil_h = np.percentile(fh, 99.5)                 # a box reaching the ceiling must not take the ceiling
        on_wall |= (fh > ceil_h - 0.15) & (np.abs(fnorm @ n) > 0.8)
        cut = inbox & (fh > a.floor_tol) & ~in_open[f].any(1) & ~platform & ~on_wall
        print(f'cut by boxes {sorted(cats)}: {int(cut.sum()):,} faces', flush=True)
    if a.clutter:
        cl = clutter_faces(a.capture, v, f, a.clutter.split(','), fh, fw, in_open, rp, A_)
        print(f'clutter masks {a.clutter}: {int(cl.sum()):,} faces', flush=True)
        cut |= cl
    # whole objects: a cut face's connected neighbours above the floor go too (the top of a post above max height stays)
    p2 = np.c_[v @ e1, v @ e2]
    lo = p2.min(0)
    G = ((p2 - lo) / a.cell).astype(int)
    shape = G.max(0) + 2
    foot = np.zeros(shape, bool)
    fc = G[f].mean(1).astype(int)
    foot[fc[cut, 0], fc[cut, 1]] = True
    foot = ndimage.binary_closing(foot, iterations=2)
    lab, nl = ndimage.label(foot)
    keep_lab = np.zeros(nl + 1, bool)
    areas = ndimage.sum(foot, lab, range(1, nl + 1)) * a.cell ** 2
    keep_lab[1:] = areas >= a.min_area
    foot = keep_lab[lab]
    print(f'{nl} footprints, {int(keep_lab.sum())} kept ({areas[keep_lab[1:]].sum():.2f} m2)', flush=True)
    in_foot = foot[fc[:, 0], fc[:, 1]]
    remove = (in_foot & (fh < a.max_height) & (fw > a.wall) & ~in_open[f].any(1)) if not (a.boxes or a.clutter) else cut.copy()
    # the floor faces right under / around it go as well: the new floor replaces them
    ring = ndimage.binary_dilation(foot, iterations=1)
    remove |= ring[fc[:, 0], fc[:, 1]] & (np.abs(fh) <= a.floor_tol) & (fw > a.wall)
    remove &= ~platform
    print(f'{int(remove.sum()):,} faces removed', flush=True)
    # new floor: the footprint grown by 3 cm, on the plane, 1 mm low
    grow = ndimage.binary_dilation(foot, iterations=max(1, int(round(0.03 / a.cell))) + 1)
    sink = 0.001
    if a.floor_grid:
        # every floor face goes; the floor they covered (and the cut footprints) becomes one grid on the plane
        fn_ = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        fn_ /= np.maximum(np.linalg.norm(fn_, axis=1, keepdims=True), 1e-12)
        flo = (np.abs(fh) <= 0.03) & (np.abs(fn_ @ n) > 0.85)
        # what is left at the floor once its faces go: crumbs (TSDF bumps under 3 cm, slanted bits) within the floor area
        tri2_all = ((p2[f] - lo) / a.cell).mean(1).astype(int)
        cover = np.zeros(shape[::-1], np.uint8)                      # rows = second axis
        tri2 = ((p2[f[flo]] - lo) / a.cell).astype(np.float32)
        for t in tri2:
            cv2.fillConvexPoly(cover, np.round(t[:, ::-1][:, ::-1]).astype(np.int32), 1)
        cover = cover.T.astype(bool)
        cover = ndimage.binary_closing(cover, iterations=2)
        cover = ndimage.binary_fill_holes(cover)                      # the floor's own holes too (no fan fills there later)
        remove |= flo & ~platform
        in_cover = cover[np.clip(tri2_all[:, 0], 0, cover.shape[0] - 1), np.clip(tri2_all[:, 1], 0, cover.shape[1] - 1)]
        crumbs = in_cover & (fh > -0.03) & (fh < 0.04) & (fw > a.wall) & ~in_open[f].any(1) & ~flo
        remove |= crumbs & ~platform
        print(f'  floor crumbs removed with it: {int(crumbs.sum()):,} faces', flush=True)
        grow |= cover
        sink = 0.0
        print(f'floor grid: {int(flo.sum()):,} floor faces replaced, {cover.sum() * a.cell ** 2:.2f} m2', flush=True)
    ys = np.argwhere(grow)
    if len(ys) == 0:
        write_glb(WEB / a.capture / a.out, v.astype(np.float32), f, col)
        return
    idx = -np.ones(shape + 1, int)
    corners = set()
    for gx, gy in ys:
        for dx in (0, 1):
            for dy in (0, 1):
                corners.add((gx + dx, gy + dy))
    corners = np.array(sorted(corners))
    idx[corners[:, 0], corners[:, 1]] = np.arange(len(corners)) + len(v)
    q = lo + corners * a.cell
    nv = q[:, :1] * e1 + q[:, 1:2] * e2 - (d + sink) * n          # on the floor plane (1 mm under it when it only patches)
    tris = []
    for gx, gy in ys:
        a0, a1, a2, a3 = idx[gx, gy], idx[gx + 1, gy], idx[gx + 1, gy + 1], idx[gx, gy + 1]
        tris += [(a0, a1, a2), (a0, a2, a3)]
    tris = np.array(tris)
    # face winding: the new floor faces up like the floor around it
    t0 = nv[tris[:, 0] - len(v)]; t1 = nv[tris[:, 1] - len(v)]; t2 = nv[tris[:, 2] - len(v)]
    if np.cross(t1 - t0, t2 - t0)[0] @ n < 0:
        tris = tris[:, [0, 2, 1]]
    floor_col = np.median(np.asarray(col)[f[np.abs(fh) <= a.floor_tol].ravel()], 0)
    f2 = np.concatenate([f[~remove], tris])
    v2 = np.concatenate([v, nv])
    c2 = np.concatenate([np.asarray(col), np.tile(floor_col, (len(nv), 1))])
    used, inv = np.unique(f2, return_inverse=True)                      # drop vertices no face uses
    write_glb(WEB / a.capture / a.out, v2[used].astype(np.float32), inv.reshape(-1, 3), c2[used])
    print(f'{len(tris):,} floor faces laid ({grow.sum() * a.cell ** 2:.2f} m2) -> {a.out}')


WEB = Path(ART + '/web/pointmesh')
def main_shell_split():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--longest', type=float, default=0.04)
    a = ap.parse_args()
    v, f, c = read_glb(WEB / a.capture / a.mesh)
    n0 = len(f)
    v2, f2, c2 = split_long(v.astype(np.float64), f.astype(np.int64), np.asarray(c, np.float64), a.longest)
    write_glb(WEB / a.capture / a.out, v2.astype(np.float32), f2, c2)
    print(f'{n0:,} -> {len(f2):,} faces (no edge over {a.longest * 100:.0f} cm) -> {a.out}')


WEB = Path(ART + '/web/pointmesh')
def main_shell_crumbs():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--faces', type=int, default=200)
    ap.add_argument('--near', type=float, default=0.03)
    a = ap.parse_args()
    v, f, c = read_glb(WEB / a.capture / a.mesh)
    v = v.astype(np.float64)
    n, d, *_ = floor_plane(v)
    lab = trimesh.graph.connected_component_labels(trimesh.Trimesh(v, f, process=False).face_adjacency, node_count=len(f))
    sizes = np.bincount(lab)
    h = v[f].mean(1) @ n + d
    small = sizes[lab] < a.faces
    # a piece goes when all of it is within --near of the floor (above or below)
    hmax = np.zeros(len(sizes)); np.maximum.at(hmax, lab, np.abs(h))
    drop = small & (hmax[lab] < a.near)
    keep = ~drop
    used, inv = np.unique(f[keep], return_inverse=True)
    write_glb(WEB / a.capture / a.out, v[used].astype(np.float32), inv.reshape(-1, 3), np.asarray(c)[used])
    print(f'{int(len(np.unique(lab[drop]))):,} floor crumbs, {int(drop.sum()):,} faces dropped -> {a.out}')


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
W, H = 960, 720
LEAST = 3
WORD = {'light switch': 'switch', 'power outlet': 'socket', 'electrical outlet': 'socket', 'wall socket': 'socket',
        'outlet': 'socket', 'socket': 'socket', 'ceiling light': 'light', 'fluorescent': 'light', 'ceiling lamp': 'light',
        'light fixture': 'light', 'lamp': 'light', 'smoke detector': 'detector', 'air vent': 'vent', 'sprinkler': 'sprinkler',
        'thermostat': 'thermostat', 'intercom': 'intercom'}                       # first match wins ('light switch' before 'light')
NEAR = {'socket': 0.05, 'switch': 0.05}
STANDARD = {'socket': (0.075, 0.122, 0.0085), 'switch': (0.075, 0.122, 0.0085), 'detector': (0.10, 0.10, 0.045),
            'light': (0.60, 0.60, 0.03), 'intercom': (0.20, 0.14, 0.035), 'sprinkler': (0.05, 0.05, 0.03),
            'thermostat': (0.09, 0.12, 0.02), 'vent': (0.20, 0.20, 0.008)}
def kind_of(word):
    for w, k in WORD.items():
        if w in word:
            return k
    return None
def main_fixture_lift():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--shell', required=True)
    a = ap.parse_args()
    dev = 'cuda'
    bundle = SCENES / f'{a.capture}_960_rgbd'
    z = np.load(bundle / 'refine/refined_drop.npz')
    c2w, K = z['c2w'], z['K']
    boxes = json.loads((bundle / 'fixtures/gdino.json').read_text())
    v, f, _ = read_glb(WEB / a.capture / a.shell)
    v, f = v.astype(np.float32), f.astype(np.int32)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    g = dr.RasterizeCudaContext()
    vh = torch.from_numpy(np.c_[v, np.ones(len(v))].astype(np.float32)).to(dev)
    ft = torch.from_numpy(f).to(dev)
    mfile = bundle / 'fixtures/gdino_masks.npz'
    seg = np.load(mfile)['mask'] if mfile.exists() else None      # fixture_seg.py: SAM 3 outlines in the boxes
    order = {}
    for key in sorted(boxes, key=int):
        for j in range(len(boxes[key])):
            order[(key, j)] = len(order)
    obs = []
    for key, dets in boxes.items():
        i = int(key)
        M = torch.from_numpy(clip_matrix(K[i], np.linalg.inv(c2w[i]), W, H)).to(dev)
        rast, _ = dr.rasterize(g, (vh @ M.T)[None].contiguous(), ft, (H, W))
        pos = dr.interpolate(vh[None, :, :3].contiguous(), rast, ft)[0][0].cpu().numpy()
        tri = rast[0, ..., 3].long().cpu().numpy() - 1
        cam = c2w[i][:3, 3]
        for jd, d in enumerate(dets):
            kind = kind_of(d['word'])
            if kind is None:
                continue
            x0, y0, x1, y1 = (np.array(d['box']) / 2)                      # to 960 x 720
            cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
            ys, xs = slice(int(max(cy - hh, 0)), int(min(cy + hh, H - 1)) + 1), slice(int(max(cx - hw, 0)), int(min(cx + hw, W - 1)) + 1)
            if seg is not None:
                mk = np.unpackbits(seg[order[(key, jd)]])[:H * W].reshape(H, W).astype(bool)
                T, P = tri[mk], pos[mk]
                P, T = P[T >= 0], T[T >= 0]
            else:
                T = tri[ys, xs].ravel()
                P = pos[ys, xs].reshape(-1, 3)[T >= 0]
                T = T[T >= 0]
            if len(T) < 6:
                continue
            n = np.median(fn[T], axis=0)
            n /= np.linalg.norm(n) + 1e-9
            c = np.median(P, axis=0)
            if np.dot(n, cam - c) < 0:
                n = -n
            dist = np.linalg.norm(cam - c)
            if dist > 3.0 or np.dot(n, (cam - c) / dist) < 0.3:
                continue
            # the box's corners cast onto the surface plane through c
            Kf = K[i]
            corners = []
            for u, vv in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                ray = c2w[i][:3, :3] @ np.array([(u - Kf[0, 2]) / Kf[0, 0], (vv - Kf[1, 2]) / Kf[1, 1], 1.0])
                t = np.dot(c - cam, n) / np.dot(ray, n)
                corners.append(cam + t * ray)
            obs.append(dict(photo=i, kind=kind, score=d['score'], c=c, n=n, corners=np.array(corners), P=P if seg is not None else None))
    # ---- one fixture: observations within 15 cm on the same surface
    used = np.zeros(len(obs), bool)
    fixtures = []
    for k, o in enumerate(obs):
        if used[k]:
            continue
        r = NEAR.get(o['kind'], 0.15)
        grp = [j for j, e in enumerate(obs) if not used[j] and np.linalg.norm(e['c'] - o['c']) < r and np.dot(e['n'], o['n']) > 0.8]
        used[grp] = True
        G = [obs[j] for j in grp]
        if len({e['photo'] for e in G}) < LEAST:
            continue
        kind = Counter(e['kind'] for e in G).most_common(1)[0][0]
        c = np.median([e['c'] for e in G], axis=0)
        n = np.mean([e['n'] for e in G], axis=0)
        n /= np.linalg.norm(n)
        up = np.array([0, 0, 1.0]) if abs(n[2]) < 0.5 else np.cross(n, [1.0, 0, 0])
        up -= n * np.dot(up, n)
        up /= np.linalg.norm(up)
        along = np.cross(up, n)
        def ext(e, ax):                              # the outline's extent when SAM 3 gave one, else the box's
            if e['P'] is not None and len(e['P']) > 20:
                q = e['P'] @ ax
                return np.percentile(q, 97) - np.percentile(q, 3)
            return np.ptp(e['corners'] @ ax)
        ws = [ext(e, along) for e in G]
        hs = [ext(e, up) for e in G]
        w, h = float(np.median(ws)), float(np.median(hs))
        sw, sh, stand = STANDARD[kind]
        standard = False
        for a_, b_ in ((sw, sh), (sh, sw)):
            if abs(w - a_) < 0.6 * a_ and abs(h - b_) < 0.6 * b_:
                w, h, standard = a_, b_, True
                break
        # a socket / switch far from its standard size is something else (a whiteboard, a panel): not a fixture
        if kind in ('socket', 'switch', 'detector', 'sprinkler', 'thermostat') and not standard:
            continue
        if kind == 'light' and not (0.15 < max(w, h) < 1.6):
            continue
        fixtures.append(dict(kind=kind, views=len({e['photo'] for e in G}), standard=standard, centre=np.round(c, 4).tolist(),
                             normal=np.round(n, 4).tolist(), along=np.round(along, 4).tolist(), up=np.round(up, 4).tolist(),
                             size=[round(w, 3), round(h, 3)], stand=stand,
                             votes=dict(Counter(e['kind'] for e in G)), photos=sorted({e['photo'] for e in G})[:20]))
    dst = SCENES / f'{a.capture}_mesh/fixtures_gdino.json'
    dst.write_text(json.dumps(dict(fixtures=fixtures), indent=1))
    print(f'{len(obs)} boxes on the shell -> {len(fixtures)} fixtures', dict(Counter(x['kind'] for x in fixtures)), '->', dst)


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
def main_shell_fixtures():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--shell', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--relabel', type=int, default=0, help='1: a fixture on the wrong surface for its kind is renamed, not dropped')
    ap.add_argument('--fixtures', default=None, help='default scenes/<capture>_mesh/fixtures.json (fixture_lift.py writes fixtures_gdino.json)')
    a = ap.parse_args()
    fx = json.loads((Path(a.fixtures) if a.fixtures else SCENES / f'{a.capture}_mesh/fixtures.json').read_text())
    fixtures = fx['fixtures'] if isinstance(fx, dict) else fx
    # where such a thing can be: lights, detectors, sprinklers, ceiling vents and downlights face down from the ceiling;
    # sockets, switches, panels, locks, thermostats, intercoms, baseboards stand on a wall; thresholds lie on the floor.
    # Nothing inside a door or a window (what SAM 3 finds there is a reflection or the corridor behind the glass).
    sv = WEB / a.capture / 'shell_view.json'
    if sv.exists():
        panes = [np.array(p_['world_to_box']) for p_ in json.loads(sv.read_text()).get('panes', [])]
    else:                                                              # a new capture: from RoomPlan, as publish_view does
        from .util import glass_panes
        panes = [np.array(p_['world_to_box']) for p_ in glass_panes(a.capture)]
    ceiling_kinds = {'light', 'detector', 'sprinkler', 'vent', 'downlight'}

    def allowed(x):
        nz = x['normal'][2]
        c = np.r_[np.array(x['centre'], float), 1]
        if any(np.all(np.abs((P_ @ c)[:3]) <= 1.15) for P_ in panes):
            return False
        if x['kind'] in ceiling_kinds:
            return nz < -0.8
        if x['kind'] == 'threshold':
            return nz > 0.8
        return abs(nz) < 0.3
    n0 = len(fixtures)
    if a.relabel:                    # a real thing (Grounding DINO, several views) named wrong: its surface says what it is
        for x in fixtures:
            nz = x['normal'][2]
            if nz < -0.8 and x['kind'] not in ceiling_kinds:
                x['kind'], x['stand'] = ('detector', 0.045) if max(x['size']) < 0.25 else ('light', 0.03)
            elif abs(nz) < 0.3 and x['kind'] in ceiling_kinds:
                x['kind'], x['stand'] = 'panel', 0.015
    fixtures = [x for x in fixtures if allowed(x)]
    print(f'{n0 - len(fixtures)} of {n0} fixtures dropped (wrong surface for their kind or inside a door / window)')
    v, f, _ = read_glb(WEB / a.capture / a.shell)
    # what LiDAR measured well (stands out far more than the prior's depth: an air conditioner) keeps its scan
    vc = v[f].mean(1)
    def measured(x):
        c, n = np.array(x['centre'], float), np.array(x['normal'], float)
        al, up = np.array(x['along'], float), np.array(x['up'], float)
        r = vc - c
        inside = (np.abs(r @ al) < x['size'][0] / 2) & (np.abs(r @ up) < x['size'][1] / 2) & (np.abs(r @ n) < 0.4)
        return inside.any() and np.percentile(r[inside] @ n, 90) > 3 * x['stand'] + 0.02
    m0 = len(fixtures)
    fixtures = [x for x in fixtures if not measured(x)]
    print(f'{m0 - len(fixtures)} fixtures left to the scan (LiDAR measured them standing well out)')
    # ---- installed square to the room: nobody fits a socket askew. A wall fixture's face is vertical with its edges
    # level / plumb, and its wall's direction snaps to the room's (RoomPlan walls, within 12 deg); a ceiling or floor
    # fixture faces straight down / up with its edges along the room's walls. A baseboard stands on the floor.
    source = Path(json.loads((SCENES / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    yaws = []
    for w_ in json.loads((source / 'roomplan.json').read_text()).get('walls', []):
        M = np.array(w_['transform']).reshape(4, 4).T
        d = M[:3, 0]                                          # the wall's length axis, ARKit -> world (x, -z, y)
        yaws.append(np.arctan2(-d[2], d[0]) % (np.pi / 2))
    yaw0 = float(np.angle(np.mean(np.exp(4j * np.array(yaws))))) / 4 if yaws else 0.0
    floor_z = float(np.percentile(v[:, 2], 1))

    def snap_yaw(t):
        k = np.round((t - yaw0) / (np.pi / 2))
        s = yaw0 + k * np.pi / 2
        return s if abs(t - s) < np.radians(12) else t
    for x in fixtures:
        n, al = np.array(x['normal'], float), np.array(x['along'], float)
        if abs(n[2]) < 0.5:
            t = snap_yaw(np.arctan2(n[1], n[0]))
            n = np.array([np.cos(t), np.sin(t), 0.0])
            up = np.array([0, 0, 1.0])
        else:
            n = np.array([0, 0, -1.0 if n[2] < 0 else 1.0])
            t = snap_yaw(np.arctan2(al[1], al[0]))
            al = np.array([np.cos(t), np.sin(t), 0.0])
            up = np.cross(n, al)
        al = np.cross(up, n)
        al /= np.linalg.norm(al)
        x['normal'], x['along'], x['up'] = n.tolist(), al.tolist(), (up / np.linalg.norm(up)).tolist()
        if x['kind'] == 'baseboard':
            h = float(np.clip(x['size'][1], 0.06, 0.12))
            x['size'] = [x['size'][0], h]
            c = np.array(x['centre'], float)
            c[2] = floor_z + h / 2                            # standing on the floor, no gap under it
            x['centre'] = c.tolist()
    # ---- one thing found under several words (a socket also as a switch and a panel): the smallest face keeps the place
    fixtures.sort(key=lambda x: x['size'][0] * x['size'][1])
    kept = []
    for x in fixtures:
        c = np.array(x['centre'])
        if x['kind'] == 'baseboard' or all(k_['kind'] == 'baseboard' or np.linalg.norm(c - np.array(k_['centre'])) > 0.6 * max(max(k_['size']), max(x['size']))
                                           for k_ in kept):
            kept.append(x)
    print(f'{len(fixtures) - len(kept)} duplicates dropped; room yaw {np.degrees(yaw0):.1f} deg, floor {floor_z:.3f} m')
    fixtures = kept
    centres = v[f].mean(1)
    gone, added, *_ = boxes(fixtures, centres, lambda p: np.full((len(p), 3), 180.0))   # (the third: fixtures left out)
    vs, fs, off = [v], [f[~gone]], len(v)
    for bv, bf, _ in added:
        vs.append(bv), fs.append(bf + off)
        off += len(bv)
    V, Fc = np.concatenate(vs).astype(np.float32), np.concatenate(fs).astype(np.int32)
    write_glb(WEB / a.capture / a.out, V, Fc, np.full((len(V), 3), 180.0))
    kinds = {}
    for x in fixtures:
        kinds[x.get('kind', '?')] = kinds.get(x.get('kind', '?'), 0) + 1
    print(f'{len(fixtures)} fixtures {kinds}: {int(gone.sum())} shell triangles replaced by {sum(len(b[1]) for b in added)} -> {a.out}')


def main_opening_clear():
    ap = argparse.ArgumentParser(); ap.add_argument('room'); ap.add_argument('out'); ap.add_argument('--roomplan', required=True)
    ap.add_argument('--kinds', default='openings', help='comma list of RoomPlan keys whose rectangles stay open')
    ap.add_argument('--pick', default='', help="only these, e.g. doors:0 - a closed door taken out (its leaf is a measured surface: "
                    "everything within --depth of its plane inside its frame goes, not only flat faces)")
    ap.add_argument('--depth', type=float, default=0.03)
    a = ap.parse_args()
    rp = json.load(open(a.roomplan))
    try:
        v, f, uv, piece, texs = load_mesh(a.room); piece = np.asarray(piece); vc = None
    except Exception:
        from .util import read_glb, write_glb
        v, f, vc = read_glb(a.room); v = np.asarray(v, np.float64); f = np.asarray(f, np.int64); texs = []
    c = v[f].mean(1); n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ca = np.c_[c[:, 0], c[:, 2], -c[:, 1], np.ones(len(c))]                   # the room's Z-up world -> ARKit
    na = np.c_[n[:, 0], n[:, 2], -n[:, 1]]
    drop = np.zeros(len(f), bool)
    picks = [(p.split(':')[0], int(p.split(':')[1])) for p in a.pick.split(',') if p]
    for key, o in ([(k_, rp[k_][i_]) for k_, i_ in picks] if picks else [(k_, o_) for k_ in a.kinds.split(',') for o_ in rp.get(k_, [])]):
        if True:
            Mi = np.linalg.inv(np.array(o['transform']).reshape(4, 4).T); w, h = o['dimensions'][:2]
            lo = ca @ Mi.T; ln = na @ Mi[:3, :3].T
            d = (np.abs(lo[:, 0]) < w / 2 - 0.02) & (np.abs(lo[:, 1]) < h / 2 - 0.02) & (np.abs(lo[:, 2]) < a.depth)
            # a step or a sill in the opening is real: faces under the higher of the two floors beside it stay (a stage
            # 30 cm up behind its 5.7 m opening keeps its front)
            side = (np.abs(lo[:, 0]) < w / 2) & (np.abs(lo[:, 2]) > 0.1) & (np.abs(lo[:, 2]) < 1.0) & (na[:, 1] > 0.9)   # ARKit y up
            if side.any():
                yb = lo[:, 1] + h / 2                                          # height above the opening's bottom
                ups = yb[side & (yb < 0.8)]
                if len(ups) > 50:
                    top = float(np.percentile(ups, 95))
                    kept = int((d & (yb < top + 0.02)).sum()); d &= yb >= top + 0.02
                    if kept: print(f'  {kept:,} faces under the higher floor beside it ({top * 100:.0f} cm up) kept', flush=True)
            if not picks:
                d &= np.abs(ln[:, 2]) > 0.9                                   # a wide opening: only the flat fill across it
            print(f'{key[:-1]} {w:.2f} x {h:.2f} m: {int(d.sum()):,} flat faces across it dropped')
            drop |= d
    if vc is not None:
        keep = ~drop; u, inv = np.unique(f[keep], return_inverse=True)
        write_glb(a.out, v[u], inv.reshape(-1, 3), np.asarray(vc)[u]); print(f'-> {a.out}'); sys.exit(0)
    parts = []
    for k, t in enumerate(texs):
        s = (piece == k) & ~drop
        if not s.any():
            continue
        u, inv = np.unique(f[s], return_inverse=True)
        ok, buf = cv2.imencode('.jpg', cv2.cvtColor((np.clip(t[..., :3], 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        parts.append((v[u], inv.reshape(-1, 3), uv[u], buf.tobytes()))
    write_glb_multi(a.out, parts, mime='image/jpeg')
    print(f'-> {a.out}')


def main_zone_clear():
    room, out = sys.argv[1], sys.argv[2]
    CJ = json.load(open(f"{ART}/web/pointmesh/{os.environ['CAPTURE']}/collision.json"))
    try:
        v, f, uv, piece, texs = load_mesh(room); vc = None
    except Exception:
        from .util import read_glb, write_glb
        v, f, vc = read_glb(room); v = np.asarray(v, np.float64); f = np.asarray(f, np.int64); texs = []; piece = np.zeros(len(f), int)
    c = v[f].mean(1); n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    par = np.zeros(len(c), bool)
    for w in CJ['walls']:
        a = np.array(w['a']); b = np.array(w['b']); ab = b - a; t_ = np.clip(((c[:, :2] - a) @ ab) / (ab @ ab), 0, 1)
        dw = np.linalg.norm(c[:, :2] - a - t_[:, None] * ab, axis=1) - w['thickness'] / 2
        nrm = np.array([-ab[1], ab[0], 0]) / np.linalg.norm(ab)
        par |= (np.abs(dw) < float(os.environ.get('ZC_WALL_TOL', 0.025))) & (np.abs(n @ nrm) > 0.9)   # ZC_WALL_TOL: a wall
    par |= ((np.abs(c[:, 2] - CJ['floor_z']) < 0.025) | (np.abs(c[:, 2] - CJ['ceiling_z']) < 0.025)) & (np.abs(n[:, 2]) > 0.9)
    inb = np.zeros(len(c), bool); allx = np.zeros(len(c), bool); stand = np.zeros(len(c), bool)       # obbx: everything in the box goes (wall layers too)
    for z in sys.argv[3:]:
        if z.startswith('obbx:'):
            pid, *rest = z[5:].split(','); pad = float(rest[0]) if rest else 0.03; up = float(rest[1]) if len(rest) > 1 else 0.0
            it = next(x for x in CJ['furniture'] if x['id'] == pid); ob = it['obb']; y = np.radians(ob['yaw_deg'])
            R = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]); l = (c - np.array(ob['center'])) @ R
            hz = np.array(ob['size']) / 2 + pad; l[:, 2] -= up / 2; hz[2] += up / 2
            allx |= np.all(np.abs(l) <= hz, 1)
            continue
        if z.startswith('box:'):
            B = [float(t) for t in z[4:].split(',')]
            inb |= (c[:, 0] >= B[0]) & (c[:, 0] <= B[1]) & (c[:, 1] >= B[2]) & (c[:, 1] <= B[3]) & (c[:, 2] >= B[4]) & (c[:, 2] <= B[5])
        elif z.startswith('obb:'):
            pid, *rest = z[4:].split(','); pad = float(rest[0]) if rest else 0.03; up = float(rest[1]) if len(rest) > 1 else 0.0
            it = next(x for x in CJ['furniture'] if x['id'] == pid); ob = it['obb']; y = np.radians(ob['yaw_deg'])
            R = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]]); l = (c - np.array(ob['center'])) @ R
            hz = np.array(ob['size']) / 2 + pad; l[:, 2] -= up / 2; hz[2] += up / 2     # up: the box grown upward (a headboard above it)
            inb |= np.all(np.abs(l) <= hz, 1)
            z0_ = ob['center'][2] - ob['size'][2] / 2                          # what the piece stands on stays (a stage's floor
            stand |= np.all(np.abs(l) <= hz, 1) & (n[:, 2] > 0.9) & (np.abs(c[:, 2] - z0_) < 0.04)   # under the lectern)
    flat_fc = ((np.abs(c[:, 2] - CJ['floor_z']) < 0.025) | (np.abs(c[:, 2] - CJ['ceiling_z']) < 0.025)) & (np.abs(n[:, 2]) > 0.9)
    drop = (inb & ~par & ~stand) | (allx & ~flat_fc)
    if vc is not None:
        keep = ~drop; u, inv = np.unique(f[keep], return_inverse=True)
        write_glb(out, v[u], inv.reshape(-1, 3), np.asarray(vc)[u])
        print(f'{int(drop.sum()):,} faces off the planes in the box removed ({int((inb & par).sum()):,} plane faces kept) -> {out}'); sys.exit(0)
    parts = []
    for k, t in enumerate(texs):
        s = (np.asarray(piece) == k) & ~drop
        if s.any():
            u, inv = np.unique(f[s], return_inverse=True)
            ok, buf = cv2.imencode('.jpg', cv2.cvtColor((np.clip(t[..., :3], 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
            parts.append((v[u], inv.reshape(-1, 3), uv[u], buf.tobytes()))
    write_glb_multi(out, parts, mime='image/jpeg')
    print(f'{int(drop.sum()):,} faces off the planes in the box removed ({int((inb & par).sum()):,} plane faces kept) -> {out}')


COMMANDS = {'depth_consistency': main_depth_consistency, 'tsdf_gpu': main_tsdf_gpu, 'shell_holes': main_shell_holes, 'shell_floating': main_shell_floating, 'shell_planar': main_shell_planar, 'shell_declutter': main_shell_declutter, 'shell_split': main_shell_split, 'shell_crumbs': main_shell_crumbs, 'fixture_lift': main_fixture_lift, 'shell_fixtures': main_shell_fixtures, 'opening_clear': main_opening_clear, 'zone_clear': main_zone_clear}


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
