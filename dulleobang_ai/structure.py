"""Stage 7, structure: the textured room cleaned up: carved to the room, floating parts and debris removed, door
frames, the back of the walls closed, unseen markers filled, back-face duplicates removed; which doors open; the
collision data for the app.

    python -m dulleobang_ai.structure COMMAND [args]
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
import cv2
import numpy as np
import torch
import trimesh

from .common import load_mesh
from .shell import clutter_faces
from .util import write_glb_multi

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
def votes(capture, poses, cen, confidence=1, see_through=('mirror', 'glass')):
    """Per face centre: (violations, supports) over every photo."""
    bundle = SCENES / f'{capture}_960_rgbd' / 'capture'
    rows = json.loads((bundle / 'frames.json').read_text())
    masks = SCENES / f'{capture}_mesh/ws_scene/masks_sam3'
    z = np.load(poses)
    c2w, K960 = z['c2w'], z['K']
    dev = 'cuda'
    P = torch.from_numpy(cen).to(dev).double()
    viol = torch.zeros(len(cen), dtype=torch.int32, device=dev)
    supp = torch.zeros_like(viol)
    for i, row in enumerate(rows):
        d = cv2.imread(str(bundle / row['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        cf = cv2.imread(str(bundle / row['confidence']), cv2.IMREAD_UNCHANGED)
        d[(cf < confidence) | (d < 0.2) | (d > 6)] = 0
        for st in see_through:
            m = cv2.imread(str(masks / st / f'{i:04d}.png'), 0)
            if m is not None:
                d[cv2.resize(m, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST) > 127] = 0
        near = cv2.erode(np.where(d > 0, d, np.inf).astype(np.float32), np.ones((5, 5), np.uint8))
        near[~np.isfinite(near)] = 0
        valid5 = cv2.erode((d > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # a full 5x5 of returns
        s = d.shape[1] / 960.0
        w2c = torch.from_numpy(np.linalg.inv(c2w[i])).to(dev)
        X = P @ w2c[:3, :3].T + w2c[:3, 3]
        zc = X[:, 2]
        ok = zc > 0.25
        u = (K960[i][0, 0] * X[:, 0] / zc + K960[i][0, 2] + 0.5) * s - 0.5
        v = (K960[i][1, 1] * X[:, 1] / zc + K960[i][1, 2] + 0.5) * s - 0.5
        ui, vi = u.round().long(), v.round().long()
        ok &= (ui >= 0) & (ui < d.shape[1]) & (vi >= 0) & (vi < d.shape[0])
        idx = torch.nonzero(ok).squeeze(1)
        ui, vi, zz = ui[idx], vi[idx], zc[idx]
        nt = torch.from_numpy(near).to(dev)[vi, ui].double()
        dt = torch.from_numpy(d).to(dev)[vi, ui].double()
        vt = torch.from_numpy(valid5).to(dev)[vi, ui]
        tol = 0.05 + 0.03 * nt
        viol[idx] += (vt & (zz < nt - tol)).int()
        supp[idx] += ((dt > 0) & ((zz - dt).abs() < 0.05 + 0.03 * dt)).int()
    return viol.cpu().numpy(), supp.cpu().numpy()
def main_glb_carve():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--glb', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--poses', default=None)
    ap.add_argument('--min-viol', type=int, default=3)
    ap.add_argument('--ratio', type=float, default=2.0)
    a = ap.parse_args()
    t0 = time.time()
    W = WEB / a.capture
    poses = a.poses or str(SCENES / f'{a.capture}_960_rgbd/refine/refined_drop.npz')
    v, f, uv, piece, texs = load_mesh(W / a.glb)
    cen = v[f].mean(1)
    viol, supp = votes(a.capture, poses, cen)
    drop = (viol >= a.min_viol) & (viol > a.ratio * supp)
    ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    keep = ~drop
    parts = []
    for k, tex in enumerate(texs):
        sel = keep & (piece == k)
        if not sel.any():
            continue
        used, inv = np.unique(f[sel], return_inverse=True)
        ok, png = cv2.imencode('.png', cv2.cvtColor((np.clip(tex, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
        parts.append((v[used], inv.reshape(-1, 3), uv[used], png.tobytes()))
    write_glb_multi(W / a.out, parts)
    np.save(W / (Path(a.out).stem + '_carved_faces.npy'), cen[drop].astype(np.float32))
    print(f'{int(drop.sum()):,} of {len(f):,} faces ({ar[drop].sum():.2f} m2) seen through by the LiDAR, dropped -> {a.out}  {time.time() - t0:.0f}s')


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
def main_glb_floating():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--glb', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--area', type=float, default=0.15)
    ap.add_argument('--tiny', type=float, default=0.01)
    ap.add_argument('--touch', type=float, default=0.05)
    a = ap.parse_args()
    W = WEB / a.capture
    v, f, uv, piece, texs = load_mesh(W / a.glb)
    key = np.round(v / 0.001).astype(np.int64)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    weld = weld.ravel()
    fw = weld[f]
    m = trimesh.Trimesh(np.zeros((weld.max() + 1, 3)), fw, process=False)
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(f))
    ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    comp_area = np.bincount(lab, weights=ar)
    # touching the room: within --touch of the floor, ceiling or a RoomPlan wall plane
    floor, ceil = np.percentile(v[:, 2], 1), np.percentile(v[:, 2], 99)
    near = (np.abs(v[:, 2] - floor) < a.touch) | (np.abs(v[:, 2] - ceil) < a.touch)
    src = Path(json.loads((SCENES / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    rp = json.loads((src / 'roomplan.json').read_text())
    A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    vh = np.c_[v, np.ones(len(v))]
    for w in rp['walls']:
        Ti = np.linalg.inv(A @ np.array(w['transform']).reshape(4, 4).T); hh = np.array(w['dimensions']) / 2
        loc = vh @ Ti.T
        near |= (np.abs(loc[:, 2]) < a.touch) & (np.abs(loc[:, 0]) < hh[0] + 0.1)
    fnear = near[f].any(1)
    comp_touch = np.bincount(lab, weights=fnear.astype(float)) > 0
    drop_c = (comp_area < a.tiny) | ((comp_area < a.area) & ~comp_touch)
    drop = drop_c[lab]
    keep = ~drop
    parts = []
    for k, tex in enumerate(texs):
        sel = keep & (piece == k)
        if not sel.any():
            continue
        used, inv = np.unique(f[sel], return_inverse=True)
        ok, png = cv2.imencode('.png', cv2.cvtColor((np.clip(tex, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
        parts.append((v[used], inv.reshape(-1, 3), uv[used], png.tobytes()))
    write_glb_multi(W / a.out, parts)
    print(f'{int(drop_c.sum()):,} floating pieces, {int(drop.sum()):,} faces ({ar[drop].sum():.2f} m2) dropped -> {a.out}')


HERE = Path(__file__).resolve().parent
WEB = Path(ART + '/web/pointmesh')
SCENES = Path(ART + '/scenes')
def face_colour(v, f, uv, piece, texs, sel):
    out = np.zeros((len(sel), 3))
    for k, tex in enumerate(texs):
        s = sel[piece[sel] == k]
        if not len(s):
            continue
        t = uv[f[s]].mean(1)
        x = np.clip((t[:, 0] * tex.shape[1]).astype(int), 0, tex.shape[1] - 1); y = np.clip((t[:, 1] * tex.shape[0]).astype(int), 0, tex.shape[0] - 1)
        out[np.isin(sel, s)] = tex[y, x]
    return out
def split_plane(v, uv, f, piece, n, d, sel):
    """Triangles of sel that the plane n.x + d = 0 crosses are cut along it (uv interpolated): an opening cleared face
    by face then has a straight edge instead of the mesh's saw teeth."""
    s = v.astype(np.float64) @ n + d
    sf = s[f]; pos = sf > 0
    cross = sel & pos.any(1) & ~pos.all(1) & (np.abs(sf).min(1) >= 0)
    idx = np.flatnonzero(cross)
    if not len(idx):
        return v, uv, f, piece, sel
    P = pos[idx]
    lone = np.where(P.sum(1) == 1, np.argmax(P, 1), np.argmin(P, 1))           # the vertex alone on its side
    r = np.arange(len(idx))
    a = f[idx, lone]; b = f[idx, (lone + 1) % 3]; c = f[idx, (lone + 2) % 3]
    def cut(i, j):
        t = (s[i] / (s[i] - s[j]))[:, None]
        return v[i] + t * (v[j] - v[i]), uv[i] + t * (uv[j] - uv[i])
    pab, uab = cut(a, b); pac, uac = cut(a, c)
    nv = len(v); m = len(idx)
    iab = nv + r; iac = nv + m + r
    v2 = np.concatenate([v, pab.astype(v.dtype), pac.astype(v.dtype)]); uv2 = np.concatenate([uv, uab.astype(uv.dtype), uac.astype(uv.dtype)])
    newf = np.concatenate([np.stack([a, iab, iac], 1), np.stack([iab, b, c], 1), np.stack([iab, c, iac], 1)])
    keep = ~cross
    f2 = np.concatenate([f[keep], newf]); pc2 = np.concatenate([piece[keep], np.tile(piece[idx], 3)])
    sel2 = np.concatenate([sel[keep], np.ones(3 * m, bool)])
    return v2, uv2, f2, pc2, sel2
def main_door_frames():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--glb', required=True)
    ap.add_argument('--doors', required=True)
    ap.add_argument('--depth', type=float, default=0.30, help='m through the wall the opening is cleared')
    ap.add_argument('--jamb', type=float, default=0.12, help='m: jamb depth (the wall\'s thickness)')
    ap.add_argument('--frame', type=float, default=0.05, help='m: jamb / head face width seen from the room')
    ap.add_argument('--openings', default='', help='RoomPlan openings cleared and framed like doors (a fixed glass panel '
                    'beside a sliding door: LiDAR leaves shards there)')
    ap.add_argument('--windows', default='', help='window indices that get reveals: the niche from the wall plane back to the '
                    'glass (its depth measured on the scan behind the opening), in the wall colour round it')
    ap.add_argument('--painted', type=int, default=0, help='1: painted jambs / head / threshold slab (old); 0: the scan\'s own '
                    'frame kept with its photo texture, only what stands inside the opening (inset --inset) cleared')
    ap.add_argument('--inset', type=float, default=0.05)
    ap.add_argument('--threshold', type=int, default=1, help='0: no painted threshold slab (the scanned / rule floor shows)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    W = WEB / a.capture
    v, f, uv, piece, texs = load_mesh(W / a.glb)
    src = Path(json.loads((SCENES / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    rp = json.loads((src / 'roomplan.json').read_text())
    A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    floor = float(np.percentile(v[:, 2], 1))
    NV, NF, NC = [], [], []
    items = [('door', int(t)) for t in a.doors.split(',') if t] + [('opening', int(t)) for t in a.openings.split(',') if t]
    if not a.painted:                                             # cut the mesh along each opening's clearing edges first
        nf0 = len(f)
        for kind, di in items:
            d = rp['doors' if kind == 'door' else 'openings'][di]
            Ti = np.linalg.inv(A @ np.array(d['transform']).reshape(4, 4).T); hw, hh = np.array(d['dimensions'][:2]) / 2
            for ax, off in ((0, hw - a.inset), (0, -(hw - a.inset)), (1, hh - a.inset)):
                cen = v[f].mean(1); loc = cen @ Ti[:3, :3].T + Ti[:3, 3]
                near = (np.abs(loc[:, 0]) < hw + 0.3) & (np.abs(loc[:, 1]) < hh + 0.3) & (np.abs(loc[:, 2]) < a.depth + 0.05)
                v, uv, f, piece, _ = split_plane(v, uv, f, piece, Ti[ax, :3].astype(np.float64), float(Ti[ax, 3]) - off, near)
        print(f'openings cut along their edges: {nf0:,} -> {len(f):,} faces', flush=True)
    cen = v[f].mean(1)
    drop = np.zeros(len(f), bool)
    for kind, di in items:
        d = rp['doors' if kind == 'door' else 'openings'][di]
        M = A @ np.array(d['transform']).reshape(4, 4).T; Ti = np.linalg.inv(M)
        hw, hh = np.array(d['dimensions'][:2]) / 2
        loc = cen @ Ti[:3, :3].T + Ti[:3, 3]
        if a.painted:
            inside = (np.abs(loc[:, 0]) < hw + 0.02) & (np.abs(loc[:, 1]) < hh + 0.02) & (np.abs(loc[:, 2]) < a.depth) & (cen[:, 2] > floor + 0.02)
        else:                                                      # the opening's inside only: the frame stays as scanned
            inside = (np.abs(loc[:, 0]) < hw - a.inset) & (np.abs(loc[:, 1]) < hh - a.inset) & (np.abs(loc[:, 2]) < a.depth) & (cen[:, 2] > floor + 0.03)
            drop |= inside
            print(f'{kind} {di}: {int(inside.sum()):,} faces inside the opening cleared, frame kept as scanned', flush=True)
            continue
        ring = (np.abs(loc[:, 2]) < a.depth) & (cen[:, 2] > floor + 0.05) & (
            ((np.abs(np.abs(loc[:, 0]) - hw) < 0.04) & (np.abs(loc[:, 1]) < hh)) | ((np.abs(loc[:, 1] - hh) < 0.04) & (np.abs(loc[:, 0]) < hw)))
        cols = face_colour(v, f, uv, piece, texs, np.flatnonzero(ring))
        lum = cols.mean(1) if len(cols) else np.array([0.3])
        col = np.median(cols[lum < np.percentile(lum, 50)], 0) if len(cols) > 20 else np.array([0.29, 0.31, 0.34])
        drop |= inside
        # jambs and head: boxes of --frame x --depth*2 along the opening's edges (door frame local: x across, y up, z out)
        t, dz = a.frame, a.jamb * 0.5
        y0 = (floor - M[2, 3]) if abs(M[2, 1]) > 0.9 else -hh                 # down to the floor
        boxes = [((-hw - t, -hw), (y0, hh + t)), ((hw, hw + t), (y0, hh + t)), ((-hw - t, hw + t), (hh, hh + t))]
        for (x0, x1), (ya, yb) in boxes:
            corners = np.array([[x, y, z] for x in (x0, x1) for y in (ya, yb) for z in (-dz, dz)])
            P = corners @ M[:3, :3].T + M[:3, 3]
            base = sum(len(x) for x in NV)
            quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            NV.append(P); NC.append(np.repeat(col[None], 8, 0))
            NF.append(np.array([[base + q[0], base + q[1], base + q[2]] for q in quads] + [[base + q[0], base + q[2], base + q[3]] for q in quads]))
        # the threshold: a floor slab through the opening (the step or the floor the clearing took), floor coloured
        if not a.threshold:
            print(f'{kind} {di}: {int(inside.sum()):,} scan faces cleared, frame colour {np.round(col * 255).astype(int)}, no threshold slab', flush=True)
            continue
        thr = (np.abs(loc[:, 0]) < hw + 0.3) & (np.abs(loc[:, 2]) < 0.6) & (np.abs(cen[:, 2] - floor) < 0.06) & ~inside
        tc = face_colour(v, f, uv, piece, texs, np.flatnonzero(thr))
        fcol = np.median(tc, 0) if len(tc) > 20 else np.array([0.75, 0.72, 0.66])
        zt = float(np.median(cen[thr, 2])) if thr.sum() > 20 else floor
        Q = np.array([[-hw, 0, -a.depth], [hw, 0, -a.depth], [hw, 0, a.depth], [-hw, 0, a.depth]], float)
        P = Q[:, [0, 2]] @ np.stack([M[:3, 0], M[:3, 2]])                    # across and through, in the floor
        P = P + M[:3, 3]; P[:, 2] = zt + 0.002
        base = sum(len(x) for x in NV)
        NV.append(np.concatenate([P, P])); NC.append(np.repeat(fcol[None], 8, 0))
        NF.append(np.array([[base, base + 1, base + 2], [base, base + 2, base + 3], [base, base + 2, base + 1], [base, base + 3, base + 2]]))
        print(f'{kind} {di}: {int(inside.sum()):,} scan faces cleared, frame colour {np.round(col * 255).astype(int)}, threshold at {zt:+.3f}', flush=True)
    for wi in [int(t) for t in a.windows.split(',')] if a.windows else []:
        d = rp['windows'][wi]
        M = A @ np.array(d['transform']).reshape(4, 4).T; Ti = np.linalg.inv(M)
        hw, hh = np.array(d['dimensions'][:2]) / 2
        loc = cen @ Ti[:3, :3].T + Ti[:3, 3]
        # which side is the room: most of the mesh round the window
        near_ = (np.abs(loc[:, 0]) < hw + 1.0) & (np.abs(loc[:, 1]) < hh + 1.0) & (np.abs(loc[:, 2]) > 0.1) & (np.abs(loc[:, 2]) < 1.5)
        room = np.sign(np.median(loc[near_, 2])) if near_.any() else 1.0
        behind = (np.abs(loc[:, 0]) < hw - 0.05) & (np.abs(loc[:, 1]) < hh - 0.05) & (-room * loc[:, 2] > 0.03) & (-room * loc[:, 2] < 0.8)
        r = float(np.median(-room * loc[behind, 2])) if behind.sum() > 50 else 0.0
        if r < 0.04:
            print(f'window {wi}: no niche ({r * 100:.0f} cm)', flush=True)
            continue
        wall = (np.abs(loc[:, 2]) < 0.03) & (np.abs(loc[:, 0]) < hw + 0.25) & (np.abs(loc[:, 1]) < hh + 0.25) &\
            ~((np.abs(loc[:, 0]) < hw + 0.02) & (np.abs(loc[:, 1]) < hh + 0.02))
        cols = face_colour(v, f, uv, piece, texs, np.flatnonzero(wall))
        col = np.median(cols, 0) if len(cols) > 20 else np.array([0.85, 0.84, 0.82])
        z0, z1 = 0.0, -room * r
        sides = [((-hw, -hw), (-hh, hh)), ((hw, hw), (-hh, hh)), ((-hw, hw), (hh, hh)), ((-hw, hw), (-hh, -hh))]
        for (x0, x1), (ya, yb) in sides:
            if x0 == x1:
                Q = np.array([[x0, ya, z0], [x0, yb, z0], [x0, yb, z1], [x0, ya, z1]])
            else:
                Q = np.array([[x0, ya, z0], [x1, ya, z0], [x1, ya, z1], [x0, ya, z1]])
            P = Q @ M[:3, :3].T + M[:3, 3]
            base = sum(len(x) for x in NV)
            NV.append(np.concatenate([P, P[:4]])); NC.append(np.repeat(col[None], 8, 0))   # 8 verts per block (colour swatch)
            NF.append(np.array([[base, base + 1, base + 2], [base, base + 2, base + 3], [base, base + 2, base + 1], [base, base + 3, base + 2]]))
        print(f'window {wi}: niche {r * 100:.0f} cm deep, reveals in {np.round(col * 255).astype(int)}', flush=True)
    keep = ~drop
    parts = []
    for k, tex in enumerate(texs):
        sel = keep & (piece == k)
        if not sel.any():
            continue
        used, inv = np.unique(f[sel], return_inverse=True)
        ok, png = cv2.imencode('.png', cv2.cvtColor((np.clip(tex, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
        parts.append((v[used], inv.reshape(-1, 3), uv[used], png.tobytes()))
    if NV:                                                                  # one small texture per frame colour
        V = np.concatenate(NV).astype(np.float32); F_ = np.concatenate(NF); C = np.concatenate(NC)
        sw = np.zeros((4, 4 * len(NV), 3), np.float32)
        UV = np.zeros((len(V), 2), np.float32)
        for j in range(len(NV)):
            sw[:, 4 * j:4 * j + 4] = C[8 * j]
            UV[8 * j:8 * j + 8] = [(4 * j + 2) / sw.shape[1], 0.5]
        ok, png = cv2.imencode('.png', cv2.cvtColor((sw * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        parts.append((V, F_, UV, png.tobytes()))
    write_glb_multi(W / a.out, parts)
    print(f'{int(drop.sum()):,} faces out of the doorways -> {a.out}')


HERE = Path(__file__).resolve().parent
WEB = Path(ART + '/web/pointmesh')
SCENES = Path(ART + '/scenes')
def main_room_debris():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--glb', required=True)
    ap.add_argument('--low', type=float, default=0.5)
    ap.add_argument('--area', type=float, default=0.5)
    ap.add_argument('--clutter', default='clutter,things')
    ap.add_argument('--float-area', type=float, default=0.3)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    W = WEB / a.capture
    v, f, uv, piece, texs = load_mesh(W / a.glb)
    cen = v[f].mean(1)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); ar = np.linalg.norm(fn, axis=1) / 2
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    zs = cen[:, 2]; hz = np.abs(fn[:, 2]) > 0.9
    zf = float(np.median(zs[hz & (zs < np.percentile(zs, 10))]))
    zc = float(np.median(zs[hz & (zs > np.percentile(zs, 90))]))
    src = Path(json.loads((SCENES / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    rp = json.loads((src / 'roomplan.json').read_text())
    A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    ch = np.c_[cen, np.ones(len(cen))]
    planar = (hz & ((np.abs(zs - zf) < 0.02) | (np.abs(zs - zc) < 0.03)))
    near_wall = np.zeros(len(f), bool)
    for w in rp['walls']:
        Ti = np.linalg.inv(A @ np.array(w['transform']).reshape(4, 4).T); hh = np.array(w['dimensions']) / 2
        loc = ch @ Ti.T
        near_wall |= (np.abs(loc[:, 2]) < 0.03) & (np.abs(loc[:, 0]) < hh[0] + 0.05)
    watch = np.zeros(len(f), bool)
    for o in rp.get('windows', []) + rp.get('doors', []):
        Ti = np.linalg.inv(A @ np.array(o['transform']).reshape(4, 4).T); hh = np.array(o['dimensions'][:2]) / 2
        loc = (ch @ Ti.T)[:, :3]
        watch |= (np.abs(loc[:, 0]) < hh[0] + 0.12) & (np.abs(loc[:, 1]) < hh[1] + 0.12) & (np.abs(loc[:, 2]) < 0.5)
    other = ~planar & ~near_wall & ~watch
    # (a) loose bits low over the floor
    idx = np.flatnonzero(other & (zs < zf + a.low) & (zs > zf + 0.005))
    drop = np.zeros(len(f), bool)
    if len(idx):
        key = np.round(v / 1e-4).astype(np.int64)
        _, wv = np.unique(key, axis=0, return_inverse=True); wv = wv.ravel()
        r = np.repeat(np.arange(len(idx)), 3)
        g = coo_matrix((np.ones(len(r)), (r, wv[f[idx]].ravel())), shape=(len(idx), wv.max() + 1)).tocsr()
        nl, lab = connected_components(g @ g.T, directed=False)
        small = np.bincount(lab, ar[idx], nl) < a.area
        drop[idx[small[lab]]] = True
    print(f'(a) {int(drop.sum()):,} faces of loose bits on the floor', flush=True)
    # (c) small parts floating anywhere: touching neither floor, walls nor ceiling (a shower screen's shards)
    idx = np.flatnonzero(other & ~drop)
    if len(idx):
        key = np.round(v / 1e-4).astype(np.int64)
        _, wv = np.unique(key, axis=0, return_inverse=True); wv = wv.ravel()
        allidx = np.flatnonzero(~drop)
        r = np.repeat(np.arange(len(allidx)), 3)
        g = coo_matrix((np.ones(len(r)), (r, wv[f[allidx]].ravel())), shape=(len(allidx), wv.max() + 1)).tocsr()
        nl, lab = connected_components(g @ g.T, directed=False)
        anchored = np.bincount(lab, (planar | near_wall | watch)[allidx].astype(float), nl) > 0
        area_ = np.bincount(lab, ar[allidx], nl)
        fl = allidx[(~anchored[lab]) & (area_[lab] < a.float_area)]
        drop[fl] = True
        print(f'(c) {len(fl):,} faces of small parts floating free', flush=True)
    # (b) clutter masks on what is off the planes
    if a.clutter:
        fh = zs - zf
        fw = np.where(near_wall, 0.0, 1.0)
        in_open = np.zeros(len(v), bool)
        cl = clutter_faces(a.capture, v.astype(np.float64), f, a.clutter.split(','), fh, fw, in_open, rp, A)
        cl &= other
        drop |= cl
        print(f'(b) {int(cl.sum()):,} faces the clutter masks claim', flush=True)
    keep = ~drop
    parts = []
    for k, tex in enumerate(texs):
        sel = keep & (piece == k)
        if not sel.any():
            continue
        used, inv = np.unique(f[sel], return_inverse=True)
        ok, png = cv2.imencode('.png', cv2.cvtColor((np.clip(tex, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
        parts.append((v[used], inv.reshape(-1, 3), uv[used], png.tobytes()))
    write_glb_multi(W / a.out, parts)
    print(f'{int(drop.sum()):,} faces out ({ar[drop].sum():.2f} m2) -> {a.out}')


WEB = Path(ART + '/web/pointmesh')
SCENES = Path(ART + '/scenes')
BUILT_IN = {'sink', 'toilet', 'washerDryer', 'stove', 'oven', 'dishwasher', 'bathtub', 'fireplace'}
def main_collision_export():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--wall-thickness', type=float, default=0.10)
    ap.add_argument('--closet-fronts', type=int, default=1, choices=(0, 1, 2), help="1 (the default): a RoomPlan 'storage' box under 10 cm deep is a "
                    'closet front flat in the wall (RoomPlan gives a built-in closet\'s doors 3 cm of depth): movable false, like a built-in '
                    'piece; a shallow rack or a wall shelf that thin is locked with it. 0: every storage piece is movable. 2: as 1, and a '
                    'box under 10 cm across its width is a front too (the thin side given as its width, as repack_glb and app_export take '
                    'it; this changes the file 1 writes). What reads movable: publish_view.py marks those pieces builtin in '
                    'shell_view.json (run it after this script; --append refreshes the marks too), web/shell.html keeps builtin pieces ticked '
                    'in a --bare shell and draws their boxes red, and the app locks them in its move UI (docs/COLLISION_SPEC.md). What does '
                    'not: app_export.py (objects.json removable: its own test of the box and --fixed), structure_room.py (the BUILT_IN '
                    'categories only: a wall with nothing but a closet front against it is treated like any other), repack_glb.py --bare-top '
                    '(a flat piece by its box, whatever this switch)')
    a = ap.parse_args()
    W = WEB / a.capture
    src = Path(json.loads((SCENES / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    rp = json.loads((src / 'roomplan.json').read_text())
    A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    fj = json.loads((W / 'furniture.json').read_text())
    names = [r['name'] for r in fj] if isinstance(fj, list) else list(fj.get('placed', [])) + list(fj.get('scan', []))   # a list: publish_view's rows
    sv = json.loads((W / 'shell_view.json').read_text()) if (W / 'shell_view.json').exists() else {}
    # floor / ceiling: the RoomPlan walls' bottom and top (the shell agrees within a cm)
    zb, zt = [], []
    for w in rp['walls']:
        M = A @ np.array(w['transform']).reshape(4, 4).T; hh = w['dimensions'][1] / 2
        zb.append(M[2, 3] - hh); zt.append(M[2, 3] + hh)
    floor_z, ceil_z = float(np.median(zb)), float(np.median(zt))

    def seg(o):
        M = A @ np.array(o['transform']).reshape(4, 4).T; hw, hh = np.array(o['dimensions'][:2]) / 2
        a_, b_ = M[:3, 3] - M[:3, 0] * hw, M[:3, 3] + M[:3, 0] * hw
        return [round(float(a_[0]), 4), round(float(a_[1]), 4)], [round(float(b_[0]), 4), round(float(b_[1]), 4)],\
            round(float(M[2, 3] - hh), 4), round(float(M[2, 3] + hh), 4)
    walls = []
    for k, w in enumerate(rp['walls']):
        p0, p1, z0, z1 = seg(w)
        walls.append(dict(id=f'wall_{k}', a=p0, b=p1, thickness=a.wall_thickness, z0=z0, z1=z1))
    openings = []
    for kind, key in (('door', 'doors'), ('window', 'windows'), ('opening', 'openings')):
        for k, o in enumerate(rp.get(key, [])):
            p0, p1, z0, z1 = seg(o)
            openings.append(dict(id=f'{kind}_{k}', kind=kind, a=p0, b=p1, z0=z0, z1=z1, passable=kind != 'window'))
    # furniture: RoomPlan box axes by name
    boxes, cnt = {}, {}
    for o in rp['objects']:
        c_ = next(iter(o['category'])); cnt[c_] = cnt.get(c_, 0) + 1
        boxes[f'{c_}_{cnt[c_]}'] = (c_, A @ np.array(o['transform']).reshape(4, 4).T, np.array(o['dimensions']))
    furn = []
    for nm in names:
        g = W / 'furniture' / f'{nm}.glb'
        base = nm[:-5] if nm.endswith('_scan') else nm
        if not g.exists():
            continue
        if base not in boxes:                                              # a piece RoomPlan has no box for (a desk split out
            import cv2, trimesh                                            # of a cluster box, a clock, a stacked chair): its own
            gv = np.asarray(trimesh.load(g, force='mesh').vertices, np.float64)   # minimum-area rectangle seen from above
            (cx, cy), (w_, d_), ang = cv2.minAreaRect(gv[:, :2].astype(np.float32))
            t_ = np.radians(ang); zlo, zhi = np.percentile(gv[:, 2], [0.5, 99.5])
            Mg = np.eye(4); Mg[:3, 0] = [np.cos(t_), np.sin(t_), 0]; Mg[:3, 1] = [0, 0, 1]; Mg[:3, 2] = [-np.sin(t_), np.cos(t_), 0]
            Mg[:3, 3] = [cx, cy, (zlo + zhi) / 2]
            kind = 'table' if 'desk' in nm or 'table' in nm else 'chair' if any(k in nm for k in ('chair', 'seat', 'stack')) else 'item'
            boxes[base] = (kind, Mg, np.array([w_, zhi - zlo, d_]))
        cat, M, dims = boxes[base]
        try:
            v = load_mesh(g)[0].astype(np.float64)
        except Exception:                                                  # a generated model without UVs
            import trimesh
            v = np.asarray(trimesh.load(g, force='mesh').vertices, np.float64)
        Ti = np.linalg.inv(M)                                              # what rests on it may hang over, but the
        lb = v @ Ti[:3, :3].T + Ti[:3, 3]                                  # collider stays within 20 cm of its box
        v = v[np.all(np.abs(lb) <= dims / 2 + 0.2, 1)] if np.all(np.abs(lb) <= dims / 2 + 0.2, 1).sum() > 50 else v
        yaw_axis = M[:3, 0][:2] / max(np.linalg.norm(M[:3, 0][:2]), 1e-9)   # the box's own across axis, in plan
        yaw = float(np.degrees(np.arctan2(yaw_axis[1], yaw_axis[0])))
        R = np.array([[yaw_axis[0], -yaw_axis[1]], [yaw_axis[1], yaw_axis[0]]])
        # RoomPlan's measured box, grown to what the scan of the piece really occupies (a duvet over the edge, coats on
        # a rack); a piece stands on the floor only if its box's bottom is within 10 cm of it (a wall-hung basin, an
        # upper cabinet keep the space under them free)
        bc = M[:3, 3]; hx, hy, hz = dims[0] / 2, dims[2] / 2, dims[1] / 2       # across, depth, height (RoomPlan: w, h, d)
        loc = (v[:, :2] - bc[:2]) @ R
        lo = np.minimum(np.percentile(loc, 0.5, 0), [-hx, -hy]); hi = np.maximum(np.percentile(loc, 99.5, 0), [hx, hy])
        z0 = min(float(np.percentile(v[:, 2], 0.5)), bc[2] - hz); z1 = max(float(np.percentile(v[:, 2], 99.5)), bc[2] + hz)
        z0 = max(z0, floor_z)
        if bc[2] - hz < floor_z + 0.10:
            z0 = floor_z
        c2 = bc[:2] + ((lo + hi) / 2) @ R.T
        keep = np.all((loc >= lo) & (loc <= hi), 1)
        pts = v[keep][:, :2]
        hull = pts[ConvexHull(pts).vertices] if len(pts) > 3 else pts
        # a storage box thinner than 10 cm is a closet front flat in the wall (RoomPlan gives a built-in closet's doors 3 cm of
        front = a.closet_fronts and cat == 'storage' and (min(dims[0], dims[2]) if a.closet_fronts == 2 else dims[2]) < 0.10
        furn.append(dict(id=nm, label=cat, file=f'furniture/{nm}.glb', movable=cat not in BUILT_IN and not front,
                         obb=dict(center=[round(float(c2[0]), 4), round(float(c2[1]), 4), round((z0 + z1) / 2, 4)],
                                  size=[round(float(hi[0] - lo[0]), 4), round(float(hi[1] - lo[1]), 4), round(z1 - z0, 4)],
                                  yaw_deg=round(yaw, 2)),
                         footprint=[[round(float(x), 4), round(float(y), 4)] for x, y in hull],
                         z0=round(z0, 4), z1=round(z1, 4)))
    out = dict(version='1', units='meter', up_axis='z', frame='same as the room / furniture GLB files',
               to_y_up='(x, y, z) -> (x, z, -y)', floor_z=round(floor_z, 4), ceiling_z=round(ceil_z, 4),
               walls=walls, openings=openings, furniture=furn)
    (W / 'collision.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    if sv:                                                                  # the viewer finds it from shell_view.json
        sv['collision'] = 'collision.json'
        (W / 'shell_view.json').write_text(json.dumps(sv, ensure_ascii=False))
    print(f'collision.json: {len(walls)} walls, {len(openings)} openings, {len(furn)} pieces; floor {floor_z:+.3f} ceiling {ceil_z:+.3f}')
    for p in furn:
        print(f"  {p['id']:16s} {'movable ' if p['movable'] else 'built-in'} size {p['obb']['size']} yaw {p['obb']['yaw_deg']}")


COMMANDS = {'glb_carve': main_glb_carve, 'glb_floating': main_glb_floating, 'door_frames': main_door_frames, 'room_debris': main_room_debris, 'collision_export': main_collision_export}


def main():
    """python -m dulleobang_ai.structure COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
