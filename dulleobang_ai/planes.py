"""Stage 3, geometry: the room's flat surfaces as clean geometry. The stage (a raised level) is found or not, every
RoomPlan wall becomes a grid cut exactly at its doors / windows / openings with jambs, the floor and the stage become
flat surfaces, and the scanned faces they replace are taken out.

    python -m dulleobang_ai.planes stage_box | room_planes | planes_merge [args]
"""
from pathlib import Path
import argparse
import json
import os
import sys

from scipy import ndimage
from scipy.spatial import cKDTree
import cv2
import numpy as np
import trimesh

from .util import write_glb, read_parts, store_dir, write_version, triangles_of

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


WEB = Path(ART + '/web/pointmesh')
def levels(cen, n, a):
    """the floor (most floor area) and the stage (most area 15-60 cm above it)"""
    up = np.abs(n[:, 2]) > 0.9
    z, w = cen[up, 2], a[up]
    low = z < np.percentile(z, 50)
    h, e = np.histogram(z[low], bins=np.arange(z[low].min(), z[low].min() + 0.8, 0.01), weights=w[low])
    zf = float(e[np.argmax(h)] + 0.005)
    band = (e[:-1] > zf + 0.15) & (e[:-1] < zf + 0.6)
    zs = float(e[:-1][band][np.argmax(h[band])] + 0.005)
    return zf, zs
def main_stage_riser():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--glb', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--close', type=int, default=0, help='cells: notches in the stage top narrower than 2x this are closed')
    ap.add_argument('--need-floor', type=int, default=0, help='1: a strip only where floor is within 30 cm beyond the edge')
    ap.add_argument('--straight', type=int, default=0, help='1: straight strips under the simplified outline (no cell stairs)')
    ap.add_argument('--cell', type=float, default=0.05); ap.add_argument('--seg', type=float, default=0.05)
    a = ap.parse_args()
    W = WEB / a.capture
    P = read_parts(W / a.glb, store_dir(a.capture))[0]
    T = np.concatenate([p[0][p[1]] for p in P]).astype(np.float64)
    cen = T.mean(1); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); ar = np.linalg.norm(n, axis=1); n /= np.maximum(ar[:, None], 1e-12)
    zf, zs = levels(cen, n, ar)
    up = np.abs(n[:, 2]) > 0.9
    lo = cen[:, :2].min(0) - 0.5; G = ((cen[:, :2] - lo) / a.cell).astype(int); sh = G.max(0) + 3

    def occ(z):
        m = np.zeros(sh, np.uint8); s = up & (np.abs(cen[:, 2] - z) < 0.04); m[G[s, 0], G[s, 1]] = 1
        return ndimage.binary_closing(m, iterations=2)
    stage = ndimage.binary_opening(occ(zs), iterations=2)
    lab, nl = ndimage.label(stage)
    if nl == 0:
        raise SystemExit('no stage found')
    sizes = ndimage.sum(stage, lab, range(1, nl + 1))
    stage = lab == (1 + int(np.argmax(sizes)))                       # the stage: its largest connected top
    stage = ndimage.binary_fill_holes(stage)
    if a.close:                                                      # notches (a removed lectern's footprint) closed: the outline is the stage's own
        stage = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(stage, a.close), iterations=a.close)[a.close:-a.close, a.close:-a.close])
    floor = ndimage.binary_dilation(occ(zf), iterations=1)
    cs, _ = cv2.findContours(stage.astype(np.uint8).T.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 2.0 if a.straight else 1.0, True)[:, 0, :].astype(np.float64)   # (x cell, y cell) - transposed back below
    pts = lo + (c + 0.5) * a.cell
    cx, cy = pts.mean(0)
    src = Path(json.loads((Path(ART + '/scenes') / f'{a.capture}_960_rgbd/scene.json').read_text())['source'])
    rp = json.loads((src / 'roomplan.json').read_text())
    A_ = np.eye(4); A_[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    walls = []
    for w_ in rp.get('walls', []):
        M = A_ @ np.array(w_['transform']).reshape(4, 4).T; wn = M[:3, 2] / np.linalg.norm(M[:3, 2])
        walls.append((wn, -wn @ M[:3, 3], np.linalg.inv(M), w_['dimensions'][0] / 2))
    V, F, edges, length = [], [], [], 0.0
    gap_cells = set()
    if a.straight:                                                   # the outline as straight segments, a strip under each
        c2 = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), 1.5, True)[:, 0, :] if False else c
        for i_ in range(len(pts)):
            p0, p1 = pts[i_], pts[(i_ + 1) % len(pts)]
            d = p1 - p0; L = np.linalg.norm(d)
            if L < 0.03:
                continue
            nrm = np.array([d[1], -d[0]]) / L
            mid = (p0 + p1) / 2
            if nrm @ (mid - [cx, cy]) < 0:
                nrm = -nrm
            reach = any(floor[tuple(np.clip((((mid + nrm * s_ * a.cell) - lo) / a.cell).astype(int), 0, np.array(sh) - 1))] for s_ in range(1, 7))
            wall = any(abs(np.r_[mid, (zf + zs) / 2] @ wn + wd) < 0.15 and abs(nrm @ wn[:2]) > 0.7 and abs((np.r_[mid, (zf + zs) / 2, 1.0] @ wi.T)[0]) < whw + 0.1
                       for wn, wd, wi, whw in walls)
            if wall or (a.need_floor and not reach):
                continue
            k = max(1, int(np.ceil(L / a.seg))); rows = 3; base = len(V)
            for t in np.linspace(0, 1, k + 1):
                q = p0 + d * t
                for z in np.linspace(zf, zs, rows + 1):
                    V.append([q[0], q[1], z])
            for jj in range(k):
                for r in range(rows):
                    v00 = base + jj * (rows + 1) + r; v01 = v00 + 1; v10 = v00 + rows + 1; v11 = v10 + 1
                    F += [[v00, v10, v11], [v00, v11, v01], [v00, v11, v10], [v00, v01, v11]]   # both sides
            edges.append([p0.tolist(), p1.tolist(), nrm.tolist()]); length += L
    else:
        # every side of a stage cell whose neighbour is floor gets the step (the same edge the step check measures);
        # runs of such sides along a row / column become one strip
        nx_, ny_ = stage.shape
        sides = []                                                       # (axis, fixed coordinate in cells, start, end, outward sign)
        for di, dj, axis in ((1, 0, 0), (-1, 0, 0), (0, 1, 1), (0, -1, 1)):
            def shift(m, s_):                                            # m shifted so cell (i,j) reads (i+s_*di, j+s_*dj)
                out_ = np.zeros_like(m)
                si = slice(max(0, -s_ * di), nx_ - max(0, s_ * di)); ti = slice(max(0, s_ * di), nx_ - max(0, -s_ * di))
                sj = slice(max(0, -s_ * dj), ny_ - max(0, s_ * dj)); tj = slice(max(0, s_ * dj), ny_ - max(0, -s_ * dj))
                out_[si, sj] = m[ti, tj]
                return out_
            nb = shift(stage, 1)
            reach = np.zeros_like(stage); gapc = []
            for s_ in (1, 2, 3):                                         # floor within 15 cm beyond the edge: a step there; the cells
                hit = shift(floor, s_) & ~reach                          # between it and the stage are a gap to floor over
                for g_ in range(1, s_):
                    gapc.append((hit & stage & ~nb, g_))
                reach |= hit
            edge = stage & ~nb & reach
            for gm, g_ in gapc:
                for i_, j_ in np.argwhere(gm):
                    gi, gj = i_ + g_ * di, j_ + g_ * dj
                    if 0 <= gi < nx_ and 0 <= gj < ny_ and not floor[gi, gj] and not stage[gi, gj]:
                        gap_cells.add((gi, gj))
            if axis == 0:                                                # sides at x = i + 0.5 +- 0.5, running along y
                for i_ in range(nx_):
                    js = np.nonzero(edge[i_])[0]
                    for run in np.split(js, np.nonzero(np.diff(js) > 1)[0] + 1) if len(js) else []:
                        sides.append((0, i_ + (1 if di > 0 else 0), run[0], run[-1] + 1, di))
            else:
                for j_ in range(ny_):
                    is_ = np.nonzero(edge[:, j_])[0]
                    for run in np.split(is_, np.nonzero(np.diff(is_) > 1)[0] + 1) if len(is_) else []:
                        sides.append((1, j_ + (1 if dj > 0 else 0), run[0], run[-1] + 1, dj))
        rows = 3
        for axis, fx, a0, a1, sgn in sides:
            if axis == 0:
                p0 = lo + np.array([fx, a0]) * a.cell; p1 = lo + np.array([fx, a1]) * a.cell
            else:
                p0 = lo + np.array([a0, fx]) * a.cell; p1 = lo + np.array([a1, fx]) * a.cell
            d = p1 - p0; L = np.linalg.norm(d)
            k = max(1, int(np.ceil(L / a.seg))); base = len(V)
            for t in np.linspace(0, 1, k + 1):
                q = p0 + d * t
                for z in np.linspace(zf, zs, rows + 1):
                    V.append([q[0], q[1], z])
            for j in range(k):
                for r in range(rows):
                    v00 = base + j * (rows + 1) + r; v01 = v00 + 1; v10 = v00 + rows + 1; v11 = v10 + 1
                    F += [[v00, v10, v11], [v00, v11, v01]]
            edges.append([p0.tolist(), p1.tolist(), sgn]); length += L
    for gi, gj in gap_cells:                                         # the floor in the gap between the step and the floor
        p = lo + np.array([gi, gj]) * a.cell; base = len(V)
        V += [[p[0], p[1], zf], [p[0] + a.cell, p[1], zf], [p[0] + a.cell, p[1] + a.cell, zf], [p[0], p[1] + a.cell, zf]]
        F += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    print(f'{len(gap_cells)} gap cells floored ({len(gap_cells) * a.cell ** 2:.2f} m2)')
    V = np.array(V, np.float32); F = np.array(F, np.uint32)
    write_glb(str(W / a.out), V, F, np.full((len(V), 3), 128))
    info = dict(floor=zf, stage=zs, edges=edges, length=length, outline=pts.tolist())
    (W / a.out).with_suffix('.json').write_text(json.dumps(info))
    print(f'floor {zf:.3f}, stage {zs:.3f} ({(zs - zf) * 100:.0f} cm); riser {length:.1f} m along {len(edges)} edges, '
          f'{len(F):,} faces -> {a.out}')


WEB = Path(ART + '/web/pointmesh'); SC = Path(ART + '/scenes')
A_ = np.eye(4); A_[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]          # ARKit (Y up) -> capture world (Z up)
def why_not(capture, stage, lo, cell, zf, zs, min_area):
    """None if the raised level is a stage, else why not: too small, too low or too high, or standing where RoomPlan saw
    a piece of furniture (a bed, a sofa, a table top the declutter left)"""
    area = float(stage.sum()) * cell * cell
    if area < min_area:
        return f'largest raised level {area:.1f} m2 < {min_area} m2'
    if not 0.12 <= zs - zf <= 0.8:
        return f'level {zs - zf:.2f} m above the floor'
    rp = json.loads((Path(json.loads((SC / f'{capture}_960_rgbd/scene.json').read_text())['source']) / 'roomplan.json').read_text())
    i, j = np.nonzero(stage); xy = lo + (np.c_[i, j] + 0.5) * cell; under = np.zeros(len(xy), bool)
    for o in rp.get('objects', []):
        M = A_ @ np.array(o['transform']).reshape(4, 4).T; h = np.array(o['dimensions']) / 2
        l = (np.c_[xy, np.full(len(xy), M[2, 3]), np.ones(len(xy))] @ np.linalg.inv(M).T)[:, :3]
        under |= (np.abs(l[:, 0]) < h[0]) & (np.abs(l[:, 2]) < h[2])
    if under.mean() > 0.3:
        return f'{under.mean() * 100:.0f} % of it under RoomPlan furniture'
    return None
def main_stage_box():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--glb', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cell', type=float, default=0.05); ap.add_argument('--close', type=int, default=8)
    ap.add_argument('--fill-box', action='append', default=[], help='cx,cy,sx,sy: an area made stage top (a removed lectern)')
    ap.add_argument('--map', default='', help='npz (stage, lo, cell): the stage top from LiDAR points')
    ap.add_argument('--ring', type=float, default=0.6); ap.add_argument('--extra', default='', help='more untextured faces (wall gaps) kept outside the stage')
    ap.add_argument('--find', type=int, default=0, help='1: only find the stage (any shell, textured or not) and write <out>.json; '
                    'a room without one gets "stage": null')
    ap.add_argument('--min-area', type=float, default=3.0, help='m2: a raised level smaller than this is furniture, not a stage')
    a = ap.parse_args()
    W = WEB / a.capture; st = store_dir(a.capture)
    if a.find:
        parts = []; T = triangles_of(W / a.glb)
    else:
        parts = read_parts(W / a.glb, st)[0]
        T = np.concatenate([p[0][p[1]] for p in parts]).astype(np.float64)
    cen = T.mean(1); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); ar = np.linalg.norm(n, axis=1); n /= np.maximum(ar[:, None], 1e-12)
    zf, zs = levels(cen, n, ar)
    up = np.abs(n[:, 2]) > 0.9
    lo = cen[:, :2].min(0) - 0.5; G = ((cen[:, :2] - lo) / a.cell).astype(int); sh = G.max(0) + 3

    def occ(z):
        m = np.zeros(sh, np.uint8); s = up & (np.abs(cen[:, 2] - z) < 0.04); m[G[s, 0], G[s, 1]] = 1
        return ndimage.binary_closing(m, iterations=2)
    stage = ndimage.binary_opening(occ(zs), iterations=2)
    lab, nl = ndimage.label(stage)
    stage = lab == (1 + int(np.argmax(ndimage.sum(stage, lab, range(1, nl + 1)))))
    if a.map:                                                        # the stage top as the LiDAR points draw it (the mesh's edge sags in)
        mp = np.load(a.map); stage = mp['stage'].copy(); lo = mp['lo']; assert abs(float(mp['cell']) - a.cell) < 1e-6
    for bx in a.fill_box:                                            # a removed object's footprint (the lectern) is stage top
        cx, cy, sx, sy = [float(t) for t in bx.split(',')]
        i0, j0 = ((np.array([cx - sx / 2, cy - sy / 2]) - lo) / a.cell).astype(int); i1, j1 = ((np.array([cx + sx / 2, cy + sy / 2]) - lo) / a.cell).astype(int) + 1
        stage[max(i0, 0):i1, max(j0, 0):j1] = True
    if a.find:
        found = why_not(a.capture, stage, lo, a.cell, zf, zs, a.min_area)
        if found:
            (W / f'{a.out}.json').write_text(json.dumps(dict(floor=zf, stage=None, outline=None, why=found)))
            print(f'floor {zf:.3f}: no stage ({found}) -> {a.out}.json'); return
    c_ = a.close
    stage = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(stage, c_), iterations=c_)[c_:-c_, c_:-c_])
    cs, _ = cv2.findContours(stage.astype(np.uint8).T.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 2.0, True)[:, 0, :].astype(np.float64)
    out = (lo + (c + 0.5) * a.cell).astype(np.float32)

    def sd(xy):                                                      # signed distance to the outline, + inside
        return np.array([cv2.pointPolygonTest(out, (float(x), float(y)), True) for x, y in xy])
    # cut: inside the outline (or within 8 cm of it), between 2 cm above the floor and 6 cm above the stage top
    new_parts, cut_n = [], 0
    bb0, bb1 = out.min(0) - 0.2, out.max(0) + 0.2
    for v, f, uv, h, mime in parts:
        cf = v[f].mean(1)
        cand = np.nonzero((cf[:, 0] > bb0[0]) & (cf[:, 0] < bb1[0]) & (cf[:, 1] > bb0[1]) & (cf[:, 1] < bb1[1])
                          & (cf[:, 2] > zf + 0.02) & (cf[:, 2] < zs + 0.06))[0]
        drop = np.zeros(len(f), bool)
        if len(cand):
            drop[cand] = sd(cf[cand, :2]) > -0.08
        low = np.nonzero((cf[:, 0] > bb0[0] - a.ring) & (cf[:, 0] < bb1[0] + a.ring) & (cf[:, 1] > bb0[1] - a.ring) & (cf[:, 1] < bb1[1] + a.ring)
                         & (cf[:, 2] > zf - 0.05) & (cf[:, 2] < zf + 0.10))[0]   # the floor ring (the scan's ramp up to the step): laid anew below
        if len(low):
            drop[low] |= sd(cf[low, :2]) > -a.ring
        cut_n += int(drop.sum())
        new_parts.append((v, f[~drop], uv, h, mime))
    if a.find:
        (W / f'{a.out}.json').write_text(json.dumps(dict(floor=zf, stage=zs, outline=out.tolist())))
        print(f'floor {zf:.3f}, stage {zs:.3f}, top {cv2.contourArea(out):.1f} m2 -> {a.out}.json'); return
    write_version(W / f'{a.out}_cut', new_parts, st, extras=dict(base=a.glb, cut=f'stage volume, {cut_n} faces'))
    # the box: top cells, risers
    V, F = [], []
    xs = np.arange(out[:, 0].min(), out[:, 0].max() + a.cell, a.cell); ys = np.arange(out[:, 1].min(), out[:, 1].max() + a.cell, a.cell)
    gx, gy = np.meshgrid(xs, ys, indexing='ij'); q = np.c_[gx.ravel(), gy.ravel()]
    inside = sd(q + a.cell / 2) > -a.cell * 0.5
    top_cells = 0
    for x, y in q[inside]:
        b = len(V); V += [[x, y, zs], [x + a.cell, y, zs], [x + a.cell, y + a.cell, zs], [x, y + a.cell, zs]]
        F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]; top_cells += 1
    length = 0.0; rows = max(2, int(np.ceil((zs - zf) / a.cell)))
    for i in range(len(out)):
        p0, p1 = out[i].astype(np.float64), out[(i + 1) % len(out)].astype(np.float64)
        d = p1 - p0; L = np.linalg.norm(d)
        if L < 0.02:
            continue
        k = max(1, int(np.ceil(L / a.cell))); b = len(V)
        for t in np.linspace(0, 1, k + 1):
            pp = p0 + d * t
            for z in np.linspace(zf, zs, rows + 1):
                V.append([pp[0], pp[1], z])
        for j in range(k):
            for r in range(rows):
                v00 = b + j * (rows + 1) + r; v01 = v00 + 1; v10 = v00 + rows + 1; v11 = v10 + 1
                F += [[v00, v10, v11], [v00, v11, v01], [v00, v11, v10], [v00, v01, v11]]
        length += L
    # the floor ring: cells near the outline, outside it, with no floor face
    fl = up & (np.abs(cen[:, 2] - zf) < 0.03)
    tree = cKDTree(np.concatenate([cen[fl, :2], T[fl, 0, :2], T[fl, 1, :2], T[fl, 2, :2]]))
    xs = np.arange(out[:, 0].min() - a.ring, out[:, 0].max() + a.ring, a.cell); ys = np.arange(out[:, 1].min() - a.ring, out[:, 1].max() + a.ring, a.cell)
    gx, gy = np.meshgrid(xs, ys, indexing='ij'); q = np.c_[gx.ravel(), gy.ravel()] + a.cell / 2
    s_ = sd(q); ring = (s_ < 0) & (s_ > -a.ring - 0.05)
    holes = q[ring]                                                  # the whole ring: its scan faces were cut above
    room_poly = W / 'room_poly.json'
    if room_poly.exists() and len(holes):
        rp = np.array(json.loads(room_poly.read_text()), np.float32)
        holes = holes[np.array([cv2.pointPolygonTest(rp, (float(x), float(y)), False) >= 0 for x, y in holes])]
    zr = zf + 0.001
    for x, y in holes - a.cell / 2:
        b = len(V); V += [[x, y, zr], [x + a.cell, y, zr], [x + a.cell, y + a.cell, zr], [x, y + a.cell, zr]]
        F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    if a.extra:                                                      # wall gaps etc., the ones outside the stage
        import trimesh
        m = trimesh.load(W / a.extra, force='mesh', process=False)
        keep = sd(m.triangles_center[:, :2]) < -0.08
        ff = m.faces[keep]; used = np.unique(ff); remap = -np.ones(len(m.vertices), int); remap[used] = np.arange(len(used)) + len(V)
        V += m.vertices[used].tolist(); F += remap[ff].tolist()
    V = np.array(V, np.float32); F = np.array(F, np.uint32)
    write_glb(str(W / f'{a.out}_box.glb'), V, F, np.full((len(V), 3), 128))
    info = dict(floor=zf, stage=zs, outline=out.tolist(), riser_length=length, top_cells=top_cells, floor_holes=int(len(holes)), cut=cut_n)
    (W / f'{a.out}.json').write_text(json.dumps(info))
    print(f'floor {zf:.3f}, stage {zs:.3f}; cut {cut_n:,} faces; top {top_cells * a.cell ** 2:.1f} m2, riser {length:.1f} m along '
          f'{len(out)} edges, {len(holes)} floor cells round it -> {a.out}_cut.glb, {a.out}_box.glb ({len(F):,} faces)')


WEB = Path(ART + '/web/pointmesh'); SC = Path(ART + '/scenes')
A_ = np.eye(4); A_[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
def rect_minus(r, holes):
    """axis-aligned rectangle (x0, y0, x1, y1) minus rectangles -> list of rectangles"""
    out = [r]
    for h in holes:
        nxt = []
        for (x0, y0, x1, y1) in out:
            hx0, hy0, hx1, hy1 = h
            if hx1 <= x0 or hx0 >= x1 or hy1 <= y0 or hy0 >= y1:
                nxt.append((x0, y0, x1, y1)); continue
            if hx0 > x0: nxt.append((x0, y0, hx0, y1))
            if hx1 < x1: nxt.append((hx1, y0, x1, y1))
            ix0, ix1 = max(x0, hx0), min(x1, hx1)
            if hy0 > y0: nxt.append((ix0, y0, ix1, hy0))
            if hy1 < y1: nxt.append((ix0, hy1, ix1, y1))
        out = [q for q in nxt if q[2] - q[0] > 1e-4 and q[3] - q[1] > 1e-4]
    return out
def main_room_planes():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--room', required=True); ap.add_argument('--stage', default='')
    ap.add_argument('--out', required=True); ap.add_argument('--cell', type=float, default=0.05); ap.add_argument('--floor-cell', type=float, default=0.10)
    a = ap.parse_args()
    W = WEB / a.capture
    rp = json.loads((Path(json.loads((SC / f'{a.capture}_960_rgbd/scene.json').read_text())['source']) / 'roomplan.json').read_text())
    T = triangles_of(W / a.room); cen = T.mean(1)
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    S = json.loads((W / a.stage).read_text()) if a.stage else None
    S = S if S and S.get('stage') is not None else None
    zf = S['floor'] if S else float(np.percentile(cen[nrm[:, 2] > 0.9, 2], 5))
    V, F, kind, info = [], [], [], {'walls': {}, 'openings': []}

    def quad(p00, p10, p11, p01, tag, both=True):
        b = len(V); V.extend([p00, p10, p11, p01]); F.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]); kind.extend([tag, tag])
        if both:
            F.extend([[b, b + 2, b + 1], [b, b + 3, b + 2]]); kind.extend([tag, tag])
    opens = []
    for key in ('doors', 'windows', 'openings'):
        for i, o in enumerate(rp.get(key, [])):
            opens.append((f'{key[:-1]}{i}', A_ @ np.array(o['transform']).reshape(4, 4).T, np.array(o['dimensions'][:2]) / 2, key))
    down = nrm[:, 2] < -0.8
    for k, w in enumerate(rp['walls']):
        M = A_ @ np.array(w['transform']).reshape(4, 4).T; Mi = np.linalg.inv(M); hw, hh = np.array(w['dimensions'][:2]) / 2
        l = (np.c_[cen, np.ones(len(cen))] @ Mi.T)[:, :3]
        par = np.abs(nrm @ (M[:3, 2] / np.linalg.norm(M[:3, 2]))) > 0.8
        on = (np.abs(l[:, 0]) < hw) & (np.abs(l[:, 1]) < hh) & (np.abs(l[:, 2]) < 0.10) & par
        off = float(np.median(l[on, 2])) if on.sum() > 50 else 0.0
        ceil = (np.abs(l[:, 0]) < hw - 0.1) & (l[:, 2] > -0.8) & (l[:, 2] < 0.8) & down & (cen[:, 2] > zf + 2.0)
        ztop = float(np.percentile(cen[ceil, 2], 50)) if ceil.sum() > 30 else float(M[2, 3] + hh)
        yb, yt = zf - M[2, 3], ztop - M[2, 3]                              # wall-local heights (local y is world z)
        holes = []
        for name, Mo, ho, key in opens:
            lo = (Mi @ Mo[:, 3])[:3]
            if abs(lo[2] - off) > 0.35 or abs(lo[0]) > hw + 0.1:
                continue
            h = (lo[0] - ho[0], lo[1] - ho[1], lo[0] + ho[0], lo[1] + ho[1]); holes.append(h)
            # the jamb: as deep as the leaf / frame behind the wall plane (0.12 m for an open opening)
            inner = (np.abs((np.c_[cen, np.ones(len(cen))] @ np.linalg.inv(Mo).T)[:, 0]) < ho[0] - 0.05) &\
                    (np.abs((np.c_[cen, np.ones(len(cen))] @ np.linalg.inv(Mo).T)[:, 1]) < ho[1] - 0.05) & par & (np.abs(l[:, 2] - off) < 0.35)
            dz = float(np.median(l[inner, 2]) - off) if (key != 'openings' and inner.sum() > 30) else -0.12
            dz = float(np.clip(dz, -0.25, 0.25)) if abs(dz) > 0.02 else -0.05
            z0, z1 = off, off + dz
            P = lambda x, y, z: (M @ np.array([x, y, z, 1.0]))[:3]
            sides = [((h[0], h[1]), (h[0], h[3])), ((h[2], h[1]), (h[2], h[3])), ((h[0], h[3]), (h[2], h[3]))]
            if key == 'windows':
                sides.append(((h[0], h[1]), (h[2], h[1])))
            for (xa, ya), (xb, yb_) in sides:
                L_ = np.hypot(xb - xa, yb_ - ya); nseg = max(1, int(np.ceil(L_ / a.cell)))
                for s in range(nseg):
                    t0, t1 = s / nseg, (s + 1) / nseg
                    pa = (xa + (xb - xa) * t0, ya + (yb_ - ya) * t0); pb = (xa + (xb - xa) * t1, ya + (yb_ - ya) * t1)
                    quad(P(*pa, z0), P(*pb, z0), P(*pb, z1), P(*pa, z1), f'jamb:{name}')
            info['openings'].append(dict(name=name, wall=k, depth=round(dz, 3)))
        n0 = len(F)
        xs = np.arange(-hw, hw - 1e-6, a.cell); ys = np.arange(yb, yt - 1e-6, a.cell)
        for x in xs:
            for y in ys:
                for (x0, y0, x1, y1) in rect_minus((x, y, min(x + a.cell, hw), min(y + a.cell, yt)), holes):
                    quad(*[(M @ np.array([px, py, off, 1.0]))[:3] for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], f'wall{k}')
        info['walls'][k] = dict(offset=round(off, 3), top=round(ztop, 3), faces=len(F) - n0)
    # the floor: RoomPlan's polygon, outside the stage; the stage: top cells + risers
    fl = rp['floors'][0]; Mf = A_ @ np.array(fl['transform']).reshape(4, 4).T; pc = np.array(fl['polygonCorners'])
    poly = (np.c_[pc, np.ones(len(pc))] @ Mf.T)[:, :2].astype(np.float32)
    st_out = np.array(S['outline'], np.float32) if S else None
    c = a.floor_cell; x0, y0 = poly.min(0); x1, y1 = poly.max(0); nf = 0
    for x in np.arange(x0, x1, c):
        for y in np.arange(y0, y1, c):
            ctr = (float(x + c / 2), float(y + c / 2))
            if cv2.pointPolygonTest(poly, ctr, True) < -0.02:
                continue
            if st_out is not None and cv2.pointPolygonTest(st_out, ctr, True) > 0.0:
                continue
            quad((x, y, zf), (x + c, y, zf), (x + c, y + c, zf), (x, y + c, zf), 'floor', both=False); nf += 1
    if S:
        zs = S['stage']
        for x in np.arange(st_out[:, 0].min(), st_out[:, 0].max(), c):
            for y in np.arange(st_out[:, 1].min(), st_out[:, 1].max(), c):
                if cv2.pointPolygonTest(st_out, (float(x + c / 2), float(y + c / 2)), True) > -c * 0.5:
                    quad((x, y, zs), (x + c, y, zs), (x + c, y + c, zs), (x, y + c, zs), 'stage', both=False)
        for i in range(len(st_out)):
            p0, p1 = st_out[i].astype(float), st_out[(i + 1) % len(st_out)].astype(float); L_ = np.linalg.norm(p1 - p0)
            nseg = max(1, int(np.ceil(L_ / a.cell)))
            for s in range(nseg):
                q0 = p0 + (p1 - p0) * s / nseg; q1 = p0 + (p1 - p0) * (s + 1) / nseg
                quad((*q0, zf), (*q1, zf), (*q1, zs), (*q0, zs), 'stage')
    V = np.array(V, np.float32); F = np.array(F, np.uint32)
    write_glb(str(W / f'{a.out}.glb'), V, F, np.full((len(V), 3), 128, np.uint8))
    info['kind_counts'] = {t: kind.count(t) for t in sorted(set(kind))}
    (W / f'{a.out}.json').write_text(json.dumps(dict(info=info, floor=zf), indent=1))
    np.save(W / f'{a.out}_kind.npy', np.array(kind))                   # per face: wall<k> / jamb:<opening> / floor / stage
    print(f'{len(F):,} faces: ' + ', '.join(f'{t} {n}' for t, n in info['kind_counts'].items() if not t.startswith('jamb'))
          + f'; jambs on {len(info["openings"])} openings -> {a.out}.glb')
    print('walls (offset, top):', {k: (v['offset'], v['top']) for k, v in info['walls'].items()})


WEB = Path(ART + '/web/pointmesh'); SC = Path(ART + '/scenes')
A_ = np.eye(4); A_[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]          # ARKit (Y up) -> capture world (Z up)
def demo(W, stem, removed, kept, planes, kind_file):
    import colorsys
    from .util import write_glb
    def put(tris, cols, name):
        V = tris.reshape(-1, 3).astype(np.float32); F = np.arange(len(V), dtype=np.uint32).reshape(-1, 3)
        write_glb(str(W / f'{stem}_{name}.glb'), V, F, np.repeat(cols, 3, axis=0).astype(np.uint8))
    put(removed, np.tile([225, 40, 40], (len(removed), 1)), 'removed')
    kinds = np.load(kind_file) if kind_file.exists() else np.array(['wall0'] * len(planes))
    col = np.zeros((len(planes), 3))
    for i, k in enumerate(kinds):
        if k.startswith('wall'):
            h = (int(k[4:]) * 0.618) % 1.0; col[i] = np.array(colorsys.hsv_to_rgb(h, 0.55, 0.95)) * 255
        elif k.startswith('jamb'):
            col[i] = [255, 215, 0]
        elif k == 'stage':
            col[i] = [255, 120, 30]
        else:
            col[i] = [150, 175, 205]
    put(np.concatenate([kept, planes]), np.concatenate([np.tile([200, 198, 194], (len(kept), 1)), col]), 'classes')
def main_planes_merge():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--room', required=True); ap.add_argument('--planes', required=True)
    ap.add_argument('--stage', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--front', type=float, default=0.15); ap.add_argument('--back', type=float, default=0.30)
    ap.add_argument('--any-front', type=float, default=0.10)
    ap.add_argument('--demo', default='', help='stem: also <stem>_removed.glb (the faces taken out, red) and <stem>_classes.glb '
                    '(kept scan grey, planes coloured by what they are) for the demo video')
    a = ap.parse_args()
    W = WEB / a.capture
    rp = json.loads((Path(json.loads((SC / f'{a.capture}_960_rgbd/scene.json').read_text())['source']) / 'roomplan.json').read_text())
    PJ = json.loads((W / f'{a.planes}.json').read_text()); S = json.loads((W / a.stage).read_text())
    zf = PJ['floor']; zs = S.get('stage'); outline = np.array(S['outline'], np.float32) if zs is not None else None
    fl = rp['floors'][0]; Mf = A_ @ np.array(fl['transform']).reshape(4, 4).T; pc = np.array(fl['polygonCorners'])
    poly = (np.c_[pc, np.ones(len(pc))] @ Mf.T)[:, :2].astype(np.float32)
    T = triangles_of(W / a.room); c = T.mean(1)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    hor = np.abs(n[:, 2]) > 0.9
    inside_open = np.zeros(len(T), bool)
    for key in ('doors', 'windows', 'openings'):
        for o in rp.get(key, []):
            Mi = np.linalg.inv(A_ @ np.array(o['transform']).reshape(4, 4).T); h = np.array(o['dimensions'][:2]) / 2 - 0.03
            l = (np.c_[c, np.ones(len(c))] @ Mi.T)[:, :3]
            inside_open |= (np.abs(l[:, 0]) < h[0]) & (np.abs(l[:, 1]) < h[1]) & (np.abs(l[:, 2]) < 0.5)
    drop = np.zeros(len(T), bool); cut = dict(wall=0, scraps=0, floor=0, stage=0)
    for k, w in enumerate(rp['walls']):
        M = A_ @ np.array(w['transform']).reshape(4, 4).T; hw = w['dimensions'][0] / 2
        info = PJ['info']['walls'].get(str(k), {}); off = info.get('offset', 0.0); top = info.get('top', M[2, 3] + w['dimensions'][1] / 2)
        nw = M[:3, 2] / np.linalg.norm(M[:3, 2]); l = (np.c_[c, np.ones(len(c))] @ np.linalg.inv(M).T)[:, :3]
        near = (np.abs(l[:, 0]) < hw + 0.03) & (l[:, 2] - off > -a.back) & (c[:, 2] > zf + 0.005) & (c[:, 2] < top + 0.05) & ~inside_open
        s = near & (l[:, 2] - off < a.front) & (np.abs(n @ nw) > 0.7)
        cut['wall'] += int((s & ~drop).sum()); drop |= s
        s = near & (l[:, 2] - off < a.any_front) & ~hor
        cut['scraps'] += int((s & ~drop).sum()); drop |= s
    box = (c[:, 0] > poly[:, 0].min() - 0.3) & (c[:, 0] < poly[:, 0].max() + 0.3) & (c[:, 1] > poly[:, 1].min() - 0.3) & (c[:, 1] < poly[:, 1].max() + 0.3)
    cand = np.nonzero(box & hor & (np.abs(c[:, 2] - zf) < 0.05) & ~drop)[0]
    if len(cand):
        s = np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), True) > -0.05 for x, y in c[cand, :2]])
        drop[cand[s]] = True; cut['floor'] = int(s.sum())
    if zs is not None:
        cand = np.nonzero(box & (c[:, 2] > zf - 0.02) & (c[:, 2] < zs + 0.05) & ~drop & ~inside_open)[0]
        if len(cand):
            sd = np.array([cv2.pointPolygonTest(outline, (float(x), float(y)), True) for x, y in c[cand, :2]])
            s = (sd > -0.10) & ((np.abs(c[cand, 2] - zs) < 0.05) | ~hor[cand])
            drop[cand[s]] = True; cut['stage'] = int(s.sum())
    kept = T[~drop]; planes = triangles_of(W / f'{a.planes}.glb')
    allt = np.concatenate([kept, planes]).astype(np.float32)
    mesh = trimesh.Trimesh(allt.reshape(-1, 3), np.arange(len(allt) * 3).reshape(-1, 3), process=False)
    mesh.merge_vertices(digits_vertex=5)
    from .util import write_glb
    write_glb(str(W / a.out), mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32), np.full((len(mesh.vertices), 3), 200, np.uint8))
    if a.demo:
        demo(W, a.demo, T[drop], kept, planes, W / f'{a.planes}_kind.npy')
    print(f"cut {cut}, kept {len(kept):,} scan faces, added {len(planes):,} plane faces -> {a.out} ({len(mesh.faces):,} faces)")


COMMANDS = {'stage_riser': main_stage_riser, 'stage_box': main_stage_box, 'room_planes': main_room_planes, 'planes_merge': main_planes_merge}


def main():
    """python -m dulleobang_ai.planes COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
