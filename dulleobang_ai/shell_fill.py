"""Stage 3, geometry: holes in the floor and in RoomPlan walls closed at the measured height or depth (open3d).

    python -m dulleobang_ai.shell_fill shell_fill | wall_holes [args]
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time

from scipy.ndimage import binary_fill_holes, label
from scipy.spatial import cKDTree
import cv2
import numpy as np
import open3d as o3d

from .util import read_glb, write_glb

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


WEB = Path(ART + '/web/pointmesh')
SCENES = Path(ART + '/scenes')
def main_shell_fill():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', default='shell10mm_raw.glb')
    ap.add_argument('--cell', type=float, default=0.01)
    ap.add_argument('--band', type=float, default=0.4, help='floor vertices lie this far above the lowest floor')
    ap.add_argument('--seal', type=float, default=0.3, help='gaps in the floor edge up to this wide (m) are closed before finding interior holes')
    ap.add_argument('--max-hole', type=float, default=3.0, help='largest hole filled (m2)')
    ap.add_argument('--depth', type=int, default=11)
    ap.add_argument('--gap', type=float, default=0.005)
    ap.add_argument('--walls', type=int, default=0, help='1: parts of RoomPlan walls with no measured surface within '
                    '--wall-gap get a flat face on the wall plane (behind a masked TV, where the hole touches a window '
                    'opening and so is not a closed loop the hole filler would close)')
    ap.add_argument('--wall-gap', type=float, default=0.08)
    ap.add_argument('--panes', type=int, default=1, help='1: RoomPlan windows / doors become panes where LiDAR measured nothing (glass)')
    ap.add_argument('--out', default='shell10mm.glb')
    a = ap.parse_args()
    t0 = time.time()
    v, f, _ = read_glb(WEB / a.capture / a.mesh)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f.astype(np.int32)))
    mesh.compute_vertex_normals()
    n = np.asarray(mesh.vertex_normals)
    floor0 = np.percentile(v[:, 2], 1)
    up = (np.abs(n[:, 2]) > 0.9) & (v[:, 2] < floor0 + a.band)
    fv = v[up]
    lo = fv[:, :2].min(0) - 0.05
    ij = np.floor((fv[:, :2] - lo) / a.cell).astype(int)
    H, W = ij.max(0) + 2
    # median height per cell: sort by cell then take the middle element
    key = ij[:, 0] * W + ij[:, 1]
    o = np.lexsort((fv[:, 2], key))
    key, zs = key[o], fv[o, 2]
    u, start, cnt = np.unique(key, return_index=True, return_counts=True)
    med = zs[start + cnt // 2]
    hm = np.full(H * W, np.nan, np.float32)
    hm[u] = med
    hm = hm.reshape(H, W)
    # covered = some floor-level triangle lies over the cell (vertex occupancy has gaps between 1 cm vertices)
    band = v[f].max(1)[:, 2] < floor0 + a.band
    tri2 = ((v[f[band]][:, :, :2] - lo) / a.cell)[:, :, ::-1]               # (x, y) for cv2 = (column j, row i)
    cov = np.zeros((H, W), np.uint8)
    for t in np.round(tri2 * 4).astype(np.int32):                             # 2 fractional bits
        cv2.fillConvexPoly(cov, t, 1, lineType=cv2.LINE_8, shift=2)
    occ = cov.astype(bool)
    hm = np.where(np.isfinite(hm), hm, np.nan)
    # interior holes only: a small closing seals the grid gaps between vertices, then everything not reachable from
    # outside the floor is a hole (concave room corners stay outside, unlike a large closing)
    r = max(3, int(round(a.seal / a.cell)) | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    sealed = cv2.morphologyEx(occ.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    foot = binary_fill_holes(sealed)
    rp = Path(json.loads((SCENES / f'{a.capture}_960_rgbd/scene.json').read_text())['source']) / 'roomplan.json'
    if rp.exists():                                   # RoomPlan's floor polygon says what is inside the room
        poly = np.zeros((H, W), np.uint8)
        for fl in json.loads(rp.read_text()).get('floors', []):
            M = np.array(fl['transform']).reshape(4, 4).T                   # simd column-major
            c = np.c_[np.array(fl['polygonCorners']), np.ones(len(fl['polygonCorners']))] @ M.T
            xy = np.c_[c[:, 0], -c[:, 2]]                                  # ARKit (x, y up, z) -> bundle (x, -z) on the floor
            pts = np.round(((xy - lo) / a.cell)[:, ::-1] * 4).astype(np.int32)
            cv2.fillPoly(poly, [pts], 1, shift=2)
        poly = cv2.erode(poly, np.ones((3, 3), np.uint8)).astype(bool)
        foot = foot | poly
        print(f'RoomPlan floor polygon: {poly.sum() * a.cell ** 2:.2f} m2', flush=True)
    hole = foot & ~occ
    lab, nlab = label(hole)                                          # holes larger than `close` across stay open
    if nlab:
        size = np.bincount(lab.ravel())
        hole &= size[lab] * a.cell ** 2 <= a.max_hole
    known = np.isfinite(hm)
    # harmonic fill: unknown cells relax to the mean of their 4 neighbours, measured cells stay fixed, so a hole takes
    # the smoothest surface that meets the measured floor around it (cv2.inpaint mishandles float heights)
    zfill = np.where(known, hm, np.nanmedian(hm)).astype(np.float64)
    free = ~known
    for _ in range(3000):
        p_ = np.pad(zfill, 1, mode='edge')
        avg = 0.25 * (p_[:-2, 1:-1] + p_[2:, 1:-1] + p_[1:-1, :-2] + p_[1:-1, 2:])
        zfill[free] = avg[free]
    hi_, hj_ = np.nonzero(hole)
    prior = np.c_[(hi_ + 0.5) * a.cell + lo[0], (hj_ + 0.5) * a.cell + lo[1], zfill[hi_, hj_]]
    dbg = np.stack([occ * 255, hole * 255, foot * 120], -1).astype(np.uint8)
    cv2.imwrite(str(WEB / a.capture / (Path(a.out).stem + '_floormap.png')), dbg)
    print(f'floor cells {occ.sum()}  footprint {foot.sum()}  hole cells {hole.sum()} ({hole.sum() * a.cell ** 2:.2f} m2)  {time.time() - t0:.0f}s', flush=True)

    # grid patch: every hole cell (grown by one cell so the patch slightly overlaps the measured edge and leaves no crack)
    # becomes two triangles whose corners take the interpolated floor height
    grow = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & foot
    zc = np.where(known, hm, zfill)                                           # corner heights from cell centres
    zc = np.nan_to_num(zc, nan=float(np.nanmedian(hm)))
    gi, gj = np.nonzero(grow)
    corner = {}
    verts, tris = [], []
    def vid(i, j):
        if (i, j) not in corner:
            ii, jj = min(max(i, 0), H - 1), min(max(j, 0), W - 1)
            nb = zc[max(ii - 1, 0):ii + 1, max(jj - 1, 0):jj + 1]
            corner[(i, j)] = len(verts)
            verts.append((i * a.cell + lo[0], j * a.cell + lo[1], float(nb.mean())))
        return corner[(i, j)]
    for i, j in zip(gi, gj):
        p00, p10, p01, p11 = vid(i, j), vid(i + 1, j), vid(i, j + 1), vid(i + 1, j + 1)
        tris += [(p00, p10, p11), (p00, p11, p01)]
    piece = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.array(verts)), o3d.utility.Vector3iVector(np.array(tris, np.int32)))
    add = np.ones(len(tris), bool)
    out_mesh = mesh + piece
    if a.panes and rp.exists():
        # LiDAR passes through glass, so windows and glass doors are holes in the shell. Each RoomPlan window / door
        # rectangle becomes a pane, kept only where no measured surface lies within 3 cm (frames and sills stay as
        # measured). The bake paints it with what the photos saw through the glass.
        tree = cKDTree(v)
        added_panes = 0
        for kind in ('windows', 'doors'):
            for o in json.loads(rp.read_text()).get(kind, []):
                M = np.array(o['transform']).reshape(4, 4).T
                if kind == 'doors':                                      # an open doorway stays open: a pane only for glass
                    from .util import glass_share
                    P_ = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
                    gs = glass_share(a.capture, P_ @ M, np.array(o['dimensions'], float))
                    if gs < 0.3:
                        print(f'door {o["dimensions"][0]:.2f} x {o["dimensions"][1]:.2f} m: glass {gs:.2f}, left open', flush=True)
                        continue
                w_, h_ = o['dimensions'][0], o['dimensions'][1]
                nu, nv = max(2, int(w_ / a.cell)), max(2, int(h_ / a.cell))
                us, vs_ = np.linspace(-w_ / 2, w_ / 2, nu + 1), np.linspace(-h_ / 2, h_ / 2, nv + 1)
                gu, gv = np.meshgrid(us, vs_, indexing='ij')
                # a window set back in the wall (tsdf_gpu --recess cut it at its glass): the pane goes where the measured
                # surface behind the wall face is, not on the face (that would close the niche, reveals and sill)
                depth = 0.0
                Mi = np.linalg.inv(M)
                va = np.c_[v[:, 0], v[:, 2], -v[:, 1], np.ones(len(v))]          # bundle -> ARKit
                lv = va @ Mi.T
                inside = (np.abs(lv[:, 0]) < w_ / 2 - 0.08) & (np.abs(lv[:, 1]) < h_ / 2 - 0.08)
                behind = inside & (lv[:, 2] < -0.04) & (lv[:, 2] > -0.6)
                if inside.sum() > 200 and behind.sum() > 0.3 * inside.sum():
                    depth = float(np.median(lv[behind, 2]))
                    print(f'{kind[:-1]} {w_:.2f} x {h_:.2f} m: set {-depth * 100:.0f} cm back in the wall, the pane goes there', flush=True)
                loc = np.stack([gu.ravel(), gv.ravel(), np.full(gu.size, depth), np.ones(gu.size)], 1) @ M.T
                pv = np.c_[loc[:, 0], -loc[:, 2], loc[:, 1]]                      # ARKit -> bundle
                idx = np.arange(gu.size).reshape(nu + 1, nv + 1)
                q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
                centre = pv[q].mean(1)
                empty = tree.query(centre, k=1, workers=8)[0] > 0.03
                q = q[empty]
                tris_p = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
                pane = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(pv), o3d.utility.Vector3iVector(tris_p.astype(np.int32)))
                pane.remove_unreferenced_vertices()
                out_mesh += pane
                added_panes += len(tris_p)
                print(f'{kind[:-1]} {w_:.2f} x {h_:.2f} m: {empty.mean():.2f} of it had no surface, pane {len(tris_p)} triangles', flush=True)
    if a.walls and rp.exists():
        # what is there now (measured surface, floor patches, panes): a wall cell is empty only if none of it is near
        ov = np.asarray(out_mesh.vertices).copy()      # a copy: out_mesh += below reallocates Open3D's buffer, and the tree
        tree = cKDTree(ov)                             # kept pointing at the freed one (segfault on the second wall)
        for o in json.loads(rp.read_text()).get('walls', []):
            M = np.array(o['transform']).reshape(4, 4).T
            w_, h_ = o['dimensions'][0], o['dimensions'][1]
            nu, nv = max(2, int(w_ / a.cell)), max(2, int(h_ / a.cell))
            gu, gv = np.meshgrid(np.linspace(-w_ / 2, w_ / 2, nu + 1), np.linspace(-h_ / 2, h_ / 2, nv + 1), indexing='ij')
            loc = np.stack([gu.ravel(), gv.ravel(), np.zeros(gu.size), np.ones(gu.size)], 1) @ M.T
            pv = np.c_[loc[:, 0], -loc[:, 2], loc[:, 1]]
            idx = np.arange(gu.size).reshape(nu + 1, nv + 1)
            q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
            centre = pv[q].mean(1)
            empty = tree.query(centre, k=1, workers=8)[0] > a.wall_gap
            # RoomPlan's doors, windows and openings in this wall stay open: a 5.7 m stage opening with the stage 3.5 m
            # behind it is not "wall with no surface" (the see-through probe below only reaches 3 m)
            ca_ = np.c_[centre[:, 0], centre[:, 2], -centre[:, 1], np.ones(len(centre))]          # bundle -> ARKit
            for key_ in ('doors', 'windows', 'openings'):
                for op in json.loads(rp.read_text()).get(key_, []):
                    Mo = np.linalg.inv(np.array(op['transform']).reshape(4, 4).T); lo_ = ca_ @ Mo.T
                    empty &= ~((np.abs(lo_[:, 0]) < op['dimensions'][0] / 2 + 0.03) & (np.abs(lo_[:, 1]) < op['dimensions'][1] / 2 + 0.03) & (np.abs(lo_[:, 2]) < 0.2))
            # see-through: measured surface 15 cm - 3 m beyond the wall, away from the room, means LiDAR looked
            # through clear glass RoomPlan called wall; that view belongs to the photos, not to a flat face
            n = np.array([M[0, 2], -M[2, 2], M[1, 2]]); n /= np.linalg.norm(n)
            if (ov.mean(0) - centre.mean(0)) @ n > 0:
                n = -n                                                         # outward, away from the room
            beyond = np.zeros(len(centre), bool)
            for t in np.arange(0.15, 3.0, 0.1):
                if not (empty & ~beyond).any():
                    break
                beyond |= tree.query(centre + t * n, k=1, workers=8)[0] < 0.05
            empty &= ~beyond
            # lone empty cells are LiDAR noise; keep cells in empty runs of at least 3 x 3
            grid = empty.reshape(nu, nv).astype(np.uint8)
            grid = cv2.morphologyEx(grid, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool).ravel()
            q = q[grid]
            if not len(q):
                continue
            tris_w = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            piece_w = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(pv), o3d.utility.Vector3iVector(tris_w.astype(np.int32)))
            piece_w.remove_unreferenced_vertices()
            out_mesh += piece_w
            print(f'wall {w_:.2f} x {h_:.2f} m: {grid.mean():.3f} of it had no surface within {a.wall_gap * 100:.0f} cm, {len(tris_w)} triangles', flush=True)
    ov, of = np.asarray(out_mesh.vertices), np.asarray(out_mesh.triangles)
    write_glb(WEB / a.capture / a.out, ov, of, np.full((len(ov), 3), 180.0))
    print(f'wrote {a.out}: {len(of)} triangles ({int(add.sum())} added in floor holes)  {time.time() - t0:.0f}s')


COMMANDS = {'shell_fill': main_shell_fill}


def main():
    """python -m dulleobang_ai.shell_fill COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
