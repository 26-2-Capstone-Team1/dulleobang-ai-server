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

from scipy.spatial import ConvexHull
import numpy as np

from .common import load_mesh

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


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


COMMANDS = {'collision_export': main_collision_export}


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
