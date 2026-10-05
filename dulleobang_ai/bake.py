"""Stage 4, photo bake: occluder masks from the RoomPlan boxes, then the photo texture of the room baked chunk by
chunk into 8K atlases; every texel a weighted blend of the photos that see it (Triton kernels), masked pixels never
paint, per-photo exposure gains.

    python -m dulleobang_ai.bake box_masks | texture_bake_chunks [args]
"""
from pathlib import Path
import argparse
import json
import os
import sys

import cv2
import numpy as np

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
W, H = 960, 720
def lidar_floor(bundle, c2w, K, every=10):
    """Floor height from the LiDAR itself (1st percentile of world z over every 10th frame), so no shell is needed."""
    rows = json.loads((bundle / 'capture/frames.json').read_text())
    zs = []
    for i in range(0, len(rows), every):
        d = cv2.imread(str(bundle / 'capture' / rows[i]['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        h, w = d.shape
        s_ = w / 960.0
        yy, xx = np.mgrid[0:h:4, 0:w:4]
        dd = d[yy, xx]
        ok = dd > 0.2
        x = ((xx + 0.5) / s_ - 0.5 - K[i][0, 2]) / K[i][0, 0] * dd
        y = ((yy + 0.5) / s_ - 0.5 - K[i][1, 2]) / K[i][1, 1] * dd
        p = np.stack([x[ok], y[ok], dd[ok]], 1) @ c2w[i][:3, :3].T + c2w[i][:3, 3]
        zs.append(p[:, 2])
    return float(np.percentile(np.concatenate(zs), 1))
def wall_mounted(obj, walls_rp, touch=0.15):
    """A RoomPlan object whose box is flat against a RoomPlan wall: centre within depth/2 + touch of the wall plane and
    inside the wall's extent (a TV on the wall; not a monitor on an arm in the middle of the room)."""
    c = np.array(obj['transform']).reshape(4, 4).T[:, 3]
    half = np.array(obj['dimensions']) / 2
    for w in walls_rp:
        loc = np.linalg.inv(np.array(w['transform']).reshape(4, 4).T) @ c          # wall frame: z is the normal
        wh = np.array(w['dimensions']) / 2
        if abs(loc[2]) < half.min() + touch and abs(loc[0]) < wh[0] and abs(loc[1]) < wh[1] + 0.1:
            return True
    return False
def main_box_masks():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--poses', required=True)
    ap.add_argument('--shell', default=None, help='(unused, kept for old command lines)')
    ap.add_argument('--sam', default='masks_sam3', help='SAM 3 output folder under ws_scene (occluders/ inside), e.g. masks_sam3_t35')
    ap.add_argument('--name', default='occluders_boxes', help='mask set written under ws_scene/masks_sam3/')
    ap.add_argument('--grow', type=float, default=0.05)
    ap.add_argument('--hull', default='', help='comma-separated categories (e.g. chair) whose whole box occludes: a pixel is '
                    'furniture when its ray passes through the grown box before reaching what LiDAR measured, so thin legs '
                    'LiDAR and SAM 3 miss never paint the floor behind them')
    ap.add_argument('--floor-under', default='', help='comma-separated categories (e.g. chair) whose footprint (grown by --grow) '
                    'takes the floor too: thin legs seen against the floor never paint it; the floor there is inpainted')
    ap.add_argument('--no-sam', action='store_true', help="SAM 3's clutter occluders left out (only the boxes and the people): "
                    'a lived-in room with things lying on furniture loses the furniture under them (never measured) otherwise')
    ap.add_argument('--geo-name', default='occluders_geo', help='a second set with the mirror and glass masks too, for the TSDF only '
                    '(LiDAR sees through them; the photos see what a visitor sees there, so the bake keeps them)')
    ap.add_argument('--only', default='', help='comma-separated categories whose boxes are taken out (the pieces the app '
                    'replaces, e.g. chair,table,television); the others (a bed, a fridge) stay as part of the room')
    ap.add_argument('--on-top', type=int, default=0, help='1: where a removed box stands under an object that stays (a chair pushed '
                    'under a desk: its centre is lower than the desk top), a point over that object\'s footprint (3 cm in) and '
                    'above its top - 2 cm lies on it (the desk top, a coat on it) and is not the removed piece')
    ap.add_argument('--keep', default='', help='comma-separated RoomPlan categories that belong to the room when '
                    'they hang on a wall (e.g. television): their box is not furniture and their SAM 3 piece mask is taken '
                    'out of the occluders; the same category away from the walls (a monitor on an arm) stays furniture')
    a = ap.parse_args()
    bundle = SCENES / f'{a.capture}_960_rgbd'
    source = Path(json.loads((bundle / 'scene.json').read_text())['source'])
    masks = SCENES / f'{a.capture}_mesh/ws_scene' / a.sam
    out = masks / a.name
    out.mkdir(exist_ok=True)
    geo = masks / a.geo_name
    geo.mkdir(exist_ok=True)
    z = np.load(a.poses)
    c2w, K = z['c2w'], z['K']
    rp = json.loads((source / 'roomplan.json').read_text())
    keep = {c for c in a.keep.split(',') if c}
    cat = lambda o: next(iter(o['category'])) if isinstance(o.get('category'), dict) else o.get('category')
    hull = {c for c in a.hull.split(',') if c}
    under = {c for c in a.floor_under.split(',') if c}
    inv, hulls, unders = [], [], []
    kept_ids = set()
    stay = []                                                               # objects that stay: (world -> box, half size, top z)
    A_ = np.eye(4); A_[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    for o in rp['objects']:
        if a.only and cat(o) not in set(a.only.split(',')):
            kept_ids.add(o['identifier'])
            Ms = A_ @ np.array(o['transform']).reshape(4, 4).T
            stay.append((np.linalg.inv(Ms), np.array(o['dimensions']) / 2, Ms[2, 3] + o['dimensions'][1] / 2))
            continue
        if cat(o) in keep and wall_mounted(o, rp.get('walls', [])):
            kept_ids.add(o['identifier'])
            continue
        if cat(o) in under:
            M = np.array(o['transform']).reshape(4, 4).T
            A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
            unders.append((np.linalg.inv(A @ M), np.array(o['dimensions']) / 2))
        if cat(o) in hull:
            M = np.array(o['transform']).reshape(4, 4).T
            A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
            hulls.append((np.linalg.inv(A @ M), np.array(o['dimensions']) / 2))
        M = np.array(o['transform']).reshape(4, 4).T
        A = np.diag([1.0, 1, 1, 1]); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]      # ARKit -> bundle
        inv.append((np.linalg.inv(A @ M), np.array(o['dimensions']) / 2))
    floor_z = lidar_floor(bundle, c2w, K)
    # RoomPlan walls: a point this close to a wall is the wall, even when a grown furniture box reaches it
    walls = []
    for wl in rp.get('walls', []):
        M = np.array(wl['transform']).reshape(4, 4).T
        A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        walls.append((np.linalg.inv(A @ M), np.array(wl['dimensions']) / 2))
    tf = json.loads((masks.parent / 'transforms.json').read_text())
    kept_dirs = [masks / f"obj{i['pass_index']:02d}" for i in tf['instances'] if i['roomplan_id'] in kept_ids]
    turns = tf['upright_turns']
    print(f'kept in the room: {sorted(keep)} -> {[d.name for d in kept_dirs]}', flush=True)
    share = []
    rows = json.loads((bundle / 'capture/frames.json').read_text())
    for i in range(len(c2w)):
        # what the photo sees at each LiDAR pixel: a point in the world; it is furniture when it lies in a (grown) box
        d = cv2.imread(str(bundle / 'capture' / rows[i]['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        h, w = d.shape
        s_ = w / 960.0
        fx, fy = K[i][0, 0] * s_, K[i][1, 1] * s_
        cx, cy = (K[i][0, 2] + 0.5) * s_ - 0.5, (K[i][1, 2] + 0.5) * s_ - 0.5
        yy, xx = np.mgrid[0:h, 0:w]
        pc = np.stack([(xx - cx) / fx * d, (yy - cy) / fy * d, d, np.ones_like(d)], -1).reshape(-1, 4)
        pw = pc @ c2w[i].T
        inbox = np.zeros(len(pw), bool)
        for Ti, hh in inv:                           # box frame: y is up; grow sideways and up, keep 3 cm off the floor
            loc = pw @ Ti.T
            ib = ((np.abs(loc[:, 0]) < hh[0] + a.grow) & (np.abs(loc[:, 2]) < hh[2] + a.grow)
                  & (loc[:, 1] < hh[1] + a.grow))
            if a.on_top:
                zc_ = np.linalg.inv(Ti)[2, 3]                         # this box's centre height
                for Tk, hk, top in stay:
                    if zc_ < top:                                     # it stands under that object: what lies on it is not it
                        lk = pw @ Tk.T
                        ib &= ~((np.abs(lk[:, 0]) < hk[0] - 0.03) & (np.abs(lk[:, 2]) < hk[2] - 0.03) & (lk[:, 1] > hk[1] - 0.02))
            inbox |= ib
        inbox &= pw[:, 2] > floor_z + 0.04                # the measured floor is never furniture (RoomPlan boxes can dip below it)
        for Ti, hh in walls:                              # wall planes: local z is the wall's normal
            loc = pw @ Ti.T
            inbox &= ~((np.abs(loc[:, 2]) < 0.04) & (np.abs(loc[:, 0]) < hh[0] + 0.05) & (np.abs(loc[:, 1]) < hh[1] + 0.05))
        for Ti, hh in unders:                        # the floor inside a chair's grown footprint
            loc = pw @ Ti.T
            inbox |= (np.abs(loc[:, 0]) < hh[0] + a.grow) & (np.abs(loc[:, 2]) < hh[2] + a.grow) & (pw[:, 2] < floor_z + 0.06)
        for Ti, hh in hulls:                         # ray (camera -> measured point) through the grown box: slab test
            lo_ = np.array([-hh[0] - a.grow, -hh[1], -hh[2] - a.grow]); hi_ = np.array([hh[0] + a.grow, hh[1] + a.grow, hh[2] + a.grow])
            o_ = (Ti @ c2w[i][:, 3])[:3]
            dl = (pw @ Ti.T)[:, :3] - o_
            with np.errstate(divide='ignore', invalid='ignore'):
                t1, t2 = (lo_ - o_) / dl, (hi_ - o_) / dl
            tn = np.nanmax(np.minimum(t1, t2), 1); tf = np.nanmin(np.maximum(t1, t2), 1)
            inbox |= (tn <= tf) & (tf > 0) & (tn < 1.0)
        inbox &= pc[:, 2] > 0
        box = cv2.resize(inbox.reshape(h, w).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        box = cv2.dilate(box, np.ones((9, 9), np.uint8)).astype(bool)          # LiDAR is coarse: grow ~4 px
        sam = None if a.no_sam else cv2.imread(str(masks / 'occluders' / f'{i:04d}.png'), 0)
        for kd in kept_dirs:                         # a kept piece's own pixels (grown like the occluders) are room again
            km = cv2.imread(str(kd / f'{i:04d}.png'), 0)
            if km is not None and sam is not None:
                km = cv2.resize(np.ascontiguousarray(np.rot90(km, turns)), (W, H), interpolation=cv2.INTER_NEAREST)
                sam = np.where(cv2.dilate(km, np.ones((41, 41), np.uint8)) > 127, 0, sam)
        m = (sam > 127) | box if sam is not None else box
        em = cv2.imread(str(masks / 'people' / f'{i:04d}.png'), 0)      # the photographer's feet, hands, clothes (team mask)
        if em is not None:
            m |= cv2.resize(em, (W, H), interpolation=cv2.INTER_NEAREST) > 127
        cv2.imwrite(str(out / f'{i:04d}.png'), (m * 255).astype(np.uint8))
        g = m.copy()
        for extra in ('mirror', 'glass'):                               # LiDAR sees through these: phantom rooms
            em = cv2.imread(str(masks / extra / f'{i:04d}.png'), 0)
            if em is not None:
                g |= cv2.resize(em, (W, H), interpolation=cv2.INTER_NEAREST) > 127
        cv2.imwrite(str(geo / f'{i:04d}.png'), (g * 255).astype(np.uint8))
        share.append((box.mean(), m.mean()))
    s = np.array(share)
    print(f'{len(rp["objects"])} boxes; mean share of the photo: boxes {s[:, 0].mean():.3f}, joined mask {s[:, 1].mean():.3f}  -> {out}')


COMMANDS = {'box_masks': main_box_masks}


def main():
    """python -m dulleobang_ai.bake COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
