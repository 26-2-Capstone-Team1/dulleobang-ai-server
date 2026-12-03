"""Stage 4, photo bake: occluder masks from the RoomPlan boxes, then the photo texture of the room baked chunk by
chunk into 8K atlases; every texel a weighted blend of the photos that see it (Triton kernels), masked pixels never
paint, per-photo exposure gains.

    python -m dulleobang_ai.bake box_masks | texture_bake_chunks [args]
"""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
import argparse
import collections
import glob as globlib
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
import xatlas

from .common import clip_matrix, push_pull
from .util import write_glb_multi, read_glb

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
def box_mesh(T, dims, grow):
    """A RoomPlan object (simd column-major transform, dimensions w, h, d centred) in the bundle's world (ARKit x, -z, y)."""
    M = np.array(T).reshape(4, 4).T
    hx, hy, hz = (np.array(dims) / 2 + grow)
    c = np.array([[x, y, z, 1] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)]) @ M.T
    c = np.c_[c[:, 0], -c[:, 2], c[:, 1]]
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return c, np.array(faces)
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


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _project_kernel(P, M, zbuf, U, V, Z, OK, N, fx, fy, cx, cy, W, H, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        x = tl.load(P + i * 3 + 0, mask=m, other=0.0)
        y = tl.load(P + i * 3 + 1, mask=m, other=0.0)
        z = tl.load(P + i * 3 + 2, mask=m, other=0.0)
        cx_ = tl.load(M + 0) * x + tl.load(M + 1) * y + tl.load(M + 2) * z + tl.load(M + 3)
        cy_ = tl.load(M + 4) * x + tl.load(M + 5) * y + tl.load(M + 6) * z + tl.load(M + 7)
        cz_ = tl.load(M + 8) * x + tl.load(M + 9) * y + tl.load(M + 10) * z + tl.load(M + 11)
        zs = tl.maximum(cz_, 1e-3)
        u = cx_ / zs * fx + cx
        v = cy_ / zs * fy + cy
        inside = m & (cz_ > 0.1) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        ui = tl.minimum(tl.maximum((u + 0.5).to(tl.int32), 0), W - 1)
        vi = tl.minimum(tl.maximum((v + 0.5).to(tl.int32), 0), H - 1)
        zb = tl.load(zbuf + vi * W + ui, mask=inside, other=1e9).to(tl.float32)
        ok = inside & (tl.abs(cz_ - zb) < tl.maximum(0.01, 0.01 * zb))
        tl.store(U + i, u, mask=m)
        tl.store(V + i, v, mask=m)
        tl.store(Z + i, cz_, mask=m)
        tl.store(OK + i, ok.to(tl.int8), mask=m)
    HAVE_TRITON = True
except Exception:                                                        # noqa: BLE001
    HAVE_TRITON = False
def project_visible_torch(P, w2c, fx, fy, cx, cy, zbuf, W, H):
    cam = P @ w2c[:3, :3].T + w2c[:3, 3]
    zc = cam[:, 2]
    u = cam[:, 0] / zc.clamp_min(1e-3) * fx + cx
    v = cam[:, 1] / zc.clamp_min(1e-3) * fy + cy
    inside = (zc > 0.1) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    ui = (u + 0.5).long().clamp(0, W - 1)
    vi = (v + 0.5).long().clamp(0, H - 1)
    zb = zbuf[vi, ui].float()
    ok = inside & ((zc - zb).abs() < torch.maximum(torch.full_like(zb, 0.01), 0.01 * zb))
    return ok, u, v, zc
def project_visible(P, w2c, fx, fy, cx, cy, zbuf, W, H, block=1024):
    """-> (visible bool N, u N, v N, camera z N)"""
    global HAVE_TRITON
    if not HAVE_TRITON or not P.is_cuda:
        return project_visible_torch(P, w2c, fx, fy, cx, cy, zbuf, W, H)
    N = P.shape[0]
    P = P.contiguous().float()
    M = w2c[:3, :4].contiguous().float().reshape(-1)
    zb = zbuf.contiguous()
    U = torch.empty(N, device=P.device); V = torch.empty_like(U); Z = torch.empty_like(U)
    OK = torch.empty(N, dtype=torch.int8, device=P.device)
    try:
        _project_kernel[(triton.cdiv(N, block),)](P, M, zb, U, V, Z, OK, N, float(fx), float(fy), float(cx), float(cy), int(W), int(H), BLOCK=block)
    except Exception as e:                                               # noqa: BLE001  no compiler, unsupported GPU
        print(f'bake_kernels: Triton unavailable ({type(e).__name__}), torch from here on', flush=True)
        HAVE_TRITON = False
        return project_visible_torch(P, w2c, fx, fy, cx, cy, zbuf, W, H)
    return OK.bool(), U, V, Z


class PageCache:
    def __init__(self, load, capacity, workers=0, window=48):
        self.load, self.capacity, self.window = load, max(1, int(capacity)), window
        self.pages = collections.OrderedDict()
        self.pending = {}                                  # id -> Future decoding ahead; lands in pages when done
        self.queue = collections.deque()                   # ids to decode ahead, in visit order
        self.unread = set()                                # decoded ahead, not read yet: counts against the window
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(workers) if workers else None
        self.hits = self.misses = 0

    def __contains__(self, i):
        with self.lock:
            return i in self.pages

    def __setitem__(self, i, value):
        with self.lock:
            self.pages[i] = value
            self.pages.move_to_end(i)
            while len(self.pages) > self.capacity:
                self.pages.popitem(last=False)

    def __getitem__(self, i):
        with self.lock:
            if i in self.pages:
                self.hits += 1
                self.unread.discard(i)
                self.pages.move_to_end(i)
                value = self.pages[i]
                self._top_up()
                return value
            self.misses += 1
            fut = self.pending.pop(i, None)                # read now: its callback must not mark it unread
        value = fut.result() if fut is not None else self.load(i)     # outside the lock: decoding takes a while
        self[i] = value
        with self.lock:
            self.unread.discard(i)
        self._top_up()
        return value

    def prefetch(self, order):
        """decode these ids ahead, in this order (a window at a time); replaces an earlier order"""
        if self.pool is None:
            return
        with self.lock:
            self.unread.clear()
            self.queue = collections.deque(i for i in order if i not in self.pages)
        self._top_up()

    def _landed(self, i, fut):                             # no top-up here: only reads move the window forward
        with self.lock:
            if self.pending.pop(i, None) is not None and not fut.cancelled() and fut.exception() is None:
                self[i] = fut.result()
                self.unread.add(i)

    def _top_up(self):
        if self.pool is None:
            return
        with self.lock:
            self.unread &= set(self.pages)
            while self.queue and len(self.pending) < self.window and len(self.unread) < self.capacity // 2:   # skipped reads do not stall it
                i = self.queue.popleft()
                if i in self.pages or i in self.pending:
                    continue
                try:
                    fut = self.pool.submit(self.load, i)
                except RuntimeError:                       # the interpreter is shutting down
                    return
                self.pending[i] = fut
                fut.add_done_callback(lambda f, i=i: self._landed(i, f))

    def stats(self):
        n = self.hits + self.misses
        return f'{len(self.pages)}/{self.capacity} pages, hit rate {self.hits / max(n, 1):.2f} over {n} reads'


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
PW, PH = 1920, 1440
def torchvision_blur(img, k, sigma):
    x = torch.arange(k, device=img.device, dtype=img.dtype) - k // 2
    g = torch.exp(-(x / sigma) ** 2 / 2)
    g = g / g.sum()
    c = img.shape[1]
    img = F.conv2d(F.pad(img, (k // 2, k // 2, 0, 0), mode='reflect'), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(img, (0, 0, k // 2, k // 2), mode='reflect'), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
def split(centres, ids, k):
    if k == 1:
        return [ids]
    c = centres[ids]
    ax = int(np.argmax(np.ptp(c, 0)))
    o = ids[np.argsort(c[:, ax], kind='stable')]
    h = len(o) // 2
    return split(centres, o[:h], k // 2) + split(centres, o[h:], k // 2)
def decimate(m, faces):
    """quadric decimation (open3d) of a trimesh mesh to about `faces` triangles"""
    import open3d as o3d
    import trimesh
    om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(m.vertices, np.float64)), o3d.utility.Vector3iVector(np.asarray(m.faces, np.int32)))
    om = om.simplify_quadric_decimation(faces)
    return trimesh.Trimesh(np.asarray(om.vertices), np.asarray(om.triangles), process=False)
def unwrap(job):
    v, f, res = job
    atl = xatlas.Atlas()
    atl.add_mesh(v, f)
    co, po = xatlas.ChartOptions(), xatlas.PackOptions()
    co.max_iterations = 2
    po.resolution, po.padding, po.bilinear, po.blockAlign, po.rotate_charts = res, 4, True, True, True
    atl.generate(co, po)
    return atl[0]
def main_texture_bake_chunks():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--poses', required=True)
    ap.add_argument('--chunks', type=int, default=8, help='a power of two')
    ap.add_argument('--res', type=int, default=8192)
    ap.add_argument('--fused', type=int, default=1, help='1: the per-photo visibility in one Triton kernel (bake_kernels.py)')
    ap.add_argument('--occluder-faces', type=int, default=60000, help='furniture meshes are decimated to this for the visibility depth')
    ap.add_argument('--photo-pages', type=int, default=384, help='photos (and their depth buffers / edge maps) kept decoded at once, '
                    'LRU, the next ones decoded ahead; 0: all photos decoded up front (5,292 photos: ~100 GB)')
    ap.add_argument('--power', type=float, default=4.0)
    ap.add_argument('--floor-power', type=float, default=0.0, help='>0: this weight exponent on the floor (normal up, within '
                    '10 cm of the lowest surface): near single-photo texels there, so the floor pattern stays sharp')
    ap.add_argument('--exclude', default=None)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--twoband', type=float, default=0.0, help='>0: detail (photo minus its Gaussian blur of this many px) comes from the single best photo per texel, the rest is blended from all')
    ap.add_argument('--robust', type=int, default=0, help='1: a second pass that down-weights samples far from the first blend; 2: only samples darker than it (log brightness); 3: only samples brighter than it (glare)')
    ap.add_argument('--robust-sigma', type=float, default=0.08)
    ap.add_argument('--see-through-panes', type=int, default=0, help='1: glass panes are not occluders for the photos (the frame behind them is painted)')
    ap.add_argument('--edge-px', type=int, default=0, help='>0: no samples within this many pixels (1920 x 1440) of a depth edge in the photo')
    ap.add_argument('--flow', default=None, help='flow_align.py output: per-photo alignment fields')
    ap.add_argument('--front-only', type=int, default=0, help='only photos in front of a face paint it')
    ap.add_argument('--gain-grid', default='8x6', help='per-photo exposure gain field (columns x rows); 1x1 = one gain per photo')
    ap.add_argument('--near-clamp', type=float, default=0.0, help='distances below this (m) weigh like this distance')
    ap.add_argument('--chunk-shard', default='0/1', help='k/n: this process bakes chunks c with c %% n == k into the save points '
                    '(shard 0 computes the photo gains, the others wait for them); the GLB is written once every chunk is there')
    ap.add_argument('--occluder-glb', default=None, help='glob of furniture meshes (e.g. furniture/*.glb next to the shell, SAM 3D '
                    'pieces fitted to the LiDAR) that join the visibility depth only: a photo does not paint a floor texel a '
                    'chair leg stood in front of, even where the mask missed the leg')
    ap.add_argument('--occluders', type=int, default=0, help='1: RoomPlan furniture boxes count as occluders for visibility (the removed furniture still hid the room in the photos)')
    ap.add_argument('--lidar-check', type=float, default=0.0, help='>0: a photo does not paint a point its own LiDAR saw something '
                    'in front of by more than this (m, + 3 %%): what stood there in that session (a merged capture: a rack moved '
                    'away since, clothes on a chair) - several sessions of one room agree on the room only')
    ap.add_argument('--ref-session', default='', help='poses.json session path weighted --ref-weight x (the furniture\'s session)')
    ap.add_argument('--ref-weight', type=float, default=3.0)
    ap.add_argument('--session-pick', type=int, default=1, help='1 (merged capture): each texel takes ONE session\'s photos - '
                    'the reference session wherever it saw the texel (weight >= --pick-share of the best session\'s), else '
                    'the session that saw it best. Sessions of one room differ (bedding, a rack, the light): blended, they blur; '
                    'the others only fill what the reference session did not see')
    ap.add_argument('--pick-share', type=float, default=0.05)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    t0 = time.time()
    dev = 'cuda'
    bundle = SCENES / f'{a.capture}_960_rgbd'
    source = Path(json.loads((bundle / 'scene.json').read_text())['source'])
    z = np.load(a.poses)
    c2w, K960 = z['c2w'], z['K']
    K = K960 * 2
    K[:, 2, 2] = 1
    K[:, 0, 2], K[:, 1, 2] = (K960[:, 0, 2] + 0.5) * 2 - 0.5, (K960[:, 1, 2] + 0.5) * 2 - 0.5
    N = len(c2w)
    excl = Path(a.exclude) if a.exclude else None
    mesh_path = Path(a.mesh) if Path(a.mesh).exists() else WEB / a.capture / a.mesh
    out = Path(a.out) if a.out else mesh_path.with_name(mesh_path.stem + '_hq.glb')

    v, f, _ = read_glb(mesh_path)
    v, f = v.astype(np.float32), f.astype(np.uint32)
    # save points (content-addressed, cow_store/bake): the chunk atlas layout by the mesh's content; the photo gains and
    # every finished chunk by mesh + settings + photos/occluders + this code. A stopped or repeated bake resumes there.
    import hashlib
    def _h(*xs):
        h = hashlib.sha256()
        for x in xs:
            h.update(x if isinstance(x, (bytes, memoryview)) else str(x).encode())
        return h.hexdigest()[:24]
    CK = WEB / a.capture / 'cow_store' / 'bake'; CK.mkdir(parents=True, exist_ok=True)
    mesh_key = _h(v.tobytes(), f.tobytes())
    _stat = lambda p: f'{p}:{p.stat().st_size}:{int(p.stat().st_mtime)}' if p.exists() else f'{p}:-'
    _occ = sorted(globlib.glob(a.occluder_glb if a.occluder_glb.startswith('/') else str(WEB / a.capture / a.occluder_glb))) if a.occluder_glb else []
    _code = b''.join((Path(__file__).parent / n).read_bytes() for n in ('bake.py',)
                     if (Path(__file__).parent / n).exists())
    run_key = _h(_code, sorted((k, str(x)) for k, x in vars(a).items() if k not in ('workers', 'photo_pages', 'out', 'mesh', 'chunk_shard')),
                 _stat(Path(a.poses)), _stat(excl) if excl else '', [_stat(Path(o)) for o in _occ], mesh_key)
    cache = CK / f'atlas_{_h(mesh_key, a.chunks, a.res)}.npz'
    if int(a.chunk_shard.split('/')[0]) > 0:          # the atlas layout is made by shard 0 (one xatlas pool, not n)
        while not cache.exists():
            time.sleep(15)
    zc = np.load(cache, allow_pickle=True) if cache.exists() else None
    if zc is not None:
        groups, atl = list(zc['groups']), list(zc['atl'])
    else:
        groups = split(v[f].mean(1), np.arange(len(f)), a.chunks)
        jobs = []
        for g in groups:
            used, inv = np.unique(f[g], return_inverse=True)
            jobs.append((v[used], inv.reshape(-1, 3).astype(np.uint32), a.res, used))
        with Pool(min(a.workers, len(jobs))) as pool:
            res = pool.map(unwrap, [j[:3] for j in jobs])
        atl = [(j[3][vm], fa, uv) for j, (vm, fa, uv) in zip(jobs, res)]      # vertex index into v, faces, uv
        np.savez(str(cache) + '.tmp.npz', groups=np.array(groups, dtype=object), atl=np.array(atl, dtype=object), shape=np.array([len(v), len(f)]))
        os.replace(str(cache) + '.tmp.npz', cache)
    print(f'mesh {len(f)} triangles in {len(groups)} chunks of {[len(g) for g in groups]}  {time.time() - t0:.0f}s', flush=True)

    glctx = dr.RasterizeCudaContext()
    vz, fz = v, f.astype(np.int32)
    if a.occluders:
        from .bake import box_mesh
        rp = source / 'roomplan.json'
        if rp.exists():
            bvs, bfs, off = [], [], len(v)
            for o in json.loads(rp.read_text()).get('objects', []):
                bv, bf = box_mesh(o['transform'], o['dimensions'], 0.0)
                bvs.append(bv), bfs.append(bf + off)
                off += len(bv)
            if bvs:
                vz = np.concatenate([v, np.concatenate(bvs)]).astype(np.float32)
                fz = np.concatenate([fz, np.concatenate(bfs)]).astype(np.int32)
                print(f'occluders: {len(bvs)} RoomPlan furniture boxes join the visibility depth', flush=True)
    if a.occluder_glb:
        import glob as _glob
        import trimesh
        pat = a.occluder_glb if a.occluder_glb.startswith('/') else str(WEB / a.capture / a.occluder_glb)
        ovs, ofs, off = [], [], len(vz)
        for g in sorted(_glob.glob(pat)):
            m = trimesh.load(g, force='mesh', process=False)
            if len(m.faces) > a.occluder_faces:            # visibility needs the silhouette, not the detail: dense SAM 3D
                m = decimate(m, a.occluder_faces)          # meshes (~1 M faces each) overflowed the rasteriser (CUDA 700)
            ovs.append(np.asarray(m.vertices, np.float32)), ofs.append(np.asarray(m.faces, np.int32) + off)
            off += len(m.vertices)
        if ovs:
            vz = np.concatenate([vz] + ovs).astype(np.float32)
            fz = np.concatenate([fz] + ofs).astype(np.int32)
            print(f'occluders: {len(ovs)} furniture meshes ({sum(len(x) for x in ofs):,} triangles) join the visibility depth', flush=True)
    fz_full, panes = None, []
    if a.see_through_panes:          # glass panes (RoomPlan doors / windows) do not hide the frame and rail just behind them
        sv = WEB / a.capture / 'shell_view.json'
        panes = [np.array(p_['world_to_box']) for p_ in json.loads(sv.read_text()).get('panes', [])] if sv.exists() else []
        if panes:
            cz = np.c_[vz[fz].mean(1), np.ones(len(fz))]
            glass = np.zeros(len(fz), bool)
            for P_ in panes:
                b = cz @ P_.T
                glass |= np.all(np.abs(b[:, :3]) <= 1.0, axis=1)
            fz_full = fz
            fz = fz[~glass]
            print(f'see-through panes: {int(glass.sum())} glass triangles left out of the visibility depth', flush=True)
    floor_z = float(np.percentile(v[:, 2], 1))
    vt = torch.from_numpy(vz).to(dev)
    ft = torch.from_numpy(fz).to(dev)
    vh = torch.cat([vt, torch.ones_like(vt[:, :1])], 1)
    ft_full = torch.from_numpy(fz_full).to(dev) if fz_full is not None else None
    pane_m = [torch.from_numpy(P_.astype(np.float32)).to(dev) for P_ in panes]
    w2c = [torch.from_numpy(np.linalg.inv(c2w[i]).astype(np.float32)).to(dev) for i in range(N)]
    mats = [torch.from_numpy(clip_matrix(K[i], np.linalg.inv(c2w[i]), PW, PH)).to(dev) for i in range(N)]
    sharp = np.ones(N)
    for i in range(N):
        g = cv2.imread(str(source / 'frames' / f'{i:06d}.jpg'), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        sharp[i] = cv2.Laplacian(g, cv2.CV_32F).var()
    sharp = np.clip(sharp / np.median(sharp), 0.2, 2.0)
    yy, xx = torch.meshgrid(torch.arange(PH, device=dev), torch.arange(PW, device=dev), indexing='ij')
    border = torch.clamp(torch.minimum(torch.minimum(xx, PW - 1 - xx), torch.minimum(yy, PH - 1 - yy)).float() / 60, 0, 1)
    del yy, xx
    pages = a.photo_pages or 10 ** 9
    gpu_pages = min(pages, 512)                                     # depth buffers live on the GPU: 5.5 MB each
    zbufs = PageCache(None, gpu_pages)                                  # depth buffers: recomputed on a miss (a raster, ms)
    lidars = {}
    src_rows = json.loads((source / 'poses.json').read_text()) if (source / 'poses.json').exists() else []
    sess_w = np.ones(N)
    if a.ref_session and src_rows:
        sess_w = np.array([a.ref_weight if r.get('session', str(source)) == a.ref_session else 1.0 for r in src_rows[:N]])
        print(f'reference session: {int((sess_w > 1).sum())} of {N} photos weighted {a.ref_weight}x', flush=True)
    sharp = sharp * sess_w
    sess_names = sorted({r.get('session', str(source)) for r in src_rows[:N]}) if src_rows else []
    if a.ref_session in sess_names:
        sess_names.remove(a.ref_session); sess_names.insert(0, a.ref_session)
    sid = torch.tensor([sess_names.index(r.get('session', str(source))) for r in src_rows[:N]], device=dev) if len(sess_names) > 1 else None
    NS = len(sess_names) if (sid is not None and a.session_pick) else 1
    if NS > 1:
        print(f'session pick: {NS} sessions, reference first ({a.ref_session or sess_names[0]})', flush=True)

    def lidar(i):                                                   # photo i's LiDAR depth (m), high/medium confidence
        if i not in lidars:
            d = cv2.imread(str(source / 'depth' / f'{i:06d}.png'), cv2.IMREAD_UNCHANGED)
            c = cv2.imread(str(source / 'confidence' / f'{i:06d}.png'), cv2.IMREAD_UNCHANGED)
            if d is None:
                lidars[i] = None
            else:
                d = d.astype(np.float32) / 1000
                if c is not None:
                    d[c < 1] = 0
                lidars[i] = torch.from_numpy(d)
        return None if lidars[i] is None else lidars[i].to(dev)

    zbufs_full = PageCache(None, gpu_pages)

    def zbuf(i, full=False, half=False):                                         # depth of the full mesh in photo i (cached on CPU)
        cache, tris = (zbufs_full, ft_full) if full else (zbufs, ft)
        if i not in cache:
            clip = (vh @ mats[i].T)[None].contiguous()
            rast, _ = dr.rasterize(glctx, clip, tris, (PH, PW))
            zb = dr.interpolate(clip[..., 3:4].contiguous(), rast, tris)[0][0, ..., 0]   # the triangles rasterised
            cache[i] = torch.where(rast[0, ..., 3] > 0, zb, torch.full_like(zb, 1e9)).half()   # on the GPU: no copy back and forth
        return cache[i] if half else cache[i].float()

    edge_cache = PageCache(None, pages)

    def edges(i):
        """Pixels within --edge-px of a depth discontinuity of photo i (relative jump over 3 %), cached on CPU."""
        if i not in edge_cache:
            zb = zbuf(i)
            zf = torch.where(zb > 1e8, torch.full_like(zb, 50.0), zb)[None, None]
            mx = F.max_pool2d(zf, 3, 1, 1)
            mn = -F.max_pool2d(-zf, 3, 1, 1)
            jump = ((mx - mn) / mn.clamp_min(0.1) > 0.03).float()
            k = 2 * a.edge_px + 1
            edge_cache[i] = (F.max_pool2d(jump, k, 1, a.edge_px)[0, 0] > 0).to(torch.uint8).cpu()
        return edge_cache[i].to(dev)

    def load_photo(i):
        im = cv2.cvtColor(cv2.imread(str(source / 'frames' / f'{i:06d}.jpg')), cv2.COLOR_BGR2RGB)
        mk = None
        if excl is not None and (excl / f'{i:04d}.png').exists():
            mk = torch.from_numpy(cv2.imread(str(excl / f'{i:04d}.png'), 0) > 127)
        return torch.from_numpy(im), mk

    if a.photo_pages:                                # demand paged: decoded when a pass is about to read them
        photos = PageCache(load_photo, a.photo_pages, workers=8)
        print(f'{N} photos paged ({a.photo_pages} kept decoded)  {time.time() - t0:.0f}s', flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:            # decoded once (~11 MB each)
            photos = dict(enumerate(ex.map(load_photo, range(N))))
        print(f'{N} photos decoded  {time.time() - t0:.0f}s', flush=True)

    def photo(i):
        return photos[i]

    flow_cache = {}

    def flow_of(i):
        if i not in flow_cache:
            fp = Path(a.flow) / f'{i:06d}.npy'
            flow_cache[i] = torch.from_numpy(np.load(fp)) if fp.exists() else None      # float16, CPU (all photos: 2.3 GB)
        return flow_cache[i]

    fused = bool(a.fused)
    scan_no = [0]

    def accumulate(P, Nn, gains, collect=False, ref=None, tb=0.0):
        acc = torch.zeros(NS, len(P), 3, device=dev)
        wsum = torch.zeros(NS, len(P), device=dev)
        if tb > 0:
            best_w = torch.zeros(len(P), device=dev)
            best_hi = torch.zeros(len(P), 3, device=dev)
        samples = []
        Ph = torch.cat([P, torch.ones_like(P[:, :1])], 1)
        pw = torch.full((len(P),), float(a.power), device=dev)
        if a.floor_power > 0:                                          # floor texels: nearly the single best photo
            pw[(Nn[:, 2].abs() > 0.9) & (P[:, 2] < floor_z + 0.10)] = float(a.floor_power)
        lo, hi = P.min(0).values, P.max(0).values          # box of these points: photos that cannot see any are skipped
        corners = torch.stack([torch.stack([x, y, z_, torch.ones_like(x)]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z_ in (lo[2], hi[2])])
        def culled(i):                                # all 8 corners behind the near plane or past one image side
            cc = corners @ w2c[i].T
            zcc = cc[:, 2]
            return bool((zcc <= 0.1).all()) or bool((cc[:, 0] * float(K[i][0, 0]) + float(K[i][0, 2]) * zcc < 0).all() & (zcc > 0).all())\
                or bool((cc[:, 0] * float(K[i][0, 0]) + float(K[i][0, 2]) * zcc > (PW - 1) * zcc).all() & (zcc > 0).all())\
                or bool((cc[:, 1] * float(K[i][1, 1]) + float(K[i][1, 2]) * zcc < 0).all() & (zcc > 0).all())\
                or bool((cc[:, 1] * float(K[i][1, 1]) + float(K[i][1, 2]) * zcc > (PH - 1) * zcc).all() & (zcc > 0).all())
        order = [i for i in range(N) if not culled(i)]
        if scan_no[0] % 2:                            # serpentine: the next pass starts where the caches are warm
            order = order[::-1]
        scan_no[0] += 1
        if isinstance(photos, PageCache):
            photos.prefetch(order)
        for i in order:
            if fused and not (ft_full is not None and pane_m):   # one Triton pass: project, bounds, depth test (bake_kernels.py)
                vis, u, vv, zc = project_visible(P, w2c[i], float(K[i][0, 0]), float(K[i][1, 1]), float(K[i][0, 2]), float(K[i][1, 2]),
                                                 zbuf(i, half=True), PW, PH)
                idx = torch.nonzero(vis)[:, 0]
                if len(idx) == 0:
                    continue
                u_, v_ = u[idx], vv[idx]
                ui, vi = u_.round().long().clamp(0, PW - 1), v_.round().long().clamp(0, PH - 1)   # the edge test reads them
                ok = torch.ones(len(idx), dtype=torch.bool, device=dev)
            else:
                cam = Ph @ w2c[i].T
                zc = cam[:, 2]
                u = cam[:, 0] / zc.clamp_min(1e-3) * float(K[i][0, 0]) + float(K[i][0, 2])
                vv = cam[:, 1] / zc.clamp_min(1e-3) * float(K[i][1, 1]) + float(K[i][1, 2])
                idx = torch.nonzero((zc > 0.1) & (u >= 0) & (u <= PW - 1) & (vv >= 0) & (vv <= PH - 1))[:, 0]
                if len(idx) == 0:
                    continue
                u_, v_ = u[idx], vv[idx]
                ui, vi = u_.round().long().clamp(0, PW - 1), v_.round().long().clamp(0, PH - 1)
                zb = zbuf(i)[vi, ui]
                ok = (zc[idx] - zb).abs() < torch.maximum(torch.full_like(zb, 0.01), 0.01 * zb)
            if ft_full is not None and pane_m:            # a point ON the glass is tested against the depth with the glass
                pg = Ph[idx]
                on_glass = torch.zeros(len(idx), dtype=torch.bool, device=dev)
                for Pm in pane_m:
                    on_glass |= ((pg @ Pm.T)[:, :3].abs() <= 1.0).all(1)
                if on_glass.any():
                    zbf = zbuf(i, True)[vi, ui]
                    okg = (zc[idx] - zbf).abs() < torch.maximum(torch.full_like(zbf, 0.01), 0.01 * zbf)
                    ok = torch.where(on_glass, okg, ok)
            if a.lidar_check > 0:                            # this photo's own LiDAR: something in front of the point then
                ld = lidar(i)
                if ld is not None:
                    lu = ((u_ + 0.5) * ld.shape[1] / PW - 0.5).round().long().clamp(0, ld.shape[1] - 1)
                    lv = ((v_ + 0.5) * ld.shape[0] / PH - 0.5).round().long().clamp(0, ld.shape[0] - 1)
                    dl = ld[lv, lu]
                    ok &= ~((dl > 0.2) & (dl < zc[idx] - a.lidar_check - 0.03 * zc[idx]))
            if a.edge_px > 0:                                # near a depth edge in this photo the colour is a mix of both sides
                ok &= edges(i)[vi, ui] == 0
            ray = torch.from_numpy(c2w[i][:3, 3].astype(np.float32)).to(dev) - P[idx]
            dist = ray.norm(dim=1)
            # signed: a photo from behind the surface (the underside of a thin ledge the TSDF made a single sheet)
            # sees something else there; the shell's normals point into the room (towards observed free space)
            cosv = (Nn[idx] * ray).sum(1) / dist
            if not a.front_only:
                cosv = cosv.abs()
            ok &= cosv > 0.15
            im, mk = photo(i)
            if mk is not None:
                ok &= ~mk.to(dev)[(v_ / 2).long().clamp(0, 719), (u_ / 2).long().clamp(0, 959)]
            if not ok.any():
                continue
            idx, u_, v_, cosv, dist = idx[ok], u_[ok], v_[ok], cosv[ok], dist[ok]
            if a.flow:                                       # flow_align.py: where this point really is in the photo
                fl = flow_of(i)
                if fl is not None:
                    d = fl[(v_ / 2).long().clamp(0, 719).cpu(), (u_ / 2).long().clamp(0, 959).cpu()].to(dev).float()
                    u_, v_ = (u_ + d[:, 0]).clamp(0, PW - 1), (v_ + d[:, 1]).clamp(0, PH - 1)
            img = im.to(dev).float().permute(2, 0, 1)[None] / 255
            grid = torch.stack([(u_ + 0.5) / PW * 2 - 1, (v_ + 0.5) / PH * 2 - 1], 1)[None, None]
            col = F.grid_sample(img, grid, mode='bilinear', align_corners=False)[0, :, 0].T
            if tb > 0:
                k_ = int(tb * 3) * 2 + 1
                low_img = torchvision_blur(img, k_, tb)
                col_lo = F.grid_sample(low_img, grid, mode='bilinear', align_corners=False)[0, :, 0].T
                hi = col - col_lo
                col = col_lo
            bw = border[v_.round().long().clamp(0, PH - 1), u_.round().long().clamp(0, PW - 1)]
            # closer than --near-clamp m gives no extra weight: a close-up (often with the photographer's shadow on the
            # surface) must not outvote every other photo
            w = (cosv ** 2 / dist.clamp_min(a.near_clamp) ** 2 * float(sharp[i]) * bw).clamp_min(1e-12) ** pw[idx]
            if ref is not None:                       # robust pass: samples far from the consensus (glare, stray
                cg = col * F.grid_sample(gains[i:i + 1], grid, mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0].T
                if a.robust == 2:                     # only a photo DARKER than the consensus loses weight, in log brightness:
                    # the phone's local tone mapping darkens a surface in some photos (a ledge seen with a bright window)
                    lr = torch.log(ref[idx].mean(1).clamp_min(1e-3)) - torch.log(cg.mean(1).clamp_min(1e-3))
                    w = w * torch.exp(-(lr.clamp_min(0) / a.robust_sigma) ** 2)
                elif a.robust == 3:                   # only a photo BRIGHTER than the consensus loses weight: glare on a
                    # glossy floor or table moves with the camera, the surface's own colour does not
                    lr = torch.log(cg.mean(1).clamp_min(1e-3)) - torch.log(ref[idx].mean(1).clamp_min(1e-3))
                    w = w * torch.exp(-(lr.clamp_min(0) / a.robust_sigma) ** 2)
                else:
                    r = (cg - ref[idx]).abs().max(1).values   # furniture pixels) lose their weight
                    w = w * torch.exp(-(r / a.robust_sigma) ** 2)
            gsm = F.grid_sample(gains[i:i + 1], grid, mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0].T
            si = int(sid[i]) if NS > 1 else 0
            acc[si].index_add_(0, idx, col * gsm * w[:, None])
            wsum[si].index_add_(0, idx, w)
            if tb > 0:                             # each texel appears once per photo: plain update is safe
                better = w > best_w[idx]
                bi = idx[better]
                best_w[bi] = w[better]
                best_hi[bi] = hi[better] * gsm[better]
            if collect:
                samples.append((i, idx, col, u_, v_))
        if NS > 1:                                   # one session per texel: the reference where it saw it, else the best
            best_s = wsum[1:].argmax(0) + 1
            use_ref = wsum[0] >= a.pick_share * wsum.max(0).values
            ch = torch.where(use_ref & (wsum[0] > 0), torch.zeros_like(best_s), best_s)
            ar = torch.arange(len(P), device=dev)
            acc, wsum = acc[ch, ar], wsum[ch, ar]
        else:
            acc, wsum = acc[0], wsum[0]
        blend = acc / wsum.clamp_min(1e-30)[:, None]
        if tb > 0:
            blend = blend + best_hi
        return blend, wsum, samples

    # ---- per-photo gains on random surface samples of the whole mesh
    fv = v[f]
    area = 0.5 * np.linalg.norm(np.cross(fv[:, 1] - fv[:, 0], fv[:, 2] - fv[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(f), 1_500_000, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(len(pick))), rng.random(len(pick))
    S = fv[pick, 0] * (1 - r1)[:, None] + fv[pick, 1] * (r1 * (1 - r2))[:, None] + fv[pick, 2] * (r1 * r2)[:, None]
    nS = np.cross(fv[pick, 1] - fv[pick, 0], fv[pick, 2] - fv[pick, 0])
    nS /= np.linalg.norm(nS, axis=1, keepdims=True) + 1e-12
    Sp, Sn = torch.from_numpy(S.astype(np.float32)).to(dev), torch.from_numpy(nS.astype(np.float32)).to(dev)
    # per-photo gain FIELD (GH x GW cells): the phone's local tone mapping (Smart HDR) brightens or darkens parts of a
    # photo depending on what else is in the frame, which one gain per photo cannot undo
    GW_, GH_ = (int(x) for x in a.gain_grid.split('x'))
    gains = torch.ones(N, 3, GH_, GW_, device=dev)
    gk = CK / f'gains_{run_key}.npy'
    sk_, sn_ = (int(x) for x in a.chunk_shard.split('/'))
    if sk_ > 0:                                       # one process computes the gains, the shards share them
        while not gk.exists():
            time.sleep(15)
    for rnd in range(0 if gk.exists() else 3):
        blend, wsum, samples = accumulate(Sp, Sn, gains, collect=True)
        seen = wsum > 0
        for i, idx, col, u_s, v_s in samples:
            okk = seen[idx] & (col.min(1).values > 0.03) & (col.max(1).values < 0.97)
            if okk.sum() < 300:
                continue
            ratio = blend[idx][okk] / col[okk].clamp_min(1e-3)
            glob = ratio.median(0).values.clamp(0.4, 2.5)
            cx = (u_s[okk] / PW * GW_).long().clamp(0, GW_ - 1)
            cy = (v_s[okk] / PH * GH_).long().clamp(0, GH_ - 1)
            cell = cy * GW_ + cx
            fld = glob[:, None].repeat(1, GH_ * GW_).clone()
            for c_ in torch.unique(cell).tolist():
                m_ = cell == c_
                if m_.sum() >= 60:
                    fld[:, c_] = ratio[m_].median(0).values.clamp(0.4, 2.5)
            fld = fld.view(1, 3, GH_, GW_)
            fld = F.avg_pool2d(F.pad(fld, (1, 1, 1, 1), mode='replicate'), 3, 1)      # neighbouring cells agree
            gains[i] = fld[0] if a.gain_grid != '1x1' else glob.view(3, 1, 1)
        gains = gains / gains.median(0).values.median()
        print(f'gain round {rnd}: field p5/p95 {gains.quantile(0.05).item():.2f}/{gains.quantile(0.95).item():.2f}  {time.time() - t0:.0f}s', flush=True)
    if gk.exists():
        gains = torch.from_numpy(np.load(gk)).to(dev); print(f'gains from the save point {gk.name}', flush=True)
    else:
        del samples
        np.save(str(gk) + '.tmp.npy', gains.cpu().numpy()); os.replace(str(gk) + '.tmp.npy', gk)

    # ---- chunks
    R = a.res
    parts = []
    for c, (vidx, fa, uv) in enumerate(atl):
        ck = CK / f'chunk_{run_key}_{c:02d}.npz'
        if ck.exists():                               # finished in an earlier run with the same inputs
            z_ = np.load(ck)
            parts.append((v[vidx], fa, uv, z_['png'].tobytes()))
            out.with_suffix(f'.seen_{c:02d}.png').write_bytes(z_['seen'].tobytes())
            print(f'chunk {c}: from the save point', flush=True)
            continue
        if c % sn_ != sk_:                            # another shard's chunk, not baked yet
            parts.append(None)
            continue
        vtc = torch.from_numpy(v[vidx]).to(dev)
        ftc = torch.from_numpy(fa.astype(np.int32)).to(dev)
        uvt = torch.from_numpy(uv.astype(np.float32)).to(dev)
        uvclip = torch.cat([uvt * 2 - 1, torch.zeros_like(uvt[:, :1]), torch.ones_like(uvt[:, :1])], 1)[None]
        rast_uv, _ = dr.rasterize(glctx, uvclip.contiguous(), ftc, (R, R))
        tri = rast_uv[0, ..., 3].long() - 1
        used = tri >= 0
        P = dr.interpolate(vtc[None], rast_uv, ftc)[0][0][used]
        fn = F.normalize(torch.linalg.cross(vtc[ftc[:, 1].long()] - vtc[ftc[:, 0].long()], vtc[ftc[:, 2].long()] - vtc[ftc[:, 0].long()]), dim=1)
        Nn = fn[tri[used]]
        del rast_uv
        blend, wsum, _ = accumulate(P, Nn, gains, tb=a.twoband)
        if a.robust:
            blend2, wsum2, _ = accumulate(P, Nn, gains, ref=blend)
            keep = wsum2 > 0
            blend = torch.where(keep[:, None], blend2, blend)
            del blend2, wsum2
        tex = torch.zeros(R, R, 3, device=dev)
        seen = torch.zeros(R, R, dtype=torch.bool, device=dev)
        tex[used], seen[used] = blend, wsum > 0
        tex = push_pull(tex, seen)
        img = (tex.clamp(0, 1) * 255).round().byte().cpu().numpy()
        ok, png = cv2.imencode('.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
        okS, seen_png = cv2.imencode('.png', (seen.cpu().numpy() * 255).astype(np.uint8))
        out.with_suffix(f'.seen_{c:02d}.png').write_bytes(seen_png.tobytes())
        parts.append((v[vidx], fa, uv, png.tobytes()))
        np.savez(str(ck) + '.tmp.npz', png=np.frombuffer(png.tobytes(), np.uint8), seen=np.frombuffer(seen_png.tobytes(), np.uint8))
        os.replace(str(ck) + '.tmp.npz', ck)
        print(f'chunk {c}: {len(fa)} triangles, texels used {int(used.sum())}, seen {float((wsum > 0).float().mean()):.3f}  {time.time() - t0:.0f}s', flush=True)
        del P, Nn, blend, wsum, tex, seen, used, tri
        torch.cuda.empty_cache()
    if any(p_ is None for p_ in parts):
        print(f'shard {a.chunk_shard} done; the GLB is written by a run once every chunk is in the save points', flush=True)
        return
    write_glb_multi(out, parts)
    np.save(out.with_suffix('.gains.npy'), gains.cpu().numpy())   # N x 3 x GH x GW
    print(f'wrote {out}  {out.stat().st_size / 2 ** 20:.0f} MB  {time.time() - t0:.0f}s')


COMMANDS = {'box_masks': main_box_masks, 'texture_bake_chunks': main_texture_bake_chunks}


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
