"""Stage 5, furniture: every piece's own SAM 3D model placed at its measured box and turned to its photos by
silhouette, recoloured from the photos, checked; linear objects built from measured lines.

    python -m dulleobang_ai.objects COMMAND [args]
"""
from pathlib import Path
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch

from .util import read_glb, write_glb, write_glb_multi

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


SCENES = Path(ART + '/scenes')
W_, H_ = 960, 720
def load_any(path, max_faces=80000):
    """a SAM 3D export (textured, several primitives) or our vertex-coloured GLB -> vertices, faces, vertex colours"""
    import trimesh
    m = trimesh.load(str(path), force='mesh', process=False)
    if len(m.faces) > max_faces:                       # SAM 3D gives ~1 M faces: the web and the pose search need far fewer
        import open3d as o3d
        om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(m.vertices)), o3d.utility.Vector3iVector(np.asarray(m.faces)))
        om = om.simplify_quadric_decimation(max_faces)
        return np.asarray(om.vertices, np.float64), np.asarray(om.triangles, np.int64), np.full((len(om.vertices), 3), 0.6)
    try:
        c = np.asarray(m.visual.to_color().vertex_colors)[:, :3] / 255.0
    except Exception:                                   # noqa: BLE001
        c = np.full((len(m.vertices), 3), 0.6)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), c
class SilhouetteFit:
    def __init__(self, capture):
        B = SCENES / f'{capture}_960_rgbd'
        z = np.load(B / 'refine' / 'refined_drop.npz')
        self.c2w, self.K = z['c2w'], z['K']
        self.turns = json.loads((SCENES / f'{capture}_mesh' / 'ws_scene' / 'transforms.json').read_text()).get('upright_turns', 0)
        self.ctx = dr.RasterizeCudaContext()

    def proj(self, k):
        Kk, w2c = self.K[k], np.linalg.inv(self.c2w[k])
        n_, f_ = 0.05, 30.0
        P = np.zeros((4, 4))
        P[0, 0] = 2 * Kk[0, 0] / W_; P[0, 2] = 2 * (Kk[0, 2] + .5) / W_ - 1
        P[1, 1] = 2 * Kk[1, 1] / H_; P[1, 2] = 2 * (Kk[1, 2] + .5) / H_ - 1
        P[2, 2] = (f_ + n_) / (f_ - n_); P[2, 3] = -2 * f_ * n_ / (f_ - n_); P[3, 2] = 1
        return P @ w2c

    def targets(self, objdir, n=24):
        obs = []
        allm = sorted(glob.glob(str(objdir) + '/*.png'))
        for mp in [allm[j] for j in np.unique(np.linspace(0, len(allm) - 1, min(n, len(allm))).astype(int))] if allm else []:   # spread over all
            k = int(os.path.basename(mp)[:-4])
            m = np.rot90(cv2.imread(mp, 0) > 0, self.turns)
            obs.append((k, cv2.resize(m.astype(np.uint8), (W_, H_), interpolation=cv2.INTER_NEAREST) > 0))
        if not obs:
            return None
        Ms = torch.tensor(np.stack([self.proj(k) for k, _ in obs]).astype(np.float32), device='cuda')
        return Ms, torch.tensor(np.stack([m for _, m in obs]), device='cuda')

    def iou(self, vw, F, tgt):
        Ms, tg = tgt
        V = torch.tensor(np.c_[vw, np.ones(len(vw))], dtype=torch.float32, device='cuda')
        r, _ = dr.rasterize(self.ctx, torch.einsum('vk,nck->nvc', V, Ms).contiguous(), F, (H_, W_))
        sil = r[..., 3] > 0
        return ((sil & tg).sum((1, 2)).float() / (sil | tg).sum((1, 2)).clamp_min(1).float()).mean().item()

    def fit(self, v0, f, start, tgt, yaw0=0.0, tilts=(0, 20, -20, 40, -40)):
        """v0 centred model, start xyz -> (iou, placed vertices)"""
        F = torch.tensor(f, dtype=torch.int32, device='cuda')

        def rot(yaw, tilt):
            cy, sy, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
            return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
        turns = []
        for yaw in np.radians(yaw0 + np.arange(0, 360, 15)):
            for tilt in np.radians(tilts):
                turns.append((self.iou(v0 @ rot(yaw, tilt).T + start, F, tgt), yaw, tilt))
        turns.sort(key=lambda t: -t[0])
        best = (turns[0][0], turns[0][1], turns[0][2], np.zeros(3))
        for _, yaw, tilt in turns[:3]:
            vr = v0 @ rot(yaw, tilt).T
            for dx in (-0.06, -0.03, 0, 0.03, 0.06):
                for dy in (-0.06, -0.03, 0, 0.03, 0.06):
                    for dz in (-0.03, 0, 0.03):
                        s = np.array([dx, dy, dz])
                        i = self.iou(vr + start + s, F, tgt)
                        if i > best[0]:
                            best = (i, yaw, tilt, s)
        _, yaw, tilt, s = best
        for dyaw in np.radians([-5, -2.5, 2.5, 5]):
            i = self.iou(v0 @ rot(yaw + dyaw, tilt).T + start + s, F, tgt)
            if i > best[0]:
                best = (i, yaw + dyaw, tilt, s)
        i, yaw, tilt, s = best
        return i, v0 @ rot(yaw, tilt).T + start + s
def main_instance_place():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--objects', required=True); ap.add_argument('--models', required=True)
    ap.add_argument('--targets', default='', help='object_list.py\'s _targets.json: each new object\'s mask folder index');
    ap.add_argument('--masks', required=True); ap.add_argument('--out', required=True); ap.add_argument('--floor', type=float, required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    objs = [o for o in json.loads(Path(a.objects).read_text()) if o.get('source') == 'detected' and o['shape'] != 'linear']
    fitter = SilhouetteFit(a.capture)
    pidx = {t['name']: t['pass_index'] for t in (json.loads(Path(a.targets).read_text()) if a.targets else [])}
    for o in objs:
        if 'pass_index' not in o and o.get('name') in pidx:
            o['pass_index'] = pidx[o['name']]
    placed = []
    for o in objs:
        mp = Path(a.models) / f"{o['name']}.glb"
        if not mp.exists():
            print(f"{o['name']}: no SAM 3D model", flush=True)
            continue
        v, f, c = load_any(mp)
        ext = v.max(0) - v.min(0)
        v0 = v - (v.min(0) + v.max(0)) / 2
        # the measured box: its largest side scales the model (the masks' LiDAR boxes are loose on the thin sides)
        s = float(np.clip(max(o['size']) / max(ext.max(), 1e-3), 0.5, 2.0))
        v0 *= s
        start = np.array(o['centre'], np.float64)
        h = (v0[:, 2].max() - v0[:, 2].min()) / 2
        if not o['fixed']:
            start[2] = a.floor + h                                         # stands on the floor
        tgt = fitter.targets(Path(a.masks) / f"obj{o['pass_index']:02d}") if 'pass_index' in o else None
        if tgt is None:
            i, vw = 0.0, v0 + start
        else:
            standing = o['centre'][2] - o['size'][2] / 2 < a.floor + 0.10          # on the floor: upright, turned only
            i, vw = fitter.fit(v0, f, start, tgt, yaw0=o.get('yaw_deg', 0.0), tilts=(0,) if standing else (0, 20, -20, 40, -40))
        if not o['fixed']:
            vw[:, 2] += a.floor - vw[:, 2].min()                          # the fit may tilt it: back onto the floor
        fp = out / f"{o['name']}.glb"
        write_glb(str(fp), vw, f, np.asarray(c))
        placed.append(dict(name=o['name'], word=o['word'], file=str(fp), iou=round(i, 3), scale=round(s, 3), fixed=o['fixed'], shape=o['shape']))
        print(f"{o['name']}: scale {s:.2f}, IoU {i:.3f}", flush=True)
    (out / 'placed.json').write_text(json.dumps(placed, indent=1))


def main_piece_photo_colour():
    ap = argparse.ArgumentParser(); ap.add_argument('--capture', required=True); ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--cos', type=float, default=0.4); ap.add_argument('--dist', type=float, default=3.5); ap.add_argument('--step', type=int, default=2)
    a = ap.parse_args()
    B = f'{ART}/scenes/{a.capture}_960_rgbd/'; z = np.load(B + 'refine/refined_drop.npz'); c2w, K = z['c2w'], z['K']
    v, f, c = read_glb(a.inp); v = np.asarray(v, np.float64); f = np.asarray(f, np.int64); c = np.asarray(c, np.float64)
    n = np.zeros_like(v); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    dev = 'cuda'; V = torch.tensor(np.c_[v, np.ones(len(v))], dtype=torch.float32, device=dev); F = torch.tensor(f, dtype=torch.int32, device=dev)
    N = torch.tensor(n, dtype=torch.float32, device=dev); ctx = dr.RasterizeCudaContext(); Wd, Hd = 960, 720
    ctr = v.mean(0); acc = torch.zeros(len(v), 3, device=dev); wsum = torch.zeros(len(v), device=dev); used = 0
    for k in range(0, len(c2w), a.step):
        q = np.linalg.inv(c2w[k]) @ np.r_[ctr, 1]
        if not (0.3 < q[2] < a.dist): continue
        u0 = K[k][0, 0] * q[0] / q[2] + K[k][0, 2]; v0 = K[k][1, 1] * q[1] / q[2] + K[k][1, 2]
        if not (0 < u0 < Wd and 0 < v0 < Hd): continue
        Kk = K[k]; w2c = np.linalg.inv(c2w[k]); n_, f_ = 0.05, 20
        P = np.zeros((4, 4)); P[0, 0] = 2 * Kk[0, 0] / Wd; P[0, 2] = 2 * (Kk[0, 2] + .5) / Wd - 1; P[1, 1] = 2 * Kk[1, 1] / Hd; P[1, 2] = 2 * (Kk[1, 2] + .5) / Hd - 1
        P[2, 2] = (f_ + n_) / (f_ - n_); P[2, 3] = -2 * f_ * n_ / (f_ - n_); P[3, 2] = 1
        M = torch.tensor((P @ w2c).astype(np.float32), device=dev); W2C = torch.tensor(w2c.astype(np.float32), device=dev)
        clip = (V @ M.T); r, _ = dr.rasterize(ctx, clip[None].contiguous(), F, (Hd, Wd))
        zc = (V @ W2C.T)[:, 2:3]; zb, _ = dr.interpolate(zc[None].contiguous(), r, F); zb = zb[0, ..., 0]; hit = r[0, ..., 3] > 0
        pc = V[:, :3] @ W2C[:3, :3].T + W2C[:3, 3]; zv = pc[:, 2]
        u = (Kk[0, 0] * pc[:, 0] / zv.clamp_min(1e-3) + Kk[0, 2]); vv = (Kk[1, 1] * pc[:, 1] / zv.clamp_min(1e-3) + Kk[1, 2])
        ok = (zv > 0.2) & (u >= 0) & (u < Wd - 1) & (vv >= 0) & (vv < Hd - 1)
        ui = u.long().clamp(0, Wd - 1); vi = vv.long().clamp(0, Hd - 1)
        ok &= hit[vi, ui] & ((zb[vi, ui] - zv).abs() < 0.01)
        view = torch.tensor(c2w[k][:3, 3], dtype=torch.float32, device=dev) - V[:, :3]
        cs = (N * view).sum(1) / view.norm(dim=1).clamp_min(1e-6); ok &= cs > a.cos
        if ok.sum() < 50: continue
        img = torch.tensor(cv2.cvtColor(cv2.imread(B + f'capture/rgb/{k:06d}.png'), cv2.COLOR_BGR2RGB).astype(np.float32), device=dev)
        w = torch.where(ok, cs ** 2 / zv.clamp_min(0.3) ** 2, torch.zeros_like(cs))
        acc += img[vi, ui] * w[:, None]; wsum += w; used += 1
    seen = (wsum > 0).cpu().numpy(); new = (acc / wsum.clamp_min(1e-9)[:, None]).cpu().numpy()
    c[seen] = new[seen]
    write_glb(a.out, v, f, c)
    print(f'{used} photos, {seen.mean():.2f} of {len(v):,} vertices coloured from them -> {a.out}')


def box_of(path):
    import trimesh                                     # any GLB (SAM 3D exports, textured pieces, vertex-coloured)
    v = np.asarray(trimesh.load(str(path), force='mesh', process=False).vertices, np.float64)
    return v.min(0), v.max(0)
def overlap(a, b):
    """intersection volume over the smaller box's volume"""
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    va, vb = np.prod(a[1] - a[0]), np.prod(b[1] - b[0])
    return inter / max(min(va, vb), 1e-9)
def main_objects_check():
    ap = argparse.ArgumentParser()
    ap.add_argument('--placed', required=True); ap.add_argument('--floor', type=float, required=True)
    ap.add_argument('--furniture', default='', help='folder of the RoomPlan furniture already in the room (*.glb)')
    ap.add_argument('--iou', type=float, default=0.35); ap.add_argument('--iou-small', type=float, default=0.2)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    placed = json.loads(Path(a.placed).read_text())
    kept_boxes = [box_of(g) for g in sorted(glob.glob(str(Path(a.furniture) / '*.glb'))) if not Path(g).stem.startswith(('s3d_', 'auto_'))] if a.furniture else []   # earlier automatic copies are not 'kept'
    res = []
    for p in sorted(placed, key=lambda p: -p['iou']):                  # best supported first: it wins a duplicate
        b = box_of(p['file'])
        ext = b[1] - b[0]
        why = None
        small = p['fixed'] and ext.max() < 0.7          # a ceiling speaker, a camera: tens of pixels in a photo, low IoU by nature
        if p['iou'] < (a.iou_small if small else a.iou):
            why = f"IoU {p['iou']:.2f}"
        elif not p['fixed'] and b[0][2] < a.floor - 0.03:
            why = f'{(a.floor - b[0][2]) * 100:.0f} cm under the floor'
        elif ext.max() > 3.0 or ext.max() < 0.03:
            why = f'size {ext.max():.2f} m'
        else:
            dup = max((overlap(b, q) for q in kept_boxes), default=0.0)
            if dup > 0.5:
                why = f'duplicates a kept object ({dup:.0%} of its box)'
        if why is None:
            kept_boxes.append(b)
        res.append(dict(name=p['name'], word=p['word'], file=p['file'], ok=why is None, why=why or 'ok', iou=p['iou']))
    Path(a.out).write_text(json.dumps(res, indent=1))
    bad = [r for r in res if not r['ok']]
    print(f'{len(res) - len(bad)} kept, {len(bad)} dropped')
    for r in bad:
        print(f"  {r['name']}: {r['why']}")


def main_lines_build():
    ap = argparse.ArgumentParser(); ap.add_argument('seg'); ap.add_argument('out'); ap.add_argument('out_json')
    ap.add_argument('--z0', type=float, default=0.9); ap.add_argument('--z1', type=float, default=1.95); ap.add_argument('--maxlen', type=float, default=6.0)
    ap.add_argument('--views', type=int, default=12); ap.add_argument('--drop', default=''); a = ap.parse_args()
    L = []
    for s in json.load(open(a.seg)):
        p, q = np.array(s['a']), np.array(s['b']); d = q - p; n = np.linalg.norm(d)
        if n > a.maxlen or n < 0.3 or s['views'] < a.views: continue
        if not (a.z0 < p[2] < a.z1 and a.z0 < q[2] < a.z1): continue
        if abs(d[2]) / n > 0.12: continue                                       # level runs only (risers are left to the scan)
        L.append(dict(p=p, q=q, d=d / n, r=s.get('r', 0.02), rgb=np.array(s.get('rgb', [90, 95, 100]), float), w=s['views'],
                      track=sum(1 for w in s['words'] if 'track' in w) > 0 and s['words'].count('lighting track') >= 1))
    L.sort(key=lambda s: -s['w']); out = []
    for s in L:
        dup = None
        for o in out:
            if abs(s['d'] @ o['d']) < np.cos(np.radians(5)): continue
            mid = (s['p'] + s['q']) / 2; off = mid - o['p']; perp = np.linalg.norm(off - (off @ o['d']) * o['d'])
            if perp > 1.5 * max(s['r'], o['r']) + 0.02: continue
            t = sorted([(s['p'] - o['p']) @ o['d'], (s['q'] - o['p']) @ o['d']]); T = sorted([0, (o['q'] - o['p']) @ o['d']])
            if t[1] < T[0] - 0.2 or t[0] > T[1] + 0.2: continue
            dup = o; break
        if dup is None:
            out.append(dict(s)); continue
        o = dup; ts = [0, (o['q'] - o['p']) @ o['d'], (s['p'] - o['p']) @ o['d'], (s['q'] - o['p']) @ o['d']]   # extend to the union
        t0, t1 = min(ts), max(ts); P0 = o['p']; o['p'], o['q'] = P0 + o['d'] * t0, P0 + o['d'] * t1
        wt = o['w'] + s['w']; o['r'] = (o['r'] * o['w'] + s['r'] * s['w']) / wt; o['rgb'] = (o['rgb'] * o['w'] + s['rgb'] * s['w']) / wt
        o['w'] = wt; o['track'] = o['track'] or s['track']
    print(f'{len(L)} plausible segments -> {len(out)} after merging duplicates')
    drop_ = {int(x) for x in a.drop.split(',') if x}
    out = [s_ for i_, s_ in enumerate(out) if i_ not in drop_]
    parts = []
    def prism(p, q, r, nseg):
        V, F = [], []; ax = q - p; ax /= np.linalg.norm(ax)
        u = np.cross(ax, [0, 0, 1.0]); u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 else np.array([1.0, 0, 0]); w = np.cross(ax, u)
        off = np.pi / 4 if nseg == 4 else 0
        for e in (p, q):
            for k in range(nseg):
                th = off + 2 * np.pi * k / nseg; V.append(e + r * (np.cos(th) * u + np.sin(th) * w))
        for k in range(nseg):
            a0, a1 = k, (k + 1) % nseg; F += [[a0, a0 + nseg, a1 + nseg], [a0, a1 + nseg, a1]]
        c = len(V); V += [p, q]
        for k in range(nseg):
            F += [[c, (k + 1) % nseg, k], [c + 1, nseg + k, nseg + (k + 1) % nseg]]
        return np.array(V, np.float32), np.array(F, np.int64)
    for s in out:
        r = float(np.clip(s['r'], 0.008, 0.09)); v, f = prism(s['p'], s['q'], r * (0.75 if s['track'] else 1.0), 4 if s['track'] else 16)
        im = np.zeros((8, 8, 3), np.uint8); im[:] = np.clip(s['rgb'], 0, 255)[::-1]; ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        parts.append((v, f, np.full((len(v), 2), 0.5, np.float32), buf.tobytes()))
        print(f"  {'rail' if s['track'] else 'pipe'} {np.round(s['p'], 2)} -> {np.round(s['q'], 2)}  {np.linalg.norm(s['q'] - s['p']):.2f} m  r {r * 100:.1f} cm  rgb {np.round(s['rgb']).astype(int)}  {s['w']} photos")
    write_glb_multi(a.out, parts, mime='image/jpeg')
    json.dump([dict(a=s['p'].round(4).tolist(), b=s['q'].round(4).tolist(), r=round(float(s['r']), 4), rail=bool(s['track']), photos=int(s['w'])) for s in out], open(a.out_json, 'w'), indent=1)
    print('->', a.out)


COMMANDS = {'instance_place': main_instance_place, 'piece_photo_colour': main_piece_photo_colour, 'objects_check': main_objects_check, 'lines_build': main_lines_build}


def main():
    """python -m dulleobang_ai.objects COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
