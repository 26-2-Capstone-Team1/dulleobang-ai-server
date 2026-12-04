"""Shared helpers of the texture-environment stages: mesh loading and rendering for checks, floor mosaics, the
bake's projection helpers and per-photo exposure fitting.
"""
from pathlib import Path
import argparse
import json
import os
import struct
import sys
import time

from skimage.metrics import structural_similarity
import cv2
import lpips
import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
import trimesh
import xatlas

from .util import read_glb

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
W, H = 960, 720
def load_mesh(path):
    """All textured pieces of a GLB: concatenated vertices / faces / uvs, the piece of each face and one texture per piece."""
    scene = trimesh.load(path, force='scene', process=False)
    vs, fs, uvs, piece, texs, off = [], [], [], [], [], 0
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        geom = scene.geometry[gname]
        v = np.asarray(geom.vertices, np.float64) @ T[:3, :3].T + T[:3, 3]
        uv = np.asarray(geom.visual.uv, np.float32).copy()
        uv[:, 1] = 1 - uv[:, 1]                 # trimesh turns glTF uv (top-left origin) to OpenGL; nvdiffrast row 0 = top
        mat = geom.visual.material
        img = getattr(mat, 'baseColorTexture', None) or getattr(mat, 'image', None)
        vs.append(v.astype(np.float32)), uvs.append(uv), fs.append(np.asarray(geom.faces, np.int32) + off)
        piece.append(np.full(len(geom.faces), len(texs), np.int32))
        texs.append(np.asarray(img.convert('RGB'), np.float32) / 255)
        off += len(v)
    return np.concatenate(vs), np.concatenate(fs), np.concatenate(uvs), np.concatenate(piece), texs
def projection(K, near=0.05, far=50.0):
    """OpenCV pinhole (pixel centres at +0.5) -> OpenGL clip matrix for a camera looking down +z with y down."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.zeros((4, 4), np.float32)
    P[0, 0], P[0, 2] = 2 * fx / W, 1 - 2 * (cx + 0.5) / W
    P[1, 1], P[1, 2] = 2 * fy / H, 1 - 2 * (cy + 0.5) / H
    P[2, 2], P[2, 3] = (far + near) / (far - near), -2 * far * near / (far - near)
    P[3, 2] = 1
    # OpenCV camera (x right, y down, z forward) -> clip. nvdiffrast's output row 0 is clip y = -1, which is the top
    # row of the photo here (y down), so no flip.
    P[1, 1], P[1, 2] = 2 * fy / H, 2 * (cy + 0.5) / H - 1
    P[0, 2] = 2 * (cx + 0.5) / W - 1
    return P
def main_render_eval():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--glb', required=True, help='file in web/pointmesh/<capture>/ or a path')
    ap.add_argument('--poses', default=None)
    ap.add_argument('--views', default='held', choices=['held', 'all'])
    ap.add_argument('--save', type=int, default=6)
    ap.add_argument('--save-views', default='', help='comma-separated views to save regardless of --save')
    ap.add_argument('--only-room', default=None, help='folder of 960x720 masks NNNN.png (255 = furniture/people/clutter): score the other pixels only')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    glb = Path(a.glb) if Path(a.glb).exists() else WEB / a.capture / a.glb
    out = Path(a.out) if a.out else glb.with_name(glb.stem + '_eval')
    out.mkdir(parents=True, exist_ok=True)
    bundle = SCENES / f'{a.capture}_960_rgbd' / 'capture'
    rows = json.loads((bundle / 'frames.json').read_text())
    if a.poses:
        z = np.load(a.poses)
        c2w, K = z['c2w'], z['K']
    else:
        c2w, K = np.load(bundle / 'device_poses.npy'), np.load(bundle / 'intrinsics.npy')
    views = [i for i in range(len(rows)) if a.views == 'all' or i % 8 == 0]

    v, f, uv, piece, texs = load_mesh(glb)
    dev = 'cuda'
    glctx = dr.RasterizeCudaContext()
    vt = torch.from_numpy(v).to(dev)
    ft = torch.from_numpy(f).to(dev)
    uvt = torch.from_numpy(uv).to(dev)
    tts = [torch.from_numpy(t).to(dev)[None] for t in texs]
    piece_t = torch.from_numpy(piece).to(dev).long()
    vh = torch.cat([vt, torch.ones_like(vt[:, :1])], 1)
    lp = lpips.LPIPS(net='alex', verbose=False).to(dev)
    rows_out = []
    for n, i in enumerate(views):
        w2c = np.linalg.inv(c2w[i]).astype(np.float32)
        M = torch.from_numpy(projection(K[i]) @ w2c).to(dev)
        clip = (vh @ M.T)[None].contiguous()
        rast, _ = dr.rasterize(glctx, clip, ft, (H, W))
        tc, tcd = dr.interpolate(uvt[None], rast, ft, rast_db=None, diff_attrs=None)
        tri = rast[0, ..., 3].long() - 1
        pid = torch.where(tri >= 0, piece_t[tri.clamp_min(0)], torch.full_like(tri, -1))
        col = torch.zeros(H, W, 3, device=dev)
        for k, tt in enumerate(tts):
            sel = pid == k
            if sel.any():
                col[sel] = dr.texture(tt, tc, filter_mode='linear')[0][sel]
        cover = (rast[0, ..., 3] > 0)
        photo = cv2.cvtColor(cv2.imread(str(bundle / rows[i]['rgb'])), cv2.COLOR_BGR2RGB)
        photo = cv2.resize(photo, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        pt = torch.from_numpy(photo).to(dev)
        if a.only_room and (Path(a.only_room) / f'{i:04d}.png').exists():
            cover = cover & ~torch.from_numpy(cv2.imread(str(Path(a.only_room) / f'{i:04d}.png'), 0) > 127).to(dev)
        m = cover[..., None].float()
        render = col * m + pt * (1 - m)                              # uncovered pixels do not count against the mesh
        mse = (((render - pt) ** 2) * m).sum() / (m.sum() * 3).clamp_min(1)
        psnr = float(-10 * torch.log10(mse.clamp_min(1e-10)))
        # colour-corrected PSNR (as the PoC's "cc"): one 3x4 affine colour map per view, fitted on the scored pixels,
        # so the photo's own exposure / white balance does not count against the texture
        sel = cover.reshape(-1)
        Xr = torch.cat([render.reshape(-1, 3)[sel], torch.ones(int(sel.sum()), 1, device=dev)], 1)
        Yp = pt.reshape(-1, 3)[sel]
        A = torch.linalg.lstsq(Xr, Yp).solution if len(Xr) > 100 else None
        psnr_cc = float('nan')
        if A is not None:
            mse_cc = ((Xr @ A - Yp) ** 2).mean()
            psnr_cc = float(-10 * torch.log10(mse_cc.clamp_min(1e-10)))
        rn, pn = render.cpu().numpy(), photo
        ssim = structural_similarity(rn, pn, channel_axis=2, data_range=1.0)
        with torch.no_grad():
            lpv = float(lp(render.permute(2, 0, 1)[None] * 2 - 1, pt.permute(2, 0, 1)[None] * 2 - 1))
        rows_out.append(dict(view=i, psnr=psnr, psnr_cc=psnr_cc, ssim=float(ssim), lpips=lpv, cover=float(cover.float().mean())))
        if n < a.save or str(i) in a.save_views.split(','):
            diff = np.clip(np.abs(rn - pn) * 3, 0, 1)
            pure = (col * (rast[0, ..., 3:4] > 0).float() + 0.5 * (rast[0, ..., 3:4] == 0).float()).cpu().numpy()   # grey = no mesh
            strip = np.concatenate([pn, pure, diff], 1)
            cv2.imwrite(str(out / f'{i:04d}.jpg'), cv2.cvtColor((strip * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    s = {k: float(np.nanmean([r[k] for r in rows_out])) for k in ('psnr', 'psnr_cc', 'ssim', 'lpips', 'cover')}   # psnr_cc: NaN when too few room pixels to fit
    s.update(views=len(rows_out), glb=str(glb), poses=a.poses or 'arkit')
    (out / 'metrics.json').write_text(json.dumps(dict(summary=s, views=rows_out), indent=1))
    print(json.dumps(s))


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
def floor_plane(v):
    """The floor n.x + d = 0 (n up) fitted to the vertices within 4 cm of the lowest percentile, and its axes e1, e2
    (the same convention as texture_inpaint's plane images)."""
    z0 = np.percentile(v[:, 2], 1)
    p = v[np.abs(v[:, 2] - z0) < 0.04]
    for _ in range(3):
        c = p.mean(0)
        n = np.linalg.svd(p - c, full_matrices=False)[2][2]
        n = n if n[2] > 0 else -n
        d = -n @ c
        p = v[np.abs(v @ n + d) < 0.02]
    e1 = np.cross(n, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return n, d, e1, e2, p
def rectify(i, rows, bundle, masks, c2w, K, n, d, e1, e2, lo, px, shape, a):
    """Photo i on the floor grid: (y0, x0, rgb uint8, valid bool, score float32) for its bounding box, or None."""
    R, c = c2w[i][:3, :3], c2w[i][:3, 3]
    h = float(n @ c + d)
    if h < 0:                                                          # the camera on the plane's back side: flip
        n, d, h = -n, -d, -h
    if not 0.3 < h < (2.5 if a.kind == 'floor' else 6.0):
        return None
    # floor points the photo can see: corners of the image hit on the plane
    Ki = K[i]
    cs = []
    for gx, gy in ((0, 0), (959, 0), (0, 719), (959, 719), (480, 360)):
        ray = R @ np.array([(gx - Ki[0, 2]) / Ki[0, 0], (gy - Ki[1, 2]) / Ki[1, 1], 1.0])
        den = n @ ray
        t = -h / den if den < -1e-3 else 6.0                              # rays above the horizon: clip at 6 m
        t = min(t, 6.0)
        q = c + t * ray
        cs.append([(q - lo[0] * e1 - lo[1] * e2) @ e1, (q - lo[0] * e1 - lo[1] * e2) @ e2])
    cs = np.array(cs) / px
    x0, y0 = max(0, int(cs[:, 0].min())), max(0, int(cs[:, 1].min()))
    x1, y1 = min(shape[1], int(cs[:, 0].max()) + 1), min(shape[0], int(cs[:, 1].max()) + 1)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    a1 = lo[0] + xx * px; a2 = lo[1] + yy * px
    pts = a1[..., None] * e1 + a2[..., None] * e2 - d * n                 # on the plane
    cam = (pts - c) @ R
    zc = cam[..., 2]
    front = zc > 0.15
    zs = np.where(front, zc, 1.0)
    mx = (cam[..., 0] / zs * Ki[0, 0] + Ki[0, 2]).astype(np.float32)
    my = (cam[..., 1] / zs * Ki[1, 1] + Ki[1, 2]).astype(np.float32)
    inside = front & (mx > 4) & (my > 4) & (mx < 955) & (my < 715)
    if inside.sum() < 2000:
        return None
    rgb = cv2.cvtColor(cv2.imread(str(bundle / 'capture' / rows[i]['rgb'])), cv2.COLOR_BGR2RGB)
    sx = rgb.shape[1] / 960.0
    out = cv2.remap(rgb, (mx + 0.5) * sx - 0.5, (my + 0.5) * sx - 0.5, cv2.INTER_LINEAR, borderValue=0)
    mk = cv2.imread(str(masks / f'{i:04d}.png'), 0)
    if mk is not None:
        mk = cv2.dilate(mk, np.ones((9, 9), np.uint8))
        inside &= cv2.remap(mk, mx, my, cv2.INTER_NEAREST) < 128
    dep = cv2.imread(str(bundle / 'capture' / rows[i]['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    ds = dep.shape[1] / 960.0
    dz = cv2.remap(dep, (mx + 0.5) * ds - 0.5, (my + 0.5) * ds - 0.5, cv2.INTER_NEAREST)
    # something stands between the camera and the floor when LiDAR says it is clearly nearer than the plane
    # (a grazing floor reads a little far or near, so only a clear 6 % / 8 cm shortfall counts)
    inside &= ~((dz > 0) & (dz < zc - np.maximum(0.08, 0.06 * zc)))
    if a.kind != 'floor':                                              # a wall seen through glass / a door: not the wall
        inside &= ~((dz > 0) & (dz > zc + np.maximum(0.08, 0.06 * zc)))
    ray_dir = (pts - c) / np.linalg.norm(pts - c, axis=-1, keepdims=True)
    cosi = np.abs(ray_dir @ n)
    inside &= cosi > a.min_cos
    dist = np.linalg.norm(pts - c, axis=-1)
    # px footprint of one photo pixel on the floor (smaller = sharper): dist / (f cos)
    foot = dist / (Ki[0, 0] * np.maximum(cosi, 1e-3))
    score = (1.0 / foot) * cosi                                        # resolution, then head-on
    # glare: bright and grey compared with the floor colour around it
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
    glare = (hsv[..., 2] > 200) & (hsv[..., 1] < 70)
    glare = cv2.dilate(glare.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    score = np.where(glare, score * 0.05, score)
    # far from the photo border: lens shading and rolling shutter are worst there
    border = np.minimum.reduce([mx, my, 959 - mx, 719 - my]) / 60.0
    score *= np.clip(border, 0.2, 1.0)
    inside = cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return y0, x0, out, inside, np.where(inside, score, 0).astype(np.float32)
def highpass(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 6)
def pair_shift(A, B):
    """Shift of B relative to A (where B's content sits in A's frame minus where it sits in B's) on their overlap."""
    (ya, xa, ra, va, _), (yb, xb, rb, vb, _) = A, B
    y0, x0 = max(ya, yb), max(xa, xb)
    y1, x1 = min(ya + va.shape[0], yb + vb.shape[0]), min(xa + va.shape[1], xb + vb.shape[1])
    if y1 - y0 < 64 or x1 - x0 < 64:
        return None
    m = va[y0 - ya:y1 - ya, x0 - xa:x1 - xa] & vb[y0 - yb:y1 - yb, x0 - xb:x1 - xb]
    if m.sum() < 8000:
        return None
    ga = highpass(ra[y0 - ya:y1 - ya, x0 - xa:x1 - xa]); gb = highpass(rb[y0 - yb:y1 - yb, x0 - xb:x1 - xb])
    w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4)
    ga, gb = ga * w, gb * w
    (dx, dy), resp = cv2.phaseCorrelate(gb.astype(np.float64), ga.astype(np.float64))
    return dx, dy, resp, int(m.sum())
def build(a, name, kind, n, d, e1, e2, lo, W, H, out_path, t0):
    a.kind = kind
    print(f'{name}: plane n {np.round(n, 4)} d {d:.4f}, {W} x {H} px at {a.px * 1000:.0f} mm', flush=True)
    bundle = SCENES / f'{a.capture}_960_rgbd'
    rows = json.loads((bundle / 'capture/frames.json').read_text())
    masks = SCENES / f'{a.capture}_mesh/ws_scene/masks_sam3/occluders_boxes'
    z = np.load(a.poses)
    c2w, K = z['c2w'], z['K']
    ids = [i for i in range(0, len(c2w), a.every) if a.holdout <= 0 or i % a.holdout != 0]
    views = {}
    for i in ids:
        r = rectify(i, rows, bundle, masks, c2w, K, n, d, e1, e2, lo, a.px, (H, W), a)
        if r is not None:
            views[i] = r
    print(f'{name}: {len(views)} photos see it  {time.time() - t0:.0f}s', flush=True)
    if len(views) < a.min_photos:
        print(f'{name}: fewer than {a.min_photos} photos, left to the bake', flush=True)
        return
    # pairwise registration on the overlaps
    keys = sorted(views)
    boxes = {i: (views[i][0], views[i][1], views[i][0] + views[i][3].shape[0], views[i][1] + views[i][3].shape[1]) for i in keys}
    pairs = []
    for ai, i in enumerate(keys):
        for j in keys[ai + 1:]:
            bi, bj = boxes[i], boxes[j]
            if min(bi[2], bj[2]) - max(bi[0], bj[0]) < 64 or min(bi[3], bj[3]) - max(bi[1], bj[1]) < 64:
                continue
            r = pair_shift(views[i], views[j])
            if r is not None and r[2] > 0.08 and np.hypot(r[0], r[1]) < 0.15 / a.px:
                pairs.append((i, j, *r))
    if len(pairs) == 0:                                               # too few photos overlap on this plane
        print(f'{name}: no registered pairs, skipped', flush=True)
        return
    sh = np.array([np.hypot(p[2], p[3]) for p in pairs]) * a.px * 1000
    print(f'{len(pairs)} registered pairs  {time.time() - t0:.0f}s; photo-to-photo offset on the floor: '
          f'median {np.median(sh):.1f} mm, p75 {np.percentile(sh, 75):.1f}, p90 {np.percentile(sh, 90):.1f}, max {sh.max():.1f}', flush=True)
    if a.measure_only or len(pairs) == 0:
        return
    # one shift per photo: least squares  s_j - s_i = -(measured)  (weights = response x overlap), mean shift 0
    idx = {k: q for q, k in enumerate(keys)}
    rows_A, rhs, wts = [], [], []
    for i, j, dx, dy, resp, ov in pairs:
        r = np.zeros(len(keys)); r[idx[j]] = 1; r[idx[i]] = -1
        rows_A.append(r); rhs.append((dx, dy)); wts.append(resp * np.sqrt(ov))
    A = np.array(rows_A); bv = np.array(rhs); wv = np.array(wts)[:, None]
    A = np.vstack([A * wv, np.ones((1, len(keys))) * wv.max()]); bv = np.vstack([bv * wv, [[0, 0]]])
    s = np.zeros((len(keys), 2))
    for it in range(3):                                                # re-weight away the bad pairs (wrong peaks)
        s = np.linalg.lstsq(A, bv, rcond=None)[0]
        res = np.linalg.norm(A[:-1] @ s - bv[:-1], axis=1) / wv[:, 0]
        k = np.where(res > max(2.0, 3 * np.median(res)), 0.0, 1.0)[:, None]
        A[:-1] *= np.where(k > 0, 1, 1e-3); bv[:-1] *= np.where(k > 0, 1, 1e-3)
    sh2 = []
    for i, j, dx, dy, resp, ov in pairs:
        sh2.append(np.hypot(dx - (s[idx[j], 0] - s[idx[i], 0]), dy - (s[idx[j], 1] - s[idx[i], 1])))
    sh2 = np.array(sh2) * a.px * 1000
    print(f'after one shift per photo: residual median {np.median(sh2):.1f} mm, p90 {np.percentile(sh2, 90):.1f}; '
          f'photo shifts median {np.median(np.linalg.norm(s, axis=1)) * a.px * 1000:.1f} mm', flush=True)
    if np.median(sh2) > 5.0:                                           # plain paint: the matches are noise, keep the poses
        s[:] = 0
        print(f'{name}: registration not trusted (residual median {np.median(sh2):.1f} mm), photos left where the poses put them', flush=True)
    # mosaic: per pixel the best-scoring photo (after its shift), seams hidden by pyramid blending of the labels
    best = np.zeros((H, W), np.float32); lab = np.full((H, W), -1, np.int32)
    for q, i in enumerate(keys):
        y0, x0, rgb, val, sc = views[i]
        M = np.float32([[1, 0, s[q, 0]], [0, 1, s[q, 1]]])                 # content moves by +s in the floor frame
        h_, w_ = val.shape
        sc = cv2.warpAffine(sc, M, (w_, h_), flags=cv2.INTER_NEAREST)
        sub = best[y0:y0 + h_, x0:x0 + w_]
        hit = sc > sub
        sub[hit] = sc[hit]; lab[y0:y0 + h_, x0:x0 + w_][hit] = q
    lab_s = cv2.medianBlur(lab.astype(np.float32), 5).astype(np.int32)  # no single-pixel islands
    lab = np.where(lab >= 0, lab_s, -1)
    levels = 5
    def pyr(img):
        g = [img]
        for _ in range(levels):
            g.append(cv2.pyrDown(g[-1]))
        return g
    Hp, Wp = (H + 31) // 32 * 32, (W + 31) // 32 * 32
    acc = None; wsum = None
    for q in np.unique(lab[lab >= 0]):
        i = keys[q]
        y0, x0, rgb, val, sc = views[i]
        M = np.float32([[1, 0, s[q, 0]], [0, 1, s[q, 1]]])
        h_, w_ = val.shape
        im = np.zeros((Hp, Wp, 3), np.float32); vm = np.zeros((Hp, Wp), np.float32)
        im[y0:y0 + h_, x0:x0 + w_] = cv2.warpAffine(rgb, M, (w_, h_), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        vm[y0:y0 + h_, x0:x0 + w_] = cv2.warpAffine(val.astype(np.uint8), M, (w_, h_), flags=cv2.INTER_NEAREST)
        lm = np.zeros((Hp, Wp), np.float32); lm[:H, :W] = (lab == q)
        # the label mask's pyramid (soft at coarse levels); the image's Laplacian pyramid, filled outside its valid
        # area by pushing its own colours outward so the soft seam never mixes in black
        fill = cv2.inpaint((im * 255).astype(np.uint8), ((vm == 0) & (cv2.dilate(lm, np.ones((65, 65), np.uint8)) > 0)).astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
        gi = pyr(fill); gm = pyr(lm)
        lp = [gi[k] - cv2.pyrUp(gi[k + 1], dstsize=gi[k].shape[1::-1]) for k in range(levels)] + [gi[levels]]
        if acc is None:
            acc = [np.zeros_like(x) for x in lp]; wsum = [np.zeros(x.shape[:2], np.float32) for x in lp]
        for k in range(levels + 1):
            acc[k] += lp[k] * gm[k][..., None]; wsum[k] += gm[k]
    lp = [acc[k] / np.maximum(wsum[k], 1e-6)[..., None] for k in range(levels + 1)]
    out = lp[levels]
    for k in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=lp[k].shape[1::-1]) + lp[k]
    out = np.clip(out[:H, :W], 0, 1)
    have = lab >= 0
    # the floor region: what was seen, its holes closed (clutter, chair feet); clutter on it (metal legs, cables) and the
    # holes are filled by LaMa from the sharp registered floor around them, which carries the plank seams straight on
    reg = cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((int(0.25 / a.px) | 1,) * 2, np.uint8))
    cnt, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    region = np.zeros_like(reg)
    for cc in cnt:
        if cv2.contourArea(cc) * a.px ** 2 > 0.5:
            cv2.drawContours(region, [cc], -1, 1, -1)
    region = region > 0
    hole = region & (~have | (clutter(out, have, a.px) if kind == 'floor' else False))
    if a.lama and kind == 'floor' and hole.any():
        import torch
        from .fill import LAMA, lama_fill
        lama = torch.jit.load(LAMA, map_location='cuda').eval()
        out = np.where(region[..., None], lama_fill(lama, out.astype(np.float32), hole, 'cuda'), out)
        print(f'LaMa refilled {hole.sum() / region.sum():.3f} of the floor (holes + clutter)', flush=True)
    have = region if kind == 'floor' else have      # walls / ceiling: only what was seen (unseen keeps the texture)
    np.savez_compressed(out_path, image=(np.clip(out, 0, 1) * 255).astype(np.uint8), have=have, n=n, d=d, e1=e1, e2=e2, lo=np.array(lo), px=a.px, kind=kind)
    cv2.imwrite(str(Path(out_path).with_suffix('.jpg')), cv2.cvtColor((out * have[..., None] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f'{have.mean():.2f} of the floor box from {len(np.unique(lab[have]))} photos -> {out_path}  {time.time() - t0:.0f}s')
def planes(v, capture, which, front=()):
    """(name, kind, n, d, e1, e2, vertices on it) of the floor, the ceiling and each RoomPlan wall, fitted to the shell."""
    out = []
    if 'floor' in which:
        n, d, e1, e2, p = floor_plane(v)
        out.append(('floor', 'floor', n, d, e1, e2, p))
    if 'ceiling' in which:
        # the ceiling: the height where most up / down-facing area sits in the top 40 cm (a high object's top under
        # the 99th percentile caught it once)
        top = v[:, 2] > np.percentile(v[:, 2], 99) - 0.4
        hist, edges = np.histogram(v[top, 2], bins=80)
        z1 = float(edges[np.argmax(hist)] + (edges[1] - edges[0]) / 2)
        p = v[np.abs(v[:, 2] - z1) < 0.04]
        for _ in range(3):
            c = p.mean(0); n = np.linalg.svd(p - c, full_matrices=False)[2][2]; n = n if n[2] > 0 else -n; d = -n @ c
            p = v[np.abs(v @ n + d) < 0.02]
        e1 = np.cross(n, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
        out.append(('ceiling', 'ceiling', n, d, e1, np.cross(n, e1), p))
    if 'walls' in which:
        src = Path(json.loads((SCENES / f'{capture}_960_rgbd/scene.json').read_text())['source'])
        rp = json.loads((src / 'roomplan.json').read_text())
        A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]               # ARKit -> bundle (z up)
        for k, w in enumerate(rp['walls']):
            M = A @ np.array(w['transform']).reshape(4, 4).T
            n = M[:3, 2]; n = n / np.linalg.norm(n); d = -n @ M[:3, 3]
            loc = (np.c_[v, np.ones(len(v))] @ np.linalg.inv(M).T)[:, :3]
            hw = np.array(w['dimensions'][:2]) / 2
            ext = (np.abs(loc[:, 0]) < hw[0] + 0.05) & (np.abs(loc[:, 1]) < hw[1] + 0.05)
            for tol in (0.08, 0.03, 0.02):                              # RoomPlan walls are cm off: refit to the shell
                p = v[ext & (np.abs(v @ n + d) < tol)]
                if len(p) < 500:
                    break
                c = p.mean(0); m = np.linalg.svd(p - c, full_matrices=False)[2][2]; m = m * np.sign(m @ n); n, d = m, -m @ c
            if len(p) < 500:
                continue
            e1 = np.cross(n, [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
            out.append((f'wall{k}', 'wall', n, d, e1, np.cross(n, e1), p))
            # the other face of a partition (the bathroom side of the wall between it and the room): a sheet of shell
            sgn = 1.0 if k in front else -1.0
            sd = (v[ext] @ n + d) * -sgn                                # as if behind: -0.25 .. -0.04
            back = v[ext][(sd < -0.04) & (sd > -0.25)]
            if len(back) > 3000:
                hist, edges = np.histogram((back @ n + d) * -sgn, bins=42, range=(-0.25, -0.04))
                j = int(np.argmax(hist)); zb = (edges[j] + edges[j + 1]) / 2
                q = back[np.abs((back @ n + d) * -sgn - zb) < 0.015]
                if len(q) > 2000:
                    along = q @ e1; up = q[:, 2]
                    if np.ptp(np.percentile(along, [2, 98])) > 0.5 and np.ptp(np.percentile(up, [2, 98])) > 1.0:
                        for tol in (0.03, 0.02):
                            c = q.mean(0); m = np.linalg.svd(q - c, full_matrices=False)[2][2]; m = sgn * m * np.sign(m @ n)
                            nb, db = m, -m @ c
                            q = v[ext & (np.abs(v @ nb + db) < tol)]
                        if len(q) > 2000:
                            eb = np.cross(nb, [0, 0, 1.0]); eb /= np.linalg.norm(eb)
                            # cut where another RoomPlan wall meets this face (the bathroom's end wall): each side is its
                            # own plane (wall12b, wall12c, ...) - the bathroom's side tile, the kitchen's side paint
                            cuts = []
                            for k2, w2 in enumerate(rp['walls']):
                                if k2 == k:
                                    continue
                                M2 = A @ np.array(w2['transform']).reshape(4, 4).T; n2 = M2[:3, 2] / np.linalg.norm(M2[:3, 2])
                                if abs(n2 @ nb) > 0.3:
                                    continue
                                ends2 = [M2[:3, 3] - M2[:3, 0] * w2['dimensions'][0] / 2, M2[:3, 3] + M2[:3, 0] * w2['dimensions'][0] / 2]
                                if min(abs(e_ @ nb + db) for e_ in ends2) < 0.3:   # it reaches this face
                                    cuts.append(float(M2[:3, 3] @ eb))
                            al_ = q @ eb; bounds = [-np.inf] + sorted(c_ for c_ in cuts if al_.min() + 0.3 < c_ < al_.max() - 0.3) + [np.inf]
                            for j_, (b0, b1) in enumerate(zip(bounds[:-1], bounds[1:])):
                                qs = q[(al_ > b0) & (al_ < b1)]
                                if len(qs) > 1500:
                                    out.append((f'wall{k}' + 'bcdefg'[j_], 'wall', nb, db, eb, np.cross(nb, eb), qs))
    return out
def main_floor_mosaic():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--poses', required=True)
    ap.add_argument('--out', required=True, help='floor: this .npz; other planes: <stem>_<plane>.npz next to it')
    ap.add_argument('--planes', default='floor', help='comma list of floor, ceiling, walls')
    ap.add_argument('--min-photos', type=int, default=60, help='a plane fewer photos see is left to the bake (a sparse mosaic '
                    'of few photos did worse than the blended bake on the one-room)')
    ap.add_argument('--only', default='', help='comma list of plane names (floor, ceiling, wall3, ...) to build')
    ap.add_argument('--px', type=float, default=0.004)
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--min-cos', type=float, default=0.45, help='views more grazing than this never paint the plane')
    ap.add_argument('--holdout', type=int, default=8, help='skip every n-th photo (the evaluation views)')
    ap.add_argument('--measure-only', action='store_true')
    ap.add_argument('--lama', type=int, default=1, help='1: fill holes and clutter on the floor with LaMa (GPU)')
    a = ap.parse_args()
    if not Path(a.out).is_absolute():                                  # a bare name lives with the capture's other files
        a.out = str(WEB / a.capture / a.out)
    t0 = time.time()
    v, f, _ = read_glb(WEB / a.capture / a.mesh)
    v = v.astype(np.float64)
    for name, kind, n, d, e1, e2, fp in planes(v, a.capture, a.planes.split(',')):
        if a.only and name not in a.only.split(','):
            continue
        p1, p2 = fp @ e1, fp @ e2
        lo = (np.percentile(p1, 0.2) - 0.1, np.percentile(p2, 0.2) - 0.1)
        W = int((np.percentile(p1, 99.8) + 0.1 - lo[0]) / a.px); H = int((np.percentile(p2, 99.8) + 0.1 - lo[1]) / a.px)
        out = a.out if kind == 'floor' else str(Path(a.out).with_name(Path(a.out).stem + f'_{name}.npz'))
        build(a, name, kind, n, d, e1, e2, lo, W, H, out, t0)
def clutter(img, have, px):
    """Things left on a coloured floor (metal chair legs, black cables, white paper): pixels much greyer or much darker
    than the floor around them (a 15 cm neighbourhood), grown by 1.5 cm. Only on a clearly coloured floor (wood); a grey
    floor (carpet, concrete) gets no colour test."""
    hsv = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    sat, val = hsv[..., 1], hsv[..., 2]
    if np.median(sat[have]) < 25:                                       # a grey floor (carpet, concrete): no colour test
        return np.zeros_like(have)
    k = int(0.15 / px) | 1
    hv = have.astype(np.float32)
    msat = cv2.blur(sat * hv, (k, k)) / np.maximum(cv2.blur(hv, (k, k)), 1e-3)
    mval = cv2.blur(val * hv, (k, k)) / np.maximum(cv2.blur(hv, (k, k)), 1e-3)
    # metal (chair legs, socket lids): clearly greyer and either darker or shinier than the floor round it
    bad = have & (((sat < 0.45 * msat) & ((val < 0.85 * mval) | (val > 1.15 * mval))) | (val < 0.5 * mval))
    # faint ghosts (a chair leg half blended into the floor): thin (< 3 cm) lines that are clearly less saturated than
    # the floor around them; plank seams are thin too but keep the wood's colour, so they stay
    desat = np.clip(msat - sat, 0, None) * have
    kt = int(0.03 / px) | 1
    thin = cv2.morphologyEx(desat, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kt, kt)))
    bad |= have & (thin > 0.3 * msat) & (sat < 0.8 * msat)
    # pale streaks (a chair leg seen at a slant, blended in as a whitish band up to 8 cm wide): paler and brighter
    kw = int(0.08 / px) | 1
    wide = cv2.morphologyEx(desat, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kw)))
    bad |= have & (wide > 0.25 * msat) & (sat < 0.75 * msat) & (val > 1.03 * mval)
    # dark cords and leg shadows: thin lines clearly darker than around them, wider than a plank seam (1-2 mm)
    dark = cv2.morphologyEx(val * have, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kt, kt)))
    dk = (have & (dark > 0.18 * mval)).astype(np.uint8)
    dk = cv2.morphologyEx(dk, cv2.MORPH_OPEN, np.ones((max(2, int(0.006 / px)),) * 2, np.uint8))
    bad |= dk > 0
    # a colour the floor does not have (the orange walls mirrored in the gloss, a red sticker): chroma far past the
    # floor's own spread, in pieces smaller than half a square metre (a rug or another material is larger and stays)
    lab = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    c0, c90 = np.median(chroma[have]), np.percentile(chroma[have], 90)
    odd = (have & (chroma > c90 + max(12.0, 2 * (c90 - c0)))).astype(np.uint8)
    odd = cv2.morphologyEx(odd, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(odd)
    small = np.zeros(n_, bool); small[1:] = st_[1:, 4] * px * px < 0.5
    bad |= small[lab_]
    k3 = int(0.30 / px) | 1
    msat3 = cv2.blur(sat * hv, (k3, k3)) / np.maximum(cv2.blur(hv, (k3, k3)), 1e-3)
    mval3 = cv2.blur(val * hv, (k3, k3)) / np.maximum(cv2.blur(hv, (k3, k3)), 1e-3)
    sat_s = cv2.GaussianBlur(sat, (0, 0), 0.01 / px); val_s = cv2.GaussianBlur(val, (0, 0), 0.01 / px)
    pale = (have & (sat_s < 0.75 * msat3) & (val_s > 1.04 * mval3)).astype(np.uint8)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(pale)
    a_ = st_[:, 4] * px * px
    okb = np.zeros(n_, bool); okb[1:] = (a_[1:] >= 2e-3) & (a_[1:] <= 4e-2)
    bad |= okb[lab_]
    # short brown streaks (a cable or a leg's edge, darker and more saturated than the wood round it)
    streak = (have & (dark > 0.10 * mval) & (sat > 1.25 * msat)).astype(np.uint8)
    streak = cv2.morphologyEx(streak, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    bad |= streak > 0
    # specks (grain, a pore, noise) are not things: pieces under 4 cm2 go, then a 1 cm margin
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8))
    keep = np.zeros(n_, bool); keep[1:] = st_[1:, 4] * px * px >= 4e-4
    bad = keep[lab_].astype(np.uint8)
    return cv2.dilate(bad, np.ones((int(0.01 / px) * 2 + 1,) * 2, np.uint8)) > 0


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
PW, PH = 1920, 1440
def clip_matrix(K, w2c, W, H, near=0.05, far=50.0):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.zeros((4, 4))
    P[0, 0], P[0, 2] = 2 * fx / W, 2 * (cx + 0.5) / W - 1
    P[1, 1], P[1, 2] = 2 * fy / H, 2 * (cy + 0.5) / H - 1
    P[2, 2], P[2, 3] = (far + near) / (far - near), -2 * far * near / (far - near)
    P[3, 2] = 1
    return (P @ w2c).astype(np.float32)
def write_glb(path, vertices, faces, uvs, image_bytes, mime):
    vertices = np.ascontiguousarray(vertices, '<f4')
    uvs = np.ascontiguousarray(uvs, '<f4')
    idx = np.ascontiguousarray(faces, '<u4')
    blobs = [vertices.tobytes(), uvs.tobytes(), idx.tobytes(), bytes(image_bytes)]
    pad = [b + b'\0' * (-len(b) % 4) for b in blobs]
    off = np.cumsum([0] + [len(b) for b in pad]).tolist()
    doc = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)], extensionsUsed=['KHR_materials_unlit'],
               meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, TEXCOORD_0=1), indices=2, material=0)])],
               materials=[dict(doubleSided=True, extensions=dict(KHR_materials_unlit={}),
                               pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=1))],
               textures=[dict(source=0, sampler=0)],
               samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],      # trilinear: charts are padded
               images=[dict(bufferView=3, mimeType=mime)], buffers=[dict(byteLength=off[-1])],
               bufferViews=[dict(buffer=0, byteOffset=off[0], byteLength=len(blobs[0]), target=34962),
                            dict(buffer=0, byteOffset=off[1], byteLength=len(blobs[1]), target=34962),
                            dict(buffer=0, byteOffset=off[2], byteLength=len(blobs[2]), target=34963),
                            dict(buffer=0, byteOffset=off[3], byteLength=len(blobs[3]))],
               accessors=[dict(bufferView=0, componentType=5126, count=len(vertices), type='VEC3', min=vertices.min(0).tolist(), max=vertices.max(0).tolist()),
                          dict(bufferView=1, componentType=5126, count=len(uvs), type='VEC2'),
                          dict(bufferView=2, componentType=5125, count=idx.size, type='SCALAR')])
    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    data = b''.join(pad)
    with open(path, 'wb') as s:
        s.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(data)) + struct.pack('<II', len(text), 0x4E4F534A) + text
                + struct.pack('<II', len(data), 0x004E4942) + data)
def push_pull(img, mask):
    """Fill texels where mask is False from their neighbours, coarse to fine (keeps chart interiors untouched)."""
    if min(img.shape[:2]) <= 2 or mask.all():
        return img
    w = mask.float()[..., None]
    small = F.avg_pool2d((img * w).permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
    sw = F.avg_pool2d(w.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
    small = small / sw.clamp_min(1e-8)
    filled = push_pull(small, sw[..., 0] > 0)
    up = F.interpolate(filled.permute(2, 0, 1)[None], size=img.shape[:2], mode='bilinear', align_corners=False)[0].permute(1, 2, 0)
    return torch.where(mask[..., None], img, up)
def main_texture_bake():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--mesh', default='tsdf.glb')
    ap.add_argument('--poses', default=None)
    ap.add_argument('--res', type=int, default=8192)
    ap.add_argument('--power', type=float, default=4.0, help='weight exponent: higher favours the single best view')
    ap.add_argument('--gain-rounds', type=int, default=2)
    ap.add_argument('--exclude', default=None, help='folder of 960x720 masks NNNN.png (255 = not the room: furniture, people, clutter); those pixels never paint the texture')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    t0 = time.time()
    dev = 'cuda'
    bundle = SCENES / f'{a.capture}_960_rgbd'
    source = Path(json.loads((bundle / 'scene.json').read_text())['source'])
    if a.poses:
        z = np.load(a.poses)
        c2w, K960 = z['c2w'], z['K']
    else:
        c2w, K960 = np.load(bundle / 'capture/device_poses.npy'), np.load(bundle / 'capture/intrinsics.npy')
    K = K960 * 2
    K[:, 2, 2] = 1
    K[:, 0, 2], K[:, 1, 2] = (K960[:, 0, 2] + 0.5) * 2 - 0.5, (K960[:, 1, 2] + 0.5) * 2 - 0.5
    N = len(c2w)
    excl = Path(a.exclude) if a.exclude else None
    out_dir = WEB / a.capture
    mesh_path = Path(a.mesh) if Path(a.mesh).exists() else out_dir / a.mesh

    # ---- mesh + atlas
    v, f, _ = read_glb(mesh_path)
    v, f = v.astype(np.float32), f.astype(np.uint32)
    atlas_cache = mesh_path.with_name(mesh_path.stem + '_atlas.npz')            # uv in 0..1: any texture size reuses it
    old = mesh_path.with_name(mesh_path.stem + '_atlas4096.npz')
    if not atlas_cache.exists() and old.exists():
        old.rename(atlas_cache)
    if atlas_cache.exists():
        z = np.load(atlas_cache)
        vmap, fa, uv = z['vmap'], z['faces'], z['uv']
    else:
        atl = xatlas.Atlas()
        atl.add_mesh(v, f)
        co, po = xatlas.ChartOptions(), xatlas.PackOptions()
        co.max_iterations = 2
        po.resolution, po.padding, po.bilinear, po.blockAlign, po.rotate_charts = a.res, 4, True, True, True
        atl.generate(co, po)
        vmap, fa, uv = atl[0]
        np.savez(atlas_cache, vmap=vmap, faces=fa, uv=uv)
    vx = v[vmap]
    print(f'mesh {len(f)} triangles, atlas {len(uv)} vertices  {time.time() - t0:.0f}s', flush=True)

    glctx = dr.RasterizeCudaContext()
    R = a.res
    vt = torch.from_numpy(vx).to(dev)
    ft = torch.from_numpy(fa.astype(np.int32)).to(dev)
    uvt = torch.from_numpy(uv.astype(np.float32)).to(dev)
    # texel -> surface point and normal (rasterize in UV space)
    uvclip = torch.cat([uvt * 2 - 1, torch.zeros_like(uvt[:, :1]), torch.ones_like(uvt[:, :1])], 1)[None]
    rast_uv, _ = dr.rasterize(glctx, uvclip.contiguous(), ft, (R, R))
    pos = dr.interpolate(vt[None], rast_uv, ft)[0][0]                        # R x R x 3 (row 0 = v 0)
    fn = torch.linalg.cross(vt[ft[:, 1].long()] - vt[ft[:, 0].long()], vt[ft[:, 2].long()] - vt[ft[:, 0].long()])
    fn = F.normalize(fn, dim=1)
    tri = rast_uv[0, ..., 3].long() - 1
    used = tri >= 0
    nrm = torch.zeros_like(pos)
    nrm[used] = fn[tri[used]]
    P = pos[used]                                                          # M x 3
    Nn = nrm[used]
    M_ = len(P)
    del pos, nrm, rast_uv
    torch.cuda.empty_cache()
    probe = torch.rand(M_, device=dev) < min(1.0, 2e6 / M_)
    print(f'texels used {M_} ({M_ / R / R:.2f})  {time.time() - t0:.0f}s', flush=True)

    # ---- photo sharpness (variance of the Laplacian, relative to the median)
    sharp = np.ones(N)
    for i in range(N):
        g = cv2.imread(str(source / 'frames' / f'{i:06d}.jpg'), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        sharp[i] = cv2.Laplacian(g, cv2.CV_32F).var()
    sharp = np.clip(sharp / np.median(sharp), 0.2, 2.0)

    vh = torch.cat([vt, torch.ones_like(vt[:, :1])], 1)
    Ph = torch.cat([P, torch.ones_like(P[:, :1])], 1)
    gains = torch.ones(N, 3, device=dev)
    yy, xx = torch.meshgrid(torch.arange(PH, device=dev), torch.arange(PW, device=dev), indexing='ij')
    border = torch.clamp(torch.minimum(torch.minimum(xx, PW - 1 - xx), torch.minimum(yy, PH - 1 - yy)).float() / 60, 0, 1)

    def accumulate(collect_samples=False):
        acc = torch.zeros(M_, 3, device=dev)
        wsum = torch.zeros(M_, device=dev)
        samples = []
        for i in range(N):
            Mc = torch.from_numpy(clip_matrix(K[i], np.linalg.inv(c2w[i]), PW, PH)).to(dev)
            rast, _ = dr.rasterize(glctx, (vh @ Mc.T)[None].contiguous(), ft, (PH, PW))
            zbuf = dr.interpolate((vh @ Mc.T)[None, :, 3:4].contiguous(), rast, ft)[0][0, ..., 0]
            zbuf = torch.where(rast[0, ..., 3] > 0, zbuf, torch.full_like(zbuf, 1e9))
            cam = Ph @ torch.from_numpy(np.linalg.inv(c2w[i]).astype(np.float32)).to(dev).T
            z = cam[:, 2]
            u = cam[:, 0] / z.clamp_min(1e-3) * K[i][0, 0] + K[i][0, 2]
            vv = cam[:, 1] / z.clamp_min(1e-3) * K[i][1, 1] + K[i][1, 2]
            inside = (z > 0.1) & (u >= 0) & (u <= PW - 1) & (vv >= 0) & (vv <= PH - 1)
            if not inside.any():
                continue
            idx = torch.nonzero(inside)[:, 0]
            ui, vi = u[idx].round().long().clamp(0, PW - 1), vv[idx].round().long().clamp(0, PH - 1)
            zb = zbuf[vi, ui]
            vis = (z[idx] - zb).abs() < torch.maximum(torch.full_like(zb, 0.01), 0.01 * zb)
            ray = torch.from_numpy(c2w[i][:3, 3].astype(np.float32)).to(dev) - P[idx]
            dist = ray.norm(dim=1)
            cosv = (Nn[idx] * ray).sum(1).abs() / dist
            ok = vis & (cosv > 0.15)
            if excl is not None:
                mp = excl / f'{i:04d}.png'
                if mp.exists():
                    mk = torch.from_numpy(cv2.imread(str(mp), 0) > 127).to(dev)
                    ok &= ~mk[(vv[idx] / 2).long().clamp(0, 719), (u[idx] / 2).long().clamp(0, 959)]
            idx, u_, v_, cosv, dist = idx[ok], u[idx][ok], vv[idx][ok], cosv[ok], dist[ok]
            if len(idx) == 0:
                continue
            photo = cv2.cvtColor(cv2.imread(str(source / 'frames' / f'{i:06d}.jpg')), cv2.COLOR_BGR2RGB)
            img = torch.from_numpy(photo).to(dev).float().permute(2, 0, 1)[None] / 255
            grid = torch.stack([(u_ + 0.5) / PW * 2 - 1, (v_ + 0.5) / PH * 2 - 1], 1)[None, None]
            col = F.grid_sample(img, grid, mode='bilinear', align_corners=False)[0, :, 0].T            # n x 3
            bw = border[v_.round().long().clamp(0, PH - 1), u_.round().long().clamp(0, PW - 1)]
            w = (cosv ** 2 / dist ** 2 * float(sharp[i]) * bw).clamp_min(1e-12) ** a.power
            col = col * gains[i]
            acc.index_add_(0, idx, col * w[:, None])
            wsum.index_add_(0, idx, w)
            if collect_samples:                                  # a fixed random subset of texels is enough for the gains
                keep = probe[idx]
                samples.append((i, idx[keep], (col / gains[i])[keep]))
            if i % 200 == 0:
                print(f'  photo {i}/{N}  {time.time() - t0:.0f}s', flush=True)
        return acc, wsum, samples

    for rnd in range(a.gain_rounds + 1):
        last = rnd == a.gain_rounds
        acc, wsum, samples = accumulate(collect_samples=not last)
        blend = acc / wsum.clamp_min(1e-30)[:, None]
        if last:
            break
        seen = wsum > 0
        for i, idx, col in samples:                                     # gain = median(blend / raw sample), per channel
            b = blend[idx]
            okk = seen[idx] & (col.min(1).values > 0.03) & (col.max(1).values < 0.97)
            if okk.sum() > 500:
                r = (b[okk] / col[okk].clamp_min(1e-3))
                gains[i] = r.median(0).values.clamp(0.6, 1.6)
        gains = gains / gains.median(0).values                          # keep the overall exposure
        print(f'gain round {rnd}: spread p10/p90 {gains.quantile(0.1, 0).tolist()} / {gains.quantile(0.9, 0).tolist()}', flush=True)

    tex = torch.zeros(R, R, 3, device=dev)
    seen_tex = torch.zeros(R, R, dtype=torch.bool, device=dev)
    tex[used] = blend
    seen_tex[used] = wsum > 0
    print(f'texels seen {float((wsum > 0).float().mean()):.3f} of used  {time.time() - t0:.0f}s', flush=True)
    tex = push_pull(tex, seen_tex)                                       # unseen texels and chart gutters
    img = (tex.clamp(0, 1) * 255).round().byte().cpu().numpy()            # row 0 = v 0 = top in glTF
    ok, png = cv2.imencode('.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    out = Path(a.out) if a.out else out_dir / (mesh_path.stem + '_hq.glb')
    write_glb(out, vx, fa, uv, png.tobytes(), 'image/png')
    np.save(out.with_suffix('.gains.npy'), gains.cpu().numpy())
    cv2.imwrite(str(out.with_suffix('.seen.png')), (seen_tex.cpu().numpy() * 255).astype(np.uint8))   # texels some photo painted
    print(f'wrote {out}  {out.stat().st_size / 2 ** 20:.0f} MB  {time.time() - t0:.0f}s')


SCENES = Path(ART + '/scenes')
def photo_affine(capture, depth, kp_width=1920.0, min_obs=30, log=print):
    """-> (a [N], b [N], n_obs [N], err_before [N], err_after [N]): d' = a d + b per photo"""
    class _A: pass
    a = _A(); a.capture, a.depth, a.kp_width, a.min_obs = capture, depth, kp_width, min_obs
    t0 = time.time()
    B = SCENES / f'{a.capture}_960_rgbd'
    cap = B / 'capture'
    z = np.load(B / 'refine' / 'refined_drop.npz')
    c2w, K = z['c2w'], z['K']
    N = len(c2w)
    sp = np.load(B / 'refine' / 'superpoint.npz', allow_pickle=True)
    mt = np.load(B / 'refine' / 'matches.npz', allow_pickle=True)
    kps = [np.asarray(k, np.float64) * (960.0 / a.kp_width) for k in sp['kps']]          # to the 960 x 720 the poses use
    # two-view points: every match of every BA pair triangulated from its two photos (no track chaining: one wrong
    # match cannot glue different points together); kept when both reproject within 1 px and the rays meet at >= 3 deg
    pi_, pj_, ui_, uj_ = [], [], [], []
    for (i, j), m in zip(mt['pairs'], mt['matches']):
        if m is None or len(m) == 0:
            continue
        m = np.asarray(m)
        pi_.append(np.full(len(m), i)); pj_.append(np.full(len(m), j)); ui_.append(kps[i][m[:, 0]]); uj_.append(kps[j][m[:, 1]])
    pi_, pj_, ui_, uj_ = (np.concatenate(x) for x in (pi_, pj_, ui_, uj_))
    log(f'{len(pi_):,} matches over {len(mt["pairs"]):,} pairs  {time.time() - t0:.0f}s', flush=True)
    dev = 'cuda'
    Kt = torch.tensor(K, dtype=torch.float64, device=dev); C2W = torch.tensor(c2w, dtype=torch.float64, device=dev); W2C = torch.linalg.inv(C2W)
    keep_i, keep_j, zi_all, zj_all = [], [], [], []
    for s0 in range(0, len(pi_), 4_000_000):
        sl = slice(s0, s0 + 4_000_000)
        a_ = torch.tensor(pi_[sl], device=dev); b_ = torch.tensor(pj_[sl], device=dev)
        ua = torch.tensor(ui_[sl], device=dev); ub = torch.tensor(uj_[sl], device=dev)
        def ray(p, u):
            dc = torch.stack([(u[:, 0] - Kt[p, 0, 2]) / Kt[p, 0, 0], (u[:, 1] - Kt[p, 1, 2]) / Kt[p, 1, 1], torch.ones_like(u[:, 0])], 1)
            return C2W[p, :3, 3], torch.nn.functional.normalize((C2W[p, :3, :3] @ dc[..., None])[..., 0], dim=1)
        oa, da = ray(a_, ua); ob, db = ray(b_, ub)
        # closest points of the two rays
        w0 = oa - ob; aa = (da * da).sum(1); bb = (da * db).sum(1); cc = (db * db).sum(1); dd = (da * w0).sum(1); ee = (db * w0).sum(1)
        den = (aa * cc - bb * bb).clamp_min(1e-12)
        sa = (bb * ee - cc * dd) / den; sb = (aa * ee - bb * dd) / den
        X = 0.5 * ((oa + sa[:, None] * da) + (ob + sb[:, None] * db))
        ang = torch.rad2deg(torch.acos((da * db).sum(1).clamp(-1, 1)))
        def reproj(p, u):
            Xc = (W2C[p, :3, :3] @ X[..., None])[..., 0] + W2C[p, :3, 3]
            pr = torch.stack([Kt[p, 0, 0] * Xc[:, 0] / Xc[:, 2] + Kt[p, 0, 2], Kt[p, 1, 1] * Xc[:, 1] / Xc[:, 2] + Kt[p, 1, 2]], 1)
            return (pr - u).norm(dim=1), Xc[:, 2]
        ea, za = reproj(a_, ua); eb_, zb = reproj(b_, ub)
        ok = (ea < 1.0) & (eb_ < 1.0) & (ang > 3.0) & (za > 0.2) & (zb > 0.2) & (za < 8) & (zb < 8)
        keep_i.append(np.nonzero(ok.cpu().numpy())[0] + s0); zi_all.append(za[ok].cpu().numpy()); zj_all.append(zb[ok].cpu().numpy())
    ki = np.concatenate(keep_i)
    log(f'two-view points kept: {len(ki):,} ({len(ki) / len(pi_):.1%})  {time.time() - t0:.0f}s', flush=True)
    ph = np.r_[pi_[ki], pj_[ki]]; uv = np.r_[ui_[ki], uj_[ki]]; ztrue = np.r_[np.concatenate(zi_all), np.concatenate(zj_all)]
    good = None
    # the measured depth at each kept observation (the photo's own depth map, sampled at its feature)
    ph_k, uv_k, z_true = ph, uv, ztrue
    order = np.argsort(ph_k, kind='stable')                 # by photo: each photo's observations are one slice
    ph_k, uv_k, z_true = ph_k[order], uv_k[order], z_true[order]
    meas = np.full(len(ph_k), np.nan)
    rows = json.loads((cap / 'frames.json').read_text())
    bounds = np.searchsorted(ph_k, np.arange(N + 1))
    for p in range(N):
        s0, s1 = bounds[p], bounds[p + 1]
        if s1 == s0:
            continue
        f_ = cap / a.depth / f'{Path(rows[p]["rgb"]).stem}.png'
        if not f_.exists():
            continue
        dm = cv2.imread(str(f_), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        sc = dm.shape[1] / 960.0
        xi = np.clip((uv_k[s0:s1, 0] * sc).astype(int), 0, dm.shape[1] - 1); yi = np.clip((uv_k[s0:s1, 1] * sc).astype(int), 0, dm.shape[0] - 1)
        v_ = dm[yi, xi]
        meas[s0:s1] = np.where(v_ > 0.1, v_, np.nan)
    ok = np.isfinite(meas)
    ph_k, z_true, meas = ph_k[ok], z_true[ok], meas[ok]
    log(f'{len(meas):,} observations with a depth to compare  {time.time() - t0:.0f}s', flush=True)
    # per-photo d' = a d + b, Huber IRLS (2x2 normal equations per photo, all photos at once)
    pt = torch.tensor(ph_k, device=dev); dt = torch.tensor(meas, device=dev, dtype=torch.float64); zt = torch.tensor(z_true, device=dev, dtype=torch.float64)
    av = torch.ones(N, device=dev, dtype=torch.float64); bv = torch.zeros(N, device=dev, dtype=torch.float64)
    lam = 50.0                                                          # prior: a = 1, b = 0, worth lam observations

    def irls(av, bv):
        r = av[pt] * dt + bv[pt] - zt
        w = torch.clamp(0.02 / r.abs().clamp_min(1e-6), max=1.0)        # Huber, 2 cm
        S = lambda x: torch.zeros(N, device=dev, dtype=torch.float64).index_add_(0, pt, x)
        sw, sd, sdd, sz, sdz = S(w) + lam, S(w * dt), S(w * dt * dt) + lam, S(w * zt), S(w * dt * zt) + lam
        det = sdd * sw - sd * sd
        return (sdz * sw - sd * sz) / det, (sdd * sz - sd * sdz) / det
    for _ in range(10):
        av, bv = irls(av, bv)
    n_obs = torch.bincount(pt, minlength=N)
    few = n_obs < a.min_obs
    av = torch.where(few, torch.ones_like(av), av.clamp(0.85, 1.15))
    # the offset refitted for the (possibly clamped) scale: weighted mean of z - a d
    r = av[pt] * dt - zt; w = torch.clamp(0.02 / r.abs().clamp_min(1e-6), max=1.0)
    S = lambda x: torch.zeros(N, device=dev, dtype=torch.float64).index_add_(0, pt, x)
    bv = torch.where(few, torch.zeros_like(bv), (S(w * (zt - av[pt] * dt)) / S(w).clamp_min(1e-9)).clamp(-0.2, 0.2))
    rb = (dt - zt).abs(); ra = (av[pt] * dt + bv[pt] - zt).abs()
    med = lambda r: torch.zeros(N, device=dev, dtype=torch.float64).index_add_(0, pt, r) / n_obs.clamp_min(1)
    eb, ea = med(rb).cpu().numpy(), med(ra).cpu().numpy()
    has = n_obs.cpu().numpy() >= a.min_obs
    log(f'{int(has.sum())} of {N} photos corrected: mean |depth - geometry| per photo {np.mean(eb[has]) * 100:.2f} -> {np.mean(ea[has]) * 100:.2f} cm; '
          f'photos off > 3 cm {int((eb[has] > 0.03).sum())} -> {int((ea[has] > 0.03).sum())}; '
          f'offset b p5/p50/p95 {np.percentile(bv.cpu().numpy()[has], [5, 50, 95]).round(3).tolist()} m, scale a p5/p95 {np.percentile(av.cpu().numpy()[has], [5, 95]).round(3).tolist()}  {time.time() - t0:.0f}s', flush=True)
    return av.cpu().numpy(), bv.cpu().numpy(), n_obs.cpu().numpy(), eb, ea, rows, N, cap
def main_depth_ba():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--depth', default='depth_pdh'); ap.add_argument('--out', default='depth_pdhba')
    ap.add_argument('--min-obs', type=int, default=30); ap.add_argument('--kp-width', type=float, default=1920.0)   # refine_poses saves keypoints in 1920x1440 pixels
    a = ap.parse_args()
    t0 = time.time()
    A_, B_, n_obs, eb, ea, rows, N, cap = photo_affine(a.capture, a.depth, a.kp_width, a.min_obs)
    # write the corrected maps
    out = cap / a.out; oc = cap / (a.out + '_conf'); out.mkdir(exist_ok=True); oc.mkdir(exist_ok=True)
    for k in range(N):
        name = Path(rows[k]['rgb']).stem
        f_ = cap / a.depth / f'{name}.png'
        if not f_.exists():
            continue
        dm = cv2.imread(str(f_), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
        cv2.imwrite(str(out / f'{name}.png'), np.where(dm > 0, np.clip((A_[k] * dm + B_[k]) * 1000, 0, 65535), 0).astype(np.uint16))
        cf = cap / (a.depth + '_conf') / f'{name}.png'
        if cf.exists():
            cv2.imwrite(str(oc / f'{name}.png'), cv2.imread(str(cf), cv2.IMREAD_UNCHANGED))
    (cap / f'{a.out}.json').write_text(json.dumps([dict(frame=k, a=float(A_[k]), b=float(B_[k]), n=int(n_obs[k]), err_before=float(eb[k]), err_after=float(ea[k])) for k in range(N)]))
    print(f'wrote {out}  {time.time() - t0:.0f}s')


COMMANDS = {'render_eval': main_render_eval, 'floor_mosaic': main_floor_mosaic, 'texture_bake': main_texture_bake, 'depth_ba': main_depth_ba}


def main():
    """python -m dulleobang_ai.common COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
