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


COMMANDS = {'render_eval': main_render_eval, 'texture_bake': main_texture_bake}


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
