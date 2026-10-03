"""Shared helpers of the texture-environment stages: mesh loading and rendering for checks, floor mosaics, the
bake's projection helpers and per-photo exposure fitting.
"""
from pathlib import Path
import argparse
import json
import os
import sys

from skimage.metrics import structural_similarity
import cv2
import lpips
import numpy as np
import nvdiffrast.torch as dr
import torch
import trimesh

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


COMMANDS = {'render_eval': main_render_eval}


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
