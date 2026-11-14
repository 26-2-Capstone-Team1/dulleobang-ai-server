"""Stage 6, fill: texels no photo saw, filled plane by plane by the fill model; texels a photo saw are kept.

    python -m dulleobang_ai.fill texture_inpaint --capture C --glb BAKED.glb --seen STEM --fill-model LORA
"""
from pathlib import Path
import argparse
import os
import sys
import time

import cv2
import numpy as np
import nvdiffrast.torch as dr
import open3d as o3d
import torch
import torch.nn.functional as F

from .common import load_mesh
from .util import write_glb_multi, smooth_fill

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


WEB = Path(ART + '/web/pointmesh')
LAMA = ART + '/checkpoints/big-lama.pt'
def lama_fill(lama, img, mask, dev, tile=1536):
    """img HxWx3 float 0..1, mask HxW bool (True = fill). Downscales big images to `tile` on the long side for LaMa,
    then puts the filled colours back at full size (only inside the mask)."""
    H, W = mask.shape
    s = min(1.0, tile / max(H, W))
    h, w = max(8, int(round(H * s / 8)) * 8), max(8, int(round(W * s / 8)) * 8)
    x = torch.from_numpy(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)).permute(2, 0, 1)[None].float().to(dev)
    m = torch.from_numpy(cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)).float()[None, None].to(dev)
    m = (F.max_pool2d(m, 5, 1, 2) > 0).float()
    with torch.no_grad():
        y = lama(x, m)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    y = cv2.resize(y, (W, H), interpolation=cv2.INTER_CUBIC)
    return np.where(mask[..., None], y, img)
SD_PY = os.environ.get('PY_SD', os.environ.get('ENV_ROOT', '/workspace/envs') + '/sam3/bin/python')          # diffusers + transformers 5
def sd_fill(img, mask, dev, base, tile=768, prompt='empty room, clean plain painted wall surface, photo, high detail'):
    """Generative fill (Stable Diffusion 2 inpainting, after RoomTex's inpainting step): SD draws the hole's detail,
    `base` (the LaMa fill) keeps its low frequencies so the fill takes the room's light and colour."""
    import subprocess
    import tempfile
    H, W = mask.shape
    s = min(1.0, tile / max(H, W))
    h, w = max(64, int(round(H * s / 64)) * 64), max(64, int(round(W * s / 64)) * 64)
    im = (cv2.resize(base, (w, h), interpolation=cv2.INTER_AREA).clip(0, 1) * 255).astype(np.uint8)
    mk = cv2.dilate(cv2.resize(mask.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8))
    with tempfile.TemporaryDirectory() as td:
        np.savez(f'{td}/in.npz', image=im, mask=mk, prompt=prompt, negative='furniture, object, text, person, shadow, stain')
        subprocess.run([SD_PY, '-m', 'dulleobang_ai.fill_gen', 'sd_inpaint_helper', f'{td}/in.npz', f'{td}/out.npy'], check=True,
                       cwd=Path(__file__).resolve().parents[1])
        y = np.load(f'{td}/out.npy')
    y = cv2.resize(np.asarray(y).astype(np.float32) / 255, (W, H), interpolation=cv2.INTER_CUBIC)
    sig = max(4.0, 12 / s)
    out = cv2.GaussianBlur(base, (0, 0), sig) + (y - cv2.GaussianBlur(y, (0, 0), sig))
    return np.where(mask[..., None], out.clip(0, 1), img)
def exemplar_fill(img, have, hole, px, patch_m=1.2, periodic=False):
    """Fill a large hole of a stationary surface (carpet, tiles) with real texture: the cleanest fully-seen square
    patch (most coverage, least low-frequency variation = no shadow) is mirror-tiled over the image; its own
    low frequencies are replaced by the surroundings' (normalised convolution of the seen pixels), so the fill keeps the
    photo's grain and takes the room's light. Returns the image with the hole filled.
    periodic (a wall): the patch is laid edge to edge, its width cut to a whole number of the surface's own horizontal
    period (autocorrelation of the patch's column profile: wood slats, panel seams), so grooves run on unbroken."""
    H, W = hole.shape
    hf = have.astype(np.float32)
    found = None
    for size_m in (patch_m, 0.9, 0.7, 0.5, 0.4, 0.3):                  # largest clean patch the seen floor holds
        S = int(min(size_m / px, H * 0.9, W * 0.9))
        sigma = max(8, S / 6)
        low = cv2.GaussianBlur(img * hf[..., None], (0, 0), sigma) / np.maximum(cv2.GaussianBlur(hf, (0, 0), sigma), 1e-4)[..., None]
        lum = low.mean(2)
        ii = cv2.integral(hf)
        l1 = cv2.integral(lum * hf); l2 = cv2.integral(lum * lum * hf)
        cov = (ii[S:, S:] - ii[:-S, S:] - ii[S:, :-S] + ii[:-S, :-S]) / (S * S)
        m1 = (l1[S:, S:] - l1[:-S, S:] - l1[S:, :-S] + l1[:-S, :-S]) / np.maximum(cov * S * S, 1)
        m2 = (l2[S:, S:] - l2[:-S, S:] - l2[S:, :-S] + l2[:-S, :-S]) / np.maximum(cov * S * S, 1)
        var = np.maximum(m2 - m1 ** 2, 0)
        med = float(np.median(lum[have])) if have.any() else 0.5
        # fully seen, even light, and as bright as the floor typically is (not a sunlit or a shadowed spot)
        score = np.where(cov > 0.999, var + 0.5 * np.abs(m1 - med), np.inf)
        if np.isfinite(score).any():
            y, x = np.unravel_index(np.argmin(score), score.shape)
            found = (x, y, S, sigma, low)
            break
    if found is None:
        return None
    x, y, S, sigma, low = found
    patch = img[y:y + S, x:x + S]
    fine = 6.0                                                        # px (~2 cm): only the grain is copied
    patch_hi = patch - cv2.GaussianBlur(patch, (0, 0), fine)
    if periodic:                                                      # grooves / panel lines: tile in phase
        prof = patch_hi.mean(2).mean(0); prof = prof - prof.mean()
        ac = np.correlate(prof, prof, 'full')[len(prof) - 1:]; ac = ac / max(ac[0], 1e-9)
        lo_p, hi_p = max(3, int(0.006 / px)), min(len(ac) // 3, int(0.30 / px))
        per = (lo_p + int(np.argmax(ac[lo_p:hi_p]))) if hi_p > lo_p and ac[lo_p:hi_p].max() > 0.3 else 0
        Sx = (S // per) * per if per else S
        yy, xx = np.mgrid[0:H, 0:W]
        tiled = patch_hi[(yy - y) % S, (xx - x) % Sx]
        print(f'    periodic exemplar: period {per * px * 100:.1f} cm' if per else '    periodic exemplar: no period found - the light only, no tiling', flush=True)
        if not per:                                                    # a plain wall: tiling a patch shows as a checkerboard
            tiled = np.zeros_like(tiled)
        big = max(sigma, min(H, W) / 8)
        lowfill = cv2.GaussianBlur(img * hf[..., None], (0, 0), big) / np.maximum(cv2.GaussianBlur(hf, (0, 0), big), 1e-4)[..., None]
        lowmix = cv2.GaussianBlur(np.where(have[..., None], low, lowfill), (0, 0), sigma)
        out = np.clip(lowmix + tiled, 0, 1)
        feather = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
        return np.where(hole[..., None], out * feather + img * (1 - feather), img), (x, y, S)
    # random quilting: overlapping cells, each a random crop of the patch, blended with feathered weights, so nothing
    # repeats visibly and no mirror symmetry appears
    T, O = max(32, S // 3), max(8, S // 12)
    rng = np.random.default_rng(0)
    acc = np.zeros((H, W, 3), np.float32); wsum = np.zeros((H, W, 1), np.float32)
    ramp = np.minimum(np.minimum(np.arange(T + O), np.arange(T + O)[::-1]) / O, 1).astype(np.float32)
    wcell = (ramp[:, None] * ramp[None, :])[..., None] + 1e-3
    for cy in range(-O, H, T):
        for cx in range(-O, W, T):
            sy, sx = rng.integers(0, S - T - O + 1), rng.integers(0, S - T - O + 1)
            crop = patch_hi[sy:sy + T + O, sx:sx + T + O]
            y0, x0 = max(cy, 0), max(cx, 0)
            y1, x1 = min(cy + T + O, H), min(cx + T + O, W)
            if y1 <= y0 or x1 <= x0:
                continue
            c = crop[y0 - cy:y1 - cy, x0 - cx:x1 - cx]; wc = wcell[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
            acc[y0:y1, x0:x1] += c * wc; wsum[y0:y1, x0:x1] += wc
    tiled = acc / np.maximum(wsum, 1e-6)
    # low frequencies inside the hole: the seen surroundings, spread by a wide normalised convolution
    big = max(sigma, min(H, W) / 8)
    lowfill = cv2.GaussianBlur(img * hf[..., None], (0, 0), big) / np.maximum(cv2.GaussianBlur(hf, (0, 0), big), 1e-4)[..., None]
    lowmix = np.where(have[..., None], low, lowfill)
    lowmix = cv2.GaussianBlur(lowmix, (0, 0), sigma)
    out = np.clip(lowmix + tiled, 0, 1)
    feather = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 3)[..., None]
    return np.where(hole[..., None], out * feather + img * (1 - feather), img), (x, y, S)
def lattice(gray):
    """Two shortest non-collinear repeat vectors of a periodic texture (herringbone, tiles), from the autocorrelation
    of the patch; None when no clear repeat (carpet)."""
    g = gray - gray.mean()
    S = g.shape[0]
    f = np.fft.fft2(g, s=(2 * S, 2 * S))
    ac = np.fft.fftshift(np.real(np.fft.ifft2(f * np.conj(f))))
    ac /= ac.max()
    c = S
    yy, xx = np.mgrid[0:2 * S, 0:2 * S]
    r = np.hypot(yy - c, xx - c)
    peaks = (ac == cv2.dilate(ac, np.ones((9, 9), np.uint8))) & (ac > 0.3) & (r > 12) & (r < S * 0.6)
    pts = sorted(((r[y, x], ac[y, x], np.array([x - c, y - c], np.float32)) for y, x in zip(*np.nonzero(peaks))), key=lambda t: t[0])
    if not pts:
        return None
    t1 = pts[0][2]
    for _, _, t in pts[1:]:
        if abs(t1[0] * t[1] - t1[1] * t[0]) > 0.3 * np.linalg.norm(t1) * np.linalg.norm(t):
            return t1, t
    return None
def tidy_surface(img, have, px, lama, dev, light=0.8, thin_m=0.15, keep_m2=None, blur_frac=0.4):
    """Clean a surface image the way a tidy room looks, keeping its real texture and pattern: (1) light evened out
    (glare and shadow blobs) with a robust broad brightness (40th percentile in ~50 cm windows), `light` of the way;
    (2) clutter found as thin structures that stand out from their ~15 cm surroundings (cables, chair legs, specks),
    grown a little; components larger than keep_m2 m^2 (lettering, a board) are kept when keep_m2 is set;
    (3) only those spots refilled by LaMa, which continues the surrounding pattern. Returns (image, mask)."""
    H, W = have.shape
    lum = img.mean(2)
    step = max(1, int(0.05 / px))
    small = cv2.resize(np.where(have, lum, np.nan), (max(1, W // step), max(1, H // step)), interpolation=cv2.INTER_NEAREST)
    k = max(3, int(0.5 / 0.05) | 1)
    pad = np.pad(small, k // 2, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, (k, k)).reshape(small.shape[0], small.shape[1], -1)
    with np.errstate(all='ignore'):
        base = np.nanpercentile(win, 40, axis=-1)
    target = float(np.nanpercentile(lum[have], 45)) if have.any() else 0.5
    base = np.where(np.isnan(base), target, base).astype(np.float32)
    base = cv2.GaussianBlur(cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 0.15 / px)
    gain = np.clip(target / np.maximum(base, 1e-3), 0.6, 1.6) ** light
    even = np.clip(img * gain[..., None], 0, 1)
    # clutter: deviation from a ~15 cm median, thin (opening removes it) and strong
    l2 = (even.mean(2) * 255).astype(np.uint8)
    ksz = max(3, int(thin_m / px) | 1)
    loc = cv2.medianBlur(l2, ksz)
    dev_ = l2.astype(np.int16) - loc.astype(np.int16)
    mask = ((dev_ < -28) | (dev_ > 40)) & have
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if keep_m2:
        merged = cv2.dilate(mask, np.ones((int(0.1 / px) | 1,) * 2, np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(merged)
        big = np.zeros(n, bool); big[1:] = st[1:, cv2.CC_STAT_AREA] * px * px > keep_m2
        mask = mask & ~big[lab].astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((max(3, int(0.02 / px) | 1),) * 2, np.uint8)).astype(bool) & have
    if blur_frac > 0:
        # smeared areas (several photos of a chair blended into the floor): the pattern's fine detail is missing there
        lap = np.abs(cv2.Laplacian(even.mean(2), cv2.CV_32F, ksize=3))
        w = max(3, int(0.10 / px) | 1)
        energy = cv2.blur(lap, (w, w)) / np.maximum(cv2.blur(have.astype(np.float32), (w, w)), 1e-3)
        ref = float(np.median(energy[have])) if have.any() else 0
        smear = (energy < blur_frac * ref) & have
        smear = cv2.morphologyEx(smear.astype(np.uint8), cv2.MORPH_OPEN, np.ones((w, w), np.uint8)).astype(bool)
        mask |= cv2.dilate(smear.astype(np.uint8), np.ones((max(3, int(0.03 / px) | 1),) * 2, np.uint8)).astype(bool) & have
    hole = mask | ~have
    out = lama_fill(lama, even, hole, dev)
    return out, mask
def _min_cut(err):
    """Minimum-error vertical seam through an overlap's error (rows x overlap width); mask True = take the new patch."""
    h, w = err.shape
    cost = err.copy()
    for i in range(1, h):
        prev = cost[i - 1]
        left = np.r_[np.inf, prev[:-1]]; right = np.r_[prev[1:], np.inf]
        cost[i] += np.minimum(np.minimum(left, prev), right)
    mask = np.zeros((h, w), bool)
    j = int(np.argmin(cost[-1]))
    for i in range(h - 1, -1, -1):
        mask[i, j:] = True
        if i:
            lo, hi = max(0, j - 1), min(w, j + 2)
            j = lo + int(np.argmin(cost[i - 1, lo:hi]))
    return mask
def quilt(src, H, W, P, O, rng):
    """Efros-Freeman image quilting: blocks of P px from `src`, each chosen among the best matches of its overlap (O px)
    with what is already placed, joined along minimum-error seams, so plank edges and grain run on across blocks."""
    out = np.zeros((H + P, W + P, 3), np.float32)
    sh, sw = src.shape[:2]
    step = P - O
    for by in range(0, H, step):
        for bx in range(0, W, step):
            if by == 0 and bx == 0:
                y, x = rng.integers(0, sh - P + 1), rng.integers(0, sw - P + 1)
                out[:P, :P] = src[y:y + P, x:x + P]
                continue
            cost = np.zeros((sh - P + 1, sw - P + 1), np.float32)
            if bx > 0:
                tpl = out[by:by + P, bx:bx + O]
                cost += cv2.matchTemplate(src[:, :sw - P + O] if True else src, tpl, cv2.TM_SQDIFF)[:, :sw - P + 1]
            if by > 0:
                tpl = out[by:by + O, bx:bx + P]
                cost += cv2.matchTemplate(src[:sh - P + O], tpl, cv2.TM_SQDIFF)[:sh - P + 1]
            thr = cost.min() * 1.1 + 1e-6
            ys, xs = np.nonzero(cost <= thr)
            k = rng.integers(len(ys))
            blk = src[ys[k]:ys[k] + P, xs[k]:xs[k] + P].copy()
            take = np.ones((P, P), bool)
            if bx > 0:
                e = ((out[by:by + P, bx:bx + O] - blk[:, :O]) ** 2).sum(2)
                take[:, :O] &= _min_cut(e)
            if by > 0:
                e = ((out[by:by + O, bx:bx + P] - blk[:O, :]) ** 2).sum(2)
                take[:O, :] &= _min_cut(e.T).T
            region = out[by:by + P, bx:bx + P]
            out[by:by + P, bx:bx + P] = np.where(take[..., None], blk, region)
    return out[:H, :W]
def photo_patch(capture, poses, n, d, e1, e2, px, size_m=0.50, every=2, max_mask=0.05, on_plane=0.92):
    """A clean, sharp square of a plane cut from the real photos (not the blended bake): every `every`-th photo that looks
    at the plane head-on (|cos| > 0.85) from 0.6-1.8 m; the size_m square around where its optical axis meets the plane
    is resampled to the plane's px grid (axes e1, e2, like the plane image); squares touching the furniture / clutter
    mask or leaving the photo are skipped; the sharpest (variance of the Laplacian) wins. Returns RGB float or None."""
    import json
    bundle = Path(ART + '/scenes') / f'{capture}_960_rgbd'
    rows = json.loads((bundle / 'capture/frames.json').read_text())
    masks = Path(ART + '/scenes') / f'{capture}_mesh/ws_scene/masks_sam3/occluders_boxes'
    z = np.load(poses)
    c2w, K = z['c2w'], z['K']
    S = int(size_m / px)
    uu, vv = np.meshgrid(np.arange(S) - S / 2, np.arange(S) - S / 2)
    best = None
    for i in range(0, len(c2w), every):
        R, c = c2w[i][:3, :3], c2w[i][:3, 3]
        fwd = R[:, 2]
        cosv = float(fwd @ n)
        h = abs(float(n @ c + d))
        if abs(cosv) < 0.85 or not 0.6 < h < 1.8:
            continue
        mk = cv2.imread(str(masks / f'{i:04d}.png'), 0)
        rgb = dep = None
        for gx in np.linspace(120, 840, 8):                             # candidate squares across the photo
            for gy in np.linspace(110, 610, 6):
                ray = R @ np.array([(gx - K[i][0, 2]) / K[i][0, 0], (gy - K[i][1, 2]) / K[i][1, 1], 1.0])
                den = float(n @ ray)
                if abs(den) < 1e-6:
                    continue
                t = -(n @ c + d) / den
                if t <= 0:
                    continue
                hit = c + t * ray
                pts = hit[None, None] + (uu[..., None] * px) * e1 + (vv[..., None] * px) * e2
                cam = (pts - c) @ R
                if (cam[..., 2] <= 0.1).any():
                    continue
                mx = (cam[..., 0] / cam[..., 2] * K[i][0, 0] + K[i][0, 2]).astype(np.float32)
                my = (cam[..., 1] / cam[..., 2] * K[i][1, 1] + K[i][1, 2]).astype(np.float32)
                if mx.min() < 2 or my.min() < 2 or mx.max() > 957 or my.max() > 717:
                    continue
                mkp = (cv2.remap(mk, mx, my, cv2.INTER_NEAREST) > 127) if mk is not None else np.zeros(mx.shape, bool)
                if mkp.mean() > max_mask:
                    continue
                if dep is None:
                    dep = cv2.imread(str(bundle / 'capture' / rows[i]['depth']), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
                ds = dep.shape[1] / 960.0                                # LiDAR depth must be the plane itself (not a wall)
                dz = cv2.remap(dep, (mx + 0.5) * ds - 0.5, (my + 0.5) * ds - 0.5, cv2.INTER_NEAREST)
                ok = dz > 0
                off = ~ok | (np.abs(dz - cam[..., 2]) >= 0.04)
                if ok.mean() < 0.9 or 1 - off[ok].mean() < on_plane:
                    continue
                bad = cv2.dilate((mkp | (off & ok)).astype(np.uint8), np.ones((5, 5), np.uint8))
                if rgb is None:
                    rgb = cv2.cvtColor(cv2.imread(str(bundle / 'capture' / rows[i]['rgb'])), cv2.COLOR_BGR2RGB)
                sx = rgb.shape[1] / 960.0
                patch8 = cv2.remap(rgb, (mx + 0.5) * sx - 0.5, (my + 0.5) * sx - 0.5, cv2.INTER_LINEAR)
                # glare and metal trim: grey-white, unlike the surface's own colour (low saturation, bright)
                hsv = cv2.cvtColor(patch8, cv2.COLOR_RGB2HSV)
                sat_ref = float(np.median(hsv[..., 1]))
                grey = (hsv[..., 1] < 0.6 * sat_ref) & (hsv[..., 2] > np.median(hsv[..., 2]))
                glare = float(grey.mean())
                if glare > 0.15:
                    continue
                bad = cv2.dilate((bad > 0) | grey, np.ones((5, 5), np.uint8).astype(bool).astype(np.uint8)) if False else\
                    cv2.dilate(((bad > 0) | grey).astype(np.uint8), np.ones((5, 5), np.uint8))
                if bad.any():                                            # masked, off-plane, glare pixels: filled in
                    patch8 = cv2.inpaint(patch8, bad, 7, cv2.INPAINT_TELEA)
                patch = patch8.astype(np.float32) / 255
                lum = patch.mean(2)
                sharp = float(cv2.Laplacian(lum, cv2.CV_32F).var())
                score = sharp * (1 - 4 * glare) * (1 - 2 * float((bad > 0).mean()))
                if best is None or score > best[0]:
                    best = (score, i, patch)
    return None if best is None else (best[2], best[1])
def quilt_floor(img, have, px, lama, dev, light=0.5, block_m=0.38, photo=None):
    """The whole floor redrawn clean with its own pattern running on (Efros-Freeman quilting): clutter first taken out
    (tidy_surface), the least-cluttered ~66 cm square of that becomes the source, blocks of block_m are quilted over
    the floor, coloured like the source, under the room's broad light at `light` strength (glare and shadow blobs
    are mostly evened out by tidy_surface first). Returns (image, info)."""
    H, W = have.shape
    tidy, cm = tidy_surface(img, have, px, lama, dev)
    S = int(0.66 / px)
    med = float(np.median(img[have].mean(1))) if have.any() else 0.5
    best = None
    stride = max(8, S // 8)
    for y in range(0, max(1, H - S), stride):
        for x in range(0, max(1, W - S), stride):
            if have[y:y + S, x:x + S].mean() < 0.99:
                continue
            l = tidy[y:y + S, x:x + S].mean(2)
            sc = -cm[y:y + S, x:x + S].mean() * 5 - l.std() - 0.5 * abs(float(np.median(l)) - med)
            if best is None or sc > best[0]:
                best = (sc, x, y)
    if best is None:
        return None
    _, x, y = best
    src = tidy[y:y + S, x:x + S]
    where = f'source ({x}, {y})'
    if photo is not None:                                            # a real photo of the floor: sharp, true colour
        src = photo[0]
        sl = cv2.GaussianBlur(src.mean(2), (0, 0), 0.06 / px)        # its own glare and shading (> ~6 cm) divided out
        src = np.clip(src * (float(np.median(sl)) / np.maximum(sl, 1e-3))[..., None], 0, 1)
        S = src.shape[0]
        block_m = min(block_m, 0.5 * S * px)
        where = f'source photo {photo[1]}'
    big = S / 3
    src_hi = src - cv2.GaussianBlur(src, (0, 0), big)
    P = max(32, int(block_m / px)); O = max(8, P // 4)
    syn = quilt(src_hi, H, W, P, O, np.random.default_rng(0))
    colour = np.median(src.reshape(-1, 3), 0)
    # broad light of the tidied floor, as a gain around 1
    lumt = tidy.mean(2)
    lowl = cv2.GaussianBlur(np.where(have, lumt, 0), (0, 0), 0.4 / px) / np.maximum(cv2.GaussianBlur(have.astype(np.float32), (0, 0), 0.4 / px), 1e-3)
    gain = np.clip(lowl / max(float(np.median(lumt[have])), 1e-3), 0.7, 1.3) ** light
    out = np.clip((colour + syn) * gain[..., None], 0, 1)
    return out, f'{where} {S} px, blocks {P} px'
def floor_materials(fill, have_coarse, step, px, max_k=3, min_de=12.0, min_m2=0.3):
    """Floor materials (wood, tiles at the door ...) on the ~5 cm grid of the clutter-free broad colour: k-means in Lab,
    k grown while the new centre is at least min_de (Delta E) from the others; regions under min_m2 join their nearest
    material. Returns a label per coarse cell."""
    lab = cv2.cvtColor(np.clip(fill, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    use = have_coarse.reshape(-1)
    best = np.zeros(len(lab), np.int32)
    for k in range(2, max_k + 1):
        if use.sum() < 10 * k:
            break
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
        _, lab_k, cen = cv2.kmeans(lab[use].astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        d = np.linalg.norm(cen[:, None] - cen[None], axis=-1) + np.eye(k) * 1e9
        if d.min() < min_de:
            break
        best = np.argmin(np.linalg.norm(lab[:, None] - cen[None], axis=-1), 1).astype(np.int32)
    lab_img = best.reshape(fill.shape[:2])
    cell_m2 = (step * px) ** 2
    for r in np.unique(lab_img):                                      # tiny regions join the biggest neighbour material
        if (lab_img == r).sum() * cell_m2 < min_m2:
            others = [o for o in np.unique(lab_img) if o != r]
            if others:
                lab_img[lab_img == r] = max(others, key=lambda o: (lab_img == o).sum())
    return lab_img
def clean_floor(img, have, px, patch_m=0.9):
    """Per floor material (floor_materials), clean_floor_one; the materials meet with a short feather."""
    H, W = have.shape
    one = clean_floor_one(img, have, px, patch_m)
    if one is None:
        return None
    res, info, fill, step, hcoarse = one
    labels = floor_materials(fill, hcoarse, step, px)
    mats = np.unique(labels)
    if len(mats) == 1:
        return res, info + ', 1 material'
    lab_full = cv2.resize(labels.astype(np.uint8), (labels.shape[1] * step, labels.shape[0] * step), interpolation=cv2.INTER_NEAREST)[:H, :W]
    out = np.zeros_like(res); wsum = np.zeros((H, W, 1), np.float32); infos = []
    for m in mats:
        region = lab_full == m
        sub = clean_floor_one(img, have & region, px, patch_m)
        if sub is None:
            sub = (res, info)
        w = cv2.GaussianBlur(region.astype(np.float32), (0, 0), max(2.0, 0.02 / px))[..., None]
        out += sub[0] * w; wsum += w; infos.append(sub[1])
    return out / np.maximum(wsum, 1e-6), f'{len(mats)} materials: ' + ' | '.join(infos)
def clean_floor_one(img, have, px, patch_m=0.9):
    """The whole floor redrawn without clutter: the cleanest seen patch (as in exemplar_fill), repeated along the
    pattern's own lattice when it has one (herringbone stays continuous), on the room's broad light only (median of
    the seen floor in ~35 cm windows, so cables, chair legs and glare spots are gone). Returns (image, info)."""
    H, W = have.shape
    ex = exemplar_fill(img, have, np.zeros_like(have), px, patch_m)      # reuses its patch choice
    if ex is None:
        return None
    _, (x, y, S) = ex
    patch = img[y:y + S, x:x + S]
    sig = S / 6
    patch_hi = patch - cv2.GaussianBlur(patch, (0, 0), sig)
    lat = lattice(cv2.cvtColor((patch_hi * 0.5 + 0.5).astype(np.float32), cv2.COLOR_RGB2GRAY))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if lat is not None:
        t1, t2 = lat
        B = np.array([t1, t2]).T                                       # columns: lattice vectors (x, y)
        Bi = np.linalg.inv(B)
        a = Bi[0, 0] * xx + Bi[0, 1] * yy
        b = Bi[1, 0] * xx + Bi[1, 1] * yy
        fa, fb = a - np.floor(a), b - np.floor(b)
        o = np.array([S / 2, S / 2], np.float32) - (t1 + t2) / 2           # one cell around the patch centre
        mx = (o[0] + fa * t1[0] + fb * t2[0]).astype(np.float32)
        my = (o[1] + fa * t1[1] + fb * t2[1]).astype(np.float32)
        hi = cv2.remap(patch_hi, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        how = f'lattice {np.round(t1, 1).tolist()} {np.round(t2, 1).tolist()} px'
    else:                                                               # no repeat: random quilting as exemplar_fill
        full = exemplar_fill(img, have, np.ones_like(have), px, patch_m)[0]
        hi = full - cv2.GaussianBlur(full, (0, 0), sig)
        how = 'quilting'
    # broad light: median of the seen floor on a coarse grid (~35 cm windows), filled outward, smoothed
    step = max(1, int(0.05 / px))
    hs, ws = (H + step - 1) // step, (W + step - 1) // step
    pad = np.zeros((hs * step, ws * step, 3), np.float32); pad[:H, :W] = img
    hv = np.zeros((hs * step, ws * step), bool); hv[:H, :W] = have
    blocks = pad.reshape(hs, step, ws, step, 3).transpose(0, 2, 1, 3, 4).reshape(hs, ws, -1, 3)
    bm = hv.reshape(hs, step, ws, step).transpose(0, 2, 1, 3).reshape(hs, ws, -1)
    coarse = np.full((hs, ws, 3), np.nan, np.float32)
    for i in range(hs):
        for j in range(ws):
            if bm[i, j].sum() > step:
                coarse[i, j] = np.median(blocks[i, j][bm[i, j]], 0)
    k = 7
    med = np.empty_like(coarse)
    for ch in range(3):                                                 # nan-aware 7x7 median (~35 cm)
        cpad = np.pad(coarse[..., ch], k // 2, constant_values=np.nan)
        win = np.lib.stride_tricks.sliding_window_view(cpad, (k, k))
        med[..., ch] = np.nanmedian(win.reshape(hs, ws, -1), axis=-1)
    fill = np.where(np.isnan(med), np.nanmedian(coarse.reshape(-1, 3), 0), med).astype(np.float32)
    low = cv2.resize(fill, (ws * step, hs * step), interpolation=cv2.INTER_CUBIC)[:H, :W]
    low = cv2.GaussianBlur(low, (0, 0), step * 2)
    return np.clip(low + hi, 0, 1), f'patch ({x}, {y}) {S} px, {how}', fill, step, ~np.isnan(coarse[..., 0])
def removed_boxes(before, v_now, floor_h, gap=0.04, cell=0.05, min_pts=30):
    """pieces of the room before declutter that are gone now -> (centre, size, yaw 0) boxes, one per connected lump"""
    import trimesh
    from scipy.ndimage import label
    from scipy.spatial import cKDTree
    m = trimesh.load(before, force='mesh', process=False)
    p = np.asarray(m.vertices, np.float64)
    p = p[p[:, 2] > floor_h + 0.03]                        # the floor itself is never 'removed'
    d, _ = cKDTree(np.asarray(v_now, np.float64)).query(p, k=1, workers=-1)
    p = p[d > gap]
    if len(p) == 0:
        return []
    lo = p.min(0); ijk = ((p - lo) / cell).astype(int)
    g = np.zeros(ijk.max(0) + 1, bool); g[tuple(ijk.T)] = True
    lab, n = label(g, structure=np.ones((3, 3, 3)))
    pl = lab[tuple(ijk.T)]
    boxes = []
    for k in range(1, n + 1):
        q = p[pl == k]
        if len(q) < min_pts:
            continue
        a_, b_ = q.min(0), q.max(0)
        if (b_ - a_)[:2].max() < 0.08 or (b_ - a_)[:2].max() > 3.0:
            continue                                       # a crumb, or a whole wall slab the declutter dropped
        a_[2] = min(a_[2], floor_h)                        # it stood on the floor: the footprint reaches it
        boxes.append(((a_ + b_) / 2, b_ - a_, 0.0))
    print(f'removed pieces: {len(boxes)} lumps the declutter took out', flush=True)
    return boxes
def main_texture_inpaint():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--glb', required=True)
    ap.add_argument('--seen', required=True, help='bake output stem: <stem>.seen_NN.png')
    ap.add_argument('--px', type=float, default=0.003)
    ap.add_argument('--planes', type=int, default=14)
    ap.add_argument('--min-area', type=float, default=0.3, help='m2 of a plane to be used')
    ap.add_argument('--footprints', type=float, default=0.20, help='floor texels inside RoomPlan furniture footprints grown by this '
                    '(m) are regenerated even if photos saw them (shadows / remnants of the removed furniture); <0 = off')
    ap.add_argument('--exemplar', type=int, default=1, help='1: big holes on horizontal planes (floor) are filled by exemplar tiling, not LaMa')
    ap.add_argument('--exemplar-walls', type=int, default=0, help='1: big holes on walls too, the wall\'s own patch tiled in phase with '
                    'its horizontal period (wood slats, panel lines) instead of LaMa\'s smear')
    ap.add_argument('--only-plane', type=int, default=-1, help='only this plane index (a test)')
    ap.add_argument('--floor-mosaic', default='', help='floor_mosaic.py output (.npz): floor texels take this registered, '
                    'pattern-filled photo mosaic of the floor plane instead of the blended bake')
    ap.add_argument('--floor-clean', type=int, default=0, help='2: the floor tidied (tidy_surface: light evened, clutter such as '
                    'cables and chair-leg ghosts found and refilled by LaMa from the real pattern); 1: the whole floor is redrawn from its cleanest patch on the '
                    'room\'s broad light (clean_floor): cables, chair-leg ghosts and glare go; for showing an empty home')
    ap.add_argument('--poses', default=None, help='refined poses (npz): with --floor-clean 3 the floor pattern comes from a real photo')
    ap.add_argument('--sd', type=int, default=0, help='1: Stable Diffusion inpainting draws the detail of LaMa-filled holes')
    ap.add_argument('--gen-all', type=int, default=1, help='1: every unseen wall / floor texel is generated (a hand-held scan leaves wide gaps); 0: only under removed furniture and in small enclosed gaps')
    ap.add_argument('--removed', default='', help='the room before declutter (GLB in the capture folder): every piece it has '
                    'and this room has not (> 4 cm away) is something removed, and what it hid is generated like furniture')
    ap.add_argument('--fill-model', default='', help='LoRA of the one fill model (fill_model.py): every unseen plane texel is filled by '
                    'it (window by window, checked, plain light where a fill fails); seen texels are never written')
    ap.add_argument('--relight', type=int, default=0, help='1: seen floor texels around removed furniture brightened (for a removed-furniture layer)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    t0 = time.time()
    dev = 'cuda'
    glb = Path(a.glb) if Path(a.glb).exists() else WEB / a.capture / a.glb
    v, f, uv, piece, texs = load_mesh(glb)
    seen_stem = Path(a.seen) if Path(a.seen).is_absolute() else WEB / a.capture / a.seen
    seens = [cv2.imread(str(seen_stem.with_suffix(f'.seen_{k:02d}.png')), 0) > 127 for k in range(len(texs))]
    boxes = []
    if a.footprints >= 0:
        import json
        bundle = Path(ART + '/scenes') / f'{a.capture}_960_rgbd'
        rp = Path(json.loads((bundle / 'scene.json').read_text())['source']) / 'roomplan.json'
        for o in json.loads(rp.read_text())['objects']:
            M = np.array(o['transform']).reshape(4, 4).T
            A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
            boxes.append((np.linalg.inv(A @ M), np.array(o['dimensions']) / 2))
        floor_z = float(np.percentile(v[:, 2], 1))

    # planes from the mesh vertices
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v.astype(np.float64)))
    pcd = pcd.voxel_down_sample(0.02)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=30))
    planes, rest = [], pcd
    for _ in range(a.planes):
        if len(rest.points) < 2000:
            break
        model, inl = rest.segment_plane(0.02, 3, 2000)
        if len(inl) * 0.02 ** 2 < a.min_area:
            break
        planes.append(np.array(model))
        rest = rest.select_by_index(inl, invert=True)
    print(f'{len(planes)} planes  {time.time() - t0:.0f}s', flush=True)

    lama = None if a.fill_model else torch.jit.load(LAMA, map_location=dev).eval()
    glctx = dr.RasterizeCudaContext()
    vt = torch.from_numpy(v).to(dev)
    out_texs = [t.copy() for t in texs]
    # texel positions / normals per piece, packed once: (row, col, position, normal, seen) of the used texels only
    packs, filled_mask = [], []
    for k, tex in enumerate(texs):
        R = tex.shape[0]
        sel = torch.from_numpy(np.where(piece == k)[0]).to(dev)
        fk = torch.from_numpy(f).to(dev)[sel].int().contiguous()
        uvt = torch.from_numpy(uv).to(dev)
        clip = torch.cat([uvt * 2 - 1, torch.zeros_like(uvt[:, :1]), torch.ones_like(uvt[:, :1])], 1)[None].contiguous()
        rast, _ = dr.rasterize(glctx, clip, fk, (R, R))
        tri = rast[0, ..., 3].long() - 1
        ii, jj = torch.nonzero(tri >= 0, as_tuple=True)
        pos = dr.interpolate(vt[None], rast, fk)[0][0][ii, jj]
        fkl = fk.long()
        fn = F.normalize(torch.linalg.cross(vt[fkl[:, 1]] - vt[fkl[:, 0]], vt[fkl[:, 2]] - vt[fkl[:, 0]]), dim=1)
        nrm = fn[tri[ii, jj]]
        seen = torch.from_numpy(seens[k]).to(dev)[ii, jj]
        if boxes:                                   # furniture footprints on the floor: shadows and remnants -> regenerate
            floorish = (pos[:, 2] < floor_z + 0.06) & (nrm[:, 2].abs() > 0.5)
            P_ = torch.cat([pos, torch.ones_like(pos[:, :1])], 1)
            hit = torch.zeros_like(floorish)
            for Ti, hh in boxes:
                loc = P_ @ torch.from_numpy(Ti.astype(np.float32)).to(dev).T
                hit |= (loc[:, 0].abs() < hh[0] + a.footprints) & (loc[:, 2].abs() < hh[2] + a.footprints)
            hit &= floorish
            seen &= ~hit
            print(f'piece {k}: {int(hit.sum())} floor texels in furniture footprints set to regenerate', flush=True)
        packs.append((ii.int().cpu(), jj.int().cpu(), pos.half().cpu(), nrm.half().cpu(), seen.cpu()))
        filled_mask.append(np.zeros(len(ii), bool))
        del rast, tri, pos, nrm, seen, fn
        torch.cuda.empty_cache()
    print(f'packed texels  {time.time() - t0:.0f}s', flush=True)
    filled_total = 0
    done_px = [np.zeros(t.shape[:2], bool) for t in texs]
    # the floor: the horizontal plane with the lowest height (plane n.x + d = 0, z up -> height -d / nz)
    horiz = [(-pl[3] / pl[2], i) for i, pl in enumerate(planes) if abs(pl[2]) > 0.9]
    floor_plane = min(horiz)[1] if horiz else -1
    floor_src = None
    floor_planes = {i for h, i in horiz if h < min(horiz)[0] + 0.10} if horiz else set()
    floor_height = min(horiz)[0] if horiz else -1e9
    fm_pending = []
    furn_boxes = []
    fixed_boxes = []                              # fixtures that stay (a toilet, a sink): what they hide is never seen
    if a.fill_model:                              # what the generator may draw: surfaces removed furniture hid (as Matterport
        import json as _json                      # inpaints its furniture masks); the rest unseen gets the light only
        cj = WEB / a.capture / 'collision.json'
        for it in (_json.loads(cj.read_text())['furniture'] if cj.exists() else []):
            o = it['obb']; bx = (np.array(o['center']), np.array(o['size']), float(o['yaw_deg']))
            fixed_kind = any(k in str(it.get('category', it.get('name', ''))).lower() for k in ('toilet', 'sink', 'bathtub', 'fireplace'))
            if it.get('movable', True) and not fixed_kind:
                furn_boxes.append(bx)
            else:
                fixed_boxes.append(bx)
        ob = Path(ART + '/runs') / f'{a.capture}_objects' / 'objects.json'
        for it in (_json.loads(ob.read_text()) if ob.exists() else []):
            if it.get('source') == 'detected' and it.get('fixed', False) and it.get('size') and min(it['size']) > 0.15:
                fixed_boxes.append((np.array(it['centre']), np.array(it['size']), float(it.get('yaw_deg', 0.0))))
            if it.get('source') == 'detected' and not it.get('fixed', True):
                furn_boxes.append((np.array(it['centre']), np.array(it['size']), float(it.get('yaw_deg', 0.0))))
        if a.removed:                             # what the declutter took out (a basket, a toilet): it hid surface too
            furn_boxes += removed_boxes(WEB / a.capture / a.removed, v, floor_height)
        top_h = max(horiz)[0] if horiz else 1e9       # floor to ceiling: built in (a closet), nothing was hidden behind it
        nb_ = len(furn_boxes)
        furn_boxes = [bx for bx in furn_boxes if bx[0][2] + bx[1][2] / 2 < min(top_h - 0.15, floor_height + 2.0)]
        if nb_ > len(furn_boxes):
            print(f'fill model: {nb_ - len(furn_boxes)} boxes over 2 m (built in), not generated behind', flush=True)
        print(f'fill model: generation limited to what {len(furn_boxes)} movable pieces hid; {len(fixed_boxes)} fixtures (toilet, sink, '
              f'built-ins) left to the light behind them', flush=True)
        import shutil
        import subprocess
        fm_dir = glb.with_name(glb.stem + '_fill_jobs')
        shutil.rmtree(fm_dir, ignore_errors=True); fm_dir.mkdir()   # floor found twice a few cm apart          # texels a plane fill wrote
    for pi, (nx, ny, nz, d) in enumerate(planes):
        if a.only_plane >= 0 and pi != a.only_plane:
            continue
        n = np.array([nx, ny, nz])
        e1 = np.cross(n, [0, 0, 1.0]) if abs(nz) < 0.9 else np.cross(n, [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        nt, e1t, e2t = (torch.tensor(x, dtype=torch.float32, device=dev) for x in (n, e1, e2))
        recs = []
        for k, (ii, jj, pos, nrm, seen) in enumerate(packs):
            pg, ng = pos.to(dev).float(), nrm.to(dev).float()
            # horizontal planes (floor) also take the small bumps furniture legs left (5 cm, tilted normals)
            tol, cosmin = (0.05, 0.6) if abs(nz) > 0.9 else (0.02, 0.85)
            on = ((pg @ nt + float(d)).abs() < tol) & ((ng @ nt).abs() > cosmin)
            if on.any():
                idx = torch.nonzero(on)[:, 0]
                recs.append((k, ii[idx.cpu()].numpy(), jj[idx.cpu()].numpy(), (pg[idx] @ e1t).cpu().numpy(),
                             (pg[idx] @ e2t).cpu().numpy(), seen[idx.cpu()].numpy()))
            del pg, ng
        if not recs:
            continue
        a1 = np.concatenate([r[3] for r in recs]); a2 = np.concatenate([r[4] for r in recs])
        lo1, lo2 = a1.min(), a2.min()
        Wp, Hp = int((a1.max() - lo1) / a.px) + 2, int((a2.max() - lo2) / a.px) + 2
        if Wp * Hp > 6000 * 6000:
            continue
        img = np.zeros((Hp, Wp, 3), np.float32)
        have = np.zeros((Hp, Wp), bool)
        want = np.zeros((Hp, Wp), bool)
        for k, ii, jj, p1, p2, s in recs:
            x = ((p1 - lo1) / a.px).astype(int); y = ((p2 - lo2) / a.px).astype(int)
            img[y[s], x[s]] = texs[k][ii[s], jj[s]]
            have[y[s], x[s]] = True
            want[y[~s], x[~s]] = True
        want &= ~have
        if want.sum() < 50 and not (a.floor_clean and (pi == floor_plane or pi in floor_planes)):
            continue
        # small gaps between splatted texels are not holes: close them before LaMa sees them
        have_c = cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        img = cv2.inpaint((img * 255).astype(np.uint8), (have_c & ~have).astype(np.uint8), 2, cv2.INPAINT_TELEA).astype(np.float32) / 255
        hole = ~have_c & (want | cv2.dilate(want.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
        big_hole = hole.sum() > 0.1 * max(have_c.sum(), 1)
        if a.fill_model:                               # the one fill model, run once for all planes after this loop
            xy = [(k, ii, jj, ((p1 - lo1) / a.px).astype(np.int32), ((p2 - lo2) / a.px).astype(np.int32), s_) for k, ii, jj, p1, p2, s_ in recs]
            relit_px = None
            # Matterport's rule: generate where furniture stood (its footprint, its silhouette on a wall, + 10 cm for the
            # contact shadow); unseen elsewhere (never photographed) gets the surrounding light, nothing invented
            furn = np.zeros(hole.shape, np.uint8)
            near_wall = np.zeros(hole.shape, np.uint8)
            fixed_m = np.zeros(hole.shape, np.uint8)
            for bc, bs, yaw in fixed_boxes:             # a fixture's footprint / its silhouette on a wall it stands at
                cy_, sy_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
                R_ = np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1]])
                cr = bc + (np.array([[x, y, zz] for x in (-.5, .5) for y in (-.5, .5) for zz in (-.5, .5)]) * bs) @ R_.T
                dd = cr @ n + d
                if (abs(nz) > 0.9 and not (-d / nz - 0.05 < cr[:, 2].min() < -d / nz + 0.35)) or (abs(nz) <= 0.9 and np.abs(dd).min() > 0.5):
                    continue
                uvf = np.c_[(cr @ e1 - lo1) / a.px, (cr @ e2 - lo2) / a.px].astype(np.float32)
                cv2.fillConvexPoly(fixed_m, cv2.convexHull(uvf).astype(np.int32), 1)
            fixed_m = cv2.erode(fixed_m, np.ones((5, 5), np.uint8)).astype(bool)   # its contact edge still drawn
            horiz = abs(nz) > 0.9
            plane_h = -d / nz if horiz else 0.0
            for bc, bs, yaw in furn_boxes:
                cy_, sy_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
                R = np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1]])
                corners = bc + (np.array([[x, y, zz] for x in (-.5, .5) for y in (-.5, .5) for zz in (-.5, .5)]) * bs) @ R.T
                dist = corners @ n + d
                if horiz:
                    if not (plane_h - 0.05 < corners[:, 2].min() < plane_h + 0.35):
                        continue                             # not standing on this floor level
                elif np.abs(dist).min() > 1.0:
                    continue                                 # too far from this wall to hide it
                uv_ = np.c_[(corners @ e1 - lo1) / a.px, (corners @ e2 - lo2) / a.px].astype(np.float32)
                cv2.fillConvexPoly(furn, cv2.convexHull(uv_).astype(np.int32), 1)
                if not horiz and np.abs(dist).min() < 0.5:   # standing against this wall: its legs / back were photographed onto it
                    cv2.fillConvexPoly(near_wall, cv2.convexHull(uv_).astype(np.int32), 1)
            core = furn.astype(bool)                         # the footprint / silhouette itself
            regen = np.zeros_like(hole)
            k_ = int(0.10 / a.px) | 1
            furn = cv2.dilate(furn, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_))).astype(bool)
            if horiz:
                # on a floor, what photos saw INSIDE a footprint is the piece's own base (a bed frame, legs) or its dark
                # underside: drawn again, as Matterport redraws its whole furniture mask; walls keep their seen texels
                core_seen = core & have_c
                regen = core_seen
                hole = hole | core_seen
                have_c = have_c & ~core_seen
            elif a.gen_all:
                # on a wall, the silhouette of a piece that stood against it is drawn again too (Matterport redraws its
                # whole furniture mask): chair legs and backs a mask missed are photographed there
                core_seen = near_wall.astype(bool) & have_c
                regen = core_seen
                hole = hole | core_seen
                have_c = have_c & ~core_seen
            structural = abs(nz) < 0.9 or pi in floor_planes or (horiz and plane_h < floor_height + 1.0)   # walls, floors, steps
            # a hand-held scan leaves gaps Matterport's tripod panoramas do not: an unseen patch under 1 m2 with seen
            # surface all round it (not at the plane's open edge) is a scan gap - the generator continues the surface
            ncc, lab_, st_, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), 8)
            open_edge = cv2.dilate((~(have_c | hole)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            touches = np.zeros(ncc, bool); touches[np.unique(lab_[open_edge & hole])] = True     # one pass, not one per patch
            small = st_[:, cv2.CC_STAT_AREA] * a.px ** 2 < 1.0
            keep_ = small & ~touches; keep_[0] = False
            gap = keep_[lab_]
            # a hand-held scan (unlike Matterport's tripod panoramas) leaves whole bands of wall and floor unseen - the
            # top of a wall, behind a row of chairs, the far side of a pillar: on walls and floors every unseen texel is
            # generated (the checks still reject any object or foreign colour); only the ceiling keeps the light alone
            if a.gen_all and structural and not (horiz and pi not in floor_planes and plane_h > floor_height + 1.0):
                gap = np.ones_like(hole)
            if fixed_boxes:
                gap = gap & ~fixed_m                    # behind / under a fixture: never in view, the light suffices
            gen = hole & (furn | gap) & structural
            rest = hole & ~gen
            # the furniture's contact shadow on texels a photo DID see: not redrawn, only brought to the light round it
            # (low frequencies only, brightening only); they are written as 'relit' - the photo's grain stays
            relit = furn & have_c & ~hole & structural & horiz & bool(a.relight)   # floors only; off: furniture shown keeps its shadow
            if relit.sum() > 500:
                lum = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) + 1
                ring = cv2.dilate(relit.astype(np.uint8), np.ones((int(0.3 / a.px) | 1,) * 2, np.uint8)).astype(bool) & have_c & ~relit
                if ring.sum() > 500:
                    sig = max(4.0, 0.08 / a.px)
                    low = cv2.GaussianBlur(lum * have_c, (0, 0), sig) / np.maximum(cv2.GaussianBlur(have_c.astype(np.float32), (0, 0), sig), 1e-3)
                    gain = np.clip(np.median(lum[ring]) / np.maximum(low, 1), 1.0, 2.5)
                    img = np.where(relit[..., None], np.clip(img * gain[..., None], 0, 1), img)
            else:
                relit = np.zeros_like(hole)
            if rest.any():                                   # light only, continued from what was seen
                img = smooth_fill((img * 255).astype(np.uint8), rest, known=have_c).astype(np.float32) / 255
            hole = gen
            relit_px = relit
            # write mask per texel: unseen texels always; seen ones only where they were relit (never redrawn)
            wr = relit | (regen & (hole | rest))                # seen texels written: relit, or redrawn under a footprint
            xy = [(k, ii, jj, xa, ya, s_ & ~wr[np.clip(ya, 0, wr.shape[0] - 1), np.clip(xa, 0, wr.shape[1] - 1)]) for k, ii, jj, xa, ya, s_ in xy]
            if hole.sum() < 2000:                      # nothing (or a few cm) to generate: written now
                res = cv2.inpaint((img * 255).astype(np.uint8), hole.astype(np.uint8), 3, cv2.INPAINT_TELEA).astype(np.float32) / 255 if hole.any() else img
                for k, ii, jj, xa, ya, s_ in xy:          # written now: nothing of this plane is kept for later
                    u = ~s_
                    out_texs[k][ii[u], jj[u]] = res[ya[u], xa[u]]; done_px[k][ii[u], jj[u]] = True; filled_total += int(u.sum())
                del res
            else:
                height = -d / nz if abs(nz) > 0.9 else 0.0
                cls = 'wall' if abs(nz) < 0.9 else ('floor' if pi in floor_planes or height < floor_height + 1.0 else 'ceiling')
                np.savez(fm_dir / f'job_{pi:02d}.npz', image=(img * 255).astype(np.uint8), hole=hole, plane=have_c | hole | rest, px=a.px, cls=cls)
                fm_pending.append((pi, xy))
            print(f'plane {pi}: {Wp}x{Hp} px, {int(hole.sum())} px generated (under furniture), {int(rest.sum())} px light only', flush=True)
            continue
        res, res_from_exemplar = None, False
        if a.floor_clean == 3 and pi in floor_planes:
            if a.poses and floor_src is None:
                floor_src = photo_patch(a.capture, a.poses, n, float(d), e1, e2, a.px)
                print(f'floor source from photo: {None if floor_src is None else floor_src[1]}', flush=True)
            qf = quilt_floor(img, have_c, a.px, lama, dev, photo=floor_src)
            if qf is not None:
                res, info = qf
                hole = np.ones_like(have_c)                              # every floor texel takes the clean floor
                res_from_exemplar = True
                print(f'plane {pi}: floor redrawn clean, {info}', flush=True)
        elif a.floor_clean == 2 and pi in floor_planes:
            res, cm = tidy_surface(img, have_c, a.px, lama, dev)
            hole = cm | ~have_c                                          # tidied spots and unseen texels take the result
            res_from_exemplar = True
            print(f'plane {pi}: floor tidied, {cm.mean():.3f} of it was clutter', flush=True)
        elif a.floor_clean == 1 and abs(nz) > 0.9 and pi == floor_plane:
            cf = clean_floor(img, have_c, a.px)
            if cf is not None:
                res, info = cf
                hole = np.ones_like(hole)                                # every floor texel takes the clean floor
                res_from_exemplar = True
                print(f'plane {pi}: whole floor redrawn from patch at {info}', flush=True)
        if res is None and abs(nz) < 0.3 and big_hole and a.exemplar_walls:
            rim = cv2.dilate(hole.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool) & have_c
            hole = hole | rim
            ex = exemplar_fill(img, have_c & ~rim, hole, a.px, patch_m=0.6, periodic=True)
            if ex is not None:
                res, (ex_x, ex_y, ex_s) = ex
                res_from_exemplar = True
                print(f'plane {pi}: wall exemplar fill from patch at ({ex_x}, {ex_y}) size {ex_s} px', flush=True)
        if res is None and abs(nz) > 0.9 and big_hole and a.exemplar:
            # the seen texels right at the hole's rim are the worst (furniture shadow, mask fringe): refill them too
            rim = cv2.dilate(hole.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool) & have_c
            hole = hole | rim
            ex = exemplar_fill(img, have_c & ~rim, hole, a.px)
            if ex is not None:
                res, (ex_x, ex_y, ex_s) = ex
                res_from_exemplar = True
                print(f'plane {pi}: exemplar fill from patch at ({ex_x}, {ex_y}) size {ex_s} px', flush=True)
        if res is None:
            res = lama_fill(lama, img, hole, dev)
            if a.sd and hole.sum() > 2000:
                res = sd_fill(img, hole, dev, res)
        for k, ii, jj, p1, p2, s in recs:
            xa = ((p1 - lo1) / a.px).astype(int); ya = ((p2 - lo2) / a.px).astype(int)
            u = ~s | (hole[ya, xa] if res_from_exemplar else np.zeros_like(s))
            x, y = xa[u], ya[u]
            out_texs[k][ii[u], jj[u]] = res[y, x]
            filled_total += int(u.sum())
            done_px[k][ii[u], jj[u]] = True
        cv2.imwrite(str(glb.with_name(glb.stem + f'_plane{pi:02d}.jpg')), cv2.cvtColor((np.concatenate([img, res], 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        print(f'plane {pi}: {Wp}x{Hp} px, filled {int(want.sum())} px  {time.time() - t0:.0f}s', flush=True)
    if fm_pending:
        torch.cuda.empty_cache()
        import os
        env = dict(os.environ, PYTHONPATH=ART + '/envs/fill_extra', HF_HOME=os.environ.get('HF_HOME', '/cache/huggingface'), HF_HUB_OFFLINE='1')
        subprocess.run([SD_PY, '-m', 'dulleobang_ai.fill_gen', 'fill_model', str(fm_dir), '--lora', a.fill_model], check=True, env=env,
                       cwd=Path(__file__).resolve().parents[1])
        for pi, xy in fm_pending:
            res = cv2.cvtColor(cv2.imread(str(fm_dir / f'out_{pi:02d}.png')), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            for k, ii, jj, xa, ya, s_ in xy:
                u = ~s_                              # unseen (and relit / redrawn) texels: what a photo saw is never redrawn
                out_texs[k][ii[u], jj[u]] = res[ya[u], xa[u]]
                done_px[k][ii[u], jj[u]] = True
                filled_total += int(u.sum())
        print(f'fill model: {len(fm_pending)} planes written  {time.time() - t0:.0f}s', flush=True)
    # texels still unseen and on no plane: the colour of the nearest seen texel in 3D (a measured surface continued),
    # instead of the grey average push-pull leaves
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    seen_pos, seen_col = [], []
    for k, (ii, jj, pos, nrm, seen) in enumerate(packs):
        idx = np.nonzero(seen.numpy())[0]
        idx = idx[rng.random(len(idx)) < min(1.0, 4e6 / max(1, sum(int(p_[4].sum()) for p_ in packs)))]
        # search in (position, 0.1 m x normal): a floor texel takes a floor colour, not the baseboard's next to it
        seen_pos.append(np.c_[pos[idx].float().numpy(), 0.1 * nrm[idx].float().numpy()])
        seen_col.append(out_texs[k][ii[idx].numpy(), jj[idx].numpy()])
    tree = cKDTree(np.concatenate(seen_pos))
    seen_col = np.concatenate(seen_col)
    rest_total = 0
    for k, (ii, jj, pos, nrm, seen) in enumerate(packs):
        done = done_px[k][ii.numpy(), jj.numpy()]
        rest = ~seen.numpy() & ~done
        if rest.any():
            q = np.c_[pos[rest].float().numpy(), 0.1 * nrm[rest].float().numpy()]
            uq, inv = np.unique(q, axis=0, return_inverse=True)          # fp16 positions repeat: each distinct query once
            _, nn = tree.query(uq, k=8, workers=-1)
            s8 = np.partition(seen_col[nn], (3, 4), axis=1)             # median of 8: one dark texel cannot win
            out_texs[k][ii.numpy()[rest], jj.numpy()[rest]] = ((s8[:, 3] + s8[:, 4]) / 2)[inv.ravel()]
            rest_total += int(rest.sum())
    print(f'nearest-seen fill: {rest_total} texels  {time.time() - t0:.0f}s', flush=True)
    if a.floor_mosaic:
        fm = np.load(a.floor_mosaic)
        mimg = fm['image'].astype(np.float32) / 255
        mreg = fm['region'] if 'region' in fm else fm['have']
        mn, md, me1, me2, mlo, mpx = fm['n'], float(fm['d']), fm['e1'], fm['e2'], fm['lo'], float(fm['px'])
        Hm, Wm = mreg.shape

        def bilin(x, y):
            x0 = np.clip(np.floor(x).astype(int), 0, Wm - 2); y0 = np.clip(np.floor(y).astype(int), 0, Hm - 2)
            fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
            return ((mimg[y0, x0] * (1 - fx) + mimg[y0, x0 + 1] * fx) * (1 - fy)
                    + (mimg[y0 + 1, x0] * (1 - fx) + mimg[y0 + 1, x0 + 1] * fx) * fy)
        hits = []
        for k, (ii, jj, pos, nrm, seen) in enumerate(packs):
            p = pos.float().numpy(); nz = nrm.float().numpy() @ mn
            on = (np.abs(p @ mn + md) < 0.04) & (np.abs(nz) > 0.9)
            mx = (p @ me1 - mlo[0]) / mpx; my = (p @ me2 - mlo[1]) / mpx
            xi, yi = np.clip(mx.astype(int), 0, Wm - 1), np.clip(my.astype(int), 0, Hm - 1)
            on &= (mx >= 0) & (mx < Wm - 1) & (my >= 0) & (my < Hm - 1)
            on[on] = mreg[yi[on], xi[on]]
            hits.append((k, on, mx, my))
        # one colour gain so the raw photos sit in the optimised texture's exposure (medians over the seen floor)
        a_, b_ = [], []
        for k, on, mx, my in hits:
            ii, jj, seen = packs[k][0].numpy(), packs[k][1].numpy(), packs[k][4].numpy()
            u = on & seen
            a_.append(out_texs[k][ii[u], jj[u]])
            b_.append(bilin(mx[u], my[u]))
        a_, b_ = np.concatenate(a_), np.concatenate(b_)
        gain = np.median(a_, 0) / np.maximum(np.median(b_, 0), 1e-3) if len(a_) > 1000 else np.ones(3)
        tot = 0
        for k, on, mx, my in hits:
            ii, jj = packs[k][0].numpy(), packs[k][1].numpy()
            col = bilin(mx[on], my[on])
            out_texs[k][ii[on], jj[on]] = np.clip(col * gain, 0, 1)
            tot += int(on.sum())
        print(f'floor mosaic: {tot} texels, colour gain {np.round(gain, 3)}', flush=True)
    out = Path(a.out) if a.out else glb.with_name(glb.stem + '_inp.glb')
    parts = []
    for k, img in enumerate(out_texs):
        sel = piece == k
        used, inv = np.unique(f[sel], return_inverse=True)
        ok, png = cv2.imencode('.png', cv2.cvtColor((np.clip(img, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
        parts.append((v[used], inv.reshape(-1, 3), uv[used], png.tobytes()))
    write_glb_multi(out, parts)
    print(f'wrote {out}: {filled_total} texels inpainted  {time.time() - t0:.0f}s')


COMMANDS = {'texture_inpaint': main_texture_inpaint}


def main():
    """python -m dulleobang_ai.fill COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
