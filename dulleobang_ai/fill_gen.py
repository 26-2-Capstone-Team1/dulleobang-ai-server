"""Stage 6, fill: the fill model (SDXL inpainting + ControlNet-Union + our LoRA trained on ARKitScenes) and its
training.

    python -m dulleobang_ai.fill_gen fill_model JOBS --lora LORA
    python -m dulleobang_ai.fill_gen train_fill_lora [args]
"""
from pathlib import Path
import argparse
import json
import math
import os
import sys
import time

from PIL import Image
from diffusers import StableDiffusionInpaintPipeline
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .util import control_image, hole_mask, smooth_fill

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


def main_sd_inpaint_helper():
    z = np.load(sys.argv[1])
    pipe = StableDiffusionInpaintPipeline.from_pretrained('sd2-community/stable-diffusion-2-inpainting', torch_dtype=torch.float16).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    h, w = z['mask'].shape
    y = pipe(prompt=str(z['prompt']), negative_prompt=str(z['negative']), image=Image.fromarray(z['image']), mask_image=Image.fromarray(z['mask']),
             height=h, width=w, num_inference_steps=30, guidance_scale=6.0, generator=torch.Generator('cuda').manual_seed(0),
             strength=float(z['strength']) if 'strength' in z else 1.0).images[0]
    np.save(sys.argv[2], np.asarray(y))


BASE = 'diffusers/stable-diffusion-xl-1.0-inpainting-0.1'
CNET = 'xinsir/controlnet-union-sdxl-1.0'
VAE = 'madebyollin/sdxl-vae-fp16-fix'
CANNY = 3                                                      # ControlNet-Union's canny / lineart control type
PROMPTS = {'floor': 'floor of an empty room, photo', 'wall': 'wall of an empty room, photo',
           'ceiling': 'ceiling of an empty room, photo', 'surface': 'surface of an empty room, photo'}
def prompt_of(cls):
    return PROMPTS.get(cls, PROMPTS['surface'])
class Pairs(Dataset):
    def __init__(self, root, holdout, seed=0, only_holdout=False, fixed=False):
        hold = set(Path(holdout).read_text().split()) if holdout else set()
        self.items = []
        for j in sorted(Path(root).glob('*.json')):
            meta = json.loads(j.read_text())
            if (meta['video'] in hold) != only_holdout:
                continue
            self.items.append((j.with_suffix('.jpg'), j.with_name(j.stem + '_valid.png'), meta))
        self.seed, self.fixed = seed, fixed                            # fixed: the same holes every time (validation)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        img_p, val_p, meta = self.items[k]
        rng = np.random.default_rng((self.seed, k) if self.fixed else (self.seed, k, int(time.time() * 1e6) % 2 ** 31))
        img = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        valid = cv2.imread(str(val_p), 0) > 127
        px = meta['px']
        if not self.fixed:
            # scale: a random square of 75-100 % resized back (about 1-3 mm/px; fill_model fills at 2 mm/px)
            S0 = img.shape[0]
            c = int(S0 * rng.uniform(0.75, 1.0))
            y0, x0 = rng.integers(0, S0 - c + 1, 2)
            img = cv2.resize(img[y0:y0 + c, x0:x0 + c], (S0, S0), interpolation=cv2.INTER_LINEAR if c < S0 else cv2.INTER_AREA)
            valid = cv2.resize(valid[y0:y0 + c, x0:x0 + c].astype(np.uint8), (S0, S0), interpolation=cv2.INTER_NEAREST) > 0
            px = px * c / S0
            # exposure / white balance of another phone shot
            g = rng.uniform(0.85, 1.15) * rng.uniform(0.93, 1.07, 3)
            img = np.clip(255 * (img / 255.0) ** rng.uniform(0.85, 1.15) * g, 0, 255).astype(np.uint8)
        if rng.random() < 0.5:
            img, valid = img[:, ::-1], valid[:, ::-1]
        if meta['cls'] in ('floor', 'ceiling', 'surface'):          # no up on a floor: any quarter turn
            q = int(rng.integers(0, 4))
            img, valid = np.rot90(img, q), np.rot90(valid, q)
        img, valid = np.ascontiguousarray(img), np.ascontiguousarray(valid)
        S = img.shape[0]
        hole = hole_mask(S, px, rng, 'wall' if meta['cls'] == 'wall' else 'floor')
        masked = img.copy()
        masked[hole] = 0
        ctrl, _ = control_image(masked, hole, px)
        cls = meta['cls'] if (self.fixed or rng.random() > 0.1) else 'drop'           # 10 %: no prompt (classifier-free guidance)
        return dict(image=torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1,
                    hole=torch.from_numpy(hole)[None].float(), valid=torch.from_numpy(valid)[None].float(),
                    control=torch.from_numpy(ctrl)[None].float().repeat(3, 1, 1) / 255, cls=cls)
def main_train_fill_lora():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--holdout', default=''); ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--bs', type=int, default=2); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=32); ap.add_argument('--save-every', type=int, default=250)
    ap.add_argument('--compile', type=int, default=1, help='torch.compile (Triton) the frozen ControlNet and VAE encoder')
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--resume', default='')
    ap.add_argument('--snr-gamma', type=float, default=5.0, help='Min-SNR loss weighting (0: off)')
    ap.add_argument('--val-every', type=int, default=500)
    a = ap.parse_args()
    from accelerate import Accelerator
    from diffusers import AutoencoderKL, ControlNetUnionModel, DDPMScheduler, StableDiffusionXLInpaintPipeline, UNet2DConditionModel
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict

    acc = Accelerator(mixed_precision='bf16')
    dev, dt = acc.device, torch.bfloat16
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # prompts once (5 strings), then the text encoders go
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(BASE, unet=None, vae=None, torch_dtype=dt, variant='fp16').to(dev)
    emb = {}
    with torch.no_grad():
        for key, text in list(PROMPTS.items()) + [('drop', '')]:
            pe, _, pooled, _ = pipe.encode_prompt(text, device=dev, num_images_per_prompt=1, do_classifier_free_guidance=False)
            emb[key] = (pe[0], pooled[0])
    del pipe
    torch.cuda.empty_cache()

    unet = UNet2DConditionModel.from_pretrained(BASE, subfolder='unet', variant='fp16', torch_dtype=dt).to(dev)
    cdir = Path(snapshot_download(CNET, allow_patterns=['config_promax.json', 'diffusion_pytorch_model_promax.safetensors']))
    local = out / '_controlnet'
    local.mkdir(exist_ok=True)
    for dst, src in (('config.json', 'config_promax.json'), ('diffusion_pytorch_model.safetensors', 'diffusion_pytorch_model_promax.safetensors')):
        if acc.is_main_process and not (local / dst).exists():
            (local / dst).symlink_to(cdir / src)
    acc.wait_for_everyone()
    cnet = ControlNetUnionModel.from_pretrained(local, torch_dtype=dt).to(dev).eval().requires_grad_(False)
    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=dt).to(dev).eval().requires_grad_(False)
    sched = DDPMScheduler.from_pretrained(BASE, subfolder='scheduler')
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights='gaussian',
                                target_modules=['to_q', 'to_k', 'to_v', 'to_out.0']))
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()                                    # LoRA weights in fp32, the base in bf16
    unet.enable_gradient_checkpointing()
    if a.resume:
        from safetensors.torch import load_file
        set_peft_model_state_dict(unet, load_file(a.resume))
    encode = vae.encode
    cnet_raw = cnet                                                   # validation: batch 1, uncompiled (no recompile)
    if a.compile:                                                      # frozen, forward only: Triton kernels via inductor
        cnet = torch.compile(cnet, mode='default', dynamic=False)
        encode = torch.compile(vae.encode, mode='default', dynamic=False)
    params = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2, fused=True)
    warm = 50
    lr_at = lambda s: a.lr * min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
    ds = Pairs(a.pairs, a.holdout)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True,
                    pin_memory=True, collate_fn=lambda b: {k: (torch.stack([x[k] for x in b]) if k != 'cls' else [x[k] for x in b]) for k in b[0]})
    unet, opt, dl = acc.prepare(unet, opt, dl)
    val = Pairs(a.pairs, a.holdout, seed=1, only_holdout=True, fixed=True) if a.holdout else None
    best_val = float('inf')

    def validate():
        if not val or not len(val):
            return None
        unet.eval()
        g = torch.Generator(device=dev).manual_seed(0)
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(min(len(val), 48)):
                b = val[i]
                img, hole, valid, ctrl = (b[k][None].to(dev, dt) for k in ('image', 'hole', 'valid', 'control'))
                lat = vae.encode(img).latent_dist.mean * sf
                mlat = vae.encode(img * (1 - hole)).latent_dist.mean * sf
                for t_ in (200, 500, 800):
                    t = torch.tensor([t_], device=dev)
                    noise = torch.randn(lat.shape, generator=g, device=dev, dtype=lat.dtype)
                    noisy = sched.add_noise(lat, noise, t)
                    pe, pooled = emb[b['cls']][0][None].to(dt), emb[b['cls']][1][None].to(dt)
                    cond = dict(text_embeds=pooled, time_ids=tids[None])
                    down, mid = cnet_raw(noisy, t, encoder_hidden_states=pe, controlnet_cond=[ctrl], control_type=ctype[None],
                                     control_type_idx=[CANNY], conditioning_scale=1.0, added_cond_kwargs=cond, return_dict=False)
                    m_lat = F.interpolate(hole, size=lat.shape[-2:], mode='nearest')
                    pred = acc.unwrap_model(unet)(torch.cat([noisy, m_lat, mlat], 1), t, encoder_hidden_states=pe, added_cond_kwargs=cond,
                                                  down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
                    w = F.interpolate(valid, size=lat.shape[-2:], mode='area') * m_lat          # the hole only
                    tot += float(((pred.float() - noise.float()) ** 2 * w).sum() / (w.sum() * 4).clamp_min(1)); n += 1
        unet.train()
        return tot / max(n, 1)
    if acc.is_main_process:
        print(f'{len(ds)} pairs, {acc.num_processes} GPU x batch {a.bs}, {sum(p.numel() for p in params) / 1e6:.1f} M LoRA parameters', flush=True)
    sf = vae.config.scaling_factor
    alphas = sched.alphas_cumprod.to(dev)
    tids = torch.tensor([768, 768, 0, 0, 768, 768], device=dev, dtype=dt)
    ctype = torch.zeros(cnet.config.num_control_type if hasattr(cnet, 'config') else 8, device=dev, dtype=dt)
    ctype[CANNY] = 1
    step, t0, log = 0, time.time(), []
    unet.train()
    while step < a.steps:
        for b in dl:
            img, hole, valid, ctrl = (b[k].to(dev, dt) for k in ('image', 'hole', 'valid', 'control'))
            B = img.shape[0]
            with torch.no_grad():
                lat = encode(img).latent_dist.sample() * sf
                mlat = encode(img * (1 - hole)).latent_dist.sample() * sf
                noise = torch.randn_like(lat)
                t = torch.randint(0, sched.config.num_train_timesteps, (B,), device=dev).long()
                noisy = sched.add_noise(lat, noise, t)
                pe = torch.stack([emb[c][0] for c in b['cls']]).to(dt)
                pooled = torch.stack([emb[c][1] for c in b['cls']]).to(dt)
                cond = dict(text_embeds=pooled, time_ids=tids.repeat(B, 1))
                down, mid = cnet(noisy, t, encoder_hidden_states=pe, controlnet_cond=[ctrl], control_type=ctype.repeat(B, 1),
                                 control_type_idx=[CANNY], conditioning_scale=1.0, added_cond_kwargs=cond, return_dict=False)
            m_lat = F.interpolate(hole, size=lat.shape[-2:], mode='nearest')
            with acc.accumulate(unet):
                pred = unet(torch.cat([noisy, m_lat, mlat], 1), t, encoder_hidden_states=pe, added_cond_kwargs=cond,
                            down_block_additional_residuals=[d.to(dt) for d in down], mid_block_additional_residual=mid.to(dt)).sample
                # the hole is what is learnt; outside it (given to the model) only a little, for the seam; off-plane
                # pixels (clutter, no laser depth) not at all
                w = F.interpolate(valid, size=lat.shape[-2:], mode='area') * (0.1 + 0.9 * m_lat)
                per = ((pred.float() - noise.float()) ** 2 * w).sum((1, 2, 3)) / (w.sum((1, 2, 3)) * lat.shape[1]).clamp_min(1)
                if a.snr_gamma > 0:                    # Min-SNR: the easy, low-noise steps stop dominating the gradient
                    snr = alphas[t] / (1 - alphas[t])
                    per = per * torch.clamp(snr, max=a.snr_gamma) / snr
                loss = per.mean()
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(params, 1.0)
                for g in opt.param_groups:
                    g['lr'] = lr_at(step)
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            log.append(loss.item())
            if acc.is_main_process and step % 10 == 0:
                el = time.time() - t0
                print(f'step {step}/{a.steps} loss {np.mean(log[-10:]):.4f} lr {lr_at(step):.2e} {el / step:.2f} s/step, '
                      f'eta {el / step * (a.steps - step) / 60:.0f} min', flush=True)
            if acc.is_main_process and val and (step % a.val_every == 0 or step == a.steps):
                vl = validate()
                print(f'step {step}: hold-out loss in the hole {vl:.4f} (best {min(best_val, vl):.4f})', flush=True)
                if vl < best_val:
                    best_val = vl
                    from safetensors.torch import save_file
                    sd = get_peft_model_state_dict(acc.unwrap_model(unet))
                    save_file({k: v.detach().to(torch.float16).cpu().contiguous() for k, v in sd.items()}, str(out / 'lora_best.safetensors'))
            if acc.is_main_process and (step % a.save_every == 0 or step == a.steps):
                from safetensors.torch import save_file
                sd = get_peft_model_state_dict(acc.unwrap_model(unet))
                save_file({k: v.detach().to(torch.float16).cpu().contiguous() for k, v in sd.items()}, str(out / f'lora_{step:05d}.safetensors'))
                save_file({k: v.detach().to(torch.float16).cpu().contiguous() for k, v in sd.items()}, str(out / 'lora_last.safetensors'))
                (out / 'loss.json').write_text(json.dumps(log))
            if step >= a.steps:
                break
    acc.wait_for_everyone()
    if acc.is_main_process:
        print(f'done {step} steps {(time.time() - t0) / 60:.0f} min', flush=True)


NEG = 'furniture, chair, table, desk, object, person, rug, mat, carpet runner, painting, picture, text, shadow, stain, blurry, lowres'
OBJECT_WORDS = ['chair', 'table', 'furniture', 'object', 'person', 'bag', 'box']
class FillModel:
    def __init__(self, lora, steps=30, size=1024, check=True):
        from diffusers import AutoencoderKL, ControlNetUnionModel, StableDiffusionXLControlNetUnionInpaintPipeline
        from huggingface_hub import snapshot_download
        cdir = Path(snapshot_download(CNET, allow_patterns=['config_promax.json', 'diffusion_pytorch_model_promax.safetensors']))
        local = (Path(lora).parent if lora and lora != 'base' else Path(ART + '/models/fill_lora')) / '_controlnet'
        local.mkdir(exist_ok=True)
        for dst, src in (('config.json', 'config_promax.json'), ('diffusion_pytorch_model.safetensors', 'diffusion_pytorch_model_promax.safetensors')):
            if not (local / dst).exists():
                (local / dst).symlink_to(cdir / src)
        dt = torch.float16
        cnet = ControlNetUnionModel.from_pretrained(local, torch_dtype=dt)
        vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=dt)
        self.pipe = StableDiffusionXLControlNetUnionInpaintPipeline.from_pretrained(BASE, controlnet=cnet, vae=vae, torch_dtype=dt, variant='fp16').to('cuda')
        if lora and lora != 'base':                   # 'base': the model as released, no LoRA
            self.merged = merge_lora(self.pipe.unet, lora)               # into the weights: no LoRA cost per step
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.unet.compile(mode='default', dynamic=False)   # Triton kernels (fixed window size); in place: the pipeline still sees a UNet
        self.steps, self.size = steps, size
        self.emb = {}
        self.sam = None
        if check:
            from .segment import Sam3Runtime
            self.sam = Sam3Runtime(keep_images=1)

    def _prompt(self, cls):
        if cls not in self.emb:
            with torch.no_grad():
                pe, ne, pp, np_ = self.pipe.encode_prompt(prompt_of(cls), device='cuda', num_images_per_prompt=1,
                                                         do_classifier_free_guidance=True, negative_prompt=NEG)
            self.emb[cls] = (torch.cat([ne, pe]), torch.cat([np_, pp]))
        return self.emb[cls]

    @torch.no_grad()
    def _window(self, img, hole, px, cls, seed, guidance=5.0, cscale=0.8):
        """the same model the LoRA was trained in (train_fill_lora.py): the 9-channel inpainting UNet fed [noisy latents,
        mask, masked-image latents] plus the ControlNet-Union residuals (canny mode) of the control image; Euler, CFG"""
        ctrl, info = control_image(img, hole, px)
        S = img.shape[0]
        dev, dt = 'cuda', torch.float16
        p = self.pipe
        sf = p.vae.config.scaling_factor
        x = torch.tensor(img, device=dev).permute(2, 0, 1)[None].to(dt) / 127.5 - 1
        m = torch.tensor(hole, device=dev)[None, None].to(dt)
        mlat = p.vae.encode(x * (1 - m)).latent_dist.mode() * sf
        m_lat = torch.nn.functional.interpolate(m, size=mlat.shape[-2:], mode='nearest')
        c = torch.tensor(ctrl, device=dev)[None, None].to(dt).repeat(1, 3, 1, 1) / 255
        pe, pooled = self._prompt(cls)
        tids = torch.tensor([[S, S, 0, 0, S, S]] * 2, device=dev, dtype=dt)
        cond = dict(text_embeds=pooled, time_ids=tids)
        ctype = torch.zeros(2, p.controlnet.config.num_control_type, device=dev, dtype=dt); ctype[:, CANNY] = 1
        sch = p.scheduler
        sch.set_timesteps(self.steps, device=dev)
        g = torch.Generator(dev).manual_seed(seed)
        lat = torch.randn(mlat.shape, generator=g, device=dev, dtype=dt) * sch.init_noise_sigma
        for t in sch.timesteps:
            li = sch.scale_model_input(torch.cat([lat] * 2), t)
            down, mid = p.controlnet(li, t, encoder_hidden_states=pe, controlnet_cond=[torch.cat([c] * 2)], control_type=ctype,
                                     control_type_idx=[CANNY], conditioning_scale=cscale, added_cond_kwargs=cond, return_dict=False)
            eps = p.unet(torch.cat([li, torch.cat([m_lat] * 2), torch.cat([mlat] * 2)], 1), t, encoder_hidden_states=pe, added_cond_kwargs=cond,
                         down_block_additional_residuals=down, mid_block_additional_residual=mid, return_dict=False)[0]
            eu, ec = eps.chunk(2)
            lat = sch.step(eu + guidance * (ec - eu), t, lat, return_dict=False)[0]
        out = p.vae.decode(lat / sf, return_dict=False)[0]
        out = ((out[0].float().permute(1, 2, 0) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()
        return out, info

    def check(self, filled, hole, real=None):
        """(ok, reason): no object drawn into the hole, no invented high-frequency detail"""
        g = cv2.cvtColor(filled, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2))
        ring = cv2.dilate(hole.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool) & ~hole
        if real is not None:                            # the ring is photo texels only, not light carried off the plane
            ring &= real
        if ring.sum() > 500 and hole.sum() > 500:
            r = hp[hole].mean() / max(hp[ring].mean(), 0.5)
            if r > 2.5:
                return False, f'detail {r:.1f}x the ring'
        # the fill must be the same surface: its hue/saturation spread like the seen ring's (a red rug on a wood floor is not)
        if ring.sum() > 500 and hole.sum() > 500:
            hsv = cv2.cvtColor(filled, cv2.COLOR_RGB2HSV)
            h1 = cv2.calcHist([hsv[hole].reshape(-1, 1, 3)], [0, 1], None, [18, 8], [0, 180, 0, 256]).astype(np.float32)
            h2 = cv2.calcHist([hsv[ring].reshape(-1, 1, 3)], [0, 1], None, [18, 8], [0, 180, 0, 256]).astype(np.float32)
            bd = cv2.compareHist(h1 / h1.sum(), h2 / h2.sum(), cv2.HISTCMP_BHATTACHARYYA)
            if bd > 0.45:
                return False, f'colours unlike the ring ({bd:.2f})'
        if self.sam is not None:
            found = self.sam.segment_many(filled, OBJECT_WORDS, threshold=0.6)
            for w, ms in found.items():
                for m, sc in ms:
                    # a "person" over half the window is SAM 3 reading a large plain surface, not a drawn object
                    if (m & hole).sum() > 0.03 * hole.sum() and m.mean() < 0.5:
                        return False, f'"{w}" drawn ({sc:.2f})'
        return True, 'ok'

    def fill(self, img, hole, px, cls, log, band_m=0.3, real=None):
        """img HxWx3 uint8, hole HxW bool -> img with every hole pixel filled. A large hole is filled from its edge
        inwards, a band (band_m) at a time: each window holds at most about half hole, as in training, and the inner
        part waits as plain light (context, not hole) until the band before it is drawn."""
        S = self.size                                   # one size for every window: the compiled UNet never recompiles
        img = img.copy()
        todo = hole.copy()
        H, W = hole.shape
        band_px = max(16, int(band_m / px))
        k = 0
        for rnd in range(12):
            if not todo.any():
                break
            dist = cv2.distanceTransform((todo).astype(np.uint8), cv2.DIST_L2, 5)
            band = todo & (dist <= band_px)
            ctx = np.where(todo[..., None], smooth_fill(img, todo, known=~hole), img)   # inner part: light from seen pixels only
            n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(band.astype(np.uint8), np.ones((15, 15), np.uint8)))
            for c in np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1:
                x0, y0, w, h = stats[c, :4]
                for wy in range(y0, max(y0 + 1, y0 + h - S // 4), max(1, (S * 3) // 4)):
                    for wx in range(x0, max(x0 + 1, x0 + w - S // 4), max(1, (S * 3) // 4)):
                        cy = min(max(wy + min(h, S) // 2, S // 2), H - S // 2) if H >= S else S // 2
                        cx = min(max(wx + min(w, S) // 2, S // 2), W - S // 2) if W >= S else S // 2
                        ys, xs = slice(cy - S // 2, cy + S - S // 2), slice(cx - S // 2, cx + S - S // 2)
                        hw = (band & todo)[ys, xs]
                        if hw.sum() < 64:
                            continue
                        rw = None if real is None else (real | (hole & ~todo))[ys, xs]   # photo texels + what is drawn already
                        win = ctx[ys, xs]
                        pad = (S - win.shape[0], S - win.shape[1])
                        if pad != (0, 0):
                            win = np.pad(win, ((0, pad[0]), (0, pad[1]), (0, 0)), mode='symmetric')
                            hw = np.pad(hw, ((0, pad[0]), (0, pad[1])))
                            rw = None if rw is None else np.pad(rw, ((0, pad[0]), (0, pad[1])))
                        t0 = time.time()
                        out, info = self._window(win, hw, px, cls, seed=k)
                        out = colour_match(out, win, hw)
                        ok, why = self.check(out, hw, rw)
                        if not ok:
                            out = smooth_fill(win, hw)
                        f = cv2.GaussianBlur(hw.astype(np.float32), (0, 0), 2)[..., None]
                        f = np.maximum(f, hw[..., None])
                        res = (out * f + win * (1 - f)).astype(np.uint8)
                        hh, ww = img[ys, xs].shape[:2]
                        sel = hw[:hh, :ww]
                        img[ys, xs][sel] = res[:hh, :ww][sel]
                        ctx[ys, xs][sel] = res[:hh, :ww][sel]
                        todo[ys, xs] &= ~sel
                        log.append(dict(window=[int(ys.start), int(xs.start), int(S)], round=rnd, hole_px=int(hw.sum()), control=info, ok=ok,
                                        why=why, sec=round(time.time() - t0, 1)))
                        k += 1
            band &= todo
            if band.any():                              # a band no window took (specks): the light continued
                img = np.where(band[..., None], smooth_fill(img, band, known=~todo), img)
                todo &= ~band
        if todo.any():
            img = np.where(todo[..., None], smooth_fill(img, todo), img)
            log.append(dict(window=None, hole_px=int(todo.sum()), control='', ok=True, why='left after the bands: light continued', sec=0))
        return img
def merge_lora(unet, path, scale=1.0):
    """train_fill_lora.py saves the peft state dict (<module>.lora_A.weight / lora_B.weight, alpha = rank): each target
    linear takes W += scale * B @ A. Returns how many layers changed (0 means the keys did not match: an error)."""
    from safetensors.torch import load_file
    sd = load_file(str(path))
    mods = dict(unet.named_modules())
    n = 0
    for k, A in sd.items():
        if '.lora_A.' not in k:
            continue
        name = k.split('.lora_A.')[0]
        B = sd[k.replace('.lora_A.', '.lora_B.')]
        name = name[len('base_model.model.'):] if name.startswith('base_model.model.') else name
        m = mods.get(name)
        if m is None or not hasattr(m, 'weight'):
            continue
        with torch.no_grad():
            m.weight += (scale * (B.float().to(m.weight.device) @ A.float().to(m.weight.device))).to(m.weight.dtype)
        n += 1
    if n == 0:
        raise RuntimeError(f'{path}: no LoRA layer matched the UNet')
    print(f'LoRA {Path(path).name}: {n} layers merged', flush=True)
    return n
def colour_match(out, img, hole):
    """the generator's colour drift removed: its ring matched to the photo's ring (mean and spread per channel)"""
    ring = cv2.dilate(hole.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool) & ~hole
    if ring.sum() < 100:
        return out
    o, i = out.astype(np.float32), img.astype(np.float32)
    mo, so = o[ring].mean(0), o[ring].std(0) + 1e-3
    mi, si = i[ring].mean(0), i[ring].std(0) + 1e-3
    return np.clip((o - mo) / so * si + mi, 0, 255).astype(np.uint8)
def main_fill_model():
    ap = argparse.ArgumentParser(); ap.add_argument('jobs'); ap.add_argument('--lora', default='')
    ap.add_argument('--steps', type=int, default=30); ap.add_argument('--check', type=int, default=1)
    ap.add_argument('--px-fill', type=float, default=0.002, help='m/px the fill runs at (the LoRA\'s training scale)')
    a = ap.parse_args()
    d = Path(a.jobs)
    jobs = sorted(d.glob('job_*.npz'))
    t0 = time.time()
    # save points: one plane's fill by the content of its job + the model + the settings + this code; a repeated or
    # resumed fill takes a plane it already did from cow_store/fill and loads the model only when a plane is new
    import hashlib, shutil
    CK = d.parent / 'cow_store' / 'fill'; CK.mkdir(parents=True, exist_ok=True)
    lp = Path(a.lora) if a.lora else None
    base = hashlib.sha256(b''.join((Path(__file__).parent / n).read_bytes() for n in ('fill_gen.py', 'util.py'))
                          + f'{a.steps}:{a.check}:{a.px_fill}:{lp}:{lp.stat().st_size if lp else 0}:{int(lp.stat().st_mtime) if lp else 0}'.encode())
    model = None
    for j in jobs:
        tag = j.stem.split('_', 1)[1]
        key = base.copy(); key.update(j.read_bytes()); key = key.hexdigest()[:24]
        if (CK / f'{key}.png').exists() and (CK / f'{key}.json').exists():
            shutil.copyfile(CK / f'{key}.png', d / f'out_{tag}.png'); shutil.copyfile(CK / f'{key}.json', d / f'out_{tag}.json')
            print(f'{j.name}: from the save point', flush=True)
            continue
        if model is None:
            model = FillModel(a.lora, steps=a.steps, check=bool(a.check))
            print(f'fill model loaded  {time.time() - t0:.0f}s', flush=True)
        z = np.load(j)
        log = []
        img, hole, px = z['image'], z['hole'].astype(bool), float(z['px'])
        plane = z['plane'].astype(bool) if 'plane' in z else np.ones_like(hole)
        # off the plane (its bounding box, door cut-outs): not context - the plane's own light carried there
        img = np.where((~plane)[..., None], smooth_fill(img, ~plane, known=plane & ~hole), img)
        real = plane & ~hole                               # photo texels: the check's reference ring
        H0, W0 = hole.shape
        s = px / a.px_fill                                 # the LoRA learnt 1-3 mm/px: fill at 2 mm
        if abs(s - 1) > 0.05:
            img = cv2.resize(img, (int(W0 * s), int(H0 * s)), interpolation=cv2.INTER_CUBIC)
            hole = cv2.resize(hole.astype(np.uint8), (int(W0 * s), int(H0 * s)), interpolation=cv2.INTER_NEAREST) > 0
            real = cv2.resize(real.astype(np.uint8), (int(W0 * s), int(H0 * s)), interpolation=cv2.INTER_NEAREST) > 0
        out = model.fill(img, hole, a.px_fill if abs(s - 1) > 0.05 else px, str(z['cls']), log, real=real)
        if out.shape[:2] != (H0, W0):
            out = cv2.resize(out, (W0, H0), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(d / f'out_{tag}.png'), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        (d / f'out_{tag}.json').write_text(json.dumps(log))
        shutil.copyfile(d / f'out_{tag}.json', CK / f'{key}.json.tmp'); shutil.copyfile(d / f'out_{tag}.png', CK / f'{key}.png')
        os.replace(CK / f'{key}.json.tmp', CK / f'{key}.json')         # the json last: a save point is whole or absent
        bad = sum(not w['ok'] for w in log)
        print(f'{j.name}: {len(log)} windows, {bad} fell back {[w["why"] for w in log if not w["ok"]]}  {time.time() - t0:.0f}s', flush=True)
    if model is not None and model.sam is not None:
        print('sam3', model.sam.stats, flush=True)


COMMANDS = {'sd_inpaint_helper': main_sd_inpaint_helper, 'train_fill_lora': main_train_fill_lora, 'fill_model': main_fill_model}


def main():
    """python -m dulleobang_ai.fill_gen COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
