"""Stage 6, fill: the fill model (SDXL inpainting + ControlNet-Union + our LoRA trained on ARKitScenes) and its
training.

    python -m dulleobang_ai.fill_gen fill_model JOBS --lora LORA
    python -m dulleobang_ai.fill_gen train_fill_lora [args]
"""
from pathlib import Path
import argparse
import json
import math
import sys
import time

from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .util import control_image, hole_mask


BASE = 'diffusers/stable-diffusion-xl-1.0-inpainting-0.1'
CNET = 'xinsir/controlnet-union-sdxl-1.0'
VAE = 'madebyollin/sdxl-vae-fp16-fix'
CANNY = 3                                                      # ControlNet-Union's canny / lineart control type
PROMPTS = {'floor': 'floor of an empty room, photo', 'wall': 'wall of an empty room, photo',
           'ceiling': 'ceiling of an empty room, photo', 'surface': 'surface of an empty room, photo'}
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


COMMANDS = {'train_fill_lora': main_train_fill_lora}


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
