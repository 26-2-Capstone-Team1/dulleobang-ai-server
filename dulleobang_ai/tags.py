"""Stage 5, furniture: object words of a capture from RAM++ (Recognize Anything Plus) over photos spread through it.

    python -m dulleobang_ai.tags ram_tags --capture C --out TAGS.json
"""
import argparse
import json
import os
import sys

from PIL import Image
from ram import inference_ram, get_transform
from ram.models import ram_plus
import numpy as np
import torch

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


def main_ram_tags():
    ap = argparse.ArgumentParser(); ap.add_argument('--capture', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=60); ap.add_argument('--crops', type=int, default=0, help='1: each photo\'s four quadrants and centre tagged too (small things: a CCTV, a purifier)'); ap.add_argument('--min-frac', type=float, default=0.03)
    ap.add_argument('--weights', default=ART + '/models/ram/ram_plus_swin_large_14m.pth'); a = ap.parse_args()
    B = f'{ART}/scenes/{a.capture}_960_rgbd/capture/rgb/'; files = sorted(os.listdir(B))
    pick = [files[int(i)] for i in np.linspace(0, len(files) - 1, a.n)]
    tf = get_transform(image_size=384); model = ram_plus(pretrained=a.weights, image_size=384, vit='swin_l').eval().cuda()
    cnt = {}
    for fn in pick:
        full = Image.open(B + fn).convert('RGB').rotate(-90, expand=True)   # the sensor is landscape: upright first
        views = [full]
        if a.crops:
            W, H = full.size
            views += [full.crop((x, y, x + W // 2, y + H // 2)) for x in (0, W // 2) for y in (0, H // 2)] + [full.crop((W // 4, H // 4, 3 * W // 4, 3 * H // 4))]
        got = set()
        for im in views:
            with torch.no_grad(): tags = inference_ram(tf(im).unsqueeze(0).cuda(), model)[0]
            got |= {x.strip() for x in tags.split('|') if x.strip()}
        for t in got: cnt[t] = cnt.get(t, 0) + 1
    res = {t: round(c / len(pick), 3) for t, c in sorted(cnt.items(), key=lambda x: -x[1]) if c / len(pick) >= a.min_frac}
    json.dump(res, open(a.out, 'w'), indent=1); print(len(pick), 'photos,', len(res), 'tags kept'); print(', '.join(f'{t} {v:.2f}' for t, v in res.items()))


COMMANDS = {'ram_tags': main_ram_tags}


def main():
    """python -m dulleobang_ai.tags COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
