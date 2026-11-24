"""SAM 3 masks of the piece in the chosen photos (run in the SAM 3 environment as a child of the pipeline).

    python -m dulleobang_ai.furniture.masks masks_sam3 --request REQUEST.json
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import shutil
import sys
import time

from PIL import Image
import numpy as np

from . import core as geometry


HERE = Path(__file__).resolve().parent
MODEL = 'facebook/sam3'
THRESHOLD = 0.4
MASK_SCALE = 0.5           # candidates are stored at half the photo's size
MASK_FRAMES = 120          # at most this many frames, one per 360/120 = 3 degree azimuth bin
LONGEST = 1920             # upright copies are at most this long; the app's photos are 1920 x 1440
MARGIN, NEAREST, FARTHEST = 0.05, 0.4, 4.0   # X_g inside the photo with a 5 % margin, 0.4-4 m away
UPRIGHT = 'upright'        # scratch folder of the turned copies, removed after the run
CATEGORY_WORDS = {
    'BED': ('bed',), 'SOFA': ('sofa', 'couch'), 'DESK': ('desk', 'table'), 'TABLE': ('desk', 'table'),
    'CHAIR': ('chair', 'stool', 'armchair'), 'WARDROBE': ('wardrobe', 'cabinet', 'closet'),
    'SHELF': ('shelf', 'bookshelf', 'cabinet', 'drawers'), 'REFRIGERATOR': ('refrigerator',),
    'WASHING_MACHINE': ('washing machine',), 'AIR_CONDITIONER': ('air conditioner',), 'TV': ('television', 'monitor'),
    # room fixtures re-shot close up (not backend categories; used by the AI side for one-room objects)
    'SUITCASE': ('suitcase', 'luggage'), 'DRYING_RACK': ('clothes drying rack', 'ceiling drying rack', 'laundry rack')}
GENERIC_WORDS = ('chair', 'stool', 'table', 'desk', 'sofa', 'bed', 'cabinet', 'shelf', 'wardrobe', 'drawers', 'television',
                 'monitor', 'refrigerator', 'washing machine', 'air conditioner', 'furniture')
CLUTTER_WORDS = ('person', 'laptop', 'bag', 'backpack', 'bottle', 'cup', 'shoe', 'clothes', 'paper', 'book', 'cable')
CONTENTS = {'SHELF': ('book', 'paper', 'clothes'), 'WARDROBE': ('book', 'paper', 'clothes')}
def _category(category):
    return str(category).strip().upper() if category else None
def item_words(category=None) -> list[str]:
    """The furniture words SAM 3 is asked for: the category's, or the generic list."""
    return list(CATEGORY_WORDS.get(_category(category), GENERIC_WORDS))
def clutter_words(category=None) -> list[str]:
    """People and loose things, minus what a shelf or a wardrobe holds."""
    leave_out = CONTENTS.get(_category(category), ())
    return [word for word in CLUTTER_WORDS if word not in leave_out]
def sees(frame, point, margin=MARGIN, nearest=NEAREST, farthest=FARTHEST) -> bool:
    """Whether `point` (world) projects into the frame's photo with `margin` (a share of the size) kept free at each
    border, between `nearest` and `farthest` metres along the optical axis."""
    uv, z = geometry.project(np.asarray(point, float), frame.T, frame.K)
    return bool(geometry.in_image(uv, z, frame.width, frame.height, margin=margin, near=nearest)[0] and z[0] <= farthest)
def item_point(located) -> np.ndarray:
    """Where the item is for S4 and S5: the LiDAR gaze point X_g, or the optical-axis point X when X_g is missing."""
    for point in (located.X_g, located.X):
        if point is not None and np.all(np.isfinite(np.asarray(point, float))):
            return np.asarray(point, float).reshape(3)
    raise ValueError('located has neither X_g nor X')
def choose_frames(capture, located, frames=None, limit=MASK_FRAMES) -> list:
    """The frames S4 segments: the usable frames (or `frames`) in which the located item X_g projects
    inside with a 5 % margin, 0.4-4 m away. With more than `limit`, one per azimuth bin of 360/limit degrees about
    X_g (3 degrees for 120): the lowest blurPx, then the longer trackingNormalForS, then the earlier. In ts order."""
    point = item_point(located)
    pool = capture.usable() if frames is None else list(frames)
    seeing = [frame for frame in pool if sees(frame, point)]
    if len(seeing) > limit:
        width = 360.0 / limit
        best = {}
        for frame in seeing:
            yaw = float(geometry.view_yaw_deg(frame.centre, point))
            key = int(((yaw + 180.0) % 360.0) // width)
            rank = (frame.blur_px if frame.blur_px is not None else np.inf, -(frame.tracking_normal_s or 0.0), frame.ts)
            if key not in best or rank < best[key][0]:
                best[key] = (rank, frame)
        seeing = [frame for _, frame in best.values()][:limit]
    return sorted(seeing, key=lambda frame: frame.ts)
def write_request(out_dir, frames, category=None, model=MODEL, threshold=THRESHOLD, mask_scale=MASK_SCALE) -> dict:
    """WORK/masks/request.json for `frames` (capture_io.Frame list); returns its content. Clears what an earlier run
    left in out_dir (candidates, done.json, upright copies), so a retry never reads stale masks."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clear_outputs(out)
    request = dict(model=model, threshold=float(threshold), mask_scale=float(mask_scale), category=_category(category),
                   item_words=item_words(category), clutter_words=clutter_words(category),
                   frames=[dict(frameId=int(frame.frame_id), image=str(Path(frame.image).resolve()), turns=int(frame.turns),
                                width=int(frame.width), height=int(frame.height)) for frame in frames])
    _write_json(out / 'request.json', request)
    return request
def read_request(path) -> dict:
    """request.json, checked: the keys this script needs, and each frame row's."""
    request = json.loads(Path(path).read_text(encoding='utf-8'))
    for key in ('model', 'threshold', 'item_words', 'clutter_words', 'frames'):
        if key not in request:
            raise ValueError(f'{path}: request without {key!r}')
    for row in request['frames']:
        missing = [key for key in ('frameId', 'image', 'turns', 'width', 'height') if key not in row]
        if missing:
            raise ValueError(f'{path}: frame row {row} without {missing}')
    return request
def mask_size(width, height, scale=MASK_SCALE) -> tuple[int, int]:
    """(w, h) of the candidate masks of a width x height photo."""
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))
def shrink(mask, size) -> np.ndarray:
    """A bool mask resampled to size (w, h) of the same camera: a pixel is set when the mask covers at least half of
    its area (PIL's BOX filter keeps the half-pixel rule of geometry.scaled)."""
    mask = np.asarray(mask, bool)
    width, height = size
    if mask.shape == (height, width):
        return mask.copy()
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize((int(width), int(height)), Image.BOX)
    return np.asarray(resized) >= 128
def candidates_path(folder, frame_id) -> Path:
    return Path(folder) / f'{int(frame_id)}.npz'
def save_candidates(path, masks, words, scores, kinds, size):
    """One frame's candidates as stores them, written beside and moved into place (a reader never sees
    half a file). `size` (w, h) sets the shape of an empty stack."""
    width, height = size
    stack = np.zeros((len(masks), height, width), np.uint8)
    for number, mask in enumerate(masks):
        stack[number] = np.asarray(mask, bool)
    path = Path(path)
    part = path.with_name(path.name + '.part')
    with open(part, 'wb') as handle:
        np.savez_compressed(handle, masks=stack, words=np.array(list(words), dtype=str).reshape(-1),
                            scores=np.array(list(scores), np.float32).reshape(-1), kind=np.array(list(kinds), dtype=str).reshape(-1))
    os.replace(part, path)
def load_candidates(folder, frame_id):
    """(masks bool (n, h, w), words, scores, kinds) of one frame, or None when the frame has no file
    (<frameId>.npz, or <frameId:06d>.npz)."""
    for path in (candidates_path(folder, frame_id), Path(folder) / f'{int(frame_id):06d}.npz'):
        if path.is_file():
            with np.load(path) as held:
                masks = held['masks'] > 0
                return masks, [str(word) for word in held['words']], held['scores'].astype(float), [str(kind) for kind in held['kind']]
    return None
def clear_outputs(out):
    """Remove an earlier run's candidates, done.json and upright copies (request.json stays)."""
    out = Path(out)
    for stale in list(out.glob('*.npz')) + list(out.glob('*.npz.part')):
        stale.unlink()
    for name in ('done.json', 'done.json.part'):
        if (out / name).exists():
            (out / name).unlink()
    if (out / UPRIGHT).is_dir():
        shutil.rmtree(out / UPRIGHT)
def _write_json(path, data):
    path = Path(path)
    part = path.with_name(path.name + '.part')
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding='utf-8')
    os.replace(part, path)
def _done(out, request, written, started, peak_gib, model, source, skipped):
    done = dict(frames=len(written), frame_ids=written, seconds=round(time.perf_counter() - started, 3), peak_gib=peak_gib,
                model=model, source=source, threshold=float(request['threshold']), mask_scale=float(request.get('mask_scale', MASK_SCALE)),
                item_words=list(request['item_words']), clutter_words=list(request['clutter_words']),
                skipped={str(key): why for key, why in skipped.items()})
    _write_json(Path(out) / 'done.json', done)
    return done
def _numbered_pngs(folder):
    """{frameId: path} of the PNGs in folder whose stem is all digits (000005.png and 5.png both name frame 5)."""
    found = {}
    for path in sorted(Path(folder).iterdir()):
        if path.is_file() and path.suffix.lower() == '.png' and path.stem.isdigit():
            found.setdefault(int(path.stem), path)
    return found
def _read_mask_png(path):
    """A mask PNG as bool: alpha > 0 when it has alpha (the fork's RGBA convention), else grey > 127."""
    with Image.open(path) as image:
        if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
            return np.asarray(image.convert('RGBA'))[..., 3] > 0
        return np.asarray(image.convert('L')) > 127
def from_pngs(request, out_dir, folder) -> dict:
    """The CPU path (MASKS_FROM, FAKE_GPU): each frame's PNG mask as its one 'item' candidate; done.json's content."""
    started = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clear_outputs(out)
    scale = float(request.get('mask_scale', MASK_SCALE))
    pngs = _numbered_pngs(folder)
    written, skipped = [], {}
    for row in request['frames']:
        frame_id, width, height = int(row['frameId']), int(row['width']), int(row['height'])
        size = mask_size(width, height, scale)
        masks = []
        if frame_id not in pngs:
            skipped[frame_id] = 'no mask PNG'
        else:
            mask = _read_mask_png(pngs[frame_id])
            aspect, wanted = mask.shape[1] / mask.shape[0], width / height
            if abs(aspect - wanted) > 0.02 * wanted:      # a mask of the upright photo, or of another photo
                skipped[frame_id] = f'mask is {mask.shape[1]}x{mask.shape[0]}, not the sensor-oriented aspect of {width}x{height}'
            else:
                small = shrink(mask, size)
                if small.any():
                    masks.append(small)
                else:
                    skipped[frame_id] = 'mask is empty'
        save_candidates(candidates_path(out, frame_id), masks, ['item'] * len(masks), [1.0] * len(masks), ['item'] * len(masks), size)
        written.append(frame_id)
    return _done(out, request, written, started, None, None, 'pngs', skipped)
def load_detector():
    """segment.detections_image (imports torch and transformers only when called)."""
    from ..segment import detections_image
    return detections_image
def _upright(row, folder):
    """(path, None) of the photo as the detector reads it: the stored file when it needs no turn and no shrinking,
    else an upright PNG copy in `folder`; (None, why) when the photo cannot be used."""
    try:
        with Image.open(row['image']) as image:
            size = image.size
            rgb = np.asarray(image.convert('RGB')) if (row['turns'] % 4 or max(size) > LONGEST or Path(row['image']).suffix.lower()
                                                       not in ('.jpg', '.jpeg', '.png')) else None
    except Exception as error:                          # noqa: BLE001 - a frame without a readable photo gets no masks
        return None, f'photo unreadable ({type(error).__name__}: {error})'
    if size != (int(row['width']), int(row['height'])):
        return None, f'photo is {size[0]}x{size[1]}, the request says {row["width"]}x{row["height"]}'
    if rgb is None:
        return Path(row['image']), None
    upright = Image.fromarray(geometry.turn_image(rgb, int(row['turns'])))
    factor = LONGEST / max(upright.size)
    if factor < 1:
        upright = upright.resize((max(1, round(upright.size[0] * factor)), max(1, round(upright.size[1] * factor))), Image.BILINEAR)
    path = folder / f'{int(row["frameId"]):06d}.png'
    upright.save(path, compress_level=1)              # lossless: the detector sees the stored pixels, only turned
    return path, None
def run_sam3(request, out_dir, detector=None) -> dict:
    """The GPU path: SAM 3 on the upright photos, every candidate turned back to the sensor orientation at half size;
    done.json's content. `detector` stands in for detections_image in tests: (args, words, paths) -> yields
    (index into paths, [(track, word, score, bool mask of that upright photo)])."""
    started = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clear_outputs(out)
    folder = out / UPRIGHT
    folder.mkdir()
    scale = float(request.get('mask_scale', MASK_SCALE))
    items = list(dict.fromkeys(request['item_words']))
    words = items + [word for word in dict.fromkeys(request['clutter_words']) if word not in items]
    with ThreadPoolExecutor(max_workers=4) as pool:
        prepared = list(pool.map(lambda row: _upright(row, folder), request['frames']))
    rows, paths, skipped = [], [], {}
    for row, (path, why) in zip(request['frames'], prepared):
        if path is None:
            skipped[int(row['frameId'])] = why
            continue
        rows.append(row)
        paths.append(path)

    real = detector is None
    if real:
        # offline before transformers is imported: the weights must already be in HF_HOME
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        import torch
        detector = load_detector()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    args = argparse.Namespace(model=request['model'], det_thresh=float(request['threshold']))
    written = []
    for index, found in (detector(args, words, paths) if paths else ()):
        row = rows[index]
        size = mask_size(int(row['width']), int(row['height']), scale)
        masks, kept_words, scores, kinds = [], [], [], []
        for _, word, score, mask in found:
            small = shrink(geometry.unturn_image(np.asarray(mask, bool), int(row['turns'])), size)
            if not small.any():
                continue
            masks.append(small)
            kept_words.append(str(word))
            scores.append(float(score))
            kinds.append('item' if word in items else 'clutter')
        save_candidates(candidates_path(out, row['frameId']), masks, kept_words, scores, kinds, size)
        written.append(int(row['frameId']))
        if len(written) % 20 == 0:
            print(f'  {len(written)}/{len(rows)} photos, {time.perf_counter() - started:.0f} s', flush=True)
    for row in rows:                                    # the detector yields every photo; a gap would be its bug
        if int(row['frameId']) not in written:
            skipped[int(row['frameId'])] = 'the detector returned nothing for this photo'
            save_candidates(candidates_path(out, row['frameId']), [], [], [], [], mask_size(int(row['width']), int(row['height']), scale))
            written.append(int(row['frameId']))
    peak = None
    if real:
        import torch
        peak = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if torch.cuda.is_available() else 0.0
    shutil.rmtree(folder, ignore_errors=True)
    return _done(out, request, sorted(written), started, peak, request['model'], 'sam3', skipped)
def main_masks_sam3():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--request', type=Path, required=True, help='WORK/masks/request.json (write_request)')
    parser.add_argument('--out', type=Path, help="where the candidates go (default: the request's folder)")
    parser.add_argument('--from-pngs', type=Path, help='CPU path: masks DIR/<frameId:06d>.png in the sensor orientation (MASKS_FROM)')
    args = parser.parse_args()
    sys.dont_write_bytecode = True                      # never leave .pyc files in a checkout
    request = read_request(args.request)
    out = args.out or args.request.parent
    if args.from_pngs:
        if not args.from_pngs.is_dir():
            parser.error(f'{args.from_pngs} is not a folder')
        done = from_pngs(request, out, args.from_pngs)
    else:
        done = run_sam3(request, out)
    print(f"{done['frames']} frames -> {out} in {done['seconds']:.0f} s ({done['source']}"
          + (f", peak {done['peak_gib']} GiB" if done['peak_gib'] is not None else '') + f"); {len(done['skipped'])} without masks")


COMMANDS = {'masks_sam3': main_masks_sam3}


def main():
    """python -m dulleobang_ai.furniture.masks COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
