"""SAM 3 segmentation used across the pipeline: furniture and clutter masks per photo, glass, occluders for the bake,
the automatic object list (tags -> SAM 3 -> 3D instances), wall fixtures (Grounding DINO + SAM 3) and thin linear
objects measured in the photos.

    python -m dulleobang_ai.segment COMMAND [args]
"""
from pathlib import Path
import argparse
import collections
import json
import os
import shutil
import sys
import time

from PIL import Image
from transformers import Sam3Model, Sam3Processor, AutoModelForZeroShotObjectDetection, AutoProcessor, Sam3TrackerModel, Sam3TrackerProcessor
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .scene import CLUTTER, FLAT_TOP, OPENGL, Capture, back_project
from .util import write_glb_multi

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


def main_occluder_masks_all():
    ap = argparse.ArgumentParser(); ap.add_argument('--capture', required=True); ap.add_argument('--words', default='chair,desk,table,person')
    ap.add_argument('--out', default='occluders_union'); ap.add_argument('--thresh', type=float, default=0.45); a = ap.parse_args()
    B = f'{ART}/scenes/{a.capture}_960_rgbd/capture/'; M = f'{ART}/scenes/{a.capture}_mesh/ws_scene/masks_sam3/'
    n = len([f for f in os.listdir(B + 'rgb') if f.endswith('.png')]); O = M + a.out + '/'; os.makedirs(O, exist_ok=True)
    model = Sam3Model.from_pretrained('facebook/sam3').to('cuda', dtype=torch.bfloat16).eval(); proc = Sam3Processor.from_pretrained('facebook/sam3')
    made = 0
    for k in range(n):
        sam = cv2.imread(M + f'occluders/{k:04d}.png', 0)
        if sam is None:                                                      # not in the scene's pass: run SAM 3 here
            im = Image.open(B + f'rgb/{k:06d}.png').convert('RGB'); m = np.zeros((im.size[1], im.size[0]), bool)
            for w in a.words.split(','):
                inp = proc(images=im, text=w, return_tensors='pt').to('cuda')
                inp = {q: (x.to(torch.bfloat16) if torch.is_tensor(x) and x.is_floating_point() else x) for q, x in inp.items()}
                with torch.no_grad(): out = model(**inp)
                r = proc.post_process_instance_segmentation(out, threshold=a.thresh, mask_threshold=0.5, target_sizes=[im.size[::-1]])[0]
                for mm in r['masks']: m |= mm.cpu().numpy() > 0
            sam = cv2.dilate(m.astype(np.uint8) * 255, np.ones((41, 41), np.uint8)); made += 1
        sam = cv2.resize(sam, (960, 720), interpolation=cv2.INTER_NEAREST)
        box = cv2.imread(M + f'occluders_boxes/{k:04d}.png', 0)
        u = np.maximum(sam, cv2.resize(box, (960, 720), interpolation=cv2.INTER_NEAREST) if box is not None else 0)
        cv2.imwrite(O + f'{k:04d}.png', u)
        if k % 500 == 0: print(f'  {k}/{n}, {made} new SAM 3 masks', flush=True)
    print(f'{n} union masks ({made} photos segmented here) -> {O}')


class Sam3Runtime:
    def __init__(self, model='facebook/sam3', device='cuda', keep_images=8):
        self.dev = device
        self.model = Sam3Model.from_pretrained(model).to(device, dtype=torch.bfloat16).eval()
        self.proc = Sam3Processor.from_pretrained(model)
        self.vis = collections.OrderedDict(); self.keep = keep_images; self.txt = {}
        self.stats = dict(encoder=0, text=0, decoder=0)

    def _vision(self, image, key):
        if key is not None and key in self.vis:
            self.vis.move_to_end(key); return self.vis[key]
        inp = self.proc(images=image, return_tensors='pt')
        pv = inp['pixel_values'].to(self.dev, dtype=torch.bfloat16)
        with torch.no_grad(): ve = self.model.get_vision_features(pixel_values=pv)
        self.stats['encoder'] += 1
        item = (ve, inp.get('original_sizes', None))
        if key is not None:
            self.vis[key] = item
            while len(self.vis) > self.keep: self.vis.popitem(last=False)
        return item

    def _text(self, word):
        if word not in self.txt:
            ti = self.proc(text=word, return_tensors='pt').to(self.dev)
            with torch.no_grad(): te = self.model.get_text_features(input_ids=ti['input_ids'], attention_mask=ti['attention_mask'], return_dict=True)
            self.txt[word] = (te, ti['attention_mask'])                    # the output object: the model reads .pooler_output
            self.stats['text'] += 1
        return self.txt[word]

    def _text_batch(self, words):
        """the words' text features, padded to one length so they stack (cached per word)"""
        need = [w for w in words if ('pad', w) not in self.txt]
        if need:
            ti = self.proc(text=need, return_tensors='pt', padding='max_length', max_length=32, truncation=True).to(self.dev)
            with torch.no_grad():
                te = self.model.get_text_features(input_ids=ti['input_ids'], attention_mask=ti['attention_mask'], return_dict=True)
            for j, w in enumerate(need):
                self.txt[('pad', w)] = (te.pooler_output[j], ti['attention_mask'][j])
            self.stats['text'] += len(need)
        return torch.stack([self.txt[('pad', w)][0] for w in words]), torch.stack([self.txt[('pad', w)][1] for w in words])

    def segment_many(self, image, words, key=None, threshold=0.4, mask_threshold=0.5, batch=16):
        """as segment(), the words decoded `batch` at a time on one copy of the image features (one decoder call per batch)"""
        from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput
        ve, _ = self._vision(image, key)
        H, W = (image.size[1], image.size[0]) if not isinstance(image, np.ndarray) else image.shape[:2]
        rep = lambda x, n: None if x is None else (tuple(t.expand(n, *t.shape[1:]) for t in x) if isinstance(x, (tuple, list)) else x.expand(n, *x.shape[1:]))
        out = {}
        for i in range(0, len(words), batch):
            ws = words[i:i + batch]
            n = len(ws)
            vb = Sam3VisionEncoderOutput(last_hidden_state=rep(ve.last_hidden_state, n), fpn_hidden_states=rep(ve.fpn_hidden_states, n),
                                         fpn_position_encoding=rep(ve.fpn_position_encoding, n))
            pe, am = self._text_batch(ws)
            te = type('T', (), {})(); te.pooler_output = pe                # what the model reads off text_embeds
            with torch.no_grad():
                o = self.model(vision_embeds=vb, text_embeds=te, attention_mask=am)
            self.stats['decoder'] += 1
            rs = self.proc.post_process_instance_segmentation(o, threshold=threshold, mask_threshold=mask_threshold, target_sizes=[(H, W)] * n)
            for w, r in zip(ws, rs):
                out[w] = [(m.cpu().numpy() > 0, float(s)) for m, s in zip(r['masks'], r['scores'])]
        return out

    def segment(self, image, words, key=None, threshold=0.4, mask_threshold=0.5):
        """image: PIL or HxWx3 uint8 -> {word: [(mask HxW bool, score)]}"""
        ve, _ = self._vision(image, key); H, W = (image.size[1], image.size[0]) if hasattr(image, 'size') and not isinstance(image, np.ndarray) else image.shape[:2]
        out = {}
        for w in words:
            te, am = self._text(w)
            with torch.no_grad(): o = self.model(vision_embeds=ve, text_embeds=te, attention_mask=am)
            self.stats['decoder'] += 1
            r = self.proc.post_process_instance_segmentation(o, threshold=threshold, mask_threshold=mask_threshold, target_sizes=[(H, W)])[0]
            out[w] = [(m.cpu().numpy() > 0, float(s)) for m, s in zip(r['masks'], r['scores'])]
        return out


def box_pose(t):
    a = np.radians(t.get('yaw_deg', 0.0))
    R = np.array([[np.cos(a), 0, -np.sin(a)], [np.sin(a), 0, np.cos(a)], [0, 1, 0]])   # columns: width, up, depth (as RoomPlan's)
    P = np.eye(4); P[:3, :3] = R; P[:3, 3] = t['centre']
    return P
def main_item_masks():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', type=Path, required=True); ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--targets', type=Path, required=True); ap.add_argument('--per-piece', type=int, default=48)
    ap.add_argument('--model', default='facebook/sam3')
    a = ap.parse_args()
    tj = a.scene / 'transforms.json'; T = json.loads(tj.read_text()); turns = T.get('upright_turns', 0)
    c2w = np.load(a.bundle / 'device_poses.npy'); K = np.load(a.bundle / 'intrinsics.npy')
    ba = a.bundle.parent / 'refine' / 'refined_drop.npz'                 # the bundle-adjusted poses where there are some (a merged
    if ba.exists():                                                      # capture's second session moved up to 16 cm)
        z_ = np.load(ba); c2w = z_['c2w']; K = z_['K']
    rows = json.loads((a.bundle / 'frames.json').read_text())
    targets = json.loads(a.targets.read_text())
    from transformers import Sam3Model, Sam3Processor
    model = Sam3Model.from_pretrained(a.model).to('cuda', dtype=torch.bfloat16).eval(); proc = Sam3Processor.from_pretrained(a.model)
    ys, xs = np.mgrid[0:192, 0:256]
    for t in targets:
        P = box_pose(t); half = np.array(t['size']) / 2
        inst = dict(pass_index=t['pass_index'], file_identifier=t['name'], category=t.get('category', 'item'), roomplan_id=t['name'],
                    obj_pose_world=P.tolist(), gt_scales=list(t['size']), center_world=list(t['centre']), views=0, top=float(half[1]),                  # the top's offset above the box centre, as every reader takes it
                    fitted_top_offset=0.0, aabb_world=[(np.array(t['centre']) - half.max()).tolist(), (np.array(t['centre']) + half.max()).tolist()])
        old = next((i for i in T['instances'] if i['pass_index'] == t['pass_index']), None)
        if old is None:
            T['instances'].append(inst)
        else:
            old.update({k: inst[k] for k in ('obj_pose_world', 'gt_scales', 'center_world', 'aabb_world', 'top')})
        for drop in t.get('absorbs', []):                            # a second RoomPlan box of the same thing
            T['instances'] = [i for i in T['instances'] if i['pass_index'] != drop]
        # photos that look at it from 0.5-4.5 m, spread by the direction they look from
        cand = []
        for k in range(len(c2w)):
            q = np.linalg.inv(c2w[k]) @ np.r_[t['centre'], 1]
            if not 0.5 < q[2] < 4.5: continue
            u = K[k][0, 0] * q[0] / q[2] + K[k][0, 2]; v = K[k][1, 1] * q[1] / q[2] + K[k][1, 2]
            if 80 < u < 880 and 60 < v < 660:
                d = c2w[k][:3, 3] - t['centre']
                el = int(np.degrees(np.arctan2(d[2], np.linalg.norm(d[:2]))) // 15)       # how high the camera looks from, too
                cand.append(((int(np.degrees(np.arctan2(d[1], d[0])) // 10), el), q[2], k))
        by = {}
        for b, dist, k in sorted(cand, key=lambda x: x[1]):
            by.setdefault(b, []).append(k)
        picks = []
        while len(picks) < a.per_piece and any(by.values()):
            for b in sorted(by):
                if by[b] and len(picks) < a.per_piece: picks.append(by[b].pop(0))
        mdir = a.scene / 'masks' / f"obj{t['pass_index']:02d}"
        if mdir.exists():
            shutil.move(str(mdir), str(mdir) + '_old') if not Path(str(mdir) + '_old').exists() else shutil.rmtree(mdir)
        mdir.mkdir(parents=True, exist_ok=True)
        kept = 0
        for k in picks:
            im = Image.open(a.bundle / rows[k]['rgb']).convert('RGB')
            masks = []                                                               # (mask, from an "also" word)
            for w_ in [t['word']] + list(t.get('also', [])):
                inp = proc(images=im, text=w_, return_tensors='pt').to('cuda')
                inp = {n: (x.to(torch.bfloat16) if torch.is_tensor(x) and x.is_floating_point() else x) for n, x in inp.items()}
                with torch.no_grad():
                    out = model(**inp)
                res = proc.post_process_instance_segmentation(out, threshold=0.35, mask_threshold=0.5, target_sizes=[im.size[::-1]])[0]
                masks += [(m_, w_ != t['word']) for m_ in res['masks']]
            extra = None
            depth = np.asarray(Image.open(a.bundle / rows[k]['depth'])).astype(np.float32) / 1000
            sx = depth.shape[1] / im.size[0]; Kk = K[k] * sx
            best = None
            qc = np.linalg.inv(c2w[k]) @ np.r_[t['centre'], 1]; sxi = im.size[0] / 960.0
            cen_px = (int((K[k][0, 0] * qc[0] / qc[2] + K[k][0, 2]) * sxi), int((K[k][1, 1] * qc[1] / qc[2] + K[k][1, 2]) * sxi))
            for m, is_extra in masks:
                m = m.cpu().numpy().astype(np.uint8)
                if t.get('by_centre'):                                       # too small / thin for the LiDAR (a track light):
                    uc, vc = cen_px; r_ = int(t.get('by_centre_px', 12) * sxi)   # the tightest mask over the centre's projection
                    if 0 <= vc < m.shape[0] and 0 <= uc < m.shape[1] and m[max(vc - r_, 0):vc + r_ + 1, max(uc - r_, 0):uc + r_ + 1].any()\
                            and m.sum() < 0.05 * m.size and (best is None or m.sum() < best[1].sum()):
                        best = (1.0, m)
                    continue
                small = cv2.erode(cv2.resize(m, depth.shape[::-1], interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)) > 0
                sel = small & (depth > 0.2)
                if sel.sum() < 6: continue
                x = (xs[sel] - Kk[0, 2]) / Kk[0, 0] * depth[sel]; y = (ys[sel] - Kk[1, 2]) / Kk[1, 1] * depth[sel]
                W = np.c_[x, y, depth[sel]] @ c2w[k][:3, :3].T + c2w[k][:3, 3]
                local = (W - t['centre']) @ P[:3, :3]
                inside = (np.abs(local) <= half + 0.12).all(1).mean()
                if 'zmin' in t and np.median(W[:, 2]) < t['zmin']: continue          # the top chair of a stack: its LiDAR high up
                if 'hue' in t:                                                       # colour of the masked pixels (OpenCV hue 0-180)
                    hsv = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2HSV)[m > 0]
                    if not (t['hue'][0] <= np.median(hsv[:, 0]) <= t['hue'][1] and np.median(hsv[:, 1]) >= t.get('sat', 50)): continue
                if is_extra:                                                         # an "also" word (a whiteboard's stand): added to
                    if inside > 0.4: extra = m if extra is None else np.maximum(extra, m)   # what the main word found
                    continue
                if t.get('union') and inside > t.get('inside_min', 0.4):                                 # SAM 3 split it (a seat, a back): all its parts
                    best = (inside, m if best is None else np.maximum(best[1], m)); continue
                if inside > t.get('inside_min', 0.6) and (best is None or inside > best[0]): best = (inside, m)
            if best is None: continue
            if extra is not None: best = (best[0], np.maximum(best[1], extra))
            if 'zcut' in t:                                                          # pixels whose LiDAR lies under it go (the chair it is stacked on)
                zz = np.full(depth.shape, np.inf, np.float32); ok = depth > 0.2
                x = (xs[ok] - Kk[0, 2]) / Kk[0, 0] * depth[ok]; y = (ys[ok] - Kk[1, 2]) / Kk[1, 1] * depth[ok]
                zz[ok] = (np.c_[x, y, depth[ok]] @ c2w[k][:3, :3].T + c2w[k][:3, 3])[:, 2]
                low = cv2.resize((zz < t['zcut']).astype(np.uint8), best[1].shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
                best = (best[0], (best[1] > 0) & ~low)
                if best[1].sum() < 2000: continue
            up = np.ascontiguousarray(np.rot90(best[1].astype(np.uint8), -turns))
            up = cv2.resize(up, (T['w'], T['h']), interpolation=cv2.INTER_NEAREST) * 255
            Image.fromarray(up.astype(np.uint8)).save(mdir / f'{k:04d}.png'); kept += 1
        print(f"obj{t['pass_index']:02d} {t['name']} ({t['word']}): {len(cand)} photos look at it, {len(picks)} tried, {kept} masks kept", flush=True)
    shutil.copy(tj, str(tj) + '.before_item_masks') if not Path(str(tj) + '.before_item_masks').exists() else None
    tj.write_text(json.dumps(T))


SCENES = Path(ART + '/scenes')
STRUCTURE = {'wall', 'floor', 'ceiling', 'room', 'classroom', 'office', 'interior', 'building', 'hardwood', 'wood floor',
             'floor tile', 'tile', 'window', 'door', 'doorway', 'stair', 'step', 'corridor', 'hall', 'home', 'house',
             'apartment', 'bedroom', 'living room', 'kitchen', 'bathroom', 'lecture hall', 'auditorium', 'school',
             'white', 'black', 'gray', 'grey', 'brown', 'beige', 'blue', 'red', 'green', 'light', 'dark', 'empty', 'sit',
             'stand', 'hang', 'mount', 'lead to', 'open', 'person', 'man', 'woman', 'student', 'shadow', 'reflection',
             # surface markings and parts of other things: not objects of their own (the same list for every room)
             'mark', 'writing', 'crack', 'stain', 'tile flooring', 'wheel', 'door handle', 'handle', 'plug', 'wire', 'cable',
             'beam', 'pillar', 'pole', 'sign', 'text', 'logo', 'pattern', 'line', 'corner', 'edge', 'surface',
             # materials and openings: what a surface is made of / a hole in it, not a thing on it
             'marble', 'granite', 'stone', 'concrete', 'cement', 'wood', 'glass', 'glass door', 'sliding door', 'window frame', 'laundry', 'utensil'}
PROBE = ['security camera', 'air purifier', 'smoke detector', 'fire extinguisher', 'exit sign', 'wall clock', 'light switch',
         'power outlet', 'thermostat', 'trash can', 'radiator', 'speaker', 'air conditioner', 'ceiling light', 'track light',
         'lectern']
def main_object_list():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--tags', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--photos', type=int, default=300); ap.add_argument('--min-frac', type=float, default=0.02)
    ap.add_argument('--min-views', type=int, default=3); ap.add_argument('--floor', type=float, default=None)
    a = ap.parse_args()
    t0 = time.time()
    B = SCENES / f'{a.capture}_960_rgbd'
    z = np.load(B / 'refine' / 'refined_drop.npz') if (B / 'refine' / 'refined_drop.npz').exists() else None
    c2w = z['c2w'] if z is not None else np.load(B / 'capture' / 'device_poses.npy')
    K = z['K'] if z is not None else np.load(B / 'capture' / 'intrinsics.npy')
    rows = json.loads((B / 'capture' / 'frames.json').read_text())
    tags = json.loads(Path(a.tags).read_text())
    words = [w for w, f in tags.items() if f >= a.min_frac and w not in STRUCTURE
             and not any(x in w.split() for x in ('floor', 'flooring', 'wall', 'ceiling', 'room', 'floorboard'))]   # surfaces, not objects
    words += [w for w in PROBE if w not in words]
    print(f'{len(words)} words: {", ".join(words)}', flush=True)
    from .segment import Sam3Runtime
    rt = Sam3Runtime(keep_images=1)
    pick = np.linspace(0, len(c2w) - 1, a.photos).astype(int)
    dets = {w: [] for w in words}                                    # word -> [(photo, centroid, points, score)]
    cache = Path(a.out).with_suffix('.dets.npy')
    if cache.exists():
        cd = np.load(cache, allow_pickle=True).item()
        if isinstance(cd, dict) and cd.get('_pick') == [int(x) for x in pick]:   # per word: only new words are detected
            have = [w for w in words if w in cd]
            dets.update({w: cd[w] for w in have})
            seg_words = [w for w in words if w not in cd]
            print(f'detections from {cache}: {len(have)} words; new: {seg_words}', flush=True)
            if not seg_words:
                pick = []
    if 'seg_words' not in dir():
        seg_words = words
    for n_, k in enumerate(pick):
        if n_ % 20 == 0:
            print(f'photo {n_}/{len(pick)}  {rt.stats}  {time.time() - t0:.0f}s', flush=True)
        im = Image.open(B / 'capture' / rows[k]['rgb']).convert('RGB')
        depth = np.asarray(Image.open(B / 'capture' / rows[k]['depth'])).astype(np.float32) / 1000
        sx = depth.shape[1] / im.size[0]
        Kk = K[k] * sx
        Kk[2, 2] = 1
        res = rt.segment_many(im, seg_words, key=int(k), threshold=0.45)
        for w, ms in res.items():
            for m, sc in ms:
                if m.mean() > 0.33 or m.sum() < 40:                  # a wall, a floor, a whole scene: not an object
                    continue
                small = cv2.resize(m.astype(np.uint8), depth.shape[::-1], interpolation=cv2.INTER_NEAREST)
                small = cv2.erode(small, np.ones((3, 3), np.uint8)) > 0 if small.sum() > 30 else small > 0
                sel = small & (depth > 0.2)
                if sel.sum() < 3:
                    continue
                ys, xs = np.nonzero(sel)
                d = depth[sel]
                med = np.median(d)
                keep = np.abs(d - med) < max(0.15, 0.1 * med)        # the object, not the wall behind its edges
                P = np.c_[(xs[keep] - Kk[0, 2]) / Kk[0, 0] * d[keep], (ys[keep] - Kk[1, 2]) / Kk[1, 1] * d[keep], d[keep]]
                W = P @ c2w[k][:3, :3].T + c2w[k][:3, 3]
                if len(W) < 3 or not np.isfinite(W).all():
                    continue
                dets[w].append((int(k), np.median(W, 0), W[::max(1, len(W) // 200)], sc))
    if len(pick):
        np.save(cache, np.array(dict({**(cd if cache.exists() and isinstance(cd, dict) else {}), **dets}, _words=words, _pick=[int(x) for x in np.linspace(0, len(c2w) - 1, a.photos).astype(int)]), dtype=object), allow_pickle=True)
    print(f'SAM 3 over {len(pick)} photos: {rt.stats}  {time.time() - t0:.0f}s', flush=True)
    floor = a.floor if a.floor is not None else float(np.percentile(np.concatenate(
        [np.concatenate([d[2] for d in v]) for v in dets.values() if v] or [np.zeros((1, 3))])[:, 2], 1))
    objs = []
    from scipy.cluster.hierarchy import fcluster, linkage
    for w, ds in dets.items():
        if len(ds) < a.min_views:
            continue
        C = np.array([d[1] for d in ds])
        lab = fcluster(linkage(C, 'single'), 0.35, 'distance') if len(C) > 1 else np.ones(1, int)   # chains of masks 35 cm apart
        for c in set(lab):
            mem = [ds[i] for i in np.nonzero(lab == c)[0]]
            views = len({d[0] for d in mem})
            if views < a.min_views:
                continue
            P = np.concatenate([d[2] for d in mem])
            cen = np.median(P, 0)
            P = P[np.linalg.norm(P - cen, axis=1) < 3.0]
            xy = P[:, :2] - cen[:2]
            ev, evec = np.linalg.eigh(np.cov(xy.T)) if len(xy) > 3 else (np.ones(2), np.eye(2))
            yaw = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])))
            R = np.array([[np.cos(np.radians(yaw)), -np.sin(np.radians(yaw))], [np.sin(np.radians(yaw)), np.cos(np.radians(yaw))]])
            loc = xy @ R
            lo = np.r_[np.percentile(loc, 5, 0), np.percentile(P[:, 2], 5)]
            hi = np.r_[np.percentile(loc, 95, 0), np.percentile(P[:, 2], 95)]
            size = np.maximum(hi - lo, 0.03)
            mid = np.r_[cen[:2] + R @ ((lo[:2] + hi[:2]) / 2), (lo[2] + hi[2]) / 2]
            e = np.sort(size)[::-1]
            shape = 'linear' if e[0] > 5 * e[1] and e[1] < 0.15 else ('panel' if e[2] < 0.06 and e[1] > 0.25 else 'blob')
            objs.append(dict(word=w, centre=mid.round(3).tolist(), size=size.round(3).tolist(), yaw_deg=round(yaw, 1),
                             fixed=bool(lo[2] > floor + 0.4), shape=shape, views=views,
                             score=round(float(np.mean([d[3] for d in mem])), 3), source='detected'))
    # one thing found under two words (a "lectern" that is also a "podium"): the better-seen word keeps it
    objs.sort(key=lambda o: -o['views'])
    kept = []
    for o in objs:
        if any(np.linalg.norm(np.subtract(o['centre'], q['centre'])) < 0.5 * max(max(o['size']), max(q['size']), 0.2) for q in kept):
            continue
        kept.append(o)
    # RoomPlan's objects: an instance inside a RoomPlan box (grown 20 cm) is that object
    rp_path = Path(json.loads((B / 'scene.json').read_text())['source']) / 'roomplan.json' if (B / 'scene.json').exists() else None
    rp = []
    if rp_path and rp_path.exists():
        A = np.eye(4); A[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]          # ARKit y-up -> the room's z-up
        for i, o in enumerate(json.loads(rp_path.read_text()).get('objects', [])):
            M = A @ np.array(o['transform']).reshape(4, 4).T
            rp.append(dict(word=o.get('category', 'object'), centre=M[:3, 3].round(3).tolist(), size=np.array(o['dimensions'])[[0, 2, 1]].round(3).tolist(),
                           yaw_deg=round(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), 1), fixed=False, shape='blob', views=0,
                           source='roomplan', roomplan_index=i, inv=np.linalg.inv(M)))
    new = []
    for o in kept:
        inside = None
        for r in rp:
            q = r['inv'] @ np.r_[o['centre'], 1]
            if (np.abs(q[:3]) <= np.array(r['size'])[[0, 2, 1]] / 2 + 0.2).all():
                inside = r
                break
        if inside is not None:
            inside.setdefault('words', []).append(o['word'])
        else:
            new.append(o)
    for r in rp:
        r.pop('inv')
    allobj = rp + new
    for i, o in enumerate(new):
        o['name'] = f"{o['word'].replace(' ', '_')}_{i}"
    Path(a.out).write_text(json.dumps(allobj, indent=1))
    targets = [dict(pass_index=200 + i, word=o['word'], name=o['name'], category=('fixture' if o['fixed'] else 'item'), centre=o['centre'],
                    size=[o['size'][0], o['size'][2], o['size'][1]], yaw_deg=o['yaw_deg'], new=True,
                    **({'by_centre': True} if max(o['size']) < 0.25 else {})) for i, o in enumerate(new) if o['shape'] != 'linear']
    Path(a.out).with_name(Path(a.out).stem + '_targets.json').write_text(json.dumps(targets, indent=1))
    from collections import Counter
    print(f'{len(rp)} RoomPlan objects, {len(new)} more found: {dict(Counter((o["word"], "fixed" if o["fixed"] else "movable", o["shape"]) for o in new))}', flush=True)
    print(f'wrote {a.out}  {time.time() - t0:.0f}s')


SCENES = Path(ART + '/scenes')
VAGUE = {'electronic', 'appliance', 'home appliance', 'device', 'equipment', 'machine', 'fixture', 'object', 'tool',
         'electronic device', 'lighting', 'light', 'office supply', 'item', 'thing', 'box'}
SPECIFIC = ['air conditioner', 'projector', 'air purifier', 'speaker', 'security camera', 'smoke detector', 'wall clock',
            'television', 'monitor', 'router', 'thermostat', 'fire alarm', 'ceiling light', 'track light', 'fluorescent light',
            'light fixture', 'exit sign', 'fan', 'heater', 'printer', 'whiteboard', 'projection screen', 'vent']
def colour_name(rgb_pixels):
    hsv = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    h, s, v = np.median(hsv, 0)
    if v < 60:
        return 'black'
    if s < 40:
        return 'white' if v > 170 else 'grey'
    for lo, hi, n in ((0, 10, 'red'), (10, 25, 'orange'), (25, 35, 'yellow'), (35, 85, 'green'), (85, 130, 'blue'), (130, 160, 'purple'), (160, 181, 'red')):
        if lo <= h < hi:
            return n
    return ''
def main_specific_words():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--objects', required=True); ap.add_argument('--targets', required=True)
    ap.add_argument('--tags', required=True); ap.add_argument('--floor', type=float, required=True); ap.add_argument('--crops', type=int, default=6)
    a = ap.parse_args()
    B = SCENES / f'{a.capture}_960_rgbd'
    z = np.load(B / 'refine' / 'refined_drop.npz')
    c2w, K = z['c2w'], z['K']
    rows = json.loads((B / 'capture' / 'frames.json').read_text())
    tags = json.loads(Path(a.tags).read_text())
    cands = sorted(set(SPECIFIC) - VAGUE)                      # object words only (room tags such as 'kitchen floor' are scenes)
    objs = json.loads(Path(a.objects).read_text())
    tg = json.loads(Path(a.targets).read_text())
    by_name = {t['name']: t for t in tg}
    from .segment import Sam3Runtime
    rt = Sam3Runtime(keep_images=1)
    changed = 0
    for o in objs:
        if o.get('source') != 'detected':
            continue
        c = np.array(o['centre'])
        # the photos that see it closest and most head-on, the object in the middle of the crop
        cand = []
        for k in range(0, len(c2w), 3):
            q = np.linalg.inv(c2w[k]) @ np.r_[c, 1]
            if not 0.4 < q[2] < 6:
                continue
            u = K[k][0, 0] * q[0] / q[2] + K[k][0, 2]; v = K[k][1, 1] * q[1] / q[2] + K[k][1, 2]
            if 100 < u < 860 and 80 < v < 640:
                cand.append((q[2], k, u, v))
        cand.sort()
        crops = []
        for dist, k, u, v in cand[:a.crops]:
            im = np.asarray(Image.open(B / 'capture' / rows[k]['rgb']).convert('RGB'))
            r = int(np.clip(K[k][0, 0] * max(o['size']) / dist * 1.2, 48, 300))
            y0, x0 = int(max(0, v - r)), int(max(0, u - r))
            crops.append((im[y0:int(v + r), x0:int(u + r)], (int(v) - y0, int(u) - x0)))
        if not crops:
            continue
        word = o['word']
        if word in VAGUE:
            score = {w: 0.0 for w in cands}
            for im, (cy, cx) in crops:
                res = rt.segment_many(Image.fromarray(im), cands, threshold=0.3)
                for w, ms in res.items():
                    best = max([s for m, s in ms if m[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4].any()], default=0.0)
                    score[w] += best / len(crops)
            w_best = max(score, key=score.get)
            if score[w_best] > 0.35:
                word = w_best
        # colour and place: the prompt
        im, (cy, cx) = crops[0]
        res = rt.segment_many(Image.fromarray(im), [word], threshold=0.3)[word]
        m = next((m for m, s in res if m[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4].any()), None)
        col = colour_name(im[m]) if m is not None and m.sum() > 30 else ''
        top = c[2] + o['size'][2] / 2
        place = 'ceiling' if top > a.floor + 2.3 else ('floor' if c[2] - o['size'][2] / 2 < a.floor + 0.15 else 'wall')   # several ceiling levels
        prompt = ' '.join(x for x in (col, place if word not in ('ceiling light', 'smoke detector') else '', word) if x)
        if word != o['word']:
            changed += 1
        o['vague_word'] = o['word'] if word != o['word'] else None
        o['word'], o['prompt'] = word, prompt
        if o['name'] in by_name:
            by_name[o['name']]['word'] = prompt                # what SAM 3 is asked for the masks
            by_name[o['name']]['type'] = word
        print(f"{o['name']}: {o['vague_word'] or o['word']} -> \"{prompt}\"", flush=True)
    for p in (a.objects, a.targets):
        if not Path(p + '.before_specific').exists():
            shutil.copy(p, p + '.before_specific')
    Path(a.objects).write_text(json.dumps(objs, indent=1))
    Path(a.targets).write_text(json.dumps(tg, indent=1))
    print(f'{changed} vague words made specific; prompts for {sum(1 for o in objs if o.get("prompt"))} objects')


SCENES = Path(ART + '/scenes')
TEXT = ('power outlet. electrical outlet. wall socket. light switch. ceiling light. fluorescent light. ceiling lamp. '
        'light fixture. smoke detector. air vent. sprinkler. thermostat. intercom.')
def main_fixture_gdino():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--thresh', type=float, default=0.35)
    a = ap.parse_args()
    bundle = SCENES / f'{a.capture}_960_rgbd'
    source = Path(json.loads((bundle / 'scene.json').read_text())['source'])
    n = len(json.loads((bundle / 'capture/frames.json').read_text()))
    mid = 'IDEA-Research/grounding-dino-base'
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).cuda().eval()
    out, total = {}, 0
    for i in range(0, n, a.every):
        img = Image.open(source / 'frames' / f'{i:06d}.jpg').convert('RGB')
        inp = proc(images=img, text=TEXT, return_tensors='pt').to('cuda')
        with torch.no_grad():
            o = model(**inp)
        r = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=a.thresh, text_threshold=0.3, target_sizes=[img.size[::-1]])[0]
        labels = r.get('text_labels', r['labels'])
        dets = [dict(word=str(l), score=round(float(s), 3), box=[round(float(x), 1) for x in b]) for s, l, b in zip(r['scores'], labels, r['boxes'])
                if (b[2] - b[0]) * (b[3] - b[1]) < 0.1 * img.size[0] * img.size[1]]
        if dets:
            out[i] = dets
            total += len(dets)
        if i % 100 == 0:
            print(f'{i}/{n}: {total} boxes', flush=True)
    (bundle / 'fixtures').mkdir(exist_ok=True)
    (bundle / 'fixtures/gdino.json').write_text(json.dumps(out))
    print(f'wrote {total} boxes in {len(out)} photos -> {bundle / "fixtures/gdino.json"}')


SCENES = Path(ART + '/scenes')
def main_fixture_seg():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    a = ap.parse_args()
    bundle = SCENES / f'{a.capture}_960_rgbd'
    source = Path(json.loads((bundle / 'scene.json').read_text())['source'])
    boxes = json.loads((bundle / 'fixtures/gdino.json').read_text())
    proc = Sam3TrackerProcessor.from_pretrained('facebook/sam3')
    model = Sam3TrackerModel.from_pretrained('facebook/sam3').cuda().eval()
    masks, scores = [], []
    for key in sorted(boxes, key=int):
        img = Image.open(source / 'frames' / f'{int(key):06d}.jpg').convert('RGB')
        bx = [[d['box'] for d in boxes[key]]]
        inp = proc(images=img, input_boxes=bx, return_tensors='pt').to('cuda')
        with torch.no_grad():
            o = model(**inp, multimask_output=False)
        mk = proc.post_process_masks(o.pred_masks.cpu(), inp['original_sizes'])[0][:, 0].float()     # boxes x 1440 x 1920
        mk = F.interpolate(mk[None], size=(720, 960), mode='area')[0] > 0.5
        for j in range(len(boxes[key])):
            masks.append(np.packbits(mk[j].numpy()))
            scores.append(float(o.iou_scores[0, j].flatten()[0]))
    np.savez_compressed(bundle / 'fixtures/gdino_masks.npz', mask=np.array(masks), score=np.array(scores))
    print(f'{len(masks)} outlines, IoU score median {np.median(scores):.2f}')


def main_bar_lines():
    ap = argparse.ArgumentParser(); ap.add_argument('out_json'); ap.add_argument('out_glb'); ap.add_argument('--box', required=True)
    ap.add_argument('--words', default='towel bar,towel rail,shower bar,metal pipe'); ap.add_argument('--r', type=float, default=0.011)
    ap.add_argument('--capture', required=True); ap.add_argument('--max', type=int, default=3)
    ap.add_argument('--step', type=int, default=1, help='every n-th photo taken inside the box')
    ap.add_argument('--measured', type=int, default=0, help='1: each bar its own thickness (mask width x distance, median) and colour '
                    '(the masks\' median photo colour) instead of --r and chrome grey: rails, pipes, conduits')
    ap.add_argument('--min-views', type=int, default=4); a = ap.parse_args()
    B = f'{ART}/scenes/{a.capture}_960_rgbd/'; rows = json.load(open(B + 'capture/frames.json'))
    z = np.load(B + 'refine/refined_drop.npz'); c2w, K = z['c2w'], z['K']
    bx = [float(t) for t in a.box.split(',')]
    inb = lambda p: bx[0] < p[0] < bx[1] and bx[2] < p[1] < bx[3]
    frames = [i for i in range(len(rows)) if inb(c2w[i][:3, 3])][::a.step]
    print(f'{len(frames)} photos taken inside the box', flush=True)
    model = Sam3Model.from_pretrained('facebook/sam3').to('cuda', dtype=torch.bfloat16).eval(); proc = Sam3Processor.from_pretrained('facebook/sam3')
    planes = []                                                              # (normal, d, frame, endpoints rays)
    for i in frames:
        img = Image.open(B + 'capture/' + rows[i]['rgb']).convert('RGB'); W, H = img.size; s = W / 960.0
        fx, fy, cx, cy = K[i][0, 0] * s, K[i][1, 1] * s, (K[i][0, 2] + .5) * s - .5, (K[i][1, 2] + .5) * s - .5
        C = c2w[i][:3, 3]; Rw = c2w[i][:3, :3]
        for wd in a.words.split(','):
            with torch.inference_mode():
                inp = proc(images=img, text=wd, return_tensors='pt').to('cuda')
                o = model(**{k_: (v_.to(torch.bfloat16) if v_.dtype == torch.float32 else v_) for k_, v_ in inp.items()})
                res = proc.post_process_instance_segmentation(o, threshold=0.4, mask_threshold=0.5, target_sizes=[(H, W)])[0]
            for m in res['masks'].bool().cpu().numpy():
                ys, xs = np.nonzero(m)
                if len(xs) < 150:
                    continue
                P = np.stack([xs, ys], 1).astype(np.float64); mu = P.mean(0); U, S_, Vt = np.linalg.svd(P - mu, full_matrices=False)
                d0 = Vt[0]; proj = (P - mu) @ d0; L = np.percentile(proj, 98) - np.percentile(proj, 2)
                wdt = 4 * S_[1] / np.sqrt(len(P))
                if L < 80 * s or L / max(wdt, 1) < 6:
                    continue
                e = [mu + d0 * np.percentile(proj, 2), mu + d0 * np.percentile(proj, 98)]
                ray = lambda p: Rw @ np.array([(p[0] - cx) / fx, (p[1] - cy) / fy, 1.0])
                r1, r2 = ray(e[0]), ray(e[1]); n = np.cross(r1, r2); n /= np.linalg.norm(n)
                rgb = np.median(np.asarray(img)[ys, xs], 0) if a.measured else None
                planes.append((n, -n @ C, i, C, r1 / np.linalg.norm(r1), r2 / np.linalg.norm(r2), wd, wdt / fx, rgb))
    print(f'{len(planes)} bar observations', flush=True)
    rng = np.random.default_rng(0); segs = []; used = np.zeros(len(planes), bool)
    N = np.array([p[0] for p in planes]); D = np.array([p[1] for p in planes])
    for _ in range(a.max):
        best = (0, None)
        idx = np.flatnonzero(~used)
        if len(idx) < 3:
            break
        for _ in range(4000):
            i, j = rng.choice(idx, 2, replace=False)
            if planes[i][2] == planes[j][2] or abs(N[i] @ N[j]) > 0.97:
                continue
            dv = np.cross(N[i], N[j]); dv /= np.linalg.norm(dv)
            A_ = np.stack([N[i], N[j], dv]); p0 = np.linalg.solve(A_, [-D[i], -D[j], 0])
            if not (bx[0] < p0[0] < bx[1] and bx[2] < p0[1] < bx[3] and bx[4] < p0[2] < bx[5]) and abs(dv[2]) < 0.9:
                # a horizontal bar: its closest point to the box centre must be inside
                ctr = np.array([(bx[0] + bx[1]) / 2, (bx[2] + bx[3]) / 2, (bx[4] + bx[5]) / 2]); p0 = p0 + dv * ((ctr - p0) @ dv)
                if not (bx[0] < p0[0] < bx[1] and bx[2] < p0[1] < bx[3] and bx[4] < p0[2] < bx[5]):
                    continue
            if min(abs(dv[2]), np.hypot(dv[0], dv[1])) > 0.17:              # a bar is level or plumb
                continue
            q1, q2 = p0 - dv * 0.3, p0 + dv * 0.3
            inl = ~used & (np.abs(N @ q1 + D) < 0.015) & (np.abs(N @ q2 + D) < 0.015)
            nv = len(set(planes[k][2] for k in np.flatnonzero(inl)))
            if nv > best[0]:
                best = (nv, (p0, dv, inl))
        if best[0] < a.min_views:
            break
        p0, dv, inl = best[1]
        ii = np.flatnonzero(inl); An = N[ii]; Dn = D[ii]                    # refine: least squares line in the planes
        for _ in range(3):
            M = np.c_[An, np.zeros(len(ii))]; p0 = np.linalg.lstsq(np.vstack([An, dv[None]]), np.r_[-Dn, dv @ p0], rcond=None)[0]
            _, _, Vt = np.linalg.svd(An); dv = Vt[-1] if Vt[-1] @ dv > 0 else -Vt[-1]
        ts = []
        for k in ii:                                                       # the end rays' closest points on the line
            _, _, _, Cc, r1, r2, _, _, _ = planes[k]
            for r in (r1, r2):
                w0 = Cc - p0; b_ = r @ dv; den = 1 - b_ * b_
                if den > 1e-6:
                    ts.append(((w0 @ dv) - b_ * (w0 @ r)) / den)
        t0, t1 = np.percentile(ts, [3, 97])
        seg = dict(a=(p0 + dv * t0).round(4).tolist(), b=(p0 + dv * t1).round(4).tolist(), views=best[0], obs=int(len(ii)),
                   words=sorted(set(planes[k][6] for k in ii)))
        if a.measured:                                                     # thickness: the mask's width (radians) x the camera's
            dist = [np.linalg.norm(np.cross(planes[k][3] - p0, dv)) for k in ii]   # distance to the line; colour: the masks' median
            seg['r'] = round(float(np.clip(np.median([planes[k][7] * d_ for k, d_ in zip(ii, dist)]) / 2, 0.004, 0.2)), 4)
            seg['rgb'] = np.round(np.median([planes[k][8] for k in ii], 0)).astype(int).tolist()
        segs.append(seg); used |= inl
        print(f'bar: {np.round(seg["a"], 3)} -> {np.round(seg["b"], 3)}, {t1 - t0:.2f} m, {best[0]} photos, {len(ii)} masks {seg["words"]}', flush=True)
    json.dump(segs, open(a.out_json, 'w'), indent=1)
    V, F = [], []
    def tube(p, q, r, nseg=16):
        k0 = len(V); ax = q - p; L = np.linalg.norm(ax); ax /= L
        u = np.cross(ax, [0, 0, 1.0]); u = u if np.linalg.norm(u) > 1e-3 else np.cross(ax, [1.0, 0, 0]); u /= np.linalg.norm(u); w = np.cross(ax, u)
        for e in (p, q):
            for s_ in range(nseg):
                th = 2 * np.pi * s_ / nseg; V.append(e + r * (np.cos(th) * u + np.sin(th) * w))
        for s_ in range(nseg):
            a0, a1 = k0 + s_, k0 + (s_ + 1) % nseg; b0, b1 = a0 + nseg, a1 + nseg
            F.extend([[a0, b0, b1], [a0, b1, a1]])
        c0 = len(V); V.extend([p, q])
        for s_ in range(nseg):
            F.append([c0, k0 + (s_ + 1) % nseg, k0 + s_]); F.append([c0 + 1, k0 + nseg + s_, k0 + nseg + (s_ + 1) % nseg])
    parts = []
    for sg in segs:
        tube(np.array(sg['a']), np.array(sg['b']), sg.get('r', a.r))
        if a.measured:                                                     # one part per bar, in its own photographed colour
            im_ = np.zeros((8, 8, 3), np.uint8); im_[:] = sg['rgb'][::-1]; ok, buf = cv2.imencode('.jpg', im_, [cv2.IMWRITE_JPEG_QUALITY, 95])
            parts.append((np.array(V, np.float32), np.array(F, np.int64), np.full((len(V), 2), 0.5, np.float32), buf.tobytes())); V, F = [], []
    if parts:
        write_glb_multi(a.out_glb, parts, mime='image/jpeg'); print('->', a.out_glb)
    elif V:
        img = np.full((8, 8, 3), 205, np.uint8); img[:4] = 225
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write_glb_multi(a.out_glb, [(np.array(V, np.float32), np.array(F, np.int64), np.full((len(V), 2), 0.3, np.float32), buf.tobytes())], mime='image/jpeg')
        print('->', a.out_glb)


PHRASES = {'chair': ['chair'], 'table': ['table', 'desk'], 'television': ['television', 'monitor'], 'sofa': ['sofa'], 'bed': ['bed'],
           'storage': ['cabinet', 'shelf', 'wardrobe', 'drawers'], 'refrigerator': ['refrigerator'], 'stove': ['stove'],
           'oven': ['oven'], 'sink': ['sink'], 'toilet': ['toilet'], 'bathtub': ['bathtub'],
           'washerDryer': ['washing machine'], 'dishwasher': ['dishwasher'], 'fireplace': ['fireplace'], 'stairs': ['stairs'],
           'item': ['suitcase', 'box', 'basket', 'fan', 'lamp', 'air conditioner']}   # detect_items_sam3.py's things
PEOPLE = ['person']
LOOSE = ['laptop', 'bag', 'backpack', 'bottle', 'cup', 'shoe', 'clothes', 'paper', 'book', 'cable']   # people and these are clutter
LOOSE_BIG = ['clothes', 'bag', 'shoe', 'laptop']
def box_hull(instance, world_to_camera, k, shape):
    """Pixels covered by a furniture box in an (upright) photo (as in segment_furniture.py)."""
    pose, size = np.array(instance['obj_pose_world']), np.array(instance['gt_scales'])
    signs = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    local = ((signs * size) @ pose[:3, :3].T + pose[:3, 3]) @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    hull = np.zeros(shape, dtype=np.uint8)
    front = local[local[:, 2] > 0.05]
    if len(front) >= 4:
        pixels = front[:, :2] / front[:, 2:] * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
        cv2.fillConvexPoly(hull, cv2.convexHull(np.clip(pixels, -1e5, 1e5).astype(np.int32)), 1)
    return hull > 0
def in_box(points, instance, margin):
    pose, half = np.array(instance['obj_pose_world']), np.array(instance['gt_scales']) / 2 + margin
    return (np.abs((points - pose[:3, 3]) @ pose[:3, :3]) <= half).all(-1)
ITEM_OVERLAP = 0.5                    # share of a loose mask on an item's mask that makes it the item, not clutter
LATER = 'masks_sam3/later'            # detections_image's cache, under the scene
WORD_BATCH = 16                     # phrases a detector pass (18 at once: 7.8 GiB)
def mask_nms(masks, scores, threshold):
    """Indices kept after suppressing, within one phrase, masks that overlap a better one (IoU > threshold)."""
    import torch
    small = torch.nn.functional.interpolate(masks[None].float(), size=(masks.shape[1] // 4, masks.shape[2] // 4), mode='nearest')[0].flatten(1)
    inter = small @ small.T
    area = small.sum(1)
    iou = inter / (area[:, None] + area[None] - inter).clamp(min=1)
    keep = []
    for index in scores.argsort(descending=True).tolist():
        if all(iou[index, other] <= threshold for other in keep):
            keep.append(index)
    return sorted(keep)
def detections_video(args, words, paths):
    """Yield (photo index, [(track id, phrase, score, mask)]) from SAM 3's video predictor.

    The sequence is cut into chunks of --chunk photos, each its own session: the tracker's memory grows with photos x tracked
    objects, and one session over 153 photos needs nearly all of a GPU's memory.
    Track ids are unique across chunks but an object does not keep its id over a chunk boundary."""
    import gc

    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    dtype = torch.bfloat16
    model = Sam3VideoModel.from_pretrained(args.model).to('cuda', dtype=dtype).eval()
    model.score_threshold_detection = args.det_thresh
    processor = Sam3VideoProcessor.from_pretrained(args.model)
    size = args.chunk or len(paths)
    for chunk, first in enumerate(range(0, len(paths), size)):
        frames = [np.asarray(Image.open(path).convert('RGB')) for path in paths[first:first + size]]
        session = processor.init_video_session(video=frames, inference_device='cuda', inference_state_device=args.state_device,
                                               processing_device='cpu', video_storage_device='cpu', dtype=dtype)
        processor.add_text_prompt(session, text=words)
        for output in model.propagate_in_video_iterator(session):
            result = processor.postprocess_outputs(session, output)
            names = {int(i): word for word, ids in result['prompt_to_obj_ids'].items() for i in ids}
            found = []
            for number, (track, score) in enumerate(zip(result['object_ids'].tolist(), result['scores'].tolist())):
                mask = result['masks'][number]
                if score >= args.det_thresh and bool(mask.any()):
                    found.append((chunk * 100000 + int(track), names[int(track)], float(score), mask.cpu().numpy()))
            yield first + output.frame_idx, found
        del session, frames, result, output
        gc.collect()
        torch.cuda.empty_cache()
def detections_image(args, words, paths, later=(), cache=None):
    """Yield (photo index, [(None, phrase, score, mask)]) from SAM 3's detector, one photo at a time.

    The phrases of a photo go through the detector together, WORD_BATCH at a time, on that photo's vision features repeated
    previous photo's masks, and another reads and resizes the next photo.

    later: phrases a later stage asks of the same photos (segment_people_sam3.py, segment_things_sam3.py), detected now on
    the same vision features and kept in `cache` (<photo>.npz); a call whose words a photo's cache file holds, at no lower"""
    import queue
    import threading

    import torch
    from transformers import Sam3Model, Sam3Processor
    dtype = torch.bfloat16
    later = [word for word in later if word not in words]
    if later:
        cache.mkdir(parents=True, exist_ok=True)
        for stale in cache.glob('*.npz'):
            stale.unlink()

    def cached(path):
        file = cache / f'{path.stem}.npz' if cache is not None and not later else None
        if file is None or not file.is_file():
            return None
        held = np.load(file)
        if not set(words) <= set(held['asked'].tolist()) or float(held['threshold']) > args.det_thresh:
            return None
        masks = np.unpackbits(held['bits'], axis=1, count=int(np.prod(held['shape'])), bitorder='little').reshape(-1, *held['shape']).astype(bool)
        return [(None, str(word), float(score), mask) for word, score, mask in zip(held['word'], held['score'], masks)
                if word in words and score >= args.det_thresh]

    hits = [cached(path) for path in paths]
    if all(hit is not None for hit in hits):
        yield from enumerate(hits)
        return
    model = Sam3Model.from_pretrained(args.model).to('cuda', dtype=dtype).eval()
    processor = Sam3Processor.from_pretrained(args.model)
    asked = list(words) + later
    with torch.inference_mode():
        batches = []
        for first in range(0, len(asked), WORD_BATCH):
            chunk = asked[first:first + WORD_BATCH]
            tokens = processor.tokenizer(chunk, return_tensors='pt', padding='max_length', max_length=32).to('cuda')
            batches.append((chunk, model.get_text_features(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, return_dict=True),
                            tokens.attention_mask))

    def repeat(vision, count):
        out = type(vision)(**vision)
        for key, value in vision.items():
            if torch.is_tensor(value):
                out[key] = value.expand(count, *value.shape[1:])
            elif isinstance(value, (tuple, list)):
                out[key] = type(value)(item.expand(count, *item.shape[1:]) for item in value)
        return out

    def read(photos):
        for path, found in zip(paths, hits):
            if found is not None:
                photos.put((None, found))
                continue
            image = Image.open(path).convert('RGB')
            photos.put((image, processor(images=image, return_tensors='pt').pixel_values))
        photos.put(None)

    def detect(photos, results):
        try:
            with torch.inference_mode():
                for index in range(len(paths)):
                    image, pixels = photos.get()
                    if image is None:
                        results.put((index, pixels))
                        continue
                    vision = model.get_vision_features(pixel_values=pixels.to('cuda', dtype=dtype))
                    found = []
                    for chunk, text, mask in batches:
                        outputs = model(vision_embeds=repeat(vision, len(chunk)), text_embeds=text, attention_mask=mask)
                        rows = processor.post_process_instance_segmentation(outputs, threshold=args.det_thresh, mask_threshold=0.5,
                                                                            target_sizes=[image.size[::-1]] * len(chunk))
                        for word, result in zip(chunk, rows):
                            if len(result['scores']) == 0:
                                continue
                            masks = result['masks'].bool()
                            for number in mask_nms(masks, result['scores'], 0.1):
                                if bool(masks[number].any()):
                                    found.append((None, word, float(result['scores'][number]), masks[number].cpu().numpy()))
                    if later:
                        kept = [item for item in found if item[1] in later]
                        np.savez(cache / f'{paths[index].stem}.npz', asked=np.array(later), threshold=args.det_thresh, shape=np.array(image.size[::-1]),
                                 word=np.array([item[1] for item in kept], dtype=str), score=np.array([item[2] for item in kept], np.float32),
                                 bits=np.packbits(np.array([item[3] for item in kept], bool).reshape(len(kept), image.size[0] * image.size[1]), axis=1, bitorder='little'))
                        found = [item for item in found if item[1] not in later]
                    results.put((index, found))
            results.put(None)
        except BaseException as error:  # noqa: BLE001 - raised again in the caller
            results.put(error)

    photos, results = queue.Queue(4), queue.Queue(2)
    threading.Thread(target=read, args=(photos,), daemon=True).start()
    threading.Thread(target=detect, args=(photos, results), daemon=True).start()
    while (item := results.get()) is not None:
        if isinstance(item, BaseException):
            raise item
        yield item
RELABEL, MIXED, LEAST_WORDS, SAME_PLACE = 0.6, 0.5, 5, 0.3
def verdict(kept, instances, furniture_only):
    """Per piece (pass_index): `category` its masks are kept for (RoomPlan's; SAM 3's word where RELABEL of its masks
    say another; None: none kept), `roomplan` category, the word shares, the median of its masks' LiDAR (`centre`) and
    office chair in RoomPlan's chair and storage boxes): the one with fewer masks gets none. Not by SAM 3's tracks: the
    video predictor numbers an object anew in every chunk, and it ran on from one orange chair to the next in"""
    from collections import Counter
    words, centres = {}, {}
    for entries in kept.values():
        for entry in entries:
            if entry.get('piece') is not None:
                words.setdefault(entry['piece'], Counter())[entry['category']] += 1
                if entry.get('centre') is not None:
                    centres.setdefault(entry['piece'], []).append(entry['centre'])
    out = {}
    for instance in instances:
        number, own = instance['pass_index'], instance['category']
        said = words.get(number, Counter())
        total = sum(said.values())
        row = dict(roomplan=own, words={word: round(count / total, 2) for word, count in said.most_common()} if total else {}, masks=total,
                   centre=np.round(np.median(centres[number], 0), 3).tolist() if number in centres else None)
        if total < LEAST_WORDS:
            row.update(category=own, why='RoomPlan\'s word (too few masks to say otherwise)')
        else:
            top, count = said.most_common(1)[0]
            if top != own and count >= RELABEL * total:
                row.update(category=top, why=f'SAM 3 calls {count} of its {total} masks {top}, RoomPlan {own}')
            elif said[own] >= MIXED * total:
                row.update(category=own, why=f'{said[own]} of {total} masks agree with RoomPlan')
            else:
                row.update(category=None, why=f'masks of no one thing ({", ".join(f"{w} {c}" for w, c in said.most_common(3))}): left as measured')
        out[number] = row
    for small in sorted(out, key=lambda n: out[n]['masks']):
        if out[small]['category'] is None or out[small]['centre'] is None:
            continue
        for large, other in out.items():
            if large == small or other['category'] != out[small]['category'] or other['centre'] is None or other['masks'] < out[small]['masks']:
                continue
            apart = float(np.linalg.norm(np.array(other['centre']) - np.array(out[small]['centre'])))
            if apart < SAME_PLACE:
                out[small].update(category=None, why=f'the same object as obj{large:02d} (their masks\' LiDAR {apart * 100:.0f} cm apart): left to it')
                break
    return out
def main_segment_furniture_sam3():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, required=True, help='folder written by mesh_pipeline.py scene')
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--colmap', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='default: <scene>/masks_sam3')
    parser.add_argument('--mode', choices=['video', 'image'], default='image', help='image: each photo segmented on its own; video: the SAM 3 tracker over the photos')
    parser.add_argument('--model', default='facebook/sam3')
    parser.add_argument('--det-thresh', type=float, default=0.5, help='SAM 3 detection score')
    parser.add_argument('--later', type=int, default=1, help='1: also the people and things stages\' words, kept for them in <scene>/' + LATER)
    parser.add_argument('--min-area', type=float, default=0.002, help='smallest furniture mask kept, as a fraction of the photo')
    parser.add_argument('--clutter-dilate', type=int, default=15, help='dilation (px, upright photo) of people and loose things')
    parser.add_argument('--state-device', default='cpu', help='where the video session keeps its per-frame memory (cpu or cuda)')
    parser.add_argument('--chunk', type=int, default=80, help='photos per video session (0 = the whole sequence in one session)')
    parser.add_argument('--limit', type=int, help='only the first N photos (development)')
    parser.add_argument('--furniture-only', action='store_true',
                        help='ask only for the words of furniture a person moves, not fixtures (built_in.py), people and loose things (a tidy room nobody stands in, as the capture guide asks); '
                             'clutter/ is still written, empty')
    parser.add_argument('--keep-loose', action='store_true',
                        help='with --furniture-only, still ask for the loose things (clothes, bags, cups, ...): a room nobody stands in that was not tidied up')
    parser.add_argument('--loose-words', choices=('all', 'big'), default='all',
                        help='with --keep-loose: all the loose words, or only the four big ones')
    parser.add_argument('--offline', action='store_true', help='use the local Hugging Face cache only (then the cv-utils kernel for NMS and hole filling is not found)')
    args = parser.parse_args()
    if args.offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
    output = args.output or args.scene / 'masks_sam3'
    capture = Capture(args.bundle, args.colmap)
    transforms = json.loads((args.scene / 'transforms.json').read_text())
    instances, turns = transforms['instances'], transforms['upright_turns']
    k = np.array([[transforms['fl_x'], 0, transforms['cx']], [0, transforms['fl_y'], transforms['cy']], [0, 0, 1]])
    shape = (transforms['h'], transforms['w'])
    count = min(len(capture), args.limit or len(capture))
    categories = {i['category'] for i in instances}
    if args.furniture_only:                 # fixtures stay in the room as measured: nothing needs their masks
        from .util import FIXTURES
        from .util import FREE
        categories -= FIXTURES - FREE     # a toilet, a basin on the wall: SAM 3D makes them (built_in.FREE)
    word_category = {word: category for category in categories for word in PHRASES.get(category, [category])}
    loose_words = set(PEOPLE + LOOSE + LOOSE_BIG)
    loose = LOOSE_BIG if args.loose_words == 'big' else LOOSE
    words = sorted(word_category) + ((loose if args.keep_loose else []) if args.furniture_only else PEOPLE + LOOSE)
    movable = [i for i in instances if i['category'] in categories]
    by_category = {}
    for instance in instances:
        by_category.setdefault(instance['category'], []).append(instance)
    for folder in ['occluders', 'clutter'] + [f"obj{i['pass_index']:02d}" for i in instances]:
        (output / folder).mkdir(parents=True, exist_ok=True)
        for stale in (output / folder).glob('*.png'):
            stale.unlink()
    # MESH_PHOTO_EVERY=n (a dense capture: every n-th photo is used anywhere, photo_skip.py): only those are segmented
    every = int(os.environ.get('MESH_PHOTO_EVERY', '1'))
    selected = list(range(0, count, every))
    paths = [args.scene / transforms['frames'][index]['file_path'] for index in selected]
    if args.mode == 'video':
        detections = detections_video(args, words, paths)
    else:   # the people and things stages' words on the same photos, read back there (detections_image's later)
        from .segment import WORDS as PEOPLE_WORDS
        from .segment import THINGS
        detections = detections_image(args, words, paths, later=PEOPLE_WORDS + list(THINGS) if args.later else (), cache=args.scene / LATER)
    source = ((selected[index], found) for index, found in detections)

    # ---- pass 1: per photo, write occluders and clutter, and collect LiDAR evidence for every furniture mask
    to_sensor = lambda grid, size: cv2.resize(np.rot90(grid, turns) * 255, size, interpolation=cv2.INTER_NEAREST)   # upright -> 960x720
    kept, listing = {}, {}
    started = time.perf_counter()
    for index, found in source:
        world_to_camera = np.linalg.inv(np.array(transforms['frames'][index]['transform_matrix']) @ OPENGL)
        depth, depth_k = capture.depth(index)
        points = back_project(depth, depth_k, capture.poses[index])
        to_lidar = lambda mask: cv2.resize(np.rot90(mask.astype(np.uint8) * 255, turns), depth.shape[::-1], interpolation=cv2.INTER_AREA) > 127
        people = np.zeros(shape, dtype=bool)
        everything = np.zeros(shape, dtype=bool)
        for _, word, _, mask in found:
            everything |= mask
            if word in loose_words and int(mask.sum()) >= 100:
                # a suitcase is a 'bag' to SAM 3 too: a loose mask lying mostly on one of detect_items_sam3.py's things is that thing
                items = [other for _, other_word, _, other in found if word_category.get(other_word) == 'item']
                if any((mask & other).sum() >= ITEM_OVERLAP * mask.sum() for other in items):
                    continue
                people |= mask
        people = cv2.dilate(people.astype(np.uint8), np.ones((args.clutter_dilate,) * 2, np.uint8)) > 0
        Image.fromarray(to_sensor(people.astype(np.uint8), (960, 720))).save(output / 'clutter' / f'{index:04d}.png')
        occluders = cv2.dilate(everything.astype(np.uint8), np.ones((41, 41), np.uint8))
        Image.fromarray(to_sensor(occluders, (960, 720))).save(output / 'occluders' / f'{index:04d}.png')
        kept[index], listing[index] = [], []
        for track, word, score, mask in found:
            row = dict(track=track, phrase=word, score=round(score, 3), area=round(float(mask.mean()), 5), piece=None, how=None)
            listing[index].append(row)
            if word in loose_words:
                row['kind'] = 'loose'
                continue
            row['kind'] = 'furniture'
            mask = mask & ~people
            if mask.mean() < args.min_area:
                row['how'] = 'too small'
                continue
            seen = points[to_lidar(mask)]
            seen = seen[np.isfinite(seen[:, 0])]
            candidates = movable if args.furniture_only else by_category.get(word_category[word], [])
            entry = dict(row=row, track=track, category=word_category[word], bits=np.packbits(mask), n=len(seen), frac={}, hull={},
                         centre=np.median(seen, 0) if len(seen) >= 30 else None)
            for instance in candidates:
                if len(seen) >= 30:
                    entry['frac'][instance['pass_index']] = float(in_box(seen, instance, 0.10).mean())
                else:
                    entry['hull'][instance['pass_index']] = float((mask & box_hull(instance, world_to_camera, k, shape)).sum() / mask.sum())
            kept[index].append(entry)
        if index % 20 == 0:
            print(f'  photo {index:3d}: {len(found)} detections, {time.perf_counter() - started:.0f} s', flush=True)
    elapsed = time.perf_counter() - started

    # ---- tracks: the piece a track belongs to is the one holding most of the LiDAR points of all its masks
    votes, totals = {}, {}
    for entries in kept.values():
        for entry in entries:
            if entry['track'] is not None and entry['n'] >= 30:
                for piece, frac in entry['frac'].items():
                    votes.setdefault(entry['track'], {}).setdefault(piece, 0.0)
                    votes[entry['track']][piece] += entry['n'] * frac
                totals[entry['track']] = totals.get(entry['track'], 0) + entry['n']
    track_piece = {}
    for track, per_piece in votes.items():
        piece, weight = max(per_piece.items(), key=lambda item: item[1])
        if weight / totals[track] > 0.5:
            track_piece[track] = piece

    # ---- pass 2: assign each mask to a piece
    views = {i['pass_index']: 0 for i in instances}
    how_count = {i['pass_index']: dict(lidar=0, track=0, hull=0) for i in instances}
    for index in selected:
        for entry in kept[index]:
            piece, how = None, None
            if entry['n'] >= 30:
                best = max(entry['frac'].items(), key=lambda item: item[1], default=(None, 0))
                if best[1] > 0.5:
                    piece, how = best[0], 'lidar'
            else:                                                                      # no usable depth (black screens, glass)
                allowed = movable if args.furniture_only else by_category[entry['category']]
                if entry['track'] in track_piece and track_piece[entry['track']] in {i['pass_index'] for i in allowed}:
                    piece, how = track_piece[entry['track']], 'track'
                else:
                    best = max(entry['hull'].items(), key=lambda item: item[1], default=(None, 0))
                    if best[1] > 0.5:
                        piece, how = best[0], 'hull'
            entry['row'].update(piece=piece, how=how or 'unassigned')
            entry['piece'], entry['how'] = piece, how

    verdicts = verdict(kept, instances, args.furniture_only)
    for index in selected:
        lidar = np.load(args.scene / 'labels' / f'{index:04d}.npy')
        to_photo = lambda grid: cv2.resize(np.rot90(grid.astype(np.uint8), -turns), shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        result = {}
        for entry in kept[index]:
            piece = entry['piece']
            if piece is None or verdicts[piece]['category'] is None or entry['category'] != verdicts[piece]['category']:
                if piece is not None:
                    entry['row']['dropped'] = verdicts[piece]['why'] if verdicts[piece]['category'] is None else f"called {entry['category']}"
                continue
            mask = np.unpackbits(entry['bits'], count=shape[0] * shape[1]).reshape(shape).astype(bool)
            result[piece] = result.get(piece, np.zeros(shape, dtype=bool)) | mask
            how_count[piece][entry['how']] += 1
        for instance in instances:
            number = instance['pass_index']
            if number in result and instance['category'] in FLAT_TOP:                  # nothing that stands on the top
                result[number] &= ~(cv2.dilate(to_photo(lidar == CLUTTER).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        for number, mask in result.items():
            if mask.mean() >= args.min_area:
                Image.fromarray(mask.astype(np.uint8) * 255).save(output / f'obj{number:02d}' / f'{index:04d}.png')
                views[number] += 1

    tracks = {}
    for index, rows in listing.items():
        for row in rows:
            if row['track'] is not None:
                info = tracks.setdefault(row['track'], dict(phrase=row['phrase'], first=index, last=index, photos=0))
                info['last'], info['photos'] = index, info['photos'] + 1
    for track, piece in track_piece.items():
        tracks[track]['piece'] = piece
    summary = dict(mode=args.mode, model=args.model, photos=count, seconds=elapsed, seconds_per_photo=elapsed / count, words=words,
                   det_thresh=args.det_thresh, min_area=args.min_area, clutter_dilate=args.clutter_dilate,
                   views={f"obj{i['pass_index']:02d}": dict(name=i['file_identifier'], views=views[i['pass_index']],
                                                            how=how_count[i['pass_index']], **verdicts[i['pass_index']]) for i in instances},
                   tracks={str(track): info for track, info in sorted(tracks.items())})
    (output / 'summary.json').write_text(json.dumps(summary, indent=1))
    (output / 'detections.json').write_text(json.dumps({str(index): rows for index, rows in listing.items()}))
    for instance in instances:
        number = instance['pass_index']
        what = verdicts[number]
        print(f"  obj{number:02d} {instance['file_identifier']:<16} masked in {views[number]:3d} photos  {how_count[number]}  "
              + (f"is a {what['category']} ({what['why']})" if what['category'] not in (None, instance['category']) else what['why']))
    print(f'{count} photos segmented in {elapsed:.0f} s ({elapsed / count:.2f} s per photo), {len(tracks)} tracks, {len(track_piece)} on a piece -> {output}')


WORDS = ['hand', 'foot', 'finger']
SKIN_CR, SKIN_CB = (136, 185), (85, 128)    # YCrCb
LEAST_SKIN = 0.4                            # share of a mask, or it is no body
SOFT = 2.2                                  # mean |Laplacian| over 21 px (half size photo) under this: out of focus
LEAST_BLOB = 0.015                          # share of the photo
def skin(bgr):
    _, cr, cb = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb))
    return (cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1]) & (cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1])
def on_lens(bgr):
    """Soft skin-coloured blobs touching the photo's edge, as a mask of the photo's size. Beige cloth is taken at times"""
    small = cv2.resize(bgr, (bgr.shape[1] // 2, bgr.shape[0] // 2), interpolation=cv2.INTER_AREA)
    luma = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    soft = cv2.blur(np.abs(cv2.Laplacian(luma, cv2.CV_32F)), (21, 21)) < SOFT
    blobs = cv2.morphologyEx((skin(small) & soft).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blobs)
    height, width = blobs.shape
    found = np.zeros(blobs.shape, np.uint8)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area >= LEAST_BLOB * height * width and (x == 0 or y == 0 or x + w == width or y + h == height):
            found[labels == label] = 1
    return cv2.resize(found, bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
def main_segment_people_sam3():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, required=True, help='folder written by mesh_pipeline.py scene')
    parser.add_argument('--model', default='facebook/sam3')
    parser.add_argument('--det-thresh', type=float, default=0.5)
    parser.add_argument('--dilate', type=int, default=15, help='dilation (px, upright photo), as clutter/')
    args = parser.parse_args()
    transforms = json.loads((args.scene / 'transforms.json').read_text())
    output = args.scene / 'masks_sam3/people'
    output.mkdir(parents=True, exist_ok=True)
    paths = [args.scene / frame['file_path'] for frame in transforms['frames']]
    shape, turns = (transforms['h'], transforms['w']), transforms['upright_turns']
    shares = {}
    for index, found in detections_image(args, WORDS, paths, cache=args.scene / LATER):
        photo = cv2.imread(str(paths[index]))
        tone = skin(photo)
        person = on_lens(photo).astype(np.uint8)
        for _, _, _, mask in found:
            if tone[mask].mean() >= LEAST_SKIN:
                person[mask] = 1
        person = cv2.dilate(person, np.ones((args.dilate,) * 2, np.uint8))
        Image.fromarray(cv2.resize(np.rot90(person, turns) * 255, (960, 720), interpolation=cv2.INTER_NEAREST)).save(output / f'{index:04d}.png')
        shares[index] = round(float(person.mean()), 4)
    (args.scene / 'masks_sam3/people.json').write_text(json.dumps(dict(words=WORDS, photos=len(paths), shares=shares), indent=1))
    print(f'people: {sum(share > 0 for share in shares.values())} of {len(paths)} photos, {np.mean(list(shares.values())) * 100:.2f} % of the pixels')


THINGS = {'vacuum cleaner': 'vacuum', 'stick vacuum': 'vacuum', 'bathroom scale': 'scale', 'drying rack': 'rack'}
ON_FLOOR = 0.12                # metres over the floor within which a detection's lowest points must lie
LEAST_POINTS = 50
LEAST_VIEWS = 4
SAME_PLACE_segment_things_sam3 = 0.5               # metres between the middles of two detections of one thing (a rack is over a metre long)
CELL, CELL_VOTES = 0.02, 2
IN_FRONT = 0.08                # metres a cell may lie behind a photo's depth and still be what it sees
GROW_DEPTH_PX = 7              # of the depth image's pixels round a projected cell
def world_points(mask, depth, pose, intrinsic, rgb_size):
    """The LiDAR points under a mask given in the depth's own image, in the world."""
    height, width = depth.shape
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u] / 1000.0
    fx, fy = intrinsic[0, 0] * width / rgb_size[0], intrinsic[1, 1] * height / rgb_size[1]
    cx, cy = (intrinsic[0, 2] + 0.5) * width / rgb_size[0] - 0.5, (intrinsic[1, 2] + 0.5) * height / rgb_size[1] - 0.5
    camera = np.c_[(u - cx) / fx * z, (v - cy) / fy * z, z]
    return camera @ pose[:3, :3].T + pose[:3, 3]
def main_segment_things_sam3():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, required=True, help='folder written by mesh_pipeline.py scene')
    parser.add_argument('--bundle', type=Path, required=True, help='the 960x720 bundle (<scene>_960_rgbd/capture)')
    parser.add_argument('--floor', type=float, required=True)
    parser.add_argument('--model', default='facebook/sam3')
    parser.add_argument('--det-thresh', type=float, default=0.5)
    args = parser.parse_args()
    transforms = json.loads((args.scene / 'transforms.json').read_text())
    output = args.scene / 'masks_sam3/things'
    output.mkdir(parents=True, exist_ok=True)
    paths = [args.scene / frame['file_path'] for frame in transforms['frames']]
    turns = transforms['upright_turns']
    rows = json.loads((args.bundle / 'frames.json').read_text())
    poses, intrinsics = np.load(args.bundle / 'device_poses.npy'), np.load(args.bundle / 'intrinsics.npy')
    seen = []                                                  # (photo, kind, its mask upright, its points)
    every = int(os.environ.get('MESH_PHOTO_EVERY', '1'))        # the cells are projected into the photos left out
    for number, found in detections_image(args, list(THINGS), paths[::every], cache=args.scene / LATER):
        index = number * every
        row = rows[index]
        depth = np.asarray(Image.open(args.bundle / row['depth'])).astype(np.uint16)
        depth = np.where(np.asarray(Image.open(args.bundle / row['confidence'])) >= 1, depth, 0)
        rgb_size = Image.open(args.bundle / row['rgb']).size
        for _, word, _, mask in found:
            sensor = np.rot90(mask, turns)
            small = cv2.resize(sensor.astype(np.uint8), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            points = world_points(small, depth, poses[index], intrinsics[index], rgb_size)
            if len(points) >= LEAST_POINTS and np.percentile(points[:, 2], 5) - args.floor <= ON_FLOOR:
                seen.append((index, THINGS[word], mask, points))
    things, cells = [], []
    for kind in sorted(set(THINGS.values())):
        groups = []
        for row in (row for row in seen if row[1] == kind):
            middle = np.median(row[3], 0)
            near = next((group for group in groups if np.linalg.norm(np.median(group[0][3], 0)[:2] - middle[:2]) <= SAME_PLACE_segment_things_sam3), None)
            groups.append([row]) if near is None else near.append(row)
        for group in groups:
            if len({row[0] for row in group}) < LEAST_VIEWS:
                continue
            votes = {}
            for row in group:                                  # a cell two photos put it in: a mask's edge on the wall behind is one photo's
                for cell in {tuple(key) for key in np.floor(row[3] / CELL).astype(int).tolist()}:
                    votes[cell] = votes.get(cell, 0) + 1
            kept = np.array([cell for cell, count in votes.items() if count >= CELL_VOTES], dtype=int)
            if len(kept) == 0:
                continue
            middles = (kept + 0.5) * CELL
            cells.append(middles)
            things.append(dict(name=f'{kind}_{sum(thing["kind"] == kind for thing in things) + 1}', kind=kind, cells=len(kept), bounds=[middles.min(0).round(3).tolist(), middles.max(0).round(3).tolist()],
                               photos=sorted({row[0] for row in group})))
    masks = {}
    cells = np.concatenate(cells) if cells else np.zeros((0, 3))
    np.save(args.scene / 'masks_sam3/things_cells.npy', cells)
    for index, row in enumerate(rows):                         # every photo that sees those cells, whether SAM 3 found the thing in it or not
        depth = np.asarray(Image.open(args.bundle / row['depth'])).astype(np.float32) / 1000
        rgb_size = Image.open(args.bundle / row['rgb']).size
        camera = (cells - poses[index][:3, 3]) @ poses[index][:3, :3]
        front = camera[:, 2] > 0.05
        height, width = depth.shape
        k = intrinsics[index]
        u = ((k[0, 0] * camera[front, 0] / camera[front, 2] + k[0, 2] + 0.5) * width / rgb_size[0]).astype(int)
        v = ((k[1, 1] * camera[front, 1] / camera[front, 2] + k[1, 2] + 0.5) * height / rgb_size[1]).astype(int)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        u, v, z = u[inside], v[inside], camera[front, 2][inside]
        seen_there = (depth[v, u] == 0) | (z <= depth[v, u] + IN_FRONT)    # hidden behind something nearer: not this photo's business
        if seen_there.any():
            mask = np.zeros(depth.shape, np.uint8)
            mask[v[seen_there], u[seen_there]] = 1
            masks[index] = cv2.dilate(mask, np.ones((GROW_DEPTH_PX,) * 2, np.uint8))
    for index, mask in masks.items():
        mask = cv2.resize(mask * 255, (960, 720), interpolation=cv2.INTER_NEAREST)
        Image.fromarray(mask).save(output / f'{index:04d}.png')
        body = args.scene / f'masks_sam3/people/{index:04d}.png'   # fusion, texture and scoring leave these out as they do the photographer
        if body.is_file():
            Image.fromarray(np.maximum(mask, np.asarray(Image.open(body)))).save(body)
    (args.scene / 'masks_sam3/things.json').write_text(json.dumps(dict(words=THINGS, floor=args.floor, things=things), indent=1))
    print(f'things: {[(thing["name"], len(thing["photos"]), thing["cells"]) for thing in things]}, in {len(masks)} of {len(paths)} photos')


WORDS_segment_glass_sam3 = ['window', 'glass door', 'glass wall', 'glass']
MIRROR_WORDS = ['mirror']
def save(path, image):
    """Written beside and moved into place: the shell stage (run_mesh_fast.sh runs it alongside) reads the masks of an"""
    part = path.with_suffix('.part')
    part.write_bytes(cv2.imencode('.png', image)[1].tobytes())
    os.replace(part, path)
def main_segment_glass_sam3():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--model', default='facebook/sam3')
    parser.add_argument('--det-thresh', type=float, default=0.4)
    parser.add_argument('--dilate', type=int, default=7, help='px of the upright photo; the LiDAR beside a frame edge is mixed')
    args = parser.parse_args()
    transforms = json.loads((args.scene / 'transforms.json').read_text())
    turns = transforms['upright_turns']
    output = args.scene / 'masks_sam3' / 'glass'
    output.mkdir(parents=True, exist_ok=True)
    mirrors = args.scene / 'masks_sam3' / 'mirror'
    mirrors.mkdir(parents=True, exist_ok=True)
    every = int(os.environ.get('MESH_PHOTO_EVERY', '1'))                      # as segment_furniture_sam3.py
    selected = list(range(0, len(transforms['frames']), every))
    paths = [args.scene / transforms['frames'][index]['file_path'] for index in selected]
    started, rows = time.perf_counter(), []
    for index, found in ((selected[j], found) for j, found in detections_image(args, WORDS_segment_glass_sam3 + MIRROR_WORDS, paths)):
        glass = np.zeros((transforms['h'], transforms['w']), bool)
        mirror = np.zeros_like(glass)
        for _, word, score, mask in found:
            glass |= mask
            if word in MIRROR_WORDS:
                mirror |= mask
        mirror = cv2.dilate(mirror.astype(np.uint8), np.ones((args.dilate, args.dilate), np.uint8)) > 0
        save(mirrors / f'{index:04d}.png',
                    cv2.resize(np.ascontiguousarray(np.rot90(mirror.astype(np.uint8) * 255, turns)), (960, 720), interpolation=cv2.INTER_NEAREST))
        glass = cv2.dilate(glass.astype(np.uint8), np.ones((args.dilate, args.dilate), np.uint8)) > 0
        sensor = cv2.resize(np.ascontiguousarray(np.rot90(glass.astype(np.uint8) * 255, turns)), (960, 720), interpolation=cv2.INTER_NEAREST)
        save(output / f'{index:04d}.png', sensor)
        rows.append(dict(photo=index, share=round(float(glass.mean()), 4), mirror=round(float(mirror.mean()), 4), found=[(word, round(score, 3)) for _, word, score, _ in found]))
    (args.scene / 'masks_sam3' / 'glass.json').write_text(json.dumps(dict(words=WORDS_segment_glass_sam3 + MIRROR_WORDS, threshold=args.det_thresh, seconds=round(time.perf_counter() - started, 1),
                                                                     photos=rows), indent=1))
    print(f"{len(rows)} photos, glass in {sum(row['share'] > 0 for row in rows)} of them, mean share {np.mean([row['share'] for row in rows]):.3f} -> {output}")


COMMANDS = {'occluder_masks_all': main_occluder_masks_all, 'item_masks': main_item_masks, 'object_list': main_object_list, 'specific_words': main_specific_words, 'fixture_gdino': main_fixture_gdino, 'fixture_seg': main_fixture_seg, 'bar_lines': main_bar_lines, 'segment_furniture_sam3': main_segment_furniture_sam3, 'segment_people_sam3': main_segment_people_sam3, 'segment_things_sam3': main_segment_things_sam3, 'segment_glass_sam3': main_segment_glass_sam3}


def main():
    """python -m dulleobang_ai.segment COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
