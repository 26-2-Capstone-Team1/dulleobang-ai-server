"""Stage 5, furniture: the input of SAM 3D Objects for every piece (its best photos chosen to cover the piece from all
sides, masks, LiDAR depth and poses) and each result taken into the room's world frame and measured.

    python -m dulleobang_ai.sam3d sam3d_scene | sam3d_world [args]
"""
from multiprocessing import Pool
from pathlib import Path
import argparse
import json
import os
import shutil
import sys

from PIL import Image
import cv2
import numpy as np

from .scene import OPENGL, Capture, fit_room, turn_camera, upright_turns, box_fit
from .util import built_in


POINTMAP_SCALE = 0.5     # pointmap size relative to the photo; the fork repeats each value to fill the photo
CLOUD_STEP = 3           # every third pointmap pixel goes into scene.glb (about LiDAR's own resolution)
SPREAD = np.radians(40)  # two views this far apart count as different viewpoints
CLUTTER_GROW = 7         # px of the upright photo the clutter masks are widened by (they are stored at half that size)
MOST_COVERED = 0.5       # a photo in which clutter covers more of the piece's mask than this is not used for the piece
LEAST_SCORE = 0.03
MOVED = 0.3              # metres the median of a piece's LiDAR in a photo may lie from the reference photo's, plus half its longer
LOOK_CATEGORIES = ('chair', 'table', 'television')
LOOK_SIZE, LOOK_COLOUR, LOOK_LEAST = 0.08, 10.0, 20000
def scaled(k, scale):
    """Intrinsics of the same camera at another image size (pixel centres at whole numbers)."""
    out = k.copy()
    out[:2] *= scale
    out[0, 2] = (k[0, 2] + 0.5) * scale - 0.5
    out[1, 2] = (k[1, 2] + 0.5) * scale - 0.5
    return out
def lidar_depth(capture, index, turns, k, width, height):
    """LiDAR depth of one frame as seen by the upright photo's camera (intrinsics k, width x height): metres along the
    optical axis, 0 where LiDAR has nothing to say.

    LiDAR is 256x192 in the sensor's orientation with that frame's own intrinsics; the photo is rectified to the shared
    camera and turned upright. Both look from the same point along the same axis, so depth carries over pixel to pixel.
    A LiDAR pixel on a depth edge is a mix of the surfaces on both sides: it is dropped, and values are only
    interpolated between neighbours that survive, so no points appear in the air between a chair and the wall."""
    depth, kd = capture.depth(index)
    valid = depth > 0
    nearest = cv2.erode(np.where(valid, depth, np.inf).astype(np.float32), np.ones((3, 3), np.uint8))
    farthest = cv2.dilate(depth, np.ones((3, 3), np.uint8))
    valid &= farthest - nearest < 0.03 + 0.05 * depth
    kd, _, _, _ = turn_camera(kd, capture.poses[index], depth.shape[1], depth.shape[0], turns)
    depth, valid = np.rot90(depth, -turns), np.rot90(valid, -turns).astype(np.float32)
    v, u = np.mgrid[:height, :width].astype(np.float32)
    map_x = ((u - k[0, 2]) / k[0, 0] * kd[0, 0] + kd[0, 2]).astype(np.float32)
    map_y = ((v - k[1, 2]) / k[1, 1] * kd[1, 1] + kd[1, 2]).astype(np.float32)
    weight = cv2.remap(valid, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    z = cv2.remap(np.ascontiguousarray(depth * valid), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.where(weight > 0.5, z / np.maximum(weight, 1e-6), 0).astype(np.float32)
def camera_points(z, k):
    """Camera-space points of a depth map (H x W x 3, OpenCV axes); NaN where there is no depth, which is how SAM 3D
    marks a pixel without geometry."""
    v, u = np.mgrid[:z.shape[0], :z.shape[1]]
    z = np.where(z > 0, z, np.nan)
    return np.stack([(u - k[0, 2]) / k[0, 0] * z, (v - k[1, 2]) / k[1, 1] * z, z], axis=-1).astype(np.float32)
def box_grid(instance, steps=9):
    """Points spread evenly through the RoomPlan box, in the world."""
    pose, size = np.array(instance['obj_pose_world']), np.array(instance['gt_scales'])
    axis = np.linspace(-0.5, 0.5, steps)
    grid = np.array([(x, y, z) for x in axis for y in axis for z in axis]) * size
    return grid @ pose[:3, :3].T + pose[:3, 3]
def piece_mask(scene, name, index, turns, clutter=None):
    """The mask of one piece in one upright photo (masks/objNN of segment_furniture.py, None if it has none there) and the
    share of it that SAM 3's clutter masks cover.

    The furniture masks already have people, bags, laptops, bottles, cups and shoes cut out (Grounding DINO's words for
    them, 15 px wider); clothes, paper, books and cables are not among those words, so a jacket hanging on a chair or a
    hoodie over its back is part of the chair's mask and SAM 3D makes a chair wearing it. With `clutter`
    (masks_sam3/clutter of segment_furniture_sam3.py: people and those loose things, SAM 3's words) that is cut out too,
    CLUTTER_GROW px wider. Frames: those masks are stored like the 960x720 rectified photos - the shared camera, in the
    sensor's orientation - and the furniture masks like the upright 1920x1440 photos of the scene folder, which are the
    same shared camera turned `turns` quarters clockwise at twice the size. Turning back and scaling is all it takes;
    the per-frame intrinsics of the bundle's own 960x720 images belong to another camera and play no part here."""
    path = scene / 'masks' / name / f'{index:04d}.png'
    if not path.is_file():
        return None, 0.0
    mask = np.asarray(Image.open(path)) > 0
    if clutter is None or not (clutter / f'{index:04d}.png').is_file():
        return mask, 0.0
    loose = np.ascontiguousarray(np.rot90(np.asarray(Image.open(clutter / f'{index:04d}.png')) > 127, -turns)).astype(np.uint8)
    loose = cv2.resize(loose, mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
    loose = cv2.dilate(loose, np.ones((CLUTTER_GROW, CLUTTER_GROW), np.uint8)) > 0
    return mask & ~loose, float((mask & loose).sum() / max(int(mask.sum()), 1))
def rate_view(capture, scene, transforms, instance, index, turns, clutter=None):
    """How good one photo is for reconstructing one piece. None when the piece has no mask in it. With `clutter` the
    mask is the one SAM 3D will be given (piece_mask), and a photo counts less the more of the piece clutter covers."""
    mask, covered = piece_mask(scene, f"obj{instance['pass_index']:02d}", index, turns, clutter)
    if mask is None:
        return None
    height, width = mask.shape
    k = np.array([[transforms['fl_x'], 0, transforms['cx']], [0, transforms['fl_y'], transforms['cy']], [0, 0, 1]])
    pose = np.array(transforms['frames'][index]['transform_matrix']) @ OPENGL          # upright camera, OpenCV axes
    local = (box_grid(instance) - pose[:3, 3]) @ pose[:3, :3]
    front = local[local[:, 2] > 0.2]                         # the part of the box in front of the camera
    uv = front[:, :2] / front[:, 2:] * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
    inside = float(((uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)).sum() / len(local))
    # how much of the box's outline in the photo the mask fills: low when the piece hides behind something else
    fill = 0.0
    if len(front) >= 3:
        outline = np.zeros((height // 4, width // 4), np.uint8)
        cv2.fillConvexPoly(outline, cv2.convexHull(np.rint(uv / 4).clip(-1e6, 1e6).astype(np.int32)), 1)
        small = cv2.resize(mask.astype(np.uint8), outline.shape[::-1], interpolation=cv2.INTER_NEAREST)
        fill = float(min(1.0, small.sum() / max(outline.sum(), 1)))
    half = scaled(k, POINTMAP_SCALE)
    depth = lidar_depth(capture, index, turns, half, int(width * POINTMAP_SCALE), int(height * POINTMAP_SCALE))
    small = cv2.resize(mask.astype(np.uint8), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    lidar = float((depth[small] > 0).mean()) if small.any() else 0.0
    # where the piece stood in this photo: the median of its LiDAR points in the world (a chair rolled away between
    # photos stands elsewhere in some of them - choose_views keeps those of one place)
    seen = camera_points(depth, half)[small & (depth > 0)]
    where = (np.median(seen, 0) @ pose[:3, :3].T + pose[:3, 3]).tolist() if len(seen) >= 50 else None
    pixels = int(mask.sum())
    centre = np.array(instance['obj_pose_world'])[:3, 3]
    direction = pose[:3, 3] - centre
    # whole piece in the photo (squared: a cut-off piece is the worst input), little of it hidden, enough pixels
    # (no gain beyond ~250 px across), real geometry under the mask, and little of it under a jacket or a bag
    score = inside ** 2 * np.sqrt(fill) * min(1.0, np.sqrt(pixels / 60000)) * lidar * (1 - covered)
    return dict(frame=index, pixels=pixels, inside=inside, fill=fill, lidar=lidar, covered=covered, score=float(score),
                distance=float(np.linalg.norm(direction)), direction=(direction / np.linalg.norm(direction)).tolist(), where=where)
def cover_views(chosen, rest, best, limit, sigma=20.0, stretch=1.5):
    """The photos that together see the piece from the most different sides: every direction around the piece (azimuth
    every 15 deg, elevation -30..70 deg every 10 deg) is covered by a photo taken near it (a Gaussian of `sigma` degrees,
    elevation differences counted `stretch` times, as captures differ far less in height than around), weighted by the
    photo's quality (sqrt of its score); each next photo is the one that raises that coverage most (greedy, submodular:
    within 63 % of the best possible set). A crouching photo under the seat or one from above fills directions no other
    photo reaches, so it is taken when it shows the piece well enough; near-duplicates add almost nothing."""
    rest = [r for r in rest if r['score'] >= 0.2 * best]
    if not rest:
        return chosen
    az = np.radians(np.arange(0, 360, 15)); el = np.radians(np.arange(-30, 71, 10))
    A, E = np.meshgrid(az, el, indexing='ij'); A, E = A.ravel(), E.ravel()

    def q(r):
        d = np.asarray(r['direction'], float); a_, e_ = np.arctan2(d[1], d[0]), np.arcsin(np.clip(d[2], -1, 1))
        da = np.degrees(np.abs((A - a_ + np.pi) % (2 * np.pi) - np.pi)) * np.cos((E + e_) / 2)
        de = np.degrees(np.abs(E - e_)) * stretch
        return np.sqrt(max(r['score'], 0)) * np.exp(-(da ** 2 + de ** 2) / (2 * sigma ** 2))
    cur = np.max([q(c) for c in chosen], 0)
    cand = [(r, q(r)) for r in rest]
    while cand and len(chosen) < limit:
        gains = [float(np.maximum(v - cur, 0).sum()) for _, v in cand]
        k = int(np.argmax(gains))
        if gains[k] <= 1e-3:
            break
        r, v = cand.pop(k); chosen.append(r); cur = np.maximum(cur, v)
    return chosen
def choose_views(ratings, limit, reach=MOVED):
    """Up to `limit` photos: the best one first (the reference view), then whichever adds most, where a photo taken
    from nearly the same place as one already chosen is worth a quarter of its score. A photo in which clutter covers
    more than MOST_COVERED of the piece shows the clutter more than the piece and is left out."""
    most = max((r['inside'] for r in ratings), default=0)    # a long table never fits into one photo of a small room
    # the other views show the shape; LiDAR under a third of the mask is enough for them (a crouching photo close to a
    # dark chair gets few returns), the reference needs it to place the piece
    usable = [r for r in ratings if r['pixels'] >= 8000 and r['inside'] >= 0.5 * most and r['lidar'] >= 0.1 and r['score'] > 0
              and r['covered'] <= MOST_COVERED]
    if not usable:
        return []
    reference = ([r for r in usable if r['lidar'] >= 0.7] or [r for r in usable if r['lidar'] >= 0.3]
                 or usable)                                              # its LiDAR points place the piece in the room
    chosen = [max(reference, key=lambda r: r['score'])]
    here = chosen[0].get('where')
    if here is not None:
        usable = [r for r in usable if r.get('where') is None or np.linalg.norm(np.subtract(r['where'], here)) <= reach]
    rest = [r for r in usable if r is not chosen[0]]
    best = chosen[0]['score']
    if os.environ.get('VIEW_PICK') == 'spread':
        return cover_views(chosen, rest, best, limit)
    while rest and len(chosen) < limit:
        def gain(r):
            angle = min(np.arccos(np.clip(np.dot(r['direction'], c['direction']), -1, 1)) for c in chosen)
            return r['score'] * (0.25 + 0.75 * min(1.0, angle / SPREAD))
        pick = max(rest, key=gain)
        if gain(pick) < 0.1 * best:          # what is left is far worse than the reference, or a repeat of it
            break
        chosen.append(pick)
        rest.remove(pick)
    return chosen
def write_geometry(folder, images, depths, k, poses, world_to_aligned, colours):
    """da3_output.npz and scene.glb as the fork reads them (run_inference_weighted.py, pose_align/*.py):

    pointmaps_sam3d  N x 3 x H x W  camera-space points of every photo, x right, y down, z forward, NaN = no depth
    depth            N x H x W      the same depth as plain z (0 = none); pose optimisation compares scene points to it
    intrinsics       N x 3 x 3      of the pointmap grid
    extrinsics       N x 4 x 4      world-to-camera, the world being the camera of photo 0
    image_files      N              photo names; the fork matches views by file stem and wants photo 0 first
    the depth model also writes `pointmaps` (H x W x 3 copies) and `process_res`; nothing reads them, so the copies
    are left out."""
    import trimesh
    folder.mkdir(parents=True, exist_ok=True)
    points = [camera_points(z, k) for z in depths]
    extrinsics = np.stack([np.linalg.inv(pose) @ poses[0] for pose in poses])
    np.savez(folder / 'da3_output.npz', depth=np.stack(depths), pointmaps_sam3d=np.stack(points).transpose(0, 3, 1, 2),
             extrinsics=extrinsics, intrinsics=np.stack([k] * len(depths)), image_files=np.array([str(path) for path in images]),
             process_res=max(depths[0].shape))
    alignment = world_to_aligned @ poses[0]                 # camera of photo 0 -> aligned frame
    cloud, colour = [], []
    for pose, local, rgb in zip(poses, points, colours):
        local, rgb = local[::CLOUD_STEP, ::CLOUD_STEP].reshape(-1, 3), rgb[::CLOUD_STEP, ::CLOUD_STEP].reshape(-1, 3)
        keep = np.isfinite(local[:, 2])
        to_aligned = world_to_aligned @ pose
        cloud.append(local[keep] @ to_aligned[:3, :3].T + to_aligned[:3, 3])
        colour.append(rgb[keep])
    scene = trimesh.Scene()
    scene.metadata['hf_alignment'] = alignment              # where Depth Anything 3's GLB export keeps it
    scene.add_geometry(trimesh.points.PointCloud(vertices=np.concatenate(cloud), colors=np.concatenate(colour)))
    scene.export(folder / 'scene.glb')
    return alignment, np.concatenate(cloud)
def prepare(job):
    """Rate every photo of one piece, choose views and write its scene folder."""
    capture, scene, out, transforms, instance, turns, limit, world_to_aligned, clutter = job
    number = instance['pass_index']
    name = f'obj{number:02d}'
    ratings = [r for r in (rate_view(capture, scene, transforms, instance, index, turns, clutter) for index in range(len(capture))) if r]
    chosen = choose_views(ratings, limit, MOVED + max(instance['gt_scales'][0], instance['gt_scales'][2]) / 2)
    entry = dict(pass_index=number, name=instance['file_identifier'], category=instance['category'], scene=name,
                 photos_with_mask=len(ratings), **({'roomplan_category': instance['roomplan_category']} if 'roomplan_category' in instance else {}))
    if chosen and max(r['score'] for r in chosen) < LEAST_SCORE:
        entry['skipped'] = f"its best photo rates {max(r['score'] for r in chosen):.3f}, under {LEAST_SCORE} (too little of it in the frame)"
        return entry
    if not chosen:
        entry['skipped'] = 'no photo shows enough of it (needs 8000 mask pixels with LiDAR depth under 30% of them)'
        covered = sum(r['covered'] > MOST_COVERED for r in ratings)
        if covered:
            entry['skipped'] += f'; clutter covers more than {MOST_COVERED:.0%} of it in {covered} photos'
        return entry
    for sub in ('images', 'object'):                         # nothing of an earlier, different choice may stay behind
        (out / 'scenes' / name / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / 'scenes' / name / sub).glob('*.[jp][pn]g'):
            old.unlink()
    width, height = transforms['w'], transforms['h']
    k = scaled(np.array([[transforms['fl_x'], 0, transforms['cx']], [0, transforms['fl_y'], transforms['cy']], [0, 0, 1]]), POINTMAP_SCALE)
    size = (int(width * POINTMAP_SCALE), int(height * POINTMAP_SCALE))
    images, depths, poses, colours, masks = [], [], [], [], []
    for order, view in enumerate(chosen):
        index = view['frame']
        target = out / 'scenes' / name / 'images' / f'{order}.jpg'
        shutil.copyfile(scene / 'images' / f'{index:04d}.jpg', target)
        photo = np.asarray(Image.open(target).convert('RGB'))
        mask, _ = piece_mask(scene, name, index, turns, clutter)                       # the mask the view was rated with
        rgba = np.dstack([photo * mask[..., None], mask.astype(np.uint8) * 255])       # like the fork's example masks
        Image.fromarray(rgba).save(out / 'scenes' / name / 'object' / f'{order}.png', compress_level=3)
        images.append(target)
        depths.append(lidar_depth(capture, index, turns, k, *size))
        poses.append(np.array(transforms['frames'][index]['transform_matrix']) @ OPENGL)
        colours.append(cv2.resize(photo, size, interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)
    alignment, _ = write_geometry(out / 'da3' / name, images, depths, k, poses, world_to_aligned, colours)
    # self-check of the conventions against RoomPlan: LiDAR points under the reference mask, taken to the world
    # through the matrices just written, must land in the piece's box
    under = camera_points(depths[0], k)[masks[0]]
    under = under[np.isfinite(under[:, 2])]
    world = np.linalg.inv(world_to_aligned) @ alignment
    local = (under @ world[:3, :3].T + world[:3, 3] - np.array(instance['obj_pose_world'])[:3, 3]) @ np.array(instance['obj_pose_world'])[:3, :3]
    entry['reference_lidar_in_box'] = float((np.abs(local) <= np.array(instance['gt_scales']) / 2 + 0.05).all(1).mean())
    turned = [np.degrees(np.arccos(np.clip(np.dot(view['direction'], chosen[0]['direction']), -1, 1))) for view in chosen]
    entry.update(frames=[view['frame'] for view in chosen], camera0_to_world=poses[0].tolist(),
                 views=[dict({key: view[key] for key in ('frame', 'pixels', 'inside', 'fill', 'lidar', 'covered', 'score', 'distance')},
                             degrees_from_reference=float(angle)) for view, angle in zip(chosen, turned)])
    return entry
def prepare_studio(job):
    """One piece from renders of it alone in the rebuilt room in place of photos, for a
    piece no photo shows whole. Same folders as prepare(); `frames` then counts those renders, not photos."""
    renders, out, instance, world_to_aligned = job
    number = instance['pass_index']
    name = f'obj{number:02d}'
    cameras = json.loads((renders / name / 'cameras.json').read_text())
    for sub in ('images', 'object'):
        (out / 'scenes' / name / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / 'scenes' / name / sub).glob('*.[jp][pn]g'):
            old.unlink()
    k = np.array(cameras['k_half'])
    images, depths, poses, colours, masks = [], [], [], [], []
    for order, view in enumerate(cameras['views']):
        target = out / 'scenes' / name / 'images' / f'{order}.jpg'
        shutil.copyfile(renders / name / f'{order}.jpg', target)
        photo = np.asarray(Image.open(target).convert('RGB'))
        mask = np.asarray(Image.open(renders / name / f'{order}_mask.png')) > 0
        Image.fromarray(np.dstack([photo * mask[..., None], mask.astype(np.uint8) * 255])).save(out / 'scenes' / name / 'object' / f'{order}.png', compress_level=3)
        depth = np.load(renders / name / f'{order}_depth.npy')
        images.append(target)
        depths.append(depth)
        poses.append(np.array(view['camera_to_world']))
        colours.append(cv2.resize(photo, depth.shape[::-1], interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize(mask.astype(np.uint8), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0)
    write_geometry(out / 'da3' / name, images, depths, k, poses, world_to_aligned, colours)
    under = camera_points(depths[0], k)[masks[0]]                # the same self-check as for photos
    under = under[np.isfinite(under[:, 2])]
    box = np.array(instance['obj_pose_world'])
    local = (under @ poses[0][:3, :3].T + poses[0][:3, 3] - box[:3, 3]) @ box[:3, :3]
    first = np.array(cameras['views'][0]['direction'])
    return dict(pass_index=number, name=instance['file_identifier'], category=instance['category'], scene=name, photos_with_mask=0,
                studio=str(renders / name), frames=list(range(len(images))), camera0_to_world=poses[0].tolist(),
                reference_lidar_in_box=float((np.abs(local) <= np.array(instance['gt_scales']) / 2 + 0.05).all(1).mean()),
                views=[dict(frame=order, pixels=int(view['pixels'] * cameras['width'] * cameras['height']), inside=1.0, fill=1.0, lidar=1.0,
                            score=view['pixels'], distance=view['distance'],
                            degrees_from_reference=float(np.degrees(np.arccos(np.clip(np.dot(view['direction'], first), -1, 1)))))
                       for order, view in enumerate(cameras['views'])])
def changed_inputs(before, entries):
    """Scene names (objNN) of the prepared pieces whose SAM 3D input is not the one the views.json written before
    describes - other photos, or masks of another size in the same photos (what cutting clutter out does) - or that had
    none: only these need the GPU stage again (sam3d_run.sh ONLY=...). The depth behind the pointmaps is not compared."""
    old = {entry['scene']: entry for entry in (before or {}).get('objects', [])}
    def inputs(entry):
        return entry.get('studio'), [(view['frame'], view['pixels']) for view in entry.get('views', [])]
    return [entry['scene'] for entry in entries if 'frames' in entry and (entry['scene'] not in old or inputs(old[entry['scene']]) != inputs(entry))]
def forget_runs(work, entries):
    """A piece that is not prepared any more (now skipped) loses the result SAM 3D made from its earlier input
    (runs.json): placement reads every runs.json result of a views.json piece, and there is no input left
    to measure that result against."""
    record = work / 'runs.json'
    if not record.is_file():
        return []
    runs = json.loads(record.read_text())
    stale = [entry['scene'] for entry in entries if 'skipped' in entry and entry['scene'] in runs]
    if stale:
        record.write_text(json.dumps({scene: row for scene, row in runs.items() if scene not in stale}, indent=1))
    return stale
def colours(out, entry):
    """A prepared piece's colours: three Lab colours (L 0-100, a and b about 0) of its mask pixels over its chosen
    photos and their shares, None when too few pixels."""
    folder = out / 'scenes' / entry['scene']
    pixels = []
    for image in sorted((folder / 'images').glob('*.jpg')):
        rgb = cv2.imread(str(image))[::4, ::4]
        mask = cv2.imread(str(folder / 'object' / f'{image.stem}.png'), cv2.IMREAD_UNCHANGED)[::4, ::4]
        inside = cv2.erode(((mask[..., 3] if mask.ndim == 3 else mask) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        pixels.append(cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)[inside].astype(np.float32))
    pixels = np.concatenate(pixels) if pixels else np.zeros((0, 3), np.float32)
    if len(pixels) < LOOK_LEAST:
        return None
    pixels[:, 0] *= 100 / 255
    pixels[:, 1:] -= 128
    cv2.setRNGSeed(0)
    _, label, centres = cv2.kmeans(pixels, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    return centres, np.bincount(label.ravel(), minlength=3) / len(label)
def colour_apart(one, other):
    """colours() of two pieces: each colour's distance to the other's nearest, weighted by its share, both ways."""
    apart = np.linalg.norm(one[0][:, None] - other[0][None], axis=2)
    return float(one[1] @ apart.min(1) + other[1] @ apart.min(0)) / 2
def look_alike(out, entries, instances):
    """--one-per-look: each prepared piece gets `look` (the scene name of the piece SAM 3D makes for its group of
    look-alikes, itself if it is made) and `generate`. Greedy: the piece with the best photos (mean view score) starts a
    group, every piece left of its category within LOOK_SIZE and LOOK_COLOUR of it joins."""
    by_pass = {i['pass_index']: i for i in instances}
    def sides(entry):
        size = np.array(by_pass[entry['pass_index']]['gt_scales'])            # by pass_index: instances can be added or removed
        return np.array([size[1], *sorted(size[[0, 2]])])
    ready = [entry for entry in entries if 'frames' in entry]
    colour = {entry['scene']: colours(out, entry) for entry in ready if entry['category'] in LOOK_CATEGORIES}
    left = sorted((entry for entry in ready if colour.get(entry['scene']) is not None),
                  key=lambda entry: -np.mean([view['score'] for view in entry['views']]))
    for entry in ready:
        entry['look'], entry['generate'] = entry['scene'], True
    while left:
        lead = left.pop(0)
        same = [entry for entry in left if entry['category'] == lead['category'] and np.abs(sides(entry) - sides(lead)).max() <= LOOK_SIZE
                and colour_apart(colour[entry['scene']], colour[lead['scene']]) <= LOOK_COLOUR]
        for entry in same:
            entry['look'], entry['generate'] = lead['scene'], False
            entry['look_distance'] = round(colour_apart(colour[entry['scene']], colour[lead['scene']]), 1)
        left = [entry for entry in left if all(entry is not other for other in same)]
def main_sam3d_scene():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, required=True, help='<capture>_mesh/ws_scene')
    parser.add_argument('--studio', type=Path, help='renders of the rebuilt room: prepare the pieces found there from those instead of photos')
    parser.add_argument('--bundle', type=Path, required=True, help='<capture>_960_rgbd SceneBundle (LiDAR depth)')
    parser.add_argument('--colmap', type=Path, required=True, help='<capture>_colmap_shared_960_opencv')
    parser.add_argument('--output', type=Path, required=True, help='<capture>_mesh/sam3d')
    parser.add_argument('--depth-dir', type=Path, help='dense depth set for the pointmaps instead of LiDAR')
    parser.add_argument('--views', type=int, default=8, help='photos per piece')
    parser.add_argument('--only', type=int, nargs='*', help='pass_index of the pieces to prepare (default: all)')
    parser.add_argument('--furniture-only', action='store_true', help='leave out what is built into the room (built_in.py): sinks, hobs, wall cupboards')
    parser.add_argument('--one-per-look', action='store_true', help='SAM 3D makes one piece of each group of look-alikes (same category, '
                        'RoomPlan size and colours): look_alike() fits it to the others')
    parser.add_argument('--clutter', type=Path, help='SAM 3 clutter masks (<scene>/masks_sam3/clutter): cut out of every piece mask, and photos where they cover much of the piece are rated down or left out')
    args = parser.parse_args()
    if args.clutter and not args.clutter.is_dir():
        parser.error(f'{args.clutter} is missing (run_mesh.sh stage sam3 writes it)')
    capture = Capture(args.bundle, args.colmap)
    capture.depth_dir = args.depth_dir
    transforms = json.loads((args.scene / 'transforms.json').read_text())
    turns = upright_turns(capture)
    assert turns == transforms['upright_turns'] and len(capture) == len(transforms['frames']), 'scene folder is of another capture'
    # SAM3D_FLOOR: the floor height an earlier run of this capture found (views.json floor_z); fit_room over every photo's
    # LiDAR is single-threaded and takes over two hours on a 5,000-photo capture
    floor = float(os.environ['SAM3D_FLOOR']) if os.environ.get('SAM3D_FLOOR') else fit_room(capture)[2]
    world_to_aligned = np.array([[1.0, 0, 0, 0], [0, 0, 1, -floor], [0, -1, 0, 0], [0, 0, 0, 1]])   # Y up, floor at y = 0
    instances = [i for i in transforms['instances'] if args.only is None or i['pass_index'] in args.only]
    if not instances:
        raise SystemExit(f'--only {args.only}: no such pass_index in {args.scene}/transforms.json')
    # what segment_furniture_sam3.py found each piece to be (its verdict(): SAM 3's word where most masks disagree with
    summary = args.scene / 'masks_sam3' / 'summary.json'
    found = json.loads(summary.read_text()).get('views', {}) if summary.is_file() else {}
    for number, instance in enumerate(instances):
        category = found.get(f"obj{instance['pass_index']:02d}", {}).get('category')
        if category and category != instance['category']:
            print(f"  obj{instance['pass_index']:02d} {instance['file_identifier']}: a {category} (RoomPlan: {instance['category']})")
            instances[number] = dict(instance, category=category, roomplan_category=instance['category'])
    if args.furniture_only:
        fixed = built_in(transforms['instances'], floor)
        instances = [i for i in instances if i['file_identifier'] not in fixed]
        print(f"  built in, not generated: {', '.join(fixed) or 'nothing'}")
    args.output.mkdir(parents=True, exist_ok=True)
    before = json.loads((args.output / 'views.json').read_text()) if (args.output / 'views.json').is_file() else None
    if args.studio:
        instances = [i for i in instances if (args.studio / f"obj{i['pass_index']:02d}" / 'cameras.json').is_file()]
        entries = [prepare_studio((args.studio, args.output, instance, world_to_aligned)) for instance in instances]
    else:
        with Pool(min(8, len(instances))) as pool:
            entries = pool.map(prepare, [(capture, args.scene, args.output, transforms, instance, turns, args.views, world_to_aligned, args.clutter)
                                         for instance in instances])
    if args.one_per_look and not args.studio:
        look_alike(args.output, entries, transforms['instances'])
    report = dict(scene=str(args.scene), world_to_aligned=world_to_aligned.tolist(), floor_z=float(floor),
                  ground_plane=[0.0, 1.0, 0.0, 0.0], mask_prompt='object', pointmap_scale=POINTMAP_SCALE,
                  clutter=str(args.clutter) if args.clutter else None, objects=entries)
    if args.only is not None and before is not None:              # --only: the other pieces' entries stay (sam3d_world reads them all)
        done_ = {e['pass_index'] for e in entries}
        report['objects'] = [e for e in before.get('objects', []) if e.get('pass_index') not in done_] + entries
    (args.output / 'views.json').write_text(json.dumps(report, indent=1))
    for entry in entries:
        if 'skipped' in entry:
            print(f"  {entry['scene']} {entry['name']:<16} SKIPPED: {entry['skipped']} ({entry['photos_with_mask']} photos with a mask)")
            continue
        views = ' '.join(f"{v['frame']}({v['pixels'] / (transforms['w'] * transforms['h']) * 100:.0f}%,{v['inside'] * 100:.0f}in,{v['degrees_from_reference']:.0f}deg"
                         + (f",{v['covered'] * 100:.0f}%clutter" if v.get('covered') else '') + ')' for v in entry['views'])
        shown = f"{len(entry['frames'])} studio renders" if 'studio' in entry else f"{len(entry['frames'])}/{entry['photos_with_mask']} photos"
        if not entry.get('generate', True):
            shown += f", looks like {entry['look']} (colour {entry['look_distance']}): not made, a copy of it"
        print(f"  {entry['scene']} {entry['name']:<16} {shown}, "
              f"{entry['reference_lidar_in_box'] * 100:.0f}% of the reference LiDAR points in the RoomPlan box: {views}")
    stale = forget_runs(args.output, entries)
    if stale:
        print(f"  not prepared any more, their earlier SAM 3D results dropped from runs.json: {' '.join(stale)}")
    changed = changed_inputs(before, entries)
    if before is not None:
        print(f"  input changed since the last views.json: {' '.join(changed) or 'none'}" + (f' (sam3d_run.sh ONLY="{" ".join(changed)}" STAGES="objects world" makes only these again)' if changed else ''))
    done = sum('frames' in entry for entry in entries)
    print(f'{done}/{len(entries)} pieces prepared for SAM 3D -> {args.output}')


POSES = dict(model='result_merged_scene.glb', optimized='result_merged_scene_optimized.glb', grounded='result_grounded.glb')
class ByPass(list):
    """transforms.json's instances in their order, but `instances[n]` is the one whose pass_index is n: a list position
    and a pass_index part ways once a piece is added (item_masks.py: a clock RoomPlan missed) or two RoomPlan boxes of one
    thing are merged (a lectern), and indexing by position then reads another piece or runs off the end."""
    def __init__(self, items):
        super().__init__(items)
        self._by = {item['pass_index']: item for item in items}

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return self._by[int(key)]
        return super().__getitem__(key)
def posed_mesh(path, to_world):
    """The mesh inside one of the fork's GLBs (whatever has faces; the scene's points are left behind), in the world."""
    import trimesh
    scene = trimesh.load(path, force='scene', process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        geometry = scene.geometry[key]
        if isinstance(geometry, trimesh.Trimesh) and len(geometry.faces):
            part = geometry.copy()
            part.apply_transform(to_world @ transform)
            parts.append(part)
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)
def measured_points(work, entry, erode=5, cut=None):
    """LiDAR points under the piece's masks in its chosen photos, in the world: what was actually measured of it.
    A few pixels along each mask's edge are left out; there LiDAR mixes the piece with what is behind it. `cut`: per
    photo a mask in the photo's orientation, any size (or None), of pixels to leave out as well - the jacket a chair's
    masks include."""
    data = np.load(work / 'da3' / entry['scene'] / 'da3_output.npz')
    first = np.array(entry['camera0_to_world'])
    cloud = []
    for order, (points, extrinsic) in enumerate(zip(data['pointmaps_sam3d'], data['extrinsics'])):
        mask = np.asarray(Image.open(work / 'scenes' / entry['scene'] / 'object' / f'{order}.png'))[..., 3]
        mask = cv2.resize(mask, points.shape[:0:-1], interpolation=cv2.INTER_NEAREST)
        mask = cv2.erode(mask, np.ones((erode, erode), np.uint8)) > 0
        if cut is not None and order < len(cut) and cut[order] is not None:
            mask &= cv2.resize(cut[order].astype(np.uint8), points.shape[:0:-1], interpolation=cv2.INTER_NEAREST) == 0
        local = points[:, mask].T
        to_world = first @ np.linalg.inv(extrinsic)
        cloud.append(local[np.isfinite(local[:, 2])] @ to_world[:3, :3].T + to_world[:3, 3])
    cloud = np.concatenate(cloud)
    return cloud[np.random.default_rng(0).choice(len(cloud), min(len(cloud), 50000), replace=False)]   # plenty for a median
def caster(mesh):
    """Open3D's CPU ray caster on a mesh: exact distances to its surface and views of it without a GPU."""
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)), o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return scene
def measure(mesh, instance, cloud):
    """A mesh against the two things known about the piece: its RoomPlan box (extent ratio per box axis, centre offset
    in metres, and the same fits/does-not-fit verdict as `mesh_pipeline.py compose`) and the LiDAR points measured on
    it (median distance from those points to the mesh surface, and the share of them within 3 cm)."""
    import open3d as o3d
    _, ratio, offset = box_fit(np.asarray(mesh.vertices), instance)
    limit = np.maximum(0.12, 0.2 * np.array(instance['gt_scales']))
    distance = caster(mesh).compute_distance(o3d.core.Tensor(cloud.astype(np.float32))).numpy() if len(cloud) else np.array([np.nan])
    return dict(extent_ratio=ratio.round(2).tolist(), centre_offset_m=offset.round(3).tolist(),
                fits_box=bool(((ratio > 0.75) & (ratio < 1.3) & (np.abs(offset) < limit)).all()),
                lidar_median_m=round(float(np.median(distance)), 3), lidar_within_3cm=round(float((distance < 0.03).mean()), 3),
                faces=int(len(mesh.faces)))
def shade(mesh, k, pose, width, height):
    """A mesh as one photo's camera sees it (CPU ray casting): brightness by how squarely each surface faces the
    camera, 0 where the mesh is not in the way."""
    import open3d as o3d
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(k), o3d.core.Tensor(np.linalg.inv(pose)), width, height)
    hit = caster(mesh).cast_rays(rays)
    direction = rays.numpy()[..., 3:]
    facing = np.abs((hit['primitive_normals'].numpy() * direction).sum(-1)) / np.linalg.norm(direction, axis=-1)
    return np.where(np.isfinite(hit['t_hit'].numpy()), 0.3 + 0.7 * facing, 0)
def panel(photo, mask, instance, k, pose, mesh, label):
    """One photo with the piece's mask outline (red), its RoomPlan box (yellow) and, if given, a mesh drawn over it."""
    picture = photo.copy()
    height, width = picture.shape[:2]
    if mesh is not None:
        light = shade(mesh, k, pose, width, height)[..., None]
        picture = np.where(light > 0, picture * 0.3 + np.array([70, 215, 255]) * light * 0.7, picture).astype(np.uint8)
    outline, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(picture, outline, -1, (255, 40, 40), 2)
    box, size = np.array(instance['obj_pose_world']), np.array(instance['gt_scales'])
    corners = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * size @ box[:3, :3].T + box[:3, 3]
    local = (corners - pose[:3, 3]) @ pose[:3, :3]
    for a in range(8):
        for b in range(a + 1, 8):
            start, end = local[a], local[b]
            if bin(a ^ b).count('1') != 1 or max(start[2], end[2]) < 0.05:
                continue
            if min(start[2], end[2]) < 0.05:                    # cut the edge where it passes behind the camera
                near, far = (start, end) if start[2] < end[2] else (end, start)
                cut = far + (near - far) * (far[2] - 0.05) / (far[2] - near[2])
                start, end = far, cut
            ends = [(point[:2] / point[2] * [k[0, 0], k[1, 1]] + k[:2, 2]).clip(-10000, 10000) for point in (start, end)]
            cv2.line(picture, tuple(int(value) for value in ends[0]), tuple(int(value) for value in ends[1]), (255, 230, 0), 2)
    cv2.rectangle(picture, (0, 0), (width, 30), (0, 0, 0), -1)
    cv2.putText(picture, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return picture
def main_sam3d_world():
    import trimesh
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True, help='<capture>_mesh/sam3d (views.json, runs.json)')
    parser.add_argument('--scene', type=Path, required=True, help='<capture>_mesh/ws_scene')
    parser.add_argument('--recon', type=Path, required=True, help='output: objNN/mesh_world.glb per piece')
    parser.add_argument('--pose', choices=list(POSES), default='model', help='which of the fork\'s poses is exported')
    parser.add_argument('--compare', type=Path, help='meshes these replace (objNN/mesh_world.glb), measured the same way')
    parser.add_argument('--compare-name', default='WorldSculpt')
    parser.add_argument('--report', type=Path, required=True, help='output: measurements of every piece as JSON')
    parser.add_argument('--overlays', type=Path, required=True, help='output folder: each exported mesh drawn into two photos')
    args = parser.parse_args()
    prepared = json.loads((args.work / 'views.json').read_text())
    runs = json.loads((args.work / 'runs.json').read_text()) if (args.work / 'runs.json').is_file() else {}
    transforms = json.loads((args.scene / 'transforms.json').read_text())
    to_world = np.linalg.inv(np.array(prepared['world_to_aligned']))
    k = np.array([[transforms['fl_x'], 0, transforms['cx']], [0, transforms['fl_y'], transforms['cy']], [0, 0, 1]])
    half = k.copy()                                             # overlays are drawn at half the photo's size
    half[:2] *= 0.5
    half[:2, 2] = (k[:2, 2] + 0.5) * 0.5 - 0.5
    args.overlays.mkdir(parents=True, exist_ok=True)
    report = dict(pose=args.pose, compare=args.compare_name if args.compare else None, objects=[])
    for entry in prepared['objects']:
        instance = ByPass(transforms['instances'])[entry['pass_index']]
        row = dict(scene=entry['scene'], name=entry['name'], category=entry['category'], box_m=np.round(instance['gt_scales'], 2).tolist(),
                   photos_with_mask=entry['photos_with_mask'], frames=entry.get('frames', []))
        report['objects'].append(row)
        if 'skipped' in entry:
            row['status'] = f"not prepared: {entry['skipped']}"
            continue
        cloud = measured_points(args.work, entry)
        row['lidar_points'] = int(len(cloud))
        other = None
        if args.compare and (args.compare / entry['scene'] / 'mesh_world.glb').is_file():
            other = trimesh.load(args.compare / entry['scene'] / 'mesh_world.glb', force='mesh', process=False)
            row[args.compare_name] = measure(other, instance, cloud)
        run = runs.get(entry['scene'], {})
        row.update({key: run[key] for key in ('seconds', 'peak_allocated_gib', 'error') if key in run})
        meshes = {}
        for pose, file in POSES.items():
            path = Path(run.get('output', '')) / file
            if run.get('output') and path.is_file():
                meshes[pose] = posed_mesh(path, to_world)
                if meshes[pose] is not None:
                    row[pose] = measure(meshes[pose], instance, cloud)
        mesh = meshes.get(args.pose)
        if mesh is None:
            row['status'] = 'not reconstructed' if not run else f"no {args.pose} pose in {run.get('output', 'the run')}"
            continue
        target = args.recon / entry['scene'] / 'mesh_world.glb'
        target.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(target)
        row.update(status='ok', mesh=str(target), coloured=mesh.visual.kind, overlays=[])
        # two photos: the reference view and the chosen view that looks from the most different direction
        far = max(range(len(entry['views'])), key=lambda order: entry['views'][order]['degrees_from_reference'])
        for order in dict.fromkeys([0, far]):
            frame = entry['frames'][order]
            photo = cv2.resize(np.asarray(Image.open(args.scene / 'images' / f'{frame:04d}.jpg').convert('RGB')), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(np.asarray(Image.open(args.work / 'scenes' / entry['scene'] / 'object' / f'{order}.png'))[..., 3], photo.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            pose = np.array(transforms['frames'][frame]['transform_matrix']) @ OPENGL
            panels = [panel(photo, mask, instance, half, pose, None, f"{entry['name']}  photo {frame}  (input {order})"),
                      panel(photo, mask, instance, half, pose, mesh, f'SAM 3D, {args.pose} pose')]
            if other is not None:
                panels.append(panel(photo, mask, instance, half, pose, other, args.compare_name))
            path = args.overlays / f"{entry['scene']}_{entry['name']}_photo{frame:04d}.jpg"
            Image.fromarray(np.hstack(panels)).save(path, quality=90)
            row['overlays'].append(str(path))
    args.report.write_text(json.dumps(report, indent=1))

    def line(label, m):
        return (f"    {label:<22} box extent x{m['extent_ratio'][0]:.2f} x{m['extent_ratio'][1]:.2f} x{m['extent_ratio'][2]:.2f}, centre off "
                f"{m['centre_offset_m'][0] * 100:+.0f} {m['centre_offset_m'][1] * 100:+.0f} {m['centre_offset_m'][2] * 100:+.0f} cm, "
                f"{'fits' if m['fits_box'] else 'does NOT fit'}; LiDAR median {m['lidar_median_m'] * 100:.1f} cm, {m['lidar_within_3cm'] * 100:.0f}% within 3 cm")
    for row in report['objects']:
        print(f"  {row['scene']} {row['name']:<16} {row['status']}" + (f", photos {row['frames']}" if row['frames'] else ''))
        for pose in POSES:
            if pose in row:
                print(line(f"SAM 3D {pose}{' *' if pose == args.pose else ''}", row[pose]))
        if args.compare_name in row:
            print(line(args.compare_name, row[args.compare_name]))
    done = [row for row in report['objects'] if row['status'] == 'ok']
    fits = sum(row[args.pose]['fits_box'] for row in done)
    print(f"{len(done)}/{len(report['objects'])} pieces exported ({args.pose} pose, * above), {fits} fit their RoomPlan box -> {args.recon}; report {args.report}")


COMMANDS = {'sam3d_scene': main_sam3d_scene, 'sam3d_world': main_sam3d_world}


def main():
    """python -m dulleobang_ai.sam3d COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
