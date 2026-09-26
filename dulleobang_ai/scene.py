"""Stage 1, capture: the scene folder of a capture: upright photos, camera poses and the RoomPlan furniture boxes as
instances with their LiDAR labels.

    python -m dulleobang_ai.scene mesh_pipeline scene --bundle B --colmap C --output SCENE
"""
from multiprocessing import Pool
from pathlib import Path
import argparse
import json
import os
import sys

from PIL import Image
import cv2
import numpy as np


ARKIT_TO_WORLD = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])
BOX_MARGIN = 0.03   # metres added around a RoomPlan box when deciding what belongs to the furniture
class Capture:
    """SceneBundle (the capture command's bundle) plus the raw capture folder it came from."""

    def __init__(self, bundle, colmap):
        self.bundle, self.colmap = Path(bundle), Path(colmap)
        self.rows = json.loads((self.bundle / 'capture/frames.json').read_text())
        self.poses = np.load(self.bundle / 'capture/device_poses.npy')        # N x 4 x 4, OpenCV camera-to-world
        self.intrinsics = np.load(self.bundle / 'capture/intrinsics.npy')    # N x 3 x 3 at 960x720, per frame
        self.raw = Path(json.loads((self.bundle / 'scene.json').read_text())['source'])
        self.shared = np.median(self.intrinsics, axis=0)                     # camera of the rectified photos
        self.roomplan = json.loads((self.raw / 'roomplan_structure.json').read_text())

    def __len__(self):
        return len(self.rows)

    def photo(self, index):
        """Photo rectified to the shared camera, 960x720 RGB."""
        return np.asarray(Image.open(self.colmap / 'images' / f'{index:06d}.png').convert('RGB'))

    def original(self, index):
        """The photo as shot (1920x1440 RGB) and its own intrinsics; sharper than the 960x720 rectified copy."""
        rgb = np.asarray(Image.open(self.raw / 'frames' / f'{index:06d}.jpg').convert('RGB'))
        return rgb, to_full(self.intrinsics[index], rgb.shape[1] / 960)

    depth_dir = None      # a dense depth set in the same format instead of LiDAR

    def depth(self, index):
        """LiDAR depth in metres (0 where unreliable) and its intrinsics at depth resolution."""
        if self.depth_dir:
            depth = np.asarray(Image.open(self.depth_dir / 'depth' / f'{index:06d}.png'), dtype=np.float32) * 0.001
            confidence = np.asarray(Image.open(self.depth_dir / 'confidence' / f'{index:06d}.png'))
        else:
            depth = np.asarray(Image.open(self.bundle / 'capture' / self.rows[index]['depth']), dtype=np.float32) * 0.001
            confidence = np.asarray(Image.open(self.bundle / 'capture' / self.rows[index]['confidence']))
        depth = np.where((confidence >= 1) & (depth > 0.2) & (depth < 6), depth, 0)
        height, width = depth.shape
        k = self.intrinsics[index].copy()
        sx, sy = width / 960, height / 720
        k[0, 0] *= sx
        k[1, 1] *= sy
        k[0, 2] = (k[0, 2] + 0.5) * sx - 0.5
        k[1, 2] = (k[1, 2] + 0.5) * sy - 0.5
        return depth, k
def furniture(roomplan):
    """RoomPlan furniture as oriented boxes in the world frame: pose (4x4, columns = width, height, depth axes) and sizes."""
    items, counts = [], {}
    for entry in roomplan['objects']:
        yaw = np.radians(entry['rotation']['yaw'])
        rotation = ARKIT_TO_WORLD @ np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = ARKIT_TO_WORLD @ np.array([entry['position'][axis] for axis in 'xyz'])
        size = np.array([entry['dimensions'][key] for key in ('width', 'height', 'depth')])
        counts[entry['category']] = counts.get(entry['category'], 0) + 1
        items.append(dict(name=f"{entry['category']}_{counts[entry['category']]}", category=entry['category'],
                          roomplan_id=entry['objectId'], pose=pose, size=size))
    return items
def box_corners(item, margin=0.0):
    signs = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    return (signs * (item['size'] + 2 * margin)) @ item['pose'][:3, :3].T + item['pose'][:3, 3]
def back_project(depth, k, pose):
    """World points of a depth map (H x W x 3); invalid pixels become NaN."""
    height, width = depth.shape
    v, u = np.mgrid[:height, :width]
    z = np.where(depth > 0, depth, np.nan)
    local = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], axis=-1)
    return local @ pose[:3, :3].T + pose[:3, 3]
FLAT_TOP = {'table', 'storage', 'sink', 'stove', 'oven', 'dishwasher', 'washerDryer', 'refrigerator', 'bathtub', 'toilet'}
def fit_tops(capture, items, step=3):
    """Measured height of each flat-topped piece (table, cabinet, ...), replacing RoomPlan's box top.

    RoomPlan box heights are off by a few centimetres. Following the v1.2 plan, the top is the highest 2 cm layer of
    LiDAR points near the box top that covers at least 35% of the footprint; a cup or laptop is too small to count."""
    clouds = [back_project(*capture.depth(index), capture.poses[index]).reshape(-1, 3) for index in range(0, len(capture), step)]
    cloud = np.concatenate(clouds)
    cloud = cloud[np.isfinite(cloud[:, 0])]
    for item in items:
        item['top'] = item['size'][1] / 2
        if item['category'] not in FLAT_TOP:
            continue
        local = (cloud - item['pose'][:3, 3]) @ item['pose'][:3, :3]
        half = item['size'] / 2
        near = (np.abs(local[:, 0]) <= half[0]) & (np.abs(local[:, 2]) <= half[2]) & (local[:, 1] > half[1] - 0.25) & (local[:, 1] < half[1] + 0.20)
        cells_total = max(1, int(np.ceil(item['size'][0] / 0.03) * np.ceil(item['size'][2] / 0.03)))
        for height in np.arange(half[1] + 0.19, half[1] - 0.25, -0.01):
            layer = near & (np.abs(local[:, 1] - height) <= 0.01)
            cells = len(np.unique(np.floor(local[layer][:, [0, 2]] / 0.03).astype(int), axis=0)) if layer.any() else 0
            if cells >= 0.35 * cells_total:
                item['top'] = float(height)
                break
    return items
CLUTTER = -2   # label of things standing on a flat-topped piece (cups, laptops, an arm resting on the table)
def label_map(points, items):
    """Which piece of furniture each depth pixel belongs to (-1 = none, CLUTTER = on top of a flat-topped piece).

    Inside a box the pixel belongs to that piece, and the smallest box wins where boxes overlap (a chair pushed under
    a table). Two rules from the v1.2 plan override that for flat-topped pieces: the top surface itself always belongs
    to the piece, and whatever stands on the top (cups, laptops) belongs to nothing and is thereby removed."""
    labels = np.full(points.shape[:2], -1, dtype=np.int16)
    volume = np.full(points.shape[:2], np.inf)
    owned = np.zeros(points.shape[:2], dtype=bool)        # decided by a top-surface rule; boxes may not change it
    locals_ = [(points - item['pose'][:3, 3]) @ item['pose'][:3, :3] for item in items]
    for index, (item, local) in enumerate(zip(items, locals_)):
        if item['category'] not in FLAT_TOP:
            continue
        footprint = (np.abs(local[..., 0]) <= item['size'][0] / 2 + BOX_MARGIN) & (np.abs(local[..., 2]) <= item['size'][2] / 2 + BOX_MARGIN)
        surface = footprint & (local[..., 1] > item['top'] - 0.05) & (local[..., 1] <= item['top'] + 0.012)
        clutter = footprint & (local[..., 1] > item['top'] + 0.012) & (local[..., 1] < item['top'] + 0.60)
        labels[surface & ~owned] = index
        labels[clutter & ~owned] = CLUTTER
        owned |= surface | clutter
    for index, (item, local) in enumerate(zip(items, locals_)):
        half = item['size'] / 2 + BOX_MARGIN
        # the lowest 4 cm are left out: floor points under a box are within LiDAR noise of its bottom face
        inside = (np.abs(local[..., 0]) <= half[0]) & (np.abs(local[..., 2]) <= half[2]) & (local[..., 1] >= -item['size'][1] / 2 + 0.04) & (local[..., 1] <= item['top'] + 0.012)
        smaller = inside & ~owned & (item['size'].prod() < volume)
        labels[smaller] = index
        volume[smaller] = item['size'].prod()
    return labels
TURN = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])   # camera axes after the image is turned a quarter clockwise
def upright_turns(capture):
    """Clockwise quarter turns that bring the photos upright. The sensor is landscape, the phone is usually held in
    portrait, and the image models downstream were trained on upright pictures."""
    up = (capture.poses[:, :3, :3].transpose(0, 2, 1) @ np.array([0, 0, 1.0])).mean(0)    # world up in camera axes
    return int(np.rint(-np.degrees(np.arctan2(up[0], -up[1])) / 90)) % 4
def turn_camera(k, pose, width, height, turns):
    """Intrinsics, camera-to-world pose and size of a camera whose image was turned `turns` quarters clockwise."""
    k, pose = k.copy(), pose.copy()
    for _ in range(turns):
        k = np.array([[k[1, 1], 0, height - 1 - k[1, 2]], [0, k[0, 0], k[0, 2]], [0, 0, 1.0]])
        pose[:3, :3] = pose[:3, :3] @ TURN.T
        width, height = height, width
    return k, pose, width, height
def _rectify_full(job):
    """Original 1920x1440 photo resampled to the shared camera, so one set of intrinsics describes every frame."""
    source, target, k, shared, turns = job
    rgb = np.asarray(Image.open(source).convert('RGB'))
    height, width = rgb.shape[:2]
    yy, xx = np.mgrid[:height, :width]
    map_x = ((xx - shared[0, 2]) * k[0, 0] / shared[0, 0] + k[0, 2]).astype(np.float32)
    map_y = ((yy - shared[1, 2]) * k[1, 1] / shared[1, 1] + k[1, 2]).astype(np.float32)
    rectified = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Image.fromarray(np.rot90(rectified, -turns)).save(target, quality=95)
def to_full(k, scale=2):
    """Intrinsics of the 960x720 bundle scaled to the 1920x1440 originals (pixel-centre convention)."""
    full = k.copy()
    full[:2] *= scale
    full[0, 2] = (k[0, 2] + 0.5) * scale - 0.5
    full[1, 2] = (k[1, 2] + 0.5) * scale - 0.5
    return full
def bilinear(image, u, v):
    """Colours of an image at fractional pixel positions (callers keep u, v at least one pixel inside)."""
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = (u - u0)[:, None], (v - v0)[:, None]
    top = image[v0, u0] * (1 - fu) + image[v0, u0 + 1] * fu
    bottom = image[v0 + 1, u0] * (1 - fu) + image[v0 + 1, u0 + 1] * fu
    return top * (1 - fv) + bottom * fv
def command_scene(args):
    capture = Capture(args.bundle, args.colmap)
    items = fit_tops(capture, furniture(capture.roomplan))
    out = args.output
    (out / 'images').mkdir(parents=True, exist_ok=True)
    turns = upright_turns(capture)
    shared = to_full(capture.shared)
    jobs = [(capture.raw / 'frames' / f'{index:06d}.jpg', out / 'images' / f'{index:04d}.jpg', to_full(capture.intrinsics[index]), shared, turns)
            for index in range(len(capture))]
    with Pool(16) as pool:
        pool.map(_rectify_full, jobs, chunksize=4)

    labels_dir = out / 'labels'
    labels_dir.mkdir(exist_ok=True)
    for index in range(len(capture)):
        depth, k = capture.depth(index)
        np.save(labels_dir / f'{index:04d}.npy', label_map(back_project(depth, k, capture.poses[index]), items))

    instances = []
    for number, item in enumerate(items):
        corners = box_corners(item)
        instances.append(dict(pass_index=number, file_identifier=item['name'], category=item['category'],
                              roomplan_id=item['roomplan_id'], aabb_world=[corners.min(0).tolist(), corners.max(0).tolist()],
                              center_world=item['pose'][:3, 3].tolist(), gt_scales=item['size'].tolist(),
                              obj_pose_world=item['pose'].tolist(), views=0, top=item['top'],
                              fitted_top_offset=round(item['top'] - item['size'][1] / 2, 3)))
    frames = []
    for index in range(len(capture)):
        k, pose, width, height = turn_camera(shared, capture.poses[index], 1920, 1440, turns)
        frames.append(dict(file_path=f'images/{index:04d}.jpg', transform_matrix=(pose @ OPENGL).tolist()))
    transforms = dict(camera_model='OPENGL', w=width, h=height, fl_x=float(k[0, 0]), fl_y=float(k[1, 1]), cx=float(k[0, 2]), cy=float(k[1, 2]),
                      upright_turns=turns, frames=frames, instances=instances)
    (out / 'transforms.json').write_text(json.dumps(transforms, indent=1))
    for instance in instances:
        print(f"  obj{instance['pass_index']:02d} {instance['file_identifier']:<16} top {instance['fitted_top_offset'] * 100:+.0f} cm vs RoomPlan")
    print(f'{len(capture)} frames ({width}x{height}, turned {turns * 90} deg), {len(instances)} furniture instances -> {out}')
def blocking_boxes(items, margin=0.06):
    """Volumes no photo can look through: every piece of furniture as its RoomPlan box, slightly enlarged.

    A table blocks only as its top slab, because the floor under a table is seen between its legs and is real data.
    Returned as (pose, half sizes) with the box centred on the pose."""
    boxes = []
    for item in items:
        pose, half = item['pose'].copy(), item['size'] / 2 + margin
        if item['category'] == 'table':
            pose[:3, 3] += pose[:3, 1] * (item['top'] - 0.04)       # centre of a slab from 10 cm below the top to 2 cm above
            half = np.array([half[0], 0.06, half[2]])
        boxes.append((pose, half))
    return boxes
def ray_blocked(origin, targets, boxes):
    """Whether the straight line from `origin` to each target passes through one of the boxes."""
    blocked = np.zeros(len(targets), dtype=bool)
    for pose, half in boxes:
        start = (origin - pose[:3, 3]) @ pose[:3, :3]
        step = (targets - pose[:3, 3]) @ pose[:3, :3] - start
        step = np.where(np.abs(step) < 1e-9, 1e-9, step)
        near, far = (-half - start) / step, (half - start) / step
        enter, leave = np.minimum(near, far).max(1), np.maximum(near, far).min(1)
        blocked |= (enter < leave) & (leave > 0) & (enter < 1)
    return blocked
def plane_photos(capture):
    """The photos that colour the shell's planes: every PLANE_EVERY-th, without those photo_check.py found off the room"""
    from .util import skipped
    left_out = skipped() if os.environ.get('MESH_SKIP_PHOTOS') or os.environ.get('MESH_SKIP_EXTRA') else set()
    return [index for index in range(0, len(capture), PLANE_EVERY) if index not in left_out]
CLEAR_STANDING = os.environ.get('SHELL_CLEAR', '1') == '1'
ONE_SIDE = os.environ.get('SHELL_ONE_SIDE', '1') == '1'
PLANE_EVERY = int(os.environ.get('SHELL_PHOTO_EVERY', os.environ.get('MESH_PHOTO_EVERY', '1')))   # every n-th photo colours the shell's planes (photo_skip.py)
ON_SURFACE_BEHIND = 0.15
NO_RETURN_UNSEEN = os.environ.get('SHELL_NO_RETURN', '1') == '1'
BEYOND = 0.30       # metres behind a wall a LiDAR return means an opening there (sample_plane with `side`), not glass outside SAM 3's masks
SILENT_DARK = 70    # mean RGB below which a pixel without LiDAR return is taken for something black in front, not the surface
def sample_plane(capture, origin, across, up, texel, occluders=None, boxes=(), on_surface=False, side=None):
    """Colour a rectangle (origin + a*across + b*up) from the photos that really see it.

    A photo sees a texel unless something is in the way: a furniture box on the line of sight, a LiDAR return clearly
    nearer than the surface, or a pixel the segmentation stage marked as furniture, a person or a loose thing
    (`occluders`, optional folder). A return farther away (glass, a mirror) or none at all still shows the surface.
    What all that misses (a leg, a sleeve) is caught by disagreement: a first, coarse pass finds the colour most
    photos agree on for each patch of the surface, and a photo that shows something else there counts for almost
    nothing there. Disagreement only shifts weight between photos; it never leaves a texel empty.
    Colours come from the original 1920x1440 photos in two bands. The coarse band (overall colour) is averaged over
    all photos, which evens out exposure differences; the fine band (detail) comes almost only from the closest, most
    frontal photo, because averaging detail over photos with centimetre pose errors blurs it.
    With `side` (the room's side of the surface, a unit vector) only photos taken on that side count: a wall between
    bathroom. A return farther than BEYOND behind the surface is an opening (a door left open: that wall carried the
    room behind it) unless SAM 3 calls it glass; with `side` that pixel shows not the surface.
    With `on_surface` a texel counts only where LiDAR returns at the surface or at most ON_SURFACE_BEHIND behind it (a
    furniture face: a box's flat face stands for a shelf's front or a bed's duvet; farther away is the floor or the wall
    behind a box RoomPlan made too large, not glass).
    Returns the texture (rows from the top) and the mask of texels no photo saw."""
    normal = np.cross(across, up)
    normal /= np.linalg.norm(normal)
    glass = None
    if NO_RETURN_UNSEEN and occluders is not None:
        glass = Path(occluders).parent.parent / 'masks_sam3/glass'
        glass = glass if glass.is_dir() else None
    corners = origin + np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]) @ np.array([across, up])
    shared = capture.shared

    def grid(size):
        width = max(2, int(round(np.linalg.norm(across) / size)))
        height = max(2, int(round(np.linalg.norm(up) / size)))
        a, b = (np.arange(width) + 0.5) / width, 1 - (np.arange(height) + 0.5) / height
        return width, height, (origin + a[None, :, None] * across + b[:, None, None] * up).reshape(-1, 3)

    def observe(index, flat):
        """Texels of `flat` this photo sees, with their colour, coarse-band colour, weight and photo position."""
        pose = capture.poses[index]
        if ((corners - pose[:3, 3]) @ pose[:3, 2]).max() < 0.25:      # the whole rectangle is behind this camera
            return None
        if side is not None and (pose[:3, 3] - origin) @ side < 0.05:   # taken from the other side of the surface
            return None
        local = (flat - pose[:3, 3]) @ pose[:3, :3]
        z = local[:, 2]
        depth, k = capture.depth(index)
        safe = np.maximum(z, 1e-6)
        u = np.rint(local[:, 0] / safe * k[0, 0] + k[0, 2]).astype(int)
        v = np.rint(local[:, 1] / safe * k[1, 1] + k[1, 2]).astype(int)
        seen = np.flatnonzero((z > 0.25) & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0]))
        if not len(seen):
            return None
        nearest = cv2.erode(np.where(depth > 0, depth, np.inf).astype(np.float32), np.ones((3, 3), np.uint8))   # closest return around each pixel
        seen = seen[nearest[v[seen], u[seen]] > z[seen] - (0.05 + 0.02 * z[seen])]
        silent = None
        if glass is not None:
            pane = glass / f'{index:04d}.png'
            pane = np.asarray(Image.open(pane)) > 0 if pane.is_file() else np.zeros((720, 960), bool)
            gu = np.rint(local[seen, 0] / z[seen] * shared[0, 0] + shared[0, 2]).astype(int).clip(0, 959)
            gv = np.rint(local[seen, 1] / z[seen] * shared[1, 1] + shared[1, 2]).astype(int).clip(0, 719)
            silent = ~np.isfinite(nearest[v[seen], u[seen]]) & ~pane[gv, gu]
            if side is not None:
                beyond = (depth[v[seen], u[seen]] - z[seen] > BEYOND) & ~pane[gv, gu]
                seen, silent = seen[~beyond], silent[~beyond]
        if on_surface:
            behind = depth[v[seen], u[seen]] - z[seen]
            keep = (behind > -0.05 - 0.02 * z[seen]) & (behind < ON_SURFACE_BEHIND)
            seen, silent = seen[keep], (silent[keep] if silent is not None else None)
        free = np.ones((720, 960), dtype=bool)
        if occluders is not None and (occluders / f'{index:04d}.png').is_file():
            free = np.asarray(Image.open(occluders / f'{index:04d}.png')) == 0
            ru = np.rint(local[seen, 0] / z[seen] * shared[0, 0] + shared[0, 2]).astype(int)
            rv = np.rint(local[seen, 1] / z[seen] * shared[1, 1] + shared[1, 2]).astype(int)
            keep = free[rv.clip(0, 719), ru.clip(0, 959)]
            seen, silent = seen[keep], (silent[keep] if silent is not None else None)
        keep = ~ray_blocked(pose[:3, 3], flat[seen], boxes)
        seen, silent = seen[keep], (silent[keep] if silent is not None else None)
        if not len(seen):
            return None
        photo, full = capture.original(index)
        rows, columns = photo.shape[:2]
        pu = local[seen, 0] / z[seen] * full[0, 0] + full[0, 2]
        pv = local[seen, 1] / z[seen] * full[1, 1] + full[1, 2]
        ok = (pu >= 4) & (pu < columns - 5) & (pv >= 4) & (pv < rows - 5)
        target, pu, pv = seen[ok], pu[ok], pv[ok]
        if silent is not None:
            dark = bilinear(photo, pu, pv).mean(1) < SILENT_DARK
            keep = ~(silent[ok] & dark)
            target, pu, pv = target[keep], pu[keep], pv[keep]
        # coarse band of this photo: a quarter-size blur that ignores occluder pixels
        small = cv2.resize(photo, (columns // 4, rows // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
        keep = cv2.resize(free.astype(np.float32), (columns // 4, rows // 4), interpolation=cv2.INTER_AREA)
        low = cv2.GaussianBlur(small * keep[..., None], (0, 0), 8) / np.maximum(cv2.GaussianBlur(keep, (0, 0), 8), 1e-3)[..., None]
        colour_low = bilinear(low, ((pu - 1.5) / 4).clip(0, low.shape[1] - 1.001), ((pv - 1.5) / 4).clip(0, low.shape[0] - 1.001))
        ray = flat[target] - pose[:3, 3]
        facing = np.abs(ray @ normal) / np.linalg.norm(ray, axis=1)
        feather = (np.minimum(np.minimum(pu, columns - 1 - pu), np.minimum(pv, rows - 1 - pv)) / (0.12 * rows)).clip(0.02, 1)
        # a photo is sharpest where it is close and frontal, and its border is softer; grazing photos are also the ones a
        # centimetre of error in the plane shifts by many centimetres, so they hardly count
        gain = facing ** 2 * np.clip((facing - 0.2) / 0.2, 1e-3, 1) * feather / z[target]
        return target, photo, pu, pv, colour_low, gain

    # First pass, 3 cm patches: what colour do most photos agree on, and how far is each photo from it there?
    coarse_width, coarse_height, coarse_flat = grid(0.03)
    seen_colour = np.full((len(capture), len(coarse_flat), 3), np.nan, dtype=np.float32)
    for index in plane_photos(capture):
        found = observe(index, coarse_flat)
        if found is not None:
            seen_colour[index, found[0]] = np.log(found[4] + 8)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                         # patches no photo sees are all NaN
        difference = seen_colour - np.nanmedian(seen_colour, axis=0)
        difference -= np.nanmedian(difference, axis=1, keepdims=True)           # each photo's own exposure and white balance
    # 1 where a photo agrees, falling to ~0 once it is a third brighter or darker than what the others see
    trust = np.exp(-(np.nan_to_num(np.abs(difference).max(-1), nan=0.0) / 0.15) ** 2).reshape(len(capture), coarse_height, coarse_width)
    trust = np.stack([cv2.GaussianBlur(photo, (0, 0), 1.5) for photo in trust])   # no patch-shaped steps in the texture

    width, height, flat = grid(texel)
    coarse, coarse_weight = np.zeros((len(flat), 3)), np.zeros(len(flat))
    fine, fine_weight = np.zeros((len(flat), 3)), np.zeros(len(flat))
    for index in plane_photos(capture):
        found = observe(index, flat)
        if found is None:
            continue
        target, photo, pu, pv, colour_low, gain = found
        agreement = cv2.resize(trust[index], (width, height), interpolation=cv2.INTER_LINEAR).reshape(-1)[target].clip(1e-6, 1)
        coarse[target] += colour_low * (gain * agreement)[:, None]
        coarse_weight[target] += gain * agreement
        fine[target] += (bilinear(photo, pu, pv) - colour_low) * (gain ** 6 * agreement)[:, None]
        fine_weight[target] += gain ** 6 * agreement
    missing = (coarse_weight <= 0).reshape(height, width)
    texture = coarse / np.maximum(coarse_weight, 1e-30)[:, None] + fine / np.maximum(fine_weight, 1e-30)[:, None]
    texture = texture.clip(0, 255).astype(np.uint8).reshape(height, width, 3)
    if missing.all():
        texture[:] = 128
    elif missing.any():
        # Plain fill of never-seen texels from their surroundings, so the texture is usable as it is; the inpainting
        # stage (inpaint_shell.py) replaces it with a proper one. Filled at a coarse scale: the cost grows with the hole.
        scale = max(1, int(round(0.012 / texel)))
        small = cv2.resize(texture, (max(2, width // scale), max(2, height // scale)), interpolation=cv2.INTER_AREA)
        hole = cv2.resize(missing.astype(np.uint8) * 255, small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        hole = cv2.dilate(hole, np.ones((3, 3), np.uint8))
        filled = cv2.GaussianBlur(cv2.inpaint(small, hole, 5, cv2.INPAINT_TELEA), (0, 0), 2)
        texture[missing] = cv2.resize(filled, (width, height), interpolation=cv2.INTER_CUBIC)[missing]
    return texture, missing
def as_jpeg(texture):
    """PIL image that the GLB writer stores as JPEG (it keeps JPEGs as they are and turns everything else into PNG)."""
    import io
    buffer = io.BytesIO()
    Image.fromarray(texture).save(buffer, 'JPEG', quality=92)
    buffer.seek(0)
    return Image.open(buffer)
def surface_texture(job):
    """Texture and never-seen mask of one surface, kept as files so the inpainting stage can work on them."""
    capture, folder, name, origin, across, up, texel, occluders, boxes, reuse, side = job
    raw, mask, inpainted = folder / f'{name}.png', folder / f'{name}_mask.png', folder / f'{name}_inpainted.png'
    if reuse and raw.is_file():
        return np.asarray(Image.open(inpainted if inpainted.is_file() else raw).convert('RGB')), np.asarray(Image.open(mask)) > 0
    texture, missing = sample_plane(capture, origin, across, up, texel, occluders, boxes, side=side)
    inpainted.unlink(missing_ok=True)          # it belonged to the texture this one replaces
    Image.fromarray(texture).save(raw)
    Image.fromarray(missing.astype(np.uint8) * 255).save(mask)
    return texture, missing
def textured_quad(name, corners, texture, both=True):
    """A textured rectangle; with both=False seen only from the side its corners turn anticlockwise to."""
    import trimesh
    visual = trimesh.visual.TextureVisuals(uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), image=as_jpeg(texture))
    visual.material.doubleSided = both
    return trimesh.Trimesh(vertices=corners, faces=[[0, 1, 2], [0, 2, 3]], visual=visual, process=False, metadata=dict(name=name))
WALL_REACH = 0.25
FAR_LAYER = 2.0     # 8 cm is taken only with this many times the points of the densest one within 8 cm: one about as dense
def fit_room(capture):
    """RoomPlan's walls, floor and ceiling moved onto the LiDAR points they describe.

    RoomPlan planes are a few centimetres off, and a photo projected onto a misplaced plane lands shifted (far shifted
    when it looks along the wall). Each plane takes the offset where most LiDAR points near it lie. Returns the walls
    as (start, end) in the world's ground plane, ordered into one loop with shared corners where they close, plus the
    floor and ceiling heights."""
    geometry = capture.roomplan['roomGeometry']
    cloud = np.concatenate([back_project(*capture.depth(index), capture.poses[index]).reshape(-1, 3) for index in range(0, len(capture), 3)])
    cloud = cloud[np.isfinite(cloud[:, 0])]
    # Points on furniture are not points on the room: a wardrobe covering a wall would pull the wall onto its doors.
    for item in furniture(capture.roomplan):
        local = np.abs((cloud - item['pose'][:3, 3]) @ item['pose'][:3, :3])
        cloud = cloud[~(local <= item['size'] / 2 + 0.05).all(1)]

    def offset(distances, limit=0.08, counted=False):
        """The offset of the densest layer of points within `limit` (0 for too few), with `counted` also its count."""
        distances = distances[np.abs(distances) < limit]
        if len(distances) < 2000:            # glass walls return too little to trust
            return (0.0, 0) if counted else 0.0
        counts, edges = np.histogram(distances, bins=np.arange(-limit, limit + 1e-9, 0.005))
        smooth = np.convolve(counts, [0.25, 0.5, 0.25], 'same')
        found = float(edges[smooth.argmax()] + 0.0025)
        return (found, float(smooth.max())) if counted else found

    floor = geometry['floorHeight'] + offset(cloud[:, 2] - geometry['floorHeight'])
    top = geometry['floorHeight'] + geometry['ceilingHeight']
    ceiling = top + offset(cloud[:, 2] - top)
    walls, moved = [], []
    body = cloud[(cloud[:, 2] > floor + 0.3) & (cloud[:, 2] < ceiling - 0.15)]
    for wall in geometry['walls']:
        start, end = np.array([wall['from'][0], -wall['from'][1]]), np.array([wall['to'][0], -wall['to'][1]])
        along = (end - start) / np.linalg.norm(end - start)
        across = np.array([along[1], -along[0]])
        relative = body[:, :2] - start
        on_wall = (relative @ along > 0) & (relative @ along < np.linalg.norm(end - start))
        near, far = offset((relative @ across)[on_wall]), offset((relative @ across)[on_wall], WALL_REACH, counted=True)
        shift = far[0] if abs(far[0]) > 0.08 and far[1] >= FAR_LAYER * offset((relative @ across)[on_wall], counted=True)[1] else near
        walls.append([start + shift * across, end + shift * across])
        moved.append(shift)
    # chain the walls into a loop and let neighbours share the corner where their lines cross
    loop, rest = [walls[0]], walls[1:]
    while rest:
        distance, pick, flip = min((min(np.linalg.norm(loop[-1][1] - w[0]), np.linalg.norm(loop[-1][1] - w[1])), i,
                                    np.linalg.norm(loop[-1][1] - w[1]) < np.linalg.norm(loop[-1][1] - w[0])) for i, w in enumerate(rest))
        if distance > 0.35:
            break
        wall = rest.pop(pick)
        loop.append(wall[::-1] if flip else wall)
    closed = not rest and np.linalg.norm(loop[-1][1] - loop[0][0]) < 0.35
    if rest:                                  # not one loop (an open plan): keep the walls as they are
        loop += rest
    for first, second in zip(loop, loop[1:] + ([loop[0]] if closed else [])):
        if np.linalg.norm(first[1] - second[0]) > 0.35:
            continue
        a, b = first[1] - first[0], second[1] - second[0]
        cross = a[0] * b[1] - a[1] * b[0]
        if abs(cross) > 0.2 * np.linalg.norm(a) * np.linalg.norm(b):
            delta = second[0] - first[0]
            corner = first[0] + a * (delta[0] * b[1] - delta[1] * b[0]) / cross
        else:
            corner = (first[1] + second[0]) / 2
        first[1] = second[0] = corner
    if closed:
        polygon = np.array([wall[0] for wall in loop])
    else:
        from scipy.spatial import ConvexHull
        points = np.array([point for wall in loop for point in wall])
        polygon = points[ConvexHull(points).vertices]
    print(f"  planes moved onto LiDAR: walls {', '.join(f'{shift * 100:+.1f}' for shift in moved)} cm, "
          f"floor {(floor - geometry['floorHeight']) * 100:+.1f} cm, ceiling {(ceiling - top) * 100:+.1f} cm")
    return loop, polygon, floor, ceiling
def shell_surfaces(capture):
    """The room's textured rectangles as (name, kind, origin, across, up), plus the floor polygon and the fitted room.

    A texture's pixel (row, column) of an H x W image lies at origin + (column + 0.5) / W * across + (1 - (row + 0.5) / H) * up.
    Walls are their own rectangle; floor and ceiling are the bounding rectangle of the floor polygon."""
    walls, polygon, floor, ceiling = fit_room(capture)
    low, high = polygon.min(0), polygon.max(0)
    surfaces = []
    for number, (start, end) in enumerate(walls):
        surfaces.append((f'wall_{number:02d}', 'wall', np.array([*start, floor]), np.array([*(end - start), 0]), np.array([0, 0, ceiling - floor])))
    for name, z in (('floor', floor), ('ceiling', ceiling)):
        surfaces.append((name, name, np.array([low[0], low[1], z]), np.array([high[0] - low[0], 0, 0]), np.array([0, high[1] - low[1], 0])))
    return surfaces, polygon, dict(walls=walls, floor=floor, ceiling=ceiling)
STANDING = {'wall': 0.5, 'floor': 0.6, 'ceiling': 0.3}   # metres in front of a surface where LiDAR means something stands
STANDING_GAP = 0.03    # nearer than this to the surface is the surface (LiDAR noise, a rug, a skirting board)
STANDING_CELL = 0.02   # metres of the grid the LiDAR is counted on
STANDING_LEAST = 0.08  # share of a cell's points on the surface itself that, standing in front of it, marks the cell
def standing_cloud(capture, every=3, step=2):
    """LiDAR points of every `every`-th photo, every `step`-th pixel: what stands in the room, not the room."""
    cloud = np.concatenate([back_project(*capture.depth(index), capture.poses[index])[::step, ::step].reshape(-1, 3)
                            for index in plane_photos(capture)[::max(1, every // PLANE_EVERY)]])
    return cloud[np.isfinite(cloud[:, 0])]
def standing_mask(cloud, kind, origin, across, up, inward, shape):
    """Texels (H x W, rows from the top) of a surface that something stands in front of: a bag on the floor, a drying
    rack at a wall, a jacket over a chair back. The photos show that thing there, not the surface, and where few
    inpainting stage as if no photo had seen them, so the shell is the bare room the furniture is then put into."""
    length_a, length_b = np.linalg.norm(across), np.linalg.norm(up)
    relative = cloud - origin
    a, b, d = relative @ across / length_a ** 2, relative @ up / length_b ** 2, relative @ inward
    inside = (a >= 0) & (a < 1) & (b >= 0) & (b < 1)
    columns, rows = max(1, int(np.ceil(length_a / STANDING_CELL))), max(1, int(np.ceil(length_b / STANDING_CELL)))

    def count(keep):
        grid = np.zeros((rows, columns))
        np.add.at(grid, (((1 - b[keep]) * rows).astype(int).clip(0, rows - 1), (a[keep] * columns).astype(int).clip(0, columns - 1)), 1)
        return grid

    on = count(inside & (np.abs(d) < 0.015))
    front = count(inside & (d > STANDING_GAP) & (d < STANDING[kind]))
    typical = np.median(on[on > 0]) if (on > 0).any() else 1.0
    marked = (front >= np.maximum(STANDING_LEAST * np.maximum(on, typical), 3)).astype(np.uint8)
    marked = cv2.morphologyEx(marked, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))          # lone noisy cells
    marked = cv2.dilate(marked, np.ones((5, 5), np.uint8))                                 # its rim and shadow
    return cv2.resize(marked, shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
BOTH_SIDES = 0.15   # share of a wall's photos that, taken from its other side, make that side a surface of its own
def room_sides(capture, name, kind, origin, across, up):
    """A shell surface as the sides of it photos were taken from: (name, kind, origin, across, up, side, both).

    The floor is seen from above and the ceiling from below. A wall is seen from where the photos were taken: a room's
    bathroom and the wall between them) and a wall between two spaces is photographed from both. Each side with at
    least BOTH_SIDES of the wall's photos becomes a rectangle of its own, textured only from the photos on its side and
    shown only from there (both=False; its corners turned to face that side); a wall seen from one side only is one"""
    if kind != 'wall':
        return [(name, kind, origin, across, up, np.array([0, 0, 1.0 if kind == 'floor' else -1.0]), True)]
    normal = np.cross(across, up)
    normal /= np.linalg.norm(normal)
    middle = origin + across / 2 + up / 2
    counts = {1: 0, -1: 0}
    for pose in capture.poses[plane_photos(capture)]:
        towards = middle - pose[:3, 3]
        distance = np.linalg.norm(towards)
        if distance < 5 and towards @ pose[:3, 2] > 0.3 * distance:
            counts[1 if (pose[:3, 3] - origin) @ normal > 0 else -1] += 1
    total = max(sum(counts.values()), 1)
    sides = [sign for sign in (1, -1) if counts[sign] >= BOTH_SIDES * total] or [1]
    out = []
    for sign in sorted(sides, key=lambda sign: -counts[sign]):
        side = normal * sign
        start, run = (origin, across) if sign > 0 else (origin + across, -across)       # its corners turn to face `side`
        label = name if len(out) == 0 else f'{name}_back'
        out.append((label, kind, start, run, up, side, len(sides) == 1))
    return out
def build_shell(capture, texel, folder, occluders=None, reuse=False):
    import mapbox_earcut
    import trimesh
    folder.mkdir(parents=True, exist_ok=True)
    surfaces, polygon, _ = shell_surfaces(capture)
    boxes = blocking_boxes(fit_tops(capture, furniture(capture.roomplan)))
    low, high = polygon.min(0), polygon.max(0)
    sided = [entry for surface in surfaces for entry in room_sides(capture, *surface)] if ONE_SIDE else\
        [(name, kind, origin, across, up, None, True) for name, kind, origin, across, up in surfaces]
    with Pool(len(sided)) as pool:
        textures = pool.map(surface_texture, [(capture, folder, name, origin, across, up, texel, occluders, boxes, reuse, side)
                                              for name, kind, origin, across, up, side, _ in sided])
    faces = mapbox_earcut.triangulate_float64(polygon, np.array([len(polygon)], dtype=np.uint32)).reshape(-1, 3)
    cloud = standing_cloud(capture) if CLEAR_STANDING else None
    meshes, report = [], []
    for (name, kind, origin, across, up, side, both), (texture, missing) in zip(sided, textures):
        standing = np.zeros_like(missing)
        if cloud is not None:
            inward = side if side is not None else np.array([0, 0, 1.0 if kind == 'floor' else -1.0]) if kind != 'wall' else\
                np.cross(across, up) / np.linalg.norm(np.cross(across, up))
            standing = standing_mask(cloud, kind, origin, across, up, inward, missing.shape) & ~missing
            if not reuse:          # the inpainting stage fills these as it fills what no photo saw
                Image.fromarray((missing | standing).astype(np.uint8) * 255).save(folder / f'{name}_mask.png')
        if kind == 'wall':
            meshes.append(textured_quad(name, np.array([origin, origin + across, origin + across + up, origin + up]), texture, both))
            size = [float(np.linalg.norm(across)), float(np.linalg.norm(up))]
        else:
            visual = trimesh.visual.TextureVisuals(uv=(polygon - low) / (high - low), image=as_jpeg(texture))
            visual.material.doubleSided = True
            vertices = np.column_stack([polygon, np.full(len(polygon), origin[2])])
            meshes.append(trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False, metadata=dict(name=name)))
            size = (high - low).tolist()
        report.append(dict(name=name, kind=kind, size=size, unseen_fraction=float(missing.mean()), cleared_fraction=float(standing.mean())))
    return meshes, report
def command_shell(args):
    import trimesh
    capture = Capture(args.bundle, args.colmap)
    occluders = args.scene / 'masks/occluders' if args.scene and (args.scene / 'masks/occluders').is_dir() else None
    meshes, report = build_shell(capture, args.texel, args.output.with_suffix(''), occluders, args.reuse)
    scene = trimesh.Scene()
    for mesh in meshes:
        scene.add_geometry(mesh, node_name=mesh.metadata['name'], geom_name=mesh.metadata['name'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scene.export(args.output)
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=1))
    for entry in report:
        print(f"  {entry['name']:<10} {entry['size'][0]:.2f} x {entry['size'][1]:.2f} m, not seen by any photo: {entry['unseen_fraction'] * 100:.0f}%, cleared: {entry['cleared_fraction'] * 100:.0f}%")
    print(f"shell with {len(meshes)} surfaces ({'with' if occluders else 'without'} furniture and people masked out) -> {args.output}")
def colour_vertices(capture, scene, transforms, vertices, normals, number):
    """Vertex colours from the photos in which the segmentation stage found this piece of furniture.

    A vertex takes a photo's colour when it falls inside the piece's mask, faces that camera and LiDAR saw nothing
    clearly nearer along the way. Sides no photo shows take the colour of the nearest coloured vertices."""
    k = np.array([[transforms['fl_x'], 0, transforms['cx']], [0, transforms['fl_y'], transforms['cy']], [0, 0, 1]])
    colour = np.zeros((len(vertices), 3))
    weight = np.zeros(len(vertices))
    for index, frame in enumerate(transforms['frames']):
        mask_path = scene / 'masks' / f'obj{number:02d}' / f'{index:04d}.png'
        if not mask_path.is_file():
            continue
        mask = np.asarray(Image.open(mask_path)) > 0                     # upright, like the photo in the scene folder
        pose = np.array(frame['transform_matrix']) @ OPENGL              # that upright camera, OpenCV axes
        local = (vertices - pose[:3, 3]) @ pose[:3, :3]
        z = np.maximum(local[:, 2], 1e-6)
        u, v = local[:, 0] / z * k[0, 0] + k[0, 2], local[:, 1] / z * k[1, 1] + k[1, 2]
        seen = np.flatnonzero((local[:, 2] > 0.15) & (u >= 1) & (u < mask.shape[1] - 2) & (v >= 1) & (v < mask.shape[0] - 2))
        seen = seen[mask[np.rint(v[seen]).astype(int), np.rint(u[seen]).astype(int)]]
        ray = vertices[seen] - pose[:3, 3]
        facing = -(normals[seen] * ray).sum(1) / np.linalg.norm(ray, axis=1)
        seen, facing = seen[facing > 0.15], facing[facing > 0.15]
        depth, depth_k = capture.depth(index)                            # LiDAR lives in the sensor's orientation
        sensor = (vertices[seen] - capture.poses[index][:3, 3]) @ capture.poses[index][:3, :3]
        du = np.rint(sensor[:, 0] / z[seen] * depth_k[0, 0] + depth_k[0, 2]).astype(int).clip(0, depth.shape[1] - 1)
        dv = np.rint(sensor[:, 1] / z[seen] * depth_k[1, 1] + depth_k[1, 2]).astype(int).clip(0, depth.shape[0] - 1)
        clear = (depth[dv, du] <= 0) | (np.abs(depth[dv, du] - z[seen]) < 0.08)
        seen, facing = seen[clear], facing[clear]
        if not len(seen):
            continue
        photo = np.asarray(Image.open(scene / frame['file_path']).convert('RGB'))
        gain = facing / z[seen] ** 2
        colour[seen] += bilinear(photo, u[seen], v[seen]) * gain[:, None]
        weight[seen] += gain
    known = weight > 0
    colour[known] /= weight[known, None]
    if known.any() and not known.all():
        from scipy.spatial import cKDTree
        _, nearest = cKDTree(vertices[known]).query(vertices[~known], k=min(8, int(known.sum())))
        colour[~known] = colour[known][nearest.reshape(len(nearest), -1)].mean(1)
    elif not known.any():
        colour[:] = 150
    return colour.clip(0, 255).astype(np.uint8), float(known.mean())
def load_object(path, faces):
    """A generated object mesh as plain vertices and faces in the world frame, decimated for a phone."""
    import open3d as o3d
    import trimesh
    mesh = trimesh.load(path, force='mesh', process=False)
    if len(mesh.faces) > faces:
        dense = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))
        simple = dense.simplify_quadric_decimation(faces)
        simple.remove_unreferenced_vertices()
        return np.asarray(simple.vertices), np.asarray(simple.triangles)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)
def box_fit(vertices, instance):
    """How a mesh sits in its RoomPlan box: its vertices in box axes, its extents relative to the box and the offset of
    its centre (metres). Half a percent of stray vertices on each side is ignored."""
    pose, size = np.array(instance['obj_pose_world']), np.array(instance['gt_scales'])
    local = (vertices - pose[:3, 3]) @ pose[:3, :3]
    low, high = np.percentile(local, 0.5, axis=0), np.percentile(local, 99.5, axis=0)
    return local, (high - low) / size, (low + high) / 2
def command_compose(args):
    import trimesh
    capture = Capture(args.bundle, args.colmap)
    transforms = json.loads((args.ws_scene / 'transforms.json').read_text())
    scene = trimesh.Scene()
    shell = trimesh.load(args.shell, process=False)
    summary = dict(shell=json.loads(args.shell.with_suffix('.json').read_text()), objects=[])
    for name, mesh in shell.geometry.items():
        scene.add_geometry(mesh, node_name=name, geom_name=name)

    # How well a generated mesh fills its RoomPlan box is reported for every piece: RoomPlan measured the box, the
    # generator guessed the shape from a few masked photos and can be far off when a piece was mostly hidden.
    # Only with --repair is a misfit replaced (by a twin that did fit) or stretched; that hides a failure rather than
    # fixing it, so it is off unless asked for.
    made = {}
    for instance in transforms['instances']:
        source = args.recon / f"obj{instance['pass_index']:02d}" / 'mesh_world.glb'
        if source.is_file():
            vertices, faces = load_object(source, args.faces)
            local, ratio, offset = box_fit(vertices, instance)
            limit = np.maximum(0.12, 0.2 * np.array(instance['gt_scales']))
            made[instance['pass_index']] = dict(vertices=vertices, faces=faces, local=local, ratio=ratio, offset=offset,
                                                fits=bool(((ratio > 0.75) & (ratio < 1.3) & (np.abs(offset) < limit)).all()))
    coloured = {}
    for instance in sorted(transforms['instances'], key=lambda item: not made.get(item['pass_index'], {}).get('fits', False)):
        number, pose, size = instance['pass_index'], np.array(instance['obj_pose_world']), np.array(instance['gt_scales'])
        entry = dict(name=instance['file_identifier'], category=instance['category'], size=instance['gt_scales'],
                     centre=instance['center_world'], views=instance['views'], order=number)
        own = made.get(number)
        if own:
            entry['box_fit'] = dict(extent_ratio=own['ratio'].round(2).tolist(), centre_offset_m=own['offset'].round(2).tolist())
        if own:
            entry['fits_box'] = own['fits']
        if own and (own['fits'] or not args.repair):
            vertices, faces, entry['status'] = own['vertices'], own['faces'], 'ok'
        else:
            # the same piece elsewhere in the room (same category, same RoomPlan size) that did come out right
            twins = [other for other in transforms['instances'] if made.get(other['pass_index'], {}).get('fits')
                     and other['category'] == instance['category'] and np.allclose(other['gt_scales'], size, rtol=0.05)]
            if twins:
                twin = max(twins, key=lambda other: other['views'])
                vertices, faces = made[twin['pass_index']]['local'] @ pose[:3, :3].T + pose[:3, 3], made[twin['pass_index']]['faces']
                entry.update(status='reused', source=twin['file_identifier'])
            elif own:                         # stretch it into the box, within reason
                scale = np.clip(1 / own['ratio'], 0.6, 1.7)
                vertices, faces = ((own['local'] - own['offset']) * scale) @ pose[:3, :3].T + pose[:3, 3], own['faces']
                entry.update(status='fitted', scale=scale.round(2).tolist())
            else:
                entry['status'] = 'not reconstructed'
                summary['objects'].append(entry)
                continue
        normals = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).vertex_normals
        colours, seen = colour_vertices(capture, args.ws_scene, transforms, vertices, normals, number)
        if seen < 0.05:                                                   # a mesh wound inside out faces no camera
            colours, seen = colour_vertices(capture, args.ws_scene, transforms, vertices, -normals, number)
        if entry['status'] == 'reused' and seen < 0.2:                    # hardly photographed: look like the twin
            colours = coloured[entry['source']]
        coloured[entry['name']] = colours
        visual = trimesh.visual.ColorVisuals(vertex_colors=np.column_stack([colours, np.full(len(colours), 255, dtype=np.uint8)]))
        scene.add_geometry(trimesh.Trimesh(vertices=vertices, faces=faces, visual=visual, process=False), node_name=entry['name'], geom_name=entry['name'])
        entry.update(faces=int(len(faces)), vertices_coloured_from_photos=round(seen, 3))
        summary['objects'].append(entry)
        note = dict(ok='as generated' if entry.get('fits_box') else 'as generated, does NOT fit its RoomPlan box',
                    reused=f"mesh of {entry.get('source')} reused", fitted='stretched into its RoomPlan box')[entry['status']]
        print(f"  {entry['name']:<16} {len(faces):6d} faces, {seen * 100:3.0f}% of vertices coloured from photos, {note}")
    summary['objects'].sort(key=lambda entry: entry.pop('order'))
    args.output.mkdir(parents=True, exist_ok=True)
    scene.export(args.output / 'scene.glb')
    summary['cameras'] = dict(start=capture.poses[len(capture) // 2].tolist())
    summary['room'] = capture.roomplan['roomDimensions']
    (args.output / 'scene.json').write_text(json.dumps(summary, indent=1))
    done = sum(entry['status'] != 'not reconstructed' for entry in summary['objects'])
    print(f"scene with {len(shell.geometry)} shell surfaces and {done}/{len(summary['objects'])} furniture meshes -> {args.output / 'scene.glb'}")
def main_mesh_pipeline():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    for name, run in (('scene', command_scene), ('shell', command_shell), ('compose', command_compose)):
        sub = commands.add_parser(name)
        sub.add_argument('--bundle', type=Path, required=True, help='<capture>_960_rgbd SceneBundle')
        sub.add_argument('--colmap', type=Path, required=True, help='<capture>_colmap_shared_960_opencv (rectified photos)')
        sub.add_argument('--output', type=Path, required=True)
        sub.set_defaults(run=run)
        if name == 'shell':
            sub.add_argument('--texel', type=float, default=0.004, help='texture resolution in metres per texel')
            sub.add_argument('--scene', type=Path, help='scene folder whose masks/occluders keep furniture and people off the shell')
            sub.add_argument('--reuse', action='store_true', help='assemble from the textures already in the folder (after inpainting)')
        if name == 'compose':
            sub.add_argument('--ws-scene', type=Path, required=True)
            sub.add_argument('--recon', type=Path, required=True, help='WorldSculpt <case_root>/_recon')
            sub.add_argument('--shell', type=Path, required=True)
            sub.add_argument('--faces', type=int, default=40000, help='face budget per furniture mesh')
            sub.add_argument('--repair', action='store_true', help='replace or stretch generated meshes that do not fit their RoomPlan box')
    args = parser.parse_args()
    args.run(args)


COMMANDS = {'mesh_pipeline': main_mesh_pipeline}


def main():
    """python -m dulleobang_ai.scene COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
