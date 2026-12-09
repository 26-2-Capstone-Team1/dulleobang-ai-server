"""Stage 1, capture: the uploaded iPhone capture (photos, LiDAR depth, ARKit poses, RoomPlan) converted to the scene
bundle the pipeline reads, and the chunks the app uploads while it records merged into one capture.

    python -m dulleobang_ai.capture prepare_capture bundle --capture-dir DIR --scenes SCENES --expect CAPTURE
    python -m dulleobang_ai.capture merge_chunks --session session.json --chunks DIR --out CAPTURE_DIR
"""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import shutil
import stat
import struct
import sys
import zipfile

from PIL import Image
import numpy as np


REPO = Path(__file__).resolve().parents[2]
def capture_id(capture_dir):
    return 'capture_' + json.loads((capture_dir / 'meta.json').read_text())['captureId'][:8]
def _resize_frame(job):
    source, target, size = job
    with Image.open(source) as image:
        if image.size != (1920, 1440):
            raise ValueError(f'RGB resolution {source.name}: {image.size}')
        image.convert('RGB').resize(size, Image.Resampling.LANCZOS).save(target, compress_level=3)
def write_bundle(capture, scene, width=960):
    """SceneBundle with the same files and conventions as the scene bundle.

    That script writes one maximally compressed PNG at a time (about 2 s per frame); here the frames are resized in
    parallel with ordinary compression. PNG is lossless either way, so the pixels are identical."""
    from multiprocessing import Pool
    meta = json.loads((capture / 'meta.json').read_text())
    poses = json.loads((capture / 'poses.json').read_text())
    if meta.get('arSdk') != 'ARKit' or len(poses) != meta.get('frameCount'):
        raise ValueError('Invalid ARKit capture metadata')
    if meta.get('depthSize') != [256, 192] or meta.get('colorSize') != [1920, 1440]:
        raise ValueError('Unexpected sample resolutions')
    height = width * 3 // 4
    target = scene / 'capture'
    for name in ('rgb', 'depth', 'confidence'):
        (target / name).mkdir(parents=True, exist_ok=True)
    # ARKit world (+Y up) -> this repository's +Z up; ARKit camera (OpenGL) -> OpenCV.
    world = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    camera = np.diag([1, -1, -1, 1]).astype(np.float64)
    all_poses, intrinsics, times, rows, jobs = [], [], [], [], []
    histogram = np.zeros(3, dtype=np.int64)
    for index, row in enumerate(poses):
        if row['frameId'] != index or row['tracking'] != 'normal':
            raise ValueError(f'Unusable frame {index}')
        name = f'{index:06d}'
        files = {'rgb': capture / 'frames' / f'{name}.jpg', 'depth': capture / 'depth' / f'{name}.png',
                 'confidence': capture / 'confidence' / f'{name}.png'}
        if not row['depth']:        # ARKit gave no LiDAR depth for this frame: all invalid (0), so no loss or point uses it
            for folder, mode in (('depth', 'I;16'), ('confidence', 'L')):
                (target / folder).mkdir(parents=True, exist_ok=True)
                files[folder] = target / folder / f'{name}.png'
                Image.new(mode, (256, 192), 0).save(files[folder])
        if not all(path.exists() for path in files.values()):
            raise FileNotFoundError(name)
        with Image.open(files['depth']) as image:
            if image.size != (256, 192) or image.mode != 'I;16':
                raise ValueError(f'Depth format {name}: {image.size}, {image.mode}')
        with Image.open(files['confidence']) as image:
            if image.size != (256, 192):
                raise ValueError(f'Confidence format {name}')
            levels = np.asarray(image)
        if not np.isin(levels, [0, 1, 2]).all():
            raise ValueError(f'Confidence range {name}')
        histogram += np.bincount(levels.ravel(), minlength=3)[:3]
        for folder in ('depth', 'confidence'):
            link = target / folder / f'{name}.png'
            if not link.exists() and files[folder] != link:
                link.symlink_to(files[folder].resolve())
        jobs.append((files['rgb'], target / 'rgb' / f'{name}.png', (width, height)))
        pose = np.asarray(row['T_wc'], dtype=np.float64)
        pose[3] = [0, 0, 0, 1]
        if abs(np.linalg.det(pose[:3, :3]) - 1) > 0.01:
            raise ValueError(f'Invalid pose rotation at {index}')
        all_poses.append(world @ pose @ camera)
        k, sx, sy = row['K'], width / 1920, height / 1440
        intrinsics.append(np.array([[k['fx'] * sx, 0, (k['cx'] + 0.5) * sx - 0.5], [0, k['fy'] * sy, (k['cy'] + 0.5) * sy - 0.5],
                                    [0, 0, 1]], dtype=np.float64))
        times.append(float(row['ts']))
        rows.append(dict(frame_id=index, timestamp=float(row['ts']), rgb=f'rgb/{name}.png', depth=f'depth/{name}.png',
                         confidence=f'confidence/{name}.png', tracking=row['tracking'], sensor_depth_unit='meter_from_png_mm'))
    if np.any(np.diff(times) <= 0):
        raise ValueError('Non-monotonic timestamps')
    with Pool(16) as pool:
        pool.map(_resize_frame, jobs, chunksize=4)
    np.save(target / 'device_poses.npy', np.asarray(all_poses))
    np.save(target / 'intrinsics.npy', np.asarray(intrinsics))
    np.save(target / 'timestamps.npy', np.asarray(times))
    write_json(target / 'frames.json', rows)
    write_json(target / 'device_poses.metadata.json', dict(
        convention='OpenCV camera-to-world', canonical_unit='meter', world_up=[0, 0, 1],
        world_transform='ARKit xyz -> x,-z,y; camera OpenGL -> OpenCV x,-y,-z', metric_valid=True))
    write_json(target / 'rgbd_audit.json', dict(
        frames=len(rows), duration_s=float(times[-1] - times[0]), confidence_histogram_0_1_2=histogram.tolist(),
        rgb_resolution=[width, height], depth_resolution=[256, 192], input_capture_id=meta['captureId'],
        input_coordinate=meta['coordinate'], training_world_up=[0, 0, 1]))
    write_json(scene / 'scene.json', dict(
        schema_version=1, dataset='User iPhone ARKit', scene='sample', frames=len(rows), canonical_unit='meter',
        product_inputs=['RGB', 'LiDAR_depth_m', 'LiDAR_confidence_0_2', 'ARKit_camera_pose', 'camera_intrinsics'],
        evaluation_GT=[], source=str(capture.resolve()), depth_encoding='uint16 millimeters',
        confidence_encoding='uint8 0=low 1=medium 2=high', rgb_output_size=[width, height], sensor_depth_size=[256, 192],
        frame_selection='all provided frames', roomplan_reference_only=True))
def fuse_lidar(scene, train):
    """Unproject confident LiDAR depth of the training frames; same rule and sampling as the capture_2 run."""
    rows = json.loads((scene / 'capture/frames.json').read_text())
    poses = np.load(scene / 'capture/device_poses.npy')
    intrinsics = np.load(scene / 'capture/intrinsics.npy')
    width, height = Image.open(scene / 'capture' / rows[0]['rgb']).size
    points, colors = [], []
    for index in train:
        row = rows[index]
        depth = np.asarray(Image.open(scene / 'capture' / row['depth']), dtype=np.float32) * 0.001
        confidence = np.asarray(Image.open(scene / 'capture' / row['confidence']), dtype=np.uint8)
        rgb = np.asarray(Image.open(scene / 'capture' / row['rgb']).convert('RGB'))
        depth_height, depth_width = depth.shape
        k = intrinsics[index].copy()
        k[0, 0] *= depth_width / width
        k[1, 1] *= depth_height / height
        k[0, 2] = (k[0, 2] + 0.5) * depth_width / width - 0.5
        k[1, 2] = (k[1, 2] + 0.5) * depth_height / height - 0.5
        yy, xx = np.mgrid[:depth_height, :depth_width]
        valid = np.isfinite(depth) & (depth > 0.2) & (depth < 6) & (confidence >= 1) & (xx % 2 == 0) & (yy % 2 == 0)
        z = depth[valid]
        local = np.stack([(xx[valid] - k[0, 2]) * z / k[0, 0], (yy[valid] - k[1, 2]) * z / k[1, 1], z, np.ones_like(z)], axis=1)
        color_x = np.clip(np.rint((xx[valid] + 0.5) * width / depth_width - 0.5).astype(int), 0, width - 1)
        color_y = np.clip(np.rint((yy[valid] + 0.5) * height / depth_height - 0.5).astype(int), 0, height - 1)
        points.append((local @ poses[index].T)[:, :3])
        colors.append(rgb[color_y, color_x])
    points, colors = np.concatenate(points).astype(np.float32), np.concatenate(colors)
    keep = np.random.default_rng(42).choice(len(points), min(500000, len(points)), replace=False)
    return points[keep], colors[keep]
def _rectify_frame(job):
    """Resample one frame from its own intrinsics to the shared camera."""
    import cv2
    source, target, k, shared = job
    rgb = np.asarray(Image.open(source).convert('RGB'))
    height, width = rgb.shape[:2]
    yy, xx = np.mgrid[:height, :width]
    map_x = ((xx - shared[0, 2]) * k[0, 0] / shared[0, 0] + k[0, 2]).astype(np.float32)
    map_y = ((yy - shared[1, 2]) * k[1, 1] / shared[1, 1] + k[1, 2]).astype(np.float32)
    Image.fromarray(cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)).save(target, compress_level=3)
def write_colmap(scene, output, points, colors):
    """One shared OPENCV camera (median K, zero distortion); every frame rectified to it. 3DGRUT ignores cx, cy for PINHOLE."""
    from scipy.spatial.transform import Rotation
    rows = json.loads((scene / 'capture/frames.json').read_text())
    poses = np.load(scene / 'capture/device_poses.npy')
    intrinsics = np.load(scene / 'capture/intrinsics.npy')
    shared = np.median(intrinsics, axis=0)
    (output / 'images').mkdir(parents=True, exist_ok=True)
    sparse = output / 'sparse/0'
    sparse.mkdir(parents=True, exist_ok=True)
    width, height = Image.open(scene / 'capture' / rows[0]['rgb']).size
    from multiprocessing import Pool
    with Pool(16) as pool:
        pool.map(_rectify_frame, [(scene / 'capture' / row['rgb'], output / 'images' / Path(row['rgb']).name, k, shared)
                                  for k, row in zip(intrinsics, rows)], chunksize=4)
    with open(sparse / 'images.bin', 'wb') as stream:
        stream.write(struct.pack('<Q', len(rows)))
        for index, (pose, row) in enumerate(zip(poses, rows), start=1):
            name = Path(row['rgb']).name
            world_to_camera = np.linalg.inv(pose)
            qx, qy, qz, qw = Rotation.from_matrix(world_to_camera[:3, :3]).as_quat()
            stream.write(struct.pack('<idddddddi', index, qw, qx, qy, qz, *world_to_camera[:3, 3], 1))
            stream.write(name.encode() + b'\x00' + struct.pack('<Q', 0))
    with open(sparse / 'cameras.bin', 'wb') as stream:
        stream.write(struct.pack('<Q', 1) + struct.pack('<iiQQ', 1, 4, width, height))  # 4 = OPENCV
        stream.write(struct.pack('<8d', shared[0, 0], shared[1, 1], shared[0, 2], shared[1, 2], 0, 0, 0, 0))
    with open(sparse / 'points3D.bin', 'wb') as stream:
        stream.write(struct.pack('<Q', len(points)))
        for index, (point, color) in enumerate(zip(points.astype(np.float64), colors), start=1):
            stream.write(struct.pack('<QdddBBBdQ', index, *point, *(int(value) for value in color), 0.0, 0))
    return dict(width=width, height=height, fx=float(shared[0, 0]), fy=float(shared[1, 1]), cx=float(shared[0, 2]), cy=float(shared[1, 2]))
def command_bundle(args):
    capture = args.capture_dir.resolve()
    identity = capture_id(capture)
    if args.expect and args.expect != identity:
        raise SystemExit(f'{capture} is {identity}, not {args.expect}')
    scene = args.scenes / f'{identity}_960_rgbd'
    if not (scene / 'scene.json').is_file():
        write_bundle(capture, scene)
    frames = len(json.loads((scene / 'capture/frames.json').read_text()))
    held_out = list(range(0, frames, 8))
    train = [index for index in range(frames) if index % 8]
    colmap = args.scenes / f'{identity}_colmap_shared_960_opencv'
    if not (colmap / 'sparse/0/points3D.bin').is_file():
        points, colors = fuse_lidar(scene, train)
        camera = write_colmap(scene, colmap, points, colors)
        (colmap / 'export.json').write_text(json.dumps(dict(camera_model='OPENCV', **camera, lidar_points=len(points),
                                                            points_from='training frames only, confidence >= 1'), indent=2) + '\n')
    infer = args.scenes / f'{identity}_gut_infer'
    (infer / 'inference_renders').mkdir(parents=True, exist_ok=True)
    (infer / 'inference_renders/selected_indices.json').write_text(json.dumps(train))
    (infer / 'inference_renders/target_indices.json').write_text(json.dumps(held_out))
    (infer / 'selected_images.txt').write_text(''.join(f'{index:06d}.png\n' for index in train))
    print(f'{identity}: {frames} frames, {len(train)} train, {len(held_out)} held out')
def command_small(args):
    """The 480x352 held-out protocol (GT_480 photos and TRAJ_480 camera) straight from the shared COLMAP camera, for
    captures that never went through ArtiFixer's prepare: the 960x720 rectified photos squeezed to 480x352."""
    colmap = args.scenes / f'{args.capture}_colmap_shared_960_opencv'
    data = (colmap / 'sparse/0/cameras.bin').read_bytes()
    width, height = struct.unpack_from('<QQ', data, 16)
    fx, fy, cx, cy = struct.unpack_from('<4d', data, 32)
    small_width, small_height = 480, 352
    sx, sy = small_width / width, small_height / height
    infer = args.scenes / f'{args.capture}_gut_infer/inference_images'
    (infer / 'images').mkdir(parents=True, exist_ok=True)
    names = sorted(path.name for path in (colmap / 'images').glob('*.png'))
    for name in names:
        Image.open(colmap / 'images' / name).convert('RGB').resize((small_width, small_height), Image.Resampling.LANCZOS).save(infer / 'images' / name)
    transforms = dict(fl_x=fx * sx, fl_y=fy * sy, cx=(cx + 0.5) * sx - 0.5, cy=(cy + 0.5) * sy - 0.5, w=small_width, h=small_height,
                      frames=[dict(file_path=f'images/{name}') for name in names])
    (infer / 'transforms.json').write_text(json.dumps(transforms, indent=2))
    print(f'{args.capture}: {len(names)} photos at {small_width}x{small_height} in {infer}')
def command_infer(args):
    transforms = json.loads(args.transforms.read_text())
    source = args.transforms.parent.parent
    width, height = 480, 352
    scale_x, scale_y = width / transforms['w'], height / transforms['h']
    images = args.infer / 'inference_images/images'
    images.mkdir(parents=True, exist_ok=True)
    for scope in [transforms, *transforms['frames']]:
        for key, scale in (('fl_x', scale_x), ('cx', scale_x), ('fl_y', scale_y), ('cy', scale_y)):
            if key in scope:
                scope[key] *= scale
        scope['w'], scope['h'] = width, height
    for frame in transforms['frames']:
        Image.open(source / frame['file_path']).convert('RGB').resize((width, height), Image.Resampling.LANCZOS).save(
            images / Path(frame['file_path']).name)
    (args.infer / 'inference_images/transforms.json').write_text(json.dumps(transforms, indent=2))
    print(f"{len(transforms['frames'])} frames at {width}x{height} in {args.infer / 'inference_images'}")
def main_prepare_capture():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    bundle = commands.add_parser('bundle')
    bundle.add_argument('--capture-dir', type=Path, required=True, help='extracted capture/ folder (frames, depth, poses.json, ...)')
    bundle.add_argument('--scenes', type=Path, required=True)
    bundle.add_argument('--expect', help='capture id the caller is working on; refuse a mismatching folder')
    bundle.set_defaults(run=command_bundle)
    infer = commands.add_parser('infer')
    infer.add_argument('--transforms', type=Path, required=True, help='<prep>/3dgrut_input/<scene>/nerfstudio/transforms.json')
    infer.add_argument('--infer', type=Path, required=True)
    infer.set_defaults(run=command_infer)
    small = commands.add_parser('small')
    small.add_argument('--capture', required=True, help='capture id')
    small.add_argument('--scenes', type=Path, required=True)
    small.set_defaults(run=command_small)
    args = parser.parse_args()
    args.run(args)


FORMATS = {1}
FRAME_DIRS = ('frames', 'depth', 'confidence')               # one file per frame, required
OPTIONAL_DIRS = ('depth_vis', 'confidence_vis')              # one file per frame when present
SUFFIX = {'frames': '.jpg', 'depth': '.png', 'confidence': '.png', 'depth_vis': '.jpg', 'confidence_vis': '.png'}
LAST_FILES = ('meta.json', 'depth.json')                     # required in the last chunk; any other top-level file is copied
MAX_ENTRIES = 20000                                          # files in one chunk
MAX_UNPACKED = 4 << 30                                       # bytes one chunk may unpack to
MAX_RATIO = 200                                              # unpacked / packed, for one entry
class InvalidCapture(Exception):
    """the chunks cannot make a capture; retrying does not help"""
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()
def safe_names(zf, label):
    """the entries of a chunk, refused when one could write outside the folder or unpack to far more than it holds"""
    infos = zf.infolist()
    if len(infos) > MAX_ENTRIES:
        raise InvalidCapture(f'{label}: {len(infos)} entries, at most {MAX_ENTRIES}')
    total = 0
    for info in infos:
        name = PurePosixPath(info.filename)
        if info.filename.startswith('/') or '\\' in info.filename or '..' in name.parts or ':' in name.parts[0]:
            raise InvalidCapture(f'{label}: unsafe path {info.filename!r}')
        if stat.S_ISLNK(info.external_attr >> 16):
            raise InvalidCapture(f'{label}: link {info.filename!r}')
        if info.compress_size and info.file_size / info.compress_size > MAX_RATIO:
            raise InvalidCapture(f'{label}: {info.filename!r} unpacks to {info.file_size / info.compress_size:.0f}x its size')
        total += info.file_size
    if total > MAX_UNPACKED:
        raise InvalidCapture(f'{label}: unpacks to {total / 2**30:.1f} GiB, at most {MAX_UNPACKED / 2**30:.0f}')
    return {i.filename for i in infos if not i.is_dir()}
def read_chunk(path, session_id, label):
    with zipfile.ZipFile(path) as zf:
        names = safe_names(zf, label)
        if 'chunk.json' not in names:
            raise InvalidCapture(f'{label}: no chunk.json')
        head = json.loads(zf.read('chunk.json'))
    if head.get('format') not in FORMATS:
        raise InvalidCapture(f'{label}: format {head.get("format")!r}, this version reads {sorted(FORMATS)}')
    if head.get('sessionId') != session_id:
        raise InvalidCapture(f'{label}: session {head.get("sessionId")!r}, expected {session_id!r}')
    first, end = head.get('frames', [None, None])
    if not (isinstance(first, int) and isinstance(end, int) and 0 <= first < end):
        raise InvalidCapture(f'{label}: frame range {head.get("frames")!r}')
    count = end - first
    for key in ('poses', 'depthFrames'):
        rows = head.get(key) or []
        if len(rows) != count:
            raise InvalidCapture(f'{label}: {len(rows)} {key} rows for {count} frames')
        for k, row in enumerate(rows):
            if not isinstance(row, dict) or row.get('frameId', first + k) != first + k:
                raise InvalidCapture(f'{label}: {key} row {k} is frame {row.get("frameId") if isinstance(row, dict) else row!r}, '
                                     f'expected {first + k}')
    for d in FRAME_DIRS + OPTIONAL_DIRS:
        want = {f'{d}/{i:06d}{SUFFIX[d]}' for i in range(first, end)}
        have = {n for n in names if n.startswith(d + '/')}
        if d in OPTIONAL_DIRS and not have:
            continue
        if have != want:
            missing, extra = sorted(want - have), sorted(have - want)
            raise InvalidCapture(f'{label}: {d}/ does not hold frames {first}-{end - 1} exactly'
                                 f' (missing {missing[:3]}, extra {extra[:3]})')
    if head.get('last'):
        for name in LAST_FILES:
            if name not in names:
                raise InvalidCapture(f'{label}: the last chunk has no {name}')
    return head, names
def check(session, chunk_dir):
    """every chunk checked against the session and against each other: [(index, path, head, names)] in frame order"""
    sid, count, frames = session.get('sessionId'), session.get('chunkCount'), session.get('frameCount')
    rows = session.get('chunks') or []
    if not sid or not isinstance(count, int) or not isinstance(frames, int) or len(rows) != count:
        raise InvalidCapture(f'session record: {len(rows)} chunks listed for chunkCount {count!r}')
    if sorted(r['index'] for r in rows) != list(range(count)):
        raise InvalidCapture('session record: chunk indices are not 0..chunkCount-1')
    out = []
    for r in sorted(rows, key=lambda r: r['index']):
        label = f'chunk {r["index"]}'
        path = chunk_dir / f'chunk-{r["index"]:04d}.zip'
        if not path.is_file():
            raise InvalidCapture(f'{label}: {path.name} was not downloaded')
        if path.stat().st_size != r['byteSize'] or sha256_of(path) != r['sha256']:
            raise InvalidCapture(f'{label}: size or SHA-256 differs from the session record')
        head, names = read_chunk(path, sid, label)
        if head.get('index') != r['index']:
            raise InvalidCapture(f'{label}: chunk.json says index {head.get("index")!r}')
        out.append((r['index'], path, head, names))
    out.sort(key=lambda c: c[2]['frames'][0])
    expect = 0
    for index, _, head, _ in out:
        first, end = head['frames']
        if first != expect:
            raise InvalidCapture(f'chunk {index}: starts at frame {first}, expected {expect} '
                                 f'({"gap" if first > expect else "overlap"})')
        expect = end
    if expect != frames:
        raise InvalidCapture(f'the chunks hold {expect} frames, the session recorded {frames}')
    stamps = [row['ts'] for _, _, head, _ in out for row in head['poses'] if 'ts' in row]
    for k in range(1, len(stamps)):
        if not stamps[k] > stamps[k - 1]:
            raise InvalidCapture(f'timestamps do not increase at frame {k} ({stamps[k - 1]} then {stamps[k]})')
    lasts = [c[0] for c in out if c[2].get('last')]
    if lasts != [count - 1] or out[-1][0] != count - 1:
        raise InvalidCapture(f'last chunk: {lasts}, expected only chunk {count - 1}, holding the final frames')
    return out
def merge(chunks, tmp):
    poses, depth_rows = [], []
    for index, path, head, names in chunks:
        with zipfile.ZipFile(path) as zf:
            for name in sorted(names):
                top = name.split('/', 1)[0]
                if name == 'chunk.json' or ('/' not in name and not head.get('last')):
                    continue
                if '/' in name and top not in FRAME_DIRS + OPTIONAL_DIRS:
                    continue                                   # nothing else is read from a chunk
                target = tmp / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(name) as src, open(target, 'wb') as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
        poses += head['poses']
        depth_rows += head['depthFrames']
    (tmp / 'poses.json').write_text(json.dumps(poses))
    meta = json.loads((tmp / 'meta.json').read_text())
    if meta.get('frameCount', len(poses)) != len(poses):
        raise InvalidCapture(f'meta.json frameCount {meta.get("frameCount")} for {len(poses)} frames')
    depth = json.loads((tmp / 'depth.json').read_text())
    depth.update(frames=depth_rows, frameCount=len(depth_rows))
    (tmp / 'depth.json').write_text(json.dumps(depth, ensure_ascii=False))
def main_merge_chunks():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--session', type=Path, required=True, help="the backend's record of the closed session (JSON)")
    ap.add_argument('--chunks', type=Path, required=True, help='folder holding chunk-0000.zip, chunk-0001.zip, ...')
    ap.add_argument('--out', type=Path, required=True, help='capture folder to create')
    a = ap.parse_args()
    out = a.out.resolve()
    session = json.loads(a.session.read_text())
    done = out / 'merged.json'
    if done.is_file() and json.loads(done.read_text()).get('session') == session:
        print(f'{out}: already merged', flush=True)
        return 0
    try:
        chunks = check(session, a.chunks)
    except InvalidCapture as error:
        out.parent.mkdir(parents=True, exist_ok=True)
        (out.parent / 'error.json').write_text(json.dumps(dict(
            code='INVALID_CAPTURE', message='촬영 파일이 온전하지 않아 다시 촬영이 필요합니다.', detail=str(error),
            stage='merge_chunks', retryable=False), ensure_ascii=False))
        print(f'invalid capture: {error}', file=sys.stderr, flush=True)
        return 2
    tmp = out.with_name(out.name + '.partial')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        merge(chunks, tmp)
    except InvalidCapture as error:
        shutil.rmtree(tmp, ignore_errors=True)
        (out.parent / 'error.json').write_text(json.dumps(dict(
            code='INVALID_CAPTURE', message='촬영 파일이 온전하지 않아 다시 촬영이 필요합니다.', detail=str(error),
            stage='merge_chunks', retryable=False), ensure_ascii=False))
        print(f'invalid capture: {error}', file=sys.stderr, flush=True)
        return 2
    (tmp / 'merged.json').write_text(json.dumps(dict(session=session), ensure_ascii=False))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f'{out}: {session["frameCount"]} frames from {len(chunks)} chunks', flush=True)
    return 0



def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


COMMANDS = {'prepare_capture': main_prepare_capture, 'merge_chunks': main_merge_chunks}


def main():
    """python -m dulleobang_ai.capture COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
