"""Reading a furniture capture (photos, LiDAR depth, ARKit poses), the floor, where the piece stands, the photos that
show it best, and the files SAM 3D reads.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import json
import math
import re
import sys

from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import numpy as np

from . import core as geometry, capture as capture_io, capture as fork_io
from .core import INSUFFICIENT_FRAMES, RECONSTRUCTION_FAILED, FurnitureError, plain, NO_DEPTH_MESSAGE, SCALE_UNRELIABLE, Floor, Located


MIN_FRAMES = 12            # the backend's minimum for a furniture capture (CaptureManifestNormalizer.java:63-64)
MAX_FRAMES = 300           # the backend's maximum for furniture (same line): more are read, with MANY_FRAMES
MIN_NORMAL_S = 1.0         # trackingNormalForS below this: the pose may still jump after a tracking recovery (V13)
MAX_BLUR_PX = 6.0          # saved frames are under 6 px already (CaptureRecorder.swift:557, FrameSampler.swift:218)
JUMP_DT_S, JUMP_M, JUMP_DEG = 0.5, 0.30, 30.0   # consecutive frames this close in time that moved this far
RIGID_TOLERANCE = 1e-3     # RigidTransformValidator.java:16-27
COORDINATE = 'arkit_world; meters; y-up; right-handed'                      # CaptureManifestNormalizer.java:69-71
ORIENTATION = 'sensor_native_landscape (not rotated; K matches the JPG)'    # :72-74
JSON_HEADER = dict(schemaVersion='1.0', unit='METER', matrixLayout='COLUMN_MAJOR', coordinateSystem='RH_Y_UP_Z_BACK')
JSON_PLATFORMS = ('ARKIT', 'ARCORE')    # ARCORE's conventions hold only by contract, never tested: ARCORE_POSES
FRAME_SUFFIXES = ('.jpg', '.jpeg', '.png')
DEPTH_SUFFIXES = ('.png',)
EXIF_ORIENTATION = 0x0112
MISSING_CONFIDENCE = 1     # a depth file without its confidence file: medium, usable for points, never for seen-through
EDGE_ABSOLUTE, EDGE_RELATIVE = 0.03, 0.05   # depth-edge rule of sam3d_scene.lidar_depth: span < 0.03 + 0.05 z
_DIGITS = re.compile(r'[0-9]+\Z')
@dataclass(eq=False)
class Frame:
    """One photo with its pose. T: 4x4 camera-to-world, OpenGL camera axes (poses.json T_wc as it is); K: 3x3 for the
    stored image; turns/roll_deg: geometry.upright_turns and roll_deg; usable/jump/why_not: S1."""
    frame_id: int
    ts: float
    T: np.ndarray
    K: np.ndarray
    width: int
    height: int
    image: Path
    depth: Path | None
    confidence: Path | None
    tracking_normal_s: float | None
    blur_px: float | None
    exposure_s: float | None
    iso: float | None
    torch: bool | None
    depth_source: str | None
    turns: int
    roll_deg: float
    usable: bool = True
    jump: bool = False
    why_not: str | None = None     # 'tracking' (trackingNormalForS < 1 s or tracking not normal) or 'blur'

    @property
    def centre(self):
        """Camera centre in the world."""
        return self.T[:3, 3].copy()

    @property
    def axis(self):
        """Unit optical axis in the world."""
        return geometry.camera_axis(self.T)

    @property
    def C(self):
        """OpenCV camera-to-world."""
        return geometry.to_opencv(self.T)

    @property
    def has_depth(self):
        return self.depth is not None

    def to_json(self):
        return dict(frameId=self.frame_id, ts=self.ts, T=self.T.tolist(), K=self.K.tolist(), width=self.width,
                    height=self.height, image=self.image.name, depth=self.depth is not None,
                    confidence=self.confidence is not None, trackingNormalForS=self.tracking_normal_s, blurPx=self.blur_px,
                    exposureS=self.exposure_s, iso=self.iso, torch=self.torch, depthSource=self.depth_source,
                    turns=self.turns, rollDeg=round(self.roll_deg, 3), usable=self.usable, jump=self.jump, whyNot=self.why_not)
@dataclass(eq=False)
class Capture:
    """One capture: its frames in ts order (dropped frames are gone; unusable ones stay, usable=False).
    color_size and depth_size are (width, height); depth_scale (sx, sy) maps colour pixels to depth pixels.
    warnings: codes for furniture.json (errors.WARNINGS); notes: what was found, for report.json."""
    root: Path
    route: str                     # 'zip' or 'json'
    kind: str
    frames: list[Frame]
    color_size: tuple[int, int]
    depth_size: tuple[int, int] | None
    depth_scale: tuple[float, float] | None
    floor_meta: float | None
    meta: dict
    warnings: list[str]
    notes: dict

    def has_depth(self) -> bool:
        """At least MIN_FRAMES usable frames with depth."""
        return sum(frame.depth is not None for frame in self.usable()) >= MIN_FRAMES

    def usable(self) -> list[Frame]:
        return [frame for frame in self.frames if frame.usable]

    def with_depth(self, usable=True) -> list[Frame]:
        """Frames with depth (only the usable ones by default)."""
        return [frame for frame in self.frames if frame.depth is not None and (frame.usable or not usable)]

    def by_id(self, frame_id) -> Frame:
        key = (id(self.frames), len(self.frames))            # rebuilt when the frame list is replaced or changes length
        if getattr(self, '_index_key', None) != key:
            self._index, self._index_key = {frame.frame_id: frame for frame in self.frames}, key
        try:
            return self._index[int(frame_id)]
        except KeyError:
            raise KeyError(f'no frame {frame_id} in {self.root}') from None

    def to_json(self, frames=True) -> dict:
        """Summary for report.json and WORK/frames.json (with every frame's row when `frames`)."""
        out = dict(root=str(self.root), route=self.route, kind=self.kind, frames_total=len(self.frames),
                   frames_usable=len(self.usable()), frames_with_depth=len(self.with_depth()), color_size=list(self.color_size),
                   depth_size=list(self.depth_size) if self.depth_size else None,
                   depth_scale=list(self.depth_scale) if self.depth_scale else None, floor_meta=self.floor_meta,
                   warnings=list(self.warnings), notes=_plain(self.notes))
        if frames:
            out['frames'] = [frame.to_json() for frame in self.frames]
        return out
def _plain(value):
    """notes as plain JSON (frameId keys become strings)."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
def _fail(detail, stage='S0'):
    raise FurnitureError(RECONSTRUCTION_FAILED, f'capture contract: {detail}', stage=stage)
def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        _fail(f'{Path(path).name} unreadable ({type(error).__name__}: {error})')
def _number(value):
    """A finite JSON number as float, else None (bools are not numbers)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)
def _integer(value):
    """A JSON integer >= 0, else None (the backend's integer(): CaptureCoordinates.java:20-25)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return int(value)
def _size(value):
    """[width, height] of positive integers as a tuple, else None."""
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(_integer(v) for v in value):
        return int(value[0]), int(value[1])
    return None
def _matrix(value, column_major_flat=True):
    """4x4 float matrix from nested rows (row-major, poses.json) or a flat list of 16 (column-major, as the backend
    reads both: CaptureCoordinates.java:27-40). None if malformed or not finite."""
    try:
        m = np.array(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if m.shape == (16,):
        m = m.reshape(4, 4).T if column_major_flat else m.reshape(4, 4)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        return None
    return m
def rigid_problem(T):
    """Why a 4x4 is not a rigid camera-to-world within RigidTransformValidator's 1e-3, or None."""
    if not np.allclose(T[3], [0, 0, 0, 1], atol=RIGID_TOLERANCE, rtol=0):
        return 'last row is not 0 0 0 1'
    R = T[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > RIGID_TOLERANCE:
        return 'rotation not orthonormal'
    if abs(np.linalg.det(R) - 1) > RIGID_TOLERANCE:
        return 'rotation determinant not 1'
    return None
def _intrinsics(value, width, height):
    """3x3 K from {fx, fy, cx, cy}, or (None, why): fx, fy > 0, 0 <= cx < width, 0 <= cy < height."""
    if not isinstance(value, dict):
        return None, 'K missing'
    fx, fy, cx, cy = (_number(value.get(key)) for key in ('fx', 'fy', 'cx', 'cy'))
    if None in (fx, fy, cx, cy):
        return None, 'K incomplete'
    if fx <= 0 or fy <= 0 or not 0 <= cx < width or not 0 <= cy < height:
        return None, f'K out of range (fx {fx}, fy {fy}, cx {cx}, cy {cy} for {width}x{height})'
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]), None
def list_numbered(folder, suffixes):
    """{int(stem): path} of the files in `folder` whose suffix is one of `suffixes` (any case) and whose stem is all
    digits, as the backend matches them (CaptureFrameAssembler.java:84-93), and the names that clash on one id."""
    found, clashes = {}, []
    if not folder.is_dir():
        return found, clashes
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffixes or not _DIGITS.match(path.stem):
            continue
        number = int(path.stem)
        if number in found:
            clashes.append(path.name)       # the backend refuses this (DUPLICATE_ID); keep the first by name
            continue
        found[number] = path
    return found, clashes
def _photo_check(path, width, height):
    """(None, orientation tag) when the photo decodes at width x height, else (why, None). JPEGs are decoded at an
    eighth of the size (draft mode), enough to find a truncated file; nothing is transposed."""
    try:
        with Image.open(path) as image:
            size = image.size
            orientation = image.getexif().get(EXIF_ORIENTATION)
            if size != (width, height):
                return f'photo is {size[0]}x{size[1]}, the pose says {width}x{height}', None
            if image.format == 'JPEG':
                image.draft('RGB', (max(1, width // 8), max(1, height // 8)))
            image.load()
    except Exception as error:                      # noqa: BLE001 - any decoder failure drops the frame
        return f'photo unreadable ({type(error).__name__}: {error})', None
    return None, orientation
def depth_problem(depth_path, confidence_path, depth_size):
    """Why a frame's depth files cannot be used, or None: depth uint16 of shape depthSize[::-1], confidence (when
    given) uint8 of the same shape with values 0, 1, 2."""
    try:
        depth = _load_depth(depth_path)
    except Exception as error:                      # noqa: BLE001
        return f'depth unreadable ({type(error).__name__}: {error})'
    if depth is None:
        return 'depth is not a 16-bit PNG'
    if depth_size is not None and depth.shape != (depth_size[1], depth_size[0]):
        return f'depth is {depth.shape[1]}x{depth.shape[0]}, depthSize says {depth_size[0]}x{depth_size[1]}'
    if confidence_path is not None:
        try:
            confidence = _load_confidence(confidence_path)
        except Exception as error:                  # noqa: BLE001
            return f'confidence unreadable ({type(error).__name__}: {error})'
        if confidence is None:
            return 'confidence is not an 8-bit PNG'
        if confidence.shape != depth.shape:
            return f'confidence is {confidence.shape[1]}x{confidence.shape[0]}, depth {depth.shape[1]}x{depth.shape[0]}'
        if confidence.max(initial=0) > 2:
            return f'confidence values up to {int(confidence.max())} (0, 1, 2 expected)'
    return None
def _load_depth(path):
    """uint16 millimetres, or None when the PNG is not 16-bit grey."""
    with Image.open(path) as image:
        if image.mode not in ('I;16', 'I;16L', 'I;16B', 'I'):
            return None
        values = np.asarray(image)
    if values.dtype != np.uint16:
        if values.min(initial=0) < 0 or values.max(initial=0) > 65535:
            return None
        values = values.astype(np.uint16)
    return values
def _load_confidence(path):
    """uint8, or None when the PNG is not 8-bit grey."""
    with Image.open(path) as image:
        if image.mode not in ('L', 'P'):
            return None
        values = np.asarray(image)
    return values.astype(np.uint8) if values.dtype != np.uint8 else values
def _locate_root(root):
    """The folder that holds meta.json (ZIP layout) or camera.json (JSON layout): CAPTURE_DIR itself, or its capture/
    subfolder (the app zips the folder as capture/...: CapturePackager.swift:4-7)."""
    root = Path(root)
    for folder in (root, root / 'capture'):
        if (folder / 'meta.json').is_file():
            return folder, 'zip'
    for folder in (root, root / 'capture'):
        if (folder / 'camera.json').is_file():
            return folder, 'json'
    _fail(f'no meta.json or camera.json in {root}')
def _zip_rows(folder):
    """meta.json and poses.json, checked as the backend checked them (a failure is a contract break)."""
    meta = _read_json(folder / 'meta.json')
    if not (folder / 'poses.json').is_file():
        _fail('poses.json missing')
    poses = _read_json(folder / 'poses.json')
    if not isinstance(meta, dict):
        _fail('meta.json is not an object')
    if not isinstance(poses, list) or not all(isinstance(row, dict) for row in poses):
        _fail('poses.json is not a list of objects')
    if meta.get('kind') != 'furniture':
        _fail(f"meta.kind is {meta.get('kind')!r}, not 'furniture'")
    if 'arSdk' in meta and meta['arSdk'] != 'ARKit':
        _fail(f"meta.arSdk is {meta['arSdk']!r}, not 'ARKit'")
    if not isinstance(meta.get('coordinate'), str) or not meta['coordinate'].startswith(COORDINATE):
        _fail(f"meta.coordinate is {meta.get('coordinate')!r}")
    if meta.get('imageOrientation') != ORIENTATION:
        _fail(f"meta.imageOrientation is {meta.get('imageOrientation')!r}")
    color_size = _size(meta.get('colorSize'))
    if color_size is None:
        _fail(f"meta.colorSize is {meta.get('colorSize')!r}, not [width, height]")
    if _integer(meta.get('frameCount')) != len(poses):
        _fail(f"meta.frameCount {meta.get('frameCount')!r} != {len(poses)} poses")
    ids, previous = set(), -math.inf
    for number, row in enumerate(poses):
        frame_id, ts = _integer(row.get('frameId')), _number(row.get('ts'))
        if frame_id is None:
            _fail(f"poses[{number}].frameId {row.get('frameId')!r} is not an integer >= 0")
        if frame_id in ids:
            _fail(f'frameId {frame_id} appears twice')
        if ts is None or ts <= previous:
            _fail(f"poses[{number}].ts {row.get('ts')!r} does not increase")
        ids.add(frame_id)
        previous = ts
    floor = _number(meta.get('floorHeightM'))
    return meta, poses, color_size, floor
def _zip_depth_info(folder, meta, color_size, notes):
    """(depth_size, depth_scale, depth files, confidence files) of a ZIP capture, (None, None, {}, {}) without depth."""
    depth_files, depth_clash = list_numbered(folder / 'depth', DEPTH_SUFFIXES)
    confidence_files, confidence_clash = list_numbered(folder / 'confidence', DEPTH_SUFFIXES)
    if depth_clash or confidence_clash:
        notes['duplicate_files'] = notes.get('duplicate_files', []) + depth_clash + confidence_clash
    info = None
    if (folder / 'depth.json').is_file():
        info = _read_json(folder / 'depth.json')
        if not isinstance(info, dict):
            _fail('depth.json is not an object')
    if not depth_files:
        if info is not None:
            notes['depth_json_without_files'] = True
        return None, None, {}, {}
    depth_size = None
    if info is not None:
        # the backend accepted only a depth.json that agrees with meta.json (CaptureFrameAssembler.java:102-110)
        if 'colorSize' in info and _size(info.get('colorSize')) != color_size:
            _fail(f"depth.json colorSize {info.get('colorSize')!r} != meta.colorSize {list(color_size)}")
        depth_size = _size(info.get('depthSize'))
        if 'depthSize' in info and depth_size is None:
            _fail(f"depth.json depthSize {info.get('depthSize')!r} is not [width, height]")
    meta_depth = _size(meta.get('depthSize'))
    if meta_depth is not None and depth_size is not None and meta_depth != depth_size:
        _fail(f'depth.json depthSize {list(depth_size)} != meta.depthSize {list(meta_depth)}')
    depth_size = depth_size or meta_depth
    if depth_size is None:                           # neither file says: the first readable depth PNG does
        notes['depth_size_from_files'] = True
        for path in depth_files.values():
            try:
                values = _load_depth(path)
            except Exception:                        # noqa: BLE001
                continue
            if values is not None:
                depth_size = (values.shape[1], values.shape[0])
                break
        if depth_size is None:
            return None, None, depth_files, confidence_files
    scale = info.get('colorToDepthScale') if info is not None else None
    if isinstance(scale, (list, tuple)) and len(scale) == 2 and all(_number(v) and _number(v) > 0 for v in scale):
        depth_scale = (float(scale[0]), float(scale[1]))
    else:
        depth_scale = (depth_size[0] / color_size[0], depth_size[1] / color_size[1])
        notes['depth_scale_from_sizes'] = True
    return depth_size, depth_scale, depth_files, confidence_files
def _read_zip(folder, notes, warnings):
    meta, poses, color_size, floor = _zip_rows(folder)
    images, clashes = list_numbered(folder / 'frames', FRAME_SUFFIXES)
    if clashes:
        notes['duplicate_files'] = clashes
    if not any(_integer(row.get('frameId')) in images for row in poses):
        _fail(f'no photo in frames/ belongs to a pose (frames/ holds {len(images)} numbered photos)')
    depth_size, depth_scale, depth_files, confidence_files = _zip_depth_info(folder, meta, color_size, notes)
    rows, dropped = [], {}
    for row in poses:
        frame_id = int(row['frameId'])
        width, height = row.get('width'), row.get('height')
        if _integer(width) is None or _integer(height) is None or (width, height) != color_size:
            dropped[frame_id] = f'pose size {width}x{height} is not colorSize {color_size[0]}x{color_size[1]}'
            continue
        K, why = _intrinsics(row.get('K'), width, height)
        T = _matrix(row.get('T_wc'))
        why = why or ('T_wc malformed' if T is None else rigid_problem(T))
        if why:
            dropped[frame_id] = why
            continue
        if frame_id not in images:
            dropped[frame_id] = 'no photo in frames/'
            continue
        depth = confidence = None
        if row.get('depth') is not False and depth_files:      # a pose with depth: false has none, whatever is on disk
            if frame_id not in depth_files:
                notes.setdefault('depth_dropped', {})[frame_id] = 'no depth file'
            elif depth_size is None:
                notes.setdefault('depth_dropped', {})[frame_id] = 'depth size unknown (no depth.json, no meta.depthSize, no readable depth PNG)'
            else:
                depth, confidence = depth_files[frame_id], confidence_files.get(frame_id)
        rows.append(dict(frame_id=frame_id, ts=float(row['ts']), T=T, K=K, width=width, height=height,
                         image=images[frame_id], depth=depth, confidence=confidence,
                         tracking=row.get('tracking'), tracking_normal_s=_number(row.get('trackingNormalForS')),
                         blur_px=_number(row.get('blurPx')), exposure_s=_number(row.get('exposureS')), iso=_number(row.get('iso')),
                         torch=row.get('torch') if isinstance(row.get('torch'), bool) else None,
                         depth_source=row.get('depthSource') if isinstance(row.get('depthSource'), str) else None))
    return dict(meta=meta, color_size=color_size, depth_size=depth_size, depth_scale=depth_scale, floor=floor,
                rows=rows, dropped=dropped, listed=len(poses))
def _read_json_layout(folder, notes, warnings):
    camera = _read_json(folder / 'camera.json')
    if not isinstance(camera, dict):
        _fail('camera.json is not an object')
    for key, wanted in JSON_HEADER.items():
        if camera.get(key) != wanted:
            _fail(f'camera.json {key} is {camera.get(key)!r}, not {wanted!r}')
    if camera.get('platform') not in JSON_PLATFORMS:
        _fail(f"camera.json platform is {camera.get('platform')!r}")
    if camera['platform'] == 'ARCORE':
        warnings.append('ARCORE_POSES')
    notes['platform'] = camera['platform']
    frames = camera.get('frames')
    if not isinstance(frames, list) or not all(isinstance(row, dict) for row in frames):
        _fail('camera.json frames is not a list of objects')
    images = {}
    folder_images = folder / 'images'
    if folder_images.is_dir():
        for path in sorted(folder_images.iterdir()):
            if path.is_file() and path.suffix.lower() in FRAME_SUFFIXES:
                images.setdefault(path.stem, path)
    seen, previous = set(), -1
    for number, row in enumerate(frames):
        name, stamp = row.get('imageClientFileId'), _integer(row.get('timestampUs'))
        if not isinstance(name, str) or not name:
            _fail(f'frames[{number}].imageClientFileId missing')
        if name in seen:
            _fail(f'imageClientFileId {name} appears twice')
        if stamp is None or stamp <= previous:
            _fail(f"frames[{number}].timestampUs {row.get('timestampUs')!r} does not increase")
        seen.add(name)
        previous = stamp
    if frames and not any(row['imageClientFileId'] in images for row in frames):
        _fail(f'no file in images/ is named after an imageClientFileId ({len(images)} images there)')
    sizes = [(row.get('widthPx'), row.get('heightPx')) for row in frames if _integer(row.get('widthPx')) and _integer(row.get('heightPx'))]
    color_size = max(set(sizes), key=sizes.count) if sizes else (0, 0)
    rows, dropped = [], {}
    for number, row in enumerate(frames):
        width, height = row.get('widthPx'), row.get('heightPx')
        if not _integer(width) or not _integer(height):
            dropped[number] = 'widthPx/heightPx missing'
            continue
        K, why = _intrinsics(row.get('intrinsics'), width, height)
        flat = row.get('cameraToWorld')               # camera.json holds flat column-major matrices only (openapi.json:11649)
        T = _matrix(flat) if isinstance(flat, list) and len(flat) == 16 else None
        why = why or ('cameraToWorld malformed' if T is None else rigid_problem(T))
        if row.get('trackingState') != 'NORMAL':
            why = why or f"trackingState {row.get('trackingState')!r}"
        if why:
            dropped[number] = why
            continue
        if row['imageClientFileId'] not in images:
            dropped[number] = 'no image file'
            continue
        rows.append(dict(frame_id=number, ts=row['timestampUs'] / 1e6, T=T, K=K, width=width, height=height,
                         image=images[row['imageClientFileId']], depth=None, confidence=None, tracking='normal',
                         tracking_normal_s=None, blur_px=None, exposure_s=None, iso=None, torch=None, depth_source=None))
    meta = {key: value for key, value in camera.items() if key != 'frames'}
    return dict(meta=meta, color_size=color_size, depth_size=None, depth_scale=None, floor=None, rows=rows,
                dropped=dropped, listed=len(frames))
def load_capture(root: Path, verify_images: bool = True) -> Capture:
    """S0 and S1: the capture at `root` (its folder, or the folder above capture/) as a Capture. Raises FurnitureError:
    RECONSTRUCTION_FAILED when the capture breaks the contract the backend enforced, INSUFFICIENT_FRAMES when fewer
    than MIN_FRAMES usable frames remain. With verify_images False the photos are only opened, not decoded."""
    folder, route = _locate_root(root)
    notes, warnings = dict(layout_folder=str(folder)), []
    found = _read_zip(folder, notes, warnings) if route == 'zip' else _read_json_layout(folder, notes, warnings)
    rows, dropped = found['rows'], dict(found['dropped'])

    # photos: decodable at the pose's size; EXIF orientation reported, never applied
    def check(row):
        if verify_images:
            return _photo_check(row['image'], row['width'], row['height'])
        try:
            with Image.open(row['image']) as image:
                if image.size != (row['width'], row['height']):
                    return f'photo is {image.size[0]}x{image.size[1]}, the pose says {row["width"]}x{row["height"]}', None
                return None, image.getexif().get(EXIF_ORIENTATION)
        except Exception as error:                  # noqa: BLE001
            return f'photo unreadable ({type(error).__name__}: {error})', None
    with ThreadPoolExecutor(max_workers=4) as pool:
        checked = list(pool.map(check, rows))
    kept, rotated = [], {}
    for row, (why, orientation) in zip(rows, checked):
        if why:
            dropped[row['frame_id']] = why
            continue
        if orientation not in (None, 1):
            rotated[row['frame_id']] = int(orientation)
        kept.append(row)
    if rotated:
        warnings.append('EXIF_ORIENTATION_IGNORED')
        notes['exif_orientation'] = rotated

    # depth files: pixels checked here, the backend never decoded them
    depth_dropped = notes.pop('depth_dropped', {})
    for row in kept:
        if row['depth'] is None:
            continue
        why = depth_problem(row['depth'], row['confidence'], found['depth_size'])
        if why:
            depth_dropped[row['frame_id']] = why
            row['depth'] = row['confidence'] = None
        elif row['confidence'] is None:
            notes.setdefault('confidence_missing', []).append(row['frame_id'])
    if depth_dropped:
        warnings.append('DEPTH_UNREADABLE')
        notes['depth_dropped'] = depth_dropped
    if dropped:
        warnings.append('FRAMES_DROPPED')
        notes['dropped'] = dropped
    notes['frames_listed'], notes['frames_read'] = found['listed'], len(kept)
    if found['listed'] > MAX_FRAMES:
        warnings.append('MANY_FRAMES')
    if len(kept) < MIN_FRAMES:
        raise FurnitureError(INSUFFICIENT_FRAMES, f'{len(kept)} readable frames of {found["listed"]} listed, {MIN_FRAMES} needed'
                             + (f'; dropped: {_summary(dropped)}' if dropped else ''), stage='S0')

    frames = [_frame(row) for row in kept]
    _quality(frames, notes)
    capture = Capture(root=folder, route=route, kind='furniture', frames=frames, color_size=tuple(found['color_size']),
                      depth_size=found['depth_size'] if any(f.depth is not None for f in frames) else None,
                      depth_scale=found['depth_scale'] if any(f.depth is not None for f in frames) else None,
                      floor_meta=found['floor'], meta=found['meta'], warnings=warnings, notes=notes)
    usable = len(capture.usable())
    if usable < MIN_FRAMES:
        why = notes.get('unusable', {})
        raise FurnitureError(INSUFFICIENT_FRAMES, f'{usable} usable frames of {len(frames)} read, {MIN_FRAMES} needed'
                             + (f'; unusable: {_summary(why)}' if why else ''), stage='S1')
    return capture
def _summary(reasons):
    """'reason x count' over a {frameId: reason} dict, most common first."""
    counts = {}
    for reason in reasons.values():
        counts[reason] = counts.get(reason, 0) + 1
    return ', '.join(f'{reason} x{count}' for reason, count in sorted(counts.items(), key=lambda item: -item[1]))
def _frame(row):
    turns = geometry.upright_turns(row['T'])
    return Frame(frame_id=row['frame_id'], ts=row['ts'], T=row['T'], K=row['K'], width=int(row['width']), height=int(row['height']),
                 image=row['image'], depth=row['depth'], confidence=row['confidence'], tracking_normal_s=row['tracking_normal_s'],
                 blur_px=row['blur_px'], exposure_s=row['exposure_s'], iso=row['iso'], torch=row['torch'],
                 depth_source=row['depth_source'], turns=turns, roll_deg=geometry.roll_deg(row['T'], turns),
                 usable=row['tracking'] == 'normal', why_not=None if row['tracking'] == 'normal' else 'tracking')
def _quality(frames, notes):
    """S1 flags in place: usable (tracking, blur) and jumps between consecutive frames."""
    unusable = {}
    for frame in frames:
        if frame.why_not is None and frame.tracking_normal_s is not None and frame.tracking_normal_s < MIN_NORMAL_S:
            frame.why_not = 'tracking'
        if frame.why_not is None and frame.blur_px is not None and frame.blur_px > MAX_BLUR_PX:
            frame.why_not = 'blur'
        frame.usable = frame.why_not is None
        if not frame.usable:
            unusable[frame.frame_id] = frame.why_not
    jumps = []
    ordered = sorted(frames, key=lambda frame: frame.ts)
    for one, two in zip(ordered, ordered[1:]):
        if two.ts - one.ts > JUMP_DT_S:
            continue
        moved = float(np.linalg.norm(two.T[:3, 3] - one.T[:3, 3]))
        turned = geometry.rotation_angle_deg(one.T[:3, :3].T @ two.T[:3, :3])
        if moved > JUMP_M or turned > JUMP_DEG:
            one.jump = two.jump = True
            jumps.append([one.frame_id, two.frame_id, round(moved, 3), round(turned, 1)])
    if unusable:
        notes['unusable'] = unusable
    if jumps:
        notes['jumps'] = jumps
    notes['turns'] = {t: sum(frame.turns == t for frame in frames) for t in range(4) if any(frame.turns == t for frame in frames)}
    sources = {}
    for frame in frames:
        if frame.depth_source:
            sources[frame.depth_source] = sources.get(frame.depth_source, 0) + 1
    if sources:
        notes['depth_sources'] = sources
def read_depth(capture, frame):
    """(z float32 (h, w) metres, 0 = none; confidence uint8 (h, w)) of one frame, sensor orientation, or None when the
    frame has no depth or its files fail the checks of load_capture. Missing confidence reads as MISSING_CONFIDENCE."""
    if frame.depth is None:
        return None
    try:
        depth = _load_depth(frame.depth)
        confidence = None if frame.confidence is None else _load_confidence(frame.confidence)
    except Exception:                               # noqa: BLE001 - the file changed or vanished since load_capture
        return None
    if depth is None or (capture.depth_size is not None and depth.shape != (capture.depth_size[1], capture.depth_size[0])):
        return None
    if confidence is None:
        if frame.confidence is not None:
            return None
        confidence = np.full(depth.shape, MISSING_CONFIDENCE, np.uint8)
    if confidence.shape != depth.shape or confidence.max(initial=0) > 2:
        return None
    return depth.astype(np.float32) * np.float32(0.001), confidence
def depth_K(capture, frame) -> np.ndarray:
    """Intrinsics of the frame's depth map: geometry.scaled(K, colorToDepthScale) (V14)."""
    if capture.depth_scale is None:
        raise ValueError(f'{capture.root} has no depth')
    return geometry.scaled(frame.K, capture.depth_scale)
def _window(values, reduce):
    """3x3 minimum or maximum (reduce = np.minimum / np.maximum) of a 2-D array, the image border ignored (edge padding
    only repeats values the window already holds), as cv2.erode / cv2.dilate with their default border."""
    padded = np.pad(values, 1, mode='edge')
    height, width = values.shape
    out = padded[1:-1, 1:-1].copy()
    for dy in range(3):
        for dx in range(3):
            reduce(out, padded[dy:dy + height, dx:dx + width], out=out)
    return out
def off_edges(z):
    """bool (h, w): pixels with depth that are not on a depth edge. A pixel is on an edge when the depths in its 3x3
    neighbourhood span 0.03 + 0.05 z or more: LiDAR mixes the surfaces on both sides there (sam3d_scene.lidar_depth;
    pixels without depth neither count as nearest nor as farthest)."""
    z = np.asarray(z)
    valid = z > 0
    nearest = _window(np.where(valid, z, np.inf).astype(z.dtype), np.minimum)
    farthest = _window(z, np.maximum)
    return valid & (farthest - nearest < EDGE_ABSOLUTE + EDGE_RELATIVE * z)
def clean_depth(capture, frame, min_conf=1, drop_edges=True):
    """(z, confidence) of read_depth with z set to 0 where confidence < min_conf and, with drop_edges, on depth edges
    (the edge test runs after the confidence cut, as the repo's Capture.depth + lidar_depth do). None without depth."""
    read = read_depth(capture, frame)
    if read is None:
        return None
    z, confidence = read
    z = np.where(confidence >= min_conf, z, np.float32(0))
    if drop_edges:
        z = np.where(off_edges(z), z, np.float32(0))
    return z, confidence
def resample_mask(mask, shape):
    """A bool mask of any size (sensor orientation) sampled at the pixel centres of an image of `shape` (h, w):
    nearest neighbour, the half-pixel rule of geometry.scaled."""
    mask = np.asarray(mask, bool)
    if mask.shape == tuple(shape):
        return mask
    rows = np.minimum(((np.arange(shape[0]) + 0.5) * mask.shape[0] / shape[0]).astype(int), mask.shape[0] - 1)
    cols = np.minimum(((np.arange(shape[1]) + 0.5) * mask.shape[1] / shape[1]).astype(int), mask.shape[1] - 1)
    return mask[rows[:, None], cols[None, :]]
@dataclass(eq=False)
class DepthPixels:
    """The depth pixels depth_samples() kept: world points with their pixel (row, col) in the depth map, depth z and
    confidence, and the depth map's K and shape."""
    points: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    z: np.ndarray
    confidence: np.ndarray
    K: np.ndarray
    shape: tuple[int, int]
def depth_samples(capture, frame, step=1, min_conf=1, mask=None, drop_edges=True, near=None, far=None):
    """Back-projected depth pixels of one frame (DepthPixels), or None without depth. Kept: confidence >= min_conf,
    off depth edges (drop_edges), near <= z <= far when given (tested after the edge rule, so a range cut never hides
    an edge), under `mask` (any size, sensor orientation; resampled to the depth map), every `step`-th row and column."""
    cleaned = clean_depth(capture, frame, min_conf=min_conf, drop_edges=drop_edges)
    if cleaned is None:
        return None
    z, confidence = cleaned
    keep = z > 0
    if near is not None:
        keep &= z >= near
    if far is not None:
        keep &= z <= far
    if mask is not None:
        keep &= resample_mask(mask, z.shape)
    K = depth_K(capture, frame)
    points, rows, cols = geometry.back_project(np.where(keep, z, 0), K, frame.T, step=step, return_pixels=True)
    return DepthPixels(points=points, rows=rows, cols=cols, z=z[rows, cols].astype(float), confidence=confidence[rows, cols],
                       K=K, shape=z.shape)


SCENE = 'obj00'            # the one piece of a furniture job; the fork's folder names (sam3d_scene.py objNN)
NAME = 'furniture'
MASK_PROMPT = 'object'     # the mask folder's name, passed to the fork by sam3d_infer.py (views.json mask_prompt)
POINTMAP_SCALE = 0.5       # pointmap grid / photo size (sam3d_scene.py POINTMAP_SCALE); the fork resizes it to the photo
CLOUD_STEP = 3             # every third pointmap pixel goes into scene.glb, about LiDAR's own resolution (sam3d_scene.py)
MAX_SIDE = 2048            # longest side of a written photo; the app's 1920 x 1440 photos stay as they are
DEPTH_NEAR, DEPTH_FAR = 0.2, 6.0   # LiDAR used between these (mesh_pipeline.Capture.depth: depth > 0.2 and < 6)
MIN_CONFIDENCE = 1         # confidence 0 is ARKit's 'low' (mesh_pipeline.Capture.depth keeps >= 1)
MIN_CLOUD = 64             # the fork's grounding needs at least 64 finite scene points
GROUND_PLANE = [0.0, 1.0, 0.0, 0.0]   # y = 0 of the aligned frame: the floor
CHECK_MARGIN = 0.05        # B1 grown by 5 cm
CHECK_LOW, CHECK_FAIL = 0.7, 0.3   # warn CONVENTION_CHECK_LOW under 0.7, RECONSTRUCTION_FAILED under 0.3
CHECK_ERODE_PX = 2         # the mask eroded by 2 px of a 960 px wide pointmap grid, as sam3d_world.measured_points'
CHECK_GRID_WIDTH = 960


GRID_STEPS = 9             # B1's 9 x 9 x 9 grid (sam3d_scene.box_grid)
NEAR_M = 0.2               # grid points nearer the camera plane than this are not in front (rate_view: local z > 0.2)
REFERENCE_AREA = 1920 * 1440   # the photo size the pixel numbers are for: the app's colorSize, the room code's photos
MIN_PIXELS = 8000          # fewer mask pixels: the photo shows too little (sam3d_scene.choose_views)
FULL_PIXELS = 60000        # no gain beyond about 250 px across (sam3d_scene.rate_view)
INSIDE_SHARE = 0.5         # of the best inside (sam3d_scene.choose_views)
MIN_LIDAR = 0.10           # a view needs at least this share of LiDAR pixels on the item
REFERENCE_LIDAR = 0.3      # view 0 prefers at least this
FULL_LIDAR = 0.7           # the lidar factor saturates here
MOST_COVERED = 0.5         # sam3d_scene.MOST_COVERED
MAX_ROLL_DEG = 30.0
REFERENCE_ROLL_DEG = 15.0  # view 0
BLUR_PX = 16.0             # max(0.5, 1 - blurPx / 16): the app's score (FurnitureShots.swift:389-393)
BORDER_SHARE = 0.02
BORDER_WEIGHT = 0.7
CROP_MARGIN = 0.10         # the crop is the mask's box grown by 10 % of its size on each side
SHARP_SIDE = 512           # the crop's longest side when its Laplacian is measured
SPREAD_DEG = 40.0          # sam3d_scene.SPREAD: two views this far apart are different viewpoints
GAIN_FLOOR = 0.25          # sam3d_scene.choose_views: a photo from where one was chosen is worth a quarter of its score
GAIN_STOP = 0.1            # sam3d_scene.choose_views: what is left gains under 0.1 x the reference score
MIN_GAP_DEG = 30.0         # views at least this far apart in yaw (the app's minShotYawGapDeg: FurnitureShots.swift:123, :759)
HIGH_DEG = 35.0
HIGH_SCORE = 0.5           # ... when that frame scores at least half of view 0
FEW_VIEWS = 3              # FEW_VIEWS under 3
YAW_BIN_DEG, MIN_YAW_BINS = 30.0, 6    # LOW_COVERAGE
BACK_SPAN_DEG = 180.0      # BACK_NOT_SEEN
TOP_DEG = 15.0             # TOP_NOT_SEEN
BLURRY = 0.8               # BLURRY_VIEWS
LIGHT_EV = 0.5             # MIXED_LIGHTING: log2(exposure time x ISO) within +-0.5 of the median
def touches_border(mask) -> bool:
    """The mask's box comes within BORDER_SHARE of the image size of a border (pixel centres at whole numbers, the
    image from -0.5 to size - 0.5)."""
    mask = np.asarray(mask, bool)
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(rows):
        return False
    height, width = mask.shape
    return bool(rows[0] + 0.5 < BORDER_SHARE * height or height - 0.5 - rows[-1] < BORDER_SHARE * height
                or cols[0] + 0.5 < BORDER_SHARE * width or width - 0.5 - cols[-1] < BORDER_SHARE * width)
def score(rating) -> float:
    """the score of one rating (its sharpness already divided by the median)."""
    value = (rating.inside ** 2 * math.sqrt(max(rating.fill, 0.0))
             * min(1.0, math.sqrt(rating.pixels * rating.pixel_scale / FULL_PIXELS)) * min(1.0, rating.lidar / FULL_LIDAR)
             * (1.0 - rating.covered) * max(0.5, 1.0 - (rating.blur_px or 0.0) / BLUR_PX) * min(1.0, rating.sharpness))
    return float(value * (BORDER_WEIGHT if rating.touches_border else 1.0))
def _angle_deg(one, other):
    return math.degrees(math.acos(float(np.clip(np.dot(one.direction, other.direction), -1.0, 1.0))))
def gain(rating, chosen) -> float:
    """sam3d_scene.choose_views' gain: the score, times 0.25 + 0.75 min(1, angle / SPREAD) with angle the smallest
    angle (seen from B1's centre) to a chosen view."""
    angle = min((_angle_deg(rating, other) for other in chosen), default=180.0)
    return rating.score * (GAIN_FLOOR + (1 - GAIN_FLOOR) * min(1.0, angle / SPREAD_DEG))
def yaw_span_deg(yaws) -> float:
    """The smallest arc (degrees) that holds every yaw: 360 minus the largest gap between neighbours round the circle."""
    yaws = np.sort(np.asarray(yaws, float) % 360.0)
    if len(yaws) < 2:
        return 0.0
    gaps = np.diff(np.r_[yaws, yaws[0] + 360.0])
    return float(360.0 - gaps.max())


MAX_FRAMES_floor = 60            # frames read for the floor, spread in time
STEP = 2                   # every 2nd depth pixel of the app's 256 x 192 maps ...
THIN_FROM = 192            # ... thinned only from this width up; narrower maps are read at every pixel
NEAR, FAR = 0.2, 5.0       # depth range used, metres
MIN_CONF = 1               # ARKit confidence medium or high
BIN = 0.01                 # coarse height histogram bin
SMOOTH = np.array([0.25, 0.5, 0.25])
HALF = 0.015               # a layer's points lie within this of its height
LAYER_MIN, LAYER_SHARE = 150, 0.001   # a layer holds at least max(150, 0.001 N) points (the app's 150: README_app.md:132)
FLANK = 0.02               # a peak this close to a fuller one is its flank, not a layer of its own
RING = (0.3, 2.5)          # metres from the item centre where a layer must surround it
QUADRANT_POINTS = 30       # points a quadrant needs to count as filled
QUADRANTS = 3              # filled quadrants a surrounding layer needs
QUADRANT_TURNS = np.arange(0.0, 90.0, 10.0)   # the quadrant test must hold with the quadrants turned by each of these
FULLER, FULLER_WITHIN = 3.0, 0.25   # the app's rule: a layer 3 times fuller within 0.25 m above the lowest wins
LOWEST_PERCENTILE = 0.5    # no layer at all: this percentile of the heights near the item
REFLECTION = 0.05          # points this far under the floor are reflections
CAMERA_HEIGHT = (0.5, 2.2) # plausible median camera height above the floor, metres
MISMATCH = 0.03            # FLOOR_MISMATCH against meta.floorHeightM
WINDOW = 0.03              # S2b: points within this of the coarse floor. had 0.15 m, but S2 already
OUTSIDE = (0.05, 1.0)      # S2b: horizontal distance outside the box footprint
FINE_BIN = 0.005           # S2b histogram bin
REFINE_MIN = 500           # S2b needs this many points
PLANE_ROUNDS = 3           # S2b plane fits: the first to the band round the peak, then to the band round the plane
NOT_LEVEL_DEG = 3.0        # FLOOR_NOT_LEVEL
STEEPEST_DEG = 30.0        # a fitted plane steeper than this is no floor (points along one line fit any plane through it):
def sample_frames(frames, limit=MAX_FRAMES_floor):
    """The usable frames with depth, at most `limit` of them spread evenly in time."""
    chosen = sorted((frame for frame in frames if frame.usable and frame.depth is not None), key=lambda frame: frame.ts)
    if len(chosen) > limit:
        picks = np.unique(np.round(np.linspace(0, len(chosen) - 1, limit)).astype(int))
        chosen = [chosen[index] for index in picks]
    return chosen
def sample_step(capture):
    """Depth pixel step of the S2 points: STEP on maps THIN_FROM px wide or more, else every pixel."""
    width = capture.depth_size[0] if capture.depth_size else 0
    return STEP if width >= THIN_FROM else 1
def floor_points(capture, frames, limit=MAX_FRAMES_floor):
    """The S2 points: (points (N, 3) in the world, owner (N,) index of each point's frame in `used`, used frames).
    Confident (>= MIN_CONF) depth pixels off depth edges, NEAR-FAR m, every sample_step() pixel of up to `limit`
    usable frames spread in time. locate.provisional_box() fuses the same points into B0."""
    used, clouds, owners = [], [], []
    step = sample_step(capture)
    for frame in sample_frames(frames, limit):
        samples = capture_io.depth_samples(capture, frame, step=step, min_conf=MIN_CONF, drop_edges=True, near=NEAR, far=FAR)
        if samples is None or not len(samples.points):
            continue
        clouds.append(samples.points)
        owners.append(np.full(len(samples.points), len(used)))
        used.append(frame)
    if not clouds:
        return np.zeros((0, 3)), np.zeros(0, int), used
    return np.concatenate(clouds), np.concatenate(owners), used
def find_layers(heights, minimum=None):
    """Horizontal layers in a set of point heights, lowest first: dicts with `height` (median of the points within
    HALF of the peak), `support` (their number), `peak` (the histogram bin centre). A layer is a peak of the 1 cm
    histogram smoothed by SMOOTH holding at least `minimum` points within +-HALF (default max(LAYER_MIN,
    LAYER_SHARE N)); peaks are taken fullest first and one within FLANK of a peak already taken is dropped."""
    y = np.sort(np.asarray(heights, float))
    if not len(y):
        return []
    need = max(LAYER_MIN, LAYER_SHARE * len(y)) if minimum is None else minimum
    low = np.floor(y[0] / BIN) * BIN - 2 * BIN                  # empty bins at both ends: a peak there has neighbours
    edges = low + BIN * np.arange(int(np.ceil((y[-1] - low) / BIN)) + 3)
    smooth = np.convolve(np.histogram(y, edges)[0].astype(float), SMOOTH, mode='same')
    radius = int(round(FLANK / BIN))
    taken, layers = [], []
    for index in np.argsort(-smooth, kind='stable'):
        if smooth[index] <= 0:
            break
        if any(abs(int(index) - other) <= radius for other in taken):
            continue
        if smooth[index] < smooth[max(index - 1, 0)] or smooth[index] < smooth[min(index + 1, len(smooth) - 1)]:
            continue
        taken.append(int(index))
        peak = float(edges[index] + BIN / 2)
        a, b = _within(y, peak)
        if b - a < need:
            continue
        height = float(np.median(y[a:b]))
        a, b = _within(y, height)
        if b - a >= need:
            layers.append(dict(height=height, support=int(b - a), peak=peak))
    return sorted(layers, key=lambda layer: layer['height'])
def _within(sorted_y, height):
    """Index range of the sorted heights within HALF of `height`."""
    return int(np.searchsorted(sorted_y, height - HALF, side='left')), int(np.searchsorted(sorted_y, height + HALF, side='right'))
def quadrant_counts(points, centre_xz, turns=QUADRANT_TURNS):
    """(len(turns), 4) point counts of the 4 azimuth quadrants round centre_xz, for the points RING[0]-RING[1] m
    from it horizontally, with the quadrants turned by each of `turns` degrees."""
    offset = np.asarray(points, float)[:, [0, 2]] - np.asarray(centre_xz, float)
    distance = np.hypot(offset[:, 0], offset[:, 1])
    ring = (distance >= RING[0]) & (distance <= RING[1])
    azimuth = np.degrees(np.arctan2(offset[ring, 0], offset[ring, 1]))
    counts = np.zeros((len(turns), 4), int)
    for row, turn in enumerate(turns):
        quadrant = np.minimum(((azimuth - turn) % 360.0 // 90.0).astype(int), 3)
        counts[row] = np.bincount(quadrant, minlength=4)
    return counts
def surrounds(points, centre_xz):
    """(surrounds, fewest filled quadrants over the turns, counts): at least QUADRANTS quadrants with QUADRANT_POINTS
    points each, whichever way the quadrants are turned."""
    counts = quadrant_counts(points, centre_xz)
    fewest = int((counts >= QUADRANT_POINTS).sum(1).min())
    return fewest >= QUADRANTS, fewest, counts
def app_rule(layers):
    """The app's floor rule on layers (lowest first): the lowest, unless a layer within FULLER_WITHIN above it holds
    FULLER times its points; then the fullest such layer (README_app.md:132-135)."""
    lowest = layers[0]
    fuller = [layer for layer in layers[1:] if layer['height'] - lowest['height'] <= FULLER_WITHIN
              and layer['support'] >= FULLER * lowest['support']]
    return max(fuller, key=lambda layer: layer['support']) if fuller else lowest
def fit_plane(points):
    """Least-squares plane of points: (unit normal with a non-negative y, centroid). The normal is the smallest principal
    axis of the centred points, the vector an SVD of them gives."""
    points = np.asarray(points, float)
    middle = points.mean(0)
    normal = np.linalg.eigh(np.cov((points - middle).T))[1][:, 0]
    return (normal if normal[1] >= 0 else -normal), middle
def tilt_deg(normal):
    """Angle of a plane normal from +y, degrees."""
    return float(np.degrees(np.arccos(np.clip(abs(normal[1]) / np.linalg.norm(normal), -1.0, 1.0))))
def heights_at(points, normal, centre_xz):
    """Each point's height carried along the plane with `normal` to the vertical through centre_xz."""
    points = np.asarray(points, float)
    return points[:, 1] + (normal[0] * (points[:, 0] - centre_xz[0]) + normal[2] * (points[:, 2] - centre_xz[1])) / normal[1]
def footprint_distance(box, points):
    """Horizontal distance (N,) of points from a Box's footprint rectangle (0 inside)."""
    local = box.to_local(points)
    out1 = np.maximum(np.abs(local[:, 0]) - box.sides[0] / 2, 0.0)
    out2 = np.maximum(np.abs(local[:, 2]) - box.sides[1] / 2, 0.0)
    return np.hypot(out1, out2)
def camera_height(frames, y):
    """Median height of the usable frames' cameras above y, or None without usable frames."""
    heights = [frame.T[1, 3] - y for frame in frames if frame.usable]
    return float(np.median(heights)) if heights else None
def _plausible(height):
    return height is not None and CAMERA_HEIGHT[0] <= height <= CAMERA_HEIGHT[1]
def _centre_xz(near_xz):
    """near_xz as (x, z): None, an (x, z) pair or an (x, y, z) point."""
    if near_xz is None:
        return None
    near = np.asarray(near_xz, float).ravel()
    if near.size == 3:
        return near[[0, 2]]
    if near.size == 2:
        return near
    raise ValueError(f'near_xz must be (x, z) or (x, y, z), got {near_xz!r}')
def _checks(capture, frames, y, points, estimated, detail):
    """The checks both stages end with: camera height, reflections, meta floor. Returns the warnings they raise
    besides FLOOR_ESTIMATED (which the caller adds from `estimated`)."""
    warnings = []
    height = camera_height(frames, y)
    detail['camera_height_m'] = height
    if not _plausible(height) and 'camera_height' not in estimated:
        estimated.append('camera_height')
    detail['reflections'] = int((points[:, 1] < y - REFLECTION).sum())
    detail['meta_floor'] = capture.floor_meta
    if capture.floor_meta is not None:
        detail['meta_difference_m'] = float(y - capture.floor_meta)
        if abs(y - capture.floor_meta) > MISMATCH:
            warnings.append('FLOOR_MISMATCH')
    return warnings
def _no_depth(frames):
    if not any(frame.usable and frame.depth is not None for frame in frames):
        raise FurnitureError(SCALE_UNRELIABLE, 'S2: no usable frame has LiDAR depth, so there is no floor to measure from',
                             message=NO_DEPTH_MESSAGE, stage='S2')
def choose_floor(points, near_xz=None, camera_y=None):
    """The coarse floor of a point cloud (the S2 rule, without the checks): dict with y, source, chosen (index into
    layers, None without one), layers (find_layers with each one's camera_height_m, and surrounds/quadrants_filled
    when near_xz is given) and estimated (why the choice is a guess). camera_y: the usable cameras' heights."""
    points = np.asarray(points, float).reshape(-1, 3)
    centre = _centre_xz(near_xz)
    y = points[:, 1]
    layers = find_layers(y)
    cameras = float(np.median(camera_y)) if camera_y is not None and len(camera_y) else None
    for layer in layers:
        layer['camera_height_m'] = None if cameras is None else cameras - layer['height']
        if centre is not None:
            ok, fewest, _ = surrounds(points[np.abs(y - layer['height']) <= HALF], centre)
            layer['surrounds'], layer['quadrants_filled'] = ok, fewest
    estimated = []
    if not layers:
        near = np.ones(len(points), bool)
        if centre is not None:
            near = np.hypot(points[:, 0] - centre[0], points[:, 2] - centre[1]) <= RING[1]
            near = near if near.sum() >= LAYER_MIN else np.ones(len(points), bool)
        return dict(y=float(np.percentile(y[near], LOWEST_PERCENTILE)), source='lidar_lowest', chosen=None, layers=layers,
                    estimated=['no_layer'])
    around = [layer for layer in layers if layer.get('surrounds')]
    plausible = [layer for layer in around if _plausible(layer['camera_height_m'])]
    if around:
        chosen, source = (plausible or around)[0], 'lidar_layer'
    else:
        chosen, source = app_rule(layers), 'lidar_rule'
        if centre is not None:
            estimated.append('no_surrounding_layer')
    return dict(y=chosen['height'], source=source, chosen=layers.index(chosen), layers=layers, estimated=estimated)
def estimate_floor(capture, frames, near_xz=None) -> Floor:
    """S2: the coarse floor from the depth of `frames` (their usable frames with depth), with the item centre
    `near_xz` ((x, z) or a 3-D point; the located X_g) for the surround test. Raises FurnitureError
    SCALE_UNRELIABLE when there is no depth to measure from (with errors.NO_DEPTH_MESSAGE when no frame has any)."""
    _no_depth(frames)
    points, owner, used = floor_points(capture, frames)
    if len(points) < LAYER_MIN:
        raise FurnitureError(SCALE_UNRELIABLE, f'S2: {len(points)} usable depth points in {len(used)} frames, too few for a floor',
                             stage='S2')
    centre = _centre_xz(near_xz)
    y = points[:, 1]
    choice = choose_floor(points, centre, [frame.T[1, 3] for frame in frames if frame.usable])
    f, source, estimated = choice['y'], choice['source'], choice['estimated']
    detail = dict(points=int(len(points)), frames=len(used), step=sample_step(capture),
                  near_xz=None if centre is None else [float(v) for v in centre], layers=choice['layers'], chosen=choice['chosen'])
    warnings = _checks(capture, frames, f, points, estimated, detail)
    tilt = None
    band = points[np.abs(y - f) <= HALF]
    if centre is not None:
        distance = np.hypot(band[:, 0] - centre[0], band[:, 2] - centre[1])
        band = band[(distance >= RING[0]) & (distance <= RING[1])]
    if len(band) >= 3 * QUADRANT_POINTS:
        tilt = tilt_deg(fit_plane(band)[0])
        if tilt > NOT_LEVEL_DEG:
            warnings.append('FLOOR_NOT_LEVEL')
    detail['estimated_because'] = estimated
    if estimated:
        warnings.insert(0, 'FLOOR_ESTIMATED')
    return Floor(y=float(f), source=source, tilt_deg=tilt, warnings=warnings, detail=detail)
def refine_floor(capture, frames, floor, box=None) -> Floor:
    """S2b: the floor refined on the points 0.05-1.0 m outside the provisional box's footprint (anywhere when `box`
    is None) within 0.15 m of the coarse `floor` (a Floor from estimate_floor). Returns a new Floor; the coarse one
    goes into its detail['coarse']."""
    _no_depth(frames)
    points, owner, used = floor_points(capture, frames)
    f_c = float(floor.y)
    candidates = points[np.abs(points[:, 1] - f_c) <= WINDOW]
    if box is not None:
        outside = footprint_distance(box, candidates)
        candidates = candidates[(outside >= OUTSIDE[0]) & (outside <= OUTSIDE[1])]
    if box is not None:
        centre = np.asarray(box.centre_xz, float)
    elif floor.detail.get('near_xz') is not None:
        centre = np.asarray(floor.detail['near_xz'], float)
    else:
        centre = candidates[:, [0, 2]].mean(0) if len(candidates) else np.zeros(2)
    # FLOOR_ESTIMATED for how the layer was chosen stays: the refinement only searches near that layer
    estimated = [why for why in floor.detail.get('estimated_because', []) if why in ('no_surrounding_layer', 'no_layer')]
    detail = dict(coarse=dict(y=f_c, source=floor.source, tilt_deg=floor.tilt_deg, warnings=list(floor.warnings)),
                  points=int(len(points)), frames=len(used), candidates=int(len(candidates)),
                  box=None if box is None else box.to_json(), centre_xz=[float(v) for v in centre])
    f, tilt, source = None, None, floor.source
    if len(candidates) >= REFINE_MIN:
        low = f_c - WINDOW
        edges = low + FINE_BIN * np.arange(int(round(2 * WINDOW / FINE_BIN)) + 1)
        smooth = np.convolve(np.histogram(candidates[:, 1], edges)[0].astype(float), SMOOTH, mode='same')
        peak = float(edges[int(np.argmax(smooth))] + FINE_BIN / 2)
        band = np.abs(candidates[:, 1] - peak) <= HALF
        detail.update(peak=peak, band_at_peak=int(band.sum()))
        if band.sum() >= REFINE_MIN:
            for _ in range(PLANE_ROUNDS - 1):
                normal, middle = fit_plane(candidates[band])
                following = np.abs((candidates - middle) @ normal) <= HALF
                if following.sum() < REFINE_MIN:
                    break
                band = following
            normal, middle = fit_plane(candidates[band])
            tilt = tilt_deg(normal)
            median = float(np.median(candidates[band][:, 1]))
            carried = float(np.median(heights_at(candidates[band], normal, centre)))
            # level: the plain median; a rug or a bit of wall in the band tilts the fitted plane by a
            # few tenths of a degree, enough to move the carried value by 2 mm. Not level: the floor under the item.
            f = carried if NOT_LEVEL_DEG < tilt <= STEEPEST_DEG else median
            source = 'lidar_refined'
            detail.update(band=int(band.sum()), normal=[float(v) for v in normal], plane_point=[float(v) for v in middle],
                          median_m=median, under_box_m=carried, shift_m=f - f_c)
    if f is None:
        f, tilt = f_c, floor.tilt_deg
        estimated.append('not_refined')
    warnings = _checks(capture, frames, f, points, estimated, detail)
    if tilt is not None and tilt > NOT_LEVEL_DEG:
        warnings.append('FLOOR_NOT_LEVEL')
    detail['estimated_because'] = estimated
    if estimated:
        warnings.insert(0, 'FLOOR_ESTIMATED')
    return Floor(y=float(f), source=source, tilt_deg=tilt, warnings=warnings, detail=detail)


MIN_AHEAD = 0.3            # a camera must look at X from at least this far
INLIER_LEAST, INLIER_SCALE = 0.3, 2.5   # inlier ray: residual under max(0.3, 2.5 c)
IRLS_ROUNDS = 10
WEAK_SPAN_DEG, WEAK_BASELINE = 45.0, 0.5   # degenerate: yaw span and baseline both under these
WEAK_LAMBDA = 0.05         # degenerate: lambda_min(sum w A) / sum w under this
LEAST_INLIERS = 3          # fewer inlier rays than this meet nowhere
FLAT_RAY = 0.1             # footprint fit: rays whose horizontal part is shorter than this look straight down or up
GAZE_HALF = 4              # 9 x 9 depth pixels round the principal point on the app's 256 px maps ...
GAZE_WIDTH = 256           # ... scaled with the map's width, at least 3 x 3
GAZE_CONF = 1              # gaze patch pixels with confidence medium or high
GAZE_LEAST = 5             # confident pixels a gaze patch needs
BEYOND = 0.3               # a gaze point this far past X along its ray saw past the item (under a table top, between legs)
GAZE_POINTS_LEAST = 3      # fewer gaze points on the item than this: X_g = X
BANDWIDTH = 0.3            # mean-shift kernel, metres
SHIFT_ROUNDS, SHIFT_DONE = 100, 1e-4
VOXEL = 0.03               # B0 voxels
ABOVE_FLOOR = 0.02         # points this far above the coarse floor go into B0
SEEN_FRAMES = 3.0          # a voxel needs points from this many frames (a jump frame counts JUMP_WEIGHT)
JUMP_WEIGHT = 0.5          # frames flagged as a jump count half in votes
REACH = 3.0                # only points this far from X_g horizontally: wider groups are cut to CLIP_RADIUS anyway
NEAREST = 0.5              # the group of the nearest voxel within this when X_g's own voxel is empty
PART = 0.15                # a group narrower than this both ways is a part (a leg, a handle) of an item LiDAR saw in
MERGED_WIDTH, MERGED_HEIGHT = 3.5, 2.6   # a group this wide or high has merged with a wall or a neighbour
CLIP_RADIUS = 1.2          # ... and is cut to this cylinder round X_g
TOP_PERCENTILE = 99.5      # B0's top
FALLBACK_RADIUS, FALLBACK_HEIGHT = 0.8, 2.2   # B0 without depth
NEIGHBOURS = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                       if (dx, dy, dz) > (0, 0, 0)])      # 13 forward offsets: each 26-neighbour pair once
def yaw_span_deg_locate(yaws_deg):
    """Span of a set of directions on the circle: 360 minus the largest gap between neighbours, degrees."""
    yaws = np.sort(np.asarray(yaws_deg, float) % 360.0)
    if len(yaws) < 2:
        return 0.0
    gaps = np.diff(np.r_[yaws, yaws[0] + 360.0])
    return float(360.0 - gaps.max())
def baseline_m(centres):
    """Largest distance between two of the points."""
    centres = np.asarray(centres, float).reshape(-1, 3)
    if len(centres) < 2:
        return 0.0
    return float(np.sqrt(((centres[:, None, :] - centres[None, :, :]) ** 2).sum(-1)).max())
def rays_meet(origins, directions, iters=IRLS_ROUNDS, min_ahead=MIN_AHEAD):
    """Where rays (camera centres, optical axes) meet, with the report: dict with X, weights, residuals,
    ahead (distance along each ray to X), c, inlier (bool), lambda_ratio, yaw_span_deg, baseline_m, degenerate and
    why (the reasons it is degenerate)."""
    a = np.asarray(origins, float).reshape(-1, 3)
    g = np.asarray(directions, float).reshape(-1, 3)
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    X, weights, residuals = geometry.ray_point_irls(a, g, iters=iters, min_ahead=min_ahead)
    ahead = ((X - a) * g).sum(1)
    c = max(0.1, 1.4826 * float(np.median(residuals))) if len(residuals) else 0.1
    inlier = (residuals < max(INLIER_LEAST, INLIER_SCALE * c)) & (ahead >= min_ahead)
    total = float(weights.sum())
    if total > 0:
        projector = np.eye(3)[None] - g[:, :, None] * g[:, None, :]
        lam = float(np.linalg.eigvalsh((weights[:, None, None] * projector).sum(0))[0] / total)
    else:
        lam = 0.0
    span = yaw_span_deg_locate(geometry.view_yaw_deg(a[inlier], X)) if inlier.any() else 0.0
    base = baseline_m(a[inlier])
    why = []
    if inlier.sum() < LEAST_INLIERS or total <= 0:
        why.append(f'{int(inlier.sum())} inlier rays')
    if span < WEAK_SPAN_DEG and base < WEAK_BASELINE:
        why.append(f'yaw span {span:.0f} deg and baseline {base:.2f} m')
    if lam < WEAK_LAMBDA:
        why.append(f'lambda ratio {lam:.3f}')
    return dict(X=X, weights=weights, residuals=residuals, ahead=ahead, c=c, inlier=inlier, lambda_ratio=lam,
                yaw_span_deg=span, baseline_m=base, degenerate=bool(why), why=why)
def footprint_meet(origins, directions):
    """The x-z version of rays_meet: (x, z) nearest the rays' horizontal parts, or None when fewer
    than LEAST_INLIERS rays have one."""
    a = np.asarray(origins, float)[:, [0, 2]]
    h = np.asarray(directions, float)[:, [0, 2]]
    length = np.linalg.norm(h, axis=1)
    flat = length >= FLAT_RAY
    if flat.sum() < LEAST_INLIERS:
        return None
    X, weights, residuals = geometry.ray_point_irls(a[flat], h[flat] / length[flat, None], iters=IRLS_ROUNDS, min_ahead=MIN_AHEAD)
    return dict(xz=X, median_residual_m=float(np.median(residuals)), weighted=int((weights > 0).sum()))
def gaze_depth(capture, frame):
    """Median confident depth (metres) of the patch at the depth map's principal point, or None."""
    read = capture_io.read_depth(capture, frame)
    if read is None:
        return None
    z, confidence = read
    K = capture_io.depth_K(capture, frame)
    half = max(1, int(round(GAZE_HALF * z.shape[1] / GAZE_WIDTH)))
    col, row = int(round(K[0, 2])), int(round(K[1, 2]))
    rows = slice(max(row - half, 0), min(row + half + 1, z.shape[0]))
    cols = slice(max(col - half, 0), min(col + half + 1, z.shape[1]))
    patch, sure = z[rows, cols], confidence[rows, cols]
    values = patch[(sure >= GAZE_CONF) & (patch > 0)]
    return float(np.median(values)) if len(values) >= GAZE_LEAST else None
def mean_shift(points, weights, start, bandwidth=BANDWIDTH):
    """Mode of weighted points by mean-shift with a Gaussian kernel of `bandwidth` metres from `start`: (mode, rounds)."""
    points = np.asarray(points, float)
    weights = np.asarray(weights, float)
    x = np.asarray(start, float).copy()
    for rounds in range(1, SHIFT_ROUNDS + 1):
        kernel = weights * np.exp(-((points - x) ** 2).sum(1) / (2 * bandwidth ** 2))
        if kernel.sum() <= 1e-12:
            return x, rounds
        moved = (kernel[:, None] * points).sum(0) / kernel.sum()
        done = np.linalg.norm(moved - x) < SHIFT_DONE
        x = moved
        if done:
            break
    return x, rounds
def locate(capture, frames) -> Located:
    """S3 steps 1-5 on the usable frames among `frames`. Raises FurnitureError INSUFFICIENT_FRAMES when the rays are
    degenerate and there is no depth to go on with (fewer than 3 frames with confident depth at their centre)."""
    rays = [frame for frame in frames if frame.usable]
    if len(rays) < 2:
        raise FurnitureError(INSUFFICIENT_FRAMES, f'S3: {len(rays)} usable frames, no rays to meet', stage='S3')
    a = np.array([frame.centre for frame in rays])
    g = np.array([frame.axis for frame in rays])
    meet = rays_meet(a, g)
    X = meet['X']
    weight = dict(zip((frame.frame_id for frame in rays), meet['weights']))
    ahead = dict(zip((frame.frame_id for frame in rays), meet['ahead']))
    gaze, gaze_weights, past = [], [], []
    for frame in rays:
        if frame.depth is None:
            continue
        z = gaze_depth(capture, frame)
        if z is None:
            continue
        gaze.append(frame.centre + z * frame.axis)
        gaze_weights.append(weight[frame.frame_id])
        past.append(z - ahead[frame.frame_id])
    detail = dict(rays=len(rays), inlier_share=float(meet['inlier'].mean()), median_residual_m=float(np.median(meet['residuals'])),
                  c_m=meet['c'], lambda_ratio=meet['lambda_ratio'], degenerate_because=meet['why'],
                  median_distance_m=float(np.median(meet['ahead'][meet['inlier']])) if meet['inlier'].any() else None,
                  gaze_points=len(gaze))
    footprint = footprint_meet(a, g)
    if footprint is not None:
        detail['footprint'] = dict(xz=[float(v) for v in footprint['xz']], median_residual_m=footprint['median_residual_m'],
                                   weighted=footprint['weighted'])
    if meet['degenerate'] and len(gaze) < GAZE_POINTS_LEAST:
        raise FurnitureError(INSUFFICIENT_FRAMES, 'S3: the cameras did not circle the item (' + '; '.join(meet['why'])
                             + f') and {len(gaze)} frames have depth at their centre to locate it with', stage='S3')
    X_g = X.copy()
    if gaze:
        gaze, gaze_weights, past = np.array(gaze), np.array(gaze_weights), np.array(past)
        if meet['degenerate']:                               # X means nothing: every gaze point, from their median
            on_item, start = np.ones(len(gaze), bool), np.median(gaze, axis=0)
        else:
            on_item, start = past <= BEYOND, X
        detail.update(gaze_past_X=int((~on_item).sum()), gaze_start='median of the gaze points' if meet['degenerate'] else 'X')
        if on_item.sum() >= GAZE_POINTS_LEAST:
            gaze, gaze_weights = gaze[on_item], gaze_weights[on_item]
            if gaze_weights.sum() <= 0:
                gaze_weights = np.ones(len(gaze))
            X_g, rounds = mean_shift(gaze, gaze_weights, start)
            near = np.linalg.norm(gaze - X_g, axis=1) <= BANDWIDTH
            detail.update(mean_shift_rounds=rounds, gaze_within_bandwidth=int(near.sum()), X_to_X_g_m=float(np.linalg.norm(X_g - X)))
        else:
            detail.update(X_g='X: fewer than 3 gaze points on the item')
    detail['warnings'] = ['LOCATION_WEAK'] if meet['degenerate'] else []
    inliers = [frame.frame_id for frame, keep in zip(rays, meet['inlier']) if keep]
    return Located(X=X, X_g=X_g, inliers=inliers, yaw_span_deg=meet['yaw_span_deg'], baseline_m=meet['baseline_m'],
                   weak=meet['degenerate'], detail=detail)
def voxel_groups(keys):
    """26-connected groups of distinct integer voxel keys (M, 3): (number of groups, group label (M,))."""
    keys = np.asarray(keys, np.int64)
    if not len(keys):
        return 0, np.zeros(0, int)
    shifted = keys - keys.min(0) + 1                             # a free layer round the keys: no neighbour wraps round
    size = shifted.max(0) + 2
    code = (shifted[:, 0] * size[1] + shifted[:, 1]) * size[2] + shifted[:, 2]
    order = np.argsort(code)
    ordered = code[order]
    rows, cols = [], []
    for dx, dy, dz in NEIGHBOURS:
        target = code + (dx * size[1] + dy) * size[2] + dz
        at = np.minimum(np.searchsorted(ordered, target), len(ordered) - 1)
        hit = ordered[at] == target
        rows.append(np.flatnonzero(hit))
        cols.append(order[at[hit]])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(keys), len(keys)))
    return connected_components(graph, directed=False)
def _square_box(centre, floor_y, detail, why):
    """the cylinder of FALLBACK_RADIUS round `centre`, as the square holding it."""
    detail.update(source='cylinder', why=why)
    return geometry.Box(np.asarray(centre, float)[[0, 2]], 0.0, (2 * FALLBACK_RADIUS, 2 * FALLBACK_RADIUS), floor_y, floor_y + FALLBACK_HEIGHT)
def provisional_box(capture, frames, located, floor) -> geometry.Box:
    """B0 from the S2 points of `frames` above the coarse `floor` (a Floor), round
    located.X_g. Records what it found in located.detail['provisional_box']."""
    detail = {}
    located.detail['provisional_box'] = detail
    floor_y = float(floor.y)
    if not any(frame.usable and frame.depth is not None for frame in frames):
        return _square_box(located.X, floor_y, detail, 'no depth')
    points, owner, used = floor_points(capture, frames)
    centre = np.asarray(located.X_g, float)
    keep = (points[:, 1] > floor_y + ABOVE_FLOOR) & (np.hypot(points[:, 0] - centre[0], points[:, 2] - centre[2]) <= REACH)
    points, owner = points[keep], owner[keep]
    detail.update(points=int(len(points)), frames=len(used))
    if not len(points):
        return _square_box(located.X_g, floor_y, detail, 'no depth points above the floor near X_g')
    cells = np.floor(points / VOXEL).astype(np.int64)
    keys, voxel = np.unique(cells, axis=0, return_inverse=True)
    voxel = voxel.ravel()
    frame_weight = np.array([JUMP_WEIGHT if frame.jump else 1.0 for frame in used])
    pairs = np.unique(voxel * len(used) + owner)                 # each (voxel, frame) once
    seen = np.bincount(pairs // len(used), weights=frame_weight[pairs % len(used)], minlength=len(keys))
    solid = np.flatnonzero(seen >= SEEN_FRAMES)
    detail.update(voxels=int(len(keys)), solid_voxels=int(len(solid)))
    if not len(solid):
        return _square_box(located.X_g, floor_y, detail, 'no voxel seen by 3 frames')
    count, group = voxel_groups(keys[solid])
    home = np.floor(centre / VOXEL).astype(np.int64)
    holding = np.flatnonzero((keys[solid] == home).all(1))
    if len(holding):
        chosen, distance = group[holding[0]], 0.0
    else:
        gaps = np.linalg.norm((keys[solid] + 0.5) * VOXEL - centre, axis=1)
        nearest = int(np.argmin(gaps))
        distance = float(gaps[nearest])
        if distance > NEAREST:
            return _square_box(located.X_g, floor_y, detail, f'nearest voxel {distance:.2f} m from X_g')
        chosen = group[nearest]
    member = np.zeros(len(keys), bool)
    member[solid[group == chosen]] = True
    item = points[member[voxel]]
    _, sides, _ = geometry.min_area_rect(item[:, [0, 2]], trim=None)
    height = float(np.percentile(item[:, 1], TOP_PERCENTILE)) - floor_y
    merged = bool(sides.max() > MERGED_WIDTH or height > MERGED_HEIGHT)
    detail.update(groups=int(count), group_voxels=int((group == chosen).sum()), X_g_to_group_m=distance,
                  group_sides_m=[float(v) for v in sides], group_height_m=height, merged=merged)
    if sides.max() < PART:
        return _square_box(located.X_g, floor_y, detail, f'the group near X_g is {sides.max():.2f} m across: a part of the item')
    if merged:
        inside = (np.hypot(item[:, 0] - centre[0], item[:, 2] - centre[2]) <= CLIP_RADIUS) & (item[:, 1] <= floor_y + MERGED_HEIGHT)
        if inside.sum() >= 3:
            item = item[inside]
    yaw, sides, middle = geometry.min_area_rect(item[:, [0, 2]], trim=None)
    top = float(np.percentile(item[:, 1], TOP_PERCENTILE))
    box = geometry.Box(middle, yaw, sides, floor_y, max(top, floor_y + ABOVE_FLOOR))
    detail.update(source='lidar', item_points=int(len(item)), box=box.to_json())
    return box
def main_locate():
    """python locate.py CAPTURE_DIR: S0-S3 of a capture (load, locate, coarse floor, B0, refined floor) as JSON."""
    from . import capture as floors
    if len(sys.argv) != 2:
        raise SystemExit(main_locate.__doc__)
    capture = capture_io.load_capture(Path(sys.argv[1]))
    frames = capture.usable()
    located = locate(capture, frames)
    coarse = floors.estimate_floor(capture, frames, near_xz=located.X_g)
    box = provisional_box(capture, frames, located, coarse)
    refined = floors.refine_floor(capture, frames, coarse, box)
    print(json.dumps(plain(dict(capture=capture.to_json(frames=False), located=located, floor_coarse=coarse, box0=box,
                                floor=refined)), indent=1))


COMMANDS = {'locate': main_locate}


def main():
    """python -m dulleobang_ai.furniture.capture COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
