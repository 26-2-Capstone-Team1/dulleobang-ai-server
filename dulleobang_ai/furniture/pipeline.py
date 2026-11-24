"""The furniture capture end to end (the backend worker's FURNITURE_RECONSTRUCTION job): read the capture, locate the
piece, segment it, generate it with SAM 3D, fit its size and pose to the LiDAR, export the model, its collision box and
its record, and check them.

    python -m dulleobang_ai.furniture.pipeline pipeline   (paths and options from the job's environment)
"""
from pathlib import Path
import contextlib
import fcntl
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

from . import core as geometry, fit as refit, core as errors
from .core import SCALE_UNRELIABLE, FurnitureError, Calibration, plain, DEPENDENCY_UNAVAILABLE, INVALID_ARTIFACT, NO_DEPTH_MESSAGE, RECONSTRUCTION_FAILED, SEGMENTATION_FAILED, WORKER_TIMEOUT


SIGMA_RANGE, SIGMA_STEP = (0.85, 1.15), 0.005
SIGMA_WARN = 0.03                  # SCALE_DISAGREEMENT past 3 %
SIGMA_AR = 0.10                    # the AR metric source needs |sigma - 1| <= 10 % ...
CLOSED_AR = 0.15                   # ... and every closed axis within 15 % of B1's side
CLOSED_CHECK, CLOSED_CHECK_SHARE = 0.03, 0.04    # check 3: |D - L| <= max(3 cm, 4 % L)
EPSILON = 0.02                     # relative scale uncertainty of the LiDAR route
YAW_MISMATCH_DEG = 10.0            # the item's axes and B1's differ by more than this: YAW_MISMATCH
Z_LIMIT = 2.0                      # case A: every |z| within 2
SWAP_GAIN = 1.0                    # the swap must lower max|z| by more than 1
SWAP_APART, SWAP_APART_SHARE = 0.03, 0.05        # ... and U's width and depth differ by more than max(3 cm, 5 %)
TYPED_SIGMA, TYPED_SIGMA_SHARE = 0.01, 0.02      # sigma_U = max(1 cm, 2 % U): a tape measure
PROPORTION_RANGE = (0.9, 1.1)      # case B: a factor U/D outside this: PROPORTIONS_ADJUSTED
ERROR_STEP, ERROR_RANGE = 0.005, (0.005, 100.0)  # estimatedScaleErrorM is rounded up to 5 mm, never 0 (openapi.json:12118)
NAMES = ('width', 'height', 'depth')
TOP_SLACK = 0.01                   # AR_TRACKING: a standing item under a closed top (S5 saw free space above it) is written
CASE_RANK = {'A': 0, 'B': 1, 'C': 2}     # how well a typed size is explained, best first
def lidar_scale(fit, cloud, points=refit.POINTS):
    """The LiDAR scale check: for every sigma on the grid of SIGMA_RANGE (step SIGMA_STEP), the median distance from O
    (at most `points`, seed 0) to the fitted model scaled by sigma about its floor centre. That distance is sigma
    times the distance of c + (o - c) / sigma to the model as fitted, so one ray-casting scene serves every sigma.
    Returns dict(sigma, at_bound, medians {sigma: m}, median_at_1)."""
    vertices = np.asarray(fit.vertices, float)
    rotation = geometry.R_y(fit.yaw)
    world = vertices @ rotation.T + fit.t
    low, high = vertices.min(0), vertices.max(0)
    centre = rotation @ np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2]) + fit.t
    cloud = np.asarray(cloud, float).reshape(-1, 3)
    cloud = cloud[np.isfinite(cloud).all(1)]
    cloud = cloud[np.random.default_rng(0).permutation(len(cloud))[:points]]
    count = int(round((SIGMA_RANGE[1] - SIGMA_RANGE[0]) / SIGMA_STEP)) + 1
    sigmas = np.round(np.linspace(SIGMA_RANGE[0], SIGMA_RANGE[1], count), 4)
    scene = refit._scene(world, fit.faces)
    queries = centre + (cloud[None, :, :] - centre) / sigmas[:, None, None]
    distance = scene.compute_distance(refit._tensor(queries.reshape(-1, 3))).numpy().reshape(count, len(cloud)) * sigmas[:, None]
    medians = np.median(distance, axis=1)
    best = int(np.lexsort((np.abs(sigmas - 1.0), np.round(medians, 6)))[0])     # the lowest median; of equal ones, nearest 1
    return dict(sigma=float(sigmas[best]), at_bound=bool(best in (0, count - 1)), median_m=round(float(medians[best]), 5),
                median_at_1_m=round(float(medians[int(np.argmin(np.abs(sigmas - 1.0)))]), 5),
                medians={f'{sigma:.3f}': round(float(m), 5) for sigma, m in zip(sigmas, medians)})
def sides_on_item(fit, seg):
    """B1's sides L and closed states on the fit's item axes (X, height, Z), refit.box_on_item_axes. When the item's
    axes turn more than YAW_MISMATCH_DEG from B1's (or the footprint is round, S5's round_footprint, where B1's turn
    is arbitrary), the footprint sides are matched by size: the larger side of D takes the larger side of B1.
    Returns dict(L, closed, x_along, turn_deg, by_size, warnings)."""
    mapped = refit.box_on_item_axes(seg.box, refit.closed_axes(seg.closed), fit.yaw)
    L, closed = mapped['L'].copy(), mapped['closed'].copy()
    round_footprint = bool((seg.stats or {}).get('round_footprint'))
    warnings, by_size = [], False
    if mapped['turn_deg'] > YAW_MISMATCH_DEG or round_footprint:
        if not round_footprint:
            warnings.append('YAW_MISMATCH')
        D = np.asarray(fit.dims, float)
        if (D[0] >= D[2]) != (L[0] >= L[2]):
            L[[0, 2]], closed[[0, 2]] = L[[2, 0]], closed[[2, 0]]
        by_size = True
    return dict(L=L, closed=closed, x_along=mapped['x_along'], turn_deg=mapped['turn_deg'], by_size=by_size, warnings=warnings)
def rounded_error(value):
    """estimatedScaleErrorM: metres rounded up to ERROR_STEP, within ERROR_RANGE (never 0)."""
    steps = math.ceil(float(value) / ERROR_STEP - 1e-9)
    return float(np.clip(round(steps * ERROR_STEP, 3), *ERROR_RANGE))
def _off_one(sigma):
    """|sigma - 1| to the micrometre: sigma lies on a 0.005 grid, and 1.100 - 1.0 is 0.10000000000000009 in floating"""
    return round(abs(float(sigma) - 1.0), 6)
def error_terms(D, r, sigma, L, closed, typed=None):
    """the e_k per axis (before rounding): the LiDAR route's own uncertainty, the LiDAR scale check's
    disagreement (to half a grid step), the closed axes' disagreement with B1, and in case A the typed size's."""
    D = np.asarray(D, float)
    e = np.sqrt((EPSILON * D) ** 2 + float(r or 0.0) ** 2)
    e = np.maximum(e, (abs(sigma - 1.0) + SIGMA_STEP / 2) * D)
    e = np.where(closed, np.maximum(e, np.abs(D - L)), e)
    if typed is not None:
        e = np.maximum(e, np.abs(np.asarray(typed, float) - D))
    return e
def top_capped(fit, D, L, closed, swap_front, detail):
    """AR_TRACKING's written size when the fit stands taller than B1 plus TOP_SLACK under a closed top: the fit's
    extents with the height cut to that (in export's order, width and depth traded when the front was turned), noted
    in `detail`; else None, the fit's size as it is."""
    if not fit.standing or not bool(closed[1]) or D[1] <= L[1] + TOP_SLACK:
        return None
    target = np.asarray(D, float).copy()
    target[1] = L[1] + TOP_SLACK
    detail['top_capped'] = dict(fit_height_m=round(float(D[1]), 4), B1_height_m=round(float(L[1]), 4),
                                written_height_m=round(float(target[1]), 4))
    return target[[2, 1, 0]] if int(swap_front) else target
def scale_checks(fit, seg):
    """The checks of the fit's size that do not depend on a typed size: the LiDAR scale sigma, B1's sides on the item's
    axes and the closed-axis comparison, the AR metric source verdict, the warnings, and the AR error estimate."""
    D = np.asarray(fit.dims, float)
    r = float(fit.parts.get('lidar_median_m') or 0.0)
    scale = lidar_scale(fit, seg.cloud)
    sigma = scale['sigma']
    sides = sides_on_item(fit, seg)
    L, closed = sides['L'], sides['closed']
    warnings = list(sides['warnings'])
    if _off_one(sigma) > SIGMA_WARN:
        warnings.append('SCALE_DISAGREEMENT')
    off = np.abs(D - L)
    allowed = np.maximum(CLOSED_CHECK, CLOSED_CHECK_SHARE * L)
    if (closed & (off > allowed)).any():
        warnings.append('SIZE_DISAGREEMENT')
    ratio = np.where(L > 0, D / np.where(L > 0, L, 1.0), np.inf)
    within = bool(((np.abs(ratio - 1.0) <= CLOSED_AR) | ~closed).all())
    ar = bool(fit.accepted and _off_one(sigma) <= SIGMA_AR and within)
    terms = error_terms(D, r, sigma, L, closed)
    return dict(D=D, r=r, sigma=sigma, scale=scale, L=L, closed=closed, sides=sides, off=off, allowed=allowed, ratio=ratio,
                closed_within=within, ar=ar, warnings=warnings, error_terms=terms, estimated_error_m=rounded_error(terms.max()))
def _front_turn(fit, frames):
    """swap_front's sign:"""
    camera = (fit.detail.get('view0') or {}).get('centre')
    if camera is None and frames:
        camera = np.mean([frame.centre for frame in frames], axis=0)
    if camera is None:
        return 1
    vertices = np.asarray(fit.vertices, float)
    low, high = vertices.min(0), vertices.max(0)
    rotation = geometry.R_y(fit.yaw)
    middle = rotation @ np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2]) + fit.t
    towards = rotation.T @ (np.asarray(camera, float) - middle)
    return -1 if towards[0] > 0 else 1
def _typed_case(typed, D, L, closed, sigma_ar, sigma_u, ar):
    """the case of a typed size against the fit's extents D (and B1's sides L, closed states) in one
    orientation: z, B1's bounds, whether U lies within them, and the case A, B or C."""
    z = (typed - D) / np.sqrt(sigma_ar ** 2 + sigma_u ** 2)
    lo, hi = refit.bounds(L, closed)
    inside = bool(((typed >= lo) & (typed <= hi)).all())
    case = 'A' if np.abs(z).max() <= Z_LIMIT else ('B' if inside or not ar else 'C')
    return dict(z=z, lo=lo, hi=hi, inside=inside, case=case)
def calibrate(fit, seg, capture, frames, floor, measured=None) -> Calibration:
    """S12: the scale source, the dimensions export must write, estimatedScaleErrorM and the warnings,
    from the fit (refit.fit), S5's cloud and box, and the typed size `measured` (refit.typed_size's forms). Raises
    FurnitureError SCALE_UNRELIABLE when there is neither an AR metric source nor a typed size to use."""
    typed, ignored = refit.typed_size(measured)
    checks = scale_checks(fit, seg)
    D, r, sigma, L, closed = checks['D'], checks['r'], checks['sigma'], checks['L'], checks['closed']
    warnings = ([ignored] if ignored else []) + checks['warnings']
    detail = dict(dims=D, lidar_median_m=r, sigma=sigma, sigma_at_bound=checks['scale']['at_bound'],
                  sigma_median_m=checks['scale']['median_m'], median_at_1_m=checks['scale']['median_at_1_m'],
                  sigma_medians=checks['scale']['medians'], B1_on_item_axes=dict(sides=dict(zip(NAMES, L)), closed=dict(zip(NAMES, closed)),
                                                                                 x_along=checks['sides']['x_along'],
                                                                                 turn_deg=round(checks['sides']['turn_deg'], 2),
                                                                                 by_size=checks['sides']['by_size']),
                  closed_off_m=dict(zip(NAMES, np.round(checks['off'], 4))), closed_allowed_m=dict(zip(NAMES, np.round(checks['allowed'], 4))),
                  closed_within_15=checks['closed_within'], fit_accepted=bool(fit.accepted), fit_reason=fit.reason, ar_source=checks['ar'],
                  error_terms_m=dict(zip(NAMES, np.round(checks['error_terms'], 4))), typed=typed, typed_ignored=bool(ignored),
                  swap_front_convention='export turns p to R_y(swap_front pi/2) p first; the new +Z is the old -swap_front X; '
                                        'the placement yaw becomes yaw - swap_front pi/2')

    if typed is None:
        if not checks['ar']:
            why = []
            if not fit.accepted:
                why.append(f'the fit was not accepted ({fit.reason})')
            if _off_one(sigma) > SIGMA_AR:
                why.append(f"the LiDAR scale check gave {sigma:.3f}{' (at the search bound)' if checks['scale']['at_bound'] else ''}")
            if not checks['closed_within']:
                why.append('closed sides off B1 by more than 15 %: ' + ', '.join(
                    f'{name} {ratio:.2f}x' for name, ratio, shut in zip(NAMES, checks['ratio'], closed) if shut))
            error = FurnitureError(SCALE_UNRELIABLE, 'no AR metric source and no typed size: ' + '; '.join(why), stage='S12')
            error.report = plain(dict(detail, warnings=warnings, estimated_error_m=checks['estimated_error_m']))
            raise error
        target = top_capped(fit, D, L, closed, 0, detail)
        return Calibration(target_dims=target, scale_source='AR_TRACKING', estimated_error_m=checks['estimated_error_m'],
                           warnings=warnings, swap_front=0, case='ignored' if ignored else 'none', detail=plain(detail))

    # a typed size, read in the orientation that explains it best
    sigma_ar = np.sqrt((EPSILON * D) ** 2 + r ** 2)
    sigma_u = np.maximum(TYPED_SIGMA, TYPED_SIGMA_SHARE * typed)
    order = [2, 1, 0]
    plain_way = _typed_case(typed, D, L, closed, sigma_ar, sigma_u, checks['ar'])
    turned_way = _typed_case(typed, D[order], L[order], closed[order], sigma_ar[order], sigma_u, checks['ar'])
    apart = bool(abs(typed[0] - typed[2]) > max(SWAP_APART, SWAP_APART_SHARE * max(typed[0], typed[2])))
    swap = False
    if apart:
        better = CASE_RANK[turned_way['case']] < CASE_RANK[plain_way['case']]
        equal = turned_way['case'] == plain_way['case'] != 'C'      # a typed size that is not used turns nothing
        swap = bool(better or (equal and np.abs(plain_way['z']).max() - np.abs(turned_way['z']).max() > SWAP_GAIN))
    chosen = turned_way if swap else plain_way
    D_case, L_case, closed_case = (D[order], L[order], closed[order]) if swap else (D, L, closed)
    case = chosen['case']
    detail.update(z=plain_way['z'], z_swapped=turned_way['z'], case_unswapped=plain_way['case'], case_swapped=turned_way['case'],
                  typed_width_depth_apart=apart, bounds_lo=dict(zip(NAMES, np.round(chosen['lo'], 4))),
                  bounds_hi=dict(zip(NAMES, np.round(chosen['hi'], 4))), typed_inside_bounds=chosen['inside'])
    swap_front = _front_turn(fit, frames) if swap else 0
    if swap:
        warnings.append('FRONT_FROM_TYPED_SIZE')
    detail.update(swapped=swap)
    if case == 'B':
        factors = typed / D_case
        warnings.append('TYPED_SIZE_USED')
        if ((factors < PROPORTION_RANGE[0]) | (factors > PROPORTION_RANGE[1])).any():
            warnings.append('PROPORTIONS_ADJUSTED')
        terms = sigma_u
        detail.update(factors=dict(zip(NAMES, np.round(factors, 4))), error_terms_m=dict(zip(NAMES, np.round(terms, 4))))
        return Calibration(target_dims=np.asarray(typed, float).copy(), scale_source='MANUAL_REFERENCE',
                           estimated_error_m=rounded_error(terms.max()),
                           warnings=warnings, swap_front=swap_front, case='B', detail=plain(detail))
    if case == 'A':
        terms = error_terms(D_case, r, sigma, L_case, closed_case, typed)
    else:
        warnings.append('TYPED_SIZE_MISMATCH')
        terms = error_terms(D, r, sigma, L, closed)
    detail.update(error_terms_m=dict(zip(NAMES, np.round(terms, 4))))
    target = top_capped(fit, D, L, closed, swap_front, detail)
    return Calibration(target_dims=target, scale_source='AR_TRACKING', estimated_error_m=rounded_error(terms.max()), warnings=warnings,
                       swap_front=swap_front, case=case, detail=plain(detail))


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
try:                     # envs/base: numpy, scipy, Pillow, cv2, trimesh, open3d. A broken env still leaves error.json.
    import numpy as np
    from . import pipeline as calibrate
    from . import capture as capture_io
    from . import export as export
    from . import capture as floors
    from . import capture as fork_io
    from . import capture as locate
    from . import masks as masks_sam3
    from . import fit as refit
    from . import fit as segment
    from . import export as self_check
    from . import capture as viewing
    from .core import plain
except Exception as _error:         # noqa: BLE001 - reported as INTERNAL_ERROR by main()
    IMPORT_ERROR = _error
else:
    IMPORT_ERROR = None
ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints
DEADLINE_DEFAULT_S = 6300            # DEADLINE_EPOCH defaults to now + 6300 s
LOCK_WAIT_S = 2700                   # GPU_LOCK_WAIT_S: the room pipeline's objects stage took 889-1711 s
LOCK_RESERVE_S = 900                 # V10: the lock wait ends 15 minutes before the deadline, the time S4-S14 need after it
CHILD_RESERVE_S = 300                # a GPU child is stopped 5 minutes before the deadline
GPU_BUSY_GIB, GPU_BUSY_STEP_S = 6.0, 30   # other processes holding more than 6 GiB: wait in 30 s steps
VIEWS_DEFAULT, VIEWS_RANGE = 8, (3, 8)
RETRY_VIEWS = 3                      # out of GPU memory, once more with 3 views
MODEL_FACES = 80000                  # the room's budget for a generated piece
MIN_FREE_GB = 5.0                    # WORK takes 0.3-1 GB a job
PROGRESS_MAX = 95                    # the worker adds UPLOADING (96) and VALIDATING (99)
PROGRESS_STAGES = ('PREPROCESSING', 'SEGMENTING', 'RECONSTRUCTING', 'SCALING', 'BUILDING_GEOMETRY')   # openapi.json:16036-16049
RESULT_FILES = ('model.glb', 'collision.glb', 'self_check.json', 'furniture.json')   # moved into OUTPUT in this order
STALE_FILES = ('error.json', 'report.json', 'progress.json', 'check.json')          # an earlier run's, removed at the start
CUDA_TROUBLE = re.compile(r'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDA error|NVML|no CUDA GPUs|cudaErrorNoDevice')
OUT_OF_MEMORY = re.compile(r'OutOfMemoryError|out of memory', re.IGNORECASE)    # the 3-view retry
GROUNDING = re.compile(r'ground', re.IGNORECASE)    # the fork's "No sufficiently supported ground plane" (FINDINGS.md)
SAM3D_ARGS = ('--low_vram', '--pose-optimization', '--stage1-steps', '25', '--stage2-steps', '25', '--ss-cache', '3,2,1')
SAM3D_ENV = dict(SAM3D_LOW_VRAM='1', SAM3D_DEBUG_IMAGES='0', LIDRA_SKIP_INIT='true')
WORK_PARTS = ('masks', 'segment', 'sam3d', 's14_output', 'frames.json', 'floor.json', 'locate.json', 'views_s6.json',
              'fit.json', 'calibration.json')     # what this pipeline writes in WORK; removed after a success (KEEP_WORK=0)
class SetupError(ValueError):
    """The environment this run was started with is unusable (a caller's mistake): INTERNAL_ERROR, exit 1."""
class Interrupted(BaseException):
    """Raised by the SIGALRM handler: the job's deadline came ('deadline'), or the wait for the GPU lock ended ('lock').
    A BaseException, so that no stage's `except Exception` swallows it."""

    def __init__(self, what):
        super().__init__(what)
        self.what = what
def _flag(environ, key):
    return str(environ.get(key, '')).strip().lower() in ('1', 'true', 'yes')
def _number(environ, key, default, kind=float, low=None, high=None):
    """A number from the environment ('' gives the default); SetupError when it is not one or out of range."""
    text = str(environ.get(key, '')).strip()
    if not text:
        return default
    try:
        value = int(text) if kind is int else float(text)
    except ValueError:
        raise SetupError(f'{key}={text!r} is not {"an integer" if kind is int else "a number"}') from None
    if value != value or value in (float('inf'), float('-inf')):
        raise SetupError(f'{key}={text!r} is not a finite number')
    if (low is not None and value < low) or (high is not None and value > high):
        raise SetupError(f'{key}={value} is outside {low}..{high}')
    return value
def settings(environ, now=None) -> dict:
    """The run's settings from the environment, checked.
    Raises SetupError for values the run cannot go on with."""
    now = time.time() if now is None else now
    get = lambda key, default='': str(environ.get(key, default)).strip()   # noqa: E731
    art = Path(get('ART') or ART)
    gpu_index = get('GPU_INDEX') or '0'
    if not re.fullmatch(r'\d+', gpu_index):
        raise SetupError(f'GPU_INDEX={gpu_index!r} is not a GPU number')
    check = _flag(environ, 'CHECK')
    if not get('OUTPUT'):
        raise SetupError('OUTPUT is not set')
    output = Path(get('OUTPUT')).absolute()
    if not check and not get('CAPTURE_DIR'):
        raise SetupError('CAPTURE_DIR is not set')
    activate = get('SAM3D_ACTIVATE') or None
    fake = _flag(environ, 'FAKE_GPU')
    masks_from = get('MASKS_FROM') or None
    out = dict(
        check=check, art=art, output=output, capture=Path(get('CAPTURE_DIR')).absolute() if get('CAPTURE_DIR') else None,
        work=Path(get('WORK')).absolute() if get('WORK') else output / 'work',
        measured=get('MEASURED') or None, category=get('CATEGORY').upper() or None,
        views=_number(environ, 'VIEWS', VIEWS_DEFAULT, int, *VIEWS_RANGE),
        model_faces=_number(environ, 'MODEL_FACES', MODEL_FACES, int, 0),
        deadline=_number(environ, 'DEADLINE_EPOCH', now + DEADLINE_DEFAULT_S, float),
        gpu_index=gpu_index, gpu_lock=Path(get('GPU_LOCK') or art / f'gpu{gpu_index}.lock'),
        lock_wait=_number(environ, 'GPU_LOCK_WAIT_S', LOCK_WAIT_S, float, 0),
        keep_work=_flag(environ, 'KEEP_WORK'), fork=Path(get('FORK') or art / 'vendor' / 'MV-SAM3D'),
        sam3_py=get('SAM3_PY') or str(art / 'envs' / 'sam3' / 'bin' / 'python'),
        sam3d_py=get('SAM3D_PY') or ('python' if activate else str(art / 'envs' / 'sam3d' / 'bin' / 'python')),
        sam3d_activate=activate, masks_from=Path(masks_from).absolute() if masks_from else None, fake_gpu=fake,
        fake_fork=get('FAKE_FORK') or None, fake_fork_cmd=get('FAKE_FORK_CMD') or None,
        mask_frames=_number(environ, 'MASK_FRAMES', masks_sam3.MASK_FRAMES if IMPORT_ERROR is None else 120, int, 1),
        depth_source=(get('DEPTH_SOURCE') or 'auto').lower(), ignore_meta_floor=_flag(environ, 'IGNORE_META_FLOOR'),
        import_run=get('IMPORT_RUN') or None)
    if check:
        return out
    if out['depth_source'] not in ('auto', 'lidar'):
        raise SetupError(f"DEPTH_SOURCE={out['depth_source']!r}: v1 has the LiDAR route only")
    if out['import_run']:
        raise SetupError('IMPORT_RUN: import_run.py is not built in v1')
    if fake and not masks_from:
        raise SetupError('FAKE_GPU=1 takes S4 from MASKS_FROM, which is not set')
    if fake and not (out['fake_fork'] or out['fake_fork_cmd']):
        raise SetupError('FAKE_GPU=1 takes S9 from FAKE_FORK (module:function) or FAKE_FORK_CMD (a command), neither is set')
    if masks_from and not out['masks_from'].is_dir():
        raise SetupError(f'MASKS_FROM={masks_from} is not a folder')
    work, emptied = out['work'], (output / '.tmp', output / 'logs')       # this run empties those two
    if work == output or any(work == folder or folder in work.parents for folder in emptied):
        raise SetupError(f'WORK={work} must not be OUTPUT, nor OUTPUT/.tmp or OUTPUT/logs or a folder inside them')
    return out
def public_settings(config) -> dict:
    """The settings as plain JSON for report.json and check.json (report.json is never sent: paths are fine there)."""
    return {key: (str(value) if isinstance(value, Path) else value) for key, value in config.items()}
def write_json(path, data):
    """A whole JSON file or none: written under a temporary name, then renamed (the worker may read it any time)."""
    path = Path(path)
    part = path.with_name(path.name + '.part')
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(part, path)
def _plain(value):
    """records.plain when the stage modules imported, else a crude stand-in (error.json must still be written)."""
    if IMPORT_ERROR is None:
        return plain(value)
    return json.loads(json.dumps(value, default=str))
class Progress:
    """OUTPUT/progress.json {percent, stage, detail}. percent never decreases and never exceeds 95; stage is one of the
    heartbeat's values. Every write is kept in `history` for report.json."""

    def __init__(self, path, started=None):
        self.path, self.percent, self.stage, self.history = Path(path), 0, None, []
        self.started = time.time() if started is None else started

    def set(self, percent, stage, detail=''):
        if stage not in PROGRESS_STAGES:
            raise ValueError(f'progress stage {stage!r} is not one of {PROGRESS_STAGES}')
        self.percent = max(self.percent, min(int(percent), PROGRESS_MAX))
        self.stage = stage
        state = dict(percent=self.percent, stage=stage, detail=str(detail)[:200])
        self.history.append(dict(state, seconds=round(time.time() - self.started, 2)))
        write_json(self.path, state)
class _Tee:
    """Writes to several text streams (a stage's log file and the console the worker keeps in engine.log)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False
class Clock:
    """One ITIMER_REAL for the whole run: armed at the deadline, or, while the GPU lock is awaited, at the end of that
    wait. A blocking flock() is interrupted by it (Python retries an interrupted call unless the handler raises)."""

    def __init__(self, deadline):
        self.deadline, self.what, self.closing = float(deadline), None, False
        signal.signal(signal.SIGALRM, self._ring)

    def _ring(self, signum, frame):
        if not self.closing:
            raise Interrupted(self.what)

    def left(self):
        return self.deadline - time.time()

    def arm(self, seconds, what):
        self.what = what
        signal.setitimer(signal.ITIMER_REAL, max(float(seconds), 0.001))

    def arm_deadline(self):
        self.arm(self.left(), 'deadline')

    def stop(self):
        self.closing = True
        signal.setitimer(signal.ITIMER_REAL, 0)
def classify_masks(returncode, timed_out, log_text, done, past_deadline):
    """What a finished S4 child means: None when it left its candidates (done.json), else
    ('fail', code, detail) or ('crash', detail) for INTERNAL_ERROR."""
    if timed_out:
        return 'fail', WORKER_TIMEOUT, f'SAM 3 ran into its timeout, {CHILD_RESERVE_S} s before the deadline'
    if returncode is not None and returncode < 0:
        return 'fail', WORKER_TIMEOUT if past_deadline else DEPENDENCY_UNAVAILABLE, f'SAM 3 was killed by signal {-returncode}'
    if returncode == 0 and done:
        return None
    trouble = CUDA_TROUBLE.search(log_text or '')
    if trouble:
        return 'fail', DEPENDENCY_UNAVAILABLE, f'SAM 3 failed on the GPU ({trouble.group(0)}; exit {returncode})'
    return 'crash', f'SAM 3 exited {returncode} ' + ('without done.json' if returncode == 0 else 'with an error') + ' (see logs/S4_masks.log)'
def classify_sam3d(returncode, timed_out, log_text, row, has_result, past_deadline):
    """What a finished S9 child means, as (action, ...):
      ('continue', note)        result.glb is there (a failed grounding or pose step only loses the fork's placement,
                                which the refit never relies on: MVSAM3D_GROUNDING_FAILED goes into report.json)
      ('retry', detail)         MV-SAM3D ran out of GPU memory on the piece: once more with 3 views
      ('fail', code, detail)    WORKER_TIMEOUT, DEPENDENCY_UNAVAILABLE or RECONSTRUCTION_FAILED
      ('crash', detail)         no runs.json row and no GPU trouble in the log: a bug, INTERNAL_ERROR
    row: runs.json's 'obj00' row or None; has_result: its output folder holds result.glb."""
    if timed_out:
        return 'fail', WORKER_TIMEOUT, f'MV-SAM3D ran into its timeout, {CHILD_RESERVE_S} s before the deadline'
    if returncode is not None and returncode < 0:
        return 'fail', WORKER_TIMEOUT if past_deadline else DEPENDENCY_UNAVAILABLE, f'MV-SAM3D was killed by signal {-returncode}'
    error = str((row or {}).get('error') or '')
    if row is not None and has_result:
        if not error:
            return 'continue', None
        return 'continue', 'MVSAM3D_GROUNDING_FAILED' if GROUNDING.search(error) else 'MVSAM3D_ERROR_WITH_RESULT'
    if row is not None and OUT_OF_MEMORY.search(error):
        return 'retry', f'MV-SAM3D ran out of GPU memory: {error[:300]}'
    trouble = CUDA_TROUBLE.search(error) or CUDA_TROUBLE.search(log_text or '')
    if trouble:
        return 'fail', DEPENDENCY_UNAVAILABLE, f'MV-SAM3D failed on the GPU ({trouble.group(0)}; exit {returncode})'
    if row is not None:
        return 'fail', RECONSTRUCTION_FAILED, f"MV-SAM3D made no mesh: {error[:300] or 'no result.glb'}"
    return 'crash', f'MV-SAM3D exited {returncode} without a runs.json row for obj00 (see logs/S9_sam3d.log)'
def gpu_memory_of_others(gpu_index):
    """GiB that other processes hold on the GPU (nvidia-smi --query-compute-apps), or None when nvidia-smi cannot say."""
    try:
        done = subprocess.run(['nvidia-smi', '-i', str(gpu_index), '--query-compute-apps=pid,used_memory',
                               '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    total = 0.0
    for line in done.stdout.splitlines():
        parts = [part.strip() for part in line.split(',')]
        try:
            pid, mib = int(parts[0]), float(parts[1])
        except (IndexError, ValueError):            # '[N/A]' on some drivers: not counted
            continue
        if pid != os.getpid():
            total += mib
    return total / 1024.0
def acquire_lock(path, wait_s, clock, stage='S4'):
    """The GPU lock (an flock on its own open file, shared with the room pipeline: sam3d_run.sh:57-62), waited for at
    most min(wait_s, time to the deadline - LOCK_RESERVE_S) by a blocking flock that SIGALRM interrupts (V10; polling
    with LOCK_NB would lose every release to the room pipeline's blocking waiters). Returns (fd, seconds waited).
    Raises FurnitureError DEPENDENCY_UNAVAILABLE when the wait ends first."""
    try:
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o666)     # not inherited by the children (O_CLOEXEC)
    except OSError as error:
        raise FurnitureError(DEPENDENCY_UNAVAILABLE, f'the GPU lock {path} cannot be opened: {error}', stage=stage) from None
    budget = min(float(wait_s), clock.left() - LOCK_RESERVE_S)
    started = time.time()
    try:
        if budget <= 0:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise FurnitureError(DEPENDENCY_UNAVAILABLE, f'the GPU lock {path} is taken and no time is left to wait for it '
                                     f'({clock.left():.0f} s to the deadline)', stage=stage) from None
        else:
            clock.arm(budget, 'lock')
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
            except Interrupted as interrupted:
                if interrupted.what != 'lock':
                    raise
                try:                                 # the alarm may have rung just after the lock was granted
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise FurnitureError(DEPENDENCY_UNAVAILABLE, f'the GPU lock {path} stayed taken for {budget:.0f} s',
                                         stage=stage) from None
            finally:
                clock.arm_deadline()
    except BaseException:
        os.close(fd)
        raise
    return fd, time.time() - started
def release_lock(fd):
    if fd is not None:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
def git_sha():
    """The checkout's commit for MODEL's asset.generator ('unknown' outside a git checkout)."""
    try:
        done = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--short=12', 'HEAD'], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return 'unknown'
    sha = done.stdout.strip()
    return sha if done.returncode == 0 and re.fullmatch(r'[0-9a-f]{7,40}', sha) else 'unknown'
class Run:
    """One job: the stages in order, their logs, progress and report, the GPU lock and the children."""

    def __init__(self, config):
        self.config = config
        self.output = Path(config['output'])
        self.work = Path(config['work'])
        self.tmp = self.output / '.tmp'
        self.logs = self.output / 'logs'
        self.started = time.time()
        self.clock = Clock(config['deadline'])
        self.progress = Progress(self.output / 'progress.json', self.started)
        self.report = dict(pipeline=dict(version='v1', git=None, python=sys.version.split()[0], started_epoch=round(self.started, 3),
                                         deadline_epoch=config['deadline']),
                           settings=public_settings(config), timings={}, warnings={}, notes=[])
        self.warnings = {}          # stage -> warning codes for furniture.json (fit's and calibration's go through export)
        self.lock_fd = None
        self.current = None         # the stage running now, for an error that names none
        self.prepared = False

    # ---- plumbing
    def note_warnings(self, stage, codes):
        known = self.warnings.setdefault(stage, [])
        known += [str(code) for code in codes or () if str(code) not in known]

    def work_json(self, name, data):
        self.work.mkdir(parents=True, exist_ok=True)
        write_json(self.work / name, _plain(data))

    @contextlib.contextmanager
    def stage(self, name, title, percent, progress_stage):
        """A stage: the deadline checked, progress written, its prints tee'd into OUTPUT/logs/<name>_<title>.log (yielded,
        so a GPU child can write its output there too), its time added to report.json; an error without a stage gets
        this one."""
        self.current = name
        if self.clock.left() <= 0:
            raise FurnitureError(WORKER_TIMEOUT, f'the deadline {self.config["deadline"]:.0f} passed before {name} '
                                 f'({-self.clock.left():.0f} s ago)', stage=name)
        self.progress.set(percent, progress_stage, f'{name} {title}')
        started = time.perf_counter()
        with open(self.logs / f'{name}_{title}.log', 'a', encoding='utf-8') as handle:
            console_out, console_err = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = _Tee(handle, console_out), _Tee(handle, console_err)
            print(f'=== {name} {title}', flush=True)
            try:
                yield handle
            except FurnitureError as error:
                if error.stage is None:
                    error.stage = name
                print(f'=== {name} failed: {error.code}: {error.detail}', flush=True)
                raise
            except Interrupted:
                print(f'=== {name} stopped: the {"deadline came" if self.clock.what == "deadline" else "lock wait ended"}', flush=True)
                raise
            except BaseException:
                traceback.print_exc()
                raise
            finally:
                seconds = time.perf_counter() - started
                self.report['timings'][name] = round(self.report['timings'].get(name, 0.0) + seconds, 3)
                print(f'=== {name} {seconds:.1f} s', flush=True)
                sys.stdout, sys.stderr = console_out, console_err

    def child_env(self, extra=None):
        """The environment of a GPU child."""
        env = dict(os.environ)
        art = self.config['art']
        for key, value in (('HF_HOME', art / 'huggingface'), ('TORCH_HOME', art / 'torch-cache'), ('XDG_CACHE_HOME', art / 'cache')):
            env.setdefault(key, str(value))
        env.pop('TRANSFORMERS_CACHE', None)          # the container points it at /cache on the root disk (sam3d_run.sh:39)
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=self.config['gpu_index'], PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = os.pathsep.join([str(REPO)] + [p_ for p_ in [env.get('PYTHONPATH')] if p_])   # the children run package commands
        env.update(extra or {})
        return env

    def run_child(self, name, argv, log, cwd, env, activate=None):
        """A GPU child in this process group, writing into the stage's log `log`, stopped CHILD_RESERVE_S before the
        deadline. Returns (dict(returncode, timed_out, seconds), the text it wrote)."""
        left = self.clock.left() - CHILD_RESERVE_S
        if left <= 0:
            raise FurnitureError(WORKER_TIMEOUT, f'{self.clock.left():.0f} s to the deadline: too little to start {name}', stage=self.current)
        argv = [str(part) for part in argv]
        if activate:      # its own environment first, then ours where it matters (offline, the GPU, no .pyc files)
            keep = ' '.join(f'{key}={shlex.quote(env[key])}' for key in ('CUDA_VISIBLE_DEVICES', 'PYTHONDONTWRITEBYTECODE',
                                                                         'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', *SAM3D_ENV) if key in env)
            argv = ['bash', '-c', f'source "$0" && export {keep} && exec "$@"', str(activate)] + argv
        print(f'  {name}: {shlex.join(argv)} (in {cwd}, at most {left:.0f} s)', flush=True)
        sys.stdout.flush()
        log.flush()
        offset = os.fstat(log.fileno()).st_size
        started = time.time()
        try:
            done = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=str(cwd), timeout=left)
            returncode, timed_out = done.returncode, False
        except subprocess.TimeoutExpired:
            returncode, timed_out = None, True
        seconds = round(time.time() - started, 2)
        with open(log.name, 'rb') as reader:
            reader.seek(offset)
            text = reader.read().decode('utf-8', 'replace')
        print(f'\n  {name}: exit {returncode}{" (timeout)" if timed_out else ""} after {seconds:.1f} s', flush=True)
        return dict(returncode=returncode, timed_out=timed_out, seconds=seconds), text

    # ---- the job
    def prepare(self):
        """OUTPUT, logs/ and WORK ready; an earlier run's leftovers gone; a result already there is refused."""
        self.output.mkdir(parents=True, exist_ok=True)
        present = [name for name in RESULT_FILES if (self.output / name).exists()]
        if present:
            raise SetupError(f'OUTPUT {self.output} already holds {present}: it must not hold a result')
        for name in STALE_FILES:
            with contextlib.suppress(FileNotFoundError):
                (self.output / name).unlink()
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.logs.mkdir(exist_ok=True)
        for stale in self.logs.glob('*.log'):
            stale.unlink()
        self.work.mkdir(parents=True, exist_ok=True)
        self.prepared = True

    def execute(self):
        """The whole job; returns 0, raises whatever stopped it."""
        self.prepare()
        if self.clock.left() > 0:
            self.clock.arm_deadline()
        with open(self.logs / 'pipeline.log', 'a', encoding='utf-8') as handle:
            console_out, console_err = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = _Tee(handle, console_out), _Tee(handle, console_err)
            try:
                print(f'=== pipeline v1 at {REPO} ({sys.executable}); deadline in {self.clock.left():.0f} s', flush=True)
                return self.stages()
            finally:
                sys.stdout, sys.stderr = console_out, console_err

    def stages(self):
        config = self.config
        self.report['pipeline']['git'] = sha = git_sha()

        # ---- PREPROCESSING: S0-S1, S3, S2, B0, S2b
        with self.stage('S0', 'capture', 2, 'PREPROCESSING'):
            capture = capture_io.load_capture(config['capture'])
            if config['ignore_meta_floor'] and capture.floor_meta is not None:
                self.report['notes'].append(f'IGNORE_META_FLOOR: meta.floorHeightM {capture.floor_meta} not compared')
                capture.floor_meta = None
            self.report['capture'] = capture.to_json(frames=False)
            self.work_json('frames.json', capture.to_json(frames=True))
            self.note_warnings('S0', capture.warnings)
            usable = capture.usable()
            print(f'  {capture.route} layout, {len(capture.frames)} frames, {len(usable)} usable, '
                  f'{len(capture.with_depth())} usable with depth; warnings {capture.warnings}')
            if not capture.has_depth():        # V1: the JSON route, or a ZIP from a phone without LiDAR
                raise FurnitureError(SCALE_UNRELIABLE, f'{len(capture.with_depth())} usable frames have LiDAR depth '
                                     f'({capture_io.MIN_FRAMES} needed, {capture.route} layout): v1 measures with LiDAR only',
                                     message=NO_DEPTH_MESSAGE, stage='S2')
        with self.stage('S3', 'locate', 8, 'PREPROCESSING'):
            located = locate.locate(capture, usable)
            self.note_warnings('S3', located.detail.get('warnings', []))
            print(f'  X {np.round(located.X, 3).tolist()}, X_g {np.round(located.X_g, 3).tolist()}, '
                  f'yaw span {located.yaw_span_deg:.0f} deg, weak {located.weak}')
        with self.stage('S2', 'floor', 10, 'PREPROCESSING'):
            coarse = floors.estimate_floor(capture, usable, near_xz=located.X_g)
            print(f'  coarse floor {coarse.y:.4f} m ({coarse.source}), warnings {coarse.warnings}')
        with self.stage('S3', 'locate', 12, 'PREPROCESSING'):
            box0 = locate.provisional_box(capture, usable, located, coarse)       # on the coarse floor (+ 2 cm)
            self.report['located'] = located.to_json()                            # holds B0's report (detail['provisional_box'])
            self.report['box0'] = box0.to_json()
            self.work_json('locate.json', dict(located=located, box0=box0))
            print(f'  B0 {np.round(box0.dims, 3).tolist()} m ({located.detail["provisional_box"].get("source")})')
        with self.stage('S2b', 'floor', 14, 'PREPROCESSING'):
            floor = floors.refine_floor(capture, usable, coarse, box0)
            # the refined record's warnings are complete on their own: the coarse ones may hold a stale FLOOR_MISMATCH
            self.note_warnings('S2', floor.warnings)
            self.report['floor'] = floor.to_json()                                # the coarse record is in detail['coarse']
            self.work_json('floor.json', floor)
            print(f'  floor {floor.y:.4f} m ({floor.source}), tilt {floor.tilt_deg}, warnings {floor.warnings}')

        # ---- SEGMENTING and RECONSTRUCTING: S4, S5, S6, S8, S9 under one GPU lock (V10)
        with self.stage('S4', 'masks', 20, 'SEGMENTING'):
            frames = masks_sam3.choose_frames(capture, located, limit=config['mask_frames'])
            if not frames:
                raise FurnitureError(SEGMENTATION_FAILED, 'no usable frame sees the located item X_g (5 % margin, 0.4-4 m)', stage='S4')
            request = masks_sam3.write_request(self.work / 'masks', frames, category=config['category'])
            print(f'  {len(frames)} frames, {len(request["item_words"])} item words, {len(request["clutter_words"])} clutter words')
            self.progress.set(20, 'SEGMENTING', 'S4 waiting for the GPU lock')
            self.lock_fd, waited = acquire_lock(config['gpu_lock'], config['lock_wait'], self.clock, 'S4')
            self.report['gpu'] = dict(lock=str(config['gpu_lock']), lock_wait_s=round(waited, 2))
            print(f'  GPU lock {config["gpu_lock"]} taken after {waited:.1f} s')
        try:
            with self.stage('S4', 'masks', 21, 'SEGMENTING') as log:
                self.report['masks'] = self.masks(request, log)
            with self.stage('S5', 'segment', 32, 'SEGMENTING'):
                seg = segment.segment(capture, frames, located, floor, box0, self.work / 'masks')
                self.note_warnings('S5', seg.warnings)
                self.report['segment'] = seg.to_json()
                print(f"  {seg.stats['accepted']} of {seg.stats['frames']} frames accepted, |O| {seg.stats['cloud_points']}, "
                      f"B1 {np.round(seg.box.dims, 3).tolist()} m, closed {seg.closed}, warnings {seg.warnings}")
            with self.stage('S6', 'views', 42, 'SEGMENTING'):
                selection = {}
                # VIEW_FRAMES=id,id,...: SAM 3D gets these photos (picked by hand: a table's underside, its legs and
                # panel from all round), still rated and gated by choose_views; the first one stays the reference
                forced = [int(x) for x in os.environ.get('VIEW_FRAMES', '').split(',') if x.strip()]
                pool = [frame for frame in usable if frame.frame_id in forced] if forced else usable
                if forced and not pool:
                    raise SetupError(f'VIEW_FRAMES {forced}: none of these frames is usable')
                if forced and len(pool) < len(forced):
                    print(f'  VIEW_FRAMES: {sorted(set(forced) - {f.frame_id for f in pool})} not usable, left out', flush=True)
                chosen, view_warnings = viewing.choose_views(capture, pool, seg, floor, limit=min(config['views'], len(pool)) if forced else config['views'], report=selection)
                self.note_warnings('S6', view_warnings)
                self.report['views'] = dict(chosen=[view.to_json() for view in chosen], selection=selection, warnings=view_warnings)
                self.work_json('views_s6.json', dict(chosen=chosen, selection=selection, warnings=view_warnings))
                print(f'  views {[view.frame_id for view in chosen]} (turn {chosen[0].turns}), warnings {view_warnings}')
            used = self.reconstruct(capture, chosen, seg, floor)
        finally:
            release_lock(self.lock_fd)
            self.lock_fd = None

        # ---- SCALING: S10-S12
        with self.stage('S10', 'fork_result', 80, 'SCALING'):
            fork = refit.prepare_canonical(refit.load_fork_result(self.work / 'sam3d'), max_faces=config['model_faces'])
            self.report['fork'] = fork.to_json()
            print(f"  {len(fork.vertices)} vertices, {len(fork.faces)} faces, poses {sorted(fork.posed)}, "
                  f"decimation {fork.detail.get('decimation')}")
        with self.stage('S11', 'fit', 82, 'SCALING'):
            fit = refit.fit(fork, seg, capture, usable, floor, measured=config['measured'], category=config['category'], views=used)
            self.report['fit'] = fit.to_json()
            self.report['convention'] = fit.detail.get('convention')              # V12: the up and front convention
            self.work_json('fit.json', fit)
            print(f'  dims {np.round(fit.dims, 4).tolist()} m, yaw {np.degrees(fit.yaw):.2f} deg, accepted {fit.accepted}'
                  f'{"" if fit.accepted else " (" + str(fit.reason) + ")"}, warnings {fit.warnings}')
        with self.stage('S12', 'calibrate', 88, 'SCALING'):
            try:
                calibration = calibrate.calibrate(fit, seg, capture, usable, floor, measured=config['measured'])
            except FurnitureError as error:
                if getattr(error, 'report', None) is not None:          # the whole table of the refused scale
                    self.report['calibration'] = error.report
                raise
            self.report['calibration'] = calibration.to_json()
            self.work_json('calibration.json', calibration)
            print(f'  {calibration.scale_source}, case {calibration.case}, error {calibration.estimated_error_m} m, '
                  f'swap {calibration.swap_front}, warnings {calibration.warnings}')

        # ---- BUILDING_GEOMETRY: S13-S14, then the result into OUTPUT
        with self.stage('S13', 'export', 90, 'BUILDING_GEOMETRY'):
            codes = [code for stage in self.warnings.values() for code in stage]   # fit's and calibration's: merged by export
            exported = export.export(fit, calibration, self.tmp, f'dulleobang furniture {sha}', warnings=codes)
            self.report['export'] = dict(files=exported['files'], detail=exported['detail'])
            self.report['placement'] = exported['placement']
            self.report['result'] = dict(dimensions=exported['dimensions'], boundingBox=exported['boundingBox'], quality=exported['quality'])
            print(f"  dimensions {exported['dimensions']}, {exported['quality']}")
        with self.stage('S14', 'self_check', 93, 'BUILDING_GEOMETRY'):
            checked = self_check.check_output(self.tmp, expected_dimensions=exported['detail']['expected_dimensions'], write=True)
            status = self_check.verdict(checked)
            self.report['self_check'] = {key: checked.get(key) for key in ('ok', 'problems', 'own', 'advice', 'checkerErrors',
                                                                           'modelBoundsErrorM', 'modelTriangles', 'collisionTriangles')}
            if status == self_check.EXIT_BROKE:
                raise RuntimeError('self_check broke: ' + '; '.join(checked['checkerErrors']))
            if status != self_check.EXIT_OK:
                raise FurnitureError(INVALID_ARTIFACT, '; '.join([f"{p['code']}: {p['message']}" for p in checked['problems']]
                                                                 + list(checked['own'])), stage='S14')
            print(f"  ok, {checked['modelTriangles']} triangles, bounds error {checked['modelBoundsErrorM']} m, advice {checked['advice']}")
        self.finish()
        return errors.EXIT_OK

    def masks(self, request, log):
        """S4 under the lock: the GPU child in envs/sam3, or the CPU path from MASKS_FROM (also a child, through the same
        command line, so both leave the same files and done.json)."""
        config = self.config
        masks_dir = self.work / 'masks'
        argv = ['-u', '-m', 'dulleobang_ai.furniture.masks', 'masks_sam3', '--request', masks_dir / 'request.json']
        if config['masks_from']:
            python, source = sys.executable, 'MASKS_FROM'
            argv += ['--from-pngs', config['masks_from']]
        else:
            python, source = config['sam3_py'], 'SAM 3'
            if not os.access(python, os.X_OK):
                raise FurnitureError(DEPENDENCY_UNAVAILABLE, f'no SAM 3 environment at {python} (SAM3_PY)', stage='S4')
            hub = Path(os.environ.get('HF_HUB_CACHE') or Path(os.environ.get('HF_HOME') or config['art'] / 'huggingface') / 'hub')
            if not (hub / 'models--facebook--sam3').is_dir():
                raise FurnitureError(DEPENDENCY_UNAVAILABLE, f'facebook/sam3 is not in the Hugging Face cache {hub} (nothing '
                                     f'is downloaded at job time)', stage='S4')
        child, text = self.run_child(f'S4 {source}', [python, *argv], log, masks_dir, self.child_env())
        done = masks_dir / 'done.json'
        decision = classify_masks(child['returncode'], child['timed_out'], text, done.is_file(), self.clock.left() <= 0)
        if decision is not None:
            if decision[0] == 'fail':
                raise FurnitureError(decision[1], decision[2], stage='S4')
            raise RuntimeError(decision[1])
        record = json.loads(done.read_text(encoding='utf-8'))
        self.progress.set(30, 'SEGMENTING', 'S4 masks done')
        print(f"  {record.get('frames')} frames with candidates in {record.get('seconds')} s ({record.get('source')}), "
              f"{len(record.get('skipped') or {})} without")
        return dict(source=source, frames=[int(row['frameId']) for row in request['frames']], item_words=request['item_words'],
                    clutter_words=request['clutter_words'], category=request.get('category'), done=record, child=child)

    def reconstruct(self, capture, chosen, seg, floor):
        """S8 and S9 under the lock, with the one retry on 3 views after an out-of-memory failure. Returns the
        views MV-SAM3D was run on."""
        config = self.config
        sam3d = self.work / 'sam3d'
        attempts, used = [], list(chosen)
        self.report['fork_inputs'], self.report['sam3d'] = [], dict(attempts=attempts)
        while True:
            with self.stage('S8', 'fork_inputs', 48, 'RECONSTRUCTING'):
                content = fork_io.write_fork_inputs(capture, used, seg, floor, sam3d, category=config['category'])
                self.note_warnings('S8', content.get('warnings', []))
                piece = content['objects'][0]
                self.report['fork_inputs'].append(dict(frames=piece['frames'], self_check=content['self_check'],
                                                       reference_lidar_in_box=piece.get('reference_lidar_in_box'),
                                                       scene_points=piece.get('scene_points'), warnings=content.get('warnings'),
                                                       removed=content.get('removed')))
                print(f"  {len(used)} views, self-check share {content['self_check']['share']}, {piece.get('scene_points')} scene points")
            with self.stage('S9', 'sam3d', 50, 'RECONSTRUCTING') as log:
                child, text = self.sam3d(sam3d, log)
                row, has_result = self.fork_row(sam3d)
                decision = classify_sam3d(child['returncode'], child['timed_out'], text, row, has_result, self.clock.left() <= 0)
                attempts.append(dict(views=[view.frame_id for view in used], child=child, row=row, decision=list(decision[:2])))
                if decision[0] == 'continue':
                    if decision[1]:
                        self.report['notes'].append(decision[1])        # report.json only
                    self.report['sam3d']['run'] = row
                    self.progress.set(75, 'RECONSTRUCTING', 'S9 MV-SAM3D done')
                    return used
                if decision[0] == 'retry':
                    if len(attempts) == 1 and len(used) > RETRY_VIEWS:
                        print(f'  {decision[1]}; once more with {RETRY_VIEWS} views', flush=True)
                        self.note_warnings('S9', ['VIEWS_REDUCED'])
                        used = used[:RETRY_VIEWS]
                        continue
                    raise FurnitureError(DEPENDENCY_UNAVAILABLE, f'{decision[1]} ({len(used)} views'
                                         + (', the second try)' if len(attempts) > 1 else ')'), stage='S9')
                if decision[0] == 'fail':
                    raise FurnitureError(decision[1], decision[2], stage='S9')
                raise RuntimeError(decision[1])

    def sam3d(self, sam3d, log):
        """One S9 child: sam3d_infer.py in envs/sam3d (unchanged), or FAKE_FORK / FAKE_FORK_CMD under FAKE_GPU."""
        config = self.config
        if config['fake_gpu']:
            if config['fake_fork_cmd']:
                words = shlex.split(config['fake_fork_cmd'])
                argv = [word.replace('{work}', str(sam3d)) for word in words]
                if not any('{work}' in word for word in words):
                    argv.append(str(sam3d))
                return self.run_child('S9 FAKE_FORK_CMD', argv, log, sam3d, self.child_env())
            return self.fake_fork_in_process(sam3d)
        if not (config['fork'] / 'checkpoints' / 'hf' / 'pipeline.yaml').is_file():
            raise FurnitureError(DEPENDENCY_UNAVAILABLE, f"MV-SAM3D's weights are missing: {config['fork']}/checkpoints/hf/pipeline.yaml",
                                 stage='S9')
        if not config['sam3d_activate'] and not os.access(config['sam3d_py'], os.X_OK):
            raise FurnitureError(DEPENDENCY_UNAVAILABLE, f"no MV-SAM3D environment at {config['sam3d_py']} (SAM3D_PY, SAM3D_ACTIVATE)",
                                 stage='S9')
        others = self.wait_for_gpu_memory()
        self.report['sam3d']['gpu_memory_of_others_gib'] = None if others is None else round(others, 2)
        argv = [config['sam3d_py'], '-u', '-m', 'dulleobang_ai.sam3d_infer', 'sam3d_infer', '--fork', config['fork'], '--work', sam3d,
                *SAM3D_ARGS]
        return self.run_child('S9 MV-SAM3D', argv, log, sam3d, self.child_env(SAM3D_ENV), activate=config['sam3d_activate'])

    def fake_fork_in_process(self, sam3d):
        """FAKE_FORK=module:function (or path/to/file.py:function), called as function(WORK/sam3d) in this process."""
        import importlib
        import importlib.util
        target, _, function = self.config['fake_fork'].rpartition(':')
        if not target or not function:
            raise SetupError(f"FAKE_FORK={self.config['fake_fork']!r} is not module:function")
        if target.endswith('.py'):
            spec = importlib.util.spec_from_file_location(Path(target).stem, target)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        else:
            module = importlib.import_module(target)
        started = time.time()
        getattr(module, function)(sam3d)
        return dict(returncode=0, timed_out=False, seconds=round(time.time() - started, 2)), ''

    def wait_for_gpu_memory(self):
        """before MV-SAM3D, wait in GPU_BUSY_STEP_S steps while other processes hold more than
        GPU_BUSY_GIB on the GPU, at most as long as a lock wait may last; then DEPENDENCY_UNAVAILABLE."""
        budget = min(self.config['lock_wait'], self.clock.left() - LOCK_RESERVE_S)
        end = time.time() + max(budget, 0.0)
        while True:
            others = gpu_memory_of_others(self.config['gpu_index'])
            if others is None or others <= GPU_BUSY_GIB:
                return others
            if time.time() + GPU_BUSY_STEP_S > end:
                raise FurnitureError(DEPENDENCY_UNAVAILABLE, f'other processes hold {others:.1f} GiB on GPU {self.config["gpu_index"]} '
                                     f'(more than {GPU_BUSY_GIB:g})', stage='S9')
            print(f'  other processes hold {others:.1f} GiB on the GPU; waiting {GPU_BUSY_STEP_S} s', flush=True)
            time.sleep(GPU_BUSY_STEP_S)

    @staticmethod
    def fork_row(sam3d):
        """runs.json's 'obj00' row (None without one) and whether its output folder holds result.glb."""
        try:
            row = json.loads((sam3d / 'runs.json').read_text()).get(fork_io.SCENE)
        except (OSError, ValueError, AttributeError):
            return None, False
        if not isinstance(row, dict):
            return None, False
        output = Path(row['output']) if row.get('output') else None
        if output is not None and not output.is_absolute():
            output = sam3d / output
        return row, bool(output is not None and (output / 'result.glb').is_file())

    def finish(self):
        """The last step of a success: report.json into OUTPUT/.tmp, every result file moved into OUTPUT (furniture.json
        last), WORK cleared. The clock is stopped first: a result that is complete is not withdrawn at the deadline."""
        self.clock.stop()
        self.progress.set(95, 'BUILDING_GEOMETRY', 'done')
        self.report['warnings'] = dict(by_stage=self.warnings, written=self.report.get('result', {}).get('quality', {}).get('warnings'))
        self.report['progress'] = self.progress.history
        self.report['timings']['total'] = round(time.time() - self.started, 3)
        self.report['exit'] = dict(code=errors.EXIT_OK)
        write_json(self.tmp / 'report.json', _plain(self.report))
        moved = []
        try:
            for name in ('report.json',) + RESULT_FILES:
                os.replace(self.tmp / name, self.output / name)
                moved.append(name)
        except BaseException:
            for name in moved:                        # no result files on a failure
                with contextlib.suppress(OSError):
                    (self.output / name).unlink()
            raise
        shutil.rmtree(self.tmp, ignore_errors=True)
        if not self.config['keep_work']:
            for name in WORK_PARTS:
                path = self.work / name
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path, ignore_errors=True)
                elif path.exists() or path.is_symlink():
                    path.unlink()
            with contextlib.suppress(OSError):
                self.work.rmdir()                     # only when nothing else is in it

    def fail(self, error):
        """error.json and report.json for whatever stopped the run; returns the exit code."""
        self.clock.stop()
        release_lock(self.lock_fd)
        self.lock_fd = None
        if isinstance(error, Interrupted):
            error = FurnitureError(WORKER_TIMEOUT, f'the deadline {self.config["deadline"]:.0f} passed during {self.current}',
                                   stage=self.current)
        elif isinstance(error, SetupError):
            error = RuntimeError(f'setup: {error}')
        code, record = errors.failure(error, self.current)
        self.output.mkdir(parents=True, exist_ok=True)
        if self.prepared and self.tmp.exists():       # what S13 wrote and S14 refused: kept in WORK for a look
            with contextlib.suppress(OSError, shutil.Error):
                if any(self.tmp.iterdir()):
                    shutil.rmtree(self.work / 's14_output', ignore_errors=True)
                    self.work.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(self.tmp), str(self.work / 's14_output'))
            shutil.rmtree(self.tmp, ignore_errors=True)
        write_json(self.output / 'error.json', record)
        self.report['exit'] = dict(code=code, error=record)
        self.report['warnings'] = dict(by_stage=self.warnings)
        self.report['progress'] = self.progress.history
        self.report['timings']['total'] = round(time.time() - self.started, 3)
        if self.prepared:                             # never over an earlier run's report (prepare() refused its folder)
            with contextlib.suppress(Exception):
                write_json(self.output / 'report.json', _plain(self.report))
        line = f"=== failed: exit {code}, {record['code']} at {record['stage']}: {record['detail']}"
        print(line, file=sys.stderr, flush=True)
        if self.prepared:
            with contextlib.suppress(OSError), open(self.logs / 'pipeline.log', 'a', encoding='utf-8') as handle:
                handle.write(line + '\n')
        return code
def _run_quiet(argv, timeout=600, env=None):
    try:
        done = subprocess.run([str(part) for part in argv], capture_output=True, text=True, timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError) as error:
        return False, f'{type(error).__name__}: {error}'
    text = (done.stdout + done.stderr).strip()
    return done.returncode == 0, text[-600:]
def check_setup(config) -> dict:
    """what a job will need on this machine, without running one. Each check: {name, ok, detail}."""
    art, fork = config['art'], config['fork']
    hf_home = Path(os.environ.get('HF_HOME') or art / 'huggingface')
    torch_home = Path(os.environ.get('TORCH_HOME') or art / 'torch-cache')
    checks, hints = [], []

    def add(name, ok, detail=''):
        checks.append(dict(name=name, ok=bool(ok), detail=str(detail)))
        return bool(ok)

    add('envs/base', IMPORT_ERROR is None, sys.executable if IMPORT_ERROR is None else f'{sys.executable}: {IMPORT_ERROR!r}')
    add('envs/sam3', os.access(config['sam3_py'], os.X_OK), config['sam3_py'])
    probe = 'import torch, transformers; from transformers import Sam3Model; print(torch.__version__, transformers.__version__)'
    if os.access(config['sam3_py'], os.X_OK):
        add('envs/sam3 imports SAM 3', *_run_quiet([config['sam3_py'], '-c', probe]))
    pipeline_yaml = fork / 'checkpoints' / 'hf' / 'pipeline.yaml'
    if add('MV-SAM3D weights', pipeline_yaml.is_file(), pipeline_yaml):
        named = re.findall(r'^\s*\w+_(?:config|ckpt)_path\s*:\s*["\']?([^"\'\s#]+)', pipeline_yaml.read_text(errors='replace'), re.M)
        missing = [name for name in named if name not in ('null', 'None', '~') and not (pipeline_yaml.parent / name).exists()]
        add('files pipeline.yaml names', not missing, f'{len(named)} named' + (f', missing {missing}' if missing else ''))
    add('facebook/sam3 in HF_HOME', (hf_home / 'hub' / 'models--facebook--sam3').is_dir(), hf_home / 'hub')
    texts = ''.join(path.read_text(errors='replace') for path in (fork / 'checkpoints' / 'hf').glob('*.yaml')) if pipeline_yaml.is_file() else ''
    for name in sorted(set(re.findall(r'Ruicheng/moge[\w.-]*', texts))):
        folder = hf_home / 'hub' / ('models--' + name.replace('/', '--'))
        add(f'{name} in HF_HOME', folder.is_dir(), folder)
    dinov2 = sorted(set(re.findall(r'dinov2_vit\w+', texts)))
    add('DINOv2 code in TORCH_HOME', (torch_home / 'hub' / 'facebookresearch_dinov2_main').is_dir(), torch_home / 'hub')
    for name in dinov2:
        weights = sorted((torch_home / 'hub' / 'checkpoints').glob(name + '*')) if (torch_home / 'hub' / 'checkpoints').is_dir() else []
        add(f'{name} weights in TORCH_HOME', weights, weights[0] if weights else torch_home / 'hub' / 'checkpoints')
    # the python that runs MV-SAM3D: SAM3D_PY, or an activate script
    probe = (f'import sys; sys.path.insert(0, {str(fork)!r}); sys.path.append({str(fork / "notebook")!r}); import torch; '
             'from sam3d_objects.pose_align.grounding import validate_grounding_inputs; print(torch.__version__, torch.cuda.is_available())')

    def sam3d_probe(python, activate):
        argv = [python, '-c', probe]
        if activate:
            argv = ['bash', '-c', 'source "$0" && exec "$@"', activate] + argv
        return _run_quiet(argv)
    ok, detail = sam3d_probe(config['sam3d_py'], config['sam3d_activate'])
    add('envs/sam3d imports MV-SAM3D', ok, f"{config['sam3d_activate'] or config['sam3d_py']}: {detail}")
    ok, detail = _run_quiet(['nvidia-smi', '-i', config['gpu_index'], '--query-gpu=name,memory.total,memory.used', '--format=csv,noheader'], 60)
    add(f'nvidia-smi sees GPU {config["gpu_index"]}', ok, detail)
    try:
        fd = os.open(str(config['gpu_lock']), os.O_RDWR | os.O_CREAT, 0o666)
    except OSError as error:
        add('GPU lock writable', False, f"{config['gpu_lock']}: {error}")
    else:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            held = 'free now'
        except BlockingIOError:
            held = 'held by another job now'
        os.close(fd)
        add('GPU lock writable', True, f"{config['gpu_lock']} ({held})")
    folder = config['work']
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    free = shutil.disk_usage(folder).free / 1e9
    add(f'{MIN_FREE_GB:g} GB free under WORK', free >= MIN_FREE_GB, f'{free:.1f} GB free at {folder}')
    return dict(ok=all(check['ok'] for check in checks), checks=checks, hints=hints, settings=public_settings(config),
                note='DA3 (S7) is not built in v1, so depth-anything is not checked')
def main_pipeline(environ=None) -> int:
    environ = os.environ if environ is None else environ
    output = str(environ.get('OUTPUT', '')).strip()
    try:
        config = settings(environ)
    except Exception as error:                      # noqa: BLE001 - no run without its settings
        print(f'pipeline.py: {error}', file=sys.stderr, flush=True)
        if output:
            with contextlib.suppress(Exception):
                Path(output).mkdir(parents=True, exist_ok=True)
                write_json(Path(output) / 'error.json', errors.failure(RuntimeError(f'setup: {error}'), 'setup')[1])
        return errors.EXIT_INTERNAL
    if config['check']:
        config['output'].mkdir(parents=True, exist_ok=True)
        result = check_setup(config)
        write_json(config['output'] / 'check.json', result)
        for check in result['checks']:
            print(f"{'ok  ' if check['ok'] else 'FAIL'} {check['name']}: {check['detail']}")
        for hint in result['hints']:
            print(f'hint: {hint}')
        return errors.EXIT_OK if result['ok'] else errors.EXIT_RETRY
    run = Run(config)
    try:
        if IMPORT_ERROR is not None:
            raise RuntimeError(f'the stage modules do not import in {sys.executable}: {IMPORT_ERROR!r}')
        return run.execute()
    except BaseException as error:                  # noqa: BLE001 - every failure leaves error.json and an exit code
        if isinstance(error, (KeyboardInterrupt, SystemExit)):     # never exit 0 (or 2, 3) without saying why
            error = RuntimeError(f'{type(error).__name__} {error} during {run.current}')
        try:
            return run.fail(error)
        except BaseException:                       # noqa: BLE001 - even error.json failed: still a bug's exit code
            traceback.print_exc()
            return errors.EXIT_INTERNAL


COMMANDS = {'pipeline': main_pipeline}


def main():
    """python -m dulleobang_ai.furniture.pipeline COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
