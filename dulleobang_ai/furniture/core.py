"""Definitions every furniture step shares: the job's error codes, the records passed between steps and the box geometry.
"""
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
import math
import re
import sys

import numpy as np


EXIT_OK, EXIT_INTERNAL, EXIT_FAILED, EXIT_RETRY = 0, 1, 2, 3
INSUFFICIENT_FRAMES = 'INSUFFICIENT_FRAMES'
TRACKING_UNSTABLE = 'TRACKING_UNSTABLE'
SEGMENTATION_FAILED = 'SEGMENTATION_FAILED'
SCALE_UNRELIABLE = 'SCALE_UNRELIABLE'
RECONSTRUCTION_FAILED = 'RECONSTRUCTION_FAILED'
INVALID_ARTIFACT = 'INVALID_ARTIFACT'
DEPENDENCY_UNAVAILABLE = 'DEPENDENCY_UNAVAILABLE'
WORKER_TIMEOUT = 'WORKER_TIMEOUT'
INTERNAL_ERROR = 'INTERNAL_ERROR'
CODES: dict[str, tuple[int, str]] = {
    INSUFFICIENT_FRAMES: (EXIT_FAILED, '가구 전체가 잘 보이는 사진이 부족합니다. 가구에서 1~2 m 떨어져 둘레를 천천히 한 바퀴 돌며 다시 촬영해 주세요.'),
    TRACKING_UNSTABLE: (EXIT_FAILED, '촬영 중 위치 추적이 불안정했습니다. 밝은 곳에서 천천히 다시 촬영해 주세요.'),
    SEGMENTATION_FAILED: (EXIT_FAILED, '사진에서 가구를 찾지 못했습니다. 가구가 화면에 크게 보이고 사람이나 다른 물건이 가리지 않게 다시 촬영해 주세요.'),
    SCALE_UNRELIABLE: (EXIT_FAILED, '가구 크기를 믿을 만하게 잴 수 없었습니다. 가구에서 1~2 m 떨어져 둘레를 천천히 한 바퀴 돌며 다시 촬영해 주세요.'),
    RECONSTRUCTION_FAILED: (EXIT_FAILED, '3D 모델을 만들지 못했습니다. 다시 촬영해 주세요.'),
    INVALID_ARTIFACT: (EXIT_FAILED, '결과 파일 검증에 실패했습니다. 같은 문제가 반복되면 관리자에게 알려 주세요.'),
    DEPENDENCY_UNAVAILABLE: (EXIT_RETRY, 'AI 처리 장치가 바빠 잠시 후 다시 시도합니다.'),
    WORKER_TIMEOUT: (EXIT_RETRY, '처리 시간이 초과되어 다시 시도합니다.'),
}
NO_DEPTH_MESSAGE = '이 촬영에는 LiDAR 깊이 정보가 없어 가구 크기를 잴 수 없습니다. LiDAR가 있는 iPhone Pro 또는 iPad Pro로 다시 촬영해 주세요.'
MOVED_MESSAGE = '촬영 중 가구가 움직였습니다. 가구를 그대로 두고 다시 촬영해 주세요.'
INTERNAL_ERROR_MESSAGE = '처리 중 오류가 생겼습니다. 잠시 후 다시 시도합니다.'
MESSAGE_LIMIT = 500                    # JobFailure.message maxLength (openapi.json:14763-14766)
WARNINGS = (
    'NO_DEPTH', 'FLOOR_ESTIMATED', 'FLOOR_MISMATCH', 'FLOOR_NOT_LEVEL', 'NOT_ON_FLOOR', 'LOW_COVERAGE', 'BACK_NOT_SEEN',
    'TOP_NOT_SEEN', 'FEW_VIEWS', 'VIEWS_REDUCED', 'ITEM_CUT_OFF', 'PARTLY_HIDDEN', 'MASKS_REPAIRED', 'FRAMES_REJECTED',
    'POSE_OUTLIERS_DROPPED', 'NEIGHBOUR_CLOSE', 'THIN_PARTS', 'BLURRY_VIEWS', 'MIXED_LIGHTING', 'TILT_CORRECTED',
    'PROPORTIONS_ADJUSTED', 'SCALE_DISAGREEMENT', 'SIZE_DISAGREEMENT', 'CONVENTION_CHECK_LOW', 'YAW_AMBIGUOUS',
    'YAW_MISMATCH', 'FRONT_FROM_TYPED_SIZE', 'TYPED_SIZE_USED', 'TYPED_SIZE_MISMATCH', 'TYPED_SIZE_IGNORED',
    'SIZE_UNVERIFIED', 'CATEGORY_MISMATCH', 'EXIF_ORIENTATION_IGNORED', 'ARCORE_POSES', 'LOCATION_WEAK', 'MANY_FRAMES',
    'FRAMES_DROPPED', 'DEPTH_UNREADABLE')
WARNING_LIMIT, WARNING_LENGTH = 30, 120
_UPPER_SNAKE = re.compile(r'[A-Z][A-Z0-9]*(_[A-Z0-9]+)*\Z')
class FurnitureError(Exception):
    """An expected failure of one stage: the job ends with `code` (exit_code 2 or 3, or 1 for INTERNAL_ERROR).

    code     a key of CODES, or INTERNAL_ERROR
    detail   English, for the logs and error.json's detail (the worker does not send it)
    stage    where it happened (pipeline.py fills it in when the stage did not)"""

    def __init__(self, code: str, detail: str, message: str | None = None, stage: str | None = None):
        if code == INTERNAL_ERROR:
            exit_code, default = EXIT_INTERNAL, INTERNAL_ERROR_MESSAGE
        elif code in CODES:
            exit_code, default = CODES[code]
        else:
            raise ValueError(f'unknown failure code {code!r}; use one of {sorted(CODES)} or {INTERNAL_ERROR}')
        message = default if message is None else message
        if not isinstance(message, str) or not 1 <= len(message) <= MESSAGE_LIMIT:
            raise ValueError(f'a failure message must be 1-{MESSAGE_LIMIT} characters, got {message!r}')
        super().__init__(f'{code}: {detail}')
        self.code, self.detail, self.message, self.stage = code, str(detail), message, stage
        self.exit_code = exit_code
        # the backend retries INTERNAL_ERROR too (JobCommandService.java:94-98); the worker sends it with retryable true
        self.retryable = exit_code == EXIT_RETRY or code == INTERNAL_ERROR

    def to_json(self) -> dict:
        """error.json: {code, message, detail, stage, retryable}."""
        return dict(code=self.code, message=self.message, detail=self.detail, stage=self.stage, retryable=self.retryable)
def failure(error: BaseException, stage: str | None = None) -> tuple[int, dict]:
    """The exit code and error.json content for anything a stage raised: a FurnitureError as it is (its stage, else
    `stage`), any other exception as INTERNAL_ERROR with the generic message and the exception in the detail."""
    if isinstance(error, FurnitureError):
        record = error.to_json()
        if record['stage'] is None:
            record['stage'] = stage
        return error.exit_code, record
    return EXIT_INTERNAL, dict(code=INTERNAL_ERROR, message=INTERNAL_ERROR_MESSAGE, detail=f'{type(error).__name__}: {error}',
                               stage=stage, retryable=True)
def ordered_warnings(codes, limit: int = WARNING_LIMIT) -> list[str]:
    """Warning codes for furniture.json: each once, most important first (WARNINGS order; codes not listed there come
    after, in the order first given), at most `limit`. A code that is not UPPER_SNAKE or is longer than 120
    characters is a bug in the stage that made it: ValueError."""
    seen = []
    for code in codes:
        if not isinstance(code, str) or not _UPPER_SNAKE.match(code) or len(code) > WARNING_LENGTH:
            raise ValueError(f'warning codes are UPPER_SNAKE, at most {WARNING_LENGTH} characters: {code!r}')
        if code not in seen:
            seen.append(code)
    rank = {code: number for number, code in enumerate(WARNINGS)}
    first = {code: number for number, code in enumerate(seen)}
    return sorted(seen, key=lambda code: (rank.get(code, len(WARNINGS)), first[code]))[:limit]


OPENGL = np.diag([1., -1., -1., 1.])
TURN = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])      # camera axes after the image is turned a quarter clockwise
UP = np.array([0., 1., 0.])
def to_opencv(T):
    """OpenGL camera-to-world -> OpenCV camera-to-world (also for a stack of N x 4 x 4)."""
    return np.asarray(T, float) @ OPENGL
def camera_axis(T):
    """Unit optical axis (viewing direction) in the world: -z of the OpenGL camera."""
    axis = -np.asarray(T, float)[..., :3, 2]
    return axis / np.linalg.norm(axis, axis=-1, keepdims=True)
def project(points, T, K):
    """World points into one image: pixel positions uv (N x 2) and depth z (N,) along the optical axis, > 0 in front.

    u = fx x/(-z_gl) + cx and v = cy - fy y/(-z_gl), with (x, y, z_gl) the point in the OpenGL camera. uv is NaN for
    points at or behind the camera plane (z <= 1e-9), so an unchecked point behind the camera never lands in the
    image by the mirror image of its projection; callers still test z against their own near limit."""
    T = np.asarray(T, float)
    points = np.atleast_2d(np.asarray(points, float))
    local = (points - T[:3, 3]) @ T[:3, :3]                   # rows: R^T (X - a)
    z = -local[:, 2]
    safe = np.where(z > 1e-9, z, np.nan)
    u = K[0, 0] * local[:, 0] / safe + K[0, 2]
    v = K[1, 2] - K[1, 1] * local[:, 1] / safe
    return np.stack([u, v], axis=1), z
def in_image(uv, z, width, height, margin=0.0, near=0.1):
    """bool (N,): in front of the camera by more than `near` metres and inside the image, `margin` being a share of the
    image size kept free at each border. The image spans -0.5 .. width - 0.5 (pixel centres at whole numbers)."""
    uv = np.asarray(uv, float)
    with np.errstate(invalid='ignore'):
        return ((np.asarray(z) > near) & (uv[:, 0] >= margin * width - 0.5) & (uv[:, 0] < (1 - margin) * width - 0.5)
                & (uv[:, 1] >= margin * height - 0.5) & (uv[:, 1] < (1 - margin) * height - 0.5))
def back_project(z, K, T, mask=None, step=1, return_pixels=False):
    """World points of a depth map: z in metres along the optical axis (0 or non-finite = no depth), K of that map's
    resolution, pixel (col j, row i) centred at (j, i). Every `step`-th row and column; `mask` (same shape) limits the
    pixels. Rows of the result follow the pixels in row-major order. With return_pixels: (points, rows, cols)."""
    z = np.asarray(z)
    mask = None if mask is None else np.asarray(mask, bool)
    rows, cols = np.mgrid[0:z.shape[0]:step, 0:z.shape[1]:step]
    depth = z[::step, ::step].astype(float)
    keep = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        keep &= mask[::step, ::step]
    rows, cols, depth = rows[keep], cols[keep], depth[keep]
    local = np.stack([(cols - K[0, 2]) * depth / K[0, 0], -(rows - K[1, 2]) * depth / K[1, 1], -depth], axis=1)   # OpenGL camera
    T = np.asarray(T, float)
    points = local @ T[:3, :3].T + T[:3, 3]
    return (points, rows, cols) if return_pixels else points
def scaled(K, s):
    """Intrinsics of the same camera at another image size, s = new size / old size (one number, or (sx, sy)):
    f' = f s and c' = (c + 0.5) s - 0.5, pixel centres at whole numbers in both.
    The one rule for the depth K of every frame; the app's note multiplies c by s, 0.43 depth px
    (about 3 mm at 1.5 m) away from this."""
    sx, sy = (float(s), float(s)) if np.ndim(s) == 0 else (float(s[0]), float(s[1]))
    K = np.asarray(K, float)
    out = K.copy()
    out[0] *= sx
    out[1] *= sy
    out[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    out[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return out
def _up_in_camera(T):
    """World up in OpenCV camera axes."""
    return to_opencv(T)[..., :3, :3].swapaxes(-1, -2) @ UP
def upright_turns(T):
    """Clockwise quarter turns t (0..3) so that turn_image(img, t) shows world-up at the top: t = rint(-deg(atan2(up_x,
    -up_y))/90) mod 4 with up = world up in OpenCV camera axes, a per-frame version of mesh_pipeline.upright_turns
    (which takes the mean over a capture). An int for one 4 x 4, an int array for a stack."""
    up = _up_in_camera(T)
    turns = np.rint(-np.degrees(np.arctan2(up[..., 0], -up[..., 1])) / 90).astype(int) % 4
    return int(turns) if np.ndim(turns) == 0 else turns
def roll_deg(T, turns):
    """Roll left after the image is turned `turns` quarters clockwise, in degrees (-180, 180]: the angle of world up in
    the turned image from the image's up direction, positive towards the image's right. Within +-45 degrees after
    upright_turns(T); its size is the residual roll."""
    up = _up_in_camera(T)
    for _ in range(int(turns) % 4):
        up = TURN @ up                                        # the turned camera's rotation is R TURN^T
    return float(np.degrees(np.arctan2(up[0], -up[1])))
def turn_image(img, t):
    """An image turned t quarters clockwise (np.rot90(img, -t)), as a contiguous array."""
    return np.ascontiguousarray(np.rot90(img, -t))
def unturn_image(img, t):
    """Undo turn_image(img, t)."""
    return np.ascontiguousarray(np.rot90(img, t))
def turn_camera(K, C_cv, width, height, turns):
    """Intrinsics, camera-to-world pose and size of a camera whose image was turned `turns` quarters clockwise.
    C_cv is the OpenCV camera-to-world. The same turn as scene.turn_camera."""
    k, pose = K.copy(), C_cv.copy()
    for _ in range(turns):
        k = np.array([[k[1, 1], 0, height - 1 - k[1, 2]], [0, k[0, 0], k[0, 2]], [0, 0, 1.0]])
        pose[:3, :3] = pose[:3, :3] @ TURN.T
        width, height = height, width
    return k, pose, width, height
def R_y(psi):
    """Rotation by psi radians about +y: [[c, 0, s], [0, 1, 0], [-s, 0, c]]."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
def rotation_angle_deg(R):
    """Angle of a rotation matrix, degrees 0..180."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))
def wrap_deg(angle):
    """Angle(s) in degrees wrapped to (-180, 180]."""
    wrapped = (np.asarray(angle, float) + 180.0) % 360.0 - 180.0
    wrapped = np.where(wrapped == -180.0, 180.0, wrapped)
    return float(wrapped) if np.ndim(wrapped) == 0 else wrapped
def view_yaw_deg(position, centre):
    """Yaw of a camera position about an item centre, degrees: atan2(a_x - c_x, a_z - c_z), the app's viewYaw
    (FurnitureShots.swift:306). 0 is a camera on the +z side of the centre."""
    d = np.asarray(position, float) - np.asarray(centre, float)
    return np.degrees(np.arctan2(d[..., 0], d[..., 2]))
def translate(x, y, z):
    """4 x 4 translation."""
    m = np.eye(4)
    m[:3, 3] = x, y, z
    return m
def world_to_aligned(floor):
    """The fork's aligned frame for furniture: the ARKit world (already y up) with the floor moved to y = 0."""
    return translate(0.0, -float(floor), 0.0)
def similarity(source, target):
    """Scale, rotation, translation with target = scale * source @ rotation.T + translation (Umeyama). A copy of"""
    a, b = source - source.mean(0), target - target.mean(0)
    u, d, vt = np.linalg.svd(b.T @ a / len(a))
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1, 1, sign]) @ vt
    scale = (d * [1, 1, sign]).sum() / (a ** 2).sum(1).mean()
    return scale, rotation, target.mean(0) - scale * source.mean(0) @ rotation.T
def min_area_rect(xz, trim=(1, 99), step_deg=0.5):
    """    depthbox_test.py / depthbox_vote.py, which measured the chair to a few cm): yaw in [0, pi/2), axes
    a1 = (cos yaw, sin yaw) and a2 = (-sin yaw, cos yaw); sides = the extents between the trim percentiles along a1 and
    a2; centre = the middle of those extents, back in (x, z). trim None takes the plain minimum and maximum.

    The angle is searched every `step_deg` (on at most 4000 of the points), then refined to step_deg/10 around the
    best; the sides and centre come from all points at the chosen angle."""
    xz = np.asarray(xz, float).reshape(-1, 2)
    xz = xz[np.isfinite(xz).all(1)]
    if len(xz) < 3:
        raise ValueError(f'min_area_rect needs at least 3 points, got {len(xz)}')
    sample = xz if len(xz) <= 4000 else xz[np.random.default_rng(0).choice(len(xz), 4000, replace=False)]

    def extents(points, angles):
        c, s = np.cos(angles), np.sin(angles)
        along = (points[:, :1] * c + points[:, 1:] * s, -points[:, :1] * s + points[:, 1:] * c)
        if trim is None:
            return [(a.min(0), a.max(0)) for a in along]
        return [tuple(np.percentile(a, trim, axis=0)) for a in along]

    def area(points, angles):
        (lo1, hi1), (lo2, hi2) = extents(points, angles)
        return (hi1 - lo1) * (hi2 - lo2)

    step = np.radians(step_deg)
    coarse = np.arange(0.0, np.pi / 2, step)
    best = coarse[int(np.argmin(area(sample, coarse)))]
    fine = (best + np.linspace(-step, step, 21)) % (np.pi / 2)
    yaw = float(fine[int(np.argmin(area(xz, fine)))])
    (lo1, hi1), (lo2, hi2) = extents(xz, np.array([yaw]))
    sides = np.array([hi1[0] - lo1[0], hi2[0] - lo2[0]])
    middle1, middle2 = (lo1[0] + hi1[0]) / 2, (lo2[0] + hi2[0]) / 2
    centre = middle1 * np.array([np.cos(yaw), np.sin(yaw)]) + middle2 * np.array([-np.sin(yaw), np.cos(yaw)])
    return yaw, sides, centre
def ray_point_irls(origins, directions, iters=10, min_ahead=0.3):
    """The point nearest all rays, robustly: X = (sum w A)^-1 sum w A a with A = I - g g^T, residual
    r = |A (X - a)|, distance along the ray d = g . (X - a); weights 1 / (1 + (r/c)^2) with c = max(0.1, 1.4826 median r),
    and 0 where d < min_ahead (a camera looking away, or standing past the point). `iters` rounds from equal weights.
    Works in 3-D (camera centres and optical axes) and in 2-D (their x-z parts: the footprint variant).
    Returns (X, weights, residuals) of the last round; weights all 0 means every ray points away."""
    a = np.atleast_2d(np.asarray(origins, float))
    g = np.atleast_2d(np.asarray(directions, float))
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    projector = np.eye(a.shape[1]) - g[:, :, None] * g[:, None, :]
    pulled = projector @ a[:, :, None]
    weights = np.ones(len(a))
    X = a.mean(0)
    residuals = np.linalg.norm((projector @ (X - a)[:, :, None])[:, :, 0], axis=1)
    for _ in range(iters):
        if weights.sum() <= 0:
            break
        matrix = (weights[:, None, None] * projector).sum(0)
        X = np.linalg.lstsq(matrix, (weights[:, None, None] * pulled).sum(0)[:, 0], rcond=None)[0]
        offset = X - a
        residuals = np.linalg.norm((projector @ offset[:, :, None])[:, :, 0], axis=1)
        ahead = (g * offset).sum(1)
        c = max(0.1, 1.4826 * float(np.median(residuals)))
        weights = 1.0 / (1.0 + (residuals / c) ** 2)
        weights[ahead < min_ahead] = 0.0
    return X, weights, residuals
@dataclass(eq=False)
class Box:
    """A gravity-aligned box in the ARKit world: footprint centre (x, z), yaw of its first horizontal axis
    a1 = (cos yaw, 0, sin yaw), sides along a1 and a2 = (-sin yaw, 0, cos yaw), from `floor` up to `top`.
    Local coordinates (to_local) are (along a1 from the centre, up from the floor, along a2 from the centre)."""
    centre_xz: np.ndarray
    yaw: float
    sides: np.ndarray
    floor: float
    top: float

    FACES = ('a1-', 'a1+', 'a2-', 'a2+', 'top', 'bottom')

    def __post_init__(self):
        self.centre_xz = np.asarray(self.centre_xz, float).reshape(2).copy()
        self.sides = np.asarray(self.sides, float).reshape(2).copy()
        self.yaw, self.floor, self.top = float(self.yaw), float(self.floor), float(self.top)

    @property
    def a1(self):
        return np.array([np.cos(self.yaw), 0.0, np.sin(self.yaw)])

    @property
    def a2(self):
        return np.array([-np.sin(self.yaw), 0.0, np.cos(self.yaw)])

    @property
    def height(self):
        return self.top - self.floor

    @property
    def dims(self):
        """(side along a1, height, side along a2)."""
        return np.array([self.sides[0], self.height, self.sides[1]])

    @property
    def centre(self):
        """The middle of the box in the world (mid height)."""
        return np.array([self.centre_xz[0], (self.floor + self.top) / 2, self.centre_xz[1]])

    @property
    def floor_centre(self):
        """The middle of the bottom face in the world."""
        return np.array([self.centre_xz[0], self.floor, self.centre_xz[1]])

    def to_local(self, points):
        """(N, 3): along a1 from the centre, up from the floor, along a2 from the centre."""
        p = np.atleast_2d(np.asarray(points, float))
        dx, dz = p[:, 0] - self.centre_xz[0], p[:, 2] - self.centre_xz[1]
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.stack([c * dx + s * dz, p[:, 1] - self.floor, -s * dx + c * dz], axis=1)

    def to_world(self, local):
        """Inverse of to_local."""
        q = np.atleast_2d(np.asarray(local, float))
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.stack([self.centre_xz[0] + c * q[:, 0] - s * q[:, 2], self.floor + q[:, 1],
                         self.centre_xz[1] + s * q[:, 0] + c * q[:, 2]], axis=1)

    def corners(self):
        """(8, 3) corners, ordered x-major like mesh_pipeline.box_corners: (-a1, bottom, -a2), (-a1, bottom, +a2),
        (-a1, top, -a2), ..., (+a1, top, +a2)."""
        half1, half2 = self.sides / 2
        local = [(x, y, z) for x in (-half1, half1) for y in (0.0, self.height) for z in (-half2, half2)]
        return self.to_world(np.array(local))

    def grid(self, steps=9):
        """(steps**3, 3) points spread evenly through the box, faces included, x-major (sam3d_scene.box_grid)."""
        across = np.linspace(-0.5, 0.5, steps)
        up = np.linspace(0.0, 1.0, steps)
        local = np.array([(x * self.sides[0], y * self.height, z * self.sides[1]) for x in across for y in up for z in across])
        return self.to_world(local)

    def contains(self, points, margin=0.0):
        """bool (N,): inside the box grown by `margin` metres on every face."""
        local = self.to_local(points)
        return ((np.abs(local[:, 0]) <= self.sides[0] / 2 + margin) & (np.abs(local[:, 2]) <= self.sides[1] / 2 + margin)
                & (local[:, 1] >= -margin) & (local[:, 1] <= self.height + margin))

    def grown(self, margin, below=None):
        """The box grown by `margin` metres on every side and on top, and by `below` (default: margin) under the floor;
        a negative margin shrinks it."""
        below = margin if below is None else below
        return Box(self.centre_xz, self.yaw, self.sides + 2 * margin, self.floor - below, self.top + margin)

    def face_grid(self, face, offset=0.0, steps=10):
        """(steps**2, 3) points on the plane `offset` metres outside one face ('a1-', 'a1+', 'a2-', 'a2+', 'top' or
        'bottom'), at the centres of a steps x steps grid over that face."""
        cells = (np.arange(steps) + 0.5) / steps
        half1, half2 = self.sides / 2
        a, b = np.meshgrid(cells, cells, indexing='ij')
        a, b = a.ravel(), b.ravel()
        if face in ('a1-', 'a1+'):
            x = np.full_like(a, (half1 + offset) * (1 if face == 'a1+' else -1))
            local = np.stack([x, b * self.height, (a - 0.5) * self.sides[1]], axis=1)
        elif face in ('a2-', 'a2+'):
            z = np.full_like(a, (half2 + offset) * (1 if face == 'a2+' else -1))
            local = np.stack([(a - 0.5) * self.sides[0], b * self.height, z], axis=1)
        elif face in ('top', 'bottom'):
            y = np.full_like(a, self.height + offset if face == 'top' else -offset)
            local = np.stack([(a - 0.5) * self.sides[0], y, (b - 0.5) * self.sides[1]], axis=1)
        else:
            raise ValueError(f'unknown face {face!r}; one of {self.FACES}')
        return self.to_world(local)

    def to_json(self) -> dict:
        return dict(centre_xz=[float(v) for v in self.centre_xz], yaw=self.yaw, yaw_deg=float(np.degrees(self.yaw)),
                    sides=[float(v) for v in self.sides], floor=self.floor, top=self.top, height=self.height)

    @staticmethod
    def from_json(d):
        yaw = d['yaw'] if 'yaw' in d else np.radians(d['yaw_deg'])
        return Box(d['centre_xz'], yaw, d['sides'], d['floor'], d['top'])

    @staticmethod
    def from_points(points, floor=None, trim=(1, 99), top_percentile=99.5, step_deg=0.5):
        """The box of a point cloud as S3 and S5 measure it: min_area_rect of the x-z points (trimmed), from `floor`
        (default: the lowest point) up to the `top_percentile`-th percentile of y."""
        points = np.atleast_2d(np.asarray(points, float))
        yaw, sides, centre = min_area_rect(points[:, [0, 2]], trim=trim, step_deg=step_deg)
        floor = float(points[:, 1].min()) if floor is None else float(floor)
        return Box(centre, yaw, sides, floor, float(np.percentile(points[:, 1], top_percentile)))


def plain(value):
    """`value` with only JSON types left: dicts with string keys, lists, str, int, float (finite), bool, None.
    numpy arrays and scalars become lists and numbers, Paths strings, a record its to_json(), NaN and inf None."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'to_json') and callable(value.to_json):
        return value.to_json()
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [plain(item) for item in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if is_dataclass(value):
        return {item.name: plain(getattr(value, item.name)) for item in fields(value)}
    return str(value)
def _extent(points):
    """Size summary of an (N, 3) array: its count and its axis-aligned bounds."""
    if points is None:
        return None
    points = np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return dict(count=0)
    return dict(count=int(len(points)), min=plain(points.min(0)), max=plain(points.max(0)),
                extent=plain(points.max(0) - points.min(0)))
def _record_json(record, leave_out=(), **extra):
    """The fields of a record as plain JSON, without `leave_out`, with `extra` added."""
    out = {item.name: plain(getattr(record, item.name)) for item in fields(record) if item.name not in leave_out}
    out.update({key: plain(value) for key, value in extra.items()})
    return out
@dataclass(eq=False)
class Floor:
    """S2/S2b (floor.py): the floor height y in the world and where it came from."""
    y: float
    source: str                        # e.g. 'lidar', 'lidar_refined', 'estimated' (floor.py documents its values)
    tilt_deg: float | None = None      # tilt of the fitted floor plane's normal from +y
    warnings: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    def to_json(self):
        return _record_json(self)
@dataclass(eq=False)
class Located:
    """S3 (locate.py): where the cameras' optical axes meet (X) and the LiDAR gaze point (X_g)."""
    X: np.ndarray                      # (3,) IRLS point nearest all optical axes
    X_g: np.ndarray                    # (3,) mean-shift mode of the gaze points (X without depth)
    inliers: list[int]                 # frameIds of the inlier rays
    yaw_span_deg: float
    baseline_m: float
    weak: bool = False                 # LOCATION_WEAK: the cameras did not circle the item
    detail: dict = field(default_factory=dict)

    def to_json(self):
        return _record_json(self)
@dataclass(eq=False)
class Segmented:
    """S5 (segment.py): the item's masks, the voted LiDAR cloud O and the box B1."""
    masks: dict[int, np.ndarray]       # accepted item mask per frameId, bool, sensor orientation, HALF image size
    clutter: dict[int, np.ndarray]     # clutter union per frameId (same size), dilated
    covered: dict[int, float]          # share of the item mask cut by clutter
    cloud: np.ndarray                  # O: voted object points (N <= 20000, world), y > floor + 0.02
    box: Box                           # B1
    closed: dict[str, bool]            # 'a1-', 'a1+', 'a2-', 'a2+', 'top' -> free space seen just past that face
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    def to_json(self):
        shape = next((list(np.shape(mask)) for mask in self.masks.values()), None)
        return _record_json(self, leave_out=('masks', 'clutter', 'cloud'), mask_frames=sorted(self.masks),
                            mask_shape=shape, clutter_frames=sorted(self.clutter), cloud=_extent(self.cloud))
@dataclass(eq=False)
class View:
    """S6 (views.py): one chosen view and its ratings."""
    frame_id: int
    turns: int
    score: float
    inside: float                      # share of B1's 9x9x9 grid in the image and in front
    fill: float
    lidar: float                       # share of the mask with depth
    covered: float
    pixels: int                        # mask pixels at full size
    yaw_deg: float
    distance_m: float
    elevation_deg: float
    sharpness: float
    touches_border: bool = False
    detail: dict = field(default_factory=dict)

    def to_json(self):
        return _record_json(self)
@dataclass(eq=False)
class ForkResult:
    """S10 (refit.load_fork_result): MV-SAM3D's canonical mesh and its posed copies in the world."""
    vertices: np.ndarray               # (N, 3) canonical mesh (result.glb), Y up
    faces: np.ndarray                  # (M, 3) int
    colours: np.ndarray | None = None  # sRGB uint8 (N, 3)
    posed: dict[str, np.ndarray] = field(default_factory=dict)   # pose name -> world vertices, the same order as `vertices`
    output_dir: Path | None = None
    run: dict = field(default_factory=dict)                      # the runs.json row
    detail: dict = field(default_factory=dict)

    def to_json(self):
        return _record_json(self, leave_out=('vertices', 'faces', 'colours', 'posed'), vertices=_extent(self.vertices),
                            faces=int(len(self.faces)), coloured=self.colours is not None,
                            posed={name: _extent(points) for name, points in self.posed.items()})
@dataclass(eq=False)
class Fit:
    """S11 (refit.fit): the metric fit of the canonical mesh in the world, X = R_y(yaw) (diag(scale) u) + t."""
    stood: np.ndarray                  # (3, 3) rotation that stands the canonical mesh up
    flipped: bool                      # upside-down canonical turned about canonical z
    yaw: float
    scale: np.ndarray                  # (3,) per item axis
    t: np.ndarray                      # (3,)
    standing: bool
    vertices: np.ndarray               # final item-frame vertices U diag(scale) (NOT yet centred), float64
    faces: np.ndarray
    colours: np.ndarray | None
    dims: np.ndarray                   # (3,) AABB extents of `vertices`: width X, height Y, depth Z
    parts: dict                        # lidar_median_m, lidar_within_3cm, seen_through_m, box_term_m, cost_m, floor_gap_m
    accepted: bool
    reason: str | None = None
    warnings: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    def to_json(self):
        return _record_json(self, leave_out=('vertices', 'faces', 'colours'), yaw_deg=math.degrees(self.yaw),
                            vertices=_extent(self.vertices), faces=int(len(self.faces)), coloured=self.colours is not None)
@dataclass(eq=False)
class Calibration:
    """S12 (calibrate.py): the scale source, the target dimensions and the error estimate."""
    target_dims: np.ndarray | None     # (3,) the dimensions export must write (typed size in case B), None: keep the fit's
    scale_source: str                  # 'AR_TRACKING' or 'MANUAL_REFERENCE'
    estimated_error_m: float | None
    warnings: list[str] = field(default_factory=list)
    swap_front: int = 0                # 0, +1 or -1 quarter turn about +y before export
    case: str = 'none'                 # 'A', 'B', 'C' with a typed size; calibrate.py documents its values
    detail: dict = field(default_factory=dict)

    def to_json(self):
        return _record_json(self)


COMMANDS = {}


def main():
    """python -m dulleobang_ai.furniture.core COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
