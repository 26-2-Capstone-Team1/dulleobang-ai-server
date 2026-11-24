"""Segmenting the piece in the chosen photos (SAM 3 masks voted with its LiDAR points) and fitting SAM 3D's shape to the
measured piece: per-axis size and pose.
"""
from dataclasses import dataclass, field
from pathlib import Path
import json
import math
import os
import sys
import time

from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree
import numpy as np

from . import capture as capture_io, core as geometry, masks as masks_sam3
from .core import MOVED_MESSAGE, NO_DEPTH_MESSAGE, RECONSTRUCTION_FAILED, SCALE_UNRELIABLE, SEGMENTATION_FAILED, FurnitureError, Segmented, plain, Fit, ForkResult


NEAR_SHARE = 0.04          # nearest candidate within 4 % of the image width (depthbox_test.py used 40 px at 1024)
BOX_MARGIN = 0.10          # LiDAR of the instance in B0 grown by 10 cm ...
BOX_SHARE = 0.5            # ... at least half of it
MIN_POINTS = 30            # fewer LiDAR points than this say nothing (the same rule); B0's outline decides instead
JOIN_SHARE = 0.5           # a candidate with half its area inside the instance is the same piece (another word, a part)
CONSENSUS_R = 0.25         # candidate LiDAR medians within this of each other are one object, with ...
CONSENSUS_Y = 0.5          # ... height differences counted at half (a TV on its stand over a cart is another object)
CONSENSUS_SIGMA = 0.4      # a group's weight: a gaussian on its horizontal distance from the optical-axis point X
CONSENSUS_REACH = 1.5      # candidates farther than this from X are not considered
CONSENSUS_FRAMES = 3       # a group needs candidates from this many frames
CONSENSUS_KEEP = 0.15      # X_g stays when the agreed point lies within this of it (3-D)
CONSENSUS_SAMPLE = 200     # LiDAR points kept per candidate, for a new B0 when the agreed point lies outside B0
CONSENSUS_NEAR = 1.0       # an agreed point farther than this from X (X_g when X is weak: _prior) horizontally is not
CONSENSUS_BLIND = 0.5      # the candidates holding X_g have no LiDAR in more than this share of the frames where one
ON_TOP_RISE = 0.15         # a candidate whose LiDAR starts this much higher than that of the candidates holding X_g ...
ON_TOP = 0.05              # ... and no lower than this under their top stands on the item there (a monitor on a
CLUTTER_SCORE = 0.5        # clutter is cut out only at this score or more
CLUTTER_ON_ITEM = 0.5      # ... unless it covers this share of the instance: then it is the item (ITEM_OVERLAP there)
CLUTTER_GROW = 8           # px the clutter union is grown by at half size of a 1920 px photo (15 px at 1920:
SPECK_SHARE = 0.001        # mask components under 0.1 % of the frame are specks
HOLE_PX = 16               # holes under 16 px at half size of a 1920 px photo are filled (scaled with the area)
REFERENCE_WIDTH = 960      # the half-size mask width those pixel numbers are given for
VOXEL = 0.02               # 2 cm voxels
SUPPORT = 0.5              # kept when inside the mask in >= half of the frames that see it (support 0.5: +3/-2 cm)
ABOVE_FLOOR = 0.02         # points within 2 cm of the floor are floor (depthbox_test.py: floor + 2 cm)
VOTE_MARGIN = 0.3          # only LiDAR within B0 grown by 0.3 m takes part
OCCLUDED = (0.05, 0.02)    # a voxel more than 5 cm + 2 % of z behind the measured depth is hidden there
JUMP_WEIGHT = 0.5          # a frame flagged as a pose jump counts half
FLOOR_BAND = 0.02          # |y - f| under this is floor ...
THROUGH_GROW = 0.03        # ... unless its line of sight crossed the item's box grown by 3 cm (the 'outside the
FOREIGN = 0.05             # farther than 5 cm from every kept voxel: not the item (a neighbour, a wall, a shadow)
REPAIR_SHARE = 0.5         # a component with at least half its LiDAR floor or foreign is dropped
REPAIR_POINTS = 10         # a component with fewer LiDAR points than this has no say and stays
FOUND_SHARE = 0.3          # the instance must be found in 30 % of the frames that see X_g
MIN_CLOUD = 300            # O needs this many points
MIN_ACCEPTED = 3           # fewer accepted frames than this: no views are possible
CLOUD_LIMIT = 20000        # O is subsampled to this many points (seed 0)
SLAB = (0.03, 0.045, 0.06) # a 10 x 10 grid on each of these offsets outside a face: the slab 3-6 cm out
FACE_STEPS = 10
FREE_BEYOND = 0.05         # a slab point is seen free when a frame's depth there lies 5 cm or more beyond it
CLOSED_SHARE = 0.5         # a face is closed when half its slab points were seen free
FACES = ('a1-', 'a1+', 'a2-', 'a2+', 'top')
ROUND_RATIO = 1.03         # footprint area at the points' rectangle's yaw + 45 degrees over its own under this: round
BOX_SUPPORT = 0.7          # B1 is stretched to the kept voxels that this share of the frames seeing them have in the mask.
BOX_POINTS = 3
BOX_FRAMES = 0.1           # ... that this share of the masked frames has in the mask, and BOX_FRAMES_LEAST: a voxel seen
BOX_FRAMES_LEAST = 3       # in 1-4 frames (a cup on top, a wall at a grazing angle, a rug at the image border) has a
BOX_POINTS_LOW = 8         # ... (under SURFACE_ABOVE: the noise and flying pixels between an item's foot and the floor gave
BOX_HITS = 0.05            # a voxel the LiDAR of fewer than this share of the frames with it in the mask put points in was
BOX_AROUND = 0.035         # ... but only beside voxels the LiDAR hit more often: the sure voxels within this of it (its 26
BOX_HITS_AROUND = 0.10     # neighbours, itself left out) got points from this share of their masked frames or more, by
BOX_PART = 5               # ... in connected parts (26-neighbourhood) of this many voxels or more
BOX_VOXELS = 50            # fewer such voxels than this say nothing: B1 stays the points' rectangle
BOX_BEYOND = 0.01          # a side moves only when those voxels reach this far past the points' rectangle ...
BOX_FREE = 2 / 3           # ... and at least this share of its outermost voxels, BOX_TIP deep, has air past them: when fewer
BOX_TIP = 0.01             # do (a wall, a wall 5 cm behind, a neighbour, the noise in front of a face: 0-50 %), they are the
BOX_REACH = 0.15           # ... and it stays where it is when they reach farther than this (the real chair needed 6.2 cm,
PROBE_STEPS = (0.02, 0.04, 0.06, 0.08)   # a voxel 'goes on' in a direction when the LiDAR surface lies within PROBE_NEAR
PROBE_NEAR = 0.02          # of each of these points along it: a wall, a rug, a neighbour, a face goes on for 8 cm, a thin
SURFACE_POINTS = 2         # the LiDAR surface: 2 cm voxels of every clean depth pixel of every frame (not only the masks'),
SURFACE_FRAMES = 2         # with this many points from this many frames, ...
SURFACE_ABOVE = 0.04       # ... this far above the floor or more: the floor's own noise reaches 2-4 cm up (on the real
RAISED = 0.5               # ... or ABOVE_FLOOR or more in a raised column: a 2 cm column whose LiDAR under SURFACE_ABOVE
KEY_OFFSET = 2 ** 20       # voxel keys are shifted by this to stay positive in their 21 bits
MOVED = 0.3                # a frame's median item LiDAR farther than this plus half B1's longer side from the median
MOVED_SHARE = 0.2          # of the per-frame medians, in more than 20 % of the frames: the item moved
THROUGH_SHARE = 0.5        # a frame whose LiDAR passes through at least half of the voxels O occupies saw it elsewhere
EDGE_M = 0.015             # P on the mask eroded by 1.5 cm, so thin parts neither help nor hurt
P_ACCEPT = 0.6             # P: share of the eroded mask's LiDAR on the item (O's voxels); under this, a wrong mask
R_ACCEPT = 0.4             # R: share of O's points that the mask covers; under this, a partial mask or a hidden item
P_LEAST = 10               # P needs this many LiDAR points, R this many of O's points in the photo (else no verdict)
R_LEAST = 30
R_SAMPLE = 4000            # O points projected per frame for R
PARTLY_HIDDEN_R = 0.8      # median R under this: PARTLY_HIDDEN
NEIGHBOUR_M = 0.10         # other detections' LiDAR within 10 cm of B1's footprint ...
NEIGHBOUR_POINTS = 30      # ... at least this many points in a frame ...
NEIGHBOUR_SHARE = 0.3      # ... in 30 % of the instance frames: NEIGHBOUR_CLOSE
THIN_SHARE = 0.3           # median share of the mask with item LiDAR under this: THIN_PARTS
REPAIRED_SHARE = 0.2       # more than 20 % of the frames repaired: MASKS_REPAIRED
REJECTED_SHARE = 0.2
EIGHT = np.ones((3, 3), bool)
def _pixels(points, T, K, shape, near=0.1):
    """(rows, cols, z, inside) of world points in an image of `shape` (h, w) with intrinsics K: the pixel each one
    falls on (pixel j spans j - 0.5 .. j + 0.5), its depth along the optical axis, and whether it is in front by
    `near` metres and inside the image. rows/cols are 0 where `inside` is False."""
    uv, z = geometry.project(points, T, K)
    inside = geometry.in_image(uv, z, shape[1], shape[0], near=near)
    uv = np.where(inside[:, None], uv, 0.0)
    cols = np.clip(np.floor(uv[:, 0] + 0.5).astype(np.int64), 0, shape[1] - 1)
    rows = np.clip(np.floor(uv[:, 1] + 0.5).astype(np.int64), 0, shape[0] - 1)
    return rows, cols, z, inside
def _resample(mask, shape, cover=0.5):
    """A bool mask on another pixel grid (h, w) of the same camera: set where the mask covers at least `cover` of a
    pixel's area (BOX filter, the half-pixel rule of geometry.scaled)."""
    mask = np.asarray(mask, bool)
    if mask.shape == tuple(shape):
        return mask.copy()
    resized = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((int(shape[1]), int(shape[0])), Image.BOX))
    return resized >= int(math.ceil(cover * 255 - 1e-9))
def _grow(mask, radius):
    """A bool mask grown (radius > 0) or shrunk (radius < 0) by a square of |radius| pixels; the image border neither
    grows nor eats into it (edge replication, like cv2's default border)."""
    radius = int(radius)
    if radius == 0:
        return np.asarray(mask, bool).copy()
    size = 2 * abs(radius) + 1
    window = ndimage.maximum_filter1d if radius > 0 else ndimage.minimum_filter1d
    out = window(np.asarray(mask, np.uint8), size, axis=0, mode='nearest')
    return window(out, size, axis=1, mode='nearest').astype(bool)
def _scaled_px(pixels, width, area=False):
    """A pixel size given for REFERENCE_WIDTH-wide masks, at another mask width (lengths scale with the width, areas
    with its square); at least 1."""
    ratio = width / REFERENCE_WIDTH
    return max(1, int(round(pixels * (ratio ** 2 if area else ratio))))
def _tidy(mask, speck, hole):
    """Drop 8-connected components under `speck` pixels and fill holes (4-connected, not touching the border) under
    `hole` pixels. Every component above the speck size stays."""
    labels, count = ndimage.label(mask, structure=EIGHT)
    if count:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= speck
        keep[0] = False
        mask = keep[labels]
    gaps, count = ndimage.label(~mask)
    if count:
        sizes = np.bincount(gaps.ravel())
        border = np.unique(np.concatenate([gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1]]))
        fill = sizes < hole
        fill[0] = False
        fill[border] = False
        mask = mask | fill[gaps]
    return mask
def _min3(z):
    """3 x 3 minimum of the depths that exist (inf where a pixel's whole neighbourhood has none)."""
    return ndimage.minimum_filter(np.where(z > 0, z, np.inf).astype(np.float32), size=3, mode='nearest')
@dataclass(eq=False)
class _Depth:
    """One frame's LiDAR: K of the depth map, z in metres where confidence >= 1 (else 0; depth edges kept, for the
    occlusion and free-space tests), the pixels that give points (confidence >= 1, off depth edges: capture_io's
    rule), and each pixel's world point (NaN without depth)."""
    K: np.ndarray
    z: np.ndarray
    clean: np.ndarray
    world: np.ndarray

    @property
    def shape(self):
        return self.z.shape

    def points(self, mask, cover=0.5, erode=0):
        """World points (N, 3) of the clean depth pixels under a mask of any size (resampled by area, then shrunk by
        `erode` depth pixels)."""
        grid = _resample(mask, self.shape, cover)
        if erode:
            grid = _grow(grid, -erode)
        return self.world[grid & self.clean].astype(float)
def _load_depth(capture, frame):
    read = capture_io.read_depth(capture, frame)
    if read is None:
        return None
    z, confidence = read
    z = np.where(confidence >= 1, z, np.float32(0)).astype(np.float32)
    K = capture_io.depth_K(capture, frame)
    rows, cols = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    local = np.stack([(cols - K[0, 2]) * z / K[0, 0], -(rows - K[1, 2]) * z / K[1, 1], -z], axis=-1)   # OpenGL camera
    world = (local @ frame.T[:3, :3].T + frame.T[:3, 3]).astype(np.float32)
    world[z <= 0] = np.nan
    return _Depth(K=K, z=z, clean=capture_io.off_edges(z), world=world)
@dataclass(eq=False)
class _Candidate:
    mask: np.ndarray
    word: str
    score: float
    kind: str
@dataclass(eq=False)
class _View:
    """What S5 keeps of one frame while it works."""
    frame: object
    shape: tuple                       # (h, w) of the mask grid
    K: np.ndarray                      # intrinsics of the mask grid
    depth: _Depth | None
    sees: bool                         # X_g in the photo (S4's rule: 5 % margin, 0.4-4 m)
    segmented: bool = False            # S4 wrote candidates for it (an empty list counts)
    mask: np.ndarray | None = None     # the item's mask (round 1, then repaired)
    clutter: np.ndarray | None = None  # the dilated clutter union
    covered: float = 0.0
    found: dict = field(default_factory=dict)
    others: list = field(default_factory=list)      # LiDAR points of other item candidates and dropped components
    dropped: list = field(default_factory=list)     # components the repair dropped
    row: dict = field(default_factory=dict)         # report
def _outline(box, view):
    """bool mask-grid image of a box's outline in the photo (convex hull of its projected corners in front)."""
    uv, z = geometry.project(box.corners(), view.frame.T, view.K)
    front = uv[z > 0.1]
    image = Image.new('L', (view.shape[1], view.shape[0]), 0)
    if len(front) >= 3:
        front = np.clip(front, -1e5, 1e5)
        try:
            hull = front[ConvexHull(front).vertices]
        except QhullError:
            hull = front
        ImageDraw.Draw(image).polygon([tuple(point) for point in hull], fill=1)
    return np.asarray(image) > 0
def _in_box(view, mask, box, floor):
    """(share, points, how) for an instance test: the share of the LiDAR under `mask` above the floor that lies inside
    `box`. The floor says nothing about which object a mask is, and a mask that leaks onto it would otherwise fail
    on its leak (the repair removes the leak later); a mask whose LiDAR is all floor is a floor patch (share 0). With
    fewer than MIN_POINTS points of any kind (black, glossy, glass), the share of the mask inside the box's outline."""
    if box is None:
        return 1.0, 0, 'no box'
    if view.depth is not None:
        points = view.depth.points(mask)
        above = points[points[:, 1] > floor + ABOVE_FLOOR]
        if len(above) >= MIN_POINTS:
            return float(box.contains(above).mean()), len(above), 'lidar'
        if len(points) >= MIN_POINTS:
            return 0.0, len(points), 'floor'
    area = int(mask.sum())
    if not area:
        return 0.0, 0, 'outline'
    return float((mask & _outline(box, view)).sum() / area), 0, 'outline'
def _distance(mask, row, col, radius):
    """Pixel distance from (row, col) to the nearest set pixel of `mask` within `radius`, inf when none."""
    reach = int(math.ceil(radius))
    r0, r1 = max(0, row - reach), min(mask.shape[0], row + reach + 1)
    c0, c1 = max(0, col - reach), min(mask.shape[1], col + reach + 1)
    if r0 >= r1 or c0 >= c1:
        return math.inf
    rr, cc = np.nonzero(mask[r0:r1, c0:c1])
    if not len(rr):
        return math.inf
    return float(np.hypot(rr + r0 - row, cc + c0 - col).min())
def _lidar_median(view, mask, floor):
    """The median world point of the clean LiDAR under `mask` eroded by one depth pixel, above the floor, and those
    points; (None, None) with fewer than MIN_POINTS."""
    if view.depth is None or not mask.any():
        return None, None
    points = view.depth.points(mask, erode=1)
    points = points[points[:, 1] > floor + ABOVE_FLOOR]
    return (np.median(points, axis=0), points) if len(points) >= MIN_POINTS else (None, None)
def _scaled(points):
    """x, y * CONSENSUS_Y, z: the space the consensus groups in."""
    return np.asarray(points, float).reshape(-1, 3) * np.array([1.0, CONSENSUS_Y, 1.0])
def _consensus(medians, owners, prior):
    """Where the item is by agreement: the LiDAR medians of every item candidate (one per candidate, owners = the view
    index), grouped within CONSENSUS_R (height counted at CONSENSUS_Y); the group seen in the most frames, weighted by
    a gaussian (CONSENSUS_SIGMA) on its horizontal distance from `prior` (the optical-axis point X), wins, refined by a
    median shift. 'members' are the indices of the medians in the final group. None when fewer than CONSENSUS_FRAMES
    frames agree."""
    medians = np.asarray(medians, float).reshape(-1, 3)
    owners = np.asarray(owners, int).reshape(-1)
    if len(medians) < CONSENSUS_FRAMES:
        return None
    prior = np.asarray(prior, float).reshape(3)
    xz = medians[:, [0, 2]]
    distance = np.hypot(*(xz - prior[[0, 2]]).T)
    keep = distance <= CONSENSUS_REACH
    if keep.sum() < CONSENSUS_FRAMES:
        return None
    index = np.flatnonzero(keep)
    medians, owners, distance = medians[keep], owners[keep], distance[keep]
    space = _scaled(medians)
    tree = cKDTree(space)
    support = np.array([len(set(owners[group].tolist())) for group in tree.query_ball_point(space, CONSENSUS_R)])
    score = support * np.exp(-0.5 * (distance / CONSENSUS_SIGMA) ** 2)
    centre = medians[int(np.argmax(score))]
    for _ in range(20):
        shifted = np.median(medians[tree.query_ball_point(_scaled(centre)[0], CONSENSUS_R)], axis=0)
        if np.abs(shifted - centre).max() < 1e-4:
            break
        centre = shifted
    near = np.asarray(tree.query_ball_point(_scaled(centre)[0], CONSENSUS_R), int)
    frames = len(set(owners[near].tolist()))
    if frames < CONSENSUS_FRAMES:
        return None
    return dict(point=centre, frames=frames, candidates=int(len(near)), considered=int(len(medians)), members=index[near],
                from_prior_m=float(np.hypot(*(centre[[0, 2]] - prior[[0, 2]]))))
def _on_top(heights, holds):
    """bool per candidate (heights: its LiDAR's 1st and 90th height percentiles above the floor; holds: whether its
    mask holds X_g's projection): its LiDAR starts at least ON_TOP_RISE higher than that of the candidates holding X_g
    (the median of their 1st percentiles) and no lower than ON_TOP under their top (the median of their 90th). That is
    something standing on the item at X_g, a monitor on a desk or a TV on a low stand, whose medians agree in every frame
    while a large item's spread over its size. An item LiDAR sees only as a slab (a table whose thin legs it missed)
    is never on top of itself. All False when no candidate with LiDAR holds X_g."""
    heights = np.asarray(heights, float).reshape(-1, 2)
    holds = np.asarray(holds, bool).reshape(-1)
    if not holds.any():
        return np.zeros(len(heights), bool)
    low, top = np.median(heights[holds], axis=0)
    return (heights[:, 0] >= low + ON_TOP_RISE) & (heights[:, 0] >= top - ON_TOP)
def _prior(located, point):
    """The point the consensus weighs distances from: X, where the optical axes meet, unless S3 found it weak."""
    X = getattr(located, 'X', None)
    if X is not None and not getattr(located, 'weak', False) and np.all(np.isfinite(np.asarray(X, float))):
        return np.asarray(X, float).reshape(3)
    return np.asarray(point, float).reshape(3)
def _instance(view, candidates, point, box0, floor, member=None):
    """on one frame: sets view.mask (None when no candidate qualifies), view.clutter,
    view.covered, view.found and the other candidates' LiDAR (view.others). `member`: the frame's candidate in the
    consensus group, taken as the instance without the projection and B0 tests (the item behind another one: the cart
    of stand-in ca022c68 behind a large table, which held the projection in most frames). Frames without a member go through
    the projection and B0 tests; once the consensus moved the item point, B0 is the box of the group's own LiDAR, so a
    frame where SAM 3 missed the cart does not take the large table instead."""
    every_item = items = [c for c in candidates if c.kind == 'item' and c.mask.any()]
    clutter = [c for c in candidates if c.kind != 'item' and c.score >= CLUTTER_SCORE and c.mask.any()]
    grow = _scaled_px(CLUTTER_GROW, view.shape[1])

    def union(parts):
        raw = np.zeros(view.shape, bool)
        for part in parts:
            raw |= part.mask
        return _grow(raw, grow) if raw.any() else raw
    view.clutter = union(clutter)                     # replaced below once the instance is known
    rows, cols, z, inside = _pixels(np.atleast_2d(point), view.frame.T, view.K, view.shape)
    if not items or z[0] <= 0.1:
        view.found = dict(how='no candidate' if not items else 'item behind the camera')
        return
    uv, _ = geometry.project(np.atleast_2d(point), view.frame.T, view.K)
    row, col = int(np.floor(uv[0, 1] + 0.5)), int(np.floor(uv[0, 0] + 0.5))
    grown = box0.grown(BOX_MARGIN) if box0 is not None else None
    holding = [c for c in items if inside[0] and c.mask[rows[0], cols[0]]] if member is None else []
    chosen, tests = None, []
    ranked = []
    if member is not None:
        share, count, how = _in_box(view, member.mask, grown, floor)
        tests.append(dict(word=member.word, score=round(member.score, 3), share=round(share, 3), points=count, how=how,
                          at='consensus group'))
        chosen, at = member, 'consensus group'
    for candidate in holding:
        share, count, how = _in_box(view, candidate.mask, grown, floor)
        tests.append(dict(word=candidate.word, score=round(candidate.score, 3), share=round(share, 3), points=count, how=how, at='holds X_g'))
        if share >= BOX_SHARE:
            ranked.append((-share, -candidate.score, len(ranked), candidate, share, count, how))
    if chosen is not None:
        pass
    elif ranked:
        _, _, _, chosen, share, count, how = min(ranked, key=lambda item: item[:3])
        at = 'holds X_g'
    else:
        radius = NEAR_SHARE * view.shape[1]
        near = sorted(((d, n, c) for n, c in enumerate(items) if c not in holding
                       and (d := _distance(c.mask, row, col, radius)) <= radius), key=lambda item: item[:2])
        for distance, _, candidate in near:
            share, count, how = _in_box(view, candidate.mask, grown, floor)
            tests.append(dict(word=candidate.word, score=round(candidate.score, 3), share=round(share, 3), points=count, how=how,
                              at=f'{distance:.1f} px from X_g'))
            if share >= BOX_SHARE:
                chosen, at = candidate, f'{distance:.1f} px from X_g'
                break
    if chosen is None and view.depth is not None:
        # no mask holds X_g's projection (X_g over a low table, a chair seen between its legs): the candidate whose own
        # LiDAR lies within CONSENSUS_R of X_g horizontally
        near3d = []
        for n, candidate in enumerate(items):
            median, _ = _lidar_median(view, candidate.mask, floor)
            if median is not None and (d := float(np.hypot(median[0] - point[0], median[2] - point[2]))) <= CONSENSUS_R:
                near3d.append((d, n, candidate))
        for distance, _, candidate in sorted(near3d, key=lambda item: item[:2]):
            share, count, how = _in_box(view, candidate.mask, grown, floor)
            tests.append(dict(word=candidate.word, score=round(candidate.score, 3), share=round(share, 3), points=count, how=how,
                              at=f'LiDAR {distance:.2f} m from X_g'))
            if share >= BOX_SHARE:
                chosen, at = candidate, f'LiDAR {distance:.2f} m from X_g'
                break
    if chosen is None:
        view.found = dict(how='no candidate at X_g passed the B0 test' if tests else 'no candidate at X_g', tests=tests)
        return
    # join near-duplicates (the piece under another word, a part SAM 3 returned twice): half their area inside the
    # instance, and what they add passes the same B0 test (a mask of the item and its neighbour adds the neighbour)
    mask, joined = chosen.mask.copy(), []
    for candidate in items:
        if candidate is chosen or (candidate.mask & chosen.mask).sum() < JOIN_SHARE * int(candidate.mask.sum()):
            continue
        extra = candidate.mask & ~mask
        if extra.any() and _in_box(view, extra, grown, floor)[0] < BOX_SHARE:
            continue
        mask |= candidate.mask
        joined.append(candidate)
    for candidate in every_item:                      # NEIGHBOUR_CLOSE: the LiDAR of what else was detected there
        if candidate is chosen or any(candidate is other for other in joined):
            continue
        rest = candidate.mask & ~mask
        if view.depth is not None and rest.any():
            points = view.depth.points(rest)
            points = points[points[:, 1] > floor + ABOVE_FLOOR]
            if len(points):
                view.others.append(points[np.random.default_rng(0).choice(len(points), min(len(points), 2000), replace=False)])
    # clutter is cut out, grown; a clutter detection covering half the instance or more is the item
    # itself under a loose word (a blanket over a sofa called clothes), as segment_furniture_sam3.py takes a loose mask
    # lying on an item for that item (ITEM_OVERLAP): cutting it would leave a fragment
    before = int(mask.sum())
    on_item = [c for c in clutter if (c.mask & mask).sum() >= CLUTTER_ON_ITEM * before]
    view.clutter = union([c for c in clutter if all(c is not other for other in on_item)])
    cut = int((mask & view.clutter).sum())
    mask &= ~view.clutter
    view.covered = cut / max(before, 1)
    mask = _tidy(mask, SPECK_SHARE * view.shape[0] * view.shape[1], _scaled_px(HOLE_PX, view.shape[1], area=True))
    view.found = dict(how=f'{how} {share:.2f} in B0+{BOX_MARGIN:.2f}, {at}', word=chosen.word, score=round(chosen.score, 3),
                      joined=[candidate.word for candidate in joined], clutter_on_item=[c.word for c in on_item], tests=tests)
    view.mask = mask if mask.any() else None
    if view.mask is None:
        view.found['how'] += '; nothing left after the clutter cut'
@dataclass(eq=False)
class _Vote:
    """The LiDAR vote: the points that took part, the voxel of each, the voxel centres with their (weighted) seen,
    inside and clutter-hidden counts, and which voxels were kept."""
    points: np.ndarray
    voxel: np.ndarray
    centres: np.ndarray
    seen: np.ndarray
    inside: np.ndarray
    kept: np.ndarray
    frames: int
    cut: np.ndarray | None = None      # the (weighted) frames whose clutter hid the voxel: not seen there, for O
    lidar: np.ndarray | None = None    # the frames whose LiDAR put points in the voxel (unweighted)

    def __post_init__(self):
        kept = self.centres[self.kept]
        self._tree = cKDTree(kept) if len(kept) else None

    @property
    def cloud(self):
        """The points of the kept voxels (all of them: no largest-component step)."""
        return self.points[self.kept[self.voxel]] if len(self.points) else np.zeros((0, 3))

    def near(self, points, reach=FOREIGN):
        """bool (N,): within `reach` of a kept voxel (centre distance minus half a voxel)."""
        points = np.asarray(points, float).reshape(-1, 3)
        if self._tree is None or not len(points):
            return np.zeros(len(points), bool)
        distance, _ = self._tree.query(points, distance_upper_bound=reach + VOXEL)
        return distance <= reach + VOXEL / 2

    def summary(self):
        return dict(frames=self.frames, points=int(len(self.points)), voxels=int(len(self.centres)), kept_voxels=int(self.kept.sum()),
                    kept_points=int(self.kept[self.voxel].sum()) if len(self.points) else 0)
def _vote(views, box0, floor):
    """depthbox_vote.py's cross-view vote with the occlusion-aware 'seen', over the frames with a mask."""
    region = box0.grown(VOTE_MARGIN) if box0 is not None else None
    voting = [view for view in views if view.mask is not None]
    chunks, owners = [], []
    for number, view in enumerate(voting):
        if view.depth is None:
            continue
        points = view.depth.points(view.mask, erode=1)
        points = points[points[:, 1] > floor + ABOVE_FLOOR]
        if region is not None:
            points = points[region.contains(points)]
        chunks.append(points)
        owners.append(np.full(len(points), number, np.int64))
    points = np.concatenate(chunks) if chunks else np.zeros((0, 3))
    if not len(points):
        return _Vote(points, np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0, bool), len(voting))
    keys = np.floor(points / VOXEL).astype(np.int64)
    low = keys.min(0)
    keys -= low
    if keys.max() >= 2 ** 21:
        raise ValueError(f'the vote spans {keys.max() * VOXEL:.0f} m: B0 or the LiDAR is broken')
    code = (keys[:, 0] << 42) | (keys[:, 1] << 21) | keys[:, 2]
    _, first, voxel = np.unique(code, return_index=True, return_inverse=True)
    voxel = voxel.ravel()
    centres = (keys[first] + low + 0.5) * VOXEL
    seen, inside, cut = np.zeros(len(centres)), np.zeros(len(centres)), np.zeros(len(centres))
    for view in voting:
        weight = JUMP_WEIGHT if view.frame.jump else 1.0
        rows, cols, z, ok = _pixels(centres, view.frame.T, view.K, view.shape)
        if view.depth is not None:
            r_d, c_d, _, in_depth = _pixels(centres, view.frame.T, view.depth.K, view.depth.shape)
            measured = np.where(in_depth, view.depth.z[r_d, c_d], 0.0)
            ok &= ~((measured > 0) & (z > measured + OCCLUDED[0] + OCCLUDED[1] * measured))
        if view.clutter is not None:
            hidden = ok & view.clutter[rows, cols]
            cut += weight * hidden
            ok &= ~hidden
        seen += weight * ok
        inside += weight * (ok & view.mask[rows, cols])
    kept = (seen > 0) & (inside >= SUPPORT * seen)
    pairs = np.unique(voxel.astype(np.int64) * (len(voting) + 1) + np.concatenate(owners))
    lidar = np.bincount(pairs // (len(voting) + 1), minlength=len(centres))
    return _Vote(points, voxel, centres, seen, inside, kept, len(voting), cut, lidar)
def _footprint(points, floor):
    """The item's box from the vote's kept points (geometry.Box.from_points), or None when there are too few to say."""
    points = np.asarray(points, float).reshape(-1, 3)
    return geometry.Box.from_points(points, floor=floor) if len(points) >= REPAIR_POINTS else None
def _crosses(origin, points, box, margin=THROUGH_GROW):
    """bool (N,): the line of sight from `origin` (a camera centre) to each point passes through `box` grown by `margin`
    on its sides and top, above ABOVE_FLOOR (the slab test in the box's frame)."""
    local, start = box.to_local(points), box.to_local(np.asarray(origin, float).reshape(1, 3))[0]
    low = np.array([-box.sides[0] / 2 - margin, ABOVE_FLOOR, -box.sides[1] / 2 - margin])
    high = np.array([box.sides[0] / 2 + margin, box.height + margin, box.sides[1] / 2 + margin])
    step = local - start
    enter, leave = np.zeros(len(local)), np.ones(len(local))
    for axis in range(3):
        d = step[:, axis]
        flat = np.abs(d) < 1e-12
        with np.errstate(divide='ignore', invalid='ignore'):
            a, b = (low[axis] - start[axis]) / d, (high[axis] - start[axis]) / d
        inside = low[axis] <= start[axis] <= high[axis]
        enter = np.maximum(enter, np.where(flat, -np.inf if inside else np.inf, np.minimum(a, b)))
        leave = np.minimum(leave, np.where(flat, np.inf if inside else -np.inf, np.maximum(a, b)))
    return enter <= leave
def _floor_kinds(points, floor, box, origin):
    """(floor, through): the points within FLOOR_BAND of the floor whose line of sight from the camera at `origin`
    missed the item's `box` (a leak onto the floor, a rug, a shadow), and those whose line of sight crossed it (the
    floor seen through a glass top or between legs). the floor label: says only
    |y - f| < 0.02, which drops every mask of a glass-top table, whose LiDAR is mostly the floor seen through the
    glass, up to half a metre beyond the table."""
    band = np.abs(points[:, 1] - floor) < FLOOR_BAND
    through = np.zeros(len(points), bool)
    if box is not None and band.any():
        through[band] = _crosses(origin, points[band], box)
    return band & ~through, through
def _repair(view, vote, floor, footprint=None):
    """on one frame: drop each 8-connected mask component whose LiDAR is at least half floor (not
    seen through the first vote's `footprint` box: _floor_kinds) or farther than FOREIGN from every kept voxel. Sets
    view.mask (None when nothing is left) and view.dropped."""
    if view.mask is None or view.depth is None:
        return
    labels, count = ndimage.label(view.mask, structure=EIGHT)
    keep = np.ones(count + 1, bool)
    keep[0] = False
    for number in range(1, count + 1):
        component = labels == number
        points = view.depth.points(component)
        if len(points) < REPAIR_POINTS:
            continue
        floor_like, under = _floor_kinds(points, floor, footprint, view.frame.centre)
        foreign = ~floor_like & ~under & ~vote.near(points)
        if (floor_like | foreign).mean() >= REPAIR_SHARE:
            keep[number] = False
            view.dropped.append(dict(pixels=int(component.sum()), points=int(len(points)), floor=round(float(floor_like.mean()), 3),
                                     foreign=round(float(foreign.mean()), 3)))
            rest = points[~floor_like & ~under & (points[:, 1] > floor + ABOVE_FLOOR)]
            if len(rest):
                view.others.append(rest)
    if view.dropped:
        mask = keep[labels]
        view.mask = mask if mask.any() else None
def _parts(centres, chosen, least, box=None):
    """`chosen` (bool per voxel centre) without its connected parts (26-neighbourhood on the VOXEL grid) of fewer than
    `least` voxels, and, given `box`, without the parts that have no voxel centre in it grown by a voxel: a part of the
    item outside the points' rectangle hangs on its bulk (the star base under the seat), a blob with a gap all round
    it (a neighbour 6 cm away that the masks bled onto) does not."""
    chosen = np.asarray(chosen, bool)
    if not chosen.any():
        return chosen.copy()
    picked = np.asarray(centres, float)[chosen]
    keys = np.floor(picked / VOXEL).astype(np.int64)
    keys -= keys.min(0)
    grid = np.zeros(tuple((keys.max(0) + 1).tolist()), bool)
    grid[keys[:, 0], keys[:, 1], keys[:, 2]] = True
    labels, count = ndimage.label(grid, structure=np.ones((3, 3, 3), int))
    label = labels[keys[:, 0], keys[:, 1], keys[:, 2]]
    keep = np.bincount(label, minlength=count + 1) >= least
    if box is not None:
        keep &= np.bincount(label, weights=box.contains(picked, margin=VOXEL), minlength=count + 1) > 0
    out = chosen.copy()
    out[np.flatnonzero(chosen)] = keep[label]
    return out
def _surface(views, region, floor):
    """The LiDAR surface round the item, as a cKDTree over the means of the VOXEL cells that hold SURFACE_POINTS or
    more of the clean depth pixels (every pixel, not only the masks') of SURFACE_FRAMES frames or more, in `region`,
    SURFACE_ABOVE or more above the floor; and of the cells of those pixels ABOVE_FLOOR to SURFACE_ABOVE up in a
    raised column (RAISED: the 2 cm column's pixels under SURFACE_ABOVE lie over ABOVE_FLOOR in that share or more),
    kept apart, so that the cells over SURFACE_ABOVE are what they are without them; None when there are none."""
    above, band, under_columns, over_columns = [], [], [], []
    for number, view in enumerate(views):
        if view.depth is None:
            continue
        points = view.depth.world[view.depth.clean].astype(float)
        points = points[np.isfinite(points).all(1)]
        points = points[region.contains(points)]
        if not len(points):
            continue
        keys = np.floor(points / VOXEL).astype(np.int64) + KEY_OFFSET
        column = (keys[:, 0] << 21) | keys[:, 2]
        height = points[:, 1] - floor
        under, over = height <= SURFACE_ABOVE, height > ABOVE_FLOOR
        under_columns.append(column[under])
        over_columns.append(column[under & over])
        for chunks, pick in ((above, ~under), (band, under & over)):
            if pick.any():
                chunks.append(((keys[pick, 0] << 42) | (keys[pick, 1] << 21) | keys[pick, 2], np.full(int(pick.sum()), number),
                               points[pick], column[pick]))
    if band:
        every, total = np.unique(np.concatenate(under_columns), return_counts=True)
        higher, count = np.unique(np.concatenate(over_columns), return_counts=True)
        raised = higher[count >= RAISED * total[np.searchsorted(every, higher)]]
        band = [tuple(part[np.isin(chunk[3], raised)] for part in chunk) for chunk in band]
    means = [_cell_means(chunks, len(views)) for chunks in (above, band)]
    means = np.concatenate([m for m in means if len(m)]) if any(len(m) for m in means) else np.zeros((0, 3))
    return cKDTree(means) if len(means) else None
def _cell_means(chunks, n_views):
    """(M, 3): the means of the VOXEL cells of (code, owner, points, column) chunks, owners numbered under n_views,
    that hold SURFACE_POINTS or more points of SURFACE_FRAMES frames or more."""
    chunks = [chunk for chunk in chunks if len(chunk[0])]
    if not chunks:
        return np.zeros((0, 3))
    code, owner, points = (np.concatenate([chunk[k] for chunk in chunks]) for k in range(3))
    cells, cell, counts = np.unique(code, return_inverse=True, return_counts=True)
    cell = cell.ravel()
    pairs = np.unique(cell * (n_views + 1) + owner)
    frames = np.bincount(pairs // (n_views + 1), minlength=len(cells))
    surface = (counts >= SURFACE_POINTS) & (frames >= SURFACE_FRAMES)
    means = np.stack([np.bincount(cell, weights=points[:, axis], minlength=len(cells)) for axis in range(3)], axis=1) / counts[:, None]
    return means[surface]
def _goes_on(surface, points, direction, floor=None):
    """bool (N,): the LiDAR surface lies within PROBE_NEAR of every point PROBE_STEPS along `direction` from each of
    `points`, i.e. it goes on past them that way for 8 cm; going down, a point under `floor` + SURFACE_ABOVE is on the
    floor (a face goes on into it)."""
    points = np.asarray(points, float).reshape(-1, 3)
    direction = np.asarray(direction, float)
    on = np.full(len(points), surface is not None and len(points) > 0)
    if not on.any():
        return on
    for step in PROBE_STEPS:
        probe = points + step * direction
        distance, _ = surface.query(probe, distance_upper_bound=PROBE_NEAR)
        hit = np.isfinite(distance)
        if floor is not None and direction[1] < -0.5:
            hit |= probe[:, 1] < floor + SURFACE_ABOVE
        on &= hit
    return on
def _seen_through(centres, sure, lidar, inside):
    """bool per voxel: the sure voxels that LiDAR from fewer than BOX_HITS of the frames with them in the mask put
    points in, beside sure voxels (within BOX_AROUND, itself left out) that it hit in BOX_HITS_AROUND of theirs or more
    by median: a sparse voxel at the end of a well-hit part is seen through, a part sparse all through is not."""
    ratio = lidar / np.maximum(inside, 1e-9)
    out = sure & (ratio < BOX_HITS)
    if not out.any():
        return out
    index = np.flatnonzero(sure)
    tree = cKDTree(centres[index])
    for k in np.flatnonzero(out[index]):
        near = [index[j] for j in tree.query_ball_point(centres[index[k]], BOX_AROUND) if j != k]
        if near and np.median(ratio[near]) < BOX_HITS_AROUND:
            out[index[k]] = False
    return out
def _measured_box(vote, trimmed, surface=None):
    """B1 and how it was measured. `trimmed`, the 1-99 % rectangle of O's points (geometry.Box.from_points), gives the
    yaw, which is where the bulk of the item lies, and the least the box covers: a percentile of the points weighs a
    part by how often LiDAR hit it, so a seat seen in every frame outweighs armrests, a star base, splayed legs.
    Each side and the top then move out to the voxels the masks agree on - kept, in the mask in BOX_SUPPORT of the
    frames that see them (frames whose clutter hides them counted as frames without), and in BOX_FRAMES of all the
    masked frames (at least BOX_FRAMES_LEAST), of BOX_POINTS LiDAR points or more, in connected parts of BOX_PART
    voxels or more that reach into the rectangle - each by the mean of its points, which lies on the surface they lie
    on. Only voxels past which the LiDAR `surface` (_surface) does not go on count for a side: not outwards (a wall
    the masks bled onto, a rug, a neighbour), and not in three of the four directions across it (a wall behind a gap,
    the noise in front of a face, the item's own face past a slightly wrong yaw); a thin part's tip has air beyond
    it. A side moves only when those voxels reach BOX_BEYOND past the rectangle and no farther than BOX_REACH, and
    when BOX_FREE of the outermost voxels on that side (BOX_TIP deep) are such: else the few are a surface's ends.
    Under SURFACE_ABOVE, where the probes cannot tell the floor's noise from a part, a voxel needs BOX_POINTS_LOW (else
    it is faint: it neither moves a side nor holds one back). A voxel the rest of the frames saw through (_seen_through)
    does not set how far a side moves: the side moves no farther than the farthest of those voxels that was not, so
    the rule only ever pulls a side in. Without a surface (no depth round the item) nothing can be told apart: the
    rectangle stays."""
    points = np.bincount(vote.voxel, minlength=len(vote.centres))
    cut = vote.cut if vote.cut is not None else np.zeros(len(vote.centres))
    sure = (vote.kept & (vote.inside >= BOX_SUPPORT * (vote.seen + cut)) & (points >= BOX_POINTS)
            & (vote.inside >= max(BOX_FRAMES_LEAST, BOX_FRAMES * vote.frames)))
    sure = _parts(vote.centres, sure, BOX_PART, trimmed)
    lidar = vote.lidar if vote.lidar is not None else np.full(len(vote.centres), np.inf)
    low = (vote.centres[:, 1] < trimmed.floor + SURFACE_ABOVE) & (points < BOX_POINTS_LOW)
    through = _seen_through(vote.centres, sure, lidar, vote.inside)
    detail = dict(points_box=trimmed.to_json(), support=BOX_SUPPORT, voxels=int(sure.sum()), kept_voxels=int(vote.kept.sum()),
                  surface=surface is not None)
    if sure.sum() < BOX_VOXELS:
        return trimmed, dict(detail, stretched=False, why=f'{int(sure.sum())} voxels agreed on ({BOX_VOXELS} needed)')
    if surface is None:
        return trimmed, dict(detail, stretched=False, why='no LiDAR surface round the item to tell a thin part from a wall')
    means = np.stack([np.bincount(vote.voxel, weights=vote.points[:, axis], minlength=len(points)) for axis in range(3)], axis=1)[sure]
    means /= points[sure, None]
    faint, through = low[sure], through[sure]
    local = trimmed.to_local(means)
    half = trimmed.sides / 2
    up = np.array([0.0, 1.0, 0.0])
    # side: (how far past the rectangle, outward normal, the two directions across it)
    sides = {'a1-': (-local[:, 0] - half[0], -trimmed.a1, (trimmed.a2, up)),
             'a1+': (local[:, 0] - half[0], trimmed.a1, (trimmed.a2, up)),
             'a2-': (-local[:, 2] - half[1], -trimmed.a2, (trimmed.a1, up)),
             'a2+': (local[:, 2] - half[1], trimmed.a2, (trimmed.a1, up)),
             'top': (means[:, 1] - trimmed.top, up, (trimmed.a1, trimmed.a2))}
    grown, report = {}, {}
    for name, (past, normal, across) in sides.items():
        beyond = np.flatnonzero(past > 0)
        row = dict(beyond=int(len(beyond)), farthest_m=round(float(past[beyond].max()), 4) if len(beyond) else 0.0)
        if len(beyond):
            at = means[beyond]
            onward = _goes_on(surface, at, normal, trimmed.floor)
            flat = sum(_goes_on(surface, at, sign * t, trimmed.floor).astype(int) for t in across for sign in (1, -1)) >= 3
            judged = ~faint[beyond]                  # a faint voxel neither moves a side nor holds one back
            free = ~onward & ~flat & judged
            farthest = float(past[beyond][free].max()) if free.any() else 0.0
            solid = free & ~through[beyond]          # one the LiDAR saw through does not set how far it moves
            reach = float(past[beyond][solid].max()) if solid.any() else 0.0
            tip = judged & (past[beyond] >= past[beyond][judged].max() - BOX_TIP) if judged.any() else judged
            share = float(free[tip].mean()) if tip.any() else 0.0
            row.update(goes_on=int(onward.sum()), flat=int((flat & ~onward).sum()), faint=int((~judged).sum()),
                       free=int(free.sum()), seen_through=int((free & ~solid).sum()), free_m=round(farthest, 4),
                       reach_m=round(reach, 4), free_share=round(share, 3))
        else:
            farthest = reach = share = 0.0
        if farthest > BOX_REACH:
            row['why'] = f'the masks agree {farthest:.2f} m past the points (over {BOX_REACH} m): not the item'
            reach = 0.0
        elif farthest < BOX_BEYOND:
            reach = 0.0
        elif share < BOX_FREE:
            row['why'] = f'{share:.0%} of the outermost voxels have air past them ({BOX_FREE:.0%} needed): a surface that goes on'
            reach = 0.0
        elif reach < BOX_BEYOND:
            row['why'] = f'the free voxels past {BOX_BEYOND} m were seen through by the LiDAR'
            reach = 0.0
        grown[name] = reach
        report[name] = row
    low = -half - np.array([grown['a1-'], grown['a2-']])
    high = half + np.array([grown['a1+'], grown['a2+']])
    middle = (low + high) / 2
    centre = trimmed.centre_xz + middle[0] * trimmed.a1[[0, 2]] + middle[1] * trimmed.a2[[0, 2]]
    box = geometry.Box(centre, trimmed.yaw, high - low, trimmed.floor, trimmed.top + grown['top'])
    stretched = any(value > 0 for value in grown.values())
    return box, dict(detail, stretched=stretched, grown_m={k: round(v, 4) for k, v in grown.items()}, sides=report)
def _closed(box, views):
    """Per face of B1: the share of its slab points (a 10 x 10 grid on each SLAB offset outside it) that some frame
    saw free, i.e. its depth there lies FREE_BEYOND or more beyond the point (confidence >= 1)."""
    shares = {}
    with_depth = [view for view in views if view.depth is not None]
    for face in FACES:
        points = np.concatenate([box.face_grid(face, offset=offset, steps=FACE_STEPS) for offset in SLAB])
        free = np.zeros(len(points), bool)
        for view in with_depth:
            rows, cols, z, inside = _pixels(points, view.frame.T, view.depth.K, view.depth.shape)
            measured = np.where(inside, view.depth.z[rows, cols], 0.0)
            free |= inside & (measured > 0) & (measured >= z + FREE_BEYOND)
        shares[face] = float(free.mean())
    return shares
def _moved(views, vote, box1, floor):
    """the moved-item rule, two ways (RECONSTRUCTION_FAILED is the caller's):
    - each frame's median item LiDAR (under its eroded mask, above the floor, B0 not applied) against the median of
      those medians: farther than MOVED plus half B1's longer side means the item stood elsewhere in that frame;
    - a frame that sees X_g but whose LiDAR passes through at least THROUGH_SHARE of the voxels O occupies (the
      nearest depth around each voxel lies beyond it by more than 5 cm + 2 % of z) saw the place empty: the item was
      elsewhere, and its mask there failed the B0 test, so it has no median.
    Returns (moved, detail)."""
    medians = {}
    for view in views:
        if view.mask is None or view.depth is None:
            continue
        points = view.depth.points(view.mask, erode=1)
        points = points[points[:, 1] > floor + ABOVE_FLOOR]
        if len(points) >= MIN_POINTS:
            medians[view.frame.frame_id] = np.median(points, axis=0)
    reach = MOVED + float(max(box1.sides)) / 2
    elsewhere, considered = {}, set(medians)
    reference = np.median(np.stack(list(medians.values())), axis=0) if medians else None
    for frame_id, median in medians.items():
        apart = float(np.linalg.norm(median - reference))
        if apart > reach:
            elsewhere[frame_id] = f'median {apart:.2f} m from the median of medians'
    occupied = vote.centres[vote.kept]
    for view in views:
        if not view.sees or view.depth is None or not len(occupied):
            continue
        rows, cols, z, inside = _pixels(occupied, view.frame.T, view.depth.K, view.depth.shape)
        nearest = _min3(view.depth.z)[rows, cols]
        decided = inside & np.isfinite(nearest)
        if decided.sum() < MIN_POINTS:
            continue
        considered.add(view.frame.frame_id)
        through = decided & (nearest > z + OCCLUDED[0] + OCCLUDED[1] * nearest)
        share = float(through.sum() / decided.sum())
        view.row['seen_through'] = round(share, 3)
        if share >= THROUGH_SHARE:
            elsewhere.setdefault(view.frame.frame_id, f'its LiDAR passes through {share:.0%} of the voxels O occupies')
    moved = len(elsewhere) >= 2 and len(elsewhere) > MOVED_SHARE * max(len(considered), 1)
    detail = dict(frames_considered=len(considered), frames_elsewhere=len(elsewhere), reach_m=round(reach, 3),
                  reference=plain(reference), elsewhere={int(key): why for key, why in sorted(elsewhere.items())})
    return moved, detail
def _checks(view, vote, cloud_sample, box1, floor):
    """P, R, the item-LiDAR share of the mask and neighbour points of one frame with a mask (report and acceptance)."""
    T = view.frame.T
    distance = float(geometry.project(box1.centre, T, view.K)[1][0])
    pixels_per_m = view.K[0, 0] / max(distance, 0.1)
    out = dict(distance_m=round(distance, 3))
    edge = max(1, int(round(EDGE_M * pixels_per_m)))
    if view.depth is not None:
        points = view.depth.points(_grow(view.mask, -edge))
        floor_like, under = _floor_kinds(points, floor, box1, T[:3, 3])
        points, floor_like = points[~under], floor_like[~under]          # seen through the item: no verdict on the mask
        if len(points) >= P_LEAST:
            on_item = ~floor_like & vote.near(points)
            out['P'] = float(on_item.mean())
        grid = _resample(view.mask, view.depth.shape)
        cells = int(grid.sum())
        if cells:
            measured = grid & (view.depth.z > 0)
            item = np.zeros(view.depth.shape, bool)
            item[measured] = vote.near(view.depth.world[measured].astype(float))
            out['lidar'] = float(item.sum() / cells)
    rows, cols, z, inside = _pixels(cloud_sample, T, view.K, view.shape)
    if inside.sum() >= R_LEAST:
        covering = _grow(view.mask, edge)
        out['R'] = float(covering[rows[inside], cols[inside]].mean())
    near = 0
    for points in view.others:
        local = box1.to_local(points)
        outside = np.hypot(np.maximum(np.abs(local[:, 0]) - box1.sides[0] / 2, 0), np.maximum(np.abs(local[:, 2]) - box1.sides[1] / 2, 0))
        near += int(((outside <= NEIGHBOUR_M) & ~box1.grown(0.02).contains(points)).sum())
    out['neighbour_points'] = near
    return out
def segment(capture, frames, located, floor, box0, masks_dir, mask_scale=0.5, out=None) -> Segmented:
    """S5 on `frames` (S4's frames, whose candidates are in masks_dir/<frameId>.npz), with the located item
    (located.X_g), the floor (floor.y) and the provisional box B0. Writes out/masks/<frameId:06d>.png (the accepted
    masks, debug) and out/segment.json; out defaults to masks_dir/../segment. Raises FurnitureError:
    SEGMENTATION_FAILED (no instance in most frames, too little LiDAR on the item, fewer than 3 accepted frames),
    RECONSTRUCTION_FAILED (the item moved, errors.MOVED_MESSAGE), SCALE_UNRELIABLE (no frame has LiDAR)."""
    started = time.perf_counter()
    masks_dir = Path(masks_dir)
    out = Path(out) if out is not None else masks_dir.parent / 'segment'
    f = float(floor.y)
    point = located_point = masks_sam3.item_point(located)

    # pass 1: every item candidate's LiDAR median, for the consensus on where the item is, and whether it holds X_g's
    # projection (the candidates on the item the located point is on)
    views, medians, owners, rows_of, samples, heights, holds = [], [], [], [], [], [], []
    held_frames = blind_frames = 0
    rng = np.random.default_rng(0)
    for frame in frames:
        width, height = masks_sam3.mask_size(frame.width, frame.height, mask_scale)
        view = _View(frame=frame, shape=(height, width), K=geometry.scaled(frame.K, (width / frame.width, height / frame.height)),
                     depth=_load_depth(capture, frame), sees=False)
        views.append(view)
        held = masks_sam3.load_candidates(masks_dir, frame.frame_id)
        view.segmented = held is not None
        if held is None or view.depth is None:
            continue
        rows, cols, _, inside = _pixels(np.atleast_2d(point), frame.T, view.K, view.shape)
        holders = holders_seen = 0
        for row, (mask, word, score, kind) in enumerate(zip(*held)):
            if kind != 'item':
                continue
            mask = masks_sam3.shrink(mask, (width, height)) if mask.shape != (height, width) else mask
            holding = bool(inside[0] and mask[rows[0], cols[0]])
            median, points = _lidar_median(view, mask, f)
            holders += holding
            if median is not None:
                holders_seen += holding
                medians.append(median)
                owners.append(len(views) - 1)
                rows_of.append(row)
                samples.append(points[rng.choice(len(points), min(len(points), CONSENSUS_SAMPLE), replace=False)])
                heights.append(np.percentile(points[:, 1] - f, [1, 90]))
                holds.append(holding)
        held_frames += holders > 0
        blind_frames += holders > 0 and not holders_seen
    consensus, consensus_report, member_row = None, None, {}
    blind = dict(frames_holding_X_g=held_frames, without_lidar=blind_frames)
    if held_frames >= CONSENSUS_FRAMES and blind_frames > CONSENSUS_BLIND * held_frames:
        # the item at X_g has no LiDAR: only other objects' candidates have medians, and their agreement would hand
        # the job to one of them; the projection and B0 tests decide, and |O| ends a run LiDAR cannot measure
        consensus_report = dict(used=False, new_box0=False, skipped='the candidates holding X_g have no LiDAR', **blind)
    else:
        on_top = _on_top(heights, holds)
        index = np.flatnonzero(~on_top)
        consensus = _consensus([medians[i] for i in index], [owners[i] for i in index], _prior(located, point))
        if consensus is not None:
            consensus['members'] = index[consensus['members']]
            if consensus['from_prior_m'] > CONSENSUS_NEAR:
                consensus_report = dict(used=False, new_box0=False, point=plain(consensus['point']), frames=consensus['frames'],
                                        from_X_m=round(consensus['from_prior_m'], 4), on_top=int(on_top.sum()),
                                        skipped=f'the agreed point lies more than {CONSENSUS_NEAR} m from X', **blind)
                consensus = None
    if consensus is not None:
        # each frame's member nearest the agreed point (in the grouping space): its instance in pass 2
        centre = _scaled(consensus['point'])[0]
        for i in consensus['members']:
            gap = float(np.linalg.norm(_scaled(medians[i])[0] - centre))
            if owners[i] not in member_row or gap < member_row[owners[i]][0]:
                member_row[owners[i]] = (gap, rows_of[i])
        agreed = consensus['point']
        consensus_report = dict(point=plain(agreed), frames=consensus['frames'], candidates=consensus['candidates'],
                                member_frames=len(member_row),
                                considered=consensus['considered'], from_X_m=round(consensus['from_prior_m'], 4),
                                from_X_g_m=round(float(np.linalg.norm(agreed - point)), 4), used=False, new_box0=False,
                                on_top=int(on_top.sum()), **blind)
        if np.linalg.norm(agreed - point) > CONSENSUS_KEEP:
            # X_g was off the item, so S3's B0 (the LiDAR group round X_g) may be another object or several: the box
            # of the group's own LiDAR replaces it for the instance test and the vote (stand-in ca022c68: B0 1.8 x 2.7 m
            # held the cart, the large table and the wall)
            point = agreed
            consensus_report['used'] = True
            members = np.concatenate([samples[i] for i in consensus['members']])
            box0 = geometry.Box.from_points(members, floor=f)
            consensus_report['new_box0'] = True

    # pass 2: the instance per frame: the consensus member where the frame has one, else the candidate at the item point
    for number, view in enumerate(views):
        frame = view.frame
        width, height = view.shape[1], view.shape[0]
        view.sees = masks_sam3.sees(frame, point)
        held = masks_sam3.load_candidates(masks_dir, frame.frame_id) if view.segmented else None
        candidates, member = [], None
        if held is not None:
            stack, words, scores, kinds = held
            for row, (mask, word, score, kind) in enumerate(zip(stack, words, scores, kinds)):
                mask = masks_sam3.shrink(mask, (width, height)) if mask.shape != (height, width) else mask
                candidates.append(_Candidate(mask=mask, word=word, score=float(score), kind=kind))
                if number in member_row and member_row[number][1] == row:
                    member = candidates[-1]
        view.row = dict(candidates=len(candidates), items=sum(c.kind == 'item' for c in candidates), sees_xg=view.sees,
                        depth=view.depth is not None, jump=bool(frame.jump))
        _instance(view, candidates, point, box0, f, member=member)
    if not views:
        raise FurnitureError(SEGMENTATION_FAILED, 'S5 was given no frames', stage='S5')
    if not any(view.depth is not None for view in views):
        raise FurnitureError(SCALE_UNRELIABLE, f'none of the {len(views)} S5 frames has LiDAR depth', message=NO_DEPTH_MESSAGE, stage='S5')

    # the 30 % rule counts the frames S4 segmented that see X_g (a frame S4 never asked about cannot hold the item)
    seeing = [view for view in views if view.sees and view.segmented]
    found = [view for view in seeing if view.mask is not None]
    instance_frames = [view for view in views if view.mask is not None]
    if not instance_frames:
        raise FurnitureError(SEGMENTATION_FAILED, f'no frame of {len(views)} holds an instance at X_g ({len(seeing)} see it)', stage='S5')

    first = _vote(views, box0, f)
    footprint = _footprint(first.cloud, f)
    for view in views:
        _repair(view, first, f, footprint)
    repaired = [view for view in instance_frames if view.dropped]
    vote = _vote(views, box0, f)
    cloud = vote.cloud
    total = len(cloud)
    if total > CLOUD_LIMIT:
        cloud = cloud[np.sort(np.random.default_rng(0).choice(total, CLOUD_LIMIT, replace=False))]

    # the order: an item found too rarely, or with too little LiDAR, is not identified well enough
    # to say it moved (a mislabelled passer-by in a few frames would look like a moved item)
    if len(found) < FOUND_SHARE * max(len(seeing), 1):
        raise FurnitureError(SEGMENTATION_FAILED, f'the item was found in {len(found)} of the {len(seeing)} frames that see X_g '
                             f'({FOUND_SHARE:.0%} needed)', stage='S5')
    if total < MIN_CLOUD:
        raise FurnitureError(SEGMENTATION_FAILED, f'the LiDAR vote kept {total} points on the item ({MIN_CLOUD} needed): '
                             f'{vote.summary()}', stage='S5')
    trimmed = geometry.Box.from_points(cloud, floor=f)
    reach = BOX_REACH + PROBE_STEPS[-1] + PROBE_NEAR + VOXEL
    box1, box_detail = _measured_box(vote, trimmed, _surface(views, trimmed.grown(reach), f))
    moved, moved_detail = _moved(views, vote, box1, f)
    if moved:
        raise FurnitureError(RECONSTRUCTION_FAILED, f"the item stood elsewhere in {moved_detail['frames_elsewhere']} of "
                             f"{moved_detail['frames_considered']} frames: {moved_detail['elsewhere']}", message=MOVED_MESSAGE, stage='S5')

    shares = _closed(box1, views)
    closed = {face: share >= CLOSED_SHARE for face, share in shares.items()}
    # round footprint: the trimmed footprint area turned 45 degrees from B1's yaw over the trimmed
    # rectangle's (both of the points: B1's own sides may be stretched to thin parts); under ROUND_RATIO the yaw is a
    # convention (YAW_AMBIGUOUS is raised downstream)
    turned = trimmed.yaw + math.pi / 4
    along = np.stack([cloud[:, 0] * math.cos(turned) + cloud[:, 2] * math.sin(turned),
                      -cloud[:, 0] * math.sin(turned) + cloud[:, 2] * math.cos(turned)], axis=1)
    extent = np.percentile(along, 99, axis=0) - np.percentile(along, 1, axis=0)
    ratio_45 = float(extent.prod() / max(float(trimmed.sides.prod()), 1e-9))

    sample = cloud if len(cloud) <= R_SAMPLE else cloud[np.random.default_rng(1).choice(len(cloud), R_SAMPLE, replace=False)]
    accepted, neighbour_frames = [], 0
    for view in views:
        if view.mask is None:
            view.row['accepted'] = False
            view.row['why'] = 'no mask' + (' after the repair' if view.dropped else '')
            continue
        view.row.update(_checks(view, vote, sample, box1, f))
        neighbour_frames += view.row['neighbour_points'] >= NEIGHBOUR_POINTS
        why = []
        if view.row.get('P', 1.0) < P_ACCEPT:
            why.append(f"P {view.row['P']:.2f} < {P_ACCEPT}")
        if view.row.get('R', 1.0) < R_ACCEPT:
            why.append(f"R {view.row['R']:.2f} < {R_ACCEPT}")
        view.row['accepted'] = not why
        if why:
            view.row['why'] = '; '.join(why)
        else:
            accepted.append(view)
    if len(accepted) < MIN_ACCEPTED:
        raise FurnitureError(SEGMENTATION_FAILED, f'{len(accepted)} frames have a mask that agrees with the LiDAR vote '
                             f'({MIN_ACCEPTED} needed) of {len(instance_frames)} with an instance', stage='S5')

    def median(key, rows):
        values = [view.row[key] for view in rows if view.row.get(key) is not None]
        return float(np.median(values)) if values else None
    # PARTLY_HIDDEN and THIN_PARTS describe the capture: over every frame with a mask, accepted or not (hidden frames
    # are the ones whose R falls under R_ACCEPT)
    masked = [view for view in views if view.mask is not None]
    warnings = []
    median_R, median_lidar = median('R', masked), median('lidar', masked)
    if median_R is not None and median_R < PARTLY_HIDDEN_R:
        warnings.append('PARTLY_HIDDEN')
    if neighbour_frames >= NEIGHBOUR_SHARE * len(instance_frames):
        warnings.append('NEIGHBOUR_CLOSE')
    if median_lidar is not None and median_lidar < THIN_SHARE:
        warnings.append('THIN_PARTS')
    if len(repaired) > REPAIRED_SHARE * len(instance_frames):
        warnings.append('MASKS_REPAIRED')
    rejected = len(instance_frames) - len(accepted)
    if rejected > REJECTED_SHARE * len(instance_frames):
        warnings.append('FRAMES_REJECTED')

    for view in views:
        view.row.update(found=view.found, covered=round(view.covered, 4), repaired=view.dropped)
        for key in ('P', 'R', 'lidar'):
            if key in view.row:
                view.row[key] = round(view.row[key], 4)
    words = {}
    for view in accepted:
        words[view.found.get('word')] = words.get(view.found.get('word'), 0) + 1
    stats = dict(frames=len(views), frames_seeing_xg=len(seeing), instance_found=len(found), instance_frames=len(instance_frames),
                 accepted=len(accepted), repaired=len(repaired), rejected=rejected, neighbour_frames=neighbour_frames,
                 vote_round1=first.summary(), vote=vote.summary(), cloud_points=total, closed_share={k: round(v, 3) for k, v in shares.items()},
                 footprint_45_ratio=round(ratio_45, 4), round_footprint=ratio_45 < ROUND_RATIO,
                 median_R=median_R, median_P=median('P', accepted), median_lidar=median_lidar,
                 median_covered=float(np.median([view.covered for view in accepted])), words=words, moved=moved_detail,
                 seconds=round(time.perf_counter() - started, 3), per_frame={view.frame.frame_id: view.row for view in views})
    detail = dict(X_g=plain(point), located_X_g=plain(located_point), consensus=consensus_report, floor=f,
                  box0=box0.to_json() if box0 is not None else None, box1_measure=box_detail, mask_scale=mask_scale,
                  mask_shape=list(accepted[0].shape), masks_dir=str(masks_dir))
    seg = Segmented(masks={view.frame.frame_id: view.mask for view in accepted},
                    clutter={view.frame.frame_id: view.clutter for view in accepted},
                    covered={view.frame.frame_id: float(view.covered) for view in accepted},
                    cloud=cloud, box=box1, closed=closed, stats=stats, warnings=warnings, detail=detail)
    _write(out, seg)
    return seg
def _write(out, seg):
    """out/masks/<frameId:06d>.png (the accepted masks, 0/255, the MASKS_FROM layout) and out/segment.json."""
    folder = out / 'masks'
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob('*.png'):
        stale.unlink()
    for frame_id, mask in seg.masks.items():
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / f'{int(frame_id):06d}.png')
    part = out / 'segment.json.part'
    part.write_text(json.dumps(plain(seg.to_json()), indent=1), encoding='utf-8')
    os.replace(part, out / 'segment.json')


SCENE = 'obj00'                    # the one object fork_io.py writes
POSE_FILES = (('optimized', 'result_merged_scene_optimized.glb'),   # sam3d_world.POSES: after the fork's fit to the points
              ('model', 'result_merged_scene.glb'))                 # what SAM 3D predicted from view 0
MODEL_FACES = 80000                # the room's budget for a generated piece
POSE_RMS = 1e-3                    # the vertex order is the same, so a true pose fits under 1e-3 s
NEAR, SEEN_THROUGH, MARGIN = 0.2, 2.0, 0.03
BOX_WEIGHT = 0.5
IN_FRONT = 0.05                    # Measured.judge: a sample counts in a frame 5 cm or more in front of its camera
SEEN_CONFIDENCE = 2                # V6: the seen-through term reads confidence-2 depth only
POINTS, SAMPLES, DEPTH_FRAMES = 10000, 3000, 24    # at most 10 000 points of O, 3000 samples, 24 frames
LEVELS = dict(rank=(2000, 600, 8), search=(2500, 1000, 12), full=(POINTS, SAMPLES, DEPTH_FRAMES))
YAW_STARTS = 16                    # k * 22.5 degrees
SCALE_RANGE = (0.05, 10.0)         # metres per canonical unit (the canonical's longest side is 1)
STARTS_KEPT = 6
POWELL = dict(xtol=1e-3, ftol=1e-5, maxfev=800)
REACH = 0.5                        # t_x, t_z stay within max(REACH, half B1's diagonal) of B1's centre
LIFT_REACH = 0.5                   # t_y of an item that does not stand stays within this of its start
STANDING = 0.15                    # fit_upright: an item stands when its LiDAR starts under 15 cm above the floor ...
FORK_BOTTOM = 0.05                 # ... or the fork's mesh bottom is within 5 cm of the floor
AS_PREDICTED = 0.01                # the predicted way up must fit this much better
TILT_DEG = 5.0                     # the fork's pose tilted more than this: TILT_CORRECTED
FORK_GAP, FORK_GAP_SHARE = 0.03, 0.05   # the fork's floor gap over max(3 cm, 5 % of H), for the report
FLOATER_AREA = 0.01                # a component under 1 % of the area ...
FLOATER_DISTANCE = 0.05            # ... whose surface stays farther than 5 cm from every point of O ...
FLOATER_TOUCH = 0.01               # ... and from the rest of the mesh farther than 1 cm (a part on it is the item's)
AXIS_TURN = math.radians(10.0)
AXIS_SCALE = 0.15                  # each axis within +-15 % of the uniform scale
AXIS_SHIFT = 0.10
AXIS_GAIN = 0.005                  # kept if the cost drops 5 mm, or a size violation goes away ...
AXIS_MEDIAN = 0.005                # ... and the LiDAR median rises by at most 5 mm (HISTORY.md:224 allowed 1 cm)
PROPORTIONS = 0.05                 # a per-axis factor more than 5 % from the uniform scale: PROPORTIONS_ADJUSTED
WORST_SCORE, SMALLEST, LARGEST, THIN_EXTRA, THIN_SIDE = 0.06, 0.7, 1.45, 0.15, 0.3
CLOSE_MEDIAN, CLOSE_SHARE, CLOSE_FLOOR = 0.01, 0.85, 0.05
WITHIN = 0.03                      # 'within 3 cm' of lidar_within_3cm
TAU, TAU_SHARE = 0.02, 0.03
HIGH, HIGH_SHARE = 0.03, 0.04
TYPED_RANGE = (0.02, 20.0)         # a typed side outside this is ignored (Sam3dPolicy.java:21-25)
AXES = ('a1', 'height', 'a2')      # B1's axes in the order of Box.dims and Box.to_local
STOOD = {(1, 1): np.eye(3),
         (1, -1): np.diag([-1.0, -1.0, 1.0]),
         (0, 1): np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),     # +x up: a quarter turn about z
         (0, -1): np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
         (2, 1): np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),     # +z up: a quarter turn about x
         (2, -1): np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])}
def read_mesh(path, to_world=None):
    """The triangle meshes of one of the fork's GLBs, joined in scene order with their node transforms applied (then
    `to_world`, 4 x 4): vertices (N, 3) float64, faces (M, 3) int64, sRGB colours (N, 3) uint8 or None. Point clouds
    (the merged scene's DA3 points) are left out; when some node or mesh names hold 'sam3d', only those are taken. The values of COLOR_0 are taken as they
    are: the generator writes sRGB there (glb_io.py converts on the way out)."""
    import trimesh
    scene = trimesh.load(str(path), force='scene', process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
            parts.append((str(node), str(key), np.asarray(transform, float), mesh))
    named = [part for part in parts if 'sam3d' in part[0] or 'sam3d' in part[1]]      # as calib_test.py found the real fork's
    parts = named or parts
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), None
    vertices, faces, colours, coloured, offset = [], [], [], False, 0
    for _, _, transform, mesh in parts:
        points = np.asarray(mesh.vertices, float) @ transform[:3, :3].T + transform[:3, 3]
        vertices.append(points)
        faces.append(np.asarray(mesh.faces, np.int64) + offset)
        offset += len(points)
        colour = _vertex_colours(mesh)
        coloured |= colour is not None
        colours.append(colour if colour is not None else np.full((len(points), 3), 128, np.uint8))
    vertices = np.concatenate(vertices)
    if to_world is not None:
        to_world = np.asarray(to_world, float)
        vertices = vertices @ to_world[:3, :3].T + to_world[:3, 3]
    return vertices, np.concatenate(faces), (np.concatenate(colours) if coloured else None)
def _vertex_colours(mesh):
    """A trimesh's colours per vertex (sRGB uint8, N x 3), from vertex or face colours or sampled from its texture."""
    visual = mesh.visual
    try:
        if visual.kind in ('vertex', 'face'):
            return np.asarray(visual.vertex_colors)[:, :3].astype(np.uint8)
        if visual.kind == 'texture':
            return np.asarray(visual.to_color().vertex_colors)[:, :3].astype(np.uint8)
    except Exception:                                    # noqa: BLE001 - a texture trimesh cannot sample: no colours
        return None
    return None
def load_fork_result(work_sam3d: Path) -> ForkResult:
    """S10 steps 1-2: the canonical mesh of result.glb and the fork's posed copies in the world.

    No runs.json, or no row for the object: S9 crashed before it wrote one, which pipeline.py classifies (SPEC section
    6); here that is a plain RuntimeError (INTERNAL_ERROR). No result.glb, or an empty mesh: RECONSTRUCTION_FAILED.
    A posed copy whose vertex count differs from result.glb's is dropped and noted in detail['posed_notes']."""
    work = Path(work_sam3d)
    runs_path = work / 'runs.json'
    if not runs_path.is_file():
        raise RuntimeError(f'{runs_path} is missing: MV-SAM3D wrote no record')
    row = json.loads(runs_path.read_text()).get(SCENE)
    if row is None:
        raise RuntimeError(f'{runs_path} has no row {SCENE!r}')
    output = Path(row['output']) if row.get('output') else None
    if output is not None and not output.is_absolute():
        output = work / output
    canonical = None if output is None else output / 'result.glb'
    if canonical is None or not canonical.is_file():
        raise FurnitureError(RECONSTRUCTION_FAILED, f"MV-SAM3D left no result.glb ({row.get('error', 'no error recorded')}; "
                             f'output {output})', stage='S10')
    views = json.loads((work / 'views.json').read_text())
    world_to_aligned = np.asarray(views['world_to_aligned'], float)
    to_world = np.linalg.inv(world_to_aligned)
    vertices, faces, colours = read_mesh(canonical)
    posed, notes = {}, {}
    for name, file in POSE_FILES:
        path = output / file
        if not path.is_file():
            notes[name] = 'missing'
            continue
        try:
            world, _, _ = read_mesh(path, to_world)
        except Exception as error:                       # noqa: BLE001 - a broken pose file only loses that pose
            notes[name] = f'unreadable: {type(error).__name__}: {error}'
            print(f'S10: {file} {notes[name]}', file=sys.stderr, flush=True)
            continue
        if len(world) != len(vertices):
            notes[name] = f'dropped: {len(world)} vertices against {len(vertices)} in result.glb'
            print(f'S10: {file} {notes[name]}', file=sys.stderr, flush=True)
            continue
        posed[name] = world
        notes[name] = 'read'
    # non-finite vertices go, with the faces that use them and the vertices nothing uses any more
    finite = np.isfinite(vertices).all(1)
    faces = faces[finite[faces].all(1)] if len(faces) else faces
    vertices, faces, colours, index = _compact(vertices, faces, colours)
    posed = {name: world[index] for name, world in posed.items()}
    if len(faces) == 0 or len(vertices) < 4:
        raise FurnitureError(RECONSTRUCTION_FAILED, f'result.glb holds no usable mesh ({len(vertices)} vertices, {len(faces)} '
                             f'faces) in {output}', stage='S10')
    detail = dict(result_glb=str(canonical), world_to_aligned=world_to_aligned.tolist(), posed_notes=notes,
                  non_finite_vertices=int((~finite).sum()), vertices=int(len(vertices)), faces=int(len(faces)),
                  run_error=row.get('error'))
    return ForkResult(vertices=vertices, faces=faces, colours=colours, posed=posed, output_dir=output, run=row, detail=detail)
def _compact(vertices, faces, colours):
    """Faces that use a vertex twice go, then the vertices no face uses; returns the arrays and the kept vertex
    indices (for the posed copies)."""
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    used = np.zeros(len(vertices), bool)
    used[faces.ravel()] = True
    index = np.flatnonzero(used)
    remap = np.full(len(vertices), -1, np.int64)
    remap[index] = np.arange(len(index))
    return (np.asarray(vertices, float)[index], remap[faces], None if colours is None else np.asarray(colours)[index], index)
def fork_poses(fork: ForkResult) -> dict:
    """The fork's poses of the canonical mesh: per posed copy the similarity world = s R v + t of
    geometry.similarity, its RMS residual, and whether it is used (residual under POSE_RMS s). prepare_canonical()
    keeps them in detail['poses'], read before the mesh is decimated."""
    if 'poses' in fork.detail:
        return {name: dict(pose, **{key: np.asarray(pose[key], float) for key in ('rotation', 'translation') if key in pose})
                for name, pose in fork.detail['poses'].items()}
    poses = {}
    for name, world in fork.posed.items():
        world = np.asarray(world, float)
        ok = np.isfinite(world).all(1) & np.isfinite(fork.vertices).all(1)
        if ok.sum() < 4:
            poses[name] = dict(used=False, why='fewer than 4 finite vertices')
            continue
        s, R, t = geometry.similarity(fork.vertices[ok], world[ok])
        rms = float(np.sqrt(((s * fork.vertices[ok] @ R.T + t - world[ok]) ** 2).sum(1).mean()))
        used = bool(np.isfinite(s) and s > 0 and rms <= POSE_RMS * s)
        poses[name] = dict(scale=float(s), rotation=R, translation=t, rms_m=rms, used=used,
                           **({} if used else dict(why=f'RMS {rms:.4g} m over {POSE_RMS} x scale {s:.4g}')))
    return poses
def prepare_canonical(fork: ForkResult, max_faces: int = MODEL_FACES) -> ForkResult:
    """    triangles when it has more (open3d quadric decimation with the vertex colours, then degenerate triangles and
    unreferenced vertices removed). max_faces 0 or None keeps every triangle (MODEL_FACES=0).
    The posed copies of a decimated mesh are the poses applied to its new vertices, so `posed` keeps its meaning."""
    started = time.perf_counter()
    poses = fork_poses(fork)
    vertices, faces, colours, index = _compact(fork.vertices, fork.faces, fork.colours)
    posed = {name: np.asarray(world, float)[index] for name, world in fork.posed.items()}
    before = len(faces)
    decimated = bool(max_faces) and len(faces) > int(max_faces)
    if decimated:
        import open3d as o3d
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces.astype(np.int32)))
        if colours is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.asarray(colours, float) / 255.0, 0, 1))
        thin = mesh.simplify_quadric_decimation(int(max_faces))
        thin.remove_degenerate_triangles()
        thin.remove_unreferenced_vertices()
        vertices, faces = np.asarray(thin.vertices, float), np.asarray(thin.triangles, np.int64)
        colours = (np.clip(np.rint(np.asarray(thin.vertex_colors) * 255), 0, 255).astype(np.uint8)
                   if colours is not None and thin.has_vertex_colors() else None)
        posed = {name: pose['scale'] * vertices @ pose['rotation'].T + pose['translation'] for name, pose in poses.items() if pose.get('used')}
    if len(faces) == 0:
        raise FurnitureError(RECONSTRUCTION_FAILED, f'decimating {before} faces to {max_faces} left no mesh', stage='S10')
    detail = dict(fork.detail, poses={name: plain(pose) for name, pose in poses.items()},
                  decimation=dict(faces_before=int(before), faces_after=int(len(faces)), vertices_after=int(len(vertices)),
                                  budget=int(max_faces) if max_faces else None, decimated=decimated,
                                  seconds=round(time.perf_counter() - started, 3)))
    return ForkResult(vertices=vertices, faces=faces, colours=colours, posed=posed, output_dir=fork.output_dir, run=fork.run, detail=detail)
def typed_size(measured):
    """measuredDimensions as (width, height, depth) in metres, or None; and 'TYPED_SIZE_IGNORED' when one was given but
    text of either, or None / '' / 'null' for none."""
    if measured is None:
        return None, None
    if isinstance(measured, str):
        text = measured.strip()
        if text in ('', 'null', 'None'):
            return None, None
        try:
            measured = json.loads(text)
        except ValueError:
            return None, 'TYPED_SIZE_IGNORED'
        if measured is None:
            return None, None
    try:
        values = [measured[key] for key in ('width', 'height', 'depth')] if isinstance(measured, dict) else list(measured)
        size = np.array(values, float)
    except (KeyError, TypeError, ValueError):
        return None, 'TYPED_SIZE_IGNORED'
    if size.shape != (3,) or not np.isfinite(size).all() or (size < TYPED_RANGE[0]).any() or (size > TYPED_RANGE[1]).any():
        return None, 'TYPED_SIZE_IGNORED'
    return size, None
def up_axis(rotation):
    """stand_up() with y up: the canonical axis (index, sign) that `rotation` (canonical to
    world) points most nearly up or down, i.e. the largest entry in size of its second row."""
    row = np.asarray(rotation, float)[1]
    axis = int(np.abs(row).argmax())
    return axis, (1 if row[axis] >= 0 else -1)
def axis_name(axis):
    return f"canonical {'+' if axis[1] > 0 else '-'}{'xyz'[axis[0]]}"
def limits(side):
    """The extent, as a share of a measured side, that still counts as the item's size. A side
    under 30 cm says little as a ratio: no lower limit, and up to 15 cm more."""
    if side < THIN_SIDE:
        return 0.0, max(LARGEST, 1 + THIN_EXTRA / side)
    return SMALLEST, LARGEST
def bounds(L, closed):
    """the bounds on the extents along B1's axes: lo = L - tau everywhere (the item is at least what
    LiDAR saw), hi = L + max(3 cm, 4 % L) on a closed axis and none on an open one."""
    L = np.asarray(L, float)
    lo = L - np.maximum(TAU, TAU_SHARE * L)
    hi = np.where(closed, L + np.maximum(HIGH, HIGH_SHARE * L), np.inf)
    return lo, hi
def floor_y(floor):
    """The floor height of a Floor record (or a number)."""
    return float(getattr(floor, 'y', floor))
def _surface_samples(vertices, faces, count, seed=0):
    """`count` points spread over a mesh's surface by area (seed `seed`)."""
    corners = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    if not np.isfinite(area).all() or area.sum() <= 0:
        return vertices[rng.choice(len(vertices), count)]
    pick = rng.choice(len(faces), count, p=area / area.sum())
    a, b = rng.random(count), rng.random(count)
    swap = a + b > 1
    a[swap], b[swap] = 1 - a[swap], 1 - b[swap]
    triangle = corners[pick]
    return triangle[:, 0] + a[:, None] * (triangle[:, 1] - triangle[:, 0]) + b[:, None] * (triangle[:, 2] - triangle[:, 0])
def _scene(vertices, faces):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, np.float32)), o3d.core.Tensor(np.ascontiguousarray(faces, np.uint32)))
    return scene
def _tensor(points):
    import open3d as o3d
    return o3d.core.Tensor(np.ascontiguousarray(points, np.float32))
class Model:
    """The stood-up canonical mesh as the cost reads it: an open3d ray-casting scene, SAMPLES area-weighted surface
    samples (seed 0) for the seen-through term, the vertices of its convex hull (a linear map's extents and lowest
    point are its hull's), and the middle of its footprint."""

    def __init__(self, U, faces, colours=None):
        from scipy.spatial import ConvexHull
        self.U, self.faces, self.colours = np.asarray(U, float), np.asarray(faces, np.int64), colours
        self.scene = _scene(self.U, self.faces)
        self.samples = _surface_samples(self.U, self.faces, SAMPLES, seed=0)
        try:
            self.hull = self.U[ConvexHull(self.U).vertices]
        except Exception:                                # noqa: BLE001 - a flat or degenerate mesh: every vertex
            self.hull = self.U
        self.low = float(self.U[:, 1].min())
        self.middle = (self.U.min(0) + self.U.max(0)) / 2
        self.size = np.ptp(self.U, axis=0)
class Scorer:
    """What the capture measured of the item, as the cost reads it: O, at most
    POINTS points in random order (seed 0) so that its first n are a random subset; the confident depth of up to
    DEPTH_FRAMES frames that see B1, spread by yaw; B1 with the closed state of its axes; the floor."""

    def __init__(self, seg, capture, frames, floor):
        self.floor = floor_y(floor)
        cloud = np.asarray(seg.cloud, float).reshape(-1, 3)
        cloud = cloud[np.isfinite(cloud).all(1)]
        if len(cloud) < 30:
            raise FurnitureError(RECONSTRUCTION_FAILED, f'S11 has {len(cloud)} LiDAR points of the item to fit to', stage='S11')
        self.cloud = cloud[np.random.default_rng(0).permutation(len(cloud))[:POINTS]]
        self.box = seg.box
        self.L = np.asarray(seg.box.dims, float)                      # along (a1, height, a2)
        self.closed = closed_axes(seg.closed)
        self.views, self.view_frames = self._depth_views(capture, frames)

    def _depth_views(self, capture, frames):
        """Up to DEPTH_FRAMES frames with depth that see B1's centre, one per yaw bin round the item (the least blurred
        first, frames without a jump flag before those with), stacked for the seen-through term: OpenGL rotation and
        centre, depth K, and the depth with 0 where its confidence is under SEEN_CONFIDENCE or on a depth edge."""
        if capture is None or not frames:
            return None, []
        centre = self.box.centre
        seeing = []
        for frame in frames:
            if frame.depth is None:
                continue
            uv, z = geometry.project(centre[None], frame.T, frame.K)
            if geometry.in_image(uv, z, frame.width, frame.height, near=0.3)[0]:
                seeing.append(frame)
        if not seeing:
            return None, []
        yaw = np.array([geometry.view_yaw_deg(frame.centre, centre) for frame in seeing])
        bins = (np.floor((yaw + 180.0) / (360.0 / DEPTH_FRAMES)).astype(int)) % DEPTH_FRAMES
        queues = {}
        def preference(n):
            return bool(seeing[n].jump), seeing[n].blur_px if seeing[n].blur_px is not None else 0.0, n

        for number in sorted(range(len(seeing)), key=preference):
            queues.setdefault(int(bins[number]), []).append(seeing[number])
        chosen = []
        while len(chosen) < DEPTH_FRAMES and any(queues.values()):
            for key in sorted(queues):
                if queues[key] and len(chosen) < DEPTH_FRAMES:
                    chosen.append(queues[key].pop(0))
        # the first frames of the stack are spread round the item too, for the cheaper passes that read only those
        chosen.sort(key=lambda frame: geometry.view_yaw_deg(frame.centre, centre))
        spread = [chosen[i] for i in _spread_order(len(chosen))]
        rotations, centres, intrinsics, depths, used = [], [], [], [], []
        for frame in spread:
            cleaned = capture_io.clean_depth(capture, frame, min_conf=SEEN_CONFIDENCE, drop_edges=True)
            if cleaned is None:
                continue
            z, _ = cleaned
            if depths and z.shape != depths[0].shape:
                continue
            rotations.append(frame.T[:3, :3])
            centres.append(frame.T[:3, 3])
            intrinsics.append(capture_io.depth_K(capture, frame))
            depths.append(np.asarray(z, np.float32))
            used.append(frame.frame_id)
        if not depths:
            return None, []
        R, a, K, z = np.array(rotations), np.array(centres), np.array(intrinsics), np.array(depths)
        # one matrix product takes world points into every camera: rows R_f^T (X - a_f) = X R_f - a_f R_f
        return dict(rotations=np.concatenate(list(R), axis=1), offsets=np.einsum('fj,fjk->fk', a, R), fx=K[:, 0, 0], fy=K[:, 1, 1],
                    cx=K[:, 0, 2], cy=K[:, 1, 2], depth=z.reshape(-1), shape=z.shape[1:], count=len(z)), used

    # ---- the three terms
    def distances(self, model, A, t, count=None, inverse=None):
        """Distances (n,) from the first `count` points of O to the surface X = A u + t of `model`: the closest point
        on the canonical surface to A^-1 (o - t), measured in the world (exact when A is a scaled rotation)."""
        points = self.cloud if count is None else self.cloud[:count]
        local = (points - t) @ (np.linalg.inv(A) if inverse is None else inverse).T
        closest = model.scene.compute_closest_points(_tensor(local))['points'].numpy().astype(float)
        return np.linalg.norm((closest - local) @ A.T, axis=1)

    def seen_through(self, world, frames=None):
        """Measured.judge's seen-through depth of world surface samples: over the (sample, frame) pairs where a frame's
        confident LiDAR has a value at the sample's pixel, the mean of clip(LiDAR - z - MARGIN, 0, NEAR)."""
        views = self.views
        if views is None:
            return 0.0
        count = views['count'] if frames is None else min(frames, views['count'])
        height, width = views['shape']
        local = (world @ views['rotations'][:, :3 * count]).reshape(len(world), count, 3) - views['offsets'][:count]
        z = -local[..., 2]
        front = z > IN_FRONT
        safe = np.where(front, z, 1.0)
        u = np.rint(views['fx'][:count] * local[..., 0] / safe + views['cx'][:count]).astype(np.int64)
        v = np.rint(views['cy'][:count] - views['fy'][:count] * local[..., 1] / safe).astype(np.int64)
        inside = front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        index = (np.arange(count) * (height * width))[None, :] + v * width + u
        measured = views['depth'][index[inside]]
        valid = measured > 0
        if not valid.any():
            return 0.0
        behind = measured[valid] - z[inside][valid]
        return float(np.clip(behind - MARGIN, 0.0, NEAR).sum() / valid.sum())

    def item_box(self, yaw):
        """B1's sides, closed state and bounds on the item's axes (X, height, Z) for an item turned `yaw`."""
        mapped = box_on_item_axes(self.box, self.closed, yaw)
        lo, hi = bounds(mapped['L'], mapped['closed'])
        return dict(mapped, lo=lo, hi=hi, tau=np.maximum(TAU, TAU_SHARE * mapped['L']))

    def box_term(self, D, item):
        """B, summed over the item's axes (metres; D and `item` from item_box() on those axes): max(0, |D - L| - tau)
        on a closed axis, max(0, L - tau - D) on an open one. B1's sides are an estimate too, the 1-99 % extents of
        noisy LiDAR points, moved out to thin parts only where air lies past them (segment._measured_box): on the
        synthetic chair at 256 x 192 with 0.5 % depth noise 0.7-1.2 cm over the true sides, at 64 x 48, where the side
        faces are mostly depth edges, 1.2 cm under. Within tau of L the LiDAR surface decides the size, so that the
        per-axis step follows a wrong proportion, not B1's spread."""
        L, closed, tau = item['L'], item['closed'], item['tau']
        return float(np.where(closed, np.maximum(0.0, np.abs(D - L) - tau), np.maximum(0.0, L - tau - D)).sum())

    def cost(self, model, A, t, level='full', inverse=None):
        """E at one pose X = A u + t: (cost, parts) on the points, samples and frames of `level` (LEVELS)."""
        count, samples, frames = LEVELS[level]
        distance = self.distances(model, A, t, count, inverse)
        through = self.seen_through(model.samples[:samples] @ A.T + t, frames)
        yaw = _yaw_of(A)
        D = item_extents(model.hull @ A.T, yaw)
        item = self.item_box(yaw)
        box = self.box_term(D, item)
        on = float(np.minimum(distance, NEAR).mean())
        cost = on + SEEN_THROUGH * through + BOX_WEIGHT * box
        return cost, dict(distance=distance, through=through, box=box, D=D, item=item)

    def describe(self, world_vertices, faces, world_samples, yaw):
        """Every number of one final pose, from an exact distance to its posed surface (a ray-casting scene built on
        the world vertices): the parts, the extents D on the item's axes and B1's sides there."""
        scene = _scene(world_vertices, faces)
        distance = scene.compute_distance(_tensor(self.cloud)).numpy().astype(float)
        through = self.seen_through(world_samples)
        D = item_extents(world_vertices, yaw)
        item = self.item_box(yaw)
        box = self.box_term(D, item)
        cost = float(np.minimum(distance, NEAR).mean()) + SEEN_THROUGH * through + BOX_WEIGHT * box
        parts = dict(lidar_median_m=round(float(np.median(distance)), 4), lidar_within_3cm=round(float((distance < WITHIN).mean()), 4),
                     seen_through_m=round(through, 4), box_term_m=round(box, 4), cost_m=round(cost, 4),
                     floor_gap_m=round(float(world_vertices[:, 1].min()) - self.floor, 4))
        return parts, D, cost, item
def closed_axes(closed):
    """S5's closed faces as the closed state of B1's axes (a1, height, a2): a side axis is closed when free space was
    seen past both its faces, the height when it was seen above the top."""
    closed = closed or {}
    return np.array([bool(closed.get('a1-')) and bool(closed.get('a1+')), bool(closed.get('top')),
                     bool(closed.get('a2-')) and bool(closed.get('a2+'))])
def box_on_item_axes(box, closed, yaw):
    """B1's sides and closed states on the axes of an item turned `yaw` (X_world = R_y(yaw) p + t): its X axis lies
    along a1 or a2, whichever is nearer in direction (the direction of R_y(yaw) x in the x-z plane is -yaw, a1's is
    B1's yaw). Returns L and closed as (X, height, Z), which B1 axis X took, and how far the item's axes turn from
    B1's, folded into 0-45 degrees."""
    closed = np.asarray(closed, bool)
    turn = math.degrees(-yaw - box.yaw) % 180.0
    along_a1 = turn < 45.0 or turn >= 135.0
    order = [0, 1, 2] if along_a1 else [2, 1, 0]
    L = np.asarray(box.dims, float)[order]
    return dict(L=L, closed=closed[order], x_along='a1' if along_a1 else 'a2', turn_deg=float(min(turn % 90.0, 90.0 - turn % 90.0)))
def item_extents(points, yaw):
    """Extents along the item's axes (X, height, Z) of points turned with it (rows already A u, or world points:
    a translation does not change an extent): the AABB of the item-frame vertices, V7's one extent definition."""
    return np.ptp(np.asarray(points, float) @ geometry.R_y(yaw), axis=0)
def _spread_order(count):
    """Indices 0..count-1 in an order whose every prefix is spread evenly over them (binary subdivision)."""
    order, seen = [], set()
    steps = 1
    while len(order) < count:
        for k in range(steps):
            index = int(k * count / steps)
            if index not in seen:
                seen.add(index)
                order.append(index)
        steps *= 2
    return order[:count]
def _uniform_pose(x, model, f, standing):
    """X = s R_y(psi) u + t for x = (psi, log s, t_x, t_z[, t_y]): (A, t, A^-1)."""
    psi, s = float(x[0]), float(np.exp(x[1]))
    rotation = geometry.R_y(psi)
    t = np.array([x[2], f - s * model.low if standing else x[4], x[3]], float)
    return s * rotation, t, rotation.T / s
def _axes_pose(x, model, f, standing):
    """X = R_y(psi) diag(s) u + t for x = (psi, log s_x, log s_y, log s_z, t_x, t_z[, t_y]): (A, t, A^-1)."""
    psi, scale = float(x[0]), np.exp(np.asarray(x[1:4], float))
    rotation = geometry.R_y(psi)
    t = np.array([x[4], f - scale[1] * model.low if standing else x[6], x[5]], float)
    return rotation * scale, t, rotation.T / scale[:, None]
def _minimize(function, x0, bound, **options):
    from scipy.optimize import minimize
    lower = np.array([-np.inf if low is None else low for low, _ in bound])
    upper = np.array([np.inf if high is None else high for _, high in bound])
    x0 = np.clip(np.asarray(x0, float), lower, upper)
    return minimize(function, x0, method='Powell', bounds=bound, options=dict(POWELL, **options))
def _yaw_of(M):
    """The turn about +y of a canonical-to-world rotation M: psi = atan2(M[0, 2], M[2, 2])."""
    return float(math.atan2(M[0, 2], M[2, 2]))
def _wrap(angle):
    return float((angle + math.pi) % (2 * math.pi) - math.pi)
def _components(faces, count):
    """Connected component of every vertex (faces sharing a vertex are connected)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rows = faces[:, [0, 1, 2]].ravel()
    cols = faces[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(count, count))
    return connected_components(graph, directed=False)[1]
def floaters(model, A, t, cloud):
    """the mesh components that are not the item at pose X = A u + t: under FLOATER_AREA of
    the area, with every vertex and face centre farther than FLOATER_DISTANCE from every point of O, and not resting
    on the rest of the mesh (none of them within FLOATER_TOUCH of its surface). The largest component always stays,
    and nothing is dropped for being small alone or far alone (a backrest under a jacket is far from O but large; a
    leg is small but touches the seat): the rule is never 'keep the largest component'. The touch test matters when
    LiDAR misses a part: a sofa's 10 cm legs are separate boxes in a generated mesh as often as not, and with the
    depth edge under the sofa's base left out of O (64 x 48 depth: 6 cm) they lie more than 5 cm from O; dropped, the
    sofa hung 9 cm over the floor (NOT_ON_FLOOR) and its height was stretched to B1's. Returns (bool per face to
    keep, notes)."""
    from scipy.spatial import cKDTree
    U, faces = model.U, model.faces
    label = _components(faces, len(U))
    face_label = label[faces[:, 0]]
    corners = U[faces]
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    totals = np.bincount(face_label, weights=area, minlength=label.max() + 1)
    largest = int(totals.argmax())
    tree = cKDTree(cloud)
    keep = np.ones(len(faces), bool)
    notes, kept = [], []
    for component in np.flatnonzero(totals < FLOATER_AREA * totals.sum()):
        if component == largest:
            continue
        rows = face_label == component
        if not rows.any():                              # a vertex no face uses (a mesh fit() got without _compact)
            continue
        points = np.concatenate([U[np.unique(faces[rows])], corners[rows].mean(1)]) @ A.T + t
        nearest = float(tree.query(points, k=1)[0].min())
        if nearest <= FLOATER_DISTANCE:
            continue
        rest = faces[~rows]
        touch = float(_scene(U @ A.T + t, rest).compute_distance(_tensor(points)).numpy().min()) if len(rest) else np.inf
        note = dict(faces=int(rows.sum()), area_share=round(float(totals[component] / totals.sum()), 5),
                    distance_m=round(nearest, 3), to_rest_m=round(touch, 4), centre=plain(np.round(points.mean(0), 3)))
        if touch <= FLOATER_TOUCH:                      # resting on the item: a part LiDAR missed, not a floater
            kept.append(note)
            continue
        keep[rows] = False
        notes.append(note)
    return keep, notes, kept
def _starts(model, scorer, poses, stood, typed, standing):
    """fit_upright's starts: 16 turns plus each fork pose's own; scales
    from B1's height, its footprint, each fork pose and a typed height, clipped to SCALE_RANGE; centred on B1's centre
    and on O's median footprint point. x = (psi, log s, t_x, t_z[, t_y])."""
    L = scorer.L
    yaws = [k * 2 * math.pi / YAW_STARTS for k in range(YAW_STARTS)]
    scales = [L[1] / model.size[1], max(L[0], L[2]) / max(model.size[0], model.size[2])]
    for pose in poses.values():
        if pose.get('used'):
            yaws.append(_yaw_of(pose['rotation'] @ stood.T))
            scales.append(pose['scale'])
    if typed is not None:
        scales.append(typed[1] / model.size[1])
    scales = sorted({round(float(np.clip(value, *SCALE_RANGE)), 2) for value in scales if np.isfinite(value) and value > 0})
    centres = [scorer.box.centre_xz, np.median(scorer.cloud[:, [0, 2]], axis=0)]
    if np.linalg.norm(centres[0] - centres[1]) < 0.01:
        centres = centres[:1]
    starts = []
    for psi in yaws:
        for s in scales:
            offset = s * geometry.R_y(psi) @ np.array([model.middle[0], 0.0, model.middle[2]])
            for centre in centres:
                x = [psi, math.log(s), centre[0] - offset[0], centre[1] - offset[2]]
                if not standing:
                    x.append(scorer.box.floor + L[1] / 2 - s * model.middle[1])
                starts.append(x)
    return starts
def _search(model, scorer, poses, stood, typed, standing, f):
    """fit_upright for one way up: the starts ranked on the cheap pass, Powell from the STARTS_KEPT best on the search
    pass (bounds: any turn, log scale within SCALE_RANGE, t_x and t_z within max(REACH, half B1's
    diagonal) of B1's centre). Returns the best run (x, cost), its bounds and what the search took."""
    reach = max(REACH, float(np.linalg.norm(scorer.box.sides)) / 2)
    centre = scorer.box.centre_xz
    bound = [(None, None), (math.log(SCALE_RANGE[0]), math.log(SCALE_RANGE[1])), (centre[0] - reach, centre[0] + reach),
             (centre[1] - reach, centre[1] + reach)]
    starts = _starts(model, scorer, poses, stood, typed, standing)
    if not standing:
        bound.append((min(x[4] for x in starts) - LIFT_REACH, max(x[4] for x in starts) + LIFT_REACH))
    evaluations = [0]

    def cost(x, level):
        evaluations[0] += 1
        A, t, inverse = _uniform_pose(x, model, f, standing)
        return scorer.cost(model, A, t, level=level, inverse=inverse)[0]

    ranked = sorted(starts, key=lambda x: cost(x, 'rank'))
    results = [_minimize(lambda x: cost(x, 'search'), start, bound) for start in ranked[:STARTS_KEPT]]
    best = min(results, key=lambda result: result.fun)
    return dict(x=np.asarray(best.x, float), cost=float(best.fun), bound=bound, starts=len(starts), evaluations=evaluations[0],
                runs=[dict(cost_m=round(float(result.fun), 4), yaw_deg=round(math.degrees(_wrap(result.x[0])), 2),
                           scale=round(float(np.exp(result.x[1])), 4), evaluations=int(result.nfev)) for result in results])
def _refine(model, scorer, x, bound, standing, f):
    """Powell once more from `x` on the full pass: (x, cost, evaluations)."""
    def cost(y):
        A, t, inverse = _uniform_pose(y, model, f, standing)
        return scorer.cost(model, A, t, level='full', inverse=inverse)[0]

    result = _minimize(cost, x, bound)
    return np.asarray(result.x, float), float(result.fun), int(result.nfev)
def _one_way_up(model, scorer, poses, axis, typed, standing, f):
    """The uniform fit of the canonical mesh stood on `axis` (`model`: that stood mesh): search, floaters dropped at
    the best pose (a standing item's t_y follows its new lowest point), Powell again from there. Returns its record."""
    stood = STOOD[axis]
    first = _search(model, scorer, poses, stood, typed, standing, f)
    A, t, _ = _uniform_pose(first['x'], model, f, standing)
    keep, dropped, attached = floaters(model, A, t, scorer.cloud)
    if dropped:
        U, faces, colours, _ = _compact(model.U, model.faces[keep], model.colours)
        model = Model(U, faces, colours)
    x, cost, count = _refine(model, scorer, first['x'], first['bound'], standing, f)
    return dict(axis=axis, stood=stood, model=model, x=x, cost=cost, first=first, floaters=dropped, attached=attached,
                refine_evaluations=count, bound=first['bound'])
def _guide(base, scorer, poses):
    """The fork pose that fits O best as it stands: it says which way is
    up. `base` is the canonical mesh as it is (not stood up). Returns (name, cost) or None."""
    best = None
    for name, pose in poses.items():
        if pose.get('used'):
            A = pose['scale'] * pose['rotation']
            cost = scorer.cost(base, A, pose['translation'], level='search', inverse=pose['rotation'].T / pose['scale'])[0]
            if best is None or cost < best[1]:
                best = (name, cost)
    return best
def fit(fork: ForkResult, seg, capture, frames, floor, measured=None, category=None, views=None) -> Fit:
    """S11: the canonical mesh (prepare_canonical's) fitted to S5's cloud O, box B1 and the depth of
    `frames`, on the floor `floor` (a Floor or its y). `measured`: the typed size (typed_size()), a scale start
    only; `category`: noted (V12 keeps the canonical +Y up for every category); `views` (S6's): view 0's camera is
    noted for calibrate.py's front turn. Never raises for a poor fit: accepted False and the reason."""
    started = time.perf_counter()
    f = floor_y(floor)
    scorer = Scorer(seg, capture, frames, floor)
    typed, _ = typed_size(measured)
    poses = fork_poses(fork)
    warnings, detail = [], dict(category=category, depth_frames=scorer.view_frames, points=int(len(scorer.cloud)),
                                B1=seg.box.to_json(), closed=dict(zip(AXES, scorer.closed.tolist())))

    # the fork's own poses: their turn, tilt and floor gap, and which fits O best as it stands
    base = Model(fork.vertices, fork.faces, fork.colours)
    guide = _guide(base, scorer, poses)
    fork_rows = {}
    for name, pose in poses.items():
        row = dict(used=pose.get('used', False), **{key: pose[key] for key in ('scale', 'rms_m', 'why') if key in pose})
        if pose.get('used') and name in fork.posed:
            world = np.asarray(fork.posed[name])
            bottom, height = float(world[:, 1].min()), float(np.ptp(world[:, 1]))
            row.update(yaw_deg=round(math.degrees(_yaw_of(pose['rotation'])), 2), floor_gap_m=round(bottom - f, 4),
                       floor_gap=bool(abs(bottom - f) > max(FORK_GAP, FORK_GAP_SHARE * height)),
                       predicted_up=axis_name(up_axis(pose['rotation'])))
        fork_rows[name] = row
    detail['fork_poses'] = fork_rows
    detail['guide'] = guide[0] if guide else None

    # standing (fit_upright): O starts within STANDING of the floor, or the fork put its bottom on it; and
    # an item fitted free in height whose bottom lands within FORK_BOTTOM of the floor:
    # LiDAR often misses thin legs, so a chair's or table's points start at its seat or top
    low = float(np.percentile(scorer.cloud[:, 1], 1)) - f
    fork_bottoms = [float(np.asarray(world)[:, 1].min()) - f for name, world in fork.posed.items() if poses.get(name, {}).get('used')]
    standing = bool(low < STANDING or any(abs(gap) <= FORK_BOTTOM for gap in fork_bottoms))
    detail['standing'] = dict(cloud_low_m=round(low, 4), fork_bottoms_m=[round(gap, 4) for gap in fork_bottoms],
                              decided_by=('cloud' if low < STANDING else 'fork') if standing else None)

    # up (V12): canonical +Y, unless the guide pose points another canonical axis up and that fits AS_PREDICTED better
    own = (1, 1)
    predicted = up_axis(poses[guide[0]]['rotation']) if guide else own
    tried = {own: _one_way_up(base, scorer, poses, own, typed, standing, f)}
    if predicted != own:
        stood = Model(fork.vertices @ STOOD[predicted].T, fork.faces, fork.colours)
        tried[predicted] = _one_way_up(stood, scorer, poses, predicted, typed, standing, f)
    chosen = tried[own]
    if predicted != own and tried[predicted]['cost'] < tried[own]['cost'] - AS_PREDICTED:
        chosen = tried[predicted]
    detail['up'] = dict(own=axis_name(own), predicted=axis_name(predicted), taken=axis_name(chosen['axis']),
                        costs={axis_name(axis): round(row['cost'], 4) for axis, row in tried.items()})
    model, x = chosen['model'], chosen['x']
    if not standing:
        A, t, _ = _uniform_pose(x, model, f, False)
        bottom = float((model.hull @ A.T + t)[:, 1].min()) - f
        detail['standing']['fitted_bottom_m'] = round(bottom, 4)
        if abs(bottom) <= FORK_BOTTOM:
            standing = True
            detail['standing']['decided_by'] = 'fit'
            x, cost, count = _refine(model, scorer, x[:4], chosen['bound'][:4], True, f)
            chosen = dict(chosen, x=x, cost=cost, refine_evaluations=chosen['refine_evaluations'] + count)
    detail['standing']['standing'] = standing
    if not standing:
        warnings.append('NOT_ON_FLOOR')
    if guide:
        up = poses[guide[0]]['rotation'] @ chosen['stood'].T @ geometry.UP
        tilt = math.degrees(math.acos(float(np.clip(up[1] / np.linalg.norm(up), -1, 1))))
        detail['tilt_deg'] = round(tilt, 2)
        if tilt > TILT_DEG:
            warnings.append('TILT_CORRECTED')
    detail['search'] = dict(starts=chosen['first']['starts'], evaluations=chosen['first']['evaluations'], runs=chosen['first']['runs'],
                            refine_evaluations=chosen['refine_evaluations'], floaters=chosen['floaters'],
                            attached=chosen['attached'])

    # the uniform fit, measured exactly
    A0, t0, _ = _uniform_pose(x, model, f, standing)
    psi0, s0 = _wrap(float(x[0])), float(np.exp(x[1]))
    uniform = _describe(scorer, model, A0, t0)

    # per-axis step (fit_axes): psi +-10 degrees, each scale +-15 %, t_x / t_z +-10 cm, from the uniform fit
    y0 = [psi0, math.log(s0), math.log(s0), math.log(s0), t0[0], t0[2]] + ([] if standing else [t0[1]])
    bound = ([(psi0 - AXIS_TURN, psi0 + AXIS_TURN)] + [(math.log(s0 * (1 - AXIS_SCALE)), math.log(s0 * (1 + AXIS_SCALE)))] * 3
             + [(t0[0] - AXIS_SHIFT, t0[0] + AXIS_SHIFT), (t0[2] - AXIS_SHIFT, t0[2] + AXIS_SHIFT)]
             + ([] if standing else [(t0[1] - AXIS_SHIFT, t0[1] + AXIS_SHIFT)]))

    def axes_cost(y):
        A, t, inverse = _axes_pose(y, model, f, standing)
        return scorer.cost(model, A, t, level='search', inverse=inverse)[0]

    result = _minimize(axes_cost, y0, bound)
    A1, t1, _ = _axes_pose(result.x, model, f, standing)
    axes = _describe(scorer, model, A1, t1)
    scale1 = np.exp(np.asarray(result.x[1:4], float))
    gain = uniform['cost'] - axes['cost']
    cleared = violates(uniform) and not violates(axes)
    rise = axes['parts']['lidar_median_m'] - uniform['parts']['lidar_median_m']
    kept = bool((gain >= AXIS_GAIN or cleared) and rise <= AXIS_MEDIAN)
    factors = scale1 / s0
    detail['axes'] = dict(kept=kept, factors=np.round(factors, 4).tolist(), cost_gain_m=round(gain, 4), violation_cleared=cleared,
                          median_rise_m=round(rise, 4), evaluations=int(result.nfev), uniform=uniform['parts'], per_axis=axes['parts'])
    if kept:
        yaw, scale, t, final = _wrap(float(result.x[0])), scale1, t1, axes
        if (np.abs(factors - 1) > PROPORTIONS).any():
            warnings.append('PROPORTIONS_ADJUSTED')
    else:
        yaw, scale, t, final = psi0, np.full(3, s0), t0, uniform
    if (seg.stats or {}).get('round_footprint'):          # S5: a round footprint, the front is a convention
        warnings.append('YAW_AMBIGUOUS')
    if views:
        first = views[0]
        try:
            detail['view0'] = dict(frame_id=int(first.frame_id), centre=plain(capture.by_id(first.frame_id).centre))
        except (KeyError, AttributeError):
            detail['view0'] = dict(frame_id=int(first.frame_id))
    detail['convention'] = dict(up=axis_name(chosen['axis']), front='canonical +Z (after standing up)', width='canonical X extent',
                                depth='canonical Z extent', flipped=chosen['axis'] == (1, -1),
                                placement='X_world = R_y(yaw) vertices + t; vertices = U diag(scale); U = V stood^T')
    record = _record(model, chosen['stood'], chosen['axis'] == (1, -1), yaw, scale, t, standing, final, scorer, warnings, detail)
    record.detail['seconds'] = round(time.perf_counter() - started, 2)
    return record
def _describe(scorer, model, A, t):
    """The exact numbers of the pose X = A u + t (Scorer.describe on the posed mesh)."""
    world = model.U @ A.T + t
    parts, D, cost, item = scorer.describe(world, model.faces, model.samples @ A.T + t, _yaw_of(A))
    return dict(parts=parts, D=D, cost=cost, item=item)
def violates(final):
    """An extent on the item's axes outside the bounds [lo, hi] of B1's side there."""
    D, item = final['D'], final['item']
    return bool(((D < item['lo']) | (D > item['hi'])).any())
def _record(model, stood, flipped, yaw, scale, t, standing, final, scorer, warnings, detail):
    """The Fit record of a final pose, with usable()'s verdict."""
    vertices = model.U * np.asarray(scale, float)
    dims = np.ptp(vertices, axis=0)
    parts, item = final['parts'], final['item']
    accepted, reason = acceptance(parts, dims, item['L'], item['closed'])
    names = ('width', 'height', 'depth')
    detail = dict(detail, B1_on_item_axes=dict(sides=dict(zip(names, np.round(item['L'], 4).tolist())),
                                               closed=dict(zip(names, item['closed'].tolist())), x_along=item['x_along'],
                                               turn_deg=round(item['turn_deg'], 2)))
    return Fit(stood=np.asarray(stood, float), flipped=bool(flipped), yaw=float(yaw), scale=np.asarray(scale, float), t=np.asarray(t, float),
               standing=bool(standing), vertices=vertices, faces=model.faces.copy(),
               colours=None if model.colours is None else np.asarray(model.colours),
               dims=dims, parts=parts, accepted=accepted, reason=reason, warnings=list(dict.fromkeys(warnings)), detail=detail)
def acceptance(parts, D, L, closed):
    """usable() without RoomPlan: on its LiDAR (median at most CLOSE_MEDIAN, CLOSE_SHARE within 3 cm, the
    bottom within CLOSE_FLOOR of the floor), or a cost of at most WORST_SCORE with every extent D on a closed axis
    within limits() of B1's side L there (D, L, closed on the item's axes). Returns (accepted, reason)."""
    import os                                                       # a wall- or ceiling-mounted fixture (air conditioner,
    mounted = os.environ.get('FURNITURE_MOUNTED') == '1'            # ceiling drying rack): its bottom is not on the floor
    close = (parts['lidar_median_m'] <= CLOSE_MEDIAN and parts['lidar_within_3cm'] >= CLOSE_SHARE
             and (mounted or abs(parts['floor_gap_m']) <= CLOSE_FLOOR))
    if close:
        return True, None
    off = []
    for name, extent, side, shut in zip(('width', 'height', 'depth'), D, L, closed):
        if not shut or side <= 0:
            continue
        low, high = limits(side)
        ratio = extent / side
        if ratio < low or ratio > high:
            off.append(f'{name} {ratio:.2f}x the measured {side:.2f} m')
    if parts['cost_m'] <= WORST_SCORE and not off:
        return True, None
    why = [f"LiDAR median {parts['lidar_median_m'] * 100:.1f} cm with {parts['lidar_within_3cm'] * 100:.0f} % within 3 cm"]
    if abs(parts['floor_gap_m']) > CLOSE_FLOOR and os.environ.get('FURNITURE_MOUNTED') != '1':
        why.append(f"bottom {parts['floor_gap_m'] * 100:+.1f} cm from the floor")
    if parts['cost_m'] > WORST_SCORE:
        why.append(f"cost {parts['cost_m'] * 100:.1f} cm over {WORST_SCORE * 100:.0f} cm")
    why += off
    return False, '; '.join(why)


COMMANDS = {}


def main():
    """python -m dulleobang_ai.furniture.fit COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
