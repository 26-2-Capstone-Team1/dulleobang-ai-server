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
from .core import MOVED_MESSAGE, NO_DEPTH_MESSAGE, RECONSTRUCTION_FAILED, SCALE_UNRELIABLE, SEGMENTATION_FAILED, FurnitureError, Segmented, plain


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
