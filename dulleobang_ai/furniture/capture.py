"""Reading a furniture capture (photos, LiDAR depth, ARKit poses), the floor, where the piece stands, the photos that
show it best, and the files SAM 3D reads.
"""
import re
import sys

import numpy as np

from . import core as geometry, capture as capture_io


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
def _plain(value):
    """notes as plain JSON (frameId keys become strings)."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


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
def tilt_deg(normal):
    """Angle of a plane normal from +y, degrees."""
    return float(np.degrees(np.arccos(np.clip(abs(normal[1]) / np.linalg.norm(normal), -1.0, 1.0))))


COMMANDS = {}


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
