"""Stage 8, export: what the app downloads, in the capture's ARKit frame: export/space.json (room geometry, objects,
glass, self-check), room.glb, collision.glb and objects/<objectId>.glb.

    python -m dulleobang_ai.export export_space_hq --capture C
"""
from pathlib import Path
import argparse
import json
import os
import re
import struct
import sys
import time

import cv2
import numpy as np
import trimesh

from .util import compact_geometry, read_corners, read_triangles, write_glb, no_mipmaps, unlit_textures

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


SCENES = Path(ART + '/scenes')
WEB = Path(ART + '/web/pointmesh')
TO_ARKIT = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])       # capture world (Z up) -> ARKit (Y up): (x, y, z) -> (x, z, -y)
FRAME = 'ARKit world, metres, Y up'
VERSION = '1'
OWNERSHIP = 'unknown'                 # the app's field (whose a piece is): nothing in the capture says it
FIXED_KINDS = {'sink', 'toilet', 'bathtub', 'fireplace', 'stairs', 'stove', 'oven', 'dishwasher'}
def is_fixed(category):
    return str(category).lower() in FIXED_KINDS
SCAN_LEAST = (0.10, 0.25)             # metres, share of its RoomPlan box's height: a piece cut from the scan lower than both is a
ROOM_ITEMS = {'air conditioner'}      # what detect_items_sam3.py finds that belongs to the room; the rest it finds (a cardboard box,
PLACED_WITHIN, FLOOR_WITHIN = 0.001, 0.08     # metres: the self-check's bounds for a placed piece and for the floor
UV_WITHIN = 1e-5                               # texture coordinates' largest change: half a step of unsigned short (7.6e-6) and float32's rounding
ATTRIBUTES = {'POSITION', 'COLOR_0', 'TEXCOORD_0'}      # all that glb_io's writers put in a primitive
def yaw_turn(yaw):
    """R_y(yaw): the turn about ARKit's +Y, counter-clockwise seen from above (+X towards -Z)."""
    return np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1.0, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
def heading(rotation):
    """yaw of an ARKit 3x3 whose first column is a piece's width axis (RoomPlan's boxes, walls, windows): the turn about
    Y that takes +X to where that column points, seen from above; R_y(yaw) itself for an upright one."""
    return float(np.arctan2(-rotation[2, 0], rotation[0, 0]))
def pose_yaw(values):
    """yaw of a placed piece from its pose in poses.json - the map from its Gaussians' frame into the capture world,
    `linear` or `scale` times `rotation`, as pointmesh_furnish.furniture() places its mesh with it: the turn about Y that
    takes the piece's own front (+Z of the GLB SAM 3D wrote) to
    where the pose turns it, seen from above. Upright (the fitted, per-axis and copy poses: spin(yaw) @ sizes) that is
    their yaw about the capture's Z exactly, as TO_ARKIT spin(yaw) TO_ARKIT^T = R_y(yaw). A pose that points the front
    nearly up or down (a piece stood up from lying, stand_up) takes its width axis, +X, instead."""
    mapping = np.array(values['linear']) if 'linear' in values else values['scale'] * np.array(values['rotation'])
    front = TO_ARKIT @ mapping @ np.array([0, -1.0, 0])
    if np.hypot(front[0], front[2]) > 0.2 * np.linalg.norm(front):
        return float(np.arctan2(front[0], front[2]))                            # R_y(yaw) (0, 0, 1) = (sin, 0, cos)
    return heading(TO_ARKIT @ mapping)
def xyz(point):
    return dict(zip('xyz', (round(float(value), 6) for value in point)))
def turning(yaw):
    return dict(yaw=round(float(yaw), 8), yawDegrees=round(float(np.degrees(yaw)), 4))
def sizes(values):
    return dict(zip(('width', 'height', 'depth'), (round(float(value), 4) for value in values)))
def read_document(path):
    """JSON and binary chunk of a GLB, the binary as a bytearray to be written into."""
    data = Path(path).read_bytes()
    length = struct.unpack_from('<I', data, 12)[0]
    size = struct.unpack_from('<I', data, 20 + length)[0]
    return json.loads(data[20:20 + length]), bytearray(data[28 + length:28 + length + size])
def write_document(path, document, binary):
    """A GLB of `document` and `binary`, laid out as glb_io's writers lay theirs out (compact JSON padded with spaces):
    a document read by read_document() comes back as the same bytes."""
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    data = bytes(binary) + b'\0' * (-len(binary) % 4)
    total = 12 + 8 + len(text) + 8 + len(data)
    with open(path, 'wb') as stream:
        stream.write(struct.pack('<III', 0x46546C67, 2, total) + struct.pack('<II', len(text), 0x4E4F534A) + text
                     + struct.pack('<II', len(data), 0x004E4942) + data)
def moved_glb(source, target, move):
    """`source` (a GLB of glb_io's writers, write_glb or write_textured_glb) written to `target` with every vertex moved:
    `move` takes a primitive's POSITION (float64, N x 3) and returns where it goes, written as float32 into the same
    bytes, with the accessor's min / max. All else - the colours, texture coordinates, indices, the JPEG, the JSON's
    order - is the source's byte for byte. Those files have no normals and no transform on their node; a file with"""
    document, binary = read_document(source)
    if any(key in node for node in document['nodes'] for key in ('matrix', 'translation', 'rotation', 'scale')):
        raise ValueError(f'{source}: a node with a transform of its own')
    moved = set()
    for primitive in (primitive for mesh in document['meshes'] for primitive in mesh['primitives']):
        if set(primitive['attributes']) - ATTRIBUTES:
            raise ValueError(f"{source}: {', '.join(sorted(set(primitive['attributes']) - ATTRIBUTES))} would not be moved with the vertices")
        index = primitive['attributes']['POSITION']
        if index in moved:
            continue
        moved.add(index)
        accessor = document['accessors'][index]
        view = document['bufferViews'][accessor['bufferView']]
        if accessor['componentType'] != 5126 or accessor['type'] != 'VEC3' or view.get('byteStride', 12) != 12:
            raise ValueError(f'{source}: POSITION is not packed float32 x, y, z')
        start, count = view.get('byteOffset', 0) + accessor.get('byteOffset', 0), accessor['count']
        vertices = np.frombuffer(bytes(binary[start:start + 12 * count]), '<f4').reshape(count, 3).astype(np.float64)
        placed = np.ascontiguousarray(move(vertices), dtype='<f4')
        binary[start:start + 12 * count] = placed.tobytes()
        accessor['min'], accessor['max'] = placed.min(0).tolist(), placed.max(0).tolist()
    write_document(target, document, binary)
def object_glb(source, target, yaw):
    """objects/<objectId>.glb: a placed piece's furniture GLB (capture world) in its own frame - turned into ARKit, turned
    back by its yaw, and moved so that the centre of its bounding box along those axes is the origin (moved_glb). Returns
    that centre in ARKit, rounded as space.json writes it before the vertices are moved by it (position: what the app
    reads puts them back exactly), and the box's size (dimensions)."""
    turn = yaw_turn(yaw)
    local = read_triangles(source).reshape(-1, 3) @ TO_ARKIT.T @ turn              # rows: R_y(yaw)^T v (read_glb knows only write_glb's files, not a scan object's)
    low, high = local.min(0), local.max(0)
    position = np.round(turn @ ((low + high) / 2), 6)
    moved_glb(source, target, lambda vertices: (vertices @ TO_ARKIT.T - position) @ turn)
    return position, high - low
def collision_glb(room, target, faces):
    """collision.glb: room.glb's triangles welded (the textured room is a triangle soup: three corners of its own per
    triangle) and thinned to `faces` by quadric decimation, geometry only (one grey). None, and nothing written, where
    `faces` is 0 or the room has no more triangles than that: room.glb is the collision geometry then."""
    corners = read_triangles(room).reshape(-1, 3)
    vertices, order = np.unique(corners, axis=0, return_inverse=True)
    triangles = order.reshape(-1, 3)
    triangles = triangles[(triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2]) & (triangles[:, 2] != triangles[:, 0])]
    if not faces or len(triangles) <= faces:
        return None
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles))
    mesh = mesh.simplify_quadric_decimation(faces)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    vertices, thinned = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    write_glb(target, vertices, thinned, np.full((len(vertices), 3), 160))
    return dict(triangles=int(len(thinned)), from_triangles=int(len(triangles)))
def points_ply(source, target):
    """points.ply: points.bin of pointmesh.export_points() (float32 x, y, z of every point, then uint8 r, g, b of every
    point) turned into ARKit, as a binary little-endian PLY of x, y, z float and red, green, blue uchar. Returns the
    number of points."""
    data = Path(source).read_bytes()
    if len(data) % 15:
        raise ValueError(f'{source}: {len(data)} bytes are not 15 per point')
    count = len(data) // 15
    rows = np.empty(count, [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    points = np.frombuffer(data, '<f4', 3 * count).reshape(count, 3).astype(np.float64) @ TO_ARKIT.T
    colours = np.frombuffer(data, np.uint8, 3 * count, 12 * count).reshape(count, 3)
    for axis, name in enumerate('xyz'):
        rows[name] = points[:, axis]
    for channel, name in enumerate(('red', 'green', 'blue')):
        rows[name] = colours[:, channel]
    header = (f'ply\nformat binary_little_endian 1.0\nelement vertex {count}\n' + ''.join(f'property float {axis}\n' for axis in 'xyz')
              + ''.join(f'property uchar {name}\n' for name in ('red', 'green', 'blue')) + 'end_header\n')
    with open(target, 'wb') as stream:
        stream.write(header.encode() + rows.tobytes())
    return count
def door_open(entry):
    """Whether a RoomPlan door was open (CapturedRoom stores a door's category as {"door": {"isOpen": ...}})."""
    category = entry.get('category')
    return bool(isinstance(category, dict) and isinstance(category.get('door'), dict) and category['door'].get('isOpen'))
def matrix_of(entry):
    return np.array(entry['transform'], dtype=np.float64).reshape(4, 4).T          # simd: column-major
def surface(entry, kind):
    """One wall, door, window or opening of roomplan.json as roomGeometry lists it: RoomPlan's identifier, transform and
    dimensions, its position and yaw, a wall's ends [x, z] along its width, a door's open, the wall it is in."""
    matrix = matrix_of(entry)
    dimensions = ([float(value) for value in entry['dimensions']] + [0.0, 0.0, 0.0])[:3]
    row = dict(objectId=entry.get('identifier'), position=xyz(matrix[:3, 3]), rotation=turning(heading(matrix[:3, :3])),
               dimensions=sizes(dimensions), transform=entry['transform'])
    if kind == 'walls':
        half = matrix[:3, 0] * dimensions[0] / 2
        row['from'], row['to'] = [[round(float(value), 6) for value in end[[0, 2]]] for end in (matrix[:3, 3] - half, matrix[:3, 3] + half)]
    if kind == 'doors':
        row['open'] = door_open(entry)
    if kind != 'walls' and entry.get('parentIdentifier'):
        row['wallId'] = entry['parentIdentifier']
    return row
def room_geometry(plan, floor_z):
    """roomGeometry from roomplan.json (None: the LiDAR floor alone, nothing else known). floorHeight: the lowest of
    RoomPlan's floors (CapturedRoom.floors, iOS 17), else of its walls' bottoms; ceilingHeight: the highest wall top
    above it (the convention of roomplan_structure.json), ceilingY that top itself."""
    if plan is None:
        return dict(floorHeight=round(floor_z, 4), ceilingHeight=None, ceilingY=None, walls=[], doors=[], windows=[], openings=[],
                    floorFrom='LiDAR (poses.json floor_z): no roomplan.json')
    walls = [(matrix_of(entry)[1, 3], float(entry['dimensions'][1])) for entry in plan.get('walls', [])]
    floors = [matrix_of(entry)[1, 3] for entry in plan.get('floors', [])]
    if floors:
        floor, source = min(floors), 'RoomPlan floors'
    elif walls:
        floor, source = min(y - height / 2 for y, height in walls), "RoomPlan walls' lowest bottom"
    else:
        floor, source = floor_z, 'LiDAR (poses.json floor_z): no RoomPlan floor or wall'
    ceiling = max(y + height / 2 for y, height in walls) if walls else None
    return dict(floorHeight=round(float(floor), 4), ceilingHeight=round(float(ceiling - floor), 4) if ceiling is not None else None,
                ceilingY=round(float(ceiling), 4) if ceiling is not None else None,
                **{kind: [surface(entry, kind) for entry in plan.get(kind, [])] for kind in ('walls', 'doors', 'windows', 'openings')}, floorFrom=source)
def glass_of(plan, rows):
    """glass[] and, per pane left out, why: every RoomPlan window and closed door the room draws as glass. `rows`: report.
    json's glass rows (pointmesh.glass_panes(): one per window, then per door, in roomplan.json's order - checked by
    their kinds), drawn_size_m about drawn_offset_m (the drawn cells' centre along the pane's width and height axes,
    close_panes()) with --whole-panes, else RoomPlan's rectangle where the vote drew anything. No rows (the glass stage
    not run, or rows of another plan): RoomPlan's windows and closed doors as RoomPlan has them."""
    if plan is None:
        return [], {}
    entries = [('window', entry) for entry in plan.get('windows', [])] + [('door', entry) for entry in plan.get('doors', [])]
    left = {}
    if rows and (len(rows) != len(entries) or any(row['kind'] != kind for row, (kind, _) in zip(rows, entries))):
        left['report.json'] = f'{len(rows)} glass rows for {len(entries)} windows and doors: not of this roomplan.json, RoomPlan\'s panes taken'
        rows = []
    glass = []
    for number, (kind, entry) in enumerate(entries):
        name = entry.get('identifier') or f'{kind}_{number}'
        if kind == 'door' and door_open(entry):
            left[name] = 'open door: air, no pane'
            continue
        matrix = matrix_of(entry)
        dimensions = ([float(value) for value in entry['dimensions']] + [0.0, 0.0, 0.0])[:3]
        size, offset, source = dimensions[:2], [0.0, 0.0], 'RoomPlan'
        if rows:
            row = rows[number]
            if not row.get('drawn_points', row.get('glass_points', 0)):
                left[name] = f"{kind} not drawn as glass" + (f" ({row['not_voted']})" if row.get('not_voted') else '')
                continue
            if 'drawn_size_m' in row:
                size, offset, source = row['drawn_size_m'], row['drawn_offset_m'], 'whole pane'
            else:
                source = 'glass vote'
        centre = matrix[:3, :3] @ np.array([offset[0], offset[1], 0.0]) + matrix[:3, 3]
        glass.append(dict(objectId=name, glassKind=kind, position=xyz(centre), rotation=turning(heading(matrix[:3, :3])),
                          dimensions=sizes([size[0], size[1], dimensions[2]]), roomPlanDimensions=sizes(dimensions), source=source))
    return glass, left
def objects_of(instances, rows, pieces, folder, out):
    """objects[]: every RoomPlan piece of transforms.json, a placed one (report.json's furniture rows, `pieces` the
    poses.json pieces by name) written to objects/ with its pose (object_glb), the others kept as measured."""
    placed = {row['name']: row for row in rows}
    objects = []
    for instance in instances:
        name, box = instance['file_identifier'], np.array(instance['obj_pose_world'], dtype=np.float64)
        roomplan = dict(position=xyz(TO_ARKIT @ box[:3, 3]), rotation=turning(heading(TO_ARKIT @ box[:3, :3])), dimensions=sizes(instance['gt_scales']))
        entry = dict(objectId=instance.get('roomplan_id') or name, category=instance['category'])
        row = placed.pop(name, None)
        if row is None:
            entry.update(**roomplan, ownershipType=OWNERSHIP, removable=not is_fixed(instance['category']), separated=False, name=name,
                         source='kept as measured')
        else:
            scan = row['pose'] == 'scan'                     # cut from the scan, in RoomPlan's box and turned as it
            yaw = round(heading(TO_ARKIT @ box[:3, :3]), 8) if scan else round(pose_yaw(pieces[name]['poses'][row['pose']]), 8)
            uri = f"objects/{re.sub(r'[^A-Za-z0-9._-]', '_', entry['objectId'])}.glb"
            position, dimensions = object_glb(folder / row['file'], out / uri, yaw)
            entry.update(position=xyz(position), rotation=turning(yaw), dimensions=sizes(dimensions), ownershipType=OWNERSHIP,
                         removable=not is_fixed(instance['category']), separated=True, meshUri=uri, name=name, source=f"copy of {row['same_model_as']}" if row.get('same_model_as') else 'scan' if scan else 'sam3d', pose=row['pose'])
        entry['roomPlan'] = roomplan
        objects.append(entry)
    for name in placed:
        print(f'  {name}: placed but no RoomPlan piece of transforms.json, left out')
    return objects
def turn_check(plan, instances, openings):
    """The turn on the capture itself: transforms.json's boxes (mesh_pipeline.furniture() built them from
    roomplan_structure.json with ARKIT_TO_WORLD) and openings.json's windows, doors and openings (pointmesh.openings(),
    from roomplan.json) turned back with TO_ARKIT onto roomplan.json's own, the largest distance between centres in
    metres (None: nothing to compare). A box is matched by RoomPlan's identifier, else to the nearest roomplan.json
    object of its category; the openings are in roomplan.json's order. A wrong turn misses by metres."""
    if plan is None:
        return dict(boxes_m=None, openings_m=None)
    found = [(entry.get('identifier'), next(iter(entry['category'])) if isinstance(entry.get('category'), dict) else entry.get('category'),
              matrix_of(entry)[:3, 3]) for entry in plan.get('objects', [])]
    misses, matched = [], 0
    for instance in instances:
        centre = TO_ARKIT @ np.array(instance['obj_pose_world'])[:3, 3]
        same = [where for identifier, _, where in found if identifier and identifier.lower() == str(instance.get('roomplan_id', '')).lower()]
        matched += bool(same)
        same = same or [where for _, category, where in found if category == instance['category']]
        if same:
            misses.append(min(np.linalg.norm(where - centre) for where in same))
    rectangles = [matrix_of(entry)[:3, 3] for kind in ('windows', 'doors', 'openings') for entry in plan.get(kind, [])]
    moved = [np.linalg.norm(TO_ARKIT @ np.array(row['centre']) - where) for row, where in zip(openings, rectangles)] if len(openings) == len(rectangles) else []
    return dict(boxes_m=round(float(max(misses)), 6) if misses else None, boxes_by_identifier=matched,
                openings_m=round(float(max(moved)), 6) if moved else None)
def self_check(space, out, folder, room, floor_z, plan, structure, instances, openings, left, compacted=None):
    """space.json's selfCheck (module docstring), from the files as written and the values as space.json has them.
    `compacted`: compact_geometry's (bytes before, bytes after, primitives without indices, texture coordinates made
    unsigned short) for room.glb, or None (--compact 0)."""
    import trimesh
    pieces = {}
    for entry in space['objects']:
        if 'meshUri' not in entry:
            continue
        local = read_triangles(out / entry['meshUri']).reshape(-1, 3)
        world = local @ yaw_turn(entry['rotation']['yaw']).T + np.array([entry['position'][axis] for axis in 'xyz'])
        miss = float(np.linalg.norm(world @ TO_ARKIT - read_triangles(folder / 'furniture' / f"{entry['name']}.glb").reshape(-1, 3), axis=1).max())
        pieces[entry['name']] = dict(miss_mm=round(miss * 1000, 4), centred_mm=round(float(np.abs(local.max(0) + local.min(0)).max()) * 500, 4),
                                     vertices=int(len(local)), from_roomplan_yaw_degrees=round((entry['rotation']['yawDegrees'] - entry['roomPlan']['rotation']['yawDegrees'] + 180) % 360 - 180, 1),
                                     ok=miss <= PLACED_WITHIN)
    source, turned = read_triangles(room).reshape(-1, 3), read_triangles(out / 'room.glb').reshape(-1, 3)
    loaded = trimesh.load(out / 'room.glb', force='mesh', process=False)
    exact = bool(np.array_equal(turned, source @ TO_ARKIT.T))
    bounds = bool(np.allclose(loaded.bounds, [turned.min(0), turned.max(0)], atol=1e-6))
    uv_source, uv_out = read_corners(room), read_corners(out / 'room.glb')
    alike = len(uv_source) == len(uv_out) and all((before is None and after is None) or (before is not None and after is not None and before.shape == after.shape)
                                                  for before, after in zip(uv_source, uv_out))
    uv_change = max((float(np.abs(before - after).max()) for before, after in zip(uv_source, uv_out) if before is not None and len(before)),
                    default=0.0) if alike else None      # None: the two files' primitives do not pair up
    texcoords = alike and uv_change <= UV_WITHIN
    geometry = space['roomGeometry']
    floor = dict(floorHeight=geometry['floorHeight'], poses_floor_z=round(floor_z, 4), difference_cm=round((geometry['floorHeight'] - floor_z) * 100, 1),
                 room_lowest_y=round(float(turned[:, 1].min()), 4), ok=abs(geometry['floorHeight'] - floor_z) <= FLOOR_WITHIN)
    app = (structure or {}).get('roomGeometry')
    check = dict(objects=pieces,
                 room=dict(file=room.name, triangles=int(len(turned) // 3), bounds=dict(min=xyz(turned.min(0)), max=xyz(turned.max(0))),
                           bounds_capture_world=dict(min=xyz(source.min(0)), max=xyz(source.max(0))), vertices_turned_exactly=exact,
                           trimesh_bounds_match=bounds, texcoord_largest_change=round(uv_change, 9) if alike else None, texcoords_ok=texcoords,
                           compact=dict(bytes_before=compacted[0], bytes=compacted[1], primitives_without_indices=compacted[2],
                                        texcoords_uint16=compacted[3]) if compacted else None,
                           ok=exact and bounds and texcoords),
                 floor=floor, turn=turn_check(plan, instances, openings),
                 roomplan_structure=dict(floor_height_cm=round((geometry['floorHeight'] - app['floorHeight']) * 100, 1),
                                         ceiling_height_cm=round((geometry['ceilingHeight'] - app['ceilingHeight']) * 100, 1) if geometry['ceilingHeight'] is not None else None)
                 if app and app.get('floorHeight') is not None and app.get('ceilingHeight') is not None else None,
                 glass=dict(drawn=len(space['glass']), left_out=left))
    check['ok'] = all(row['ok'] for row in pieces.values()) and check['room']['ok'] and floor['ok']
    return check
def main_export_space():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', required=True)
    parser.add_argument('--out', type=Path, help='folder for space.json and its files (default: web/pointmesh/<capture>/export)')
    parser.add_argument('--depth-source', default='lidar', help='which pointmesh.py result (web/pointmesh/<capture>[_<depth set>])')
    parser.add_argument('--room', default='poisson', choices=('poisson', 'tsdf'), help='which room mesh of pointmesh.py becomes room.glb')
    parser.add_argument('--texture', type=int, default=1, help='1: its photo texture (<room>_tex.glb of pointmesh_texture.py) where there is one; 0: the vertex-coloured mesh')
    parser.add_argument('--points', type=int, default=0, help='1: points.bin turned into points.ply as pointsUri (the app shows that before its block model); 0: pointsUri null')
    parser.add_argument('--collision-faces', type=int, default=50000, help='triangles of collision.glb, the room welded and thinned (0: room.glb is collisionGeometryUri)')
    parser.add_argument('--loose-items', type=int, default=0, help="1: loose things the item finder found (detect_items_sam3.py: a cardboard box, a suitcase, a fan) "
                        "stay in objects[] as SAM 3D made them; 0: left out - the room was cut and filled where they stood, so the listing shows the place "
                        "tidied (ROOM_ITEMS, an air conditioner, stays either way)")
    parser.add_argument('--compact', type=int, default=1, help="1: every GLB's vertex data packed within core glTF 2.0 (glb_io.compact_geometry: the atlas "
                        "pages' triangle soups without indices, texture coordinates within [0, 1] as unsigned short normalised, short indices); 0: as written")
    args = parser.parse_args()
    began = time.time()
    folder = WEB / (args.capture + ('' if args.depth_source == 'lidar' else f'_{args.depth_source}'))
    out = args.out or folder / 'export'
    (out / 'objects').mkdir(parents=True, exist_ok=True)
    for stale in [*(out / 'objects').glob('*.glb'), out / 'collision.glb', out / 'points.ply']:
        stale.unlink(missing_ok=True)
    source = Path(json.loads((SCENES / f'{args.capture}_960_rgbd/scene.json').read_text())['source'])
    plan = json.loads((source / 'roomplan.json').read_text()) if (source / 'roomplan.json').is_file() else None
    structure = json.loads((source / 'roomplan_structure.json').read_text()) if (source / 'roomplan_structure.json').is_file() else None
    meta = json.loads((source / 'meta.json').read_text()) if (source / 'meta.json').is_file() else {}
    transforms = SCENES / f'{args.capture}_mesh/ws_scene/transforms.json'
    instances = json.loads(transforms.read_text())['instances'] if transforms.is_file() else []
    report = json.loads((folder / 'report.json').read_text())
    listed = json.loads((folder / 'furniture.json').read_text()) if (folder / 'furniture.json').is_file() else {}
    if 'furniture' not in report and listed.get('placed'):
        raise SystemExit(f"{folder / 'report.json'} has no furniture rows: pointmesh_furnish.py has not finished (run_pointmesh.sh)")
    work = Path(listed['sam3d']) if listed.get('sam3d') else SCENES / f'{args.capture}_mesh/sam3d'
    fitted = json.loads((work / 'poses.json').read_text())
    pieces = {piece['name']: piece for piece in fitted['pieces'].values()}

    room = folder / f'{args.room}_tex.glb'
    if not (args.texture and room.is_file()):
        room = folder / f'{args.room}.glb'
    moved_glb(room, out / 'room.glb', lambda vertices: vertices @ TO_ARKIT.T)
    thinned = collision_glb(out / 'room.glb', out / 'collision.glb', args.collision_faces)
    points = points_ply(folder / 'points.bin', out / 'points.ply') if args.points else None
    objects = objects_of(instances, report.get('furniture', []), pieces, folder, out)
    found = SCENES / f'{args.capture}_mesh/items.json'
    words = {entry['objectId']: entry['item'] for entry in json.loads(found.read_text())['items']} if found.is_file() else {}
    loose = [] if args.loose_items else [entry for entry in objects if entry['category'] == 'item' and words.get(entry['objectId']) not in ROOM_ITEMS]
    for entry in loose:
        if entry.get('meshUri'):
            (out / entry['meshUri']).unlink(missing_ok=True)
        print(f"  {entry['name']}: a {words.get(entry['objectId'], 'loose thing')} the item finder found, left out of objects[] (--loose-items 1 keeps it)")
    objects = [entry for entry in objects if entry not in loose]
    scraps = [entry for entry in objects if entry.get('source') == 'scan'
              and entry['dimensions']['height'] < max(SCAN_LEAST[0], SCAN_LEAST[1] * entry['roomPlan']['dimensions']['height'])]
    for entry in scraps:
        if entry.get('meshUri'):
            (out / entry['meshUri']).unlink(missing_ok=True)
        print(f"  {entry['name']}: cut from the scan {entry['dimensions']['height'] * 100:.1f} cm high in a {entry['roomPlan']['dimensions']['height']:.2f} m box, "
              f"a scrap and not the piece: left out of objects[]")
    objects = [entry for entry in objects if entry not in scraps]
    compacted = {path.relative_to(out).as_posix(): compact_geometry(path) for path in sorted(out.rglob('*.glb'))} if args.compact else {}
    glass, left = glass_of(plan, report.get('glass', []))
    space = {'version': VERSION, 'capture': args.capture, 'captureId': meta.get('captureId'), 'frame': FRAME, 'captureCoordinate': meta.get('coordinate'),
             'units': dict(length='metre', yaw='radians about +Y, counter-clockwise seen from above: world = R_y(yaw) local + position, '
                                               'R_y = [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]; yawDegrees the same in degrees'),
             '3dgsUri': None, 'pointsUri': 'points.ply' if points else None, 'collisionGeometryUri': 'collision.glb' if thinned else 'room.glb',
             'meshRoom': dict(uri='room.glb', frame=FRAME, source=room.name, textured=room.stem.endswith('_tex'),
                              collision=dict(uri='collision.glb', **thinned) if thinned else dict(uri='room.glb', reason='the room itself'),
                              **(dict(points=points) if points else {})),
             'roomGeometry': room_geometry(plan, float(fitted['floor_z'])), 'objects': objects, 'glass': glass, 'built': int(time.time())}
    space = json.loads(json.dumps(space))                  # the values as the app reads them, for the self-check
    openings = json.loads((folder / 'openings.json').read_text())['openings'] if (folder / 'openings.json').is_file() else []
    space['selfCheck'] = self_check(space, out, folder, room, float(fitted['floor_z']), plan, structure, instances, openings, left, compacted.get('room.glb'))
    space['selfCheck']['loose_items_left_out'] = [dict(name=entry['name'], objectId=entry['objectId'], item=words.get(entry['objectId'])) for entry in loose]
    space['selfCheck']['scan_scraps_left_out'] = [dict(name=entry['name'], objectId=entry['objectId'], height_m=entry['dimensions']['height']) for entry in scraps]
    (out / 'space.json').write_text(json.dumps(space, indent=1, ensure_ascii=False))
    from .util import no_mipmaps, unlit_textures
    unlit = 0
    for path in out.rglob('*.glb'):
        no_mipmaps(path)                 # the atlases' squares must not bleed into each other in the app either
        unlit += unlit_textures(path)    # the photos hold the light: trimesh dropped KHR_materials_unlit

    check = space['selfCheck']
    for entry in objects:
        row = check['objects'].get(entry['name'])
        print(f"  {entry['name']:<14} {entry['source']:<16} " + (f"yaw {entry['rotation']['yawDegrees']:7.1f} deg ({row['from_roomplan_yaw_degrees']:+.1f} from RoomPlan's), "
                                                           f"{entry['dimensions']}, placed within {row['miss_mm']:.4f} mm of furniture/{entry['name']}.glb -> {entry['meshUri']}"
                                                           if row else 'RoomPlan box, part of room.glb'))
    print(f"room.glb from {room.name}: {check['room']['triangles']:,} triangles, ARKit bounds {check['room']['bounds']}, turned exactly {check['room']['vertices_turned_exactly']}, "
          f"trimesh bounds match {check['room']['trimesh_bounds_match']}; collision {space['collisionGeometryUri']}" + (f" ({thinned['triangles']:,} triangles)" if thinned else ''))
    print(f"floor: RoomPlan {check['floor']['floorHeight']} m ({space['roomGeometry']['floorFrom']}), LiDAR {check['floor']['poses_floor_z']} m, {check['floor']['difference_cm']:+.1f} cm; "
          f"turn: boxes {check['turn'].get('boxes_m')} m, openings {check['turn'].get('openings_m')} m from roomplan.json" +
          (f"; roomplan_structure.json {check['roomplan_structure']}" if check['roomplan_structure'] else ''))
    print(f"glass: {len(glass)} panes" + (f", left out {left}" if left else '') + (f"; {unlit} photo-textured materials marked unlit again" if unlit else ''))
    if compacted:
        pieces = [value for name, value in compacted.items() if name.startswith('objects/')]
        print('compact: ' + ', '.join(f"{name} {before / 1e6:.1f} -> {after / 1e6:.1f} MB" for name, (before, after, _, _) in compacted.items() if not name.startswith('objects/'))
              + (f", {len(pieces)} objects {sum(row[0] for row in pieces) / 1e6:.1f} -> {sum(row[1] for row in pieces) / 1e6:.1f} MB" if pieces else '')
              + f"; room.glb texture coordinates within {check['room']['texcoord_largest_change']} of the source's")
    print(f"self-check {'ok' if check['ok'] else 'FAILED'}: {len(objects)} pieces ({sum('meshUri' in entry for entry in objects)} placed), "
          f"{len(glass)} glass -> {out / 'space.json'} in {time.time() - began:.1f} s")
    # a piece or the room not where the server has it is a broken export (the stage fails); a floor RoomPlan and LiDAR
    # disagree on by more than fit_room's 8 cm is the capture's, and only said
    if not (all(row['ok'] for row in check['objects'].values()) and check['room']['ok']):
        sys.exit(1)


NAMES = (('chair', 'chair'), ('desk', 'table'), ('table', 'table'), ('lectern', 'lectern'), ('podium', 'lectern'),
         ('sofa', 'sofa'), ('bed', 'bed'), ('storage', 'storage'), ('cabinet', 'storage'), ('shelf', 'storage'),
         ('wardrobe', 'storage'), ('refrigerator', 'refrigerator'), ('television', 'television'), ('monitor', 'television'),
         ('washer', 'washerDryer'), ('oven', 'oven'), ('stove', 'stove'), ('sink', 'sink'), ('toilet', 'toilet'),
         ('light', 'light'), ('curtain', 'curtain'), ('clock', 'clock'), ('purifier', 'electronics'))
def category(name, word=None):
    text = (word or re.sub(r'^(auto_|s3d_|seat_)', '', name)).lower()
    for key, value in NAMES:
        if key in text:
            return value
    return re.sub(r'[_ ]\d+.*$', '', text) or 'object'
def mesh_of(path):
    scene = trimesh.load(path, force='scene', process=False)
    return scene.dump(concatenate=True) if hasattr(scene, 'dump') else scene
def footprint_yaw(vertices):
    """yaw (about ARKit +Y) of the smallest rectangle round the piece's footprint, its width axis the rectangle's longer
    side; capture-world vertices (Z up)."""
    (_, _), (w, h), angle = cv2.minAreaRect(vertices[:, :2].astype(np.float32))
    a = np.radians(angle + (90.0 if h > w else 0.0))
    axis = TO_ARKIT @ np.array([np.cos(a), np.sin(a), 0.0])          # the width axis in ARKit
    return float(np.arctan2(-axis[2], axis[0]))
def piece_glb(mesh, target, yaw):
    """the piece in its own frame (centre of its box along the yawed axes at the origin); returns position, dimensions."""
    turn = yaw_turn(yaw)
    local = mesh.vertices @ TO_ARKIT.T @ turn
    low, high = local.min(0), local.max(0)
    position = np.round(turn @ ((low + high) / 2), 6)
    out = mesh.copy()
    out.vertices = (mesh.vertices @ TO_ARKIT.T - position) @ turn
    out.export(target)
    return position, high - low
def roomplan_boxes(plan):
    boxes = []
    for entry in (plan or {}).get('objects', []):
        cat = next(iter(entry['category'])) if isinstance(entry.get('category'), dict) else entry.get('category')
        boxes.append((cat, matrix_of(entry), [float(v) for v in entry['dimensions']], entry.get('identifier')))
    return boxes
def main_export_space_hq():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--room', default='room_final.glb')
    ap.add_argument('--out', type=Path); ap.add_argument('--collision-faces', type=int, default=50000)
    ap.add_argument('--compact', type=int, default=1)
    args = ap.parse_args()
    began = time.time()
    folder = WEB / args.capture; out = args.out or folder / 'export'
    (out / 'objects').mkdir(parents=True, exist_ok=True)
    for stale in [*(out / 'objects').glob('*.glb'), out / 'collision.glb', out / 'points.ply']:
        stale.unlink(missing_ok=True)
    source = Path(json.loads((SCENES / f'{args.capture}_960_rgbd/scene.json').read_text())['source'])
    plan = json.loads((source / 'roomplan.json').read_text()) if (source / 'roomplan.json').is_file() else None
    meta = json.loads((source / 'meta.json').read_text()) if (source / 'meta.json').is_file() else {}

    room = folder / args.room
    moved_glb(room, out / 'room.glb', lambda vertices: vertices @ TO_ARKIT.T)
    thinned = collision_glb(out / 'room.glb', out / 'collision.glb', args.collision_faces)

    boxes = roomplan_boxes(plan)
    words = {}
    checked = SCENES.parent / 'runs' / f'{args.capture}_objects' / 'checked.json'
    if checked.is_file():
        words = {f"auto_{row['name']}": row['word'] for row in json.loads(checked.read_text()) if row.get('ok')}
    objects, misses = [], {}
    for entry in json.loads((folder / 'furniture.json').read_text()):
        name, path = entry['name'], folder / entry['file']
        if not path.is_file():
            continue
        mesh = mesh_of(path)
        cat = category(name, words.get(name))
        centre = TO_ARKIT @ mesh.bounds.mean(0)
        near = [(np.linalg.norm(M[:3, 3] - centre), c, M, d, ident) for c, M, d, ident in boxes if c == cat]
        near = min(near, key=lambda r: r[0]) if near else None
        if near and near[0] < 0.5:
            yaw, roomplan = heading(near[2][:3, :3]), dict(position=xyz(near[2][:3, 3]), rotation=turning(heading(near[2][:3, :3])), dimensions=sizes(near[3]))
        else:
            yaw, roomplan = footprint_yaw(mesh.vertices), None
        yaw = round(yaw, 8)
        object_id = re.sub(r'[^A-Za-z0-9._-]', '_', (near[4] if near and near[0] < 0.5 and near[4] else name))
        uri = f'objects/{object_id}.glb'
        position, dims = piece_glb(mesh, out / uri, yaw)
        back = mesh_of(out / uri).vertices @ yaw_turn(yaw).T + position
        misses[name] = float(np.linalg.norm(back - mesh.vertices @ TO_ARKIT.T, axis=1).max())
        objects.append(dict(objectId=object_id, category=cat, position=xyz(position), rotation=turning(yaw), dimensions=sizes(dims),
                            ownershipType=OWNERSHIP, removable=not is_fixed(cat), separated=True, meshUri=uri, name=name,
                            label=entry.get('label') or entry.get('shown_as'), source='sam3d' if name.startswith('auto_') else 'placed',
                            roomPlan=roomplan or dict(position=xyz(position), rotation=turning(yaw), dimensions=sizes(dims))))
    compacted = {path.relative_to(out).as_posix(): compact_geometry(path) for path in sorted(out.rglob('*.glb'))} if args.compact else {}
    windows_only = dict(plan, doors=[]) if plan else None
    glass, left = glass_of(windows_only, [])
    turned = read_triangles(out / 'room.glb').reshape(-1, 3)
    floor_z = float(np.percentile(turned[:, 1], 1))
    space = {'version': VERSION, 'capture': args.capture, 'captureId': meta.get('captureId'), 'frame': FRAME, 'captureCoordinate': meta.get('coordinate'),
             'units': dict(length='metre', yaw='radians about +Y, counter-clockwise seen from above: world = R_y(yaw) local + position, '
                                               'R_y = [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]; yawDegrees the same in degrees'),
             '3dgsUri': None, 'pointsUri': None, 'collisionGeometryUri': 'collision.glb' if thinned else 'room.glb',
             'meshRoom': dict(uri='room.glb', frame=FRAME, source=room.name, textured=True,
                              collision=dict(uri='collision.glb', **thinned) if thinned else dict(uri='room.glb', reason='the room itself')),
             'roomGeometry': room_geometry(plan, floor_z), 'objects': objects, 'glass': glass, 'built': int(time.time())}
    space = json.loads(json.dumps(space))
    source_v = read_triangles(room).reshape(-1, 3)
    exact = bool(np.array_equal(turned, (source_v @ TO_ARKIT.T).astype(np.float32)))
    geometry = space['roomGeometry']
    floor_ok = abs(geometry['floorHeight'] - floor_z) <= FLOOR_WITHIN
    pieces = {name: dict(miss_mm=round(miss * 1000, 4), ok=miss <= PLACED_WITHIN) for name, miss in misses.items()}
    check = dict(objects=pieces, room=dict(file=room.name, triangles=int(len(turned) // 3), vertices_turned_exactly=exact, ok=exact),
                 floor=dict(floorHeight=geometry['floorHeight'], mesh_floor_y=round(floor_z, 4),
                            difference_cm=round((geometry['floorHeight'] - floor_z) * 100, 1), ok=floor_ok),
                 glass=dict(drawn=len(glass), left_out=left))
    check['ok'] = all(row['ok'] for row in pieces.values()) and exact and floor_ok
    space['selfCheck'] = check
    (out / 'space.json').write_text(json.dumps(space, indent=1, ensure_ascii=False))
    for path in out.rglob('*.glb'):
        no_mipmaps(path)
        unlit_textures(path)
    print(f"self-check {'ok' if check['ok'] else 'FAILED'}: room {check['room']['triangles']:,} triangles, {len(objects)} pieces "
          f"(worst {max(misses.values(), default=0) * 1000:.3f} mm), floor {check['floor']['difference_cm']:+.1f} cm, {len(glass)} windows "
          f"-> {out / 'space.json'} in {time.time() - began:.1f} s")
    if not (all(row['ok'] for row in pieces.values()) and exact):
        raise SystemExit(1)


COMMANDS = {'export_space': main_export_space, 'export_space_hq': main_export_space_hq}


def main():
    """python -m dulleobang_ai.export COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
