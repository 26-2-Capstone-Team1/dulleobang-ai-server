"""Small shared helpers without heavy dependencies: GLB reading and writing, the copy-on-write room store with shared
texture atlases, glass and fill helpers, fixture shapes, photo selection and the built-in fixture list.
"""
from pathlib import Path
import json
import os
import struct
import sys

import numpy as np

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


def to_linear(srgb):
    value = np.asarray(srgb, np.float64) / 255
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
def to_srgb(linear):
    value = np.clip(linear, 0, 1)
    return np.round(255 * np.where(value <= 0.0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - 0.055)).astype(np.uint8)
def write_glb(path, vertices, triangles, colours):
    """Minimal binary glTF: one mesh, POSITION + COLOR_0 (linear, uint16 normalised; `colours` are sRGB 0-255) + indices."""
    vertices = np.ascontiguousarray(vertices, dtype='<f4')
    colours = np.round(to_linear(np.clip(np.asarray(colours)[:, :3], 0, 255)) * 65535).astype('<u2')   # evened photos can pass 255
    colours = np.ascontiguousarray(np.concatenate([colours, np.full((len(colours), 1), 65535, '<u2')], 1))
    indices = np.ascontiguousarray(triangles, dtype='<u4')
    blobs = [vertices.tobytes(), colours.tobytes(), indices.tobytes()]
    offsets = np.cumsum([0] + [len(blob) for blob in blobs]).tolist()
    document = dict(
        asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
        meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, COLOR_0=1), indices=2, material=0)])],
        materials=[dict(doubleSided=True, pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=1))],
        buffers=[dict(byteLength=offsets[-1])],
        bufferViews=[dict(buffer=0, byteOffset=offsets[0], byteLength=len(blobs[0]), target=34962),
                     dict(buffer=0, byteOffset=offsets[1], byteLength=len(blobs[1]), target=34962),
                     dict(buffer=0, byteOffset=offsets[2], byteLength=len(blobs[2]), target=34963)],
        accessors=[dict(bufferView=0, componentType=5126, count=len(vertices), type='VEC3',
                        min=vertices.min(0).tolist(), max=vertices.max(0).tolist()),
                   dict(bufferView=1, componentType=5123, normalized=True, count=len(colours), type='VEC4'),
                   dict(bufferView=2, componentType=5125, count=indices.size, type='SCALAR')])
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    data = b''.join(blobs)
    data += b'\0' * (-len(data) % 4)
    total = 12 + 8 + len(text) + 8 + len(data)
    with open(path, 'wb') as stream:
        stream.write(struct.pack('<III', 0x46546C67, 2, total) + struct.pack('<II', len(text), 0x4E4F534A) + text
                     + struct.pack('<II', len(data), 0x004E4942) + data)
def read_glb(path):
    """Vertices, triangles and sRGB 0-255 colours of a GLB written by write_glb (also the older uint8 sRGB files)."""
    data = open(path, 'rb').read()
    length = struct.unpack_from('<I', data, 12)[0]
    document = json.loads(data[20:20 + length])
    binary = data[20 + length + 8:]
    def accessor(index, dtype, width):
        item = document['accessors'][index]
        view = document['bufferViews'][item['bufferView']]
        return np.frombuffer(binary, dtype, item['count'] * width, view.get('byteOffset', 0)).reshape(item['count'], width)
    vertices = accessor(0, '<f4', 3).astype(np.float64)
    if document['accessors'][1]['componentType'] == 5123:
        colours = to_srgb(accessor(1, '<u2', 4)[:, :3] / 65535)
    else:
        colours = accessor(1, np.uint8, 4)[:, :3].copy()
    triangles = accessor(2, '<u4', 1).reshape(-1, 3)
    return vertices, triangles, colours
KINDS = {5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1', 5122: '<i2', 5120: 'i1'}    # glTF componentType -> numpy
WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
UNIT = {5121: 255.0, 5123: 65535.0, 5120: 127.0, 5122: 32767.0}      # a normalised integer's 1.0
def chunks(path):
    """A GLB's bytes, its JSON document and its binary chunk."""
    data = open(path, 'rb').read()
    length = struct.unpack_from('<I', data, 12)[0]
    size = struct.unpack_from('<I', data, 20 + length)[0] if len(data) >= 28 + length else 0
    return data, json.loads(data[20:20 + length]), data[28 + length:28 + length + size]






DARK, CLOSE_DEPTH = 40, 0.35   # junk(): mean luma (0-255) under which, median LiDAR (m) under which a photo shows nothing of the room
def junk(capture):
    """Photos that show nothing of the room and still pass every depth test: one nearly black (a finger over the lens:
    back, median LiDAR 26 cm, its far pixels without LiDAR). They painted a dark blot on that room's white wall. Mean
    luma of the 960x720 photo under DARK, or median LiDAR depth under CLOSE_DEPTH; kept in
    runs/<capture>_meshroom/photo_junk.json (computed once, a few seconds)."""
    import numpy as np
    from PIL import Image
    art = Path(ART)
    record = art / f'runs/{capture}_meshroom/photo_junk.json'
    if record.is_file():
        return set(json.loads(record.read_text())['junk'])
    bundle = art / f'scenes/{capture}_960_rgbd/capture'
    rows = json.loads((bundle / 'frames.json').read_text())
    found = []
    for index, row in enumerate(rows):
        luma = float(np.asarray(Image.open(bundle / row['rgb']).convert('L').reduce(4)).mean())
        depth = np.asarray(Image.open(bundle / row['depth']), dtype=np.float32) * 0.001
        confidence = np.asarray(Image.open(bundle / row['confidence']))
        valid = depth[(confidence >= 1) & (depth > 0)]
        close = len(valid) and float(np.median(valid)) < CLOSE_DEPTH
        if luma < DARK or close:
            found.append(index)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(dict(capture=capture, dark=DARK, close_depth_m=CLOSE_DEPTH, junk=found), indent=1))
    return set(found)
def skipped(least=None, capture=None):
    """Besides the thinning and photo_check.py's list:"""
    if capture is not None and os.environ.get('MESH_SKIP_JUNK', '1') == '1':
        return skipped(least) | junk(capture)
    every = int(os.environ.get('MESH_PHOTO_EVERY', '1'))
    thinned = set()
    if every > 1:
        count = int(os.environ.get('MESH_PHOTO_COUNT', '100000'))
        thinned = {index for index in range(count) if index % every}
    # MESH_SKIP_EXTRA=288-298,317: photos a person looked through and left out by hand (a finger over the lens)
    for part in filter(None, os.environ.get('MESH_SKIP_EXTRA', '').split(',')):
        first, _, last = part.partition('-')
        thinned |= set(range(int(first), int(last or first) + 1))
    path = os.environ.get('MESH_SKIP_PHOTOS')
    if not path or not Path(path).exists():
        return thinned
    report = json.loads(Path(path).read_text())
    least = float(os.environ.get('MESH_SKIP_BELOW', report.get('least', 0.15))) if least is None else least
    return thinned | {row['photo'] for row in report['rows'] if row.get('hit') is not None and row['hit'] < least}


FIXTURES = {'sink', 'stove', 'oven', 'dishwasher', 'toilet', 'bathtub', 'fireplace', 'stairs'}
FREE = {'toilet', 'sink'}     # fixtures SAM 3D makes whole all the same: a toilet, a basin on the wall; a sink in a worktop (a piece under
HANGS, PANEL = 0.9, 0.06      # metres above the floor from which a piece counts as hung on the wall; thinner than this is a door leaf or a mirror


COMMANDS = {}


def main():
    """python -m dulleobang_ai.util COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
