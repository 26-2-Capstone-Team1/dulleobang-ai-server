"""Small shared helpers without heavy dependencies: GLB reading and writing, the copy-on-write room store with shared
texture atlases, glass and fill helpers, fixture shapes, photo selection and the built-in fixture list.
"""
import json
import struct
import sys

import numpy as np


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
