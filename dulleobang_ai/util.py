"""Small shared helpers without heavy dependencies: GLB reading and writing, the copy-on-write room store with shared
texture atlases, glass and fill helpers, fixture shapes, photo selection and the built-in fixture list.
"""
from pathlib import Path
import collections
import hashlib
import json
import mmap
import os
import struct
import sys

import cv2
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
def stored(document, binary, index):
    """An accessor's elements as the buffer stores them (count x width, its own dtype; a view's stride followed)."""
    item = document['accessors'][index]
    view = document['bufferViews'][item['bufferView']]
    dtype, width = np.dtype(KINDS[item['componentType']]), WIDTHS[item['type']]
    stride = view.get('byteStride', dtype.itemsize * width)
    start = view.get('byteOffset', 0) + item.get('byteOffset', 0)
    raw = np.frombuffer(binary, np.uint8, stride * (item['count'] - 1) + dtype.itemsize * width, start)
    rows = np.lib.stride_tricks.as_strided(raw, (item['count'], dtype.itemsize * width), (stride, 1))
    return rows.copy().view(dtype).reshape(item['count'], width)
def read_triangles(path):
    """World-space triangles [N, 3, 3] of every mesh in any GLB (node matrices / TRS applied; e.g. the room shell)."""
    _, document, binary = chunks(path)

    def accessor(index):
        return stored(document, binary, index)

    def local(node):
        if 'matrix' in node:
            return np.array(node['matrix'], dtype=np.float64).reshape(4, 4).T
        x, y, z, w = node.get('rotation', [0, 0, 0, 1])
        rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        matrix = np.eye(4)
        matrix[:3, :3] = rotation * np.array(node.get('scale', [1, 1, 1]))
        matrix[:3, 3] = node.get('translation', [0, 0, 0])
        return matrix

    triangles = []

    def walk(index, parent):
        node = document['nodes'][index]
        matrix = parent @ local(node)
        if 'mesh' in node:
            for primitive in document['meshes'][node['mesh']]['primitives']:
                points = accessor(primitive['attributes']['POSITION']).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
                order = accessor(primitive['indices']).reshape(-1, 3) if 'indices' in primitive else np.arange(len(points)).reshape(-1, 3)
                triangles.append(points[order])
        for child in node.get('children', []):
            walk(child, matrix)

    for root in document['scenes'][document.get('scene', 0)]['nodes']:
        walk(root, np.eye(4))
    return np.concatenate(triangles)
def no_mipmaps(path):
    """Every texture of a GLB sampled without mipmaps (magnification and minification LINEAR, edges clamped), in place.
    trimesh writes no samplers, and a viewer's default mipmaps average an atlas's per-triangle squares into one another:"""
    data = open(path, 'rb').read()
    length = struct.unpack_from('<I', data, 12)[0]
    document = json.loads(data[20:20 + length])
    if not document.get('textures'):
        return 0
    document['samplers'] = [dict(magFilter=9729, minFilter=9729, wrapS=33071, wrapT=33071)]
    for texture in document['textures']:
        texture['sampler'] = 0
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    binary = data[20 + length:]                              # the BIN chunk as it was (its own header included)
    with open(path, 'wb') as stream:
        stream.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(text) + len(binary)) + struct.pack('<II', len(text), 0x4E4F534A) + text + binary)
    return len(document['textures'])
def unlit_textures(path):
    """Every material of a GLB with a base colour texture marked KHR_materials_unlit (in extensionsUsed, not required:
    a viewer without it falls back to the PBR values), in place: the photos already hold the room's light, as
    write_textured_glb and write_textured_pages say, and trimesh drops the extension when it writes a scene again
    (rooms and the pieces cut from the scan). Vertex-coloured materials are left as they are.
    Returns the materials marked now."""
    data = open(path, 'rb').read()
    length = struct.unpack_from('<I', data, 12)[0]
    document = json.loads(data[20:20 + length])
    marked = 0
    for material in document.get('materials', []):
        if 'baseColorTexture' in material.get('pbrMetallicRoughness', {}) and 'KHR_materials_unlit' not in material.get('extensions', {}):
            material.setdefault('extensions', {})['KHR_materials_unlit'] = {}
            marked += 1
    if not marked:
        return 0
    if 'KHR_materials_unlit' not in document.setdefault('extensionsUsed', []):
        document['extensionsUsed'].append('KHR_materials_unlit')
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    binary = data[20 + length:]                              # the BIN chunk as it was (its own header included)
    with open(path, 'wb') as stream:
        stream.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(text) + len(binary)) + struct.pack('<II', len(text), 0x4E4F534A) + text + binary)
    return marked
def compact_geometry(path, tolerance=1e-6):
    """A GLB's vertex data made smaller in place, within core glTF 2.0 - no extension, nothing a viewer has to add:
      - a TEXCOORD_n of float32 that stays within [0, 1] (`tolerance` past either end clamped) becomes unsigned short
        normalised, 4 bytes a corner instead of 8 (the largest change 1/131070 of the image: a 16th of a texel on
        the 8184-texel pages of a high-resolution room); one that runs further out (the shells' walls reach 1.0035)
        stays float
      - a primitive whose corners are its vertices one for one - the atlas's per-triangle squares give every triangle
        three vertices of its own, so pointmesh_texture.py's pages are triangle soups - or that would be smaller so,
        loses its indices and is drawn as it lies (WebGL's drawArrays); one that shares an accessor with another
        (trimesh writes equal arrays once: the pictures' quads share their texture coordinates and indices) keeps them
      - the indices that stay are unsigned short where none reaches 65535 (glTF keeps that value out of them)
    POSITION stays float32 as it was (quantised positions need KHR_mesh_quantization and a node transform, and the
    and the images are the file's, an accessor shared is written once. A file of another layout (more than one buffer,
    sparse accessors, accessors no primitive reads or that serve as both an attribute and indices, extensions on a
    primitive, a node or a buffer view, morph targets, skins, animations) is left as it is, and so is a file that would
    not come out smaller. Returns (bytes before, bytes after, primitives drawn without indices, texture coordinate
    accessors made unsigned short)."""
    data, document, binary = chunks(path)
    primitives = [primitive for mesh in document.get('meshes', []) for primitive in mesh['primitives']]
    attributes = [index for primitive in primitives for index in primitive['attributes'].values()]
    indices = [primitive['indices'] for primitive in primitives if 'indices' in primitive]
    views, accessors = document.get('bufferViews', []), document.get('accessors', [])
    if (len(document.get('buffers', [])) != 1 or any(view.get('buffer', 0) != 0 or 'extensions' in view for view in views)
            or set(attributes) | set(indices) != set(range(len(accessors))) or set(attributes) & set(indices)
            or any('sparse' in item or 'bufferView' not in item for item in accessors)
            or any(primitive.get('extensions') or primitive.get('targets') for primitive in primitives)
            or any('extensions' in node for node in document.get('nodes', [])) or 'skins' in document or 'animations' in document):
        return len(data), len(data), 0, 0
    readers = collections.Counter(attributes + indices)
    blobs, new_views, new_accessors, kept = [], [], [], {}
    for image in document.get('images', []):            # the images first, byte for byte
        if 'bufferView' in image:
            if image['bufferView'] not in kept:
                view = views[image['bufferView']]
                start = view.get('byteOffset', 0)
                blobs.append(binary[start:start + view['byteLength']])
                new_views.append(dict(buffer=0, byteLength=view['byteLength']))
                kept[image['bufferView']] = len(new_views) - 1
            image['bufferView'] = kept[image['bufferView']]

    def add(values, component, kind, target, normalized=False, bounds=False):
        values = np.ascontiguousarray(values)
        element = values.dtype.itemsize * values.shape[1]
        stride = element + (-element % 4) if target == 34962 else element      # a vertex attribute's elements 4-byte aligned
        rows = values.view(np.uint8).reshape(len(values), element)
        if stride != element:
            rows = np.concatenate([rows, np.zeros((len(values), stride - element), np.uint8)], 1)
        blobs.append(rows.tobytes())
        new_views.append(dict(buffer=0, byteLength=len(blobs[-1]), target=target, **({'byteStride': stride} if stride != element else {})))
        accessor = dict(bufferView=len(new_views) - 1, componentType=component, count=len(values), type=kind,
                        **({'normalized': True} if normalized else {}))
        if bounds:
            accessor['min'], accessor['max'] = values.min(0).tolist(), values.max(0).tolist()
        new_accessors.append(accessor)
        return len(new_accessors) - 1

    coded, written, counts = {}, {}, dict(soups=0, short=0)

    def code(name, index):
        """Attribute accessor `index` as it will be stored: (values, componentType, normalised, its accessor)."""
        if index in coded:
            return coded[index]
        values, item = stored(document, binary, index), accessors[index]
        component, normalized = item['componentType'], bool(item.get('normalized'))
        if (name.startswith('TEXCOORD_') and component == 5126 and not normalized
                and float(values.min()) >= -tolerance and float(values.max()) <= 1 + tolerance):
            values, component, normalized = np.round(np.clip(values.astype(np.float64), 0, 1) * 65535).astype('<u2'), 5123, True
            counts['short'] += 1
        if readers[index] > 1:
            coded[index] = (values, component, normalized, item)
        return values, component, normalized, item

    for primitive in primitives:
        given = {name: code(name, index) for name, index in primitive['attributes'].items()}
        order = stored(document, binary, primitive['indices']).ravel().astype(np.int64) if 'indices' in primitive else None
        alone = all(readers[index] == 1 for index in [*primitive['attributes'].values(), *([primitive['indices']] if 'indices' in primitive else [])])
        count = len(next(iter(given.values()))[0])
        element = sum(-(-values.dtype.itemsize * values.shape[1] // 4) * 4 for values, *_ in given.values())
        small = order is not None and int(order.max(initial=0)) < 65535
        soup = alone and order is not None and len(order) * element <= count * element + len(order) * (2 if small else 4)
        for name, index in list(primitive['attributes'].items()):
            values, component, normalized, item = given[name]
            bounds = name == 'POSITION' or 'min' in item
            if soup:
                primitive['attributes'][name] = add(values[order], component, item['type'], 34962, normalized, bounds)
            else:
                if index not in written:
                    written[index] = add(values, component, item['type'], 34962, normalized, bounds)
                primitive['attributes'][name] = written[index]
        if soup:
            primitive.pop('indices')
            counts['soups'] += 1
        elif order is not None:
            if primitive['indices'] not in written:
                written[primitive['indices']] = add(order.astype('<u2' if small else '<u4').reshape(-1, 1), 5123 if small else 5125, 'SCALAR', 34963)
            primitive['indices'] = written[primitive['indices']]
    out = bytearray()
    for view, blob in zip(new_views, blobs):
        out += b'\0' * (-len(out) % 4)
        view['byteOffset'] = len(out)
        out += blob
    out += b'\0' * (-len(out) % 4)
    document['bufferViews'], document['accessors'] = new_views, new_accessors
    document['buffers'] = [dict(byteLength=len(out))]
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(out)
    if total >= len(data):
        return len(data), len(data), 0, 0
    with open(path, 'wb') as stream:
        stream.write(struct.pack('<III', 0x46546C67, 2, total) + struct.pack('<II', len(text), 0x4E4F534A) + text
                     + struct.pack('<II', len(out), 0x004E4942) + bytes(out))
    return len(data), total, counts['soups'], counts['short']
def read_corners(path, attribute='TEXCOORD_0'):
    """`attribute` of every primitive corner by corner (its indices followed, the primitives in their meshes' order;
    None where a primitive has none), decoded: a normalised integer back to [0, 1] (signed: [-1, 1]). Two files of
    the same meshes compare so whatever their layout (export_space.py's self-check of compact_geometry)."""
    _, document, binary = chunks(path)
    corners = []
    for primitive in (primitive for mesh in document.get('meshes', []) for primitive in mesh['primitives']):
        if attribute not in primitive['attributes']:
            corners.append(None)
            continue
        index = primitive['attributes'][attribute]
        item = document['accessors'][index]
        values = stored(document, binary, index).astype(np.float64)
        if item.get('normalized'):
            values = np.maximum(values / UNIT[item['componentType']], -1)
        corners.append(values[stored(document, binary, primitive['indices']).ravel()] if 'indices' in primitive else values)
    return corners


def write_glb_multi(path, parts, mime='image/png'):
    """parts: list of (vertices, faces, uvs, image bytes in `mime`). One mesh with one primitive / material / texture per part."""
    blobs, views, accessors, prims, mats, texs, imgs = [], [], [], [], [], [], []

    def add(b, target=None):
        off = sum(len(x) for x in blobs)
        blobs.append(b + b'\0' * (-len(b) % 4))
        views.append(dict(buffer=0, byteOffset=off, byteLength=len(b), **({'target': target} if target else {})))
        return len(views) - 1
    for k, (v, f, uv, png) in enumerate(parts):
        v = np.ascontiguousarray(v, '<f4'); uv = np.ascontiguousarray(uv, '<f4'); f = np.ascontiguousarray(f, '<u4')
        a0 = len(accessors)
        accessors.append(dict(bufferView=add(v.tobytes(), 34962), componentType=5126, count=len(v), type='VEC3',
                              min=v.min(0).tolist(), max=v.max(0).tolist()))
        accessors.append(dict(bufferView=add(uv.tobytes(), 34962), componentType=5126, count=len(uv), type='VEC2'))
        accessors.append(dict(bufferView=add(f.tobytes(), 34963), componentType=5125, count=f.size, type='SCALAR'))
        imgs.append(dict(bufferView=add(bytes(png)), mimeType=mime))
        texs.append(dict(source=k, sampler=0))
        mats.append(dict(doubleSided=True, extensions=dict(KHR_materials_unlit={}),
                         pbrMetallicRoughness=dict(baseColorTexture=dict(index=k), metallicFactor=0, roughnessFactor=1)))
        prims.append(dict(attributes=dict(POSITION=a0, TEXCOORD_0=a0 + 1), indices=a0 + 2, material=k))
    data = b''.join(blobs)
    doc = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)], extensionsUsed=['KHR_materials_unlit'],
               meshes=[dict(primitives=prims)], materials=mats, textures=texs, images=imgs,
               samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
               buffers=[dict(byteLength=len(data))], bufferViews=views, accessors=accessors)
    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    with open(path, 'wb') as s:
        s.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(data)) + struct.pack('<II', len(text), 0x4E4F534A)
                + text + struct.pack('<II', len(data), 0x004E4942) + data)


WEB = Path(ART + '/web/pointmesh')
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
EXT = {'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp', 'image/ktx2': 'ktx2'}
def _glb(path):
    """-> (json doc, binary chunk as a memoryview over an mmap of the file)"""
    fh = open(path, 'rb')
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    magic, _, _ = struct.unpack_from('<III', mm, 0)
    assert magic == 0x46546C67, f'{path}: not a GLB'
    jl, _ = struct.unpack_from('<II', mm, 12)
    doc = json.loads(bytes(mm[20:20 + jl]))
    off = 20 + jl
    binv = memoryview(mm)[off + 8: off + 8 + struct.unpack_from('<I', mm, off)[0]] if off < len(mm) else memoryview(b'')
    return doc, binv
def _accessor(doc, binv, i):
    a = doc['accessors'][i]
    dt = np.dtype(CT[a['componentType']]); n = NC[a['type']]
    bv = doc['bufferViews'][a['bufferView']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = bv.get('byteStride', 0) or dt.itemsize * n
    if stride == dt.itemsize * n:
        x = np.frombuffer(binv, dt, a['count'] * n, off).reshape(a['count'], n)
    else:
        x = np.lib.stride_tricks.as_strided(np.frombuffer(binv, np.uint8, len(binv) - off, off).view(dt),
                                            (a['count'], n), (stride, dt.itemsize))
    if a.get('normalized'):
        x = x.astype(np.float32) / np.iinfo(dt).max
    return np.array(x)
def _node_mat(nd):
    if 'matrix' in nd:
        return np.array(nd['matrix'], np.float64).reshape(4, 4).T
    M = np.eye(4)
    if 'scale' in nd:
        M = np.diag(list(nd['scale']) + [1.0]) @ M
    if 'rotation' in nd:
        x, y, z, w = nd['rotation']
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        Rm = np.eye(4); Rm[:3, :3] = R; M = Rm @ M
    if 'translation' in nd:
        Tm = np.eye(4); Tm[:3, 3] = nd['translation']; M = Tm @ M
    return M
def store_dir(capture):
    d = WEB / capture / 'cow_store'
    d.mkdir(exist_ok=True)
    return d
def put(store, data, mime):
    """the atlas once: its content hash names it; an atlas already there is shared, not written again"""
    h = hashlib.sha256(data).hexdigest()[:32]
    p = Path(store) / f'{h}.{EXT.get(mime, "bin")}'
    if not p.exists():
        tmp = p.with_suffix(p.suffix + '.tmp')
        tmp.write_bytes(data); tmp.rename(p)
    return h
def read_parts(path, store):
    """every textured primitive of a GLB -> (v world float32, f int64, uv float32 as in glTF, atlas hash, mime);
    primitives without a texture are skipped (counted in the second return value)"""
    doc, binv = _glb(path)
    parts, skipped, img_hash = [], 0, {}

    def image(ti):
        src = doc['textures'][ti]['source']
        if src not in img_hash:
            im = doc['images'][src]
            if 'bufferView' in im:
                bv = doc['bufferViews'][im['bufferView']]
                data = bytes(binv[bv.get('byteOffset', 0): bv.get('byteOffset', 0) + bv['byteLength']])
            else:
                data = (Path(path).parent / im['uri']).read_bytes()
            mime = im.get('mimeType', 'image/png')
            img_hash[src] = (put(store, data, mime), mime)
        return img_hash[src]

    def walk(ni, M):
        nonlocal skipped
        nd = doc['nodes'][ni]
        M = M @ _node_mat(nd)
        if 'mesh' in nd:
            for pr in doc['meshes'][nd['mesh']]['primitives']:
                mat = doc['materials'][pr['material']] if 'material' in pr else {}
                tex = mat.get('pbrMetallicRoughness', {}).get('baseColorTexture')
                if tex is None or 'TEXCOORD_0' not in pr['attributes'] or pr.get('mode', 4) != 4:
                    skipped += 1
                    continue
                v = _accessor(doc, binv, pr['attributes']['POSITION']).astype(np.float64)
                v = (v @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
                uv = _accessor(doc, binv, pr['attributes']['TEXCOORD_0']).astype(np.float32)
                f = (_accessor(doc, binv, pr['indices']).reshape(-1, 3) if 'indices' in pr
                     else np.arange(len(v)).reshape(-1, 3)).astype(np.int64)
                h, mime = image(tex['index'])
                parts.append((v, f, uv, h, mime))
        for c in nd.get('children', []):
            walk(c, M)
    for ni in doc['scenes'][doc.get('scene', 0)]['nodes']:
        walk(ni, np.eye(4))
    return parts, skipped
def triangles_of(path, store=None):
    """every triangle of a GLB as (N, 3, 3) float64 world coordinates, textured or not (an untextured shell before the
    bake as well as a baked room version)"""
    import trimesh
    scene = trimesh.load(path, force='scene', process=False)
    tris = [g.vertices[g.faces] @ scene.graph.get(n)[0][:3, :3].T + scene.graph.get(n)[0][:3, 3]
            for n in scene.graph.nodes_geometry for g in [scene.geometry[scene.graph[n][1]]] if hasattr(g, 'faces') and len(g.faces)]
    return np.concatenate(tris).astype(np.float64) if tris else np.zeros((0, 3, 3))
def write_version(stem, parts, store, extras=None, pack=True, gltf=True):
    """stem: path without suffix. One primitive per part; parts sharing an atlas share one image / texture."""
    stem = Path(stem); store = Path(store)
    blobs, views, accessors, prims, mats, texs, imgs, by_hash = [], [], [], [], [], [], [], {}

    def add(b, target=None):
        off = sum(len(x) for x in blobs)
        blobs.append(b + b'\0' * (-len(b) % 4))
        views.append(dict(buffer=0, byteOffset=off, byteLength=len(b), **({'target': target} if target else {})))
        return len(views) - 1
    for v, f, uv, h, mime in parts:
        if len(f) == 0:
            continue
        v = np.ascontiguousarray(v, '<f4'); uv = np.ascontiguousarray(uv, '<f4'); f = np.ascontiguousarray(f, '<u4')
        a0 = len(accessors)
        accessors.append(dict(bufferView=add(v.tobytes(), 34962), componentType=5126, count=len(v), type='VEC3',
                              min=v.min(0).tolist(), max=v.max(0).tolist()))
        accessors.append(dict(bufferView=add(uv.tobytes(), 34962), componentType=5126, count=len(uv), type='VEC2'))
        accessors.append(dict(bufferView=add(f.tobytes(), 34963), componentType=5125, count=f.size, type='SCALAR'))
        if h not in by_hash:
            by_hash[h] = len(imgs)
            imgs.append(dict(hash=h, mime=mime)); texs.append(dict(source=len(texs), sampler=0))
            mats.append(dict(doubleSided=True, extensions=dict(KHR_materials_unlit={}),
                             pbrMetallicRoughness=dict(baseColorTexture=dict(index=by_hash[h]), metallicFactor=0, roughnessFactor=1)))
        prims.append(dict(attributes=dict(POSITION=a0, TEXCOORD_0=a0 + 1), indices=a0 + 2, material=by_hash[h]))
    geo = b''.join(blobs)

    def doc_for(images, buffers, bviews):
        d = dict(asset=dict(version='2.0', generator='cow_store'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
                 extensionsUsed=['KHR_materials_unlit'], meshes=[dict(primitives=prims)], materials=mats, textures=texs,
                 images=images, samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
                 buffers=buffers, bufferViews=bviews, accessors=accessors)
        if extras:
            d['extras'] = extras
        return d
    files = lambda im: store / f"{im['hash']}.{EXT.get(im['mime'], 'bin')}"
    if gltf:                                            # the shared form: geometry here, atlases by reference
        stem.with_suffix('.bin').write_bytes(geo)
        rel = Path('cow_store') if store.parent == stem.parent else store
        images = [dict(uri=str(rel / files(im).name), mimeType=im['mime']) for im in imgs]
        stem.with_suffix('.gltf').write_text(json.dumps(doc_for(images, [dict(uri=stem.with_suffix('.bin').name, byteLength=len(geo))], views)))
    if pack:                                            # one file: each distinct atlas once, the bytes as stored
        bviews = list(views); chunks = [geo]; off = len(geo); images = []
        for im in imgs:
            b = files(im).read_bytes()
            bviews.append(dict(buffer=0, byteOffset=off, byteLength=len(b)))
            images.append(dict(bufferView=len(bviews) - 1, mimeType=im['mime']))
            pad = b'\0' * (-len(b) % 4); chunks.append(b + pad); off += len(b) + len(pad)
        text = json.dumps(doc_for(images, [dict(byteLength=off)], bviews), separators=(',', ':')).encode()
        text += b' ' * (-len(text) % 4)
        total = 12 + 8 + len(text) + 8 + off
        assert total < 2 ** 31, f'{stem}.glb would be {total / 2**30:.1f} GB'
        with open(stem.with_suffix('.glb'), 'wb') as s:
            s.write(struct.pack('<III', 0x46546C67, 2, total) + struct.pack('<II', len(text), 0x4E4F534A) + text
                    + struct.pack('<II', off, 0x004E4942))
            for c in chunks:
                s.write(c)
    return dict(atlases=len(imgs), faces=int(sum(len(p[1]) for p in parts)), geometry_mb=len(geo) / 2 ** 20)


def glass_share(capture, M, dims, every=4):
    """Share of a door's face that the SAM 3 glass masks (ws_scene/masks_sam3/glass) call glass."""
    scenes = Path(ART + '/scenes')
    gdir = scenes / f'{capture}_mesh/ws_scene/masks_sam3/glass'
    if not gdir.exists():
        return 1.0
    try:
        z = np.load(scenes / f'{capture}_960_rgbd/refine/refined_drop.npz')
    except Exception:
        return 1.0
    c2w, K = z['c2w'], z['K']
    tf = json.loads((scenes / f'{capture}_mesh/ws_scene/transforms.json').read_text())
    turns = tf.get('upright_turns', 0)
    u, v = np.meshgrid(np.linspace(-0.4, 0.4, 9), np.linspace(-0.4, 0.4, 9))
    pts = (M @ np.stack([u.ravel() * dims[0], v.ravel() * dims[1], np.zeros(u.size), np.ones(u.size)]))[:3].T
    hits, seen = 0, 0
    for i in range(0, len(c2w), every):
        q = (pts - c2w[i][:3, 3]) @ c2w[i][:3, :3]
        if (q[:, 2] < 0.3).any():
            continue
        x = q[:, 0] / q[:, 2] * K[i][0, 0] + K[i][0, 2]; y = q[:, 1] / q[:, 2] * K[i][1, 1] + K[i][1, 2]
        ok = (x >= 0) & (x < 960) & (y >= 0) & (y < 720)
        if ok.mean() < 0.6:
            continue
        g = cv2.imread(str(gdir / f'{i:04d}.png'), 0)
        if g is None:
            continue
        g = cv2.resize(g, (960, 720), interpolation=cv2.INTER_NEAREST)    # masks_sam3 is in the photos' own layout
        hits += int((g[y[ok].astype(int), x[ok].astype(int)] > 127).sum()); seen += int(ok.sum())
    return hits / seen if seen else 1.0
def glass_panes(capture, only=None):
    """RoomPlan doors and windows as world -> unit box matrices (row-major 4x4; inside = all |coords| <= 1), so the
    viewer can draw them as glass: a photo's view through a pane is the corridor behind it, not the pane."""
    try:
        source = Path(json.loads((Path(ART + '/scenes') / f'{capture}_960_rgbd/scene.json').read_text())['source'])
        rp = json.loads((source / 'roomplan.json').read_text())
    except Exception:
        return []
    P = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)     # ARKit -> capture world (x, -z, y)
    out = []
    for kind in ('doors', 'windows', 'openings'):
        for i, o in enumerate(rp.get(kind, [])):
            M = np.array(o['transform']).reshape(4, 4).T
            if only is not None:                                      # given: exactly these are glass (e.g. door1,opening0)
                if f'{kind[:-1]}{i}' not in only:
                    continue
            elif kind == 'openings' or (kind == 'doors' and glass_share(capture, P @ M, np.array(o['dimensions'], float)) < 0.3):
                continue                                              # a wooden door is wall, not glass
            half = np.array(o['dimensions'], float) / 2 + np.array([-0.03, -0.03, 0.06])   # inside the frame, 6 cm deep
            S = np.diag([*half, 1.0])
            out.append(dict(kind='door' if kind == 'openings' else kind[:-1], world_to_box=np.round(np.linalg.inv(P @ M @ S), 6).tolist()))
    return out


def edges(img_u8):
    g = cv2.GaussianBlur(cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY), (0, 0), 1.5)
    return cv2.Canny(g, 30, 80)
def lattice(gray):
    """two shortest non-collinear repeat vectors of a periodic texture (tiles, grout), from the autocorrelation; None
    when there is no clear repeat"""
    g = gray - gray.mean()
    S = g.shape[0]
    f = np.fft.rfft2(g, s=(2 * S, 2 * S))
    ac = np.fft.fftshift(np.fft.irfft2(f * np.conj(f), s=(2 * S, 2 * S)))
    ac = (ac / max(ac.max(), 1e-9)).astype(np.float32)
    c = S
    yy, xx = np.mgrid[0:2 * S, 0:2 * S]
    r = np.hypot(yy - c, xx - c)
    peaks = (ac == cv2.dilate(ac, np.ones((9, 9), np.uint8))) & (ac > 0.3) & (r > 12) & (r < S * 0.6)
    pts = sorted(((r[y, x], np.array([x - c, y - c], np.float64)) for y, x in zip(*np.nonzero(peaks))), key=lambda t: t[0])
    if not pts:
        return None
    t1 = pts[0][1]
    for _, t in pts[1:]:
        if abs(t1[0] * t[1] - t1[1] * t[0]) > 0.3 * np.linalg.norm(t1) * np.linalg.norm(t):
            return t1, t
    return None
def control_image(img_u8, hole, px):
    """img_u8 HxWx3 (hole pixels ignored), hole HxW bool, px metres per pixel -> (HxW uint8 edge map, description)"""
    H, W = hole.shape
    rim = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    e_out = edges(img_u8)
    e_out[rim] = 0
    ctrl = e_out.copy()
    # long straight lines (a skirting board, a floor-wall seam, a panel joint) run on across the hole
    lines = cv2.HoughLinesP(e_out, 1, np.pi / 360, 80, minLineLength=max(30, int(0.3 / px)), maxLineGap=8)
    across = np.zeros_like(ctrl)
    n_lines = 0
    for x1, y1, x2, y2 in (lines.reshape(-1, 4) if lines is not None else []):
        d = np.array([x2 - x1, y2 - y1], np.float64)
        d /= max(np.linalg.norm(d), 1e-6)
        p0 = np.array([x1, y1]) - 2 * max(H, W) * d
        p1 = np.array([x1, y1]) + 2 * max(H, W) * d
        t = np.zeros_like(ctrl)
        cv2.line(t, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 255, 1)
        if (t[hole] > 0).sum() > 20:
            across |= t
            n_lines += 1
    ctrl[hole] |= across[hole]
    # the repeat, from the largest fully seen square
    dist = cv2.distanceTransform((~rim).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    r = int(min(dist[y, x] * 0.7, 160, y, x, H - y, W - x))             # the patch stays inside the image
    rep = 'none'
    yy, xx = np.nonzero(hole)
    if r >= 48 and len(yy):
        P = img_u8[y - r:y + r, x - r:x + r]
        eP = edges(P)
        L = lattice(cv2.cvtColor(P, cv2.COLOR_RGB2GRAY).astype(np.float32))
        if L is not None:
            T = np.stack(L, 1)                                         # columns t1, t2 (x, y)
            if abs(np.linalg.det(T)) > 50:
                c = np.linalg.solve(T, np.stack([xx - x, yy - y]).astype(np.float64))
                q = T @ (c - np.floor(c))                               # into one cell anchored at the patch centre
                qx = np.clip((q[0] + r - np.abs(T[0]).sum() / 2).astype(int), 0, 2 * r - 1)
                qy = np.clip((q[1] + r - np.abs(T[1]).sum() / 2).astype(int), 0, 2 * r - 1)
                ctrl[yy, xx] |= eP[qy, qx]
                rep = f'lattice {np.linalg.norm(L[0]) * px * 100:.0f}/{np.linalg.norm(L[1]) * px * 100:.0f} cm'
        if rep == 'none':
            for ax in (0, 1):                                          # a 1D period: slats (along x), courses (along y)
                prof = eP.astype(np.float32).mean(ax)
                prof -= prof.mean()
                ac = np.correlate(prof, prof, 'full')[len(prof) - 1:]
                ac /= max(ac[0], 1e-9)
                neg = np.nonzero(ac < 0)[0]                            # grain stays correlated at small lags:
                lo, hi = (int(neg[0]) if len(neg) else len(ac)), len(ac) // 2   # look past the first zero crossing
                if hi > lo + 2 and ac[lo:hi].max() > 0.35:
                    per = lo + int(np.argmax(ac[lo:hi]))
                    if ax == 0:
                        ctrl[yy, xx] |= eP[r, np.clip((xx - x) % per + r - per // 2, 0, 2 * r - 1)]
                    else:
                        ctrl[yy, xx] |= eP[np.clip((yy - y) % per + r - per // 2, 0, 2 * r - 1), r]
                    rep = f'{"x" if ax == 0 else "y"}-period {per * px * 100:.1f} cm'
                    break
    return ctrl, f'{n_lines} lines, {rep}'
def hole_mask(S, px, rng, kind=None):
    """what removed furniture leaves unseen on a plane image (S x S, px m/px): 1-3 footprints (floor: rotated
    rectangles 0.4-1.2 m; wall: bands from the bottom edge), sometimes a free-form stroke, plus a 5 cm contact-shadow
    band; 8-50 % of the image"""
    kind = kind or ('wall' if rng.random() < 0.5 else 'floor')
    for _ in range(20):
        m = np.zeros((S, S), np.uint8)
        for _ in range(rng.integers(1, 4)):
            if kind == 'wall':                                         # at most most of the image (fine px: big in pixels)
                w, h = min(rng.uniform(0.4, 1.3) / px, 0.7 * S), min(rng.uniform(0.3, 0.9) / px, 0.6 * S)
                x0 = rng.uniform(-0.2 * w, S - 0.8 * w)
                y0 = S - h + rng.uniform(-0.1, 0.25) * S
                cv2.rectangle(m, (int(x0), int(y0)), (int(x0 + w), int(y0 + h)), 1, -1)
            else:
                w, h = min(rng.uniform(0.4, 1.2) / px, 0.7 * S), min(rng.uniform(0.4, 0.75) / px, 0.6 * S)
                box = cv2.boxPoints(((rng.uniform(0.2, 0.8) * S, rng.uniform(0.2, 0.8) * S), (w, h), rng.uniform(0, 180)))
                cv2.fillPoly(m, [box.astype(np.int32)], 1)
        if rng.random() < 0.3:                                         # a chair's legs / a bag: a thick stroke
            pts = (rng.uniform(0.1, 0.9, (rng.integers(3, 7), 2)) * S).astype(np.int32)
            cv2.polylines(m, [pts], False, 1, max(1, int(min(rng.uniform(0.05, 0.2) / px, 0.15 * S))))
        k = int(0.05 / px) | 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        if 0.08 < m.mean() < 0.5:
            return m.astype(bool)
    return m.astype(bool)
def smooth_fill(img, hole, known=None, margin=600):
    """the hole's neighbourhood only (its box + margin px): the light far away does not reach it anyway"""
    if not hole.any():
        return img.copy()
    ys, xs = np.nonzero(hole)
    y0, y1 = max(0, ys.min() - margin), min(hole.shape[0], ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(hole.shape[1], xs.max() + margin + 1)
    if (y1 - y0) * (x1 - x0) < 0.8 * hole.size:
        out = img.copy()
        kn = None if known is None else known[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = _smooth_fill(img[y0:y1, x0:x1], hole[y0:y1, x0:x1], kn)
        return out
    return _smooth_fill(img, hole, known)
def _smooth_fill(img, hole, known=None):
    """the fallback: the seen surroundings' light continued into the hole (normalised convolution), no detail"""
    have = (known if known is not None else ~hole).astype(np.float32)   # never the black of other holes
    f = img.astype(np.float32)
    out = f.copy()
    todo = hole.copy()
    H, W = hole.shape
    for sig in (4, 16, 64, 256):
        q = max(1, sig // 4)                            # wide blurs on a reduced image (sigma 4 there): same light, far less work
        if q > 1:
            sh = (max(1, W // q), max(1, H // q))
            fs = cv2.resize(f * have[..., None], sh, interpolation=cv2.INTER_AREA); hs = cv2.resize(have, sh, interpolation=cv2.INTER_AREA)
            num = cv2.resize(cv2.GaussianBlur(fs, (0, 0), 4), (W, H), interpolation=cv2.INTER_LINEAR)
            den = cv2.resize(cv2.GaussianBlur(hs, (0, 0), 4), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        else:
            num = cv2.GaussianBlur(f * have[..., None], (0, 0), sig)
            den = cv2.GaussianBlur(have, (0, 0), sig)[..., None]
        est = num / np.maximum(den, 1e-4)
        take = todo & (den[..., 0] > 0.02)
        out[take] = est[take]
        todo &= ~take
        if not todo.any():
            break
    if todo.any():                                     # far from anything seen: the surface's mean colour, never black
        src = (known if known is not None else ~hole)
        out[todo] = f[src].mean(0) if src.any() else 128
    return np.clip(out, 0, 255).astype(np.uint8)


SHRINK, MARGIN = 0.015, 0.012
EDGE, PROUD = 0.004, 0.003
HELD, HELD_CELL, HELD_NEAR = 0.25, 0.05, 0.10
def boxes(fixtures, centres, colours_at):
    """(mask of the scan's triangles the shapes replace, [(vertices, faces, colours)] of the shapes, the fixtures left out
    with no scan under them). `centres`: the scan's triangle centres; `colours_at(points)`: sRGB 0-255 colours for points
    (the scan's nearest)."""
    gone, added, unheld = np.zeros(len(centres), bool), [], []
    for fixture in fixtures:
        centre, normal, along, up = (np.array(fixture[key], float) for key in ('centre', 'normal', 'along', 'up'))
        width, height = (max(side - SHRINK, 0.02) for side in fixture['size'])
        stand = fixture['stand']
        relative = centres - centre
        flat = np.c_[relative @ along + width / 2, relative @ up + height / 2]
        under = (flat >= 0).all(1) & (flat < [width, height]).all(1) & (np.abs(relative @ normal) < HELD_NEAR)
        cells = np.ceil(width / HELD_CELL) * np.ceil(height / HELD_CELL)
        if len(np.unique(np.floor(flat[under] / HELD_CELL).astype(int), axis=0)) < HELD * cells:
            unheld.append(fixture)
            continue
        gone |= (np.abs(relative @ along) < width / 2 + EDGE) & (np.abs(relative @ up) < height / 2 + EDGE) \
            & (relative @ normal > PROUD) & (relative @ normal < stand + MARGIN)       # only what stands out: the wall stays, no hole round it
        corners = np.array([[sa * width / 2, sb * height / 2] for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        back = centre + corners[:, :1] * along + corners[:, 1:] * up
        front = back + stand * normal
        vertices = np.vstack([back, front])
        faces = [[4, 5, 6], [4, 6, 7]]                                    # the face, then the four sides
        for i in range(4):
            j = (i + 1) % 4
            faces += [[i, j, 4 + j], [i, 4 + j, 4 + i]]
        faces = np.array(faces)
        outward = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
        middle = vertices.mean(0)
        flip = (outward * (vertices[faces].mean(1) - middle)).sum(1) < 0   # every face looking out of the box
        faces[flip] = faces[flip][:, ::-1]
        added.append((vertices, faces, colours_at(vertices)))
    return gone, added, unheld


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
def built_in(instances, floor):
    """{name: reason (Korean, shown in the viewer)} for the pieces of `instances` (transforms.json of the scene) that
    are part of the room: fixtures, what hangs on a wall (a television does too, but is furniture), thin panels, and
    whatever a fixture sits in or on (the cabinet under a sink, the washing machine under a hob)."""
    fixed, boxes = {}, {}
    for instance in instances:
        name, size, box = instance['file_identifier'], np.array(instance['gt_scales']), np.array(instance['obj_pose_world'])
        boxes[name] = (box, size, instance['category'])
        if instance['category'] in FIXTURES and instance['category'] not in FREE:
            fixed[name] = '설비'
        elif instance['category'] not in ('television', 'item') and box[2, 3] - size[1] / 2 - floor > HANGS:   # a suitcase on a wardrobe hangs on nothing
            fixed[name] = '벽에 달린 것'
        elif instance['category'] not in ('television', 'item') and size.min() < PANEL:
            fixed[name] = '얇은 판 (문짝·거울)'
    for name, (box, size, category) in boxes.items():       # a sink with a piece under it is the worktop's
        if category != 'sink' or name in fixed:
            continue
        for other, (below, extent, _) in boxes.items():
            local = (box[:3, 3] - below[:3, 3]) @ below[:3, :3]
            if other != name and abs(local[0]) <= extent[0] / 2 + 0.05 and abs(local[2]) <= extent[2] / 2 + 0.05 and local[1] > 0:
                fixed[name] = '조리대에 붙은 싱크'
                break
    for name, (box, size, _) in boxes.items():
        if name in fixed:
            continue
        for other, (fixture, extent, category) in boxes.items():
            if other == name or category not in FIXTURES or other not in fixed:   # what a fixture left in the room holds
                continue
            local = (fixture[:3, 3] - box[:3, 3]) @ box[:3, :3]              # the fixture's centre in this piece's box axes
            over = abs(local[0]) <= size[0] / 2 + 0.05 and abs(local[2]) <= size[2] / 2 + 0.05
            touching = local[1] - extent[1] / 2 <= size[1] / 2 + 0.15 and local[1] + extent[1] / 2 >= -size[1] / 2
            if over and touching:
                fixed[name] = f"{other.rsplit('_', 1)[0]} 설비가 붙어 있음"
                break
    return fixed


def split_long(vertices, triangles, colours, longest, keep=None):
    """Every edge longer than `longest` (metres) cut at its middle until none is, the faces round it split to match
    (one, two or three of its edges cut: 2, 3 or 4 triangles), so no crack opens. The atlas gives each triangle the same
    10 x 10 texels whatever its size, and quadric decimation leaves a flat wall in triangles up to a metre long: a few
    With `keep` (vertices, triangles -> a mask of faces), an edge only kept faces share is left; one they share with
    another face is cut on both sides as any other."""
    for _ in range(12):
        edges = np.sort(np.stack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], 1).reshape(-1, 2), 1)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1, 3)
        cut = np.linalg.norm(vertices[unique[:, 0]] - vertices[unique[:, 1]], axis=1) > longest
        if keep is not None:
            cut &= np.bincount(inverse[~keep(vertices, triangles)].ravel(), minlength=len(unique)) > 0
        if not cut.any():
            break
        middle = np.full(len(unique), -1)
        middle[cut] = len(vertices) + np.arange(cut.sum())
        vertices = np.concatenate([vertices, (vertices[unique[cut, 0]] + vertices[unique[cut, 1]]) / 2])
        colours = np.concatenate([colours, (colours[unique[cut, 0]] + colours[unique[cut, 1]]) / 2])
        m = middle[inverse]                                       # T x 3: the middle of edge (0,1), (1,2), (2,0), or -1
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        out = [triangles[(m < 0).all(1)]]
        for turn in range(3):                                     # the corner order that puts the cut edges first
            ta, tb, tc = [(a, b, c), (b, c, a), (c, a, b)][turn]
            mab, mbc, mca = m[:, turn], m[:, (turn + 1) % 3], m[:, (turn + 2) % 3]
            one = (mab >= 0) & (mbc < 0) & (mca < 0)
            out += [np.stack([ta, mab, tc], 1)[one], np.stack([mab, tb, tc], 1)[one]]
            two = (mab >= 0) & (mbc >= 0) & (mca < 0)
            out += [np.stack([ta, mab, tc], 1)[two], np.stack([mab, tb, mbc], 1)[two], np.stack([mab, mbc, tc], 1)[two]]
        three = (m >= 0).all(1)
        out += [np.stack([a, m[:, 0], m[:, 2]], 1)[three], np.stack([m[:, 0], b, m[:, 1]], 1)[three],
                np.stack([m[:, 2], m[:, 1], c], 1)[three], np.stack([m[:, 0], m[:, 1], m[:, 2]], 1)[three]]
        triangles = np.concatenate(out)
    return vertices, triangles, colours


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
