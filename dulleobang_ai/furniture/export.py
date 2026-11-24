"""The piece's GLB model, its collision box and its JSON record in the app's frame, and the self-check of what is
written.
"""
from pathlib import Path
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import re
import struct
import sys
import time

import numpy as np

from . import core as errors, core as geometry, export as self_check
from .core import INVALID_ARTIFACT, RECONSTRUCTION_FAILED, SCALE_UNRELIABLE, FurnitureError


try:                                    # a missing numpy must end as exit 2 (checker broke), never as exit 1
    import numpy as np
except Exception as _error:             # noqa: BLE001  (tests/test_furniture_self_check.py runs the CLI without site-packages)
    np, IMPORT_ERROR = None, _error
else:
    IMPORT_ERROR = None
BACKEND_RULES = 'dulleobang-backend c798b05'
EXIT_OK, EXIT_PROBLEMS, EXIT_BROKE = 0, 1, 2
MODEL_FILE, COLLISION_FILE, FURNITURE_FILE, REPORT_FILE = 'model.glb', 'collision.glb', 'furniture.json', 'self_check.json'
ROLES = (('MODEL', MODEL_FILE), ('COLLISION', COLLISION_FILE))
GLB_CONTENT_TYPE, GLB_FORMAT = 'model/gltf-binary', 'GLB_V2'             # ArtifactPolicy.java:22-31 for MODEL and COLLISION
RESULT_TYPE = 'FURNITURE_RECONSTRUCTION'
RESULT_KEYS = ('dimensions', 'boundingBox', 'quality')                  # furniture.json, exactly (V9)
UNLIT = 'KHR_materials_unlit'
MAX_PIXELS = 40_000_000                 # GlbTextureValidator.java:59
MAX_COLLISION_TRIANGLES = 200_000       # GlbValidator.java:50
TOLERANCE = 0.001                       # GlbAccessorReader.java:105-106, GlbBoundsValidator.java:45-46, BoundsValidator.java:18-19
OWN_TOLERANCE = 1e-4                    # what our writer must reach: ten times inside the backend's
TYPED_TOLERANCE = 1e-5
SIDE_RANGE = (0.03, 4.0)
MODEL_BYTES, COLLISION_BYTES = 256 << 20, 64 << 20       # ArtifactPolicy.java:32-35
ADVICE_MODEL_BYTES = 32 << 20           # complete decodes every GLB whole under -Xmx768m (FINDINGS.md): keep MODEL to tens of MB
ADVICE_TRIANGLES = 80_000               # MODEL_FACES default: about 2 MB with colours
ADVICE_TEXTURE_SIDE = 2048              # a later texture atlas stays within 2048 x 2048
SIZES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
TYPES = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
DTYPES = {5120: '<i1', 5121: '<u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
GLB_MAGIC, JSON_CHUNK, BIN_CHUNK = 0x46546C67, 0x4E4F534A, 0x004E4942
STRING_LIMIT = 10_485_760               # StrictJson.java:22
DEPTH_LIMIT = 100                       # StrictJson.java:21
SCALE_SOURCES = ('AR_TRACKING', 'MANUAL_REFERENCE')
CONTENT_TYPES = ('image/jpeg', 'image/png', 'application/json', 'model/gltf-binary', 'application/octet-stream', 'application/zip')
FORMATS = ('JPEG', 'PNG', 'CAMERA_JSON_V1', 'ROOM_GEOMETRY_V1', 'DULLEOBANG_GS_PLY_V1', 'GLB_V2', 'DEPTH_PNG_U16_MM_V1',
           'CONFIDENCE_PNG_U8_V1', 'ROOMPLAN_JSON', 'ROOMPLAN_STRUCTURE_V1', 'CAPTURE_ZIP_V1')
ASSET_FIELDS = ('fileId', 'contentType', 'byteSize', 'sha256', 'format')
ASSET_OPTIONAL = ('url', 'urlExpiresAt')
WARNINGS_LIMIT, WARNING_LENGTH = 30, 120
UUID_FORM = re.compile(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z')
SHA256_FORM = re.compile(r'[0-9a-f]{64}\Z')
DATE_TIME_FORM = re.compile(r'\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})\Z')      # RFC 3339
UPPER_SNAKE = re.compile(r'[A-Z][A-Z0-9]*(_[A-Z0-9]+)*\Z')
NUMBER_TEXT = re.compile(r'\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*\Z')
class Reject(Exception):
    """The backend would refuse the file or body with `code` (a 422 code)."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
class CheckerError(Exception):
    """The checker cannot decide (a library is missing, a file cannot be read): exit 2, never a verdict on the files."""
def _require(condition, message, code='INVALID_ARTIFACT'):
    if not condition:
        raise Reject(code, message)
def _int(value, what):
    """GlbContainerReader.integer (:49-52): a JSON integer literal within int32 (2.0 is not one)."""
    _require(type(value) is int and -2 ** 31 <= value < 2 ** 31, f'{what} must be a JSON integer')
    return value
def _index(value, values, what):
    """GlbContainerReader.index (:54-58)."""
    index = _int(value, what)
    _require(isinstance(values, list) and 0 <= index < len(values), f'{what} {index} out of range')
    return index
def _number(value):
    """A finite JSON number (true and false are not numbers)."""
    return type(value) in (int, float) and math.isfinite(value)
def _as_double(value):
    """Jackson's JsonNode.asDouble(): a number as it is, true 1, a numeric string parsed, anything else (missing too) 0."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if type(value) in (int, float):
        return float(value)
    if isinstance(value, str) and NUMBER_TEXT.match(value):
        return float(value)
    return 0.0
def _strict_json(raw):
    """StrictJson.parse (common/json/StrictJson.java:15-57): strict UTF-8 (no BOM), no duplicate keys, nesting depth at
    most 100, strings at most 10,485,760 characters, finite numbers only, nothing after the value but whitespace."""
    text = bytes(raw).decode('utf-8')                    # strict: malformed input raises

    def pairs(items):
        keys = [key for key, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError('duplicate key')
        return dict(items)

    def constant(name):
        raise ValueError(f'{name} is not JSON')

    value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)

    def walk(node, depth):
        if isinstance(node, (dict, list)):
            if depth > DEPTH_LIMIT:
                raise ValueError(f'nesting deeper than {DEPTH_LIMIT}')
            for key, child in (node.items() if isinstance(node, dict) else enumerate(node)):
                if isinstance(key, str) and len(key) > STRING_LIMIT:
                    raise ValueError('key too long')
                walk(child, depth + 1)
        elif isinstance(node, float) and not math.isfinite(node):
            raise ValueError('non-finite number')          # 1e400 parses to inf
        elif isinstance(node, str) and len(node) > STRING_LIMIT:
            raise ValueError('string too long')

    walk(value, 1)
    return value
def _read(binary, start, stride, count, dtype, width):
    """`count` elements of `width` components of `dtype` at `start`, `stride` bytes apart, copied out of `binary`."""
    itemsize = np.dtype(dtype).itemsize
    return np.ndarray((count, width), dtype=dtype, buffer=binary, offset=start, strides=(stride, itemsize)).copy()
def glb_parts(raw):
    """(document, BIN bytes) of a GLB whose container check_glb() accepted."""
    raw = bytes(raw)
    length = struct.unpack_from('<I', raw, 12)[0]
    document = json.loads(raw[20:20 + length].rstrip(b'\0 ').decode('utf-8'))
    rest = raw[20 + length:]
    return document, (rest[8:8 + struct.unpack_from('<I', rest, 0)[0]] if len(rest) >= 8 else b'')
def _extensions(doc, collision):
    """GlbExtensions.validate (:24-58) with room = false: MODEL may use KHR_materials_unlit only, only on a material
    and only with an empty value; COLLISION may use no extension. The walk covers every object, extras included."""
    for key in ('extensionsUsed', 'extensionsRequired'):
        values = doc.get(key)
        _require(values is None or isinstance(values, list), f'{key} must be an array')
        for value in values or []:
            _require(isinstance(value, str) and not collision and value == UNLIT,
                     f'{key} lists {value!r}' + (' (COLLISION allows none)' if collision else f' (only {UNLIT})'))
    materials = doc.get('materials')
    allowed = set(map(id, materials)) if not collision and isinstance(materials, list) else set()

    def walk(value, where):
        if isinstance(value, dict):
            extensions = value.get('extensions')
            if 'extensions' in value and isinstance(extensions, (dict, list)) and len(extensions):
                _require(id(value) in allowed, f'extension object at {where} (only a material may carry one)')
                _require(isinstance(extensions, dict) and len(extensions) == 1 and UNLIT in extensions,
                         f'{where}.extensions must be exactly {{"{UNLIT}": {{}}}}')
                _require(extensions[UNLIT] == {}, f'{where}.extensions.{UNLIT} must be an empty object')
            for key, child in value.items():
                walk(child, f'{where}.{key}')
        elif isinstance(value, list):
            for number, child in enumerate(value):
                walk(child, f'{where}[{number}]')

    walk(doc, '$')
def _transform(node, where):
    """GlbNodeTransform.transform (:32-65): the local transform as a column-major 4 x 4 (a list of 16)."""
    _require(not ('matrix' in node and any(key in node for key in ('translation', 'rotation', 'scale'))),
             f'{where}: matrix and TRS together')

    def vector(name, default):
        if name not in node:
            return [float(x) for x in default]
        value = node[name]
        _require(isinstance(value, list) and len(value) == len(default) and all(_number(x) for x in value),
                 f'{where}.{name} must be {len(default)} finite numbers')
        return [float(x) for x in value]

    if 'matrix' in node:
        m = vector('matrix', [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
        _require(all(abs(m[n] - (1 if n == 15 else 0)) <= 1e-6 for n in (3, 7, 11, 15)), f'{where}.matrix is not affine')
        return np.array(m)
    t, s = vector('translation', (0, 0, 0)), vector('scale', (1, 1, 1))
    x, y, z, w = vector('rotation', (0, 0, 0, 1))
    _require(abs(math.sqrt(x * x + y * y + z * z + w * w) - 1) <= 1e-4, f'{where}.rotation is not a unit quaternion',
             'INVALID_ROTATION')
    return np.array([(1 - 2 * y * y - 2 * z * z) * s[0], (2 * x * y + 2 * z * w) * s[0], (2 * x * z - 2 * y * w) * s[0], 0,
                     (2 * x * y - 2 * z * w) * s[1], (1 - 2 * x * x - 2 * z * z) * s[1], (2 * y * z + 2 * x * w) * s[1], 0,
                     (2 * x * z + 2 * y * w) * s[2], (2 * y * z - 2 * x * w) * s[2], (1 - 2 * x * x - 2 * y * y) * s[2], 0,
                     t[0], t[1], t[2], 1])
def _identity(m):
    """GlbNodeTransform.identity (:14-18): every entry within 1e-6 of the identity's."""
    return bool(np.all(np.abs(np.asarray(m, float) - np.eye(4).ravel()) <= 1e-6))
def _image(raw, mime, where):
    """GlbTextureValidator (:45-63) with Pillow standing in for Java ImageIO (the backend runs eclipse-temurin:21-jre,
    Dockerfile:7): the bytes' own format must be the mimeType's, at most 40,000,000 px, and they must decode in full.
    Java decodes the CMYK JPEG that Pillow writes, and so does Pillow (the real harness accepted it)."""
    try:
        from PIL import Image
    except Exception as error:          # noqa: BLE001  the image cannot be judged without Pillow: the checker broke
        raise CheckerError(f'Pillow does not import ({error!r}), needed for {where}')
    try:
        with Image.open(io.BytesIO(raw)) as picture:
            kind = picture.format
            _require(kind in ('PNG', 'JPEG', 'MPO'), f'{where}: not a PNG or JPEG ({kind})')
            _require((kind == 'PNG') == (mime == 'image/png'), f'{where}: the bytes are {kind}, mimeType says {mime}')
            w, h = picture.size
            _require(w > 0 and h > 0 and w * h <= MAX_PIXELS, f'{where}: {w} x {h} = {w * h:,} px > {MAX_PIXELS:,}')
            picture.load()
            return dict(mime=mime, width=w, height=h, bytes=len(raw), mode=picture.mode)
    except Reject:
        raise
    except Exception as error:          # noqa: BLE001  ImageIO's failures are the backend's INVALID_ARTIFACT too
        raise Reject('INVALID_ARTIFACT', f'{where}: does not decode ({error})')
def check_glb(raw, collision, box=None):
    """GlbValidator.validate(raw, collision, box) (space/validation/GlbValidator.java:20-59), in its order. `box` is
    the boundingBox the MODEL's world AABB must match (None: no bounds check, as for COLLISION).

    Returns dict(code, message, stats): code None when the backend would accept the file, else the 422 code it would
    give. stats: bytes, triangles, world_min / world_max (every POSITION value of every visited mesh node),
    bounds_error_m, images. Like GlbValidator.java:56-57 any other exception is INVALID_ARTIFACT, and stats['exception']
    then names it: for a file our own writer made that means a bug of this checker, which check_files() reports as
    such. A CheckerError (Pillow missing) is raised, never turned into a verdict."""
    stats = {}
    try:
        _check(bytes(raw), bool(collision), box, stats)
        return dict(code=None, message='ok', stats=stats)
    except Reject as error:
        return dict(code=error.code, message=str(error), stats=stats)
    except CheckerError:
        raise
    except Exception as error:          # noqa: BLE001  GlbValidator.java:56-57
        stats['exception'] = f'{type(error).__name__}: {error}'
        return dict(code='INVALID_ARTIFACT', message=f'the check raised {type(error).__name__}: {error}', stats=stats)
def _check(raw, collision, box, stats):
    # container: GlbContainerReader.read (:11-47)
    _require(len(raw) >= 20 and raw[:4] == b'glTF', 'not a GLB (magic)')
    version, length, json_length, json_type = struct.unpack_from('<IIII', raw, 4)
    _require(version == 2 and length == len(raw), 'GLB version 2 with the file length in its header')
    _require(0 < json_length <= len(raw) - 20 and json_length % 4 == 0 and json_type == JSON_CHUNK,
             'the first chunk must be JSON, its length > 0 and a multiple of 4')
    try:
        doc = _strict_json(raw[20:20 + json_length].rstrip(b'\0 '))      # GlbContainerReader.java:23-25 trims NUL and space
    except Exception as error:          # noqa: BLE001  StrictJson: MALFORMED_JSON, which GlbValidator answers as INVALID_ARTIFACT
        raise Reject('INVALID_ARTIFACT', f'JSON chunk: {error}')
    rest = raw[20 + json_length:]
    binary = b''
    if rest:
        _require(len(rest) >= 8, 'bytes after the JSON chunk that are no chunk')
        size, kind = struct.unpack_from('<iI', rest, 0)
        _require(size >= 0 and size % 4 == 0 and kind == BIN_CHUNK and size == len(rest) - 8,
                 'the second chunk must be BIN, a multiple of 4, running to the end of the file (no third chunk)')
        binary = rest[8:]
    _require(isinstance(doc, dict) and isinstance(doc.get('asset'), dict) and doc['asset'].get('version') == '2.0',
             'asset.version must be "2.0"')
    for key in ('animations', 'skins'):
        _require(key not in doc or doc[key] in ([], {}), f'{key} must be absent or empty')
    _extensions(doc, collision)
    if collision:
        for key in ('images', 'textures', 'samplers'):
            _require(key not in doc or doc[key] in ([], {}), f'COLLISION must have no {key}')
    buffers = doc.get('buffers')
    _require(isinstance(buffers, list) and buffers and isinstance(buffers[0], dict) and 'uri' not in buffers[0],
             'one embedded buffer (no uri)')
    _require(len(buffers) == 1, 'exactly one buffer (more need EXT_meshopt_compression, room GLBs only)')
    size = _int(buffers[0].get('byteLength'), 'buffers[0].byteLength')
    _require(0 < size <= len(binary) <= size + 3, f'buffer byteLength {size} against a BIN chunk of {len(binary)} bytes')
    stats.update(bytes=len(raw), json_bytes=json_length, bin_bytes=len(binary))

    # buffer views and accessors: GlbAccessorReader (:18-42), GlbMeshoptValidator.view (:36-44)
    views, accessors = doc.get('bufferViews', []), doc.get('accessors', [])
    _require(isinstance(views, list) and isinstance(accessors, list), 'bufferViews and accessors must be arrays')
    for number, view in enumerate(views):
        where = f'bufferViews[{number}]'
        _require(isinstance(view, dict), f'{where} must be an object')
        index = _int(view['buffer'], f'{where}.buffer') if 'buffer' in view else 0
        offset = _int(view['byteOffset'], f'{where}.byteOffset') if 'byteOffset' in view else 0
        length = _int(view.get('byteLength'), f'{where}.byteLength')
        _require(index == 0 and offset >= 0 and length > 0 and offset + length <= size, f'{where} outside buffer 0')
        _require(not (isinstance(view.get('extensions'), dict) and view['extensions']), f'{where}: compressed view')
    for number, item in enumerate(accessors):
        where = f'accessors[{number}]'
        _require(isinstance(item, dict), f'{where} must be an object')
        _require('sparse' not in item, f'{where}: sparse')
        count, component = _int(item.get('count'), f'{where}.count'), _int(item.get('componentType'), f'{where}.componentType')
        _require(count > 0 and component in SIZES and isinstance(item.get('type'), str) and item['type'] in TYPES,
                 f'{where}: count, componentType or type')
        view = views[_index(item.get('bufferView'), views, f'{where}.bufferView')]
        element = SIZES[component] * TYPES[item['type']]
        stride = _int(view['byteStride'], f'{where} byteStride') if 'byteStride' in view else element
        offset = _int(item['byteOffset'], f'{where}.byteOffset') if 'byteOffset' in item else 0
        _require(stride >= element and offset >= 0 and offset + (count - 1) * stride + element <= view['byteLength'],
                 f'{where} runs past its buffer view')
        if component == 5126:
            values = _read(binary, view.get('byteOffset', 0) + offset, stride, count, '<f4', TYPES[item['type']])
            _require(np.isfinite(values).all(), f'{where}: non-finite float (NaN normals are the usual cause)')

    def values(index):
        item = accessors[index]
        view = views[item['bufferView']]
        dtype, cells = DTYPES[item['componentType']], TYPES[item['type']]
        stride = view.get('byteStride', SIZES[item['componentType']] * cells)
        return _read(binary, view.get('byteOffset', 0) + item.get('byteOffset', 0), stride, item['count'], dtype, cells)

    # meshes: GlbValidator (:25-50)
    meshes = doc.get('meshes')
    _require(isinstance(meshes, list) and meshes, 'no meshes')
    triangles, checked = 0, set()
    for m, mesh in enumerate(meshes):
        _require(isinstance(mesh, dict), f'meshes[{m}] must be an object')
        primitives = mesh.get('primitives')
        _require(isinstance(primitives, list) and primitives, f'meshes[{m}] has no primitives')
        for p, primitive in enumerate(primitives):
            where = f'meshes[{m}].primitives[{p}]'
            _require(isinstance(primitive, dict), f'{where} must be an object')
            _require(('mode' not in primitive or _int(primitive['mode'], f'{where}.mode') == 4)
                     and primitive.get('targets') in (None, [], {}) and isinstance(primitive.get('attributes'), dict),
                     f'{where}: triangles only (mode 4), no morph targets')
            for name, index in primitive['attributes'].items():
                _index(index, accessors, f'{where}.attributes.{name}')
            if 'material' in primitive:
                _index(primitive['material'], doc.get('materials', []), f'{where}.material')
            position = _index(primitive['attributes'].get('POSITION'), accessors, f'{where}.POSITION')
            item = accessors[position]
            if position not in checked:
                checked.add(position)
                _require(item.get('type') == 'VEC3' and item.get('componentType') == 5126, f'{where}: POSITION must be float32 VEC3')
                low, high = item.get('min'), item.get('max')
                _require(isinstance(low, list) and len(low) == 3 and isinstance(high, list) and len(high) == 3,
                         f'{where}: POSITION min / max missing')
                data = values(position).astype(np.float64)
                for axis in range(3):
                    _require(_number(low[axis]) and _number(high[axis]) and abs(low[axis] - data[:, axis].min()) <= TOLERANCE
                             and abs(high[axis] - data[:, axis].max()) <= TOLERANCE, f'{where}: POSITION min / max differ from the data')
            count = item['count']
            if 'indices' in primitive:
                index = _index(primitive['indices'], accessors, f'{where}.indices')
                order = accessors[index]
                _require(order.get('type') == 'SCALAR' and order.get('componentType') in (5121, 5123, 5125),
                         f'{where}: indices must be SCALAR u8 / u16 / u32')
                _require(int(values(index).max()) < count, f'{where}: an index >= the vertex count {count}')
                count = order['count']
            _require(count % 3 == 0, f'{where}: corner count not a multiple of 3')
            triangles += count // 3
    stats['triangles'] = triangles
    _require(not collision or triangles <= MAX_COLLISION_TRIANGLES, f'COLLISION has {triangles:,} triangles > {MAX_COLLISION_TRIANGLES:,}')

    # images: GlbTextureValidator (:19-66), room = false
    images = doc.get('images', [])
    _require(isinstance(images, list), 'images must be an array')
    stats['images'] = []
    for number, image in enumerate(images):
        where = f'images[{number}]'
        _require(isinstance(image, dict) and 'uri' not in image and image.get('mimeType') in ('image/png', 'image/jpeg'),
                 f'{where}: embedded PNG or JPEG only')
        view = views[_index(image.get('bufferView'), views, f'{where}.bufferView')]
        start = view.get('byteOffset', 0)
        stats['images'].append(_image(binary[start:start + view['byteLength']], image['mimeType'], where))

    # scene: GlbSceneValidator (:24-85), GlbBoundsValidator (:22-49)
    nodes = doc.get('nodes', [])
    _require(isinstance(nodes, list), 'nodes must be an array')
    seen = set()
    for number, node in enumerate(nodes):
        _require(isinstance(node, dict), f'nodes[{number}] must be an object')
        if 'name' in node and node['name'] != '':
            _require(isinstance(node['name'], str) and node['name'] not in seen, f'nodes[{number}].name must be a unique string')
            seen.add(node['name'])
    scenes = doc.get('scenes', [])
    scene = _index(doc['scene'], scenes, 'scene') if 'scene' in doc else 0
    _require(isinstance(scenes, list) and scene < len(scenes) and isinstance(scenes[scene], dict), 'no scene')
    roots = scenes[scene].get('nodes')
    _require(isinstance(roots, list) and roots, 'the scene has no root node')
    pending = []
    for root in roots:
        index = _index(root, nodes, 'scene root')
        _require(_identity(_transform(nodes[index], f'nodes[{index}]')), f'root nodes[{index}] has a transform (bake it into the vertices)')
        pending.append((index, np.eye(4).ravel()))
    visited, mesh_nodes = set(), 0
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    while pending:                      # a stack, like GlbSceneValidator's ArrayDeque push / pop
        index, parent = pending.pop()
        _require(index not in visited, f'nodes[{index}] reached twice')
        visited.add(index)
        node = nodes[index]
        _require('skin' not in node, f'nodes[{index}]: skin')
        local = _transform(node, f'nodes[{index}]')
        if collision and not _identity(local):
            raise Reject('COLLISION_TRANSFORM_NOT_BAKED', f'COLLISION nodes[{index}] has a transform')
        matrix = (np.asarray(parent).reshape(4, 4).T @ np.asarray(local).reshape(4, 4).T).T.ravel()   # column-major
        if 'mesh' in node:
            mesh = meshes[_index(node['mesh'], meshes, f'nodes[{index}].mesh')]
            mesh_nodes += 1
            m = np.asarray(matrix).reshape(4, 4).T
            for primitive in mesh['primitives']:
                world = values(primitive['attributes']['POSITION']).astype(np.float64) @ m[:3, :3].T + m[:3, 3]
                _require(box is None or np.isfinite(world).all(), 'non-finite world position')
                low, high = np.minimum(low, world.min(0)), np.maximum(high, world.max(0))
        children = node.get('children', [])
        _require(isinstance(children, list), f'nodes[{index}].children must be an array')
        for child in children:
            pending.append((_index(child, nodes, f'nodes[{index}].children'), matrix))
    stats.update(world_min=low.tolist(), world_max=high.tolist())
    if box is not None:
        ends = {end: box.get(end) if isinstance(box, dict) else None for end in ('min', 'max')}
        expected_low, expected_high = (np.array([_as_double(ends[end].get(axis) if isinstance(ends[end], dict) else None)
                                                 for axis in 'xyz']) for end in ('min', 'max'))
        error = (float(max(np.abs(low - expected_low).max(), np.abs(high - expected_high).max()))
                 if np.isfinite(low).all() else math.inf)
        stats['bounds_error_m'] = error
        _require(error <= TOLERANCE, f'MODEL AABB {np.round(low, 5).tolist()}..{np.round(high, 5).tolist()} is not the '
                                     f'boundingBox (largest gap {error:.6f} m)', 'MODEL_GEOMETRY_DIMENSION_MISMATCH')
    _require(mesh_nodes > 0, 'no node with a mesh in the scene')
def check_result(result, assets_required=True):
    """The complete body's rules that need no database: the FurnitureReconstructionResult schema (openapi.json:16388-
    16469; Dimensions :8806-8842, BoundingBox :8843-8873, Vector3, Quality :12116-12167, AssetRef :8906-8991;
    assets_required False lets modelAsset / collisionAsset be missing (furniture.json: the worker binds them after
    the upload, V9); given ones are checked all the same.

    Returns a list of (code, message): VALIDATION_FAILED for the schema, INVALID_BOUNDING_BOX for the box, and
    INVALID_ARTIFACT for what passes the schema but not ArtifactCheckService's equality with the registered metadata
    (ArtifactCheckService.java:52-54): a byteSize written as 2484.0, a fileId not in the grant's lower case, a
    contentType or format other than MODEL / COLLISION's."""
    problems = []

    def need(condition, message, code='VALIDATION_FAILED'):
        if not condition:
            problems.append((code, message))
        return bool(condition)

    if not need(isinstance(result, dict), 'the result must be an object'):
        return problems
    keys = {'type', 'modelAsset', 'collisionAsset', 'dimensions', 'boundingBox', 'quality'}
    need(set(result) <= keys, f'unknown keys {sorted(set(result) - keys)}')
    need(result.get('type') == RESULT_TYPE, f'type must be {RESULT_TYPE}')
    for name in ('modelAsset', 'collisionAsset'):
        if name not in result:
            need(not assets_required, f'{name} is required')
            continue
        _asset(result[name], name, need)
    dims, box, quality = result.get('dimensions'), result.get('boundingBox'), result.get('quality')
    dims_ok = need(isinstance(dims, dict) and set(dims) == {'width', 'height', 'depth'}
                   and all(_number(dims[k]) and 0.001 <= dims[k] <= 1000 for k in dims),
                   'dimensions: exactly width, height, depth, each in [0.001, 1000]')

    def vector(v):
        return isinstance(v, dict) and set(v) == {'x', 'y', 'z'} and all(_number(v[a]) and -1000 <= v[a] <= 1000 for a in 'xyz')

    box_ok = need(isinstance(box, dict) and set(box) == {'min', 'max'} and vector(box.get('min')) and vector(box.get('max')),
                  'boundingBox: exactly min and max, each exactly {x, y, z} in [-1000, 1000]')
    if need(isinstance(quality, dict) and set(quality) == {'scaleSource', 'estimatedScaleErrorM', 'warnings'},
            'quality: exactly scaleSource, estimatedScaleErrorM, warnings'):
        need(quality.get('scaleSource') in SCALE_SOURCES, f'quality.scaleSource must be one of {SCALE_SOURCES}')
        error = quality.get('estimatedScaleErrorM')
        need(error is None or (_number(error) and 0 <= error <= 100), 'quality.estimatedScaleErrorM: 0..100 or null')
        warnings = quality.get('warnings')
        need(isinstance(warnings, list) and len(warnings) <= WARNINGS_LIMIT
             and all(isinstance(t, str) and 1 <= len(t) <= WARNING_LENGTH for t in warnings),
             f'quality.warnings: at most {WARNINGS_LIMIT} strings of 1..{WARNING_LENGTH} characters')
    schema = [problem for problem in problems if problem[0] == 'VALIDATION_FAILED']
    if not schema and dims_ok and box_ok:
        w, h, d = dims['width'], dims['height'], dims['depth']
        expected = dict(min=dict(x=-w / 2, y=0.0, z=-d / 2), max=dict(x=w / 2, y=h, z=d / 2))
        gap = max(abs(_as_double(box[end][a]) - expected[end][a]) for end in ('min', 'max') for a in 'xyz')
        need(gap <= TOLERANCE, f'boundingBox is not (-w/2, 0, -d/2)..(w/2, h, d/2) of the dimensions (gap {gap:.6f} m)',
             'INVALID_BOUNDING_BOX')
    return problems
def _asset(ref, name, need):
    """One AssetRef (openapi.json:8906-8991) through `need`; the database-level equalities as INVALID_ARTIFACT."""
    if not need(isinstance(ref, dict), f'{name} must be an AssetRef object'):
        return
    need(set(ref) <= set(ASSET_FIELDS + ASSET_OPTIONAL) and set(ASSET_FIELDS) <= set(ref),
         f'{name}: exactly fileId, contentType, byteSize, sha256, format (and optionally url, urlExpiresAt)')
    file_id, size = ref.get('fileId'), ref.get('byteSize')
    need(isinstance(file_id, str) and UUID_FORM.match(file_id), f'{name}.fileId must be a UUID')
    need(ref.get('contentType') in CONTENT_TYPES, f'{name}.contentType is not in the enum')
    need(ref.get('format') in FORMATS, f'{name}.format is not in the enum')
    need(_number(size) and 1 <= size <= 2147483648 and float(size).is_integer(), f'{name}.byteSize must be an integer 1..2^31')
    need(isinstance(ref.get('sha256'), str) and SHA256_FORM.match(ref['sha256']), f'{name}.sha256 must be 64 lower-case hex digits')
    if 'url' in ref:
        need(isinstance(ref['url'], str) and ref['url'].startswith('https://') and not re.search(r'\s', ref['url']),
             f'{name}.url must match ^https://')
    if 'urlExpiresAt' in ref:
        need(ref['urlExpiresAt'] is None or (isinstance(ref['urlExpiresAt'], str) and DATE_TIME_FORM.match(ref['urlExpiresAt'])),
             f'{name}.urlExpiresAt must be a date-time or null')
    # they pass the schema but not ArtifactCheckService.java:52-54 (JsonNode equality with what was registered)
    need(size is None or type(size) is int, f'{name}.byteSize must be a JSON integer literal (2484, not 2484.0)', 'INVALID_ARTIFACT')
    need(not isinstance(file_id, str) or file_id == file_id.lower(), f'{name}.fileId exactly as the grant gave it (lower case)',
         'INVALID_ARTIFACT')
    need(ref.get('contentType') == GLB_CONTENT_TYPE and ref.get('format') == GLB_FORMAT,
         f'{name}: MODEL and COLLISION are {GLB_CONTENT_TYPE}, {GLB_FORMAT} (ArtifactPolicy.java:22-31)', 'INVALID_ARTIFACT')
def viewer_checks(raw):
    """Not backend rules, but files three.js (the app's viewer, README_app.md:453-461) would draw wrong: an attribute
    whose count is not POSITION's, the index 65535 in uint16 (255 in uint8) indices (WebGL 2 primitive restart), an
    integer COLOR_0 that is not normalised, texture / sampler / image references out of range; advice when
    KHR_materials_unlit is used but not listed in extensionsUsed. For a file check_glb() accepted.
    Returns (blocking, advisory) lists of messages."""
    doc, binary = glb_parts(raw)
    blocking, advisory = [], []
    accessors, views = doc.get('accessors', []), doc.get('bufferViews', [])
    for m, mesh in enumerate(doc.get('meshes', [])):
        for p, primitive in enumerate(mesh['primitives']):
            count = accessors[primitive['attributes']['POSITION']]['count']
            for name, index in primitive['attributes'].items():
                item = accessors[index]
                if item['count'] != count:
                    blocking.append(f'meshes[{m}].primitives[{p}].{name} has {item["count"]} values for {count} vertices')
                if name.startswith('COLOR_') and item['componentType'] in (5121, 5123) and item.get('normalized') is not True:
                    blocking.append(f'meshes[{m}].primitives[{p}].{name} is an integer colour without normalized: true')
            if 'indices' in primitive and accessors[primitive['indices']]['componentType'] in (5121, 5123):
                item = accessors[primitive['indices']]
                view = views[item['bufferView']]
                dtype = DTYPES[item['componentType']]
                order = _read(binary, view.get('byteOffset', 0) + item.get('byteOffset', 0),
                              view.get('byteStride', SIZES[item['componentType']]), item['count'], dtype, 1)
                restart = int(np.iinfo(np.dtype(dtype)).max)
                if (order == restart).any():
                    blocking.append(f'meshes[{m}].primitives[{p}]: index {restart} in {dtype} indices (WebGL 2 primitive restart)')

    def listed(key):
        value = doc.get(key, [])
        if not isinstance(value, list):
            blocking.append(f'{key} is not an array')
            return []
        return value

    textures, images, samplers = listed('textures'), listed('images'), listed('samplers')
    for t, texture in enumerate(textures):
        if not isinstance(texture, dict):
            blocking.append(f'textures[{t}] is not an object')
            continue
        source, sampler = texture.get('source', -1), texture.get('sampler', 0)
        image_ok = type(source) is int and 0 <= source < len(images)
        sampler_ok = 'sampler' not in texture or (type(sampler) is int and 0 <= sampler < len(samplers))
        if not (image_ok and sampler_ok):
            blocking.append(f'textures[{t}] points at a missing image or sampler')
    for k, material in enumerate(listed('materials')):
        if not isinstance(material, dict):
            blocking.append(f'materials[{k}] is not an object')
            continue
        pbr = material.get('pbrMetallicRoughness')
        info = pbr.get('baseColorTexture') if isinstance(pbr, dict) else None
        if info is not None and not (isinstance(info, dict) and type(info.get('index')) is int and 0 <= info['index'] < len(textures)):
            blocking.append(f'materials[{k}] points at a missing texture')
        extensions, used = material.get('extensions'), doc.get('extensionsUsed')
        if isinstance(extensions, dict) and UNLIT in extensions and not (isinstance(used, list) and UNLIT in used):
            advisory.append(f'materials[{k}] is unlit but extensionsUsed does not list {UNLIT}')
    return blocking, advisory
def file_entry(key, path, raw):
    """One entry of self_check.json's files[]: what ai_worker/publication.py describe_files() reads (key, role, path
    relative to OUTPUT, format) plus contentType, byteSize and sha256 as it will register them (:26-35)."""
    return dict(key=key, role=key, path=path, contentType=GLB_CONTENT_TYPE, format=GLB_FORMAT, byteSize=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())
def _dimensions(value):
    """(width, height, depth) floats from {width, height, depth} or a sequence of three, else None."""
    if isinstance(value, dict):
        value = [value.get(key) for key in ('width', 'height', 'depth')]
    try:
        out = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    return out if len(out) == 3 and all(math.isfinite(x) for x in out) else None
@contextlib.contextmanager
def _guard(report, what):
    """Any exception in a check of ours is the checker's fault, not the files': it goes to checkerErrors (exit 2)."""
    try:
        yield
    except Exception as error:          # noqa: BLE001
        report['checkerErrors'].append(f'{what}: {type(error).__name__}: {error}')
def check_files(model, collision, furniture, expected_dimensions=None):
    """Every check on the three outputs given as bytes (None: the file is missing): model.glb, collision.glb and
    furniture.json's raw bytes. expected_dimensions: (width, height, depth) or {width, height, depth} that S12 decided,
    for check #17 (None skips it). Returns the report (check_output() adds files[])."""
    report = dict(ok=False, backendRules=BACKEND_RULES, problems=[], own=[], advice=[], checkerErrors=[],
                  modelBoundsErrorM=None, modelTriangles=None, collisionTriangles=None, dimensions=None)
    problems, own, advice = [], report['own'], report['advice']

    document = result = None
    if furniture is None:
        own.append(f'{FURNITURE_FILE} is missing')
    else:
        try:
            document = _strict_json(furniture)
        except Exception as error:      # noqa: BLE001  the worker could not send it as it is
            own.append(f'{FURNITURE_FILE} is not strict JSON: {error}')
    if document is not None:
        if not isinstance(document, dict) or set(document) != set(RESULT_KEYS):
            found = sorted(document) if isinstance(document, dict) else type(document).__name__
            own.append(f'{FURNITURE_FILE} must hold exactly {list(RESULT_KEYS)} (V9), it holds {found}')
        # the body exactly as the worker builds it (WORKER_NOTE_KO.md section 14: {"type": ..., **doc})
        result = {'type': RESULT_TYPE, **document} if isinstance(document, dict) else document
    box = None
    if result is not None:
        box = result.get('boundingBox') if isinstance(result, dict) else None
        if not isinstance(box, dict):    # the schema fails it below; the bounds check must not pass by accident
            box = dict(min=dict(x=0, y=0, z=0), max=dict(x=0, y=0, z=0))

    found = {}
    for name, raw, limit, is_collision in (('MODEL', model, MODEL_BYTES, False), ('COLLISION', collision, COLLISION_BYTES, True)):
        if raw is None:
            problems.append(('INVALID_ARTIFACT', f'{name}: {MODEL_FILE if name == "MODEL" else COLLISION_FILE} is missing'))
            continue
        if len(raw) > limit:
            problems.append(('INVALID_ARTIFACT', f'{name}: {len(raw):,} bytes > {limit >> 20} MiB'))
        try:
            found[name] = check_glb(raw, collision=is_collision, box=None if is_collision else box)
        except CheckerError as error:
            report['checkerErrors'].append(f'{name}: {error}')
            continue
        if found[name]['code']:
            problems.append((found[name]['code'], f"{name}: {found[name]['message']}"))
        if 'exception' in found[name]['stats']:
            report['checkerErrors'].append(f"{name}: the backend mirror raised {found[name]['stats']['exception']}")
    if result is not None:
        with _guard(report, 'the body check'):
            problems += check_result(result, assets_required=False)
    report['problems'] = [dict(code=code, message=message) for code, message in problems]

    model_ok = 'MODEL' in found and not found['MODEL']['code']
    collision_ok = 'COLLISION' in found and not found['COLLISION']['code']
    with _guard(report, 'the own checks'):
        if model_ok:
            stats = found['MODEL']['stats']
            report['modelTriangles'] = stats.get('triangles')
            error = stats.get('bounds_error_m')
            report['modelBoundsErrorM'] = error if error is not None and math.isfinite(error) else None
            if error is not None and error > OWN_TOLERANCE:                                            # 13
                own.append(f"MODEL AABB within the backend's 1 mm but {error * 1000:.3f} mm off boundingBox (ours: "
                           f'{OWN_TOLERANCE * 1000:g} mm): write the box from the float32 bounds')
        if collision_ok:
            report['collisionTriangles'] = found['COLLISION']['stats'].get('triangles')
        corners = _box_corners(box)
        if collision_ok and corners is not None:                                                       # 14
            low, high = (np.array(found['COLLISION']['stats'][key], float) for key in ('world_min', 'world_max'))
            if not (np.isfinite(low).all() and (low >= corners[0] - OWN_TOLERANCE).all() and (high <= corners[1] + OWN_TOLERANCE).all()):
                own.append(f'COLLISION {np.round(low, 5).tolist()}..{np.round(high, 5).tolist()} reaches outside boundingBox')
        for name, raw, ok in (('MODEL', model, model_ok), ('COLLISION', collision, collision_ok)):   # 15
            if ok:
                blocking, advisory = viewer_checks(raw)
                own.extend(f'{name}: {text}' for text in blocking)
                advice.extend(f'{name}: {text}' for text in advisory)
        dims = _dimensions(result.get('dimensions')) if isinstance(result, dict) else None
        if dims is not None:
            report['dimensions'] = dict(zip(('width', 'height', 'depth'), dims))
            for side_name, side in zip(('width', 'height', 'depth'), dims):                          # 16
                if not SIDE_RANGE[0] <= side <= SIDE_RANGE[1]:
                    own.append(f'{side_name} {side:.6f} m is outside {SIDE_RANGE[0]}-{SIDE_RANGE[1]} m')
        if expected_dimensions is not None:                                                            # 17
            expected = _dimensions(expected_dimensions)
            if expected is None:
                raise ValueError(f'expected_dimensions {expected_dimensions!r} is not three numbers')
            written = [('furniture.json dimensions', dims)]
            if model_ok and np.isfinite(found['MODEL']['stats']['world_min']).all():
                stats = found['MODEL']['stats']
                written.append(('the MODEL AABB', (np.array(stats['world_max']) - np.array(stats['world_min'])).tolist()))
            for what, values in written:
                if values is None:
                    continue
                gap = max(abs(a - b) for a, b in zip(values, expected))
                if gap > TYPED_TOLERANCE:
                    own.append(f'{what} {[round(v, 6) for v in values]} differ from the decided {[round(v, 6) for v in expected]} '
                               f'by {gap:.2e} m (at most {TYPED_TOLERANCE:g})')

    with _guard(report, 'the advice'):
        if model is not None and len(model) > ADVICE_MODEL_BYTES:
            advice.append(f'MODEL is {len(model) / 2 ** 20:.1f} MiB; complete decodes it whole under -Xmx768m')
        if (report['modelTriangles'] or 0) > ADVICE_TRIANGLES:
            advice.append(f"MODEL has {report['modelTriangles']:,} triangles, more than the {ADVICE_TRIANGLES:,} budget")
        if model_ok:
            for image in found['MODEL']['stats'].get('images', []):
                if max(image['width'], image['height']) > ADVICE_TEXTURE_SIDE:
                    advice.append(f"MODEL texture {image['width']} x {image['height']} is over {ADVICE_TEXTURE_SIDE} px a side")
        quality = result.get('quality') if isinstance(result, dict) else None
        if isinstance(quality, dict):
            if quality.get('estimatedScaleErrorM') == 0:
                advice.append('estimatedScaleErrorM is 0: an unknown error is null, not 0 (openapi.json:12118)')
            codes = quality.get('warnings')
            if isinstance(codes, list):
                odd = [code for code in codes if not (isinstance(code, str) and UPPER_SNAKE.match(code))]
                if odd:
                    advice.append(f'warnings that are not UPPER_SNAKE codes: {odd[:5]}')
    report['ok'] = not report['problems'] and not own and not report['checkerErrors']
    return report
def _box_corners(box):
    """(min, max) arrays of a well-formed boundingBox, else None."""
    try:
        corners = [np.array([float(box[end][axis]) for axis in 'xyz']) for end in ('min', 'max')]
    except (TypeError, KeyError, ValueError):
        return None
    return corners if all(np.isfinite(c).all() for c in corners) else None
def check_output(folder, expected_dimensions=None, write=False):
    """check_files() on folder/model.glb, collision.glb and furniture.json, with files[] (file_entry() of each GLB
    present, paths relative to `folder`) added. write True also stores the report as folder/self_check.json
    (written to a temporary name, then renamed). Unreadable files raise (the caller cannot decide either)."""
    folder = Path(folder)

    def read(name):
        path = folder / name
        return path.read_bytes() if os.path.lexists(path) else None

    raws = {name: read(name) for name in (MODEL_FILE, COLLISION_FILE, FURNITURE_FILE)}
    report = check_files(raws[MODEL_FILE], raws[COLLISION_FILE], raws[FURNITURE_FILE], expected_dimensions)
    report['files'] = [file_entry(key, name, raws[name]) for key, name in ROLES if raws[name] is not None]
    report = _plain(report)
    if write:
        target = folder / REPORT_FILE
        temporary = folder / (REPORT_FILE + '.part')
        temporary.write_text(json.dumps(report, indent=1, ensure_ascii=True, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(temporary, target)
    return report
def verdict(report):
    """The CLI's exit code for a report: 2 when the checker broke, 1 when a check failed, 0 when every check passed."""
    if report.get('checkerErrors'):
        return EXIT_BROKE
    return EXIT_OK if report.get('ok') else EXIT_PROBLEMS
def _plain(value):
    """Plain JSON values: tuples as lists, numpy numbers as Python ones, non-finite floats as null."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if np is not None and isinstance(value, np.generic):
        return _plain(value.item())
    return str(value)
def main_self_check(argv=None):
    parser = argparse.ArgumentParser(description='Check a furniture OUTPUT folder against the backend rules (exit 0 ok, '
                                                 '1 checks failed, 2 the checker broke).')
    parser.add_argument('output', help='the folder holding model.glb, collision.glb and furniture.json')
    parser.add_argument('--write', action='store_true', help='also store the report as OUTPUT/self_check.json')
    args = parser.parse_args(argv)          # a usage error exits 2 here: the checker could not run
    try:
        if IMPORT_ERROR is not None:
            raise CheckerError(f'numpy does not import: {IMPORT_ERROR!r}')
        folder = Path(args.output)
        if not folder.is_dir():
            raise CheckerError(f'{folder} is not a folder')
        report = check_output(folder, write=args.write)
        status = verdict(report)
    except Exception as error:              # noqa: BLE001  the checker's own failure is exit 2
        report = dict(ok=False, backendRules=BACKEND_RULES, checkerErrors=[f'{type(error).__name__}: {error}'])
        status = EXIT_BROKE
    print(json.dumps(_plain(report), indent=1, ensure_ascii=True, allow_nan=False))
    return status


UNLIT_export = self_check.UNLIT
SIDE_RANGE_export = self_check.SIDE_RANGE      # (and self-check #16)
DECIMALS = 6                            # dimensions in micrometres: float32 at 4 m is already 2.4e-7 m coarse
NAME = 'furniture'                      # the MODEL's node and mesh
GLB_MAGIC_export, JSON_CHUNK_export, BIN_CHUNK_export = self_check.GLB_MAGIC, self_check.JSON_CHUNK, self_check.BIN_CHUNK
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
FLOAT, UNSIGNED_SHORT, UNSIGNED_INT = 5126, 5123, 5125
LINEAR, CLAMP_TO_EDGE = 9729, 33071
def _glb(document, blobs):
    """GLB bytes: compact ASCII JSON padded with spaces to 4 bytes, then one BIN chunk holding the 4-byte-aligned
    blobs (one buffer), as GlbContainerReader.java:11-47 reads it."""
    text = json.dumps(document, separators=(',', ':'), allow_nan=False, ensure_ascii=True).encode('ascii')
    text += b' ' * (-len(text) % 4)
    data = b''.join(blobs)
    total = 12 + 8 + len(text) + 8 + len(data)
    return (struct.pack('<III', GLB_MAGIC_export, 2, total) + struct.pack('<II', len(text), JSON_CHUNK_export) + text
            + struct.pack('<II', len(data), BIN_CHUNK_export) + data)
class _Buffer:
    """The one buffer: blobs padded with zeros to 4 bytes, one bufferView each."""

    def __init__(self):
        self.blobs, self.views, self.size = [], [], 0

    def add(self, raw, target=None):
        view = dict(buffer=0, byteOffset=self.size, byteLength=len(raw))
        if target:
            view['target'] = target
        raw += b'\0' * (-len(raw) % 4)
        self.blobs.append(raw)
        self.size += len(raw)
        self.views.append(view)
        return len(self.views) - 1
def to_linear(srgb):
    """sRGB 0-255 to linear 0-1: glTF vertex colours are linear, and sRGB written
    unconverted looks washed out (docs/HISTORY.md:276)."""
    value = np.asarray(srgb, np.float64) / 255
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
def write_model_glb(vertices, triangles, colours=None, uvs=None, image=None, image_mime=None, name=NAME,
                    double_sided=True, generator='dulleobang furniture'):
    """MODEL GLB bytes: one node `name` without a transform, one mesh, one primitive (mode 4,
    material 0); POSITION float32 with min / max taken from the float32 values written; COLOR_0 from sRGB 0-255
    `colours` as linear uint16 normalised VEC4 with alpha 65535; indices uint16 when every index is below 65535
    (the primitive-restart value WebGL 2 always applies), else uint32; no normals; one unlit, double-sided material
    (KHR_materials_unlit {} listed in extensionsUsed, not required). The vertices must already be in the item frame:
    nothing is moved here.

    uvs and image (PNG or JPEG bytes with image_mime) add TEXCOORD_0 and one embedded texture with a LINEAR / LINEAR
    clamp sampler. export() never passes them in v1; they stay for a later texture atlas and for
    the differential cases of tests/test_furniture_self_check.py."""
    vertices = np.ascontiguousarray(vertices, '<f4')
    triangles = np.asarray(triangles, np.int64).reshape(-1, 3)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not len(triangles):
        raise ValueError('write_model_glb needs vertices (N, 3) and at least one triangle')
    if not np.isfinite(vertices).all():
        raise ValueError('non-finite vertex')
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise ValueError('triangle index out of range')
    buffer = _Buffer()
    accessors = [dict(bufferView=buffer.add(vertices.tobytes(), ARRAY_BUFFER), componentType=FLOAT, count=len(vertices),
                      type='VEC3', min=vertices.min(0).astype(float).tolist(), max=vertices.max(0).astype(float).tolist())]
    attributes = dict(POSITION=0)
    if colours is not None:
        colours = np.asarray(colours, np.float64)
        if colours.ndim != 2 or colours.shape[1] < 3 or len(colours) != len(vertices):
            raise ValueError('one sRGB colour per vertex')
        rgb = np.round(to_linear(np.clip(colours[:, :3], 0, 255)) * 65535).astype('<u2')
        rgba = np.ascontiguousarray(np.concatenate([rgb, np.full((len(rgb), 1), 65535, '<u2')], 1))
        attributes['COLOR_0'] = len(accessors)
        accessors.append(dict(bufferView=buffer.add(rgba.tobytes(), ARRAY_BUFFER), componentType=UNSIGNED_SHORT, normalized=True,
                              count=len(rgba), type='VEC4'))
    if uvs is not None:
        uv = np.ascontiguousarray(uvs, '<f4')
        if uv.shape != (len(vertices), 2) or not np.isfinite(uv).all():
            raise ValueError('one finite uv per vertex')
        attributes['TEXCOORD_0'] = len(accessors)
        accessors.append(dict(bufferView=buffer.add(uv.tobytes(), ARRAY_BUFFER), componentType=FLOAT, count=len(uv), type='VEC2'))
    small = int(triangles.max()) < 65535
    order = np.ascontiguousarray(triangles.ravel(), '<u2' if small else '<u4')
    accessors.append(dict(bufferView=buffer.add(order.tobytes(), ELEMENT_ARRAY_BUFFER), componentType=UNSIGNED_SHORT if small else UNSIGNED_INT,
                          count=int(order.size), type='SCALAR'))
    material = dict(pbrMetallicRoughness=dict(baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=0.0, roughnessFactor=1.0),
                    doubleSided=bool(double_sided), extensions={UNLIT_export: {}})
    document = dict(asset=dict(version='2.0', generator=str(generator)), extensionsUsed=[UNLIT_export], scene=0,
                    scenes=[dict(nodes=[0])], nodes=[dict(name=name, mesh=0)],
                    meshes=[dict(name=name, primitives=[dict(attributes=attributes, indices=len(accessors) - 1, mode=4, material=0)])],
                    materials=[material])
    if image is not None:
        if uvs is None or image_mime not in ('image/png', 'image/jpeg'):
            raise ValueError('a texture needs uvs and image/png or image/jpeg')
        material['pbrMetallicRoughness']['baseColorTexture'] = dict(index=0)
        document.update(images=[dict(bufferView=buffer.add(bytes(image)), mimeType=image_mime)],
                        samplers=[dict(magFilter=LINEAR, minFilter=LINEAR, wrapS=CLAMP_TO_EDGE, wrapT=CLAMP_TO_EDGE)],   # an atlas: no mipmaps
                        textures=[dict(source=0, sampler=0)])
    document.update(accessors=accessors, bufferViews=buffer.views, buffers=[dict(byteLength=buffer.size)])
    return _glb(document, buffer.blobs)
BOX_INDICES = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5]
def write_collision_box(dimensions):
    """COLLISION GLB bytes: the backend's own BoxMesh.create (sam3d/validation/BoxMesh.java:13-61), whose box the SAM3D
    import stores for its furniture: 8 float32 corners spanning -w/2..w/2, 0..h, -d/2..d/2 with w/2 and d/2 halved in
    float32 as Java does, 12 triangles, uint16 indices, one node 'collision-box', no material, extension or image. The
    BIN chunk is byte for byte BoxMesh's (tests/test_furniture_export.py holds Java's own bytes); the JSON prints the
    floats in Python's way rather than Jackson's, which no check reads."""
    w, h, d = (np.float32(float(dimensions[key])) for key in ('width', 'height', 'depth'))
    w, d = w / np.float32(2), d / np.float32(2)
    vertices = np.array([-w, 0, -d, w, 0, -d, w, h, -d, -w, h, -d, -w, 0, d, w, 0, d, w, h, d, -w, h, d], '<f4').reshape(8, 3)
    buffer = _Buffer()
    position = buffer.add(vertices.tobytes())
    index = buffer.add(np.array(BOX_INDICES, '<u2').tobytes())
    document = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name='collision-box')],
                    meshes=[dict(primitives=[dict(attributes=dict(POSITION=0), indices=1, mode=4)])],
                    buffers=[dict(byteLength=buffer.size)], bufferViews=buffer.views,
                    accessors=[dict(bufferView=position, componentType=FLOAT, count=8, type='VEC3',
                                    min=vertices.min(0).astype(float).tolist(), max=vertices.max(0).astype(float).tolist()),
                               dict(bufferView=index, componentType=UNSIGNED_SHORT, count=36, type='SCALAR')])
    return _glb(document, buffer.blobs)
def quarter_turn(q):
    """R_y(q pi/2) (geometry.R_y) with exact zeros and ones, q in {-1, 0, +1}:"""
    q = int(q)
    if q not in (-1, 0, 1):
        raise ValueError(f'swap_front must be -1, 0 or +1, got {q}')
    return np.array([[0., 0., q], [0., 1., 0.], [-q, 0., 0.]]) if q else np.eye(3)
def item_frame(fit, calibration):
    """Steps 1-5 of the module docstring: the vertices to write (float32 (N, 3), item frame), o (the floor centre of
    the turned vertices before the shift, float64, in the turned frame), and the case B factors or None."""
    p = np.asarray(fit.vertices, np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p):
        raise ValueError(f'fit.vertices must be (N, 3), got shape {p.shape}')
    if not np.isfinite(p).all():
        raise ValueError(f'fit.vertices holds {int((~np.isfinite(p).all(1)).sum())} non-finite vertices (S10 drops them)')
    p = p @ quarter_turn(calibration.swap_front).T
    low, high = p.min(0), p.max(0)
    o = np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    p = p - o
    factors = None
    if calibration.target_dims is not None:
        target = np.asarray(calibration.target_dims, np.float64).reshape(-1)
        if target.shape != (3,) or not np.isfinite(target).all() or (target <= 0).any():
            raise ValueError(f'calibration.target_dims must be three positive sizes, got {calibration.target_dims!r}')
        actual = high - low
        if (actual <= 0).any():
            raise FurnitureError(RECONSTRUCTION_FAILED, f'the mesh has no extent along an axis ({actual.tolist()} m), so it '
                                 f'cannot be scaled to the typed size', stage='S13')
        factors = target / actual
        p = p * factors
    return np.ascontiguousarray(p, '<f4'), o, factors
def dimensions_of(vertices32):
    """dimensions {width, height, depth} = round(float32 AABB extent, 6) and boundingBox from those rounded numbers;
    also the raw extents and the gap between that box and the AABB."""
    low = np.asarray(vertices32, '<f4').min(0).astype(np.float64)
    high = np.asarray(vertices32, '<f4').max(0).astype(np.float64)
    extent = high - low
    w, h, d = (round(float(x), DECIMALS) for x in extent)
    box = dict(min=dict(x=-w / 2, y=0.0, z=-d / 2), max=dict(x=w / 2, y=h, z=d / 2))
    expected_low = np.array([box['min'][a] for a in 'xyz'])
    expected_high = np.array([box['max'][a] for a in 'xyz'])
    gap = float(max(np.abs(low - expected_low).max(), np.abs(high - expected_high).max()))
    return dict(width=w, height=h, depth=d), box, extent, gap
def placement(fit, calibration, o):
    """The ARKit placement of the written item frame (report.json): X_world = R_y(yawDeg) p + floorCentre."""
    yaw = float(fit.yaw) - int(calibration.swap_front) * math.pi / 2
    centre = geometry.R_y(yaw) @ np.asarray(o, float) + np.asarray(fit.t, float).reshape(3)
    return dict(floorCentre=dict(x=float(centre[0]), y=float(centre[1]), z=float(centre[2])),
                yawDeg=float(geometry.wrap_deg(math.degrees(yaw))))
def expected_dimensions(fit, calibration):
    """What S12 decided the written dimensions are (self-check #17): the typed size in case B, else the fit's extents
    with width and depth traded when the front was turned."""
    if calibration.target_dims is not None:
        return [float(x) for x in np.asarray(calibration.target_dims, float).reshape(3)]
    dims = np.asarray(fit.dims, float).reshape(3)
    return [float(x) for x in (dims[[2, 1, 0]] if int(calibration.swap_front) else dims)]
def furniture_document(dimensions, box, calibration, warnings):
    """furniture.json: exactly {dimensions, boundingBox, quality} (V9); the worker sends it as it is with the type and
    the two AssetRefs added. warnings: every stage's codes, ordered and capped by errors.ordered_warnings."""
    error = calibration.estimated_error_m
    if error is not None:
        error = float(error)
        if not math.isfinite(error) or error < 0:
            raise ValueError(f'calibration.estimated_error_m must be a size in metres or None, got {calibration.estimated_error_m!r}')
        error = round(error, DECIMALS)
    return dict(dimensions=dimensions, boundingBox=box,
                quality=dict(scaleSource=str(calibration.scale_source), estimatedScaleErrorM=error,
                             warnings=errors.ordered_warnings(warnings)))
def _faces_and_colours(fit, count):
    faces = np.asarray(fit.faces, np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError(f'fit.faces must be (M, 3) with M > 0, got shape {faces.shape}')
    if faces.min() < 0 or faces.max() >= count:
        raise ValueError('fit.faces points past fit.vertices')
    colours = None if fit.colours is None else np.asarray(fit.colours)
    if colours is not None and (colours.ndim != 2 or colours.shape[1] < 3 or len(colours) != count):
        raise ValueError(f'fit.colours must be one sRGB colour per vertex, got shape {colours.shape}')
    return faces, colours
def build(fit, calibration, generator, warnings=()):
    """Steps 1-7 without writing: the bytes of model.glb, collision.glb and furniture.json, and what was decided.
    Raises FurnitureError SCALE_UNRELIABLE when a side is outside SIDE_RANGE."""
    vertices, o, factors = item_frame(fit, calibration)
    dimensions, box, extent, gap = dimensions_of(vertices)
    sides = [dimensions[key] for key in ('width', 'height', 'depth')]
    if not all(SIDE_RANGE_export[0] <= side <= SIDE_RANGE_export[1] for side in sides):
        raise FurnitureError(SCALE_UNRELIABLE, f'the exported size {sides[0]:.3f} x {sides[1]:.3f} x {sides[2]:.3f} m has a side '
                             f'outside {SIDE_RANGE[0]}-{SIDE_RANGE[1]} m', stage='S13')
    faces, colours = _faces_and_colours(fit, len(vertices))
    if isinstance(warnings, str):
        raise TypeError('warnings is a list of codes, not one string')
    codes = list(fit.warnings) + list(calibration.warnings) + list(warnings or ())
    document = furniture_document(dimensions, box, calibration, codes)
    model = write_model_glb(vertices, faces, colours=colours, generator=generator)
    collision = write_collision_box(dimensions)
    furniture = (json.dumps(document, indent=1, ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')
    used = np.zeros(len(vertices), bool)
    used[faces.ravel()] = True
    return dict(model=model, collision=collision, furniture=furniture, document=document, vertices=vertices, o=o,
                factors=factors, extent=extent, gap=gap, unreferenced=int((~used).sum()), faces=int(len(faces)),
                coloured=colours is not None, wide=int(faces.max()) >= 65535)
def _write(path, raw):
    """A whole file or none: written under a temporary name, then renamed."""
    temporary = path.with_name(path.name + '.part')
    temporary.write_bytes(raw)
    os.replace(temporary, path)
def export(fit, calibration, out: Path, generator: str, warnings=()) -> dict:
    """S13: write out/model.glb, out/collision.glb and out/furniture.json from the fit (records.Fit) and the
    calibration (records.Calibration). `generator` goes into the MODEL's asset.generator ('dulleobang furniture
    <git sha>'); `warnings` are the other stages' codes, merged with fit.warnings and calibration.warnings.

    Returns {dimensions, boundingBox, quality} (furniture.json's content), files (self_check.json's entries for the
    two GLBs), placement {floorCentre {x, y, z}, yawDeg} for report.json, and detail (what was decided, including
    expected_dimensions for self_check.check_output). Raises FurnitureError SCALE_UNRELIABLE (a side outside
    0.03-4.0 m), RECONSTRUCTION_FAILED (a typed size for a mesh flat along an axis) or INVALID_ARTIFACT (two builds
    differ), each before any file is written; ValueError for records that break their own contract (a bug)."""
    started = time.perf_counter()
    first = build(fit, calibration, generator, warnings)
    second = build(fit, calibration, generator, warnings)
    for key in ('model', 'collision', 'furniture'):
        if hashlib.sha256(first[key]).digest() != hashlib.sha256(second[key]).digest():
            raise FurnitureError(INVALID_ARTIFACT, f'two builds of {key} from the same fit differ: the writer is not deterministic', stage='S13')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / self_check.MODEL_FILE, first['model'])
    _write(out / self_check.COLLISION_FILE, first['collision'])
    _write(out / self_check.FURNITURE_FILE, first['furniture'])
    document = first['document']
    detail = dict(swap_front=int(calibration.swap_front), case=calibration.case, scale_source=calibration.scale_source,
                  factors=None if first['factors'] is None else [float(x) for x in first['factors']],
                  shift_m=[float(x) for x in first['o']], expected_dimensions=expected_dimensions(fit, calibration),
                  float32_extent_m=[float(x) for x in first['extent']], box_gap_m=first['gap'],
                  vertices=int(len(first['vertices'])), faces=first['faces'], unreferenced_vertices=first['unreferenced'],
                  coloured=first['coloured'], index_type='uint32' if first['wide'] else 'uint16',
                  bytes=dict(model=len(first['model']), collision=len(first['collision']), furniture=len(first['furniture'])),
                  deterministic=True, generator=str(generator), seconds=round(time.perf_counter() - started, 3))
    return dict(document,
                files=[self_check.file_entry(key, name, first[key.lower()]) for key, name in self_check.ROLES],
                placement=placement(fit, calibration, first['o']), detail=detail)


COMMANDS = {'self_check': main_self_check}


def main():
    """python -m dulleobang_ai.furniture.export COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    try:
        result = COMMANDS[command]()
    except SystemExit:
        raise
    except BaseException:
        result = EXIT_BROKE if command == 'self_check' else 1
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
