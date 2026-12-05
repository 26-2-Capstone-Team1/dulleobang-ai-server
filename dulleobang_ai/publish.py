"""Stage 8, export: the per-part version ledger and the viewer's room list.

    python -m dulleobang_ai.publish scene_ledger | publish_view [args]
"""
from pathlib import Path
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

from .common import load_mesh
from .util import write_glb_multi, glass_panes

ART = os.environ.get('ART', '/data/indoor-ai-poc')          # data root: scenes, runs, models, checkpoints


WEB = Path(ART + '/web/pointmesh')
def sha(path):
    h = hashlib.sha1()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:16]
def main_scene_ledger():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--shell', required=True); ap.add_argument('--seen', required=True)
    ap.add_argument('--fill-jobs', default=''); ap.add_argument('--furniture-json', required=True)
    ap.add_argument('--objects', default=''); ap.add_argument('--checked', default=''); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    W = WEB / a.capture
    shell = Path(a.shell) if Path(a.shell).is_absolute() else W / a.shell
    seen_stem = Path(a.seen) if Path(a.seen).is_absolute() else W / a.seen
    seen_px = sum(int((cv2.imread(p, 0) > 127).sum()) for p in sorted(glob.glob(str(seen_stem) + '.seen_*.png')))
    windows = []
    for j in sorted(glob.glob(str(Path(a.fill_jobs) / 'out_*.json'))) if a.fill_jobs else []:
        windows += json.loads(Path(j).read_text())
    gen = sum(w['hole_px'] for w in windows if w['ok'])
    fb = sum(w['hole_px'] for w in windows if not w['ok'])
    entries = [dict(id='shell', kind='structure', file=str(shell), hash=sha(shell),
                    texels=dict(photo=seen_px, fill_model=gen, fallback=fb),
                    protect='photo texels are read-only: later stages write generated texels only',
                    checks=dict(fill_windows=len(windows), fill_fallbacks=sum(not w['ok'] for w in windows),
                                fallback_reasons=sorted({w['why'] for w in windows if not w['ok']})))]
    objs = {o.get('name', f"roomplan_{o.get('roomplan_index')}"): o for o in (json.loads(Path(a.objects).read_text()) if a.objects else [])}
    checked = {c['name']: c for c in (json.loads(Path(a.checked).read_text()) if a.checked else [])}
    layers = []
    fj = json.loads(Path(a.furniture_json).read_text())
    if isinstance(fj, dict):                           # the older layout: lists of piece names, files under furniture/
        fj = [dict(name=n, file=f'furniture/{n}.glb', shown_as=fj.get('shown_as', {}).get(n, n))
              for key in ('placed', 'scan', 'alt') for n in fj.get(key, [])]
    for it in fj:
        fp = W / it['file']
        if not fp.exists():
            continue
        import trimesh                                  # any GLB layout (SAM 3D exports, textured pieces)
        v = np.asarray(trimesh.load(str(fp), force='mesh', process=False).vertices, np.float64)
        lo, hi = v.min(0), v.max(0)
        key = it['name'][5:] if it['name'].startswith('auto_') else it['name']       # run_objects.sh names them auto_<name>
        o = objs.get(key, {})
        c = checked.get(key, {})
        fixed = bool(o.get('fixed', False))
        entries.append(dict(id=it['name'], kind='object', type=o.get('word', it.get('shown_as', '')), source=o.get('source', 'roomplan'),
                            fixed=fixed, file=it['file'], hash=sha(fp), box=[lo.round(3).tolist(), hi.round(3).tolist()],
                            checks=dict(iou=c.get('iou'), verdict=c.get('why', 'not checked'))))
        if not fixed:
            layers.append(dict(object=it['name'], footprint_xy=[lo[:2].round(3).tolist(), hi[:2].round(3).tolist()],
                               shows='the shell floor under it (photo texels where seen, the fill model elsewhere)'))
    out = Path(a.out)
    old = json.loads(out.read_text()) if out.exists() else None
    ver = (old['version'] + 1) if old else 1
    prev = {e['id']: e for e in (old['entries'] if old else [])}
    for e in entries:                                  # copy-on-write: an unchanged element keeps its version
        p = prev.get(e['id'])
        e['version'] = p['version'] if p and p['hash'] == e['hash'] else ver
    changed = [e['id'] for e in entries if e['version'] == ver]
    removed = [i for i in prev if i not in {e['id'] for e in entries}]
    out.write_text(json.dumps(dict(capture=a.capture, version=ver, written=time.strftime('%F %T'), changed=changed, removed=removed,
                                   entries=entries, layers=layers), indent=1))
    print(f'ledger v{ver}: {len(entries)} entries ({len(changed)} new or changed, {len(removed)} removed), {len(layers)} removable layers; '
          f'shell texels photo {seen_px:,} / fill {gen:,} / fallback {fb:,} -> {out}')


WEB = Path(ART + '/web/pointmesh')
SCENES = Path(ART + '/scenes')
def main_publish_view():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--shell', action='append', required=True, help='file.glb:label')
    ap.add_argument('--size', type=int, default=4096)
    ap.add_argument('--title', default=None)
    ap.add_argument('--append', action='store_true', help='keep the published shell_view.json (its shells, furniture, cameras, panes, '
                    'collision and title) and only add these shells, or replace the one of the same file')
    ap.add_argument('--bare', default='', help='comma list of --shell files the viewer opens with the movable furniture unticked '
                    '(the empty room for placing furniture); pieces collision.json calls built-in stay ticked')
    ap.add_argument('--poses', default=None)
    ap.add_argument('--glass', default=None, help='comma list of RoomPlan doors / openings drawn as glass with a clean frame, '
                    'e.g. door1,opening0 (default: doors the SAM 3 glass masks call glass); windows stay the scan\'s')
    a = ap.parse_args()
    out = WEB / a.capture
    shells = []
    bare = {t.strip() for t in a.bare.split(',') if t.strip()}
    if bare - {s.split(':', 1)[0] for s in a.shell}:
        sys.exit(f"--bare {sorted(bare - {s.split(':', 1)[0] for s in a.shell})}: not a --shell file of this call (name it as in --shell)")
    for k, spec in enumerate(a.shell):
        name, label = spec.split(':', 1)
        v, f, uv, piece, texs = load_mesh(out / name)
        parts = []
        for p, tex in enumerate(texs):
            sel = piece == p
            used, inv = np.unique(f[sel], return_inverse=True)
            img = (np.clip(tex, 0, 1) * 255).round().astype(np.uint8)
            if max(img.shape[:2]) > a.size:
                img = cv2.resize(img, (a.size, a.size) if img.shape[0] == img.shape[1] else None, fx=a.size / max(img.shape[:2]),
                                 fy=a.size / max(img.shape[:2]), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            parts.append((v[used], inv.reshape(-1, 3), uv[used], jpg.tobytes()))
        web = Path(name).stem + '_web.glb'
        write_glb_multi(out / web, parts, mime='image/jpeg')
        shells.append(dict(id=f's{k}', label=label, file=web, megabytes=round((out / web).stat().st_size / 2 ** 20, 1),
                           **({'furniture': False} if name in bare else {})))
        print(f'{name} -> {web}  {shells[-1]["megabytes"]} MB', flush=True)
    if a.append and (out / 'shell_view.json').exists():
        sv = json.loads((out / 'shell_view.json').read_text())
        for s in shells:
            old = next((o for o in sv['shells'] if o['file'] == s['file']), None)
            if old is not None:
                if old.get('furniture') is False and not bare:              # republished without --bare: it stays a bare shell
                    s['furniture'] = False
                s['id'] = old['id']; sv['shells'][sv['shells'].index(old)] = s
            else:
                s['id'] = next(f's{n}' for n in range(len(sv['shells']) + 1) if f's{n}' not in {o['id'] for o in sv['shells']})
                sv['shells'].append(s)
        if (out / 'collision.json').exists():                           # the built-in marks as collision.json has them now: it may be
            fixed = {p['id'] for p in json.loads((out / 'collision.json').read_text()).get('furniture', []) if not p.get('movable', True)}
            for r in sv.get('furniture', []):                           # newer than the first publish (collision_export.py after it,
                r.pop('builtin', None)                                  # or again with --closet-fronts), and a --bare shell opens with
                if r['name'] in fixed:                                  # the marked pieces ticked
                    r['builtin'] = True
        (out / 'shell_view.json').write_text(json.dumps(sv, ensure_ascii=False))
        idx_path = WEB / 'shell_index.json'
        index = json.loads(idx_path.read_text()) if idx_path.exists() else []
        if not any(s['id'] == a.capture for s in index):
            index.append(dict(id=a.capture, title=a.title or a.capture))
            idx_path.write_text(json.dumps(index, ensure_ascii=False))
        elif a.title:
            next(s for s in index if s['id'] == a.capture)['title'] = a.title
            idx_path.write_text(json.dumps(index, ensure_ascii=False))
        print(f"shell_view.json: {len(sv['shells'])} shells ({', '.join(s['id'] for s in shells)} added or replaced), the rest kept")
        return
    furniture = []
    fj = out / 'furniture.json'
    if fj.exists():
        rows = json.loads(fj.read_text())
        if isinstance(rows, dict):                                     # the mesh-room pipeline's own list: {placed: [names]}
            kinds = dict(chair='의자', table='테이블', television='TV', item='물건', sofa='소파', bed='침대', desk='책상')
            kinds.update(bed='침대', storage='수납장', sink='싱크대', refrigerator='냉장고', washerDryer='세탁기', toilet='변기',
                         stove='레인지', oven='오븐', dishwasher='식기세척기', bathtub='욕조', fireplace='벽난로')

            def shown(n, scan=False):
                tag = next((t for t in ('_scan', '_sam3d') if n.endswith(t)), '')
                base = n[:len(n) - len(tag)] if tag else n
                cat, k = base.rsplit('_', 1) if '_' in base else (base, '')
                return f"{kinds.get(cat, cat)} {k}".strip() + {'_scan': ' (스캔)', '_sam3d': ' (SAM 3D, 스캔 대신 켜기)', '': ''}[tag]
            names = [(n, False) for n in rows.get('placed', [])] + [(n, True) for n in rows.get('scan', [])]\
                + [(n, True) for n in rows.get('alt', [])]                # SAM 3D models of scanned pieces, off by default
            rows = [dict(name=n, shown_as=shown(n, sc), file=f'furniture/{n}.glb') for n, sc in names if (out / 'furniture' / f'{n}.glb').exists()]
        furniture = [dict(name=r['name'], label=r['shown_as'], file=r['file'], **({'low': True} if r['name'].endswith('_sam3d') else {}))
                     for r in rows]                                    # low: listed unticked (the scan piece is shown)
    if (out / 'collision.json').exists():                       # built-in pieces (a toilet, a sink): shown in a --bare shell too
        fixed = {p['id'] for p in json.loads((out / 'collision.json').read_text()).get('furniture', []) if not p.get('movable', True)}
        for r in furniture:
            if r['name'] in fixed:
                r['builtin'] = True
    poses = Path(a.poses) if a.poses else SCENES / f'{a.capture}_960_rgbd/refine/refined_drop.npz'
    c2w = np.load(poses)['c2w']
    cams = [np.round(m[:3], 4).tolist() for m in c2w[::8]]
    if (out / 'fixtures_prior.glb').exists():                  # fixture_prior.py: sockets, switches... with a prior depth
        furniture = furniture + [dict(name='fixtures', label='콘센트·스위치 등 (사전 깊이, 시험)', file='fixtures_prior.glb')]
    (out / 'shell_view.json').write_text(json.dumps(dict(shells=shells, furniture=furniture, cameras=cams, panes=glass_panes(a.capture, a.glass.split(',')) if a.glass else []), ensure_ascii=False))
    if (out / 'collision.json').exists():                       # collision_export.py: the app's collision data
        sv_ = json.loads((out / 'shell_view.json').read_text()); sv_['collision'] = 'collision.json'
        (out / 'shell_view.json').write_text(json.dumps(sv_, ensure_ascii=False))
    idx_path = WEB / 'shell_index.json'
    index = json.loads(idx_path.read_text()) if idx_path.exists() else []
    index = [s for s in index if s['id'] != a.capture] + [dict(id=a.capture, title=a.title or a.capture)]
    idx_path.write_text(json.dumps(index, ensure_ascii=False))
    print(f'shell_view.json: {len(shells)} shells, {len(furniture)} pieces, {len(cams)} cameras')


COMMANDS = {'scene_ledger': main_scene_ledger, 'publish_view': main_publish_view}


def main():
    """python -m dulleobang_ai.publish COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
