"""One iPhone room capture to the room the app shows: the textured room, every piece of furniture as its own model,
collision data and export/space.json for the backend.

    python -m dulleobang_ai.run_room --capture capture_<id8> --capture-dir <extracted capture> [--gpu 0] [--stages ...]
    python -m dulleobang_ai.run_room --capture capture_<id8> --clean     (after the worker has uploaded the results)

Stages (each runs its commands in the Python environment the command needs; a finished stage is skipped, --force runs
it again; seconds per stage in runs/<capture>_room/timing.json):

  1 capture    scene    scene bundle from the capture: upright photos, ARKit poses, LiDAR depth, RoomPlan boxes
               clutter  SAM 3 masks of each piece of furniture and of people / loose things in every photo
               glass    SAM 3 masks of windows, glass doors and mirrors
  2 poses      poses    feature tracks + bundle adjustment of the ARKit poses
               occluders  SAM 3 + RoomPlan masks of people and furniture: left out of the room's depth and its texture
               depth    PromptDA depth from photo + LiDAR, refined across neighbouring views
  3 geometry   shell    TSDF of the refined depth, holes, floating parts, wall fixtures, planar snap
               clean    furniture out of the shell, the walls and floor behind it closed, openings and wall holes cut
               planes   the stage (if any), RoomPlan walls cut at their openings, floor and stage as clean surfaces
               doors    which doors open
  4 bake       bake     photo texture, one 8K atlas per chunk (Triton kernels)
  5 furniture  objects  RAM++ tags -> SAM 3 object list -> one SAM 3D model per piece from its own photos -> placed,
                        recoloured and checked
  6 fill       fill     texels no photo saw, by the fill model (SDXL inpainting + ControlNet + our LoRA)
  7 structure  structure  carve, floating parts, door frames, debris, wall backing, back-face duplicates
               ledger   per-part versions and the "furniture removed" layers
  8 export     publish  viewer list and collision.json
               export   export/space.json, room.glb, collision.glb, objects/*.glb in the ARKit frame
"""
from pathlib import Path
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

ART = Path(os.environ.get('ART', '/data/indoor-ai-poc'))
REPO = Path(__file__).resolve().parents[1]
ENV_ROOT = os.environ.get('ENV_ROOT', '/workspace/envs')
ENVS = {                                    # the interpreter of each environment (PY_<NAME> overrides); requirements/<name>.txt
    'base': f'{ENV_ROOT}/base/bin/python',      # torch 2.7, nvdiffrast, triton, open3d, trimesh: geometry, bake, export
    'sam3': f'{ENV_ROOT}/sam3/bin/python',      # transformers 5: SAM 3, Grounding DINO; diffusers: the fill model
    'ram': f'{ENV_ROOT}/ram/bin/python',        # transformers 4.46 + timm 0.4: RAM++
    'sam3d': f'{ENV_ROOT}/sam3d/bin/python',    # torch 2.5 + pytorch3d + kaolin: SAM 3D Objects
}
ORDER = ['scene', 'clutter', 'glass', 'poses', 'occluders', 'depth', 'shell', 'clean', 'planes', 'doors', 'bake', 'objects',
         'fill', 'structure', 'ledger', 'publish', 'export']
FILL_LORA = os.environ.get('FILL_LORA', f'{ART}/models/fill_lora/v2/lora_selected.safetensors')   # empty: LaMa only, no SDXL
SAM3D_FORK = ART / 'vendor/MV-SAM3D'


class Room:
    def __init__(self, capture, capture_dir, gpu, make=True):
        self.c, self.capture_dir, self.gpu = capture, capture_dir, str(gpu)
        self.W = ART / 'web/pointmesh' / capture                 # the room's files (viewer, exports)
        self.B = ART / 'scenes' / f'{capture}_960_rgbd'          # scene bundle (photos, depth, poses)
        self.colmap = ART / 'scenes' / f'{capture}_colmap_shared_960_opencv'
        self.S = ART / 'scenes' / f'{capture}_mesh' / 'ws_scene'  # per-piece masks and RoomPlan instances
        self.poses = self.B / 'refine/refined_drop.npz'
        self.O = ART / 'runs' / f'{capture}_objects'             # object list, SAM 3D models, placed pieces
        self.WK = ART / 'scenes' / f'{capture}_mesh' / 'sam3d_auto'
        self.L = ART / 'runs' / f'{capture}_room'                # logs and timing
        for d in (self.W, self.O, self.L) if make else ():
            d.mkdir(parents=True, exist_ok=True)

    def run(self, env, module, command, *args, gpu=True, extra_env=None, check=True):
        """one package command in its environment; output appended to the stage log"""
        env_vars = dict(os.environ, CUDA_VISIBLE_DEVICES=self.gpu if gpu else '',
                        PYTHONPATH=os.pathsep.join([str(REPO)] + [p for p in [os.environ.get('PYTHONPATH')] if p]),
                        HF_HOME=os.environ.get('HF_HOME', '/cache/huggingface'), HF_HUB_OFFLINE='1',
                        TORCH_HOME=os.environ.get('TORCH_HOME', str(ART / 'torch-cache')), XDG_CACHE_HOME=os.environ.get('XDG_CACHE_HOME', str(ART / 'cache')))
        env_vars.pop('TRANSFORMERS_CACHE', None)
        env_vars.update(extra_env or {})
        cmd = [os.environ.get(f'PY_{env.upper()}', ENVS[env]), '-u', '-m', f'dulleobang_ai.{module}', command, *map(str, args)]
        with open(self.log, 'a') as log:
            log.write(f'\n$ {" ".join(cmd)}\n'); log.flush()
            return subprocess.run(cmd, cwd=REPO, env=env_vars, stdout=log, stderr=subprocess.STDOUT, check=check).returncode

    def clean(self):
        """every file this capture left on the AI server: scene bundle, intermediate results, logs and the exported room
        (several GB a room); only folders under ART named after this capture"""
        gone = 0
        for d in (self.B, self.colmap, self.S.parent, self.O, self.L, self.W):
            d = Path(d).resolve()
            if d.is_dir() and d.is_relative_to(ART.resolve()) and self.c in d.name:
                gone += sum(f.stat().st_size for f in d.rglob('*') if f.is_file() and not f.is_symlink())
                shutil.rmtree(d)
        return gone

    def floor(self):
        return json.loads((self.W / 'room_planes.json').read_text())['floor']


# ---- 1 capture
def scene(r):
    if not (r.B.is_dir() and r.colmap.is_dir()):
        r.run('base', 'capture', 'prepare_capture', 'bundle', '--capture-dir', r.capture_dir, '--scenes', ART / 'scenes',
              '--expect', r.c, gpu=False)
    r.run('base', 'scene', 'mesh_pipeline', 'scene', '--bundle', r.B, '--colmap', r.colmap, '--output', r.S, gpu=False)


def clutter(r):
    r.run('sam3', 'segment', 'segment_furniture_sam3', '--scene', r.S, '--bundle', r.B, '--colmap', r.colmap, '--furniture-only')
    masks = r.S / 'masks'
    shutil.rmtree(masks, ignore_errors=True); masks.mkdir()
    for d in list((r.S / 'masks_sam3').glob('obj*')) + [r.S / 'masks_sam3' / 'occluders']:
        shutil.copytree(d, masks / d.name)
    tj = r.S / 'transforms.json'; t = json.loads(tj.read_text())
    for inst in t['instances']:
        inst['views'] = len(list((masks / f"obj{inst['pass_index']:02d}").glob('*.png')))
    tj.write_text(json.dumps(t, indent=1))


def glass(r):
    r.run('sam3', 'segment', 'segment_glass_sam3', '--scene', r.S)


# ---- 2 poses and depth
def poses(r):
    r.run('base', 'poses', 'refine_poses', '--capture', r.c, '--dup', 'drop', '--out', r.poses)


def depth(r):
    r.run('base', 'depth', 'promptda_depth', '--capture', r.c, '--out', 'depth_pdh')
    r.run('base', 'depth', 'depth_refine', '--capture', r.c, '--init', 'depth_pdh', '--out', 'depth_mvs')


# ---- 3 geometry
def shell(r):
    q = 'room_shell'
    photos = len(json.loads((r.B / 'capture/frames.json').read_text()))
    r.run('base', 'shell', 'tsdf_gpu', '--capture', r.c, '--poses', r.poses, '--voxel', 0.015, '--median', 5, '--consistency', 1,
          '--depth-dir', 'depth_mvs', '--drop', 'occluders_union', '--keep-above', 1.9, '--glass', 2,
          '--min-weight', 1 if photos < 600 else 2, '--out', f'{q}_raw.glb')
    r.run('base', 'shell_fill', 'shell_fill', '--capture', r.c, '--mesh', f'{q}_raw.glb', '--out', f'{q}_fill.glb', '--cell', 0.015,
          '--max-hole', 30, '--walls', 1, gpu=False)
    r.run('base', 'shell', 'shell_holes', '--capture', r.c, '--mesh', f'{q}_fill.glb', '--out', f'{q}_holes.glb', '--size', 1.2, gpu=False)
    r.run('base', 'shell', 'shell_floating', '--capture', r.c, '--mesh', f'{q}_holes.glb', '--out', f'{q}_nofx.glb', gpu=False)
    # wall fixtures (sockets, switches, lights): Grounding DINO + SAM 3 in the photos, lifted onto the shell
    if not (ART / 'scenes' / f'{r.c}_mesh' / 'fixtures_gdino.json').is_file():
        r.run('sam3', 'segment', 'fixture_gdino', '--capture', r.c, '--every', 1, '--thresh', 0.25)
    r.run('sam3', 'segment', 'fixture_seg', '--capture', r.c)
    r.run('base', 'shell', 'fixture_lift', '--capture', r.c, '--shell', f'{q}_nofx.glb')
    r.run('base', 'shell', 'shell_fixtures', '--capture', r.c, '--shell', f'{q}_nofx.glb', '--out', f'{q}_solid.glb',
          '--fixtures', ART / 'scenes' / f'{r.c}_mesh' / 'fixtures_gdino.json', gpu=False)
    r.run('base', 'shell', 'shell_planar', '--capture', r.c, '--mesh', f'{q}_solid.glb', '--out', f'{q}.glb', '--near', 0.06, gpu=False)


def clean(r):
    rp = Path(json.loads((r.B / 'scene.json').read_text())['source']) / 'roomplan.json'
    furniture = r.W / 'furniture.json'
    if not furniture.is_file():
        furniture.write_text('[]')
    r.run('base', 'shell', 'shell_declutter', '--capture', r.c, '--mesh', 'room_shell.glb', '--out', 'room_dc.glb', '--wall', 0.03, gpu=False)
    r.run('base', 'shell_fill', 'shell_fill', '--capture', r.c, '--mesh', 'room_dc.glb', '--out', 'room_dcf.glb', '--cell', 0.015,
          '--max-hole', 30, '--walls', 1, gpu=False)
    r.run('base', 'shell', 'shell_holes', '--capture', r.c, '--mesh', 'room_dcf.glb', '--out', 'room_dch.glb', '--size', 1.2, gpu=False)
    r.run('base', 'shell', 'shell_split', '--capture', r.c, '--mesh', 'room_dch.glb', '--out', 'room_dcs.glb', gpu=False)
    r.run('base', 'shell', 'shell_crumbs', '--capture', r.c, '--mesh', 'room_dcs.glb', '--out', 'room_g.glb', gpu=False)
    r.run('base', 'shell', 'opening_clear', r.W / 'room_g.glb', r.W / 'room_o.glb', '--roomplan', rp, gpu=False)
    r.run('base', 'structure', 'collision_export', '--capture', r.c, gpu=False)
    ids = [f"obb:{p['id']},0.03" for p in json.loads((r.W / 'collision.json').read_text())['furniture']]
    if ids:
        r.run('base', 'shell', 'zone_clear', r.W / 'room_o.glb', r.W / 'room_oz.glb', *ids, gpu=False,
              extra_env=dict(ZC_WALL_TOL='0.10', CAPTURE=r.c))
    else:
        shutil.copy(r.W / 'room_o.glb', r.W / 'room_oz.glb')
    r.run('base', 'shell_fill', 'wall_holes', '--capture', r.c, '--mesh', 'room_oz.glb', '--out', 'room_geom.glb', '--see-through', 0, gpu=False)


def planes(r):
    r.run('base', 'planes', 'stage_box', '--capture', r.c, '--glb', 'room_geom.glb', '--out', 'stage', '--find', 1, gpu=False)
    r.run('base', 'planes', 'room_planes', '--capture', r.c, '--room', 'room_geom.glb', '--stage', 'stage.json', '--out', 'room_planes', gpu=False)
    r.run('base', 'planes', 'planes_merge', '--capture', r.c, '--room', 'room_geom.glb', '--planes', 'room_planes', '--stage', 'stage.json',
          '--out', 'room_planar.glb', gpu=False)


def doors(r):
    r.run('base', 'structure', 'door_rule', '--capture', r.c, '--out', r.W / 'doors.json', gpu=False)


# ---- 4 bake
def occluders(r):
    r.run('base', 'bake', 'box_masks', '--capture', r.c, '--poses', r.poses, gpu=False)
    r.run('sam3', 'segment', 'occluder_masks_all', '--capture', r.c, '--out', 'occluders_union')


def bake(r):
    r.run('base', 'bake', 'texture_bake_chunks', '--capture', r.c, '--mesh', 'room_planar.glb', '--poses', r.poses,
          '--exclude', r.S / 'masks_sam3/occluders_union', '--chunks', 8, '--res', 8192, '--lidar-check', 0, '--robust', 1)


# ---- 5 furniture
def objects(r):
    O, F = r.O, r.floor()
    if not (O / 'tags.json').is_file():
        r.run('ram', 'tags', 'ram_tags', '--capture', r.c, '--out', O / 'tags.json', '--crops', 1)
    listing = ('--capture', r.c, '--tags', O / 'tags.json', '--out', O / 'objects.json', '--photos', 200, '--floor', F)
    r.run('sam3', 'segment', 'object_list', *listing)
    r.run('sam3', 'segment', 'specific_words', '--capture', r.c, '--objects', O / 'objects.json', '--targets', O / 'objects_targets.json',
          '--tags', O / 'tags.json', '--floor', F)
    (O / 'objects.json').unlink()
    r.run('sam3', 'segment', 'object_list', *listing)                # again, with the more specific words
    objs = json.loads((O / 'objects.json').read_text())
    tg = {t['name']: t for t in json.loads((O / 'objects_targets.json').read_text())}
    pieces = {o['name']: tg[o['name']]['pass_index'] for o in objs
              if o.get('source') == 'detected' and o['name'] in tg and o.get('shape') != 'linear'}
    r.run('sam3', 'segment', 'item_masks', '--scene', r.S, '--bundle', r.B / 'capture', '--targets', O / 'objects_targets.json', '--per-piece', 48)
    # every piece its own SAM 3D model from its own photos
    r.run('base', 'sam3d', 'sam3d_scene', '--scene', r.S, '--bundle', r.B, '--colmap', r.colmap, '--output', r.WK, '--views', 8,
          '--only', *pieces.values(), gpu=False, extra_env=dict(VIEW_PICK='spread', SAM3D_FLOOR=str(F)))
    r.run('sam3d', 'sam3d_infer', 'sam3d_infer', '--fork', SAM3D_FORK, '--work', r.WK, '--low_vram', '--pose-optimization',
          '--only', *[f'obj{i:02d}' for i in pieces.values()], extra_env=dict(SAM3D_LOW_VRAM='1'), check=False)   # a piece that fails is
    # left out; the pieces SAM 3D did make go on
    r.run('base', 'sam3d', 'sam3d_world', '--work', r.WK, '--scene', r.S, '--recon', r.WK / '_recon', '--pose', 'model',
          '--report', r.L / 'sam3d_report.json', '--overlays', r.L / 'sam3d_overlays', gpu=False)
    models = O / 'models'; models.mkdir(exist_ok=True)
    for name, i in pieces.items():
        src = r.WK / '_recon' / f'obj{i:02d}' / 'mesh_world.glb'
        if src.is_file():
            shutil.copy(src, models / f'{name}.glb')
    r.run('base', 'objects', 'instance_place', '--capture', r.c, '--objects', O / 'objects.json', '--targets', O / 'objects_targets.json',
          '--models', models, '--masks', r.S / 'masks', '--out', O / 'placed', '--floor', F)
    for g in sorted((O / 'placed').glob('*.glb')):
        r.run('base', 'objects', 'piece_photo_colour', '--capture', r.c, g, g)
    # thin linear things (rails, pipes) as lines measured in the photos
    linear = sorted({o['word'] for o in objs if o.get('shape') == 'linear'})
    if linear:
        import numpy as np
        cams = np.load(r.poses)['c2w'][:, :3, 3]; lo, hi = cams.min(0) - 1, cams.max(0) + 1
        box = f'{lo[0]:.2f},{hi[0]:.2f},{lo[1]:.2f},{hi[1]:.2f},{lo[2]:.2f},{hi[2]:.2f}'
        r.run('sam3', 'segment', 'bar_lines', O / 'lines.json', O / 'lines.glb', f'--box={box}', '--words', ','.join(linear),
              '--capture', r.c, '--measured', 1, '--step', 2, '--max', 40)
        if (O / 'lines.json').is_file() and not (O / 'lines.glb').is_file():
            r.run('base', 'objects', 'lines_build', O / 'lines.json', O / 'lines.glb', O / 'lines_built.json', gpu=False)
    r.run('base', 'objects', 'objects_check', '--placed', O / 'placed/placed.json', '--floor', F, '--furniture', r.W / 'furniture',
          '--out', O / 'checked.json', gpu=False)
    furniture = [f for f in json.loads((r.W / 'furniture.json').read_text()) if not f['name'].startswith('auto_')]
    (r.W / 'furniture').mkdir(exist_ok=True)
    for row in json.loads((O / 'checked.json').read_text()):
        if row['ok']:
            dst = f"furniture/auto_{row['name']}.glb"; shutil.copy(row['file'], r.W / dst)
            furniture.append(dict(file=dst, name=f"auto_{row['name']}", shown_as=f"{row['word']}"))
    if (O / 'lines.glb').is_file():
        shutil.copy(O / 'lines.glb', r.W / 'furniture/auto_lines.glb')
        furniture.append(dict(file='furniture/auto_lines.glb', name='auto_lines', shown_as='rails and pipes'))
    (r.W / 'furniture.json').write_text(json.dumps(furniture, indent=1))


# ---- 6 fill
def fill(r):
    r.run('base', 'fill', 'texture_inpaint', '--capture', r.c, '--glb', 'room_planar_hq.glb', '--seen', 'room_planar_hq',
          '--planes', 24, '--footprints', -1, '--fill-model', FILL_LORA,
          extra_env=dict(PY_SD=os.environ.get('PY_SAM3', ENVS['sam3'])))


# ---- 7 structure
def structure(r):
    opened = ','.join(str(d['index']) for d in json.loads((r.W / 'doors.json').read_text()) if d['openable'])
    r.run('base', 'structure', 'glb_carve', '--capture', r.c, '--glb', 'room_planar_hq_inp.glb', '--out', 'room_c.glb')
    r.run('base', 'structure', 'glb_floating', '--capture', r.c, '--glb', 'room_c.glb', '--out', 'room_f.glb', gpu=False)
    r.run('base', 'structure', 'door_frames', '--capture', r.c, '--glb', 'room_f.glb', '--doors', opened, '--openings', 0,
          '--out', 'room_d.glb', gpu=False)
    r.run('base', 'structure', 'room_debris', '--capture', r.c, '--glb', 'room_d.glb', '--out', 'room_x.glb', gpu=False)
    r.run('base', 'structure', 'wall_backing', r.c, r.W / 'room_x.glb', r.W / 'room_b.glb',     # renders each wall on the GPU
          extra_env=dict(WB_TEXTURED='1', WB_OPEN_DOORS=opened))
    r.run('base', 'structure', 'demagenta', r.W / 'room_b.glb', r.W / 'room_m.glb', gpu=False)
    r.run('base', 'structure', 'dedupe_backfaces', '--capture', r.c, '--room', 'room_m.glb', '--out', 'room_final', gpu=False)


def ledger(r):
    r.run('base', 'publish', 'scene_ledger', '--capture', r.c, '--shell', 'room_final.glb', '--seen', 'room_planar_hq',
          '--fill-jobs', r.W / 'room_planar_hq_fill_jobs', '--furniture-json', r.W / 'furniture.json', '--objects', r.O / 'objects.json',
          '--checked', r.O / 'checked.json', '--out', r.W / 'ledger.json', gpu=False)


# ---- 8 export
def publish(r):
    r.run('base', 'publish', 'publish_view', '--capture', r.c, '--shell', 'room_final.glb:방', '--title', r.c, gpu=False)
    r.run('base', 'structure', 'collision_export', '--capture', r.c, gpu=False)


def export(r):
    r.run('base', 'export', 'export_space_hq', '--capture', r.c, '--collision-faces', 50000, gpu=False)


STAGES = dict(scene=scene, clutter=clutter, glass=glass, poses=poses, depth=depth, shell=shell, clean=clean, planes=planes, doors=doors,
              occluders=occluders, bake=bake, objects=objects, fill=fill, structure=structure, ledger=ledger, publish=publish, export=export)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True); ap.add_argument('--capture-dir', default='')
    ap.add_argument('--gpu', default=os.environ.get('GPU_INDEX', '0')); ap.add_argument('--stages', nargs='*', default=ORDER)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--clean', action='store_true', help="delete this capture's files on the AI server and stop")
    a = ap.parse_args()
    if not re.fullmatch(r'capture_[0-9a-f]{8}', a.capture):
        ap.error('--capture is capture_ and the first 8 hex digits of the capture id')
    unknown = [s for s in a.stages if s not in ORDER]
    if unknown:
        ap.error(f'unknown stages {unknown}; stages: {" ".join(ORDER)}')
    if a.clean:
        print(f'{a.capture}: {Room(a.capture, "", a.gpu, make=False).clean() / 2**30:.2f} GiB removed', flush=True)
        return
    r = Room(a.capture, a.capture_dir, a.gpu)
    timing_file = r.L / 'timing.json'
    timing = json.loads(timing_file.read_text())['seconds'] if timing_file.is_file() else {}
    for name in [s for s in ORDER if s in a.stages]:
        done = r.L / f'{name}.done'
        if done.is_file() and not a.force:
            print(f'{name}: done before, skipped', flush=True); continue
        r.log = r.L / f'{name}.log'
        t0 = time.time(); print(f'=== {time.strftime("%F %T")} {name}', flush=True)
        try:
            STAGES[name](r)
        except subprocess.CalledProcessError as e:
            print(f'{name} failed (exit {e.returncode}), log {r.log}', flush=True)
            sys.exit(e.returncode or 1)
        timing[name] = round(time.time() - t0); done.write_text(str(timing[name]))
        timing_file.write_text(json.dumps(dict(seconds=timing, total_s=sum(timing.values())), indent=1))
        print(f'    {name} ok in {timing[name]} s', flush=True)
    print(f'room done: {r.W} (the app\'s files in {r.W / "export"})')


if __name__ == '__main__':
    main()
