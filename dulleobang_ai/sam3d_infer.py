"""Stage 5, furniture: SAM 3D Objects (multi-view fork) run on every prepared piece with one model load.

    python -m dulleobang_ai.sam3d_infer sam3d_infer --fork FORK --work WORK [--only objNN ...]
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import traceback


def main_sam3d_infer():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fork', type=Path, required=True, help='MV-SAM3D checkout holding checkpoints/hf')
    parser.add_argument('--work', type=Path, required=True, help='<capture>_mesh/sam3d written by sam3d_scene.py')
    parser.add_argument('--only', nargs='*', help='scene names (objNN) to run (default: all prepared pieces)')
    parser.add_argument('--missing', action='store_true', help='only the pieces runs.json has no result for')
    parser.add_argument('--low_vram', action='store_true', help='page each stage onto the GPU as it runs (with SAM3D_LOW_VRAM=1 in the environment)')
    parser.add_argument('--pose-optimization', action='store_true', help="also fit each mesh's pose to the LiDAR points")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--stage1-steps', type=int, default=25, help='sparse-structure steps (SAM 3D\'s own 25; the fork\'s default 50 gave the same shapes, '
                        'chamfer 0.5%% of the size, at twice the time)')
    parser.add_argument('--stage2-steps', type=int, default=25)
    parser.add_argument('--ss-cache', default='3,2,1', help='Fast-SAM3D step caching of stage 1 (multi_view_utils.py): "interval[,first[,last]]"; '
                        'empty: off')
    args = parser.parse_args()
    args.low_vram = args.low_vram and os.environ.get('SAM3D_LOW_VRAM') == '1'
    if args.low_vram:                                   # as in the fork: must be set before torch makes its allocator
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    fork, work = args.fork.resolve(), args.work.resolve()
    config = fork / 'checkpoints/hf/pipeline.yaml'
    if not config.is_file():
        sys.exit(f'SAM 3D Objects weights are missing: {config} (gated; see sam3d_run.sh)')
    sys.path.insert(0, str(fork))
    sys.path.append(str(fork / 'notebook'))
    os.chdir(work)
    prepared = json.loads((work / 'views.json').read_text())
    # a look-alike of another piece (sam3d_scene.py --one-per-look: generate false) is not made unless named in --only
    pieces = [entry for entry in prepared['objects'] if 'frames' in entry and (entry['scene'] in args.only if args.only else entry.get('generate', True))]
    if args.missing and (work / 'runs.json').is_file():
        finished = {scene for scene, row in json.loads((work / 'runs.json').read_text()).items() if 'error' not in row and Path(row.get('output', '')).is_dir()}
        pieces = [entry for entry in pieces if entry['scene'] not in finished]
    if not pieces:
        print('=== nothing to do: every prepared piece has a result')
        return

    from sam3d_objects.pose_align.grounding import validate_grounding_inputs
    for piece in pieces:                                # the fork's own check of our da3_output.npz and scene.glb
        validate_grounding_inputs(work / 'da3' / piece['scene'] / 'da3_output.npz', ['gaussian', 'mesh'])

    if args.ss_cache:
        os.environ['SAM3D_SS_CACHE'] = args.ss_cache
    import torch
    from inference import Inference
    from run_inference_weighted import run_weighted_inference
    started = time.time()
    inference = Inference(str(config), compile=False, low_vram=args.low_vram)
    print(f'=== model ready in {time.time() - started:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated at most', flush=True)

    record = work / 'runs.json'
    runs = json.loads(record.read_text()) if record.is_file() else {}
    for piece in pieces:
        scene = piece['scene']
        torch.cuda.reset_peak_memory_stats()
        began = time.time()
        row = dict(name=piece['name'], views=len(piece['frames']), pose_optimization=args.pose_optimization, seed=args.seed,
                   stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps, ss_cache=args.ss_cache, low_vram=args.low_vram)
        try:
            result = run_weighted_inference(
                input_path=work / 'scenes' / scene, mask_prompt=prepared['mask_prompt'], seed=args.seed,
                stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps,
                low_vram=args.low_vram, inference=inference,
                da3_output_path=str(work / 'da3' / scene / 'da3_output.npz'),
                ground_plane=prepared['ground_plane'],            # the floor: y = 0 of the aligned frame we defined
                run_pose_optimization=args.pose_optimization)
            row['output'] = str(Path(result['output_dir']).resolve())
        except Exception as error:                      # e.g. no mesh came out; the next piece still gets its turn
            traceback.print_exc()
            row['error'] = f'{type(error).__name__}: {error}'
            made = [path for path in (work / 'visualization' / scene / prepared['mask_prompt']).glob('*') if path.stat().st_mtime >= began - 1]
            if made:                                    # what the fork wrote before it failed
                row['output'] = str(max(made, key=lambda path: path.stat().st_mtime).resolve())
        row.update(seconds=round(time.time() - began, 1), peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        runs[scene] = row
        record.write_text(json.dumps(runs, indent=1))   # after every piece: an interrupted job keeps what it finished
        print(f"=== {scene} {piece['name']}: {row.get('error', 'ok')} in {row['seconds']} s, peak {row['peak_allocated_gib']} GiB allocated", flush=True)
    failed = [scene for scene in (piece['scene'] for piece in pieces) if 'error' in runs[scene]]
    print(f'=== {len(pieces) - len(failed)}/{len(pieces)} pieces reconstructed in {time.time() - started:.0f} s' + (f"; failed: {' '.join(failed)}" if failed else ''))
    sys.exit(1 if failed else 0)


COMMANDS = {'sam3d_infer': main_sam3d_infer}


def main():
    """python -m dulleobang_ai.sam3d_infer COMMAND [args]"""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f'commands: {", ".join(COMMANDS)}')
    command = sys.argv.pop(1)
    sys.argv[0] = command
    result = COMMANDS[command]()
    sys.exit(result if isinstance(result, int) else 0)


if __name__ == '__main__':
    main()
