"""Public folder-of-frames interface; all output heads remain enabled."""
import argparse
import json
import re
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--removed', type=int, choices=(4, 8, 12, 16, 18), default=16)
    parser.add_argument('--backend', choices=('native', 'optimized'), default='native')
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Native training export; requires adjacent compression.json')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--save-dense-every', type=int, default=0)
    parser.add_argument('--warmup-frames', type=int, default=64)
    args = parser.parse_args()
    if args.save_dense_every < 0 or args.warmup_frames < 0:
        parser.error('Frame counts must be nonnegative')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.backend == 'optimized' and args.removed != 16:
        parser.error('Optimized execution has been validated only for --removed 16')
    def natural(path):
        return [int(v) if v.isdigit() else v for v in re.split(r'(\d+)', path.name)]
    paths = sorted((p.resolve() for p in args.frames.iterdir()
                    if p.suffix.lower() in ('.png', '.jpg', '.jpeg') and p.is_file()), key=natural)
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        parser.error('No RGB frames found')
    if len(paths) > 22000:
        parser.error('The released RoPE capacity is 22000 frames')
    if (args.output/'camera_poses.npy').exists():
        parser.error('Output already has a trajectory; choose another directory')
    from .model import load_model
    from .inference import run_paths
    from .visualization import plot_top_view
    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_dense_every:
        (args.output/'geometry').mkdir(exist_ok=True)
    print(f'Loading ABot: removed={args.removed}, backend={args.backend}; full heads.', flush=True)
    model, plan, storage = load_model(args.removed, args.backend, args.weights_dir, args.checkpoint)
    poses, timing = run_paths(model, paths, args.output, args.save_dense_every, args.warmup_frames)
    np.save(args.output/'camera_poses.npy', poses)
    report = {'variant': plan.variant, 'removed': plan.removed, 'cuts': plan.cuts,
              'backend': args.backend, 'frames': list(map(str, paths)),
              'checkpoint': str(args.checkpoint) if args.checkpoint else None,
              'base_weights': str(plan.base_weights), 'compensation_weights': str(plan.compensation_weights),
              'storage': storage, 'timing': timing, 'save_dense_every': args.save_dense_every,
              'confidence': 'Raw logits, unfiltered; dense files preserve native outputs'}
    (args.output/'run.json').write_text(json.dumps(report, indent=2)+'\n')
    plot_top_view(poses, args.output/'trajectory_top_view.png',
                  title=f'ABot-Recon | remove {args.removed} | {args.backend}')
    print(json.dumps(timing, indent=2), flush=True)
    print('Saved:', args.output, flush=True)
