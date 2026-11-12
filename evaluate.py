#!/usr/bin/env python3
"""Evaluate checkpoint poses on KITTI, aligned VBR, or 7Scenes sequences."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
import abot_accel
import numpy as np
import torch
from tqdm import tqdm
from abot_accel.compression.plan import CompressionPlan
from abot_accel.evaluation.data import scenes, pose_metrics
from abot_accel.evaluation.results import publish_summary


@torch.inference_mode()
def predict(model, paths, name):
    from abot_recon.preprocessing import iter_preprocessed
    if len(paths) > model.paged_max_total_frames:
        raise ValueError(f'{name}: exceeds position capacity')
    model._ensure_paged_manager(H=280, W=504, dtype=torch.bfloat16, device=torch.device('cuda'))
    reference = state = None
    poses = []
    for i, (frame, _) in enumerate(tqdm(iter_preprocessed(paths), total=len(paths), desc=name, unit='frame')):
        frame = frame.to(device='cuda', dtype=torch.bfloat16)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model._forward_frame_paged(frame[None, None], frame_idx=i,
                                            ref_hidden=reference, camera_state=state)
        reference = pred.get('ref_hidden', reference)
        state = pred.get('camera_state', state)
        poses.append(pred['camera_poses'][0, 0].float().cpu().numpy())
    return np.stack(poses)


def aggregate_parallel(output, dataset, expected):
    """Aggregate complete, immutable scene results without NFS advisory locks."""
    output = Path(output)
    if expected < 1:
        raise ValueError('Expected scene count must be positive')
    files = sorted((output / 'scenes').glob('*/metrics.json'))
    if len(files) > expected:
        raise RuntimeError(f'Unexpected extra scene results: {len(files)} > {expected}')
    if len(files) < expected:
        print(f'Completed scenes: {len(files)}/{expected}; summary not written', flush=True)
        return False
    rows = [json.loads(path.read_text()) for path in files]
    names = [row['scene'] for row in rows]
    if len(set(names)) != expected or names != [path.parent.name for path in files]:
        raise RuntimeError('Duplicate or mismatched scene results prevent aggregation')
    protocol_path = output / 'protocol.json'
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text())
        expected_names = [scene['name'] for scene in protocol['scenes']]
        if (protocol['dataset'] != dataset or len(expected_names) != expected
                or set(names) != set(expected_names)):
            raise RuntimeError('Scene results do not match protocol.json')
    summary = dict(dataset=dataset, scenes=len(rows),
                   total_frames=sum(row['frames'] for row in rows),
                   macro={key: float(np.mean([row[key] for row in rows])) for key in
                          ('ate_m', 'rpe_translation_m', 'rpe_rotation_deg')})
    publish_summary(output, rows, summary)
    print('All scenes completed. Final summary:', flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, help='checkpoint-XXXX directory containing exported weights')
    p.add_argument('--raw', action='store_true', help='Use online weights instead of EMA')
    p.add_argument('--dataset', choices=['kitti', 'vbr', '7scenes'], required=True)
    p.add_argument('--seven-scenes-split', choices=['auto', 'test', 'all'], default='auto',
                   help='7Scenes: official TestSplit (test), available seq-* (all), or auto-detect')
    p.add_argument('--root', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--check-data', action='store_true', help='Check scene/GT counts without loading a model')
    p.add_argument('--fp32-sdpa', action='store_true',
                   help='Bypass FlashInfer and use the slower PyTorch FP32 SDPA fallback')
    p.add_argument('--scene-index', type=int,
                   help='Evaluate exactly one scene (used by the Slurm job array)')
    p.add_argument('--expected-scenes', type=int,
                   help='Expected number of parallel scene jobs for final aggregation')
    p.add_argument('--aggregate-only', action='store_true',
                   help='Summarize saved scene metrics without reading data or loading a model')
    args = p.parse_args()
    if args.aggregate_only:
        if args.scene_index is not None or args.check_data:
            p.error('--aggregate-only cannot be combined with --scene-index or --check-data')
        expected = args.expected_scenes
        if expected is None:
            protocol_path = args.output / 'protocol.json'
            if not protocol_path.is_file():
                p.error('--aggregate-only requires protocol.json or --expected-scenes')
            expected = len(json.loads(protocol_path.read_text())['scenes'])
        if not aggregate_parallel(args.output, args.dataset, expected):
            p.exit(1, 'Some sequence results are missing; inference was not rerun.\n')
        return
    if args.checkpoint is None or args.root is None:
        p.error('--checkpoint and --root are required unless --aggregate-only is used')
    all_records = scenes(args.dataset, args.root, seven_scenes_split=args.seven_scenes_split)
    if args.dataset == '7scenes':
        print(f"7Scenes selection: {all_records[0]['split_mode']}; {len(all_records)} sequences", flush=True)
    for r in all_records:
        print(f"{r['name']}: {len(r['images'])} frames", flush=True)
    if args.check_data:
        return
    from abot_accel.training.model import load_finetuned_model, read_checkpoint_metadata
    parallel = args.scene_index is not None
    if parallel:
        if args.expected_scenes != len(all_records):
            raise ValueError(f'Expected {len(all_records)} scenes, got {args.expected_scenes}')
        if not 0 <= args.scene_index < len(all_records):
            raise ValueError(f'Invalid scene index {args.scene_index}')
        records = [all_records[args.scene_index]]
    else:
        records = all_records
    weights = args.checkpoint / ('abot_recon.safetensors' if args.raw else 'abot_recon_ema.safetensors')
    meta = read_checkpoint_metadata(weights)
    if not parallel and args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Choose an empty output directory; existing results are not overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    digest = None
    if not parallel or args.scene_index == 0:
        digest = hashlib.sha256()
        with weights.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                digest.update(block)
    backend = ('native paged KV visibility with PyTorch FP32 SDPA fallback'
               if args.fp32_sdpa else 'native paged KV with FlashInfer, full heads')
    protocol = dict(weights=str(weights.resolve()),
                    sha256=digest.hexdigest() if digest is not None else None, compression=meta,
                    dataset=args.dataset, root=str(args.root.resolve()), dtype='bf16',
                    resolution=[280, 504], stride=1, alignment='one Sim(3) per full scene',
                    rpe='adjacent frames, RMSE, after Sim(3)', aggregate='unweighted scene mean',
                    backend=backend, input_mode='framewise CPU loading; no FPS measurement',
                    scenes=[dict(name=r['name'], frames=len(r['images']), first=str(r['images'][0]),
                                 last=str(r['images'][-1]), gt_file=str(r['gt_file'])) for r in all_records])
    if args.dataset == '7scenes':
        mode = all_records[0]['split_mode']
        protocol.update(split=('official TestSplit.txt per scene' if mode == 'test'
                               else 'all available seq-* directories; not official TestSplit'),
                        seven_scenes_split=mode,
                        alignment='one Sim(3) per full sequence',
                        aggregate='unweighted sequence mean',
                        gt_format='frame-matched *.pose.txt, c2w, translation in meters')
        for entry, record in zip(protocol['scenes'], all_records):
            entry['split_file'] = str(record['split_file']) if record['split_file'] else None
    if not parallel or args.scene_index == 0:
        (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(f'Loading {weights}', flush=True)
    model = load_finetuned_model(weights, CompressionPlan.load(meta['removed']),
                                 paged_force_fp32=args.fp32_sdpa)
    rows = []
    for r in records:
        scene_output = args.output / 'scenes' / r['name'] if parallel else args.output
        if parallel and scene_output.exists() and any(scene_output.iterdir()):
            raise ValueError(f'Existing scene result is not overwritten: {scene_output}')
        scene_output.mkdir(parents=True, exist_ok=True)
        pred = predict(model, r['images'], r['name'])
        pose_path = scene_output / ('poses.npy' if parallel else f"{r['name']}.poses.npy")
        np.save(pose_path, pred)
        row = dict(scene=r['name'], frames=len(pred), **pose_metrics(pred, r['gt']))
        metric_path = scene_output / ('metrics.json' if parallel else f"{r['name']}.json")
        if parallel:
            temporary_metric = metric_path.with_suffix('.json.tmp')
            temporary_metric.write_text(json.dumps(row, indent=2) + '\n')
            temporary_metric.replace(metric_path)
        else:
            metric_path.write_text(json.dumps(row, indent=2) + '\n')
        rows.append(row)
        if not parallel:
            with (args.output / 'per_scene.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
        print(json.dumps(row), flush=True)
    if parallel:
        aggregate_parallel(args.output, args.dataset, args.expected_scenes)
        return
    with (args.output / 'per_scene.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(dataset=args.dataset, scenes=len(rows), total_frames=sum(r['frames'] for r in rows),
                   macro={key: float(np.mean([r[key] for r in rows])) for key in
                          ('ate_m', 'rpe_translation_m', 'rpe_rotation_deg')})
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
