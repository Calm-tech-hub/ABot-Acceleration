#!/usr/bin/env python3
"""Run ABot's native 7Scenes point-cloud protocol for one Slurm array scene."""
import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from abot_accel.evaluation.seven_scenes import (
    SCENES, NATIVE_ROOT, aggregate, check_data, enable_native_evaluation,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument('--checkpoint', type=Path, help='Fine-tuned checkpoint directory')
    weights.add_argument('--base-weights', type=Path, help='Original uncompressed ABot weights')
    parser.add_argument('--raw', action='store_true', help='Use online rather than EMA fine-tuned weights')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--scene-index', type=int, choices=range(7))
    parser.add_argument('--backend', choices=['sdpa', 'flashinfer'], default='sdpa')
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--check-environment', action='store_true')
    parser.add_argument('--save-ply', action='store_true')
    args = parser.parse_args()
    records = check_data(args.root)
    for r in records:
        print(f"{r['scene']}/seq-01: {r['frames']} frames", flush=True)
    if args.check_data:
        return
    enable_native_evaluation()
    import torch
    from omegaconf import OmegaConf
    from mv_recon.eval import main as native_main
    from datasets.sevenscenes import SevenScenes  # Validate dataset dependencies before Slurm.
    from abot_accel.evaluation.native_model import NativeEvaluationModel
    if args.checkpoint:
        from abot_accel.compression.plan import CompressionPlan
        meta = json.loads((args.checkpoint / 'compression.json').read_text())
        plan = CompressionPlan.load(meta['removed'])
        if meta['cuts'] != [list(cut) for cut in plan.cuts]:
            raise ValueError('Checkpoint compression topology does not match the release plan')
        if not plan.compensation_weights.is_file():
            raise FileNotFoundError(f'Missing initialization maps: {plan.compensation_weights}')
    if args.check_environment:
        print('Native 7Scenes evaluation dependencies are available.', flush=True)
        return
    if args.output is None or args.scene_index is None or not (args.checkpoint or args.base_weights):
        parser.error('--output, --scene-index and a checkpoint/base weights are required')
    if args.raw and args.base_weights:
        parser.error('--raw applies only to fine-tuned checkpoints')
    name = SCENES[args.scene_index]
    scene_output = args.output.resolve() / 'scenes' / name
    scene_output.mkdir(parents=True, exist_ok=False)
    ckpt = args.base_weights or args.checkpoint / (
        'abot_recon.safetensors' if args.raw else 'abot_recon_ema.safetensors')
    ckpt = ckpt.resolve()
    digest = hashlib.sha256()
    with ckpt.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    cfg = OmegaConf.load(NATIVE_ROOT / 'configs/evaluation/mv_recon_7scenes.yaml')
    del cfg['defaults']
    # Reuse the published configuration and evaluator, overriding only paths,
    # model construction, per-job caches, sequence selection and output options.
    cfg = OmegaConf.merge(cfg, {
        'eval_models': ['abot_recon'], 'output_dir': str(scene_output / 'native'),
        'model': {'abot_recon': {
            'cfg': {'_target_': 'abot_accel.evaluation.native_model.NativeEvaluationModel',
                    'ckpt': str(ckpt), 'checkpoint_kind': 'base' if args.base_weights else 'finetuned',
                    'attention_backend': args.backend},
            'eval_output_name': 'abot_recon',
        }},
        'data': {'7scenes-hs-paper': {
            'cfg': {'_target_': 'datasets.sevenscenes.SevenScenes', 'split': 'seq01',
                    'SEVENSCENES_DIR': str(args.root.resolve()), 'load_img_size': 518,
                    'cache_file': str(scene_output / 'dataset_cache.npy')},
            'sampling': {'strategy': 'stride', 'kf_every': 1},
            'seq_id_map': str(scene_output / 'seq_id_map.json'),
        }},
        'eval_seq_names': [f'{name}/seq-01'], 'pointmap_resize_mode': 'nearest',
        'pi3_pc_world_source': 'points', 'abot_recon_loop_enabled': False,
        'save_ply': args.save_ply, 'save_ply_max_seqs': 1, 'save_traj_bev': False,
    })
    OmegaConf.save(cfg, scene_output / 'resolved_config.yaml')
    manifest = dict(weights=str(ckpt), sha256=digest.hexdigest(),
                    checkpoint_kind='base' if args.base_weights else 'finetuned',
                    native_source=json.loads((NATIVE_ROOT / 'source_manifest.json').read_text()),
                    backend=args.backend, split='seven seq-01 sequences, not official TestSplit',
                    frames=records[args.scene_index]['frames'])
    if args.checkpoint:
        manifest['compression'] = json.loads((args.checkpoint / 'compression.json').read_text())
    (scene_output / 'protocol.json').write_text(json.dumps(manifest, indent=2) + '\n')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    torch.manual_seed(42)
    import numpy as np
    np.random.seed(42)
    with torch.inference_mode():
        native_main.__wrapped__(cfg)
    samples = scene_output / 'native/abot_recon/7scenes-hs-paper/_all_samples.csv'
    with samples.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1 or rows[0]['seq'] != f'{name}/seq-01':
        raise RuntimeError(f'Native evaluation did not complete the requested scene: {rows}')
    row = {'scene': name, 'frames': records[args.scene_index]['frames']}
    row.update({k: float(v) for k, v in rows[0].items() if k != 'seq'})
    if not all(np.isfinite(v) for k, v in row.items() if k != 'scene'):
        raise RuntimeError('Native evaluation returned nonfinite metrics')
    temporary = scene_output / 'metrics.json.tmp'
    temporary.write_text(json.dumps(row, indent=2) + '\n')
    temporary.replace(scene_output / 'metrics.json')
    print(json.dumps(row, indent=2), flush=True)
    aggregate(args.output)


if __name__ == '__main__':
    main()
