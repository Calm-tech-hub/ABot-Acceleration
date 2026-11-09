#!/usr/bin/env python3
"""Evaluate a native fine-tuning checkpoint on all KITTI or aligned VBR scenes."""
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
from abot_recon.preprocessing import iter_preprocessed
from abot_accel.compression.plan import CompressionPlan
from abot_accel.training.model import load_finetuned_model, read_checkpoint_metadata
from abot_accel.evaluation.data import scenes, pose_metrics


@torch.inference_mode()
def predict(model, paths, name):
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True, help='checkpoint-XXXX directory containing exported weights')
    p.add_argument('--raw', action='store_true', help='Use online weights instead of EMA')
    p.add_argument('--dataset', choices=['kitti', 'vbr'], required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--check-data', action='store_true', help='Check scene/GT counts without loading a model')
    args = p.parse_args()
    records = scenes(args.dataset, args.root)
    for r in records:
        print(f"{r['name']}: {len(r['images'])} frames", flush=True)
    if args.check_data:
        return
    weights = args.checkpoint / ('abot_recon.safetensors' if args.raw else 'abot_recon_ema.safetensors')
    meta = read_checkpoint_metadata(weights)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Choose an empty output directory; existing results are not overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with weights.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    protocol = dict(weights=str(weights.resolve()), sha256=digest.hexdigest(), compression=meta,
                    dataset=args.dataset, root=str(args.root.resolve()), dtype='bf16',
                    resolution=[280, 504], stride=1, alignment='one Sim(3) per full scene',
                    rpe='adjacent frames, RMSE, after Sim(3)', aggregate='unweighted scene mean',
                    backend='native paged KV, full heads', input_mode='framewise CPU loading; no FPS measurement',
                    scenes=[dict(name=r['name'], frames=len(r['images']), first=str(r['images'][0]),
                                 last=str(r['images'][-1]), gt_file=str(r['gt_file'])) for r in records])
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(f'Loading {weights}', flush=True)
    model = load_finetuned_model(weights, CompressionPlan.load(meta['removed']))
    rows = []
    for r in records:
        pred = predict(model, r['images'], r['name'])
        np.save(args.output / f"{r['name']}.poses.npy", pred)
        row = dict(scene=r['name'], frames=len(pred), **pose_metrics(pred, r['gt']))
        (args.output / f"{r['name']}.json").write_text(json.dumps(row, indent=2) + '\n')
        rows.append(row)
        with (args.output / 'per_scene.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(row), flush=True)
    summary = dict(dataset=args.dataset, scenes=len(rows), total_frames=sum(r['frames'] for r in rows),
                   macro={key: float(np.mean([r[key] for r in rows])) for key in
                          ('ate_m', 'rpe_translation_m', 'rpe_rotation_deg')})
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
