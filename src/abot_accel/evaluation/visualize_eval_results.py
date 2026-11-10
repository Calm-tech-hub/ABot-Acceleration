#!/usr/bin/env python3
"""CPU-only plots for ABot KITTI/VBR evaluations; no images or model needed.

python visualize_eval_results.py --eval-root /starmap/nas182/user/xwx1555005/eval
If protocol.json is absent or data moved, supply --kitti-root /... --vbr-root /...
Requires numpy, scipy, matplotlib and evo (already used by evaluate.py).
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from evo.core.trajectory import PoseTrajectory3D


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def discover(root):
    jobs = {}
    for path in root.rglob('*.npy'):
        if path.name == 'poses.npy' and path.parent.parent.name == 'scenes':
            folder, scene = path.parents[2], path.parent.name
        elif path.name.endswith('.poses.npy'):
            folder, scene = path.parent, path.name[:-len('.poses.npy')]
        else:
            continue
        jobs.setdefault(folder, []).append((scene, path))
    return jobs


def align(pred, gt):
    # Same SO(3) projection and full-scene Sim(3) as evaluate.py.
    pred, gt = pred.copy(), gt.copy()
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[1:] != (4, 4):
        raise ValueError(f'Pose shape mismatch: prediction={pred.shape}, GT={gt.shape}')
    if len(gt) < 3 or not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError('Need at least three finite poses')
    for poses in (pred, gt):
        poses[:, :3, :3] = Rotation.from_quat(
            Rotation.from_matrix(poses[:, :3, :3]).as_quat()).as_matrix()
    p = PoseTrajectory3D(poses_se3=pred, timestamps=np.arange(len(pred), dtype=float))
    g = PoseTrajectory3D(poses_se3=gt, timestamps=np.arange(len(gt), dtype=float))
    _, _, scale = p.align(g, correct_scale=True)
    xyz, truth = p.positions_xyz, g.positions_xyz
    ate = float(np.sqrt(np.mean(np.sum((xyz - truth) ** 2, axis=1))))
    return xyz, truth, ate, float(scale)


def draw(ax, scene, pred, gt, plane, ate):
    i, j = ['xyz'.index(c) for c in plane]
    ax.plot(gt[:, i], gt[:, j], color='black', linestyle='--', lw=1.4, label='Ground truth')
    ax.plot(pred[:, i], pred[:, j], color='#2563eb', lw=1.1, label='Prediction')
    ax.scatter(pred[0, i], pred[0, j], color='#16a34a', s=25, zorder=4, label='Pred. start')
    ax.scatter(pred[-1, i], pred[-1, j], color='#dc2626', marker='x', s=30, zorder=4, label='Pred. end')
    ax.set_title(f'{scene}\nATE RMSE = {ate:.3f} m', fontsize=10)
    ax.set_xlabel(f'{plane[0].upper()} (m)')
    ax.set_ylabel(f'{plane[1].upper()} (m)')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=0.22)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-root', type=Path, default=Path('/starmap/nas182/user/xwx1555005/eval'))
    parser.add_argument('--kitti-root', type=Path, help='Contains poses/00.txt; overrides stored paths')
    parser.add_argument('--vbr-root', type=Path, help='Parent of *_processed_aligned folders; overrides stored paths')
    parser.add_argument('--kitti-plane', choices=['xy', 'xz', 'yz'], default='xz')
    parser.add_argument('--vbr-plane', choices=['xy', 'xz', 'yz'], default='xy')
    args = parser.parse_args()
    if not args.eval_root.is_dir():
        parser.error(f'Missing evaluation directory: {args.eval_root}')
    jobs = discover(args.eval_root)
    if not jobs:
        parser.error('No saved trajectories found')
    errors, count = [], 0
    for folder, items in sorted(jobs.items()):
        print(f'\n[Folder] {folder}', flush=True)
        protocol = read_json(folder / 'protocol.json')
        retry = read_json(folder / 'results_08_09_10.json')
        metadata = protocol or retry
        gt_paths = {r['name']: r['gt_file'] for r in protocol.get('scenes', [])}
        out = folder / 'visualizations'
        plots, rows = [], []
        for scene, path in sorted(items):
            try:
                inferred = 'kitti' if scene in {f'{i:02}' for i in range(11)} else 'vbr'
                dataset = metadata.get('dataset', inferred)
                if dataset not in ('kitti', 'vbr'):
                    raise ValueError(f'Unsupported dataset: {dataset}')
                override = getattr(args, dataset + '_root')
                data_root = override or (Path(metadata['root']) if metadata.get('root') else None)
                if override is None and scene in gt_paths:
                    gt_path = Path(gt_paths[scene])
                elif data_root is not None:
                    gt_path = (data_root / 'poses' / f'{scene}.txt' if dataset == 'kitti'
                               else data_root / scene / 'camera_pose.txt')
                else:
                    raise ValueError(f'No GT path. Supply --{dataset}-root')
                raw = np.loadtxt(gt_path, ndmin=2)
                gt = np.tile(np.eye(4), (len(raw), 1, 1))
                if dataset == 'kitti':
                    gt[:, :3] = raw.reshape(-1, 3, 4)
                else:
                    gt[:, :3, :3] = Rotation.from_quat(raw[:, 4:8]).as_matrix()
                    gt[:, :3, 3] = raw[:, 1:4]
                pred, gt_xyz, ate, scale = align(np.load(path).astype(np.float64), gt)
                metrics_path = path.parent / 'metrics.json' if path.name == 'poses.npy' else folder / f'{scene}.json'
                saved_ate = read_json(metrics_path).get('ate_m')
                if saved_ate is not None and not np.isclose(ate, saved_ate, rtol=1e-5, atol=1e-5):
                    raise ValueError(f'Recomputed ATE {ate:.8f} != saved {saved_ate:.8f}; check GT/protocol')
                plane = getattr(args, dataset + '_plane')
                out.mkdir(exist_ok=True)
                fig, ax = plt.subplots(figsize=(7, 7))
                draw(ax, scene, pred, gt_xyz, plane, ate)
                ax.legend(fontsize=8)
                fig.suptitle('One full-sequence Sim(3) alignment to GT', fontsize=10)
                fig.tight_layout()
                fig.savefig(out / f'{scene}_top_view.png', dpi=180)
                plt.close(fig)
                plots.append((scene, pred, gt_xyz, plane, ate))
                rows.append(dict(scene=scene, dataset=dataset, frames=len(pred), ate_m=ate,
                                 sim3_scale=scale, plane=plane, gt_file=str(gt_path), prediction=str(path)))
                count += 1
                print(f'[OK] {scene}: {len(pred)} frames, ATE={ate:.4f} m', flush=True)
            except Exception as exc:
                message = f'{path}: {type(exc).__name__}: {exc}'
                errors.append(message)
                print('[ERROR] ' + message, flush=True)
        if plots:
            cols = min(3, len(plots))
            fig, axes = plt.subplots(math.ceil(len(plots) / cols), cols,
                                     figsize=(6 * cols, 5 * math.ceil(len(plots) / cols)), squeeze=False)
            for ax, record in zip(axes.flat, plots):
                draw(ax, *record)
            for ax in list(axes.flat)[len(plots):]:
                ax.set_visible(False)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=9)
            fig.suptitle(f'{folder.name}\nTrajectory comparison — full-sequence Sim(3)', fontsize=13)
            fig.tight_layout(rect=(0, 0.04, 1, 0.94))
            fig.savefig(out / 'all_scenes_top_view.png', dpi=160)
            plt.close(fig)
            with (out / 'plot_manifest.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            print(f'[Saved] {out}', flush=True)
    print(f'\nFinished: {count} scene plots, {len(errors)} errors.', flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
