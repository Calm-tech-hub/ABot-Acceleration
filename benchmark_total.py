#!/usr/bin/env python3
"""1100+ image timing, using HW-SFFR's streaming/engineering path in this repo.

Run on an allocated GPU (or a normal GPU machine):
  python -u benchmark_total.py --checkpoint /path/to/checkpoint-0020
Default input: /starmap/nas/workspace/xwx1555005/eval_data/benchmark_1080p_1100/images
Only this file is new. No HW-SFFR checkout, teacher or standalone compensation needed.
"""
import time
START = time.perf_counter()
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
CUTS = [[5, 6], [8, 21]]


def image_paths(folder):
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
    numbered = [(re.search(r'(\d+)$', p.stem), p) for p in paths]
    if not numbered or any(m is None for m, _ in numbered):
        raise ValueError('Images must end with numeric frame IDs')
    ids = [int(m.group(1)) for m, _ in numbered]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate frame IDs')
    return [p for _, p in sorted(zip(ids, paths))]


def save_trajectory(poses, output):
    # Same pose convention and exports as HW-SFFR, without optional PLY export.
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    np.save(output / 'camera_poses.npy', poses)
    np.savetxt(output / 'camera_poses.txt', poses[:, :3].reshape(-1, 12), fmt='%.9g')
    xyz = poses[:, :3, 3]
    for name, is_3d in (('trajectory.png', True), ('trajectory_top_view.png', False)):
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d' if is_3d else None)
        if is_3d:
            ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], linewidth=1)
            ax.set(xlabel='X', ylabel='Y', zlabel='Z', title='Camera trajectory')
            ax.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1e-6))
        else:
            ax.plot(xyz[:, 0], xyz[:, 2], linewidth=1)
            ax.scatter(xyz[0, 0], xyz[0, 2], label='Start', s=30)
            ax.set(xlabel='X', ylabel='Z', title='Camera trajectory — XZ projection')
            ax.set_aspect('equal', adjustable='datalim')
            ax.legend()
        fig.tight_layout()
        fig.savefig(output / name, dpi=160)
        plt.close(fig)


def worker(args, weights, meta, paths):
    import abot_accel  # register vendored ABot, before its imports
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm
    from safetensors.torch import load_file
    from abot_recon.model import build_released_network
    from abot_recon.preprocessing import iter_preprocessed
    from abot_accel.compression.network import CompressedABot

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Run inside a GPU allocation with BF16 support')
    try:
        from abot_accel.engineering.runtime import enable
    except ImportError as exc:
        raise RuntimeError('Engineering requires compiled RoPE2D. In an allocated GPU job, run python setup.py build_ext --inplace inside third_party/abot/abot_recon/modeling/pi3/models/curope, then retry.') from exc
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with Image.open(paths[0]) as image:
        resolution = image.size
    if resolution != (1920, 1080):
        raise ValueError(f'Expected original 1920x1080 images; got {resolution}')
    # iter_preprocessed checks that subsequent frames have identical geometry.
    print(f'[{args.phase}] {len(paths)} images, {resolution}; loading {weights}', flush=True)
    begin_load = time.perf_counter()
    state = load_file(str(weights), device='cpu')
    matrices = {b: [state[f'compensation.{b}.{kind}'] for kind in ('special', 'patch')] for _, b in CUTS}
    if any(tuple(t.shape) != (1024, 1024) for pair in matrices.values() for t in pair):
        raise ValueError('Invalid compensation matrices')
    confidence = any(k.startswith('conf_head.') for k in state)
    model = build_released_network(network_class=CompressedABot,
        local_window_frames=12, max_frames=meta['max_frames'], enable_confidence=confidence,
        use_paged_kv=True, infer_mode='stream')
    model.configure_compression(CUTS, matrices)
    model.prepare_for_training()
    model.load_state_dict(state, strict=True)
    del state, matrices
    model.requires_grad_(False).eval()
    # Native runtime's BF16 list includes confidence modules. Use its same
    # profile but skip absent confidence branches, as HW-SFFR does.
    if not confidence:
        raise ValueError('This repo optimization profile requires confidence modules in the checkpoint; do not silently change output branches')
    storage = enable(model, SimpleNamespace(cuts=CUTS))
    torch.cuda.synchronize()
    ready = time.perf_counter()
    print(f'[{args.phase}] Model ready ({ready-begin_load:.2f}s); fresh history, no excluded startup frames.', flush=True)
    poses, times = [], []
    reference = camera_state = None
    with torch.inference_mode(), tqdm(total=len(paths), desc=args.phase, unit='frame', dynamic_ncols=True) as progress:
        for i, (rgb, _) in enumerate(iter_preprocessed(paths, height=280, width=504)):
            frame = rgb.to(device='cuda', dtype=torch.bfloat16)[None, None]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if i == 0:
                    model._ensure_paged_manager(H=280, W=504, dtype=frame.dtype, device=frame.device)
                if args.phase == 'forward':
                    torch.cuda.synchronize()  # exclude H2D, include CPU launch overhead
                    start = time.perf_counter()
                pred = model._forward_frame_paged(frame, frame_idx=i, ref_hidden=reference, camera_state=camera_state)
                if args.phase == 'forward':
                    torch.cuda.synchronize()
                    times.append(time.perf_counter()-start)
            reference = pred.get('ref_hidden', reference)
            camera_state = pred.get('camera_state', camera_state)
            pose = pred['camera_poses'][0, 0].float().cpu().numpy()
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise RuntimeError(f'Invalid pose at frame {i}')
            poses.append(pose)
            progress.update(1)
            if args.phase == 'forward':
                progress.set_postfix(stage='warmup' if i < args.warmup else 'steady', refresh=False)
    torch.cuda.synchronize()
    finished = time.perf_counter()
    save_trajectory(np.stack(poses), args.output)
    saved = time.perf_counter()
    graph = model._optimized_graph
    if graph.graph is None:
        raise RuntimeError('CUDA Graph was not captured')
    report = dict(phase=args.phase, frames=len(paths), source_resolution=list(resolution),
        model_resolution=[504, 280], checkpoint=str(weights), images=str(args.images),
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, storage=storage,
        initialization_seconds=ready-START, model_loading_and_setup_seconds=ready-begin_load,
        image_processing_seconds=finished-ready, output_saving_seconds=saved-finished,
        total_seconds=saved-START, cuda_graph_capture_seconds=graph.capture_seconds,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        protocol='Fresh history, all frames, FlashInfer + engineering, BF16, full prediction heads; pose + plots saved, no PLY. Total includes imports/loading/IO/preprocessing/H2D/inference/D2H/output saving, but excludes Slurm queue and environment installation. Existing disk/kernel caches are not cleared. Native repo builds full CPU structure before removing layers; HW-SFFR compact startup can differ.')
    if times:
        steady = times[args.warmup:]
        report.update(forward_all_frames_seconds=sum(times), forward_all_frames_fps=len(times)/sum(times),
            warmup_frames=args.warmup, steady_frames=len(steady), steady_forward_seconds=sum(steady),
            steady_forward_fps=len(steady)/sum(steady),
            forward_protocol='Synchronized wall time around model forward only, excluding RGB IO/preprocessing/H2D/output D2H/saving; all-frame sum includes first-use compilation and graph capture in forward. Steady result excludes first warmup_frames without resetting history.')
    (args.output / 'timing.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path, help='EMA checkpoint directory or .safetensors file, with adjacent compression.json')
    p.add_argument('--images', type=Path, default=Path('/starmap/nas/workspace/xwx1555005/eval_data/benchmark_1080p_1100/images'))
    p.add_argument('--output', type=Path, default=Path('outputs/timing_1080p_1100'))
    p.add_argument('--warmup', type=int, default=64, help='Only excluded from steady-forward report, never from total time')
    p.add_argument('--check-only', action='store_true', help='Validate inputs and metadata without loading torch or using a GPU')
    p.add_argument('--phase', choices=['total', 'forward'], help=argparse.SUPPRESS)
    args = p.parse_args()
    weights = args.checkpoint / 'abot_recon_ema.safetensors' if args.checkpoint.is_dir() else args.checkpoint
    weights = weights.resolve()
    if not weights.is_file():
        p.error(f'Missing checkpoint: {weights}')
    meta = json.loads((weights.parent / 'compression.json').read_text())
    if meta.get('removed') != 16 or meta.get('cuts') != CUTS or meta.get('local_window_frames') != 12:
        p.error('Require the standard remove16 checkpoint with 12-frame window')
    paths = image_paths(args.images)
    if not 1000 < len(paths) <= min(meta['max_frames'], 22000):
        p.error('Require more than 1000 images, within model frame capacity')
    if not 32 <= args.warmup < len(paths):
        p.error('Require 32 <= warmup < image count')
    if args.check_only:
        from PIL import Image
        for path in paths:
            with Image.open(path) as im:
                if im.size != (1920, 1080):
                    p.error(f'Not 1080P: {path}: {im.size}')
        print(f'Input check passed: {len(paths)} images, 1920x1080, remove16 metadata. Weight tensors are checked at load.')
        return
    if args.phase:
        return worker(args, weights, meta, paths)
    if args.output.exists() and any(args.output.iterdir()):
        p.error('Choose a new/empty output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    process_seconds = {}
    for phase in ('total', 'forward'):
        output = args.output / phase
        output.mkdir()
        begin = time.perf_counter()
        subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--checkpoint', str(weights),
            '--images', str(args.images.resolve()), '--output', str(output.resolve()),
            '--warmup', str(args.warmup), '--phase', phase], check=True)
        process_seconds[phase] = time.perf_counter()-begin
    total, forward = [json.loads((args.output / phase / 'timing.json').read_text()) for phase in ('total', 'forward')]
    summary = dict(frames=len(paths), total_seconds=total['total_seconds'],
        processing_and_saving_seconds=total['image_processing_seconds']+total['output_saving_seconds'],
        initialization_seconds=total['initialization_seconds'],
        forward_all_frames_seconds=forward['forward_all_frames_seconds'],
        steady_forward_fps=forward['steady_forward_fps'], steady_frames=forward['steady_frames'],
        complete_process_wall_seconds=process_seconds,
        note='Total and pure forward measured in separate fresh processes; do not subtract or add timings across runs. Use total_seconds for startup-through-output timing; processing_and_saving_seconds excludes model initialization. No extrapolation to 1000 frames.')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('FINAL SUMMARY\n'+json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
