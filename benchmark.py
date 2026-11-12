#!/usr/bin/env python3
"""Three-way, isolated-process benchmark for a fine-tuned remove16 checkpoint."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))


def worker(args, weights, paths):
    import numpy as np
    import torch
    from tqdm import tqdm
    from abot_accel.model import load_model
    from abot_recon.preprocessing import iter_preprocessed

    torch.set_num_threads(4)
    print(f'[{args.backend}] Loading checkpoint: {args.base_weights if args.backend == "original" else weights}', flush=True)
    if args.backend == 'optimized':
        print('[optimized] Preparing compact KV and CUDA kernels (first build may take minutes).', flush=True)
    if args.backend == 'original':
        from abot_recon.config import InferenceConfig
        from abot_recon.model import ReleasedABotReconModel
        torch.manual_seed(20261105)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        meta = json.loads((args.checkpoint / 'compression.json').read_text())
        config = InferenceConfig(checkpoint=args.base_weights, device='cuda',
                                 max_frames=meta['max_frames'], attention_backend='paged',
                                 output_points=True, output_confidence=True, loop_closure=False)
        model = ReleasedABotReconModel(config).network.eval()
        storage = dict(backend='original', removed_blocks=[], compensation_bytes=0,
                       parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()))
    else:
        model, plan, storage = load_model(16, args.backend, checkpoint=weights)
    print(f'[{args.backend}] Model ready. Warmup: {args.warmup} frames.', flush=True)
    samples, poses, seconds = {}, [], []
    selected = {args.warmup, len(paths) // 2, len(paths) - 1}
    reference = state = None
    with torch.inference_mode():
        progress = tqdm(total=args.warmup, desc=f'{args.backend} warmup', unit='frame', dynamic_ncols=True)
        for index, (cpu_frame, _) in enumerate(iter_preprocessed(paths)):
            frame = cpu_frame.to(device='cuda', dtype=torch.bfloat16)
            if tuple(frame.shape[-2:]) != (280, 504):
                raise ValueError('Optimized profile requires 280x504 inputs')
            if index == 0:
                model._ensure_paged_manager(H=280, W=504, dtype=frame.dtype, device=frame.device)
            torch.cuda.synchronize()
            if index == args.warmup:
                progress.close()
                graph = getattr(model, '_optimized_graph', None)
                if graph is not None and graph.graph is None:
                    raise RuntimeError('CUDA graph was not captured during warmup; increase --warmup')
                print(f'[{args.backend}] Warmup complete. Starting timed inference.', flush=True)
                progress = tqdm(total=len(paths)-args.warmup, desc=f'{args.backend} benchmark',
                                unit='frame', dynamic_ncols=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            graph = getattr(model, '_optimized_graph', None)
            if graph is not None and index == graph.start:
                tqdm.write('[optimized] Capturing full-frame CUDA graph...')
            start = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = model._forward_frame_paged(frame[None, None], frame_idx=index,
                                                       ref_hidden=reference, camera_state=state)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if graph is not None and index == graph.start:
                tqdm.write(f'[optimized] CUDA graph ready ({graph.capture_seconds:.2f}s).')
            if index >= args.warmup:
                seconds.append(elapsed)
            reference = prediction.get('ref_hidden', reference)
            state = prediction.get('camera_state', state)
            poses.append(prediction['camera_poses'].cpu().float().numpy())
            if index in selected:
                for key in ('local_points', 'points', 'conf'):
                    value = prediction.get(key)
                    if value is not None:
                        samples[f'{index}_{key}'] = value.cpu().float().numpy()
            del prediction, frame
            if seconds:
                progress.set_postfix(forward_fps=f'{len(seconds)/sum(seconds):.2f}', refresh=False)
            progress.update(1)
        progress.close()
        torch.cuda.synchronize()
        report = dict(backend=args.backend, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      storage=storage, confidence=bool(model.train_conf), warmup=args.warmup, measured_frames=len(seconds),
                      fps=len(seconds)/sum(seconds),
                      median_frame_ms=float(np.median(seconds)*1000),
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    samples['camera_poses'] = np.concatenate(poses, axis=1)
    if not all(np.isfinite(v).all() for v in samples.values()):
        raise RuntimeError('Nonfinite model outputs')
    np.savez(args.output / f'{args.backend}_samples.npz', **samples)
    (args.output / f'{args.backend}.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='checkpoint directory')
    parser.add_argument('--base-weights', type=Path, default=Path(__file__).resolve().parent / 'weights/base/abot_recon.safetensors', help='Original full 36-layer ABot weights')
    parser.add_argument('--frames', type=Path, required=True, help='ordered image directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--raw', action='store_true')
    parser.add_argument('--warmup', type=int, default=64)
    parser.add_argument('--limit', type=int, default=512, help='total frames including warmup')
    parser.add_argument('--backend', choices=['original', 'native', 'optimized'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    weights = args.checkpoint / ('abot_recon.safetensors' if args.raw else 'abot_recon_ema.safetensors')
    meta = json.loads((args.checkpoint / 'compression.json').read_text())
    if meta['removed'] != 16 or meta['local_window_frames'] != 12:
        parser.error('This optimized profile supports remove16 with a 12-frame window only')
    if not weights.is_file():
        parser.error(f'Missing checkpoint: {weights}')
    if not args.base_weights.is_file():
        parser.error(f'Missing original ABot weights: {args.base_weights}')
    if args.warmup < 32 or args.limit <= args.warmup:
        parser.error('Require warmup >=32 and limit > warmup')
    paths = sorted((p for p in args.frames.iterdir() if p.is_file() and p.suffix.lower() in
                    ('.jpg', '.jpeg', '.png')),
                   key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', p.name)])[:args.limit]
    if len(paths) <= args.warmup or len(paths) > min(meta['max_frames'], 22000):
        parser.error('Insufficient frames or position capacity exceeded')
    if args.backend:
        return worker(args, weights, paths)
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose an empty output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    print('Reading checkpoint SHA256 for reproducibility...', flush=True)
    with weights.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    base_digest = hashlib.sha256()
    print('Reading original ABot SHA256...', flush=True)
    with args.base_weights.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            base_digest.update(block)
    protocol = dict(base_weights=str(args.base_weights.resolve()), base_sha256=base_digest.hexdigest(), checkpoint=str(weights.resolve()), sha256=digest.hexdigest(), compression=meta,
                    frames=[str(p.resolve()) for p in paths], warmup=args.warmup,
                    timing='Synchronized wall time per model forward, after warmup; excludes RGB IO, H2D and output D2H',
                    memory='PyTorch peak allocated/reserved after warmup, includes one frame, full heads, cache and CUDA graph pools; not total nvidia-smi memory',
                    history='Continuous real frames, same sequence and state initialization for both backends')
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    for backend in ('original', 'native', 'optimized'):
        subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), *sys.argv[1:],
                        '--backend', backend], check=True)
    import numpy as np
    reports = {b: json.loads((args.output/f'{b}.json').read_text()) for b in ('original', 'native', 'optimized')}
    differences = {}
    with np.load(args.output/'native_samples.npz') as native, np.load(args.output/'optimized_samples.npz') as optimized:
        if set(native.files) != set(optimized.files):
            raise RuntimeError('Output branches differ between backends')
        for key in native.files:
            a, b = native[key].astype(np.float64), optimized[key].astype(np.float64)
            differences[key] = dict(max_abs=float(np.max(np.abs(a-b))),
                                    rmse=float(np.sqrt(np.mean((a-b)**2))))
    if len({r['confidence'] for r in reports.values()}) != 1:
        raise RuntimeError('Confidence output branches differ; do not compare these benchmark results')
    original, native, optimized = (reports[b] for b in ('original', 'native', 'optimized'))
    summary = dict(results=reports,
                   speedup_vs_original=optimized['fps']/original['fps'],
                   compression_speedup_vs_original=native['fps']/original['fps'],
                   engineering_speedup_vs_pruned=optimized['fps']/native['fps'],
                   allocated_memory_reduction_vs_original=1-optimized['peak_allocated_gib']/original['peak_allocated_gib'],
                   reserved_memory_reduction_vs_original=1-optimized['peak_reserved_gib']/original['peak_reserved_gib'],
                   output_differences=differences,
                   note='Numerical diagnostics only: no accuracy-equivalence claim. Review pose and dense differences before accepting speed results.')
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
