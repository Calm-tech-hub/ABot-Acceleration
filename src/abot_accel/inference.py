"""Shared full-head streaming loop and RGB preprocessing for both backends."""
import time
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from abot_recon.preprocessing import iter_preprocessed


@torch.inference_mode()
def load_images(paths, progress=True):
    pairs = tqdm(iter_preprocessed(paths), total=len(paths), desc='Loading RGB frames',
                 unit='frame', dynamic_ncols=True, disable=not progress)
    return torch.stack([tensor for tensor, _ in pairs]).to(device='cuda', dtype=torch.bfloat16)


@torch.inference_mode()
def iter_predictions(model, images, progress=True, label='ABot inference'):
    if len(images) > model.paged_max_total_frames:
        raise ValueError('Sequence exceeds the native RoPE position capacity')
    height, width = images.shape[-2:]
    model._ensure_paged_manager(H=height, W=width, dtype=images.dtype, device=images.device)
    reference = state = None
    for i, frame in enumerate(tqdm(images, total=len(images), desc=label, unit='frame',
                                   dynamic_ncols=True, disable=not progress)):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = model._forward_frame_paged(frame[None, None], frame_idx=i,
                                                    ref_hidden=reference, camera_state=state)
        reference = prediction.get('ref_hidden', reference)
        state = prediction.get('camera_state', state)
        yield i, prediction


@torch.inference_mode()
def run_paths(model, paths, output: Path, save_dense_every=0, warmup_frames=64, progress=True):
    warmup_frames = min(warmup_frames, len(paths))
    if warmup_frames:
        print(f'Warmup: {warmup_frames} frames; not included in saved results.', flush=True)
        warmup = load_images(paths[:warmup_frames], progress=False)
        for _, _prediction in iter_predictions(model, warmup, progress=False):
            pass
        del warmup, _prediction
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    print('Starting full sequence with fresh history.', flush=True)
    start = time.perf_counter()
    images = load_images(paths, progress=progress)
    torch.cuda.synchronize()
    preloaded = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    poses = []
    for i, prediction in iter_predictions(model, images, progress=progress):
        poses.append(prediction['camera_poses'][0, 0].detach())
        if save_dense_every and i % save_dense_every == 0:
            np.savez_compressed(output/'geometry'/f'{i:06d}.npz', **{
                k: prediction[k][0, 0].float().cpu().numpy()
                for k in ('local_points', 'points', 'conf')})
    poses = torch.stack(poses).float().cpu().numpy()
    torch.cuda.synchronize()
    end = time.perf_counter()
    if not np.isfinite(poses).all():
        raise RuntimeError('Nonfinite output poses')
    timing = {'frames': len(paths), 'input_mode': 'preload_all',
              'preload_seconds': preloaded-start, 'pipeline_seconds': end-start,
              'pipeline_fps': len(paths)/(end-start),
              'inference_and_save_seconds': end-preloaded,
              'inference_and_save_fps': len(paths)/(end-preloaded),
              'gpu_input_bytes': images.numel()*images.element_size(),
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_allocated_excluding_input_bytes': torch.cuda.max_memory_allocated()-images.numel()*images.element_size(),
              'note': 'Not a pure-forward benchmark; includes optional output copies/writes and resets. Excludes loading weights and warmup.'}
    return poses, timing
