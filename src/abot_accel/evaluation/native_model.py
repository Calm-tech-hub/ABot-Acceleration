"""Model-only adapter for the native multi-view reconstruction evaluation."""
from pathlib import Path
import torch
from torch import nn
from tqdm import tqdm

from abot_recon.checkpoint import checkpoint_has_prefix, load_model_checkpoint
from abot_recon.model import build_released_network
from abot_accel.compression.plan import CompressionPlan
from abot_accel.training.model import load_finetuned_model, read_checkpoint_metadata


class NativeEvaluationModel(nn.Module):
    supports_sparse_dense_output = True

    def __init__(self, ckpt, *, checkpoint_kind='finetuned', attention_backend='sdpa', device='cuda'):
        super().__init__()
        self.pretrained_model_name_or_path = str(Path(ckpt).resolve())
        force_fp32 = attention_backend == 'sdpa'
        if checkpoint_kind == 'finetuned':
            meta = read_checkpoint_metadata(ckpt)
            network = load_finetuned_model(ckpt, CompressionPlan.load(meta['removed']),
                                          device=device, paged_force_fp32=force_fp32)
            window, capacity = meta['local_window_frames'], meta['max_frames']
        else:
            window, capacity = 12, 22000
            confidence = checkpoint_has_prefix(ckpt, ('conf_head.', 'conf_decoder.'))
            network = build_released_network(local_window_frames=window, max_frames=capacity,
                                            enable_confidence=confidence,
                                            use_paged_kv=True, infer_mode='stream')
            network.paged_force_fp32 = force_fp32
            load_model_checkpoint(network, ckpt)
            network.to(device)
        self.model = network.eval()
        self.height, self.width = 280, 504
        self.fov_pad_rgb = (0.485, 0.456, 0.406)
        self.local_window_override = self.local_window_frames = window
        self.num_frames_cap = None  # Never silently truncate an evaluation sequence.
        self.max_frames = capacity
        self.infer_mode, self.amp_dtype = 'stream', 'bf16'
        self.attention_backend = attention_backend
        # Used by the native runtime manifest to report the actual attention backend.
        self.use_paged_kv = not force_fp32

    @torch.inference_mode()
    def inference_stream_iter(self, frames, *, num_frames=None, causal_global_attn=True,
                              output_keys=None, dense_output_indices=None):
        if num_frames is None or num_frames > self.max_frames:
            raise ValueError('Sequence length exceeds position capacity or is unspecified')
        if not causal_global_attn or dense_output_indices is not None:
            raise ValueError('7Scenes uses causal inference and dense outputs on every frame')
        keys = tuple(output_keys or ('camera_poses', 'points', 'local_points'))
        if set(keys) - {'camera_poses', 'points', 'local_points'}:
            raise ValueError(f'Unsupported 7Scenes outputs: {keys}')
        model = self.model
        model._paged_manager = None
        model._paged_manager_sig = None
        reference = state = None
        outputs = {k: [] for k in keys}
        for index, frame in enumerate(tqdm(frames, total=num_frames, desc='7Scenes inference',
                                           unit='frame', mininterval=5)):
            if index == 0:
                model._ensure_paged_manager(H=self.height, W=self.width,
                                            dtype=frame.dtype, device=frame.device)
            pred = model._forward_frame_paged(frame, frame_idx=index,
                                             ref_hidden=reference, camera_state=state)
            reference = pred.get('ref_hidden', reference)
            state = pred.get('camera_state', state)
            for key in keys:
                # Native forward is unchanged. Move completed outputs to CPU so
                # point maps for 1000 frames do not remain resident on the GPU.
                outputs[key].append(pred[key].detach().float().cpu())
        if len(outputs[keys[0]]) != num_frames:
            raise ValueError('Frame iterator ended before the declared sequence length')
        return {k: torch.cat(v, dim=1) for k, v in outputs.items()}
