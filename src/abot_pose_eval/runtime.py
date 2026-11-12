"""Official strict checkpoint loader with the comparison runner's KV backend."""
from pathlib import Path


def resolve_official_checkpoint(checkpoint):
    from abot_recon.checkpoint import resolve_checkpoint
    path = resolve_checkpoint(Path(checkpoint))
    if path.suffix != '.safetensors':
        raise ValueError('Use the original official ABot-Recon .safetensors checkpoint')
    return path


def load_official_model(checkpoint, *, device='cuda', paged_force_fp32=False):
    from abot_recon.config import InferenceConfig
    from abot_recon.model import ReleasedABotReconModel
    config = InferenceConfig(checkpoint=resolve_official_checkpoint(checkpoint), device=device,
                             attention_backend='sdpa' if paged_force_fp32 else 'paged',
                             amp_dtype='bf16', local_window_frames=12, max_frames=22000,
                             height=280, width=504, loop_closure=False,
                             output_local_points=False, output_world_points=False,
                             output_confidence=False)
    released = ReleasedABotReconModel(config)
    model = released.network
    if len(model.decoder) != 36:
        raise ValueError('The official comparison requires all 36 decoder blocks')
    # Use the same per-frame paged visibility and explicit FP32 SDPA fallback
    # as the compressed-model runner, including when FlashInfer is unavailable.
    model.use_paged_kv = True
    model.paged_force_fp32 = bool(paged_force_fp32)
    return model.eval()
