from pathlib import Path
import torch
from abot_recon.checkpoint import checkpoint_has_prefix, load_model_checkpoint
from abot_recon.model import build_released_network
from abot_accel.compression.network import CompressedABot


def build_training_model(cfg, plan, *, initialize=True, flex=True, progress=None):
    confidence = checkpoint_has_prefix(cfg.pretrained, ("conf_decoder.", "conf_head."))
    if cfg.enable_confidence and not confidence:
        raise ValueError("Confidence supervision requires pretrained confidence weights")
    model = build_released_network(
        network_class=CompressedABot,
        local_window_frames=cfg.local_window_frames, max_frames=cfg.max_frames,
        enable_confidence=confidence, use_paged_kv=False, infer_mode="full",
        use_chunk_flex_attention=flex, use_chunk_flex_compile=flex,
    )
    if progress is not None:
        progress("Model built")
    if initialize:
        if progress is not None:
            progress(f"Loading base: {cfg.pretrained}")
        load_model_checkpoint(model, cfg.pretrained)
        if progress is not None:
            progress("Base loaded")
    if progress is not None:
        progress(f"Loading compensation: {plan.compensation_weights}")
    model.configure_compression(plan.cuts, plan.matrices())
    model.prepare_for_training()
    if progress is not None:
        progress("Compression ready")
    if initialize and cfg.student_init:
        from safetensors.torch import load_file
        meta = read_checkpoint_metadata(cfg.student_init)
        if meta != compression_metadata(cfg, plan):
            raise ValueError("student_init compression metadata mismatch")
        model.load_state_dict(load_file(cfg.student_init), strict=True)
    if cfg.activation_checkpointing:
        model.num_dec_blk_not_to_checkpoint = 0
    return model


def compression_metadata(cfg, plan):
    return {"version": 1, "removed": plan.removed, "cuts": [list(c) for c in plan.cuts],
            "patch_start": 5, "trainable_compensation": True,
            "local_window_frames": cfg.local_window_frames, "max_frames": cfg.max_frames}


def read_checkpoint_metadata(weights):
    import json
    path = Path(weights).parent / "compression.json"
    return json.loads(path.read_text())


def load_finetuned_model(weights, plan, *, device="cuda", paged_force_fp32=False):
    """Load a complete trainer export, including its trained boundary matrices."""
    from safetensors.torch import load_file
    meta = read_checkpoint_metadata(weights)
    if meta["removed"] != plan.removed or meta["cuts"] != [list(c) for c in plan.cuts]:
        raise ValueError("Checkpoint compression topology differs from --removed")
    state = load_file(str(weights), device="cpu")
    matrices = {}
    for _, boundary in plan.cuts:
        keys = [f"compensation.{boundary}.{kind}" for kind in ("special", "patch")]
        missing = [key for key in keys if key not in state]
        if missing:
            raise ValueError(f"Incomplete fine-tuned checkpoint {weights}: missing {missing}; "
                             "use the complete EMA/raw trainer export")
        matrices[boundary] = [state[key] for key in keys]
    confidence = any(k.startswith("conf_head.") for k in state)
    model = build_released_network(
        network_class=CompressedABot, local_window_frames=meta["local_window_frames"],
        max_frames=meta["max_frames"], enable_confidence=confidence,
        use_paged_kv=True, infer_mode="stream",
    )
    model.paged_force_fp32 = bool(paged_force_fp32)
    for boundary, values in matrices.items():
        if any(value.shape != (model.dec_embed_dim, model.dec_embed_dim) for value in values):
            raise ValueError(f"Invalid checkpoint compensation shape at boundary {boundary}")
    model.configure_compression(plan.cuts, matrices)
    model.prepare_for_training()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
