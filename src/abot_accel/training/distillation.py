"""Frozen original ABot supervises final backbone and camera decoder features."""
import torch
from abot_recon.model import build_released_network
from abot_recon.checkpoint import checkpoint_has_prefix, load_model_checkpoint


def feature_loss(student, teacher, patch_start, eps=1e-6):
    if student.shape != teacher.shape or not 0 < patch_start < student.shape[-2]:
        raise ValueError("Feature/token layout mismatch")
    teacher = teacher.detach().float()
    student = student.float()
    losses = []
    for selection in (slice(None, patch_start), slice(patch_start, None)):
        s, t = student[:, selection], teacher[:, selection]
        losses.append((s - t).square().mean() / t.square().mean().clamp_min(eps))
    return sum(losses) / 2


def build_teacher(cfg, device):
    confidence = checkpoint_has_prefix(cfg.feature_kd_teacher, ("conf_decoder.", "conf_head."))
    model = build_released_network(
        local_window_frames=cfg.local_window_frames, max_frames=cfg.max_frames,
        enable_confidence=confidence, use_paged_kv=False, infer_mode="full",
        use_chunk_flex_attention=True, use_chunk_flex_compile=True,
    )
    load_model_checkpoint(model, cfg.feature_kd_teacher)
    # features_only skips prediction heads; camera KD still needs its decoder.
    for name in ("camera_decoder", "camera_head", "point_decoder", "point_head", "conf_decoder", "conf_head"):
        if name == "camera_decoder" and cfg.camera_feature_kd_weight:
            continue
        if hasattr(model, name):
            delattr(model, name)
    return model.requires_grad_(False).eval().to(device)
