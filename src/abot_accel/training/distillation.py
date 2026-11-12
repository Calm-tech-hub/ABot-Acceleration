"""Frozen-teacher terminal and optional compensation-boundary supervision."""
import torch
from abot_recon.model import build_released_network
from abot_recon.modeling.streaming.network import ABotReconNetwork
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


class BoundaryTeacher(ABotReconNetwork):
    def _decoder_override(self, index, hidden, batch_frames, tokens_per_frame):
        # Entering layer b+1 exposes the actual output of teacher layer b,
        # including global layers that bypass the block's ordinary forward.
        targets = getattr(self, "boundary_targets", None)
        if targets is not None and index - 1 in self.boundary_indices:
            targets[index - 1] = hidden.detach().reshape(batch_frames, tokens_per_frame, -1)
        return None


def forward_with_local_kd(teacher, model, student, images, accelerator):
    """Collect only this forward; detach teacher and remove hooks before backward."""
    indices = tuple(int(key) for key in student.compensation)
    if not indices or max(indices) >= len(teacher.decoder) - 1:
        raise ValueError("Local KD requires compensation boundaries before the final teacher layer")
    targets, losses, handles = {}, {}, []
    teacher.boundary_indices = indices
    teacher.boundary_targets = targets
    try:
        with torch.no_grad(), accelerator.autocast():
            target = teacher(images, causal_global_attn=True, long_sequence_parallel=True,
                             streaming_inference=False, features_only=True)["backbone_features"]
        if set(targets) != set(indices):
            raise RuntimeError("Teacher did not expose all requested compensation boundaries")
        def capture(index):
            def hook(module, args, output):
                losses[index] = feature_loss(output, targets.pop(index), teacher.patch_start_idx)
            return hook
        for index in indices:
            handles.append(student.compensation[str(index)].register_forward_hook(capture(index)))
        prediction = model(images, causal_global_attn=True, long_sequence_parallel=True,
                           streaming_inference=False, return_features=True)
        if set(losses) != set(indices):
            raise RuntimeError("Student did not execute all compensation boundaries")
        local = sum(losses.values()) / len(indices)
        return prediction, target, local
    finally:
        for handle in handles:
            handle.remove()
        teacher.boundary_targets = None
        teacher.boundary_indices = ()
        targets.clear()
        losses.clear()


def build_teacher(cfg, device):
    confidence = checkpoint_has_prefix(cfg.feature_kd_teacher, ("conf_decoder.", "conf_head."))
    model = build_released_network(
        network_class=BoundaryTeacher,
        local_window_frames=cfg.local_window_frames, max_frames=cfg.max_frames,
        enable_confidence=confidence, use_paged_kv=False, infer_mode="full",
        use_chunk_flex_attention=True, use_chunk_flex_compile=True,
    )
    load_model_checkpoint(model, cfg.feature_kd_teacher)
    # These modules are never called by features_only; no need to keep them on GPU.
    for name in ("camera_decoder", "camera_head", "point_decoder", "point_head", "conf_decoder", "conf_head"):
        if hasattr(model, name):
            delattr(model, name)
    return model.requires_grad_(False).eval().to(device)
