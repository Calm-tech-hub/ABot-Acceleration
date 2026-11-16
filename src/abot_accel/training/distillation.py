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
    def decode(self, *args, **kwargs):
        hidden, pos, cache = super().decode(*args, **kwargs)
        if getattr(self, "camera_kd_enabled", False):
            self.camera_target = self.camera_decoder(hidden, xpos=pos).detach()
        return hidden, pos, cache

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
    model.camera_kd_enabled = bool(cfg.camera_feature_kd_weight)
    # These modules are never called by features_only; no need to keep them on GPU.
    for name in ("camera_decoder", "camera_head", "point_decoder", "point_head", "conf_decoder", "conf_head"):
        if name == "camera_decoder" and model.camera_kd_enabled:
            continue
        if hasattr(model, name):
            delattr(model, name)
    return model.requires_grad_(False).eval().to(device)


def forward_with_camera_kd(teacher, model, student, images, accelerator, *, local=False):
    """Match the full camera-decoder token output; never run teacher pose/point heads."""
    captured = []
    handle = student.camera_decoder.register_forward_hook(
        lambda module, inputs, output: captured.append(output))
    try:
        if local:
            prediction, target, local_loss = forward_with_local_kd(
                teacher, model, student, images, accelerator)
        else:
            with torch.no_grad(), accelerator.autocast():
                target = teacher(images, causal_global_attn=True, long_sequence_parallel=True,
                                 streaming_inference=False, features_only=True)["backbone_features"]
            prediction = model(images, causal_global_attn=True, long_sequence_parallel=True,
                               streaming_inference=False, return_features=True)
            local_loss = None
        if len(captured) != 1:
            raise RuntimeError("Expected one full-sequence camera decoder forward")
        camera_loss = feature_loss(captured[0], teacher.camera_target, teacher.patch_start_idx)
        return prediction, target, local_loss, camera_loss
    finally:
        handle.remove()
        captured.clear()
        teacher.camera_target = None


def base_rotation_loss(prediction, views):
    """GT angle in radians for pre-refiner adjacent rotations; skip frame-zero identity."""
    from abot_recon.training.loss import rotation_angle
    raw = prediction["camera_state"]["raw_adjacent_rel_poses"]
    gt = torch.stack([view["camera_pose"] for view in views], dim=1).detach().float()
    if raw.shape != gt.shape or gt.shape[1] < 2:
        raise ValueError("Base rotation loss requires matching B,T,4,4 poses and at least two frames")
    # Match CameraLoss convention: inv(T_world_from_i) @ T_world_from_j.
    # Explicit FP32 avoids autocast rounding in this angular loss.
    with torch.autocast(device_type=raw.device.type, enabled=False):
        gt_relative = gt[:, :-1, :3, :3].transpose(-1, -2) @ gt[:, 1:, :3, :3]
        return rotation_angle(raw[:, 1:, :3, :3].float(), gt_relative).mean()
