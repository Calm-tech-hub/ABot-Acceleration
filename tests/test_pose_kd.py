"""CPU regression checks for camera KD, raw rotations and frozen-refiner gradients."""
import sys
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from abot_accel.training.distillation import (BoundaryTeacher, forward_with_camera_kd,
                                             base_rotation_loss, feature_loss)
from abot_recon.modeling.streaming.network import ABotReconNetwork
from abot_recon.modeling.pi3.models.layers.adjacent_pose_head import AdjacentPoseHead
from abot_recon.training.config import load_config
from abot_recon.training.checkpoint import training_plan

class Teacher(torch.nn.Module):
    patch_start_idx = 1
    def forward(self, x, **kwargs):
        assert not torch.is_grad_enabled()
        self.camera_target = 3 * x
        return {'backbone_features': 2 * x}

class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.camera_decoder = torch.nn.Linear(8, 8)
    def forward(self, x, **kwargs):
        self.camera_decoder(x)
        return {'backbone_features': x}

class Accelerator:
    def autocast(self):
        return nullcontext()


def test_camera_kd_gradient_and_cleanup():
    torch.manual_seed(2)
    student, teacher = Student(), Teacher()
    x = torch.randn(2, 6, 8, requires_grad=True)
    expected = feature_loss(student.camera_decoder(x), x.detach()*3, 1)
    pred, target, local, loss = forward_with_camera_kd(teacher, student, student, x, Accelerator())
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert student.camera_decoder.weight.grad.abs().sum() > 0
    assert x.grad.abs().sum() > 0
    assert not target.requires_grad and local is None
    assert teacher.camera_target is None and not student.camera_decoder._forward_hooks
    with pytest.raises(RuntimeError, match='failure'):
        def fail(*args, **kwargs): raise RuntimeError('failure')
        forward_with_camera_kd(teacher, fail, student, x, Accelerator())
    assert teacher.camera_target is None and not student.camera_decoder._forward_hooks


def test_teacher_decode_retains_only_camera_features():
    teacher = BoundaryTeacher.__new__(BoundaryTeacher)
    torch.nn.Module.__init__(teacher)
    teacher.camera_decoder = torch.nn.Identity()
    # Identity cannot accept xpos; a tiny representative decoder can.
    class Decoder(torch.nn.Module):
        def forward(self, x, xpos=None): return x * 2
    teacher.camera_decoder = Decoder()
    teacher.camera_kd_enabled = True
    hidden = torch.randn(2, 6, 8, requires_grad=True)
    with patch.object(ABotReconNetwork, 'decode', return_value=(hidden, None, None)):
        result = teacher.decode()
    torch.testing.assert_close(teacher.camera_target, hidden * 2)
    assert not teacher.camera_target.requires_grad
    assert result[0] is hidden


def test_raw_rotation_alignment_and_frozen_actual_refiner():
    torch.manual_seed(4)
    head = AdjacentPoseHead(dim=16, hidden_dim=16, rot_correction_hidden_dim=16,
                            num_pose_tokens=2, rot_correction_kernel=3)
    head.rot_correction.requires_grad_(False)
    head.rot_correction.eval()
    x = torch.randn(1, 4, 5, 16, requires_grad=True)
    pose, state = head(x, return_state=True)
    gt = torch.eye(4).repeat(1, 4, 1, 1)
    angles = torch.tensor([0., .1, .2, .3])
    rv = torch.stack([angles*0, angles*0, angles], dim=-1)
    gt[0, :, :3, :3] = head._rotvec_to_mat(rv)
    views = [{'camera_pose': gt[:, i]} for i in range(4)]
    loss = base_rotation_loss({'camera_state': state}, views)
    assert .09 < loss.item() < .11
    # Force nonzero refiner sensitivity, as initial last-layer weights are zero.
    with torch.no_grad():
        for p in head.rot_correction.parameters():
            p.add_(torch.randn_like(p)*.01)
    pose, state = head(x, return_state=True)
    state['rotation_residual'].square().sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert all(p.grad is None for p in head.rot_correction.parameters())
    head.zero_grad(); x.grad = None
    pose, state = head(x, return_state=True)
    base_rotation_loss({'camera_state': state}, views).backward()
    assert head.delta_q_head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in head.rot_correction.parameters())


def test_config_and_checkpoint_plan():
    root = Path(__file__).resolve().parents[1]
    old = load_config(root/'configs/train/finetune_18_feature_kd_ddp.yaml')
    new = load_config(root/'configs/train/finetune_18_pose_kd_ddp.yaml')
    assert not old.freeze_rotation_refiner and old.camera_feature_kd_weight == old.base_rotation_weight == 0
    assert new.freeze_rotation_refiner and new.camera_feature_kd_weight == .05 and new.base_rotation_weight == .1
    assert old.data == new.data
    assert 'freeze_rotation_refiner' not in training_plan(old)
    assert training_plan(new)['freeze_rotation_refiner']
