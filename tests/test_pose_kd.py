"""CPU regression checks for camera KD and the four-dataset training recipe."""
import sys
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from abot_accel.training.distillation import (BoundaryTeacher, forward_with_camera_kd,
                                             feature_loss)
from abot_recon.modeling.streaming.network import ABotReconNetwork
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



def test_config_and_checkpoint_plan():
    root = Path(__file__).resolve().parents[1]
    reference = load_config(root/'configs/train/finetune_16_mix4.yaml')
    for removed in (16, 18):
        cfg = load_config(root/f'configs/train/finetune_{removed}_pose_kd_ddp.yaml')
        assert cfg.camera_feature_kd_weight == .05
        assert cfg.feature_kd_weight == .1 and cfg.local_feature_kd_weight == 0
        assert cfg.trainable_scope == 'all'
        assert cfg.data == reference.data
        assert not hasattr(cfg, 'freeze_rotation_refiner')
        assert cfg.base_rotation_weight == 0
        assert training_plan(cfg)['camera_feature_kd_weight'] == .05
        assert cfg.resume is None and not cfg.auto_resume


def test_base_rotation_trial_and_gradients():
    from dataclasses import asdict
    from abot_accel.training.distillation import base_rotation_loss
    from abot_recon.modeling.pi3.models.layers.adjacent_pose_head import AdjacentPoseHead
    root = Path(__file__).resolve().parents[1]
    a = load_config(root/'configs/train/finetune_18_pose_kd_ddp.yaml')
    b = load_config(root/'configs/train/finetune_18_base_rotation_kd_ddp.yaml')
    differences = {k for k, v in asdict(a).items() if v != asdict(b)[k]}
    assert differences == {'base_rotation_weight', 'camera_feature_kd_weight', 'output_dir'}
    assert b.base_rotation_weight == .05 and b.camera_feature_kd_weight == 0
    assert training_plan(b)['base_rotation_weight'] == .05
    assert 'base_rotation_weight' not in training_plan(a)

    torch.manual_seed(8)
    head = AdjacentPoseHead(dim=16, hidden_dim=16, rot_correction_hidden_dim=16,
                            num_pose_tokens=2, rot_correction_kernel=3)
    x = torch.randn(1, 4, 5, 16, requires_grad=True)
    poses, state = head(x, return_state=True)
    gt = torch.eye(4).repeat(1, 4, 1, 1)
    angles = torch.tensor([0., .1, .2, .3])
    gt[0, :, :3, :3] = head._rotvec_to_mat(torch.stack([angles*0, angles*0, angles], -1))
    views = [{'camera_pose': gt[:, i]} for i in range(4)]
    prediction = {'camera_state': state}
    loss = base_rotation_loss(prediction, views)
    assert .09 < loss.item() < .11
    # The first identity and all translations are outside this supervision.
    changed = state['raw_adjacent_rel_poses'].clone()
    changed[:, 0, :3, :3] = 0
    changed[..., :3, 3] = 100
    torch.testing.assert_close(loss, base_rotation_loss(
        {'camera_state': {'raw_adjacent_rel_poses': changed}}, views))
    loss.backward(retain_graph=True)
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert head.delta_q_head.weight.grad.abs().sum() > 0
    assert all(p.requires_grad and p.grad is None for p in head.rot_correction.parameters())
    head.zero_grad()
    # Final-pose supervision still trains the refiner.
    poses[:, 1:, :3, :3].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.rot_correction.parameters())
    with pytest.raises(ValueError, match='at least two frames'):
        base_rotation_loss({'camera_state': {'raw_adjacent_rel_poses': changed[:, :1]}}, views[:1])
