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
        assert not hasattr(cfg, 'base_rotation_weight')
        assert training_plan(cfg)['camera_feature_kd_weight'] == .05
        assert cfg.resume is None and not cfg.auto_resume
