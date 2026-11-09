import sys
from pathlib import Path
import torch
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import abot_accel
from abot_recon.training.config import load_config
from abot_recon.training.trainer import configure_trainable_scope, build_optimizer


@pytest.mark.parametrize('decoder', [False, True])
def test_scope_optimizer_and_gradient_through_frozen_block(decoder):
    filename = 'finetune_18_pose_decoder64.yaml' if decoder else 'finetune_18_pose64.yaml'
    cfg = load_config(str(Path(__file__).resolve().parents[1] / 'configs/train' / filename))
    model = torch.nn.Module()
    for name in ('encoder', 'decoder', 'camera_decoder', 'point_decoder', 'point_head', 'conf_head'):
        model.add_module(name, torch.nn.Linear(3, 3))
    model.compensation = torch.nn.ModuleDict({'6': torch.nn.Linear(3, 3)})
    model.camera_head = torch.nn.ModuleDict({'base': torch.nn.Linear(3, 3), 'rot_correction': torch.nn.Linear(3, 3)})
    configure_trainable_scope(model, cfg.trainable_scope)
    optimizer = build_optimizer(model, cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    x = model.decoder(model.compensation['6'](torch.ones(2, 3)))
    x = model.camera_decoder(x)
    (model.camera_head['base'](x) + model.camera_head['rot_correction'](x)).square().sum().backward()
    optimizer.step()
    for name, p in model.named_parameters():
        expected = name.startswith(('compensation.', 'camera_head.'))
        expected = expected or (decoder and name.startswith('camera_decoder.'))
        assert p.requires_grad == expected
        if expected:
            assert p.grad is not None and torch.isfinite(p.grad).all()
        else:
            assert p.grad is None
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    for group in optimizer.param_groups:
        assert group['lr'] == (1e-6 if group['group_name'] == 'compensation' else 3e-7)
    assert cfg.data.num_frames == 64
    assert cfg.epochs * cfg.steps_per_epoch // cfg.gradient_accumulation_steps == 2000
