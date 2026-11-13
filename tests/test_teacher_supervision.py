"""CPU checks for two teacher features, frozen refiner, and raw/window GT losses."""
import copy
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import abot_accel
from abot_accel.training import distillation
from abot_recon.modeling.streaming.network import ABotReconNetwork
from abot_recon.modeling.pi3.models.layers.adjacent_pose_head import AdjacentPoseHead
from abot_recon.training.config import TrainConfig, load_config
from abot_recon.training.loss import CameraLoss, CameraLossConfig, PointLoss
from abot_recon.training.trainer import configure_trainable_scope, build_optimizer
from abot_recon.training.checkpoint import training_plan
from abot_recon.training.ema import ModelEMA


@pytest.fixture(autouse=True)
def small_cpu_workload():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class Tokens(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.proj = nn.Linear(incoming, outgoing)
    def forward(self, hidden, xpos=None):
        return self.proj(hidden)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 8)
    def forward(self, images, is_training=True):
        return self.proj(images.mean((-2, -1)))[:, None]


class Points(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 3)
    def forward(self, features, shape):
        return self.proj(features[0]).reshape(-1, 1, 1, 3).expand(-1, *shape, -1)


class TinyNetwork(ABotReconNetwork):
    """Use the actual network forward and actual released adjacent/refiner head."""
    def __init__(self):
        nn.Module.__init__(self)
        self.image_mean, self.image_std = 0.0, 1.0
        self.patch_start_idx = 5
        self.causal_global_attn = True
        self.use_global_points = self.train_conf = False
        self.point_z_log_max = 8.0
        self.camera_pose_mode, self.relative_camera_head_type = 'relative_adjacent', 'token_pair'
        self.encoder = Encoder()
        self.decoder = Tokens(8, 8)
        self.compensation = nn.ModuleDict({'6': nn.Linear(8, 8)})
        self.point_decoder = Tokens(8, 8)
        self.point_head = Points()
        self.camera_decoder = Tokens(8, 8)
        self.camera_head = AdjacentPoseHead(dim=8, hidden_dim=8, pair_hidden_dim=8,
                                           rot_correction_hidden_dim=8, rot_correction_kernel=3)
    def decode(self, hidden, frames, height, width, **kwargs):
        hidden = self.compensation['6'](self.decoder(hidden)).expand(-1, 6, -1)
        return hidden, hidden.new_zeros(hidden.shape[0], 6, 2), None


def teacher_config():
    cfg = TrainConfig(feature_kd_weight=0.02, camera_feature_kd_weight=0.02,
                      feature_kd_teacher='original-teacher', freeze_rotation_refiner=True,
                      mixed_precision='no', validation_enabled=False)
    cfg.loss.camera_pose_loss = 'dual_teacher'
    cfg.loss.camera_weight = 1.0
    cfg.loss.camera_alpha_rotation, cfg.loss.camera_alpha_translation = 2500.0, 1.0
    cfg.loss.camera_rotation_gap_weight = cfg.loss.camera_translation_gap_weight = 'none'
    cfg.loss.camera_alpha_corr_magnitude = cfg.loss.camera_alpha_corr_smooth = 1e-4
    return cfg


def pose_config(**kwargs):
    values = dict(pose_loss='dual_teacher', alpha_rotation=2500.0, alpha_translation=1.0,
                  rotation_gap_weight='none', translation_gap_weight='none',
                  alpha_corr_magnitude=0.0, alpha_corr_smooth=0.0)
    values.update(kwargs)
    return CameraLossConfig(**values)


def poses(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    value = torch.eye(4)[None, None].repeat(1, len(x), 1, 1)
    value[0, :, 0, 3] = x
    return value


def test_teacher_retains_camera_decoder_and_skips_all_prediction_heads(monkeypatch):
    cfg = teacher_config()
    model = TinyNetwork()
    monkeypatch.setattr(distillation, 'build_released_network', lambda **kwargs: model)
    monkeypatch.setattr(distillation, 'checkpoint_has_prefix', lambda *args: False)
    monkeypatch.setattr(distillation, 'load_model_checkpoint', lambda *args: None)
    teacher = distillation.build_teacher(cfg, 'cpu')
    assert hasattr(teacher, 'camera_decoder')
    assert not hasattr(teacher, 'camera_head') and not hasattr(teacher, 'point_decoder')
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    with torch.no_grad():
        result = teacher(torch.rand(1, 3, 3, 14, 14), features_only=True,
                         return_camera_features=True, long_sequence_parallel=True)
    assert result.keys() == {'backbone_features', 'camera_features'}
    assert result['backbone_features'].shape == result['camera_features'].shape == (3, 6, 8)
    assert not any(value.requires_grad for value in result.values())


def test_refiner_remains_out_of_optimizer_and_ema_while_features_train():
    torch.manual_seed(17)
    model, teacher = TinyNetwork(), TinyNetwork().requires_grad_(False).eval()
    cfg = teacher_config()
    configure_trainable_scope(model, 'all', freeze_rotation_refiner=True)
    optimizer = build_optimizer(model, cfg)
    ema = ModelEMA(model, decay=0.999)
    before = {name: value.clone() for name, value in model.camera_head.rot_correction.state_dict().items()}
    assert not model.camera_head.rot_correction.training
    assert not any('.rot_correction.' in name for name in ema.param_names)
    optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
    assert all(not p.requires_grad and id(p) not in optimized for p in model.camera_head.rot_correction.parameters())
    images = torch.rand(1, 4, 3, 14, 14)
    with torch.no_grad():
        target = teacher(images, features_only=True, return_camera_features=True, long_sequence_parallel=True)
    prediction = model(images, return_features=True, return_camera_features=True, long_sequence_parallel=True)
    losses = [distillation.feature_loss(prediction[key], target[key], 5)
              for key in ('backbone_features', 'camera_features')]
    loss = sum(0.02 * value for value in losses)
    # Both raw and post-refiner branches keep their graph.
    truth = poses([0, 0.1, 0.2, 0.3])
    pose_loss, _ = CameraLoss(pose_config())(prediction, {'camera_poses': truth}, torch.ones(1))
    (loss + pose_loss).backward()
    for module in (model.decoder, model.compensation, model.camera_decoder, model.camera_head.delta_t_head):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                   for p in module.parameters())
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    optimizer.step(); ema.update(model)
    for name, value in model.camera_head.rot_correction.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_refined_gt_gradient_passes_through_frozen_refiner(monkeypatch):
    torch.manual_seed(31)
    head = AdjacentPoseHead(dim=8, hidden_dim=8, pair_hidden_dim=8,
                           rot_correction_hidden_dim=8, rot_correction_kernel=3)
    head.rot_correction.requires_grad_(False).eval()
    with torch.no_grad():
        head.rot_correction.out.weight.normal_(std=0.2)
    def fixed_base(previous, current):
        return torch.eye(4)[None].repeat(previous.shape[0], 1, 1)
    monkeypatch.setattr(head, '_predict_delta', fixed_base)
    features = torch.randn(1, 4, 6, 8, requires_grad=True)
    refined, state = head(features, return_state=True)
    loss, _ = CameraLoss(pose_config(raw_pose_weight=0.0))(
        {'camera_poses': refined, 'camera_state': state}, {'camera_poses': poses([0, 0, 0, 0])}, torch.ones(1))
    loss.backward()
    assert features.grad is not None and features.grad.abs().sum() > 0
    assert torch.isfinite(features.grad).all()
    assert all(p.grad is None for p in head.rot_correction.parameters())


def test_refined_supervision_keeps_11_frame_pairs():
    target = poses(range(32))
    raw = poses([0] + [1]*31)
    prediction = {'camera_poses': target.clone(), 'camera_state': {'raw_adjacent_rel_poses': raw}}
    loss, details = CameraLoss(pose_config())(prediction, {'camera_poses': target}, torch.ones(1))
    assert loss.item() == 0
    assert details['camera_pairs'].item() == 286
    assert details['raw_pose_pairs'].item() == 31
    _, i, j = CameraLoss(pose_config())._pairs(target)
    assert int((j-i).max()) == 11 and not bool(((i == 0) & (j == 31)).any())


def test_raw_first_frame_identity_is_not_supervised():
    target = poses([0, 1, 2])
    raw = poses([1000, 1, 1]).requires_grad_()
    loss, details = CameraLoss(pose_config())(
        {'camera_poses': target, 'camera_state': {'raw_adjacent_rel_poses': raw}},
        {'camera_poses': target}, torch.ones(1))
    assert loss.item() == 0 and details['raw_pose_loss'].item() == 0
    loss.backward()
    assert torch.count_nonzero(raw.grad[0, 0]) == 0


@pytest.mark.parametrize('camera_only', [False, True])
def test_raw_and_refined_pose_use_one_pointloss_alignment(camera_only):
    count = 3
    prediction = {'local_points': torch.tensor([0., 0., 2.]).reshape(1, 1, 1, 1, 3).repeat(1, count, 1, 1, 1),
                  'camera_poses': poses([0, 0.4, 0.8]),
                  'camera_state': {'raw_adjacent_rel_poses': poses([0, 0.4, 0.4])}}
    truth = {'local_points': torch.tensor([0., 0., 1.]).reshape(1, 1, 1, 1, 3).repeat(1, count, 1, 1, 1),
             'valid_masks': torch.ones(1, count, 1, 1, dtype=torch.bool),
             'camera_poses': poses([0, 0.2, 0.4]), 'camera_only': torch.tensor([camera_only]),
             'dataset_names': ['synthetic']}
    if camera_only:
        prediction['local_points'].fill_(float('nan'))
        truth['valid_masks'].zero_()
        truth['camera_poses'] = poses([0, 1, 2])
    point = PointLoss(align_resolution=4)
    _, _, scale = point(prediction, truth)
    loss, details = CameraLoss(pose_config())(prediction, truth, scale)
    assert torch.isfinite(loss) and loss < 1e-10
    assert details['raw_pose_loss'] < 1e-10 and details['refined_pose_loss'] < 1e-10


def test_dual_supervision_requires_a_real_raw_pose_branch():
    with pytest.raises(ValueError, match='raw_adjacent_rel_poses'):
        CameraLoss(pose_config())({'camera_poses': poses([0, 1])}, {'camera_poses': poses([0, 1])}, torch.ones(1))


def test_new_template_and_resume_signature():
    cfg = load_config(ROOT/'configs/train/finetune_16_mix11_teacher.yaml')
    assert cfg.feature_kd_weight == cfg.camera_feature_kd_weight == 0.02
    assert cfg.freeze_rotation_refiner and cfg.student_init is None and cfg.resume is None
    assert not cfg.auto_resume
    assert cfg.feature_kd_teacher == cfg.pretrained
    assert cfg.loss.camera_max_pair_distance == 11
    assert cfg.loss.camera_alpha_rotation == 2500 and cfg.loss.camera_alpha_translation == 1
    assert cfg.loss.camera_raw_pose_weight == 1 and cfg.loss.camera_refined_pose_weight == 0.25
    assert cfg.loss.camera_weight * cfg.loss.camera_alpha_corr_magnitude == 1e-4
    original = training_plan(cfg)
    for modify in (lambda c: setattr(c, 'freeze_rotation_refiner', False),
                   lambda c: setattr(c, 'camera_feature_kd_weight', 0.01),
                   lambda c: setattr(c.loss, 'camera_max_pair_distance', 31)):
        other = copy.deepcopy(cfg); modify(other)
        assert training_plan(other) != original


@pytest.mark.parametrize('field,value', [('camera_feature_kd_weight', -0.1),
                                        ('camera_feature_kd_weight', float('nan'))])
def test_invalid_kd_weight_rejected(tmp_path, field, value):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(ROOT/'configs/train/finetune_16_mix11_teacher.yaml')
    cfg[field] = value
    path = tmp_path/'invalid.yaml'; OmegaConf.save(cfg, path)
    with pytest.raises(ValueError, match=field): load_config(path)


def test_native_trainer_restores_dual_kd_and_frozen_refiner_after_epoch_boundary(tmp_path, monkeypatch):
    from accelerate import Accelerator
    from safetensors.torch import load_file
    from abot_recon.training import trainer
    from abot_recon.training.data import MixedDataLoader, collate_views
    from abot_recon.training.checkpoint import is_complete_checkpoint

    class Clips(torch.utils.data.Dataset):
        def __len__(self): return 8
        def __getitem__(self, index):
            result = []
            for frame in range(3):
                pose = torch.eye(4); pose[0, 3] = frame * 0.1
                points = torch.zeros(14, 14, 3); points[..., 2] = 2
                points[..., 0] = pose[0, 3]
                result.append(dict(img=torch.full((3, 14, 14), 0.1*(index+frame+1)),
                                   pts3d=points, camera_pose=pose,
                                   valid_mask=torch.ones(14, 14, dtype=torch.bool),
                                   dataset='synthetic', camera_only=False))
            return result

    def loaders():
        loader = torch.utils.data.DataLoader(Clips(), batch_size=1, collate_fn=collate_views)
        return {'synthetic': loader}, MixedDataLoader({'synthetic': loader}, {'synthetic': 1}, 666)

    cfg = teacher_config()
    cfg.output_dir = str(tmp_path/'training')
    cfg.epochs, cfg.steps_per_epoch = 2, 4
    cfg.learning_rate = cfg.gate_learning_rate = cfg.corr_learning_rate = 0.001
    cfg.max_loss = 1e6
    cfg.data.num_frames = 3
    model = TinyNetwork()
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    before = copy.deepcopy(model.camera_head.rot_correction.state_dict())
    monkeypatch.setattr(distillation, 'build_teacher', lambda *args: teacher)
    save = trainer.save_checkpoint
    def stop_after_epoch(*args, **kwargs):
        result = save(*args, **kwargs)
        raise RuntimeError('simulated interruption after committed epoch')
    monkeypatch.setattr(trainer, 'save_checkpoint', stop_after_epoch)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        train, mixed = loaders()
        trainer.run_training(cfg, model, train, mixed,
                             accelerator=Accelerator(cpu=True, mixed_precision='no', step_scheduler_with_optimizer=False))
    first = Path(cfg.output_dir)/'checkpoint-0001'
    assert is_complete_checkpoint(first)
    ema = torch.load(first/'ema.pt', map_location='cpu', weights_only=False)
    assert not any('.rot_correction.' in name for name in ema['model'])
    cfg.resume = str(first)
    monkeypatch.setattr(trainer, 'save_checkpoint', save)
    resumed = TinyNetwork()
    train, mixed = loaders()
    trainer.run_training(cfg, resumed, train, mixed,
                         accelerator=Accelerator(cpu=True, mixed_precision='no', step_scheduler_with_optimizer=False))
    final = Path(cfg.output_dir)/'checkpoint-0002'
    assert is_complete_checkpoint(final)
    import json
    metadata = json.loads((final/'training_metadata.json').read_text())
    assert metadata['optimizer_step'] == 8
    assert metadata['training_plan']['freeze_rotation_refiner']
    assert metadata['training_plan']['camera_feature_kd_weight'] == 0.02
    for filename in ('abot_recon.safetensors', 'abot_recon_ema.safetensors'):
        state = load_file(str(final/filename))
        for name, value in before.items():
            torch.testing.assert_close(state['camera_head.rot_correction.'+name], value, rtol=0, atol=0)
    assert not resumed.camera_head.rot_correction.training
    assert all(p.grad is None and not p.requires_grad for p in resumed.camera_head.rot_correction.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    records = [json.loads(line) for line in (Path(cfg.output_dir)/'metrics.jsonl').read_text().splitlines()]
    updates = [row for row in records if row['phase'] == 'train']
    assert len(updates) == 8 and all(not row['train/skipped'] for row in updates)
    assert all('train/kd_camera' in row and 'train/raw_pose_loss' in row and 'train/refined_pose_loss' in row
               for row in updates)


def test_dual_template_cannot_silently_unfreeze_refiner(tmp_path):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(ROOT/'configs/train/finetune_16_mix11_teacher.yaml')
    cfg.freeze_rotation_refiner = False
    path = tmp_path/'unfrozen.yaml'; OmegaConf.save(cfg, path)
    with pytest.raises(ValueError, match='requires freeze_rotation_refiner=true'):
        load_config(path)
