"""Reload complete trainer exports without original initialization artifacts."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from abot_accel.compression.network import CompressedABot
from abot_accel.compression.plan import CompressionPlan
from abot_accel.training import model as loader


def tiny_model(**kwargs):
    model = CompressedABot.__new__(CompressedABot)
    torch.nn.Module.__init__(model)
    model.dec_embed_dim = 3
    model.patch_start_idx = 1
    model.decoder = torch.nn.ModuleList([torch.nn.Linear(3, 3) for _ in range(36)])
    return model


@pytest.fixture
def checkpoint(tmp_path):
    plan = CompressionPlan.load(16, weights_dir=tmp_path / 'absent-original-weights')
    source = tiny_model()
    matrices = {b: [torch.eye(3) * (b + 1), torch.eye(3) * (b + 2)] for _, b in plan.cuts}
    source.configure_compression(plan.cuts, matrices)
    source.prepare_for_training()
    metadata = dict(removed=16, cuts=[list(c) for c in plan.cuts],
                    local_window_frames=12, max_frames=22000, patch_start=1)
    (tmp_path / 'compression.json').write_text(json.dumps(metadata))
    for name in ('abot_recon.safetensors', 'abot_recon_ema.safetensors'):
        save_file(source.state_dict(), str(tmp_path / name))
    return tmp_path, plan, source


@pytest.mark.parametrize('name', ['abot_recon.safetensors', 'abot_recon_ema.safetensors'])
@pytest.mark.parametrize('fp32', [False, True])
def test_reload_without_base_or_compensation_files(checkpoint, name, fp32):
    folder, plan, source = checkpoint
    assert not plan.base_weights.exists() and not plan.compensation_weights.exists()
    with patch.object(loader, 'build_released_network', side_effect=tiny_model), \
         patch.object(CompressionPlan, 'matrices', side_effect=AssertionError('External file read')):
        restored = loader.load_finetuned_model(folder / name, plan, device='cpu', paged_force_fp32=fp32)
    assert not restored.training
    assert restored.paged_force_fp32 == fp32
    assert restored.removed_blocks == source.removed_blocks
    assert restored.state_dict().keys() == source.state_dict().keys()
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, source.state_dict()[key], rtol=0, atol=0)
    hidden = torch.arange(24.).reshape(2, 4, 3)
    for boundary in source.compensation:
        torch.testing.assert_close(restored.compensation[boundary](hidden),
                                   source.compensation[boundary](hidden), rtol=0, atol=0)


@pytest.mark.parametrize('fault', ['missing_compensation', 'wrong_shape', 'missing_decoder', 'topology'])
def test_incomplete_or_incompatible_exports_fail(checkpoint, fault):
    folder, plan, _ = checkpoint
    path = folder / 'abot_recon_ema.safetensors'
    state = {key: value.clone() for key, value in load_file(str(path)).items()}
    if fault == 'missing_compensation':
        del state['compensation.6.special']
        expected = 'Incomplete fine-tuned checkpoint'
    elif fault == 'wrong_shape':
        state['compensation.6.special'] = torch.eye(2)
        expected = 'Invalid checkpoint compensation shape'
    elif fault == 'missing_decoder':
        del state['decoder.0.weight']
        expected = 'Missing key'
    else:
        metadata = json.loads((folder / 'compression.json').read_text())
        metadata['removed'] = 18
        (folder / 'compression.json').write_text(json.dumps(metadata))
        expected = 'topology differs'
    save_file(state, str(path))
    with patch.object(loader, 'build_released_network', side_effect=tiny_model), \
         pytest.raises((ValueError, RuntimeError), match=expected):
        loader.load_finetuned_model(path, plan, device='cpu')
