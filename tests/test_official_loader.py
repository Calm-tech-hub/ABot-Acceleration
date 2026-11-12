"""Exercise upstream strict safetensors loading without allocating the full GPU model."""
import hashlib
import json
from pathlib import Path
import sys
import subprocess
from types import ModuleType

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import abot_pose_eval
from abot_pose_eval.runtime import load_official_model, resolve_official_checkpoint
from abot_recon import model as upstream_model


class TinyOfficialNetwork(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.constructor = kwargs
        self.decoder = torch.nn.ModuleList([torch.nn.Linear(3, 3) for _ in range(36)])
        self.camera_head = torch.nn.Linear(3, 3)


@pytest.mark.parametrize('fp32', [True, False])
def test_original_safetensors_uses_official_constructor_and_strict_loader(tmp_path, monkeypatch, fp32):
    source = TinyOfficialNetwork()
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(.375)
    path = tmp_path / 'abot_recon.safetensors'
    save_file(source.state_dict(), str(path))
    module = ModuleType('abot_recon.modeling.streaming.network')
    module.ABotReconNetwork = TinyOfficialNetwork
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(upstream_model, 'resolve_attention_backend', lambda value: value)
    restored = load_official_model(path, device='cpu', paged_force_fp32=fp32)
    assert len(restored.decoder) == 36
    assert not restored.training
    assert not hasattr(restored, 'compensation')
    assert restored.paged_force_fp32 == fp32
    assert restored.use_paged_kv
    assert restored.constructor['gate_layers'] == list(range(36))
    assert restored.constructor['local_window_frames'] == 12
    assert restored.constructor['global_pos_encoding'] == 'rope3d'
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, source.state_dict()[name], rtol=0, atol=0)
    incomplete = dict(source.state_dict())
    del incomplete['decoder.35.weight']
    bad = tmp_path / 'pruned.safetensors'
    save_file(incomplete, str(bad))
    with pytest.raises(RuntimeError, match='Missing key'):
        load_official_model(bad, device='cpu', paged_force_fp32=fp32)


def test_only_safetensors_are_accepted(tmp_path):
    path = tmp_path / 'model.pt'
    path.touch()
    with pytest.raises(ValueError, match='official ABot-Recon .safetensors'):
        resolve_official_checkpoint(path)


def test_upstream_source_and_shared_protocol_provenance():
    vendor = ROOT / 'third_party/abot'
    manifest = json.loads((vendor / 'source_manifest.json').read_text())
    assert manifest['commit'] == '6e3b2e1257464a74dfceff22eb33190bd228276e'
    assert list(manifest['adaptations']) == ['abot_recon/modeling/streaming/paged_kv.py']
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((vendor / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == expected, name
    protocol = json.loads((ROOT / 'protocol_source.json').read_text())
    for name, expected in protocol['files'].items():
        assert hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == expected, name
    assert not (vendor / 'abot_recon/training').exists()
    assert not (ROOT / 'src/abot_accel').exists()


def test_actual_official_network_dependencies_import_without_training():
    code = """
import sys
sys.path.insert(0, 'src')
import abot_pose_eval
from abot_recon.modeling.streaming.network import ABotReconNetwork
from abot_recon.modeling.streaming.paged_kv import PagedKVCacheManager
assert not any('training' in name or name.startswith('abot_accel') for name in sys.modules)
"""
    run = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
