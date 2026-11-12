"""CPU regressions for optional imports and per-worker CUDA device mapping."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from abot_accel.training.cli import _bind_cuda_device


def cuda_mapping(monkeypatch, *, rank=3, world=8, count=8):
    monkeypatch.setenv("RANK", "27")
    monkeypatch.setenv("LOCAL_RANK", str(rank))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(world))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,4,5,6,7,8,9")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)


def test_local_rank_is_a_visible_ordinal_not_global_or_physical_id(monkeypatch):
    cuda_mapping(monkeypatch)
    calls, messages = [], []
    monkeypatch.setattr(torch.cuda, "set_device", calls.append)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda rank: f"GPU {rank}")
    _bind_cuda_device(messages.append)
    assert calls == [3]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3,4,5,6,7,8,9"
    assert "local_rank=3" in messages[0] and "visible_gpus=8" in messages[0]
    assert "cuda:3 (GPU 3)" in messages[1]


@pytest.mark.parametrize("rank,world,count", [(0, 8, 0), (7, 8, 4), (8, 8, 8), (-1, 8, 8)])
def test_invalid_visibility_fails_before_setting_device(monkeypatch, rank, world, count):
    cuda_mapping(monkeypatch, rank=rank, world=world, count=count)
    monkeypatch.setattr(torch.cuda, "set_device", lambda rank: pytest.fail("Invalid CUDA mapping used"))
    with pytest.raises(RuntimeError, match="Invalid CUDA worker mapping") as error:
        _bind_cuda_device(lambda message: None)
    assert f"visible_gpus={count}" in str(error.value)
    assert "CUDA_VISIBLE_DEVICES=" in str(error.value)


def test_cuda_initialization_failure_retains_original_error_and_context(monkeypatch):
    cuda_mapping(monkeypatch)
    def fail(rank):
        raise AssertionError("device < num_gpus")
    monkeypatch.setattr(torch.cuda, "set_device", fail)
    with pytest.raises(RuntimeError, match="before dataset indexing") as error:
        _bind_cuda_device(lambda message: None)
    assert isinstance(error.value.__cause__, AssertionError)
    assert "local_rank=3" in str(error.value) and "visible_gpus=8" in str(error.value)


def test_training_entrypoint_skips_broken_xformers_without_touching_cuda():
    code = r'''
import importlib.abc
import os
from pathlib import Path
import runpy
import sys
import torch
os.environ.pop("XFORMERS_DISABLED", None)
class RejectXformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "xformers" or fullname.startswith("xformers."):
            raise RuntimeError("xformers import triggered a CUDA probe")
sys.meta_path.insert(0, RejectXformers())
def reject_cuda(*args, **kwargs):
    raise RuntimeError("Import touched CUDA before worker binding")
torch.cuda._lazy_init = reject_cuda
torch.cuda.get_device_capability = reject_cuda
runpy.run_path("train.py", run_name="startup_import_test")
assert os.environ["XFORMERS_DISABLED"] == "1"
from abot_accel.training.model import build_training_model
from abot_recon.modeling.pi3.models.dinov2.layers import attention
assert not attention.XFORMERS_AVAILABLE
assert not any(name == "xformers" or name.startswith("xformers.") for name in sys.modules)
print("PASS: training model imports without xformers or CUDA initialization")
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS:" in result.stdout
