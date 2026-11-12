"""Check that native training keeps main's distributed initialization order."""
from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from abot_accel.training import cli
from abot_recon.training.config import TrainConfig


def test_native_accelerator_initializes_after_indexing_without_extra_gpu_binding(tmp_path, monkeypatch):
    from abot_recon.training import trainer
    from abot_accel.compression.plan import CompressionPlan
    events = []
    cfg = TrainConfig(output_dir=str(tmp_path), validation_enabled=False)
    cfg.data.dl3dv.weight = 1
    monkeypatch.setattr(cli, "load_config", lambda path: cfg)
    def plan(*args):
        events.append("plan")
        return SimpleNamespace()
    monkeypatch.setattr(CompressionPlan, "load", plan)
    def loaders(*args, **kwargs):
        events.append("datasets")
        return {"dl3dv": SimpleNamespace(dataset=[0])}, None
    monkeypatch.setattr(cli, "build_train_loaders", loaders)
    def accelerator(*args):
        events.append("accelerator")
        raise RuntimeError("stop before real training")
    monkeypatch.setattr(trainer, "_training_accelerator", accelerator)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *args: pytest.fail("Extra manual CUDA binding"))
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    xformers = os.environ.get("XFORMERS_DISABLED")
    with pytest.raises(RuntimeError, match="stop before real training"):
        cli.main(["--config-file", "unused.yaml"])
    assert events == ["plan", "datasets", "accelerator"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == mask
    assert os.environ.get("XFORMERS_DISABLED") == xformers


def test_help_and_entrypoint_import_do_not_force_cuda_or_xformers_settings():
    code = r'''
import os, runpy, sys, torch
os.environ.pop("XFORMERS_DISABLED", None)
def reject_cuda(*args, **kwargs):
    raise RuntimeError("CLI help touched CUDA")
torch.cuda._lazy_init = reject_cuda
torch.cuda.get_device_capability = reject_cuda
runpy.run_path("train.py", run_name="startup_import_test")
assert "XFORMERS_DISABLED" not in os.environ
from abot_accel.training.cli import main
try:
    main(["--help"])
except SystemExit as error:
    assert error.code == 0
assert not any(name == "xformers" or name.startswith("xformers.") for name in sys.modules)
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
