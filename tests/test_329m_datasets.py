"""Check the two 329M stages against the same eleven-source recipe."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import abot_accel
from abot_recon.training import data as data_module
from abot_recon.training.config import DATASET_NAMES, load_config

WEIGHTS = dict(dl3dv=1.5, waymo=1.0, tartanair=1.0, scannet=0.8, scannetpp_seq=0.8,
               blendedmvs_seq=0.7, arkit=0.6, spring=0.4, wildrgbd=0.4, vkitti2=0.3,
               unreal4k_seq=0.1)


@pytest.mark.parametrize("path", sorted((ROOT / "configs/train").glob("*.yaml")), ids=lambda p: p.stem)
def test_all_training_yaml_still_load(path):
    cfg = load_config(path)
    assert cfg.data.num_frames > 0


@pytest.mark.parametrize("stage", [1, 2])
def test_eleven_config_and_loader_routing(monkeypatch, stage):
    cfg = load_config(ROOT / f"configs/train/finetune_schur_329m_stage{stage}.yaml")
    enabled = {name: getattr(cfg.data, name).weight for name in DATASET_NAMES if getattr(cfg.data, name).weight > 0}
    assert enabled == WEIGHTS
    assert sum(enabled.values()) == pytest.approx(7.6)
    assert cfg.data.tartanground.weight == cfg.data.dynamic_replica.weight == 0
    assert all(getattr(cfg.data, name).batch_size == 1 for name in enabled)
    assert cfg.data.arkit.camera_only
    received = {}

    class FakeDataset(torch.utils.data.Dataset):
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __len__(self):
            return 4

        def __getitem__(self, index):
            return [{"img": torch.zeros(3, 14, 28), "dataset": self.kwargs.get("name", "native")}]

    def fake_dl3dv(config, *, seed, training):
        return data_module._loader(FakeDataset(), config.dl3dv, seed=seed, shuffle=training)

    monkeypatch.setattr(data_module, "build_dl3dv_dataloader", fake_dl3dv)
    for name in WEIGHTS.keys() - {"dl3dv"}:
        monkeypatch.setitem(data_module._CUT3R_DATASETS, name, FakeDataset)
    for name in WEIGHTS:
        getattr(cfg.data, name).num_workers = 0
    loaders, mixed = data_module.build_train_loaders(cfg.data, seed=9)
    assert set(loaders) == set(WEIGHTS)
    assert dict(zip(mixed.names, mixed.weights)) == WEIGHTS
    for name, loader in loaders.items():
        assert next(iter(loader))[0]["img"].shape == (1, 3, 14, 28)
        if name != "dl3dv":
            received[name] = loader.dataset.kwargs
            assert received[name]["num_views"] == 32
            assert received[name]["resolution"] == (504, 280)
            assert received[name]["train_augmentation"] is True
    assert next(iter(mixed))[0]["img"].shape == (1, 3, 14, 28)


@pytest.mark.parametrize("stage", [1, 2])
def test_reuse_previous_paths_only(monkeypatch, tmp_path, stage):
    import json
    from abot_accel.training import cli_278m

    config = ROOT / f"configs/train/finetune_schur_329m_stage{stage}.yaml"
    previous = tmp_path / "previous.yaml"
    previous.write_text(json.dumps({"output_dir": "ignore-this-output", "data": {
        name: {"root": f"previous/{name}", "weight": 99} for name in WEIGHTS
    }}))
    monkeypatch.setenv("DATA_YAML", str(previous))
    monkeypatch.setattr(sys, "argv", [
        "train_329m.py", "--stage", str(stage), "--config", str(config),
        "--student-ckpt", "unused.pt", "--check-data",
    ])
    seen = {}

    def capture(data, **kwargs):
        for name in DATASET_NAMES:
            source = getattr(data, name)
            if source.weight > 0:
                seen[name] = (source.root, source.weight)
        return {}, None

    monkeypatch.setattr(cli_278m, "build_train_loaders", capture)
    cli_278m.main(variant="329m")
    assert seen == {name: (f"previous/{name}", w) for name, w in WEIGHTS.items()}
