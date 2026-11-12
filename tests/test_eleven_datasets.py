"""CPU coverage of the YAML entrypoint and the three new RGB-D sources."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import abot_accel
from abot_accel.training.cli import build_parser
from abot_recon.training import data as data_module
from abot_recon.training.config import DATASET_NAMES, DataConfig, TrainConfig, load_config
from abot_recon.training.datasets import PreparedDataset
from abot_recon.training.loss import Pi3Loss, prepare_ground_truth

WEIGHTS = dict(dl3dv=27, waymo=30, arkit=20, scannetpp_seq=20,
               wildrgbd=6, scannet=20, tartanair=27, vkitti2=30,
               kitti360=30, ase=60, matrixcity=30)


def export(root, count=5):
    """Keep non-sorted manifest order to detect unintended filename sorting."""
    sequence = root / "sequences/scene"
    for name in ("images", "depths", "masks", "cameras"):
        (sequence / name).mkdir(parents=True)
    stems = [f"{i:05d}" for i in reversed(range(count))]
    summary = dict(name="scene", num_frames=count)
    (root / "manifest.json").write_text(json.dumps(dict(units="metres", sequences=[summary])))
    (sequence / "sequence.json").write_text(json.dumps(dict(
        depth_type="camera_z", pose="C2W_OpenCV", sampling="collection",
        frames=[dict(basename=stem) for stem in stems])))
    for index, stem in enumerate(stems):
        Image.new("RGB", (28, 14)).save(sequence / "images" / f"{stem}.jpg")
        np.save(sequence / "depths" / f"{stem}.npy", np.full((14, 28), 2, np.float32))
        mask = np.zeros((14, 28), bool)
        mask[0, 1] = True
        np.save(sequence / "masks" / f"{stem}.npy", mask)
        pose = np.eye(4, dtype=np.float32)
        pose[0, 3] = index
        k = np.array([[10., 0, 14], [0, 10., 7], [0, 0, 1]], np.float32)
        np.savez(sequence / "cameras" / f"{stem}.npz", camera_intrinsics=k, camera_pose=pose)
    return stems


def prepared_config(root, name, frames=3):
    cfg = TrainConfig(validation_enabled=False, pretrained="missing-base.safetensors",
                      weights_dir="missing-weights", removed=16)
    cfg.data = DataConfig(num_frames=frames, width=28, height=14, aug_crop=0,
                          aug_focal=1, preserve_fov_prob=1, sequence_consistent_aug_prob=0)
    cfg.data.dl3dv.weight = cfg.data.tartanground.weight = 0
    item = getattr(cfg.data, name)
    item.root, item.weight, item.num_workers = str(root), 1, 0
    return cfg


@pytest.mark.parametrize("name,frames,parts", [
    ("kitti360", 3, ("",)), ("ase", 8, ("",)),
    ("matrixcity", 3, ("aerial", "street")), ("matrixcity", 3, ("",)),
])
def test_export_to_native_gt_loss_and_backward(tmp_path, name, frames, parts):
    for part in parts:
        stems = export(tmp_path / part)
    cfg = prepared_config(tmp_path, name, frames)
    loaders, mixed = data_module.build_train_loaders(cfg.data, seed=7)
    dataset = loaders[name].dataset
    assert isinstance(dataset, PreparedDataset)
    assert tuple(dataset.part_ranges) == parts
    for part, indices in dataset.part_ranges.items():
        sample = dataset[indices.start]
        assert len(sample) == frames
        assert not sample[0]["valid_mask"][0, 1]
        prefix = f"{part}/" if part else ""
        assert all(view["label"].startswith(prefix + "scene/") for view in sample)
        if name != "ase":
            stride = 2 if name == "kitti360" else 1
            assert [view["label"].split("/")[-1] for view in sample] == stems[::stride][:frames]
            assert sample[1]["pts3d"][7, 14, 0] == stride
        else:
            assert len({view["label"] for view in sample}) < frames
    batch = next(iter(mixed))
    assert batch[0]["img"].shape == (1, 3, 14, 28)
    gt = prepare_ground_truth(batch)
    assert gt["dataset_names"] == [f"prepared_{name}"]
    assert not gt["camera_only"].any()
    points = (gt["local_points"] + 0.01).detach().requires_grad_()
    poses = gt["camera_poses"].detach().clone().requires_grad_()
    criterion = Pi3Loss()
    criterion.point_loss.align_resolution = 32
    loss, _ = criterion(dict(local_points=points, camera_poses=poses), batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(points.grad).all() and torch.isfinite(poses.grad).all()


def test_resize_and_bad_zip_refetch(tmp_path, monkeypatch):
    export(tmp_path)
    cfg = prepared_config(tmp_path, "matrixcity")
    cfg.data.width = 14
    loaders, _ = data_module.build_train_loaders(cfg.data, seed=3)
    dataset = loaders["matrixcity"].dataset
    original = dataset._get_views
    calls = []

    def flaky(*args):
        calls.append(1)
        if len(calls) == 1:
            raise BadZipFile("transient truncated NPZ")
        return original(*args)

    monkeypatch.setattr(dataset, "_get_views", flaky)
    sample = dataset[0]
    assert len(calls) == 2
    assert sample[0]["img"].shape == (3, 14, 14)
    assert sample[0]["valid_mask"].shape == (14, 14)
    assert sample[0]["camera_intrinsics"][0, 0] == 5


@pytest.mark.parametrize("field,value,message", [
    ("units", "millimetres", "must use metres"),
    ("pose", "W2C", "OpenCV C2W"), ("depth_type", "distance", "camera-z"),
    ("num_frames", 6, "frame counts differ"),
])
def test_invalid_export_is_rejected(tmp_path, field, value, message):
    export(tmp_path)
    path = tmp_path / ("manifest.json" if field in {"units", "num_frames"} else "sequences/scene/sequence.json")
    record = json.loads(path.read_text())
    if field == "num_frames":
        record["sequences"][0][field] = value
    else:
        record[field] = value
    path.write_text(json.dumps(record))
    cfg = prepared_config(tmp_path, "matrixcity")
    with pytest.raises(ValueError, match=message):
        data_module.build_train_loaders(cfg.data, seed=1)


@pytest.mark.parametrize("changes,message", [
    ({"root": ""}, "root is required"), ({"weight": -1}, "invalid weight"),
    ({"weight": float("nan")}, "invalid weight"), ({"max_refetch": 0}, "max_refetch"),
    ({"sampling": "other"}, "sampling"), ({"allow_repeat": True}, "requires allow_repeat"),
    ({"min_interval": 0}, "interval bounds"),
])
def test_invalid_prepared_yaml_is_rejected(tmp_path, changes, message):
    cfg = prepared_config(tmp_path, "matrixcity")
    for name, value in changes.items():
        setattr(cfg.data.matrixcity, name, value)
    path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.structured(cfg), path)
    with pytest.raises(ValueError, match=message):
        load_config(path)


@pytest.mark.parametrize("path", sorted((ROOT / "configs/train").glob("*.yaml")), ids=lambda p: p.stem)
def test_all_training_yaml_still_load(path):
    cfg = load_config(path)
    assert cfg.data.num_frames > 0


def test_eleven_config_and_loader_routing(monkeypatch):
    cfg = load_config(ROOT / "configs/train/finetune_16_mix11.yaml")
    assert cfg.removed == 16 and cfg.feature_kd_weight == 0 and cfg.feature_kd_teacher is None
    enabled = {name: getattr(cfg.data, name).weight for name in DATASET_NAMES if getattr(cfg.data, name).weight > 0}
    assert enabled == WEIGHTS
    assert sum(enabled.values()) == 300
    # User recipe: pure indoor/outdoor 40% each, each split 50/50 real/synthetic.
    assert sum(enabled[n] for n in ("arkit", "scannetpp_seq", "scannet")) == enabled["ase"] == 60
    assert sum(enabled[n] for n in ("waymo", "kitti360")) == 60
    assert sum(enabled[n] for n in ("vkitti2", "matrixcity")) == 60
    assert enabled["wildrgbd"] == 6
    assert enabled["dl3dv"] == enabled["tartanair"] == 27
    assert cfg.cluster.nodes * cfg.cluster.gpus_per_node == 32
    assert cfg.gradient_accumulation_steps == 1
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
    monkeypatch.setattr(data_module, "PreparedDataset", FakeDataset)
    for name in WEIGHTS.keys() - {"dl3dv", "kitti360", "ase", "matrixcity"}:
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
    assert received["kitti360"]["min_interval"] == 2
    assert received["ase"]["sampling"] == "foldback"
    assert received["matrixcity"]["max_interval"] == 1
    assert next(iter(mixed))[0]["img"].shape == (1, 3, 14, 28)


@pytest.mark.parametrize("alias,in_yaml", [("--config-file", True), ("--config", False)])
def test_cli_data_check_needs_no_model_or_weights(tmp_path, alias, in_yaml):
    export(tmp_path)
    cfg = prepared_config(tmp_path, "matrixcity")
    cfg.check_data = in_yaml
    path = tmp_path / "config with spaces.yaml"
    OmegaConf.save(OmegaConf.structured(cfg), path)
    command = [sys.executable, str(ROOT / "train.py"), alias, str(path)]
    if not in_yaml:
        command.append("--check-data")
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    report = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"dataset"')]
    assert report[0]["dataset"] == "matrixcity"
    assert report[0]["probability"] == 1
    assert report[0]["image_shape"] == [1, 3, 14, 28]


def test_cli_overrides_are_optional():
    args = build_parser().parse_args(["--config-file", "config.yaml"])
    assert args.removed is None and args.weights_dir is None
    args = build_parser().parse_args(["--config", "config.yaml", "--removed", "8"])
    assert args.removed == 8


def test_slurm_uses_yaml_and_discards_old_removal_override(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("submit_config", ROOT / "cluster/submit_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = load_config(ROOT / "configs/train/finetune_16_mix11.yaml")
    cfg.cluster.nodes, cfg.cluster.gpus_per_node = 2, 8
    cfg.cluster.python, cfg.cluster.partition = "/env with spaces/bin/python", "gpu"
    cfg.cluster.rendezvous_timeout = 900
    monkeypatch.setenv("TRAIN_REMOVED", "18")
    command, env = module.submission(tmp_path / "config with spaces.yaml", cfg)
    assert "--nodes=2" in command and "--gres=gpu:8" in command
    assert "--cpus-per-task=48" in command and "--partition=gpu" in command
    assert "--job-name=abot_finetune16" in command
    assert env["TRAIN_PYTHON"] == cfg.cluster.python
    assert env["TRAIN_RDZV_TIMEOUT"] == "900"
    assert "TRAIN_REMOVED" not in env
    assert env["TRAIN_CONFIG"] == str((tmp_path / "config with spaces.yaml").resolve())
