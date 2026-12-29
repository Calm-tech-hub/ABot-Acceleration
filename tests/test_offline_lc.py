"""Offline LC integration without a GPU, external weights or benchmark data."""
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_lc as cli
from abot_accel.evaluation import loop_runtime as rt
from abot_recon import loop_closure
from abot_recon.config import InferenceConfig
from abot_recon.sparse_loop.retrieval import RetrievalConfig, SaladDescriptorWorker


def test_input_formats_and_ambiguity(tmp_path):
    seq = "campus_train0_processed_aligned"
    saved = tmp_path / "scenes" / seq
    saved.mkdir(parents=True)
    x = np.tile(np.eye(4), (10, 1, 1))
    np.save(saved / "poses.npy", x[None, :, :3])
    np.testing.assert_array_equal(cli.load_pose(cli.find_pose(tmp_path, seq), 10), x)
    with pytest.raises(ValueError, match="expected 9"):
        cli.load_pose(saved / "poses.npy", 9)
    np.save(tmp_path / "campus_train0.poses.npy", x)
    with pytest.raises(ValueError, match="Ambiguous"):
        cli.find_pose(tmp_path, seq)
    x[:, 3, 3] = 0
    np.save(saved / "poses.npy", x)
    with pytest.raises(ValueError, match="rigid"):
        cli.load_pose(saved / "poses.npy", 10)


def test_worker_failure_does_not_deadlock():
    worker = SaladDescriptorWorker(RetrievalConfig(salad_checkpoint="", dino_checkpoint=""),
                                   torch.device("cpu"))
    worker.error = FileNotFoundError("DINO")
    with pytest.raises(RuntimeError, match="worker failed"):
        worker.submit(torch.zeros(1, 1, 3, 2, 2))


@pytest.mark.parametrize("loop", [True, False])
def test_single_scene(tmp_path, monkeypatch, loop):
    # Real metric, public infer_paths, FAISS retrieval and sparse interpolation.
    # Replace the GPU-only solver and learned components with controlled fixtures.
    n = 48
    frames = tmp_path / "sequences/04/image_2"
    frames.mkdir(parents=True)
    for i in range(n):
        Image.new("RGB", (24, 14), color=(i, 0, 0)).save(frames / f"{i:06}.png")
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = np.arange(n)
    poses[:, 1, 3] = np.sin(np.arange(n))
    (tmp_path / "poses").mkdir()
    np.savetxt(tmp_path / "poses/04.txt", poses[:, :3].reshape(n, -1))
    saved = tmp_path / "saved"
    saved.mkdir()
    np.save(saved / "04.poses.npy", poses)
    before = cli.digest(saved / "04.poses.npy")
    out = tmp_path / "new"
    args = ["--root", str(tmp_path), "--dataset", "kitti", "--scene", "04",
            "--poses", str(saved), "--output", str(out)]
    cli.main([*args, "--check-only"])
    assert not out.exists()
    for name in [*cli.ASSETS, "abot_recon_ema.safetensors"]:
        (tmp_path / name).write_bytes(b"test")
    args += ["--checkpoint", str(tmp_path), "--loop-dir", str(tmp_path)]
    worker = Mock()
    descriptors = np.eye(n, dtype=np.float32)
    if loop:
        descriptors[-1] = descriptors[0] + 0.01 * descriptors[-1]
    worker.finish.return_value = (descriptors, {"salad_cache_total_sec": 0.1})
    worker.submit.side_effect = lambda x: check_frame(x)
    monkeypatch.setattr(rt, "start_descriptor_worker", lambda **kwargs: worker)

    def check_frame(x):
        assert x.shape == (1, 1, 3, 280, 504)

    class MockNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._paged_manager = Mock()

        def inference_stream_iter(self, inputs, *, num_frames, output_keys, dense_output_indices):
            assert len(list(inputs)) == num_frames == 20
            assert output_keys == ["camera_poses"]
            return {"camera_poses": torch.eye(4).repeat(1, num_frames, 1, 1)}

    net = MockNetwork()
    wrapper = rt.SchurRuntime(InferenceConfig(device="cpu"), net)
    monkeypatch.setattr(rt, "load_runtime", lambda *unused: wrapper)
    solver = Mock(side_effect=lambda graph, *args: graph)
    monkeypatch.setattr(loop_closure, "_optimize_pose_graph_with_grad", solver)
    cli.main(args)
    assert solver.call_count == int(loop)
    assert net._paged_manager.reset.call_count == int(loop)
    assert worker.submit.call_count == n
    summary = json.loads((out / "summary.json").read_text())
    assert summary["edges"] == int(loop)
    assert abs(summary["macro"]["after_ate_m"]) < 1e-5
    assert (out / "scenes/04/camera_poses_loop.npy").is_file()
    assert (out / "per_scene.csv").is_file()
    assert cli.digest(saved / "04.poses.npy") == before
    with pytest.raises(ValueError, match="Choose a new"):
        cli.main(args)
    cli.main([*args, "--resume"])
    assert worker.submit.call_count == n
    (tmp_path / "abot_recon_ema.safetensors").write_bytes(b"other checkpoint")
    with pytest.raises(ValueError, match="Choose a new"):
        cli.main([*args, "--resume"])
    (saved / "protocol.json").write_text('{"sha256":"wrong"}')
    with pytest.raises(ValueError, match="Checkpoint SHA256"):
        cli.main([*args, "--resume"])
