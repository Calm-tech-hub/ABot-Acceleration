"""Check YAML-driven local/Slurm launch plans without a cluster or GPU."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("huawei_launcher", ROOT / "cluster/huawei_eval.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class HuaweiLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "scene with spaces & $characters"
        self.root.mkdir()
        self.config = self.root / "eval.yaml"
        cfg = OmegaConf.load(ROOT / "configs/eval/huawei.yaml")
        cfg.root = self.root.as_posix()
        cfg.manifest = (self.root / "shared reference.json").as_posix()
        cfg.checkpoint = (self.root / "weights/abot_recon_ema.safetensors").as_posix()
        cfg.output = (self.root / "model A").as_posix()
        cfg.cluster.python = sys.executable
        OmegaConf.save(cfg, self.config)
        self.cfg = launcher.load_config(self.config)

    def make_files(self):
        for field in ("rgb", "depth", "colmap"):
            Path(self.cfg[field]).mkdir(parents=True)
        weights = Path(self.cfg["checkpoint"])
        weights.parent.mkdir()
        weights.write_bytes(b"test placeholder, never loaded")
        (weights.parent / "compression.json").write_text("{}")

    def write_manifest(self):
        data = dict(format="abot-custom-v1", rgb_dir=self.cfg["rgb"], depth_dir=self.cfg["depth"],
                    colmap=self.cfg["colmap"], depth_kind="z", depth_factor=1., sequences=[])
        Path(self.cfg["manifest"]).write_text(json.dumps(data), encoding="utf-8")

    def test_interpolation_and_argument_boundaries(self):
        prepare, evaluate = launcher.commands(self.cfg)
        self.assertEqual(prepare[0], sys.executable)
        self.assertEqual(prepare[prepare.index("--rgb") + 1], str((self.root / "export/images").resolve()))
        self.assertIn(self.cfg["checkpoint"], evaluate)
        self.assertEqual(evaluate[evaluate.index("--backend") + 1], "flashinfer")
        self.assertFalse(Path(self.cfg["output"]).exists())

    def test_slurm_requests_one_gpu_and_preserves_scheduler_visibility(self):
        self.cfg["cluster"].update(account="account A", partition="gpu", exclude="node1,node2")
        self.cfg["local_gpu"] = "7"
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}):
            command, env = launcher.submission(self.config, self.cfg)
        self.assertIn("--gres=gpu:1", command)
        self.assertIn("--cpus-per-task=8", command)
        self.assertIn("--account=account A", command)
        self.assertEqual(command[-1], str(self.config.resolve()))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
        self.assertEqual(env["EVAL_PYTHON"], sys.executable)

    def test_local_pipeline_prepares_then_evaluates_and_reuses_manifest(self):
        self.make_files()
        self.cfg["local_gpu"] = "2"
        calls = []

        def run(command, **kwargs):
            calls.append((command, kwargs))
            if "prepare" in command:
                self.write_manifest()

        with patch.object(launcher.subprocess, "run", side_effect=run):
            launcher.run_pipeline(self.cfg, local=True)
            launcher.run_pipeline(self.cfg, local=True)
        self.assertEqual(len(calls), 3)
        self.assertIn("prepare", calls[0][0])
        self.assertIn("evaluate", calls[1][0])
        self.assertIn("evaluate", calls[2][0])
        self.assertEqual(calls[1][1]["env"]["CUDA_VISIBLE_DEVICES"], "2")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}), \
                patch.object(launcher.subprocess, "run", side_effect=run):
            launcher.run_pipeline(self.cfg, local=False)
        self.assertEqual(calls[-1][1]["env"]["CUDA_VISIBLE_DEVICES"], "3")

    def test_check_data_never_evaluates_or_requires_weights(self):
        for name in ("rgb", "depth", "colmap"):
            Path(self.cfg[name]).mkdir(parents=True)
        self.write_manifest()
        with patch.object(launcher.subprocess, "run") as run:
            launcher.run_pipeline(self.cfg, check_data=True)
        run.assert_not_called()

    def test_mismatched_manifest_and_nonempty_output_are_rejected(self):
        self.make_files()
        self.write_manifest()
        self.cfg["depth_factor"] = 2.
        with patch.object(launcher.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "depth settings"):
                launcher.run_pipeline(self.cfg)
        run.assert_not_called()
        out = Path(self.cfg["output"])
        out.mkdir()
        (out / "existing.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "empty/new"):
            launcher.validate_files(self.cfg)

    def test_invalid_yaml_fields_are_rejected(self):
        for field, value in (("backend", "cpu"), ("depth_factor", -1), ("depth_factor", True),
                             ("unknown", "x"), ("cluster", []), ("root", "relative/path")):
            cfg = OmegaConf.load(self.config)
            cfg[field] = value
            OmegaConf.save(cfg, self.config)
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                launcher.load_config(self.config)
            # Restore the baseline for the next independent invalid value.
            OmegaConf.save(OmegaConf.create(self.cfg), self.config)

    def test_shell_wrapper_and_sbatch_syntax(self):
        git = shutil.which("git")
        bash = Path(git).resolve().parents[1] / "bin/bash.exe" if os.name == "nt" and git else None
        bash = str(bash) if bash and bash.is_file() else shutil.which("bash")
        if not bash:
            self.skipTest("Bash is unavailable")
        for name in ("submit_huawei_eval.sh", "huawei_eval.sbatch"):
            result = subprocess.run([bash, "-n", (ROOT / "cluster" / name).as_posix()],
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([bash, (ROOT / "cluster/submit_huawei_eval.sh").as_posix(),
                                 "--config-file", self.config.as_posix(), "--local", "--dry-run"],
                                env={**os.environ, "EVAL_PYTHON": sys.executable},
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--checkpoint", result.stdout)
        self.assertFalse(Path(self.cfg["manifest"]).exists())


if __name__ == "__main__":
    unittest.main()
