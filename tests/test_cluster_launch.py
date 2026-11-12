"""Compare the real launcher with main 3bdd61b without Slurm or GPUs."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import abot_accel
from abot_recon.training.config import load_config

NETWORK_KEYS = ("NCCL_IB_DISABLE", "NCCL_DEBUG", "NCCL_SOCKET_IFNAME", "NCCL_SOCKET_FAMILY",
                "GLOO_SOCKET_IFNAME", "CUDA_VISIBLE_DEVICES", "TORCH_ELASTIC_WORKER_IDENTICAL")


def bash_executable():
    if os.name == "nt":
        git = shutil.which("git")
        candidate = Path(git).resolve().parents[1] / "bin/bash.exe" if git else None
        if candidate and candidate.is_file():
            return str(candidate)
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash is required")
    return bash


def shell_env(tmp_path, nodes=2):
    env = os.environ.copy()
    for key in (*NETWORK_KEYS, "TRAIN_RDZV_TIMEOUT"):
        env.pop(key, None)
    env.update(PROJECT_DIR=ROOT.as_posix(), TRAIN_PYTHON="/env with spaces/bin/python",
               TRAIN_CONFIG="/config with spaces/train.yaml", TRAIN_REMOVED="16",
               SLURM_NNODES=str(nodes), SLURM_NODEID=str(nodes - 1), GPUS_PER_NODE="8",
               MASTER_ADDR="node0", MASTER_PORT="29876", SLURM_JOB_ID="21807",
               CUDA_VISIBLE_DEVICES="2,3,4,5,6,7,8,9", REAL_PYTHON=sys.executable,
               CAPTURE=(tmp_path / "args.txt").as_posix(),
               ENV_CAPTURE=(tmp_path / "env.json").as_posix())
    return env


HARNESS = r'''
getent() { echo 'Unexpected forced NIC lookup' >&2; return 99; }
ip() { echo 'Unexpected forced NIC lookup' >&2; return 99; }
exec() {
    printf '%s\n' "$@" > "$CAPTURE"
    "$REAL_PYTHON" -c 'import json,os; print(json.dumps({k:os.environ.get(k) for k in ("NCCL_IB_DISABLE","NCCL_DEBUG","NCCL_SOCKET_IFNAME","NCCL_SOCKET_FAMILY","GLOO_SOCKET_IFNAME","CUDA_VISIBLE_DEVICES","TORCH_ELASTIC_WORKER_IDENTICAL")}))' > "$ENV_CAPTURE"
}
source "$LAUNCH_SCRIPT"
'''


def launch(env, script):
    env = dict(env, LAUNCH_SCRIPT=script.as_posix())
    run = subprocess.run([bash_executable(), "-c", HARNESS], env=env,
                         capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stdout + run.stderr
    argv = Path(env["CAPTURE"]).read_text().splitlines()
    environment = json.loads(Path(env["ENV_CAPTURE"]).read_text())
    return argv, environment


@pytest.mark.parametrize("nodes", [1, 2, 4])
@pytest.mark.parametrize("explicit", [False, True])
def test_default_launch_matches_main_and_preserves_environment(tmp_path, nodes, explicit):
    env = shell_env(tmp_path, nodes)
    if explicit:
        env.update(NCCL_IB_DISABLE="0", NCCL_DEBUG="WARN", NCCL_SOCKET_IFNAME="=ib0",
                   NCCL_SOCKET_FAMILY="AF_INET6", GLOO_SOCKET_IFNAME="eth9",
                   TORCH_ELASTIC_WORKER_IDENTICAL="0")
    baseline, before = launch(env, ROOT / "tests/fixtures/main_launch_node.sh")
    current, after = launch(env, ROOT / "cluster/launch_node.sh")
    baseline = ["--config-file" if arg == "--config" else arg for arg in baseline]
    assert current == baseline
    assert after == before == {key: env.get(key) for key in NETWORK_KEYS}
    assert "--rdzv_backend=c10d" in current
    assert not any(arg.startswith("--rdzv_conf") for arg in current)
    from torch.distributed.run import config_from_args, parse_args
    cfg, _, _ = config_from_args(parse_args(current[4:]))
    assert cfg.rdzv_backend == "c10d"


def test_yaml_removed_does_not_get_an_implicit_cli_override(tmp_path):
    env = shell_env(tmp_path)
    env.pop("TRAIN_REMOVED")
    argv, _ = launch(env, ROOT / "cluster/launch_node.sh")
    assert "--removed" not in argv


def test_rendezvous_timeout_is_an_explicit_opt_in(tmp_path):
    env = shell_env(tmp_path)
    env["TRAIN_RDZV_TIMEOUT"] = "900"
    argv, _ = launch(env, ROOT / "cluster/launch_node.sh")
    assert "--rdzv_conf=join_timeout=900,read_timeout=900" in argv


@pytest.mark.parametrize("timeout", [0, -1])
def test_invalid_rendezvous_timeout_is_rejected(tmp_path, timeout):
    config = OmegaConf.load(ROOT / "configs/train/finetune_16_mix11.yaml")
    config.cluster.rendezvous_timeout = timeout
    path = tmp_path / "config.yaml"
    OmegaConf.save(config, path)
    with pytest.raises(ValueError, match="cluster.rendezvous_timeout"):
        load_config(path)


def submit_module():
    spec = importlib.util.spec_from_file_location("submit_config", ROOT / "cluster/submit_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_yaml_network_defaults_inherit_main_environment(tmp_path, monkeypatch):
    module = submit_module()
    cfg = load_config(ROOT / "configs/train/finetune_16_mix11.yaml")
    assert cfg.cluster.rendezvous_timeout is None
    for field in ("nccl_ib_disable", "nccl_debug", "nccl_socket_ifname",
                  "nccl_socket_family", "gloo_socket_ifname"):
        assert getattr(cfg.cluster, field) is None
        monkeypatch.delenv(field.upper(), raising=False)
    monkeypatch.setenv("TRAIN_RDZV_TIMEOUT", "old-override")
    _, env = module.submission(tmp_path / "config.yaml", cfg)
    assert "TRAIN_RDZV_TIMEOUT" not in env
    assert all(key not in env for key in NETWORK_KEYS if key not in
               {"CUDA_VISIBLE_DEVICES", "TORCH_ELASTIC_WORKER_IDENTICAL"})


def test_yaml_network_explicit_overrides_and_null_inheritance(tmp_path, monkeypatch):
    module = submit_module()
    cfg = load_config(ROOT / "configs/train/finetune_16_mix11.yaml")
    values = dict(nccl_ib_disable=0, nccl_debug="WARN", nccl_socket_ifname="=enp0s1",
                  nccl_socket_family="AF_INET", gloo_socket_ifname="enp0s1")
    for field, value in values.items():
        monkeypatch.setenv(field.upper(), "inherited")
        setattr(cfg.cluster, field, value)
    _, env = module.submission(tmp_path / "config.yaml", cfg)
    assert all(env[field.upper()] == str(value) for field, value in values.items())
    for field in values:
        setattr(cfg.cluster, field, None)
    _, env = module.submission(tmp_path / "config.yaml", cfg)
    assert all(env[field.upper()] == "inherited" for field in values)
