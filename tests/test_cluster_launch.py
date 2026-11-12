"""Exercise the real shell launcher without Slurm, GPUs or a TCP rendezvous."""
import os
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from omegaconf import OmegaConf
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import abot_accel
from abot_recon.training.config import load_config


def bash_executable():
    if os.name == "nt":
        git = shutil.which("git")
        candidate = Path(git).resolve().parents[1] / "bin/bash.exe" if git else None
        if candidate and candidate.is_file():
            return str(candidate)
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash is required to exercise the Slurm shell launcher")
    return bash


@pytest.mark.parametrize("timeout,removed", [(None, None), ("900", "16")])
def test_fixed_node_shell_arguments_reach_pytorch(tmp_path, timeout, removed):
    capture = tmp_path / "launcher args.txt"
    env = os.environ.copy()
    env.pop("TRAIN_RDZV_TIMEOUT", None)
    env.pop("TRAIN_REMOVED", None)
    env.update(PROJECT_DIR=ROOT.as_posix(), TRAIN_PYTHON="/env with spaces/bin/python",
               TRAIN_CONFIG="/config with spaces/train.yaml", SLURM_NNODES="4",
               SLURM_NODEID="3", GPUS_PER_NODE="8", MASTER_ADDR="127.0.0.1",
               MASTER_PORT="29876", SLURM_JOB_ID="21798", CAPTURE=capture.as_posix(),
               LAUNCH_SCRIPT=(ROOT / "cluster/launch_node.sh").as_posix())
    env["NCCL_SOCKET_IFNAME"] = "=test0"  # Routing is covered separately below.
    if timeout:
        env["TRAIN_RDZV_TIMEOUT"] = timeout
    if removed:
        env["TRAIN_REMOVED"] = removed
    # Intercept exec so the actual shell script runs but no training is started.
    harness = 'exec() { printf "%s\\n" "$@" > "$CAPTURE"; }; source "$LAUNCH_SCRIPT"'
    run = subprocess.run([bash_executable(), "-c", harness], env=env,
                         capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stdout + run.stderr
    argv = capture.read_text().splitlines()
    assert argv[:4] == ["/env with spaces/bin/python", "-u", "-m", "torch.distributed.run"]
    assert "--rdzv_backend=static" in argv
    assert f"--rdzv_conf=timeout={timeout or '600'}" in argv
    assert "--node_rank=3" in argv and "--nnodes=4" in argv
    assert argv[argv.index("--config-file") + 1] == env["TRAIN_CONFIG"]
    assert "backend=static" in run.stdout and "node_rank=3/4" in run.stdout
    assert ("--removed" in argv) == bool(removed)

    from torch.distributed.run import config_from_args, parse_args
    from torch.distributed.elastic.rendezvous import RendezvousParameters
    from torch.distributed.elastic.rendezvous.static_tcp_rendezvous import create_rdzv_handler
    config, _, _ = config_from_args(parse_args(argv[4:]))
    assert config.rdzv_backend == "static" and config.rdzv_configs["rank"] == 3
    handler = create_rdzv_handler(RendezvousParameters(
        backend=config.rdzv_backend, endpoint=config.rdzv_endpoint, run_id=config.run_id,
        min_nodes=config.min_nodes, max_nodes=config.max_nodes, **config.rdzv_configs,
    ))
    assert handler.rank == 3 and handler.world_size == 4
    assert handler.timeout.total_seconds() == int(timeout or "600")


@pytest.mark.parametrize("timeout", [0, -1])
def test_invalid_rendezvous_timeout_is_rejected(tmp_path, timeout):
    config = OmegaConf.load(ROOT / "configs/train/finetune_16_mix11.yaml")
    config.cluster.rendezvous_timeout = timeout
    path = tmp_path / "config.yaml"
    OmegaConf.save(config, path)
    with pytest.raises(ValueError, match="cluster.rendezvous_timeout"):
        load_config(path)


def network_shell_env(tmp_path):
    env = os.environ.copy()
    for key in ("NCCL_SOCKET_IFNAME", "NCCL_SOCKET_FAMILY", "NCCL_IB_DISABLE", "NCCL_DEBUG",
                "GLOO_SOCKET_IFNAME", "TRAIN_REMOVED", "TRAIN_RDZV_TIMEOUT"):
        env.pop(key, None)
    env.update(PROJECT_DIR=ROOT.as_posix(), TRAIN_PYTHON="/unused/python", REAL_PYTHON=sys.executable,
               SLURM_NNODES="4", SLURM_NODEID="0", GPUS_PER_NODE="8", HOSTNAME="node0",
               MASTER_ADDR="node0", MASTER_PORT="41798", SLURM_JOB_ID="21798",
               SLURM_JOB_NODELIST="node[0-3]", CLUSTER_NODE_HOSTS="node0\nnode1\nnode2\nnode3",
               CAPTURE=(tmp_path / "network.txt").as_posix(), LOOKUPS=(tmp_path / "lookups.txt").as_posix(),
               LAUNCH_SCRIPT=(ROOT / "cluster/launch_node.sh").as_posix(),
               BATCH_SCRIPT=(ROOT / "cluster/train.sbatch").as_posix(),
               FAKE_DNS="127.0.0.1 STREAM local\n169.254.1.1 STREAM local\n10.2.0.11 STREAM peer",
               FAKE_ROUTE="10.2.0.11 dev eth4 src 10.2.0.10 uid 1000")
    return env


NETWORK_HARNESS = r'''
getent() { printf '%s\n' "$*" >> "$LOOKUPS"; printf '%s\n' "$FAKE_DNS"; }
ip() { printf '%s\n' "$FAKE_ROUTE"; }
exec() { printf '%s\n' "${NCCL_SOCKET_IFNAME:-}" "${NCCL_SOCKET_FAMILY:-}" > "$CAPTURE"; }
source "$LAUNCH_SCRIPT"
'''


@pytest.mark.parametrize("node_rank,peer", [(0, "node1"), (3, "node0")])
def test_nccl_selects_route_to_peer_including_rank_zero(tmp_path, node_rank, peer):
    env = network_shell_env(tmp_path)
    env["SLURM_NODEID"] = str(node_rank)
    run = subprocess.run([bash_executable(), "-c", NETWORK_HARNESS], env=env,
                         capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stdout + run.stderr
    assert Path(env["LOOKUPS"]).read_text().strip() == f"ahostsv4 {peer}"
    assert Path(env["CAPTURE"]).read_text().splitlines() == ["=eth4", "AF_INET"]
    assert f"peer={peer} (10.2.0.11)" in run.stdout
    assert "source=10.2.0.10, interface==eth4" in run.stdout


def test_nccl_explicit_interface_bypasses_auto_routing(tmp_path):
    env = network_shell_env(tmp_path)
    env.update(NCCL_SOCKET_IFNAME="=enp25s0f0", NCCL_SOCKET_FAMILY="AF_INET6")
    run = subprocess.run([bash_executable(), "-c", NETWORK_HARNESS], env=env,
                         capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not Path(env["LOOKUPS"]).exists()
    assert Path(env["CAPTURE"]).read_text().splitlines() == ["=enp25s0f0", "AF_INET6"]


def test_single_node_does_not_require_peer_routing(tmp_path):
    env = network_shell_env(tmp_path)
    env["SLURM_NNODES"] = "1"
    env.pop("CLUSTER_NODE_HOSTS")
    run = subprocess.run([bash_executable(), "-c", NETWORK_HARNESS], env=env,
                         capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not Path(env["LOOKUPS"]).exists()


@pytest.mark.parametrize("dns,route", [
    ("127.0.0.1 STREAM peer", "unused"),
    ("169.254.1.1 STREAM peer", "unused"),
    ("10.2.0.11 STREAM peer", "local 10.2.0.11 dev lo src 10.2.0.10"),
    ("10.2.0.11 STREAM peer", "10.2.0.11 dev eth4 src 127.0.0.1"),
    ("10.2.0.11 STREAM peer", "10.2.0.11 dev eth4 src 169.254.1.1"),
])
def test_nccl_bad_peer_or_route_fails_before_torchrun(tmp_path, dns, route):
    env = network_shell_env(tmp_path)
    env.update(FAKE_DNS=dns, FAKE_ROUTE=route)
    run = subprocess.run([bash_executable(), "-c", NETWORK_HARNESS], env=env,
                         capture_output=True, text=True, timeout=20)
    assert run.returncode != 0
    assert "NCCL on node0:" in run.stderr
    assert not Path(env["CAPTURE"]).exists()


@pytest.mark.parametrize("ib,debug", [(None, None), ("0", "WARN")])
def test_batch_exports_tmp_network_defaults_and_host_list(tmp_path, ib, debug):
    env = network_shell_env(tmp_path)
    if ib is not None:
        env.update(NCCL_IB_DISABLE=ib, NCCL_DEBUG=debug)
    harness = r'''
scontrol() { printf '%s\n' node0 node1 node2 node3; }
srun() {
    "$REAL_PYTHON" -c 'import os,json; from pathlib import Path; Path(os.environ["CAPTURE"]).write_text(json.dumps({k:os.environ.get(k) for k in ("NCCL_IB_DISABLE","NCCL_DEBUG","CLUSTER_NODE_HOSTS","MASTER_ADDR","MASTER_PORT")}))'
}
source "$BATCH_SCRIPT"
'''
    run = subprocess.run([bash_executable(), "-c", harness], env=env,
                         capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stdout + run.stderr
    captured = json.loads(Path(env["CAPTURE"]).read_text())
    assert captured == dict(NCCL_IB_DISABLE=ib or "1", NCCL_DEBUG=debug or "INFO",
                            CLUSTER_NODE_HOSTS="node0\nnode1\nnode2\nnode3",
                            MASTER_ADDR="node0", MASTER_PORT="41798")


def test_yaml_network_overrides_and_null_inheritance(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("submit_config", ROOT / "cluster/submit_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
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
