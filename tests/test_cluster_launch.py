"""Exercise the real shell launcher without Slurm, GPUs or a TCP rendezvous."""
import os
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
