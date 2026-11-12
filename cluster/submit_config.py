#!/usr/bin/env python3
"""Submit native ABot fine-tuning using one YAML, without interactive prompts."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abot_accel import PROJECT_ROOT
from abot_recon.training.config import load_config


def submission(config_file, cfg):
    cluster = cfg.cluster
    logs = PROJECT_ROOT / "logs"
    command = [
        "sbatch", "--parsable", "--export=ALL", f"--chdir={PROJECT_ROOT}",
        f"--job-name=abot_finetune{cfg.removed}", f"--nodes={cluster.nodes}",
        "--ntasks-per-node=1", f"--gres=gpu:{cluster.gpus_per_node}",
        f"--cpus-per-task={cluster.gpus_per_node * cluster.cpus_per_gpu}",
        f"--time={cluster.time_limit}",
        f"--output={logs}/finetune{cfg.removed}-%j.out",
        f"--error={logs}/finetune{cfg.removed}-%j.out",
    ]
    for option in ("account", "partition", "exclude"):
        value = getattr(cluster, option)
        if value:
            command.append(f"--{option}={value}")
    command.append(str(PROJECT_ROOT / "cluster/train.sbatch"))
    env = os.environ.copy()
    # The YAML owns the removal budget; discard inherited legacy overrides.
    env.pop("TRAIN_REMOVED", None)
    env.pop("TRAIN_RDZV_TIMEOUT", None)
    env.update(PROJECT_DIR=str(PROJECT_ROOT), TRAIN_PYTHON=cluster.python or sys.executable,
               GPUS_PER_NODE=str(cluster.gpus_per_node), TRAIN_CONFIG=str(Path(config_file).resolve()))
    if cluster.rendezvous_timeout is not None:
        env["TRAIN_RDZV_TIMEOUT"] = str(cluster.rendezvous_timeout)
    for field in ("nccl_ib_disable", "nccl_debug", "nccl_socket_ifname",
                  "nccl_socket_family", "gloo_socket_ifname"):
        value = getattr(cluster, field)
        if value is not None:
            env[field.upper()] = str(value)
    return command, env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print the submission without running sbatch")
    args = parser.parse_args(argv)
    cfg = load_config(args.config_file)
    command, env = submission(args.config_file, cfg)
    print(f"Config: {env['TRAIN_CONFIG']}\nPython: {env['TRAIN_PYTHON']}", flush=True)
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        (PROJECT_ROOT / "logs").mkdir(exist_ok=True)
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
