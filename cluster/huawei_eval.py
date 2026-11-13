#!/usr/bin/env python3
"""Launch custom-data preparation and GPU evaluation from one YAML."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    fields = {"root", "rgb", "depth", "colmap", "manifest", "checkpoint", "output",
              "backend", "depth_kind", "depth_factor", "local_gpu", "cluster"}
    if not isinstance(cfg, dict) or set(cfg) - fields:
        raise ValueError("Evaluation YAML must be a mapping containing only documented fields")
    for name in ("root", "rgb", "depth", "colmap", "manifest", "checkpoint", "output"):
        value = cfg.get(name)
        if not isinstance(value, str) or not value.strip() or "\0" in value or not Path(value).is_absolute():
            raise ValueError(f"{name} must be a nonempty absolute path")
        cfg[name] = str(Path(value).resolve())
    if not cfg["checkpoint"].endswith(".safetensors"):
        raise ValueError("checkpoint must name a .safetensors file, not its directory")
    cfg.setdefault("backend", "flashinfer")
    cfg.setdefault("depth_kind", "z")
    cfg.setdefault("depth_factor", 1.0)
    if cfg["backend"] not in ("flashinfer", "sdpa") or cfg["depth_kind"] not in ("z", "range"):
        raise ValueError("Choose backend: flashinfer/sdpa; depth_kind: z/range")
    factor = cfg["depth_factor"]
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor <= 0:
        raise ValueError("depth_factor must be a positive finite number")
    gpu = cfg.get("local_gpu")
    if gpu is not None and (not isinstance(gpu, (int, str)) or isinstance(gpu, bool)
                            or not str(gpu).strip() or "\0" in str(gpu)):
        raise ValueError("local_gpu must be a GPU selector string/integer or null")
    cluster = cfg.get("cluster")
    if cluster is None:
        cluster = {}
    allowed = {"account", "partition", "exclude", "cpus_per_task", "time_limit", "python"}
    if not isinstance(cluster, dict) or set(cluster) - allowed:
        raise ValueError("cluster contains unsupported fields")
    cluster = dict(cluster)
    cluster.setdefault("cpus_per_task", 8)
    cluster.setdefault("time_limit", "24:00:00")
    cpus = cluster["cpus_per_task"]
    if isinstance(cpus, bool) or not isinstance(cpus, int) or cpus < 1:
        raise ValueError("cluster.cpus_per_task must be a positive integer")
    for name in ("account", "partition", "exclude", "time_limit", "python"):
        value = cluster.get(name)
        if value is not None and (not isinstance(value, str) or not value.strip() or "\0" in value):
            raise ValueError(f"cluster.{name} must be a nonempty string or null")
    if not cluster["time_limit"]:
        raise ValueError("cluster.time_limit is required")
    if cluster.get("python") and not Path(cluster["python"]).is_absolute():
        raise ValueError("cluster.python must be an absolute executable path")
    cfg["cluster"] = cluster
    return cfg


def commands(cfg):
    python = cfg["cluster"].get("python") or sys.executable
    base = [python, "-u", str(PROJECT_ROOT / "abot_custom_eval.py"), "--repo", str(PROJECT_ROOT)]
    prepare = base + ["prepare", "--rgb", cfg["rgb"], "--depth", cfg["depth"],
                      "--colmap", cfg["colmap"], "--manifest", cfg["manifest"],
                      "--depth-kind", cfg["depth_kind"], "--depth-factor", str(cfg["depth_factor"])]
    evaluate = base + ["evaluate", "--manifest", cfg["manifest"], "--checkpoint", cfg["checkpoint"],
                       "--backend", cfg["backend"], "--output", cfg["output"]]
    return prepare, evaluate


def validate_manifest(cfg):
    data = json.loads(Path(cfg["manifest"]).read_text(encoding="utf-8"))
    if data.get("format") != "abot-custom-v1":
        raise ValueError("Existing manifest has an unsupported format")
    for field, name in (("rgb_dir", "rgb"), ("depth_dir", "depth"), ("colmap", "colmap")):
        if Path(data[field]).resolve() != Path(cfg[name]).resolve():
            raise ValueError(f"Existing manifest disagrees with YAML {name}; choose a new manifest path")
    if data["depth_kind"] != cfg["depth_kind"] or data["depth_factor"] != cfg["depth_factor"]:
        raise ValueError("Existing manifest disagrees with YAML depth settings; choose a new manifest path")
    for seq in data["sequences"]:
        frames = seq["frames"]
        print(f"{seq['name']}: RGB={len(frames)}, poses={sum(r['c2w'] is not None for r in frames)}, "
              f"geometry_frames={sum(r['valid_pixels'] > 0 for r in frames)}", flush=True)


def validate_files(cfg, *, check_data=False):
    for name in ("root", "rgb", "depth", "colmap"):
        if not Path(cfg[name]).is_dir():
            raise ValueError(f"Missing {name} directory: {cfg[name]}")
    if not check_data:
        for path in (Path(cfg["checkpoint"]), Path(cfg["checkpoint"]).parent / "compression.json"):
            if not path.is_file():
                raise ValueError(f"Missing checkpoint file: {path}")
        output = Path(cfg["output"])
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError(f"Choose an empty/new output directory: {output}")


def run_pipeline(cfg, *, check_data=False, local=False, dry_run=False):
    prepare, evaluate = commands(cfg)
    if dry_run:
        print("Prepare if manifest is absent; otherwise validate and reuse it:", flush=True)
        print(shlex.join(prepare), flush=True)
        if not check_data:
            print(shlex.join(evaluate), flush=True)
        return
    validate_files(cfg, check_data=check_data)
    env = os.environ.copy()
    if local and cfg.get("local_gpu") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cfg["local_gpu"])
    if Path(cfg["manifest"]).exists():
        print(f"Reusing manifest: {cfg['manifest']}", flush=True)
    else:
        print(shlex.join(prepare), flush=True)
        subprocess.run(prepare, cwd=PROJECT_ROOT, env=env, check=True)
    validate_manifest(cfg)
    if not check_data:
        print(f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', 'inherited/default')}", flush=True)
        print(shlex.join(evaluate), flush=True)
        subprocess.run(evaluate, cwd=PROJECT_ROOT, env=env, check=True)


def submission(config_file, cfg):
    cluster = cfg["cluster"]
    logs = PROJECT_ROOT / "logs"
    command = ["sbatch", "--parsable", "--export=ALL", f"--chdir={PROJECT_ROOT}",
               "--nodes=1", "--ntasks=1", "--gres=gpu:1",
               f"--cpus-per-task={cluster['cpus_per_task']}", f"--time={cluster['time_limit']}",
               f"--output={logs}/huawei-eval-%j.out", f"--error={logs}/huawei-eval-%j.out"]
    for name in ("account", "partition", "exclude"):
        if cluster.get(name):
            command.append(f"--{name}={cluster[name]}")
    command += [str(PROJECT_ROOT / "cluster/huawei_eval.sbatch"),
                "--config-file", str(Path(config_file).resolve())]
    env = os.environ.copy()
    env.update(PROJECT_DIR=str(PROJECT_ROOT), EVAL_PYTHON=cluster.get("python") or sys.executable)
    return command, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true", help="Run on the current allocated GPU instead of submitting")
    mode.add_argument("--check-data", action="store_true", help="Prepare/validate the manifest on CPU; no submission")
    mode.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true", help="Print commands; no data loading, GPU use, or submission")
    args = parser.parse_args()
    cfg = load_config(args.config_file)
    if args.local or args.check_data or args.run:
        run_pipeline(cfg, local=args.local, check_data=args.check_data, dry_run=args.dry_run)
        return
    command, env = submission(args.config_file, cfg)
    print(f"Config: {args.config_file.resolve()}\nPython: {env['EVAL_PYTHON']}", flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    validate_files(cfg)
    (PROJECT_ROOT / "logs").mkdir(exist_ok=True)
    result = subprocess.run(command, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    if result.returncode:
        print(result.stderr, file=sys.stderr, end="")
        result.check_returncode()
    job = result.stdout.strip().split(";", 1)[0]
    print(f"Submitted job: {job}\nLog: {PROJECT_ROOT}/logs/huawei-eval-{job}.out\n"
          f"Final summary: {cfg['output']}/summary.json", flush=True)


if __name__ == "__main__":
    main()
