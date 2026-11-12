#!/bin/bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
config_file=
dry_run=0
seven_scenes_split=auto
while (( $# )); do
    case "$1" in
        --config-file)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--config-file requires a YAML path.' >&2; exit 2; }
            config_file=$2; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        --help|-h)
            cat <<'HELP'
Usage: bash cluster/submit_eval.sh --config-file /absolute/path/eval.yaml [--dry-run]
Without --config-file, use the original interactive prompts.
YAML (requires OmegaConf from the training environment):

checkpoint: "/path/to/training/output/checkpoint-0020"
dataset: "kitti"  # kitti, vbr or 7scenes
seven_scenes_split: "auto"  # 7scenes only: auto, test, all
root: "/path/to/kitti/dataset"
output: "/path/to/evaluation/kitti_ema"
weights: "ema"  # ema or raw
backend: "sdpa"  # sdpa or flashinfer
cluster:
  account: null
  partition: null
  exclude: "node108,node110,node162,node114"
  cpus_per_task: 4
  time_limit: "24:00:00"
  max_parallel: 2  # Each concurrent scene requests one GPU.
  python: null  # Uses the active Python when omitted/null.
HELP
            exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done
python=$(type -P python)
account=riemann
partition=gpu_A6000_1
exclude=
cpus=4
parallel=
if [[ -n "$config_file" ]]; then
    config_values=$(mktemp)
    trap 'rm -f -- "$config_values"' EXIT
    "$python" - "$config_file" > "$config_values" <<'PY'
import sys
from omegaconf import OmegaConf

cfg = OmegaConf.to_container(OmegaConf.load(sys.argv[1]), resolve=True)
if not isinstance(cfg, dict):
    raise ValueError("Evaluation YAML must be a mapping")
unknown = set(cfg) - {"checkpoint", "dataset", "root", "output", "weights", "backend", "cluster", "seven_scenes_split"}
if unknown:
    raise ValueError(f"Unknown evaluation fields: {sorted(unknown)}")
cluster = cfg.get("cluster", {})
if cluster is None:
    cluster = {}
if not isinstance(cluster, dict):
    raise ValueError("cluster must be a mapping")
unknown = set(cluster) - {"account", "partition", "exclude", "cpus_per_task", "time_limit", "max_parallel", "python"}
if unknown:
    raise ValueError(f"Unknown cluster fields: {sorted(unknown)}")

def emit(key, value, *, required=False, number=False):
    if value is None:
        value = ""
    if number:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        value = str(value)
    if not isinstance(value, str) or "\0" in value or (required and not value.strip()):
        raise ValueError(f"{key} must be {'a nonempty' if required else 'a'} string")
    sys.stdout.buffer.write(key.encode() + b"\0" + value.encode() + b"\0")

for key in ("checkpoint", "dataset", "root", "output"):
    emit(key, cfg.get(key), required=True)
emit("kind", cfg.get("weights", "ema"), required=True)
emit("backend", cfg.get("backend", "sdpa"), required=True)
emit("seven_scenes_split", cfg.get("seven_scenes_split", "auto"), required=True)
emit("account", cluster.get("account"))
emit("partition", cluster.get("partition"))
emit("exclude", cluster.get("exclude"))
emit("cpus", cluster.get("cpus_per_task", 4), number=True)
emit("limit", cluster.get("time_limit", "24:00:00"), required=True)
if cluster.get("max_parallel") is not None:
    emit("parallel", cluster["max_parallel"], number=True)
if cluster.get("python") is not None:
    emit("python", cluster["python"], required=True)
PY
    # NUL-delimited values preserve spaces and shell characters without eval.
    while IFS= read -r -d '' key && IFS= read -r -d '' value; do
        printf -v "$key" '%s' "$value"
    done < "$config_values"
else
    read -r -e -p 'Checkpoint directory (absolute path): ' checkpoint
    read -r -p 'Dataset [kitti/vbr/7scenes]: ' dataset
    read -r -e -p 'Dataset root (KITTI dataset/, VBR parent, or 7Scenes parent): ' root
    read -r -e -p 'Output directory (new, absolute path): ' output
    read -r -p 'Weights [ema/raw, default ema]: ' kind; kind=${kind:-ema}
    read -r -p 'Attention backend [sdpa/flashinfer, default sdpa]: ' backend; backend=${backend:-sdpa}
    read -r -p 'Time limit [24:00:00]: ' limit; limit=${limit:-24:00:00}
fi
[[ "$dataset" == kitti || "$dataset" == vbr || "$dataset" == 7scenes ]] || { echo 'Choose kitti, vbr or 7scenes.' >&2; exit 1; }
[[ "$kind" == ema || "$kind" == raw ]] || { echo 'Choose ema or raw.' >&2; exit 1; }
[[ "$backend" == sdpa || "$backend" == flashinfer ]] || { echo 'Choose sdpa or flashinfer.' >&2; exit 1; }
[[ "$seven_scenes_split" == auto || "$seven_scenes_split" == test || "$seven_scenes_split" == all ]] || { echo 'Choose seven_scenes_split: auto, test or all.' >&2; exit 1; }
[[ "$dataset" == 7scenes || "$seven_scenes_split" == auto ]] || { echo 'seven_scenes_split applies only to 7scenes.' >&2; exit 1; }
for path in "$checkpoint" "$root" "$output"; do
    [[ "$path" == /* ]] || { echo 'Use absolute checkpoint/root/output paths.' >&2; exit 1; }
done
[[ -x "$python" ]] || { printf 'Python is not executable: %s\n' "$python" >&2; exit 1; }
if [[ "$dataset" == 7scenes ]]; then
    # Count exactly the same sequence selection used by the GPU jobs.
    scenes=$("$python" - "$project" "$root" "$seven_scenes_split" <<'PY'
import sys
sys.path.insert(0, str(__import__('pathlib').Path(sys.argv[1]) / 'src'))
from abot_accel.evaluation.data import scenes
print(len(scenes('7scenes', sys.argv[2], seven_scenes_split=sys.argv[3])))
PY
    )
elif [[ "$dataset" == kitti ]]; then scenes=11; else scenes=7; fi
parallel=${parallel:-$scenes}
if [[ -e "$output" ]]; then
    echo "Output path already exists; choose a new path: $output" >&2
    exit 1
fi
args=(--checkpoint "$checkpoint" --dataset "$dataset" --root "$root" --output "$output")
if [[ "$dataset" == 7scenes ]]; then args+=(--seven-scenes-split "$seven_scenes_split"); fi
if [[ "$kind" == raw ]]; then args+=(--raw); fi
if [[ "$backend" == sdpa ]]; then args+=(--fp32-sdpa); fi
command=(sbatch --parsable --export=ALL --chdir="$project"
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task="$cpus" --time="$limit"
    --array="0-$((scenes - 1))%${parallel}"
    --output="$project/logs/eval-${dataset}-%A_%a.out" --error="$project/logs/eval-${dataset}-%A_%a.out")
if [[ -n "$account" ]]; then command+=(--account="$account"); fi
if [[ -n "$partition" ]]; then command+=(--partition="$partition"); fi
if [[ -n "$exclude" ]]; then command+=(--exclude="$exclude"); fi
command+=("$project/cluster/eval.sbatch" "${args[@]}")
if (( dry_run )); then
    printf 'PROJECT_DIR=%q TRAIN_PYTHON=%q SCENE_COUNT=%q ' "$project" "$python" "$scenes"
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
mkdir -p "$project/logs"
job=$(PROJECT_DIR="$project" TRAIN_PYTHON="$python" SCENE_COUNT="$scenes" "${command[@]}")
job_id=${job%%;*}
printf 'Submitted array: %s (%d scenes, concurrency limit %d)\n' "$job_id" "$scenes" "$parallel"
printf 'Queue: squeue -j %s\nLogs: %s/logs/eval-%s-%s_<scene-index>.out\n' \
    "$job_id" "$project" "$dataset" "$job_id"
printf 'Final summary: %s/summary.json\n' "$output"
