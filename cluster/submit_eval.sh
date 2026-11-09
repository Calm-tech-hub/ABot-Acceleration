#!/bin/bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
python=$(type -P python)
read -r -e -p 'Checkpoint directory (absolute path): ' checkpoint
read -r -p 'Dataset [kitti/vbr]: ' dataset
[[ "$dataset" == kitti || "$dataset" == vbr ]] || { echo 'Choose kitti or vbr.' >&2; exit 1; }
read -r -e -p 'Dataset root (KITTI dataset/ or VBR parent): ' root
read -r -e -p 'Output directory (new, absolute path): ' output
read -r -p 'Weights [ema/raw, default ema]: ' kind; kind=${kind:-ema}
[[ "$kind" == ema || "$kind" == raw ]] || { echo 'Choose ema or raw.' >&2; exit 1; }
for path in "$checkpoint" "$root" "$output"; do
    [[ "$path" == /* ]] || { echo 'Use absolute paths.' >&2; exit 1; }
done
read -r -p 'Time limit [24:00:00]: ' limit; limit=${limit:-24:00:00}
mkdir -p "$project/logs"
args=(--checkpoint "$checkpoint" --dataset "$dataset" --root "$root" --output "$output")
if [[ "$kind" == raw ]]; then args+=(--raw); fi
job=$(PROJECT_DIR="$project" TRAIN_PYTHON="$python" \
    sbatch --parsable --export=ALL --chdir="$project" \
    --account=riemann --partition=gpu_A6000_1 --nodes=1 --ntasks=1 \
    --gres=gpu:1 --cpus-per-task=4 --time="$limit" \
    --output="$project/logs/eval-${dataset}-%j.out" --error="$project/logs/eval-${dataset}-%j.out" \
    "$project/cluster/eval.sbatch" "${args[@]}")
printf 'Submitted: %s\nLog: %s/logs/eval-%s-%s.out\n' "$job" "$project" "$dataset" "${job%%;*}"
