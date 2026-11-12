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
read -r -p 'Attention backend [flashinfer/sdpa, default flashinfer]: ' backend; backend=${backend:-flashinfer}
[[ "$backend" == sdpa || "$backend" == flashinfer ]] || { echo 'Choose sdpa or flashinfer.' >&2; exit 1; }
for path in "$checkpoint" "$root" "$output"; do
    [[ "$path" == /* ]] || { echo 'Use absolute paths.' >&2; exit 1; }
done
read -r -p 'Time limit [24:00:00]: ' limit; limit=${limit:-24:00:00}
if [[ "$dataset" == kitti ]]; then scenes=11; else scenes=7; fi
if [[ -e "$output" ]]; then
    echo "Output path already exists; choose a new path: $output" >&2
    exit 1
fi
mkdir -p "$project/logs"
args=(--checkpoint "$checkpoint" --dataset "$dataset" --root "$root" --output "$output")
if [[ "$kind" == raw ]]; then args+=(--raw); fi
if [[ "$backend" == sdpa ]]; then args+=(--fp32-sdpa); fi
job=$(PROJECT_DIR="$project" TRAIN_PYTHON="$python" SCENE_COUNT="$scenes" \
    sbatch --parsable --export=ALL --chdir="$project" \
    --account=riemann --partition=gpu_A6000_1 --nodes=1 --ntasks=1 \
    --gres=gpu:1 --cpus-per-task=4 --time="$limit" \
    --array="0-$((scenes - 1))%${scenes}" \
    --output="$project/logs/eval-${dataset}-%A_%a.out" --error="$project/logs/eval-${dataset}-%A_%a.out" \
    "$project/cluster/eval.sbatch" "${args[@]}")
job_id=${job%%;*}
printf 'Submitted array: %s (%d scenes, up to %d GPUs)\n' "$job_id" "$scenes" "$scenes"
printf 'Queue: squeue -j %s\nLogs: %s/logs/eval-%s-%s_<scene-index>.out\n' \
    "$job_id" "$project" "$dataset" "$job_id"
printf 'Final summary: %s/summary.json\n' "$output"
