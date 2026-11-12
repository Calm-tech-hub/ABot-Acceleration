#!/usr/bin/env bash
# 登录节点执行，先激活评测使用的 conda 环境。只申请一张 GPU。
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
python=$(type -P python)
read -r -e -p 'Checkpoint directory: ' checkpoint
read -r -e -p "Original ABot weights [$project/weights/base/abot_recon.safetensors]: " base
base=${base:-$project/weights/base/abot_recon.safetensors}
read -r -e -p 'Image directory (e.g. sequences/00/image_2): ' frames
read -r -e -p 'Output directory (new): ' output
read -r -p 'Weights [ema/raw, default ema]: ' kind; kind=${kind:-ema}
[[ "$kind" == ema || "$kind" == raw ]] || { echo 'Choose ema or raw'; exit 1; }
read -r -p 'Node (blank = automatic): ' node
read -r -p 'Exclude nodes (blank = none): ' exclude
read -r -p 'Partition [gpu_A6000_1]: ' partition; partition=${partition:-gpu_A6000_1}
for path in "$checkpoint" "$frames" "$output" "$base"; do
    [[ "$path" == /* ]] || { echo 'Use absolute paths'; exit 1; }
done
args=(--base-weights "$base" --checkpoint "$checkpoint" --frames "$frames" --output "$output")
if [[ "$kind" == raw ]]; then args+=(--raw); fi
placement=()
if [[ -n "$node" ]]; then placement+=(--nodelist="$node"); fi
if [[ -n "$exclude" ]]; then placement+=(--exclude="$exclude"); fi
mkdir -p "$project/logs"
# 禁止共享所申请的 GPU；独占节点以尽量避免其他进程的干扰，可能需要排队。
job=$(PROJECT_DIR="$project" TRAIN_PYTHON="$python" \
    sbatch --parsable --export=ALL --chdir="$project" \
    --job-name=abot_benchmark --account=riemann --partition="$partition" \
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 --exclusive \
    --time=02:00:00 "${placement[@]}" \
    --output="$project/logs/benchmark-%j.out" --error="$project/logs/benchmark-%j.out" \
    "$project/cluster/benchmark.sbatch" "${args[@]}")
job=${job%%;*}
printf 'Submitted: %s\nLog: tail -F "%s/logs/benchmark-%s.out"\nResults: %s/summary.json\n' "$job" "$project" "$job" "$output"
