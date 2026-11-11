#!/bin/bash
# Activate the shared training environment before running this script.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
python=$(type -P python) || { echo 'Activate the training environment first.' >&2; exit 1; }
export TRAIN_REMOVED=${TRAIN_REMOVED:-18}
case "$TRAIN_REMOVED" in 4|8|12|16|18) ;; *) echo 'Unsupported removal budget'; exit 1 ;; esac
export TRAIN_CONFIG=${TRAIN_CONFIG:-configs/train/finetune_18.yaml}
read -r -p 'Nodes [1]: ' nodes; nodes=${nodes:-1}
read -r -p 'GPUs per node [4]: ' gpus; gpus=${gpus:-4}
read -r -p 'Time limit [24:00:00]: ' time_limit; time_limit=${time_limit:-24:00:00}
[[ "$nodes" =~ ^[1-9][0-9]*$ && "$gpus" =~ ^[1-9][0-9]*$ ]] || { echo 'Counts must be positive integers.' >&2; exit 1; }
mkdir -p "$project/logs"
printf 'Python: %s\nConfig: %s\nResources: %s nodes x %s GPUs\n' "$python" "$TRAIN_CONFIG" "$nodes" "$gpus"
job=$(PROJECT_DIR="$project" TRAIN_PYTHON="$python" GPUS_PER_NODE="$gpus" \
    sbatch --parsable --export=ALL --chdir="$project" \
    --job-name="abot_finetune${TRAIN_REMOVED}" \
    --account=riemann --partition=gpu_A6000_1 --exclude=node108 \
    --nodes="$nodes" --ntasks-per-node=1 --gres="gpu:$gpus" \
    --cpus-per-task="$((gpus * 6))" --time="$time_limit" \
    --output="$project/logs/finetune${TRAIN_REMOVED}-%j.out" \
    --error="$project/logs/finetune${TRAIN_REMOVED}-%j.out" \
    "$project/cluster/train.sbatch")
printf 'Submitted: %s\nView log:\n  tail -f "%s/logs/finetune%s-%s.out"\n' "$job" "$project" "$TRAIN_REMOVED" "${job%%;*}"
