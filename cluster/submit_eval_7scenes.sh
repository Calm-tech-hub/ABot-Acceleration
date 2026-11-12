#!/bin/bash
# One complete scene per GPU. Metrics are the unchanged native ABot protocol.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
python=$(type -P python)
read -r -p 'Model [finetuned/base, default finetuned]: ' model; model=${model:-finetuned}
args=()
case "$model" in
    finetuned)
        read -r -e -p 'Checkpoint directory (absolute path): ' checkpoint
        [[ "$checkpoint" == /* ]] || { echo 'Use an absolute checkpoint path.'; exit 1; }
        read -r -p 'Weights [ema/raw, default ema]: ' kind; kind=${kind:-ema}
        [[ "$kind" == ema || "$kind" == raw ]] || { echo 'Choose ema or raw.'; exit 1; }
        filename=abot_recon_ema.safetensors
        if [[ "$kind" == raw ]]; then filename=abot_recon.safetensors; args+=(--raw); fi
        [[ -f "$checkpoint/$filename" && -f "$checkpoint/compression.json" ]] || { echo 'Missing checkpoint weights or compression.json.'; exit 1; }
        args+=(--checkpoint "$checkpoint")
        ;;
    base)
        read -r -e -p 'Original ABot .safetensors (absolute path): ' weights
        [[ "$weights" == /* && -f "$weights" ]] || { echo 'Original weights not found.'; exit 1; }
        args+=(--base-weights "$weights")
        ;;
    *) echo 'Choose finetuned or base.'; exit 1 ;;
esac
read -r -e -p '7Scenes root (contains chess/, fire/, ...): ' root
read -r -e -p 'Output directory (new, absolute path): ' output
for path in "$root" "$output"; do
    [[ "$path" == /* ]] || { echo 'Use absolute paths.'; exit 1; }
done
[[ ! -e "$output" ]] || { echo 'Choose a new output directory.'; exit 1; }
read -r -p 'Attention backend [flashinfer/sdpa, default flashinfer]: ' backend; backend=${backend:-flashinfer}
[[ "$backend" == sdpa || "$backend" == flashinfer ]] || { echo 'Choose sdpa or flashinfer.'; exit 1; }
read -r -p 'Concurrent scenes / GPUs [2, maximum 7]: ' parallel; parallel=${parallel:-2}
[[ "$parallel" =~ ^[1-7]$ ]] || { echo 'Choose 1 through 7.'; exit 1; }
read -r -p 'CPU RAM per scene [64G]: ' memory; memory=${memory:-64G}
read -r -p 'Time limit [24:00:00]: ' limit; limit=${limit:-24:00:00}
read -r -p 'Exclude nodes [node108; enter none to disable]: ' exclude; exclude=${exclude:-node108}
read -r -p 'Specific node [empty = automatic]: ' nodes
read -r -p 'Save point-cloud PLYs [y/N]: ' ply; ply=${ply:-N}
[[ "$ply" =~ ^[yYnN]$ ]] || { echo 'Choose y or n.'; exit 1; }
if [[ "$ply" =~ ^[yY]$ ]]; then args+=(--save-ply); fi
resources=()
if [[ "$exclude" != none ]]; then resources+=(--exclude="$exclude"); fi
if [[ -n "$nodes" ]]; then
    [[ "$nodes" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo 'Specify one node; each scene uses one GPU on one node.'; exit 1; }
    [[ "$nodes" != "$exclude" ]] || { echo 'The selected node is excluded.'; exit 1; }
    resources+=(--nodelist="$nodes")
fi
# Checks do not create a CUDA context or load a checkpoint.
"$python" "$project/evaluate_7scenes.py" "${args[@]}" --root "$root" --check-environment
mkdir -p "$project/logs"
args+=(--root "$root" --output "$output" --backend "$backend")
job=$(PROJECT_DIR="$project" TRAIN_PYTHON="$python" \
    sbatch --parsable --export=ALL --chdir="$project" \
    --account=riemann --partition=gpu_A6000_1 --nodes=1 --ntasks=1 \
    --gres=gpu:1 --cpus-per-task=4 --mem="$memory" --time="$limit" \
    --array="0-6%${parallel}" "${resources[@]}" \
    --output="$project/logs/eval-7scenes-%A_%a.out" \
    --error="$project/logs/eval-7scenes-%A_%a.out" \
    "$project/cluster/eval_7scenes.sbatch" "${args[@]}")
job_id=${job%%;*}
printf 'Submitted: %s (7 scenes, at most %s GPUs)\n' "$job_id" "$parallel"
printf 'Queue: squeue -j %s\n' "$job_id"
printf 'Log: tail -f "%s/logs/eval-7scenes-%s_0.out"\n' "$project" "$job_id"
printf 'Final summary: %s/summary.json\n' "$output"
