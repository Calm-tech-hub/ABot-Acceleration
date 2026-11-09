#!/bin/bash
# Activate pi3Train_dhyao, then run this script on the Slurm login node.
# Select 1 node and 8 GPUs for global batch 32 (accumulation=4).
set -euo pipefail
export TRAIN_CONFIG=configs/train/finetune_18_pose128.yaml
bash "$(dirname -- "${BASH_SOURCE[0]}")/submit_finetune.sh"
