#!/bin/bash
# Four-dataset GT + terminal and camera-decoder KD. Single GPU or torchrun DDP.
set -euo pipefail
export ACCELERATE_USE_FSDP=false
export ACCELERATE_USE_DEEPSPEED=false
export TRAIN_REMOVED=16
export TRAIN_CONFIG=configs/train/finetune_16_pose_kd_ddp.yaml
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/submit_finetune.sh"
