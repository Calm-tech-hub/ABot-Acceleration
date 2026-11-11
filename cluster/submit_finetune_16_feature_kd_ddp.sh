#!/bin/bash
# Seven-dataset GT + terminal-feature KD. Single GPU or torchrun DDP.
set -euo pipefail
export ACCELERATE_USE_FSDP=false
export ACCELERATE_USE_DEEPSPEED=false
export TRAIN_REMOVED=16
export TRAIN_CONFIG=configs/train/finetune_16_feature_kd_ddp.yaml
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/submit_finetune.sh"
