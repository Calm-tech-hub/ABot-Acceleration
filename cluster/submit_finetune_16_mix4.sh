#!/bin/bash
# Four datasets, remove16, native GT loss, no teacher; single GPU or DDP.
set -euo pipefail
export ACCELERATE_USE_FSDP=false ACCELERATE_USE_DEEPSPEED=false
export TRAIN_REMOVED=16
export TRAIN_CONFIG=configs/train/finetune_16_mix4.yaml
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/submit_finetune.sh"
