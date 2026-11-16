#!/bin/bash
# Trial B: four datasets, native GT + terminal KD + base rotation GT.
set -euo pipefail
export ACCELERATE_USE_FSDP=false
export ACCELERATE_USE_DEEPSPEED=false
export TRAIN_REMOVED=18
export TRAIN_CONFIG=configs/train/finetune_18_base_rotation_kd_ddp.yaml
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/submit_finetune.sh"
