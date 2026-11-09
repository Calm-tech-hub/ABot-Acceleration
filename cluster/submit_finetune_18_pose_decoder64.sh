#!/bin/bash
# Same 64-frame experiment, additionally unfreeze camera_decoder.
# Choose 1 node x 8 GPUs for effective batch 32 (accumulation=4).
set -euo pipefail
export TRAIN_CONFIG=configs/train/finetune_18_pose_decoder64.yaml
bash "$(dirname -- "${BASH_SOURCE[0]}")/submit_finetune.sh"
