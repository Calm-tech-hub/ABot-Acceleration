#!/bin/bash
# Resume the all-scope 32-frame run from epoch 20 through epoch 50.
# Activate the original training environment. Use the original GPU count.
set -euo pipefail
export TRAIN_CONFIG=configs/train/finetune_18_continue.yaml
bash "$(dirname -- "${BASH_SOURCE[0]}")/submit_finetune.sh"
