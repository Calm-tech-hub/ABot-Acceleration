#!/bin/bash
# Activate the working ABot training environment, then submit on the login node.
# New seven-dataset run; checkpoints live in remove18_mix7, separate from mix4.
set -euo pipefail
export TRAIN_CONFIG=configs/train/finetune_18_mix7.yaml
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/submit_finetune.sh"
