#!/bin/bash
# Same Slurm allocation/torchrun launcher; FSDP is selected by the YAML.
set -euo pipefail
export TRAIN_CONFIG=configs/train/finetune_18_feature_kd_fsdp.yaml
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/submit_finetune.sh"
