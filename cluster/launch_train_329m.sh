#!/usr/bin/env bash
# Run on an allocated node. MIX11_YAML optionally supplies only the eleven data roots.
set -euo pipefail
base="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export STUDENT_VARIANT=329m
export STAGE="${STAGE:-1}"
config_stage=1
if [[ "$STAGE" == 2 ]]; then config_stage=2; fi
export CONFIG="${CONFIG:-$base/configs/train/finetune_schur_329m_stage$config_stage.yaml}"
export STUDENT_CKPT="${STUDENT_CKPT:-$base/weights/schur_329m/vitb_39blk_329m.pt}"
export ARCH_JSON="${ARCH_JSON:-$base/configs/schur_329m_arch.json}"
export OUTPUT_DIR="${OUTPUT_DIR:-$base/outputs/finetune_329m_stage$STAGE}"
exec bash "$base/cluster/launch_train_278m.sh" "$@"
