#!/usr/bin/env bash
# Flexible multi-GPU launcher for ABot-Recon vitb_37blk_278M (37/75 blk, 277.8M, 4/6/8 x RTX 3090 24GB).
#
# Run from the repository root:
#   # 0. Download initial weights from GitHub Release into weights/schur_278m/:
#   gh release download schur-vitb-278m-weights-v1 -R Calm-tech-hub/ABot-Acceleration -D weights/schur_278m
#
#   # 1. Dry-run verify all 9 active datasets (0 GPU):
#   CHECK_DATA=1 bash cluster/launch_train_278m.sh
#
#   # 2. [Optional, ~2-3h] Stage 0: Fast 2D ViT-B -> ViT-L Encoder alignment on your 11 datasets:
#   STAGE=0 GPU_IDS=0,1,2,3 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_278m.sh
#
#   # 3. Stage 1 (freeze ViT-B backbone, train 0.8M bridge + 18L BB + 3 Heads, T=32, ~17.8 GiB/GPU):
#   GPU_IDS=0,1,2,3 EFF_BS=24 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_278m.sh
#   GPU_IDS=0,1,2,3,4,5 EFF_BS=24 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_278m.sh
#   GPU_IDS=0,1,2,3,4,5,6,7 EFF_BS=32 TEACHER=weights/base/abot_recon.safetensors bash cluster/launch_train_278m.sh
#
#   # 4. Stage 2 (unfreeze ALL 12L DINOv2-ViT-B @ 5e-6, T=32 ~18.7 GiB or T=24 ~15.0 GiB):
#   STAGE=2 GPU_IDS=0,1,2,3,4,5 EFF_BS=24 \
#     STUDENT_CKPT=outputs/finetune_278m_stage1/epoch_020/model_ema.safetensors \
#     ARCH_JSON=configs/schur_278m_arch.json \
#     TEACHER=weights/base/abot_recon.safetensors \
#     bash cluster/launch_train_278m.sh
#
#   # 5. [Optional] Stage 3 (point_decoder + point_head only polish, 0% ATE impact):
#   STAGE=3 GPU_IDS=0,1,2,3 EFF_BS=24 \
#     STUDENT_CKPT=outputs/finetune_278m_stage2/epoch_012/model_ema.safetensors \
#     ARCH_JSON=configs/schur_278m_arch.json \
#     TEACHER=weights/base/abot_recon.safetensors \
#     bash cluster/launch_train_278m.sh --epochs 3 --lr 1.0e-6

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

STUDENT_VARIANT="${STUDENT_VARIANT:-278m}"
STAGE="${STAGE:-1}"
NGPUS="${NGPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
EFF_BS="${EFF_BS:-24}"                  # Cleanly divisible by 4, 6, and 8 GPUs
NUM_FRAMES="${NUM_FRAMES:-}"            # Empty -> YAML default (Stage 1: 32, Stage 2: 32)
STAGE_YAML="${STAGE}"
[[ "${STAGE}" == "0" || "${STAGE}" == "3" ]] && STAGE_YAML="1"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/train/finetune_schur_278m_stage${STAGE_YAML}.yaml}"
STUDENT_CKPT="${STUDENT_CKPT:-${REPO_ROOT}/weights/schur_278m/vitb_37blk_278m.pt}"
ARCH_JSON="${ARCH_JSON:-}"
TEACHER="${TEACHER:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
ENCODER_LR="${ENCODER_LR:-5.0e-6}"
COMP_LR="${COMP_LR:-1.5e-5}"
MASTER_PORT="${MASTER_PORT:-29542}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECK_DATA="${CHECK_DATA:-0}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OPENCV_IO_ENABLE_OPENEXR=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

if [[ -n "${GPU_IDS}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
  IFS=',' read -ra _ARR <<< "${GPU_IDS}"
  NGPUS="${#_ARR[@]}"
fi

EXTRA_ARGS=(
  --config "${CONFIG}"
  --student-ckpt "${STUDENT_CKPT}"
  --stage "${STAGE}"
  --eff-bs "${EFF_BS}"
  --encoder-lr "${ENCODER_LR}"
  --comp-lr "${COMP_LR}"
)
[[ -n "${NUM_FRAMES}" ]] && EXTRA_ARGS+=(--num-frames "${NUM_FRAMES}")
[[ -n "${ARCH_JSON}" ]] && EXTRA_ARGS+=(--arch "${ARCH_JSON}")
[[ -n "${TEACHER}" ]] && EXTRA_ARGS+=(--teacher "${TEACHER}")
[[ -n "${OUTPUT_DIR}" ]] && EXTRA_ARGS+=(--output-dir "${OUTPUT_DIR}")

cd "${REPO_ROOT}"

if [[ "${CHECK_DATA}" == "1" ]]; then
  echo "[CHECK_DATA] Verifying one batch per active dataset (CPU only)..."
  exec "${PYTHON_BIN}" "${REPO_ROOT}/train_${STUDENT_VARIANT}.py" "${EXTRA_ARGS[@]}" --check-data "$@"
fi

echo "================================================================"
echo "Launching ABot-Recon ${STUDENT_VARIANT} Stage ${STAGE}"
echo "  NGPUS=${NGPUS} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
echo "  EFF_BS=${EFF_BS} | NUM_FRAMES=${NUM_FRAMES:-yaml-default}"
echo "  CONFIG=${CONFIG}"
echo "  STUDENT_CKPT=${STUDENT_CKPT}"
echo "================================================================"

exec "${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="${NGPUS}" \
  --master_port="${MASTER_PORT}" \
  "${REPO_ROOT}/train_${STUDENT_VARIANT}.py" \
  "${EXTRA_ARGS[@]}" "$@"
