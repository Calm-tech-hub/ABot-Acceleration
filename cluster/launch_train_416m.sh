#!/usr/bin/env bash
# Flexible multi-GPU launcher for ABot-Recon ultra_51blk_416M (4 / 6 / 8 x RTX 3090 24GB).
#
# Run from the repository root:
#   # 0. Download initial weights from GitHub Release into weights/schur_416m/:
#   gh release download schur-416m-weights-v1 -R Calm-tech-hub/ABot-Acceleration -D weights/schur_416m
#
#   # 1. Dry-run verify all 9 active datasets (0 GPU):
#   CHECK_DATA=1 bash cluster/launch_train_416m.sh
#
#   # 2. Stage 1 (Encoder frozen, T=32, ~19.5 GiB/GPU) on 4 / 6 / 8 GPUs:
#   GPU_IDS=0,1,2,3 EFF_BS=24 bash cluster/launch_train_416m.sh
#   GPU_IDS=0,1,2,3,4,5 EFF_BS=24 bash cluster/launch_train_416m.sh
#   GPU_IDS=0,1,2,3,4,5,6,7 EFF_BS=32 bash cluster/launch_train_416m.sh
#
#   # 3. Stage 2 (Unfreeze 184M Encoder @ 1e-6, T=24, ~17.8 GiB/GPU):
#   STAGE=2 GPU_IDS=0,1,2,3,4,5 EFF_BS=24 \
#     STUDENT_CKPT=outputs/finetune_416m_stage1/epoch_020/model_ema.safetensors \
#     ARCH_JSON=configs/schur_416m_arch.json \
#     bash cluster/launch_train_416m.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

STAGE="${STAGE:-1}"
NGPUS="${NGPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
EFF_BS="${EFF_BS:-24}"                  # 24 is cleanly divisible by 4, 6, and 8 GPUs
NUM_FRAMES="${NUM_FRAMES:-}"            # Empty -> YAML default (Stage 1: 32, Stage 2: 24)
CONFIG="${CONFIG:-${REPO_ROOT}/configs/train/finetune_schur_416m_stage${STAGE}.yaml}"
STUDENT_CKPT="${STUDENT_CKPT:-${REPO_ROOT}/weights/schur_416m/ultra_51blk_416m.pt}"
ARCH_JSON="${ARCH_JSON:-}"
TEACHER="${TEACHER:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
ENCODER_LR="${ENCODER_LR:-1.0e-6}"
MASTER_PORT="${MASTER_PORT:-29541}"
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
)
[[ -n "${NUM_FRAMES}" ]] && EXTRA_ARGS+=(--num-frames "${NUM_FRAMES}")
[[ -n "${ARCH_JSON}" ]] && EXTRA_ARGS+=(--arch "${ARCH_JSON}")
[[ -n "${TEACHER}" ]] && EXTRA_ARGS+=(--teacher "${TEACHER}")
[[ -n "${OUTPUT_DIR}" ]] && EXTRA_ARGS+=(--output-dir "${OUTPUT_DIR}")

cd "${REPO_ROOT}"

if [[ "${CHECK_DATA}" == "1" ]]; then
  echo "[CHECK_DATA] Verifying one batch per active dataset (CPU only)..."
  exec "${PYTHON_BIN}" "${REPO_ROOT}/train_416m.py" "${EXTRA_ARGS[@]}" --check-data
fi

echo "================================================================"
echo "Launching ABot-Recon ultra_51blk_416M (Stage ${STAGE})"
echo "  NGPUS=${NGPUS} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
echo "  EFF_BS=${EFF_BS} | NUM_FRAMES=${NUM_FRAMES:-yaml-default}"
echo "  CONFIG=${CONFIG}"
echo "  STUDENT_CKPT=${STUDENT_CKPT}"
echo "================================================================"

exec "${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="${NGPUS}" \
  --master_port="${MASTER_PORT}" \
  "${REPO_ROOT}/train_416m.py" \
  "${EXTRA_ARGS[@]}" "$@"
