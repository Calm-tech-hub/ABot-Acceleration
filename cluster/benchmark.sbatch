#!/usr/bin/env bash
set -euo pipefail
cd "$PROJECT_DIR"
unset PYTHONPATH
source cluster/flashinfer_env.sh
export PYTHONUNBUFFERED=1 ABOT_RECON_NO_TQDM=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
# Toolkit 仅用于编译，不切换 Python 环境。
export PATH="$CUDA_HOME/bin:$PATH"
echo "Job $SLURM_JOB_ID, node $SLURM_JOB_NODELIST, Python $TRAIN_PYTHON"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv
# 两个后端都使用已编译的 RoPE2D，避免把慢版 PyTorch RoPE 当作基准。
echo '[setup] Building native RoPE2D extension if needed...'
(
  cd third_party/abot/abot_recon/modeling/pi3/models/curope
  "$TRAIN_PYTHON" setup.py build_ext --inplace
)
echo '[setup] Starting paired benchmark (native, then optimized)...'
srun --ntasks=1 --kill-on-bad-exit=1 "$TRAIN_PYTHON" -u benchmark.py "$@"
