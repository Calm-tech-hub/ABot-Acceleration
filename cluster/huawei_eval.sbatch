#!/bin/bash
#SBATCH --job-name=abot_huawei_eval
set -euo pipefail
cd "$PROJECT_DIR"
unset PYTHONPATH
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "Job ${SLURM_JOB_ID}: ${SLURM_JOB_NODELIST}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
srun --ntasks=1 --kill-on-bad-exit=1 "$EVAL_PYTHON" -u cluster/huawei_eval.py --run "$@"
