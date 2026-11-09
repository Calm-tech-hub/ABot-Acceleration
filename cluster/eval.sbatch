#!/bin/bash
#SBATCH --job-name=abot_eval
set -euo pipefail
cd "$PROJECT_DIR"
unset PYTHONPATH
export PYTHONUNBUFFERED=1 ABOT_RECON_NO_TQDM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "Job $SLURM_JOB_ID: $SLURM_JOB_NODELIST"
srun --ntasks=1 --kill-on-bad-exit=1 "$TRAIN_PYTHON" -u evaluate.py "$@"
