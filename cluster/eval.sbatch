#!/bin/bash
#SBATCH --job-name=abot_eval
set -euo pipefail
cd "$PROJECT_DIR"
unset PYTHONPATH
source "$PROJECT_DIR/cluster/flashinfer_env.sh"
export PYTHONUNBUFFERED=1 ABOT_RECON_NO_TQDM=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}: $SLURM_JOB_NODELIST, scene index $SLURM_ARRAY_TASK_ID"
srun --ntasks=1 --kill-on-bad-exit=1 "$TRAIN_PYTHON" -u evaluate.py \
    --scene-index "$SLURM_ARRAY_TASK_ID" --expected-scenes "$SCENE_COUNT" "$@"
