#!/bin/bash
#SBATCH --job-name=abot_finetune18

set -euo pipefail
cd "$PROJECT_DIR"
export PROJECT_DIR TRAIN_PYTHON GPUS_PER_NODE
export TRAIN_RDZV_TIMEOUT=${TRAIN_RDZV_TIMEOUT:-600}
export ABOT_RECON_NO_TQDM=1 PYTHONUNBUFFERED=1 OPENCV_IO_ENABLE_OPENEXR=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH
if (( SLURM_NNODES > 1 )); then
    # Match Acc-Recon3R tmp: TCP by default; select the NIC on each node.
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
    export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
    printf 'NCCL: socket interface %s, IB disable %s, debug %s\n' \
        "${NCCL_SOCKET_IFNAME:-auto}" "$NCCL_IB_DISABLE" "$NCCL_DEBUG"
fi
# Preserve Slurm's CUDA_VISIBLE_DEVICES and the activated environment.
hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
export CLUSTER_NODE_HOSTS="$hosts"
export MASTER_ADDR=${hosts%%$'\n'*}
: "${MASTER_ADDR:?Slurm returned no allocated hostname}"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 30000))
printf 'Job %s, nodes: %s, Python: %s\n' "$SLURM_JOB_ID" "$hosts" "$TRAIN_PYTHON"
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --kill-on-bad-exit=1 \
    bash "$PROJECT_DIR/cluster/launch_node.sh"
