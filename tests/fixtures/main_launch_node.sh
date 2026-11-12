#!/bin/bash
set -euo pipefail
cd "$PROJECT_DIR"
exec "$TRAIN_PYTHON" -u -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" \
    --nproc_per_node="$GPUS_PER_NODE" \
    --node_rank="$SLURM_NODEID" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv_id="$SLURM_JOB_ID" \
    --max_restarts=0 \
    train.py --config "${TRAIN_CONFIG:-configs/train/finetune_18.yaml}" --removed "${TRAIN_REMOVED:-18}"
