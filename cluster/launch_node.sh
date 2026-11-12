#!/bin/bash
set -euo pipefail
cd "$PROJECT_DIR"
train_args=(--config-file "${TRAIN_CONFIG:-configs/train/finetune_18.yaml}")
if [[ -n "${TRAIN_REMOVED:-}" ]]; then
    train_args+=(--removed "$TRAIN_REMOVED")
fi
rdzv_args=()
if [[ -n "${TRAIN_RDZV_TIMEOUT:-}" ]]; then
    [[ "$TRAIN_RDZV_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { echo 'Rendezvous timeout must be positive seconds.' >&2; exit 1; }
    rdzv_args+=(--rdzv_conf="join_timeout=$TRAIN_RDZV_TIMEOUT,read_timeout=$TRAIN_RDZV_TIMEOUT")
fi
printf '[launch] host=%s node_rank=%s/%s workers=%s endpoint=%s:%s backend=c10d\n' \
    "${HOSTNAME:-unknown}" "$SLURM_NODEID" "$SLURM_NNODES" "$GPUS_PER_NODE" "$MASTER_ADDR" "$MASTER_PORT"
exec "$TRAIN_PYTHON" -u -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" \
    --nproc_per_node="$GPUS_PER_NODE" \
    --node_rank="$SLURM_NODEID" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    "${rdzv_args[@]}" \
    --rdzv_id="$SLURM_JOB_ID" \
    --max_restarts=0 \
    train.py "${train_args[@]}"
