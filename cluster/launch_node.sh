#!/bin/bash
set -euo pipefail
cd "$PROJECT_DIR"
train_args=(--config-file "${TRAIN_CONFIG:-configs/train/finetune_18.yaml}")
if [[ -n "${TRAIN_REMOVED:-}" ]]; then
    train_args+=(--removed "$TRAIN_REMOVED")
fi
rdzv_timeout=${TRAIN_RDZV_TIMEOUT:-600}
[[ "$rdzv_timeout" =~ ^[1-9][0-9]*$ ]] || { echo 'Rendezvous timeout must be positive seconds.' >&2; exit 1; }
printf '[launch] host=%s node_rank=%s/%s workers=%s endpoint=%s:%s backend=static timeout=%ss python=%s\n' \
    "${HOSTNAME:-unknown}" "$SLURM_NODEID" "$SLURM_NNODES" "$GPUS_PER_NODE" \
    "$MASTER_ADDR" "$MASTER_PORT" "$rdzv_timeout" "$TRAIN_PYTHON"
exec "$TRAIN_PYTHON" -u -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" \
    --nproc_per_node="$GPUS_PER_NODE" \
    --node_rank="$SLURM_NODEID" \
    --rdzv_backend=static \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv_conf="timeout=$rdzv_timeout" \
    --rdzv_id="$SLURM_JOB_ID" \
    --max_restarts=0 \
    train.py "${train_args[@]}"
