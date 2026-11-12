#!/bin/bash
set -euo pipefail
cd "$PROJECT_DIR"
# Network policy matches Acc-Recon3R tmp, commit 3ebd33d.
if (( SLURM_NNODES > 1 )) && [[ -z "${NCCL_SOCKET_IFNAME:-}" ]]; then
    # Rank zero must route to a peer; routing to its own MASTER_ADDR would select lo.
    mapfile -t hosts <<< "${CLUSTER_NODE_HOSTS:?Missing allocated host list}"
    peer_index=0
    if (( SLURM_NODEID == 0 )); then peer_index=1; fi
    peer=${hosts[peer_index]:?Missing NCCL peer node}
    peer_ip=$(getent ahostsv4 "$peer" | awk '$2 == "STREAM" && $1 !~ /^(127\.|169\.254\.)/ && !found {print $1; found=1}') || peer_ip=
    if [[ -z "$peer_ip" ]]; then
        echo "NCCL on $HOSTNAME: no non-link-local IPv4 address for $peer." >&2
        exit 1
    fi
    route=$(ip -4 route get "$peer_ip") || exit 1
    read -r nic source_ip <<< "$(awk 'NR == 1 {for (i = 1; i < NF; i++) {
        if ($i == "dev") nic = $(i+1)
        if ($i == "src") src = $(i+1)
    } print nic, src}' <<< "$route")"
    if [[ -z "$nic" || "$nic" == lo || -z "$source_ip" || "$source_ip" == 127.* || "$source_ip" == 169.254.* ]]; then
        echo "NCCL on $HOSTNAME: no usable IPv4 route to $peer ($peer_ip): $route" >&2
        exit 1
    fi
    export NCCL_SOCKET_IFNAME="=$nic"
    export NCCL_SOCKET_FAMILY="${NCCL_SOCKET_FAMILY:-AF_INET}"
    printf 'NCCL on %s: peer=%s (%s), source=%s, interface=%s\n' "$HOSTNAME" "$peer" "$peer_ip" "$source_ip" "$NCCL_SOCKET_IFNAME"
elif (( SLURM_NNODES > 1 )); then
    printf 'NCCL on %s: using configured interface %s\n' "$HOSTNAME" "$NCCL_SOCKET_IFNAME"
fi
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
