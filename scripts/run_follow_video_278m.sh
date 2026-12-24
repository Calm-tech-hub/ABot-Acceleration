#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$PROJECT_DIR/scripts/local_env.sh" ]]; then
  source "$PROJECT_DIR/scripts/local_env.sh"
fi
export ABOT_RECON_ROPE2D_BACKEND="${ABOT_RECON_ROPE2D_BACKEND:-auto}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec "${ABOT_PYTHON:-python}" -u "$PROJECT_DIR/render_follow_video.py" "$@"
