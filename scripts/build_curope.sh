#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$PROJECT_DIR/scripts/local_env.sh" ]]; then
  source "$PROJECT_DIR/scripts/local_env.sh"
fi
cd "$PROJECT_DIR/third_party/abot/abot_recon/modeling/pi3/models/curope"
"${ABOT_PYTHON:-python}" setup.py build_ext --inplace
