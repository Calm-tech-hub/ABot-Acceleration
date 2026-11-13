#!/bin/bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
exec "${EVAL_PYTHON:-python}" -u "$project/cluster/huawei_eval.py" "$@"
