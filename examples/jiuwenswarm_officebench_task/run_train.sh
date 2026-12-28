#!/usr/bin/env bash
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="$(cd "$HERE/../.." && pwd)"
export ROOT="$(cd "$REPO_ROOT/.." && pwd)"
CONFIG="$(realpath "${1:?Usage: run_train.sh TRAIN_CONFIG.yaml}")"
export RUN_DIR="${RUN_DIR:-$ROOT/exp/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$RUN_DIR"
source "$REPO_ROOT/my/script/officebench_env.sh"

officebench_ascend_env 0,1,2,3
set -euo pipefail
export VLLM_USE_V1=1 RAY_DEDUP_LOGS=0 TRANSFER_QUEUE_ENABLE=1 PYTHONUNBUFFERED=1
export RAY_ADDRESS="${RAY_ADDRESS:-127.0.0.1:26776}"

cd "$REPO_ROOT"
if ! timeout 5 ray status --address "$RAY_ADDRESS" &>/dev/null; then
    RAY_NODE_IP="${RAY_NODE_IP:-${RAY_ADDRESS%:*}}" bash "$REPO_ROOT/my/script/start_ray.sh" head
fi

exec python3 -m verl.trainer.main_ppo \
    --config-path "$(dirname "$CONFIG")" --config-name "$(basename "$CONFIG" .yaml)"
