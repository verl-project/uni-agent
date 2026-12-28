#!/usr/bin/env bash
set -e
ROLE="${1:?Usage: start_ray.sh head|worker}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ROOT="$(cd "$REPO_ROOT/.." && pwd)"
export REPO_ROOT
source "$REPO_ROOT/my/script/officebench_env.sh"
officebench_ascend_env 0,1,2,3,4,5,6,7
set -euo pipefail
export HCCL_IF_IP="$RAY_NODE_IP"

ray_args=(--node-ip-address="$RAY_NODE_IP" --resources="{\"NPU\":$DEVICE_COUNT}"
    --object-store-memory=17179869184 --disable-usage-stats)
if [[ "$ROLE" == head ]]; then
    exec ray start --head --port="${RAY_ADDRESS##*:}" "${ray_args[@]}" \
        --dashboard-port="${RAY_DASHBOARD_PORT:-28270}" --dashboard-host=127.0.0.1 \
        --temp-dir=/dev/shm/hzk-officebench-ray
fi
exec ray start --address="$RAY_ADDRESS" "${ray_args[@]}"
