#!/usr/bin/env bash
set -euo pipefail

MY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$MY_DIR/.." && pwd)"
ROOT="$(cd "$REPO_ROOT/.." && pwd)"
EXAMPLE_DIR="$REPO_ROOT/examples/jiuwenswarm_officebench_task"
export REPO_ROOT ROOT
source "$MY_DIR/config.sh"

mode="${1:-head}"
case "$mode" in
    head)
        mkdir -p "$ROOT/exp"
        export RUN_DIR="$(mktemp -d "$ROOT/exp/$(date +%Y%m%d_%H%M%S)_XXXXXX")"
        ;;
    worker)
        export RAY_ADDRESS="$2" RUN_DIR="$3"
        export RAY_NODE_IP="$RAY_WORKER_IP"
        export ASCEND_RT_VISIBLE_DEVICES="${RAY_WORKER_NPUS:-$ASCEND_RT_VISIBLE_DEVICES}"
        source /dev/stdin
        ;;
    *)
        echo "Configure my/config.sh and run bash my/run.sh." >&2
        exit 2
        ;;
esac

source "$MY_DIR/script/officebench_env.sh"
officebench_site
if [[ "$mode" == head ]]; then
    export RAY_ADDRESS="$RAY_NODE_IP:$RAY_PORT"
fi
if [[ "$RAY_NNODES" == 2 && "$RL_INSIGHT_SERVER_URL" == "http://127.0.0.1:$RL_INSIGHT_PORT" ]]; then
    export RL_INSIGHT_SERVER_URL="http://${RAY_ADDRESS%:*}:$RL_INSIGHT_PORT"
fi
interface="$(ip -o -4 address show | awk -v ip="$RAY_NODE_IP" '{split($4, addr, "/"); if (addr[1] == ip) {print $2; exit}}')"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-$interface}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$interface}"
export TRAIN_NNODES="$RAY_NNODES"

CONTAINER_ENV=(-e RUN_DIR -e TRAIN_NNODES -e RAY_ADDRESS -e RAY_NODE_IP -e RAY_DASHBOARD_PORT
    -e ASCEND_RT_VISIBLE_DEVICES -e CANN_ENV_FILE -e HCCL_SOCKET_IFNAME -e GLOO_SOCKET_IFNAME
    -e ADX_SERVER_ADDRESS -e ADX_GATEWAY_ADDRESS -e ADX_TOKEN -e ADX_TLS -e ADX_TLS_VERIFY
    -e ADX_GATEWAY_TLS -e ADX_TUNNEL_SSL_VERIFY -e ADX_REGISTRY -e RL_INSIGHT_SERVER_URL)
if [[ "$(docker inspect -f '{{.State.Running}}' "$RUN_CONTAINER" 2>/dev/null)" != true ]]; then
    echo "Run bash my/install.sh to prepare the training container first." >&2
    exit 1
fi
if [[ "$mode" == worker ]]; then
    docker exec "$RUN_CONTAINER" ray stop --force
    exec docker exec "${CONTAINER_ENV[@]}" \
        "$RUN_CONTAINER" bash "$MY_DIR/script/start_ray.sh" worker
fi

exec > >(tee -a "$RUN_DIR/run.log") 2>&1
printf "Run directory: %s\n" "$RUN_DIR"

if ! officebench_adx_ready || ! curl -fsS --max-time 5 "$RL_INSIGHT_SERVER_URL/healthz" >/dev/null; then
    echo "Agent DX or RL Insight is unavailable. Run bash my/install.sh to prepare services." >&2
    exit 1
fi

if [[ "$RAY_NNODES" == 2 ]]; then
    # mktemp masks the inherited NAS ACL until group access is restored.
    chmod g+rwx "$RUN_DIR"
    IFS=, read -ra head_devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
    IFS=, read -ra worker_devices <<< "${RAY_WORKER_NPUS:-$ASCEND_RT_VISIBLE_DEVICES}"
    if (( ${#head_devices[@]} != ${#worker_devices[@]} )); then
        echo "Set the same number of NPUs on both nodes in my/config.sh." >&2
        exit 1
    fi
    if [[ "$ADX_SERVER_ADDRESS" == 127.0.0.1:* ]]; then
        echo "Set ADX_ENV_FILE to a client configuration reachable from both training hosts." >&2
        exit 1
    fi
fi

docker exec -w "$REPO_ROOT" "$RUN_CONTAINER" python3 -m uni_agent.tasks.officebench.preprocess \
    --officebench-root "$REPO_ROOT/my/dep/OfficeBench" --output-dir "$RUN_DIR/data"

docker exec "$RUN_CONTAINER" ray stop --force
docker exec "${CONTAINER_ENV[@]}" \
    "$RUN_CONTAINER" bash "$MY_DIR/script/start_ray.sh" head
if [[ "$RAY_NNODES" == 2 ]]; then
    printf -v worker_cmd 'cd %q && bash my/run.sh worker %q %q' \
        "$REPO_ROOT" "$RAY_ADDRESS" "$RUN_DIR"
    {
        for name in ADX_SERVER_ADDRESS ADX_GATEWAY_ADDRESS ADX_TOKEN ADX_TLS ADX_TLS_VERIFY \
            ADX_GATEWAY_TLS ADX_TUNNEL_SSL_VERIFY ADX_REGISTRY; do
            if [[ -v "$name" ]]; then
                printf 'export %s=%q\n' "$name" "${!name}"
            fi
        done
    } | ssh -o BatchMode=yes -p "$RAY_WORKER_SSH_PORT" "root@$RAY_WORKER_IP" "$worker_cmd"
fi

exec docker exec -i "${CONTAINER_ENV[@]}" \
    "$RUN_CONTAINER" bash "$EXAMPLE_DIR/run_train.sh" "$EXAMPLE_DIR/train.yaml"
