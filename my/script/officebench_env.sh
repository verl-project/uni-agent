# Source from the experiment entry points after setting ROOT.
registry_override="${REGISTRY:-${ADX_REGISTRY:-}}"
gateway_override="${ADX_GATEWAY_ADDRESS:-}"
if [[ -z "${ADX_ENV_FILE:-}" ]]; then
    ADX_ENV_FILE="${ADX_ROOT:-/var/lib/officebench-agent-dx}/agent_dx.env"
    if [[ ! -f "$ADX_ENV_FILE" ]]; then
        ADX_ENV_FILE="$ROOT/data/agent-dx/agent_dx.env"
    fi
fi
if [[ -z "${ADX_SERVER_ADDRESS:-}" && -f "$ADX_ENV_FILE" ]]; then
    source "$ADX_ENV_FILE"
fi

export ADX_SERVER_ADDRESS="${ADX_SERVER_ADDRESS:-127.0.0.1:8080}"
export ADX_REGISTRY="${registry_override:-${ADX_REGISTRY:-127.0.0.1:15000}}"
export ADX_GATEWAY_ADDRESS="${gateway_override:-${ADX_GATEWAY_ADDRESS:-}}"
unset registry_override gateway_override
export RL_INSIGHT_SERVER_URL="${RL_INSIGHT_SERVER_URL:-http://127.0.0.1:${RL_INSIGHT_PORT:-18180}}"
if [[ "$ADX_SERVER_ADDRESS" == 127.0.0.1:8080 ]]; then
    export ADX_TOKEN="${ADX_TOKEN:-local}" ADX_TLS="${ADX_TLS:-0}"
    export ADX_TLS_VERIFY="${ADX_TLS_VERIFY:-0}" ADX_GATEWAY_TLS="${ADX_GATEWAY_TLS:-0}"
    export ADX_TUNNEL_SSL_VERIFY="${ADX_TUNNEL_SSL_VERIFY:-0}"
fi

officebench_ascend_env() {
    source "${CANN_ENV_FILE:-/usr/local/Ascend/cann/set_env.sh}"
    export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$1}"
    local devices
    IFS=, read -ra devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
    export DEVICE_COUNT="${#devices[@]}"
    export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl:${PYTHONPATH:-}"
    export VERL_USE_EXTERNAL_MODULES=examples.jiuwenswarm_officebench_task.ascend_patch,examples.jiuwenswarm_officebench_task.config_resolvers
}

officebench_site() {
    RAY_NNODES="${RAY_WORKER_IP:+2}"
    RAY_NNODES="${RAY_NNODES:-1}"
    export RAY_NODE_IP="${RAY_NODE_IP:-$(ip -4 route get "${RAY_WORKER_IP:-1.1.1.1}" |
        awk '{for (i = 1; i < NF; i++) if ($i == "src") {print $(i+1); exit}}')}"
    : "${RAY_NODE_IP:?Set RAY_NODE_IP when this host has no default route}"
}

officebench_adx_ready() {
    local scheme=http
    if [[ "${ADX_TLS:-0}" == 1 || "${ADX_TLS:-0}" == true ]]; then
        scheme=https
    fi
    curl -fsS --max-time 5 "$scheme://$ADX_SERVER_ADDRESS/healthz" >/dev/null
}
