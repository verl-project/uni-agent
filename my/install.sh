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
    head) ;;
    worker) ADX_SDK_WHEEL="${2:-}" ;;
    *)
        echo "Configure my/config.sh and run bash my/install.sh." >&2
        exit 2
        ;;
esac

source "$MY_DIR/script/officebench_env.sh"
officebench_site

prepare_agent_dx() {
    local registry="$ADX_REGISTRY"
    if ! officebench_adx_ready; then
        if [[ "$ADX_SERVER_ADDRESS" != 127.0.0.1:8080 ]]; then
            echo "Agent DX is unavailable at $ADX_SERVER_ADDRESS." >&2
            return 1
        fi
        if [[ "$RAY_NNODES" == 2 ]]; then
            ADX_HEAD_IP="$RAY_NODE_IP" ADX_NODE_IP="$RAY_NODE_IP" \
                ADX_CLIENT_CIDRS="$RAY_NODE_IP/32,$RAY_WORKER_IP/32" \
                bash "$MY_DIR/script/deploy_agent_dx.sh" head
        else
            ADX_REGISTRY=127.0.0.1:15000 bash "$MY_DIR/script/deploy_agent_dx.sh"
        fi
        ADX_ENV_FILE="${ADX_ROOT:-/var/lib/officebench-agent-dx}/agent_dx.env"
        source "$ADX_ENV_FILE"
        if [[ "$registry" != 127.0.0.1:15000 ]]; then
            export ADX_REGISTRY="$registry"
        fi
    fi
}

prepare_images() {
    local registry="$ADX_REGISTRY"
    if [[ "$registry" != 127.0.0.1:15000 && "$registry" != "$RAY_NODE_IP:15000" ]]; then
        return
    fi
    if curl -fsS --max-time 3 http://127.0.0.1:15000/v2/ >/dev/null; then
        registry=127.0.0.1:15000
    fi
    bash "$EXAMPLE_DIR/build_images.sh" --registry "$registry" --if-missing
}

prepare_run_container() {
    if docker container inspect "$RUN_CONTAINER" >/dev/null 2>&1; then
        docker start "$RUN_CONTAINER" >/dev/null
    else
        docker run -d --name "$RUN_CONTAINER" --entrypoint bash \
            --privileged --network host --ipc host --security-opt label=disable \
            -v "$ROOT:$ROOT" \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
            -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
            -v /usr/local/dcmi:/usr/local/dcmi:ro \
            -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
            -w "$REPO_ROOT" "$RUN_IMAGE" -c 'sleep infinity'
    fi

    local install_script="$MY_DIR/script/prepare_npu_env.sh"
    local deps_stamp="/tmp/officebench-deps-$(sha256sum "$install_script" | cut -d' ' -f1)"
    if ! docker exec "$RUN_CONTAINER" test -f "$deps_stamp"; then
        docker exec -e PIP_INDEX_URL "$RUN_CONTAINER" bash "$install_script"
        docker exec "$RUN_CONTAINER" touch "$deps_stamp"
    fi
    docker exec "$RUN_CONTAINER" python3 -m pip install --no-build-isolation --no-deps \
        -e "$REPO_ROOT" -e "$REPO_ROOT/verl"

    if [[ -z "${ADX_SDK_WHEEL:-}" ]]; then
        local sdk_dir
        local sdk_wheels=()
        for sdk_dir in "${ADX_SDK_DIR:-$ROOT/data/agent-dx-sdk}" "$ROOT/data/agent-dx/install/current/sdk"; do
            sdk_wheels=("$sdk_dir"/adx_environment-*.whl)
            if [[ ${#sdk_wheels[@]} -eq 1 && -f "${sdk_wheels[0]}" ]]; then
                ADX_SDK_WHEEL="${sdk_wheels[0]}"
                break
            fi
        done
    fi
    if [[ -n ${ADX_SDK_WHEEL:-} ]]; then
        local wheel="/tmp/$(basename "$ADX_SDK_WHEEL")"
        docker cp "$ADX_SDK_WHEEL" "$RUN_CONTAINER:$wheel"
        docker exec "$RUN_CONTAINER" python3 -m pip install --no-deps "$wheel"
    elif ! docker exec "$RUN_CONTAINER" python3 -c 'import adx_environment' >/dev/null 2>&1; then
        echo "Set ADX_SDK_WHEEL to the wheel exported by my/script/deploy_agent_dx.sh." >&2
        return 1
    fi
}

prepare_model() {
    docker exec -i -e HF_TOKEN -e HF_ENDPOINT "$RUN_CONTAINER" python3 - "$ROOT/data/Qwen3.5-4B" <<'PYTHON'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
index = path / "model.safetensors.index.json"
shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
if not all((path / name).is_file() for name in shards | {"config.json", "tokenizer_config.json"}):
    from huggingface_hub import snapshot_download

    snapshot_download("Qwen/Qwen3.5-4B", local_dir=path)
PYTHON
}

prepare_rl_insight() {
    if curl -fsS --max-time 5 "$RL_INSIGHT_SERVER_URL/healthz" >/dev/null; then
        return
    fi
    if [[ "$RL_INSIGHT_SERVER_URL" != "http://127.0.0.1:$RL_INSIGHT_PORT" ]]; then
        echo "RL Insight is unavailable at $RL_INSIGHT_SERVER_URL." >&2
        return 1
    fi
    local config="$MY_DIR/rl_insight.yaml"
    local state_dir="$ROOT/exp/rl-insight/$RAY_NODE_IP"
    if [[ "$RL_INSIGHT_PORT" != 18180 ]]; then
        mkdir -p "$state_dir"
        docker exec -i "$RUN_CONTAINER" python3 - "$config" "$state_dir/rl_insight.yaml" "$RL_INSIGHT_PORT" <<'PYTHON'
import sys
from pathlib import Path

import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
config["server"]["port"] = int(sys.argv[3])
Path(sys.argv[2]).write_text(yaml.safe_dump(config, sort_keys=False))
PYTHON
        config="$state_dir/rl_insight.yaml"
    fi
    docker exec "$RUN_CONTAINER" rl-insight server install --config "$config"
    docker exec "$RUN_CONTAINER" rl-insight server start --detach \
        --config "$config" --log-dir "$state_dir"
}

if [[ ! -f "$MY_DIR/dep/OfficeBench/apps/__init__.py" ||
      ! -f "$MY_DIR/dep/agent-dx/build/images/Dockerfile.e2e-runtime" ||
      ! -f "$REPO_ROOT/verl/pyproject.toml" ]]; then
    git -C "$REPO_ROOT" submodule update --init --recursive
fi
if [[ "$mode" == worker ]]; then
    prepare_run_container
    exit 0
fi

prepare_agent_dx
prepare_images
prepare_run_container
prepare_model
prepare_rl_insight

if [[ "$RAY_NNODES" == 2 ]]; then
    printf -v worker_cmd 'cd %q && bash my/install.sh worker %q' \
        "$REPO_ROOT" "${ADX_SDK_WHEEL:-}"
    ssh -o BatchMode=yes -p "$RAY_WORKER_SSH_PORT" "root@$RAY_WORKER_IP" "$worker_cmd"
fi

echo "OfficeBench environment prepared."
