#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

: "${E2B_API_KEY:?Set E2B_API_KEY}"
: "${E2B_API_URL:?Set E2B_API_URL}"
: "${E2B_SANDBOX_URL:?Set E2B_SANDBOX_URL}"
: "${MODEL_PATH:?Set MODEL_PATH}"

export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

DATA_PATH="${DATA_PATH:-/data/dataset/deepswe_v11.parquet}"
TASK_CONFIG="${TASK_CONFIG:-${SCRIPT_DIR}/task_config.yaml}"
RUN_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/infer}/${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
HARBOR_SPEC="${HARBOR_SPEC:-harbor[e2b]@git+https://github.com/harbor-framework/harbor.git@dba6b9de4bd014d0a9d430b6eb85f6a4ed883b35}"

mkdir -p "${RUN_DIR}/logs"
LIMIT_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
    LIMIT_ARGS=(--limit "${LIMIT}")
fi

exec uv run --locked --all-packages --python 3.12 --project "${REPO_ROOT}" \
  --extra vllm --extra e2b --with "${HARBOR_SPEC}" \
  python -u examples/inference/parallel_infer_verl.py \
  --data-path "${DATA_PATH}" \
  --model-path "${MODEL_PATH}" \
  --served-model-name openai/DeepSeek-V4-Flash-0731 \
  --task-config "${TASK_CONFIG}" \
  --engine vllm \
  --tool-parser deepseek_v4 \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-4}" \
  --nnodes 1 --n-gpus-per-node "${N_GPUS_PER_NODE:-8}" --gateway-count "${GATEWAY_COUNT:-16}" \
  --concurrency "${CONCURRENCY:-64}" \
  --temperature 1.0 --top-p 0.95 --top-k -1 \
  --prompt-length 4096 --response-length 520192 --n "${N:-4}" \
  --gpu-memory-utilization 0.9 --kv-cache-dtype fp8 \
  --apply-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"max","drop_thinking":false}' \
  --log-dir "${RUN_DIR}/logs" \
  --result-path "${RUN_DIR}/results.json" \
  ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"} \
  "$@"
