#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT="$(cd "$REPO_ROOT/.." && pwd)"
RUN_DIR="${RUN_DIR:-$ROOT/exp/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/infer.log") 2>&1

source "$REPO_ROOT/my/script/officebench_env.sh"

export DEPLOYMENT="${DEPLOYMENT:-agent_dx}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/verl:${PYTHONPATH:-}"
export VLLM_USE_V1=1
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
export SANDBOX_NAME_PREFIX="${SANDBOX_NAME_PREFIX:-officebench-infer-}"

IFS=, read -ra DEVICES <<< "$CUDA_VISIBLE_DEVICES"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-${#DEVICES[@]}}"
NNODES="${NNODES:-1}"
MODEL_PATH="${MODEL_PATH:-$ROOT/data/Qwen3.5-4B}"
DATA_PATH="${DATA_PATH:-$RUN_DIR/data/officebench.parquet}"
TASK_CONFIG="${TASK_CONFIG:-$SCRIPT_DIR/task_config.yaml}"
LOG_DIR="${LOG_DIR:-$RUN_DIR/agent_logs/infer}"
RESULT_PATH="${RESULT_PATH:-$RUN_DIR/agent_logs/infer_result.json}"

cd "$REPO_ROOT"
if [[ "$DATA_PATH" == "$RUN_DIR/data/officebench.parquet" ]]; then
    python3 -m uni_agent.tasks.officebench.preprocess \
        --officebench-root "$REPO_ROOT/my/dep/OfficeBench" --output-dir "$RUN_DIR/data"
fi

limit_args=()
if [[ -n "${LIMIT:-}" ]]; then
    limit_args=(--limit "$LIMIT")
fi

exec python3 examples/inference/parallel_infer_verl.py \
    --data-path "$DATA_PATH" \
    --model-path "$MODEL_PATH" \
    --task-config "$TASK_CONFIG" \
    --tool-parser "${TOOL_PARSER:-qwen3_coder}" \
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-2}" \
    --nnodes "$NNODES" \
    --n-gpus-per-node "$N_GPUS_PER_NODE" \
    --prompt-length "${PROMPT_LENGTH:-20480}" \
    --response-length "${RESPONSE_LENGTH:-8192}" \
    --gpu-memory-utilization "${ROLLOUT_GPU_MEM_UTIL:-0.45}" \
    --n "${N:-1}" \
    --concurrency "${CONCURRENCY:-4}" \
    --gateway-count "${GATEWAY_COUNT:-2}" \
    --language-model-only --enforce-eager \
    --engine-kwargs '{"compilation_config":{"cudagraph_mode":"NONE"},"limit_mm_per_prompt":{"image":0,"video":0},"max_num_seqs":2}' \
    --log-dir "$LOG_DIR" \
    --result-path "$RESULT_PATH" \
    "${limit_args[@]}" "$@"
