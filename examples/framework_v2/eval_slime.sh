#!/usr/bin/env bash
# Native Slime eval-only run using framework_v2's slime_adapter.
# Runs Slime's train.py with --debug-rollout-only --num-rollout 0 --eval-interval 1
# (no Megatron training workers; native eval metrics & pass@k reporting).
#
# Usage:
#   SLIME_DIR=/path/to/slime \
#   MODEL_PATH=~/models/Qwen3.5-4B \
#   DATA_PATH=~/data/swe_agent/swe_bench_verified.parquet \
#   SLIME_AGENT_CONFIG=/path/to/slime_agent_framework.yaml \
#   bash examples/framework_v2/eval_slime.sh
#
# Extra native Slime flags (e.g. --rollout-external-engine-addrs, --save-debug-rollout-data,
# --eval-config) can be appended as trailing arguments.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SLIME_DIR=${SLIME_DIR:?Set SLIME_DIR to your slime checkout}
MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to a local Hugging Face checkpoint}
DATA_PATH=${DATA_PATH:?Set DATA_PATH to an evaluation parquet/jsonl file}
SLIME_AGENT_CONFIG=${SLIME_AGENT_CONFIG:-"${REPO_ROOT}/examples/framework_v2/slime_agent_framework.yaml"}

DATASET_NAME=${DATASET_NAME:-eval}
INPUT_KEY=${INPUT_KEY:-prompt}
METADATA_KEY=${METADATA_KEY:-extra_info}
N=${N:-1}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-8192}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-32768}
MAX_CONTEXT_LEN=$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-0.95}
TOP_K=${TOP_K:--1}
ROLLOUT_NUM_NODES=${ROLLOUT_NUM_NODES:-1}
ROLLOUT_NUM_GPUS_PER_NODE=${ROLLOUT_NUM_GPUS_PER_NODE:-1}
ROLLOUT_NUM_GPUS=${ROLLOUT_NUM_GPUS:-$((ROLLOUT_NUM_NODES * ROLLOUT_NUM_GPUS_PER_NODE))}
TP=${TP:-1}
SERVER_CONCURRENCY=${SERVER_CONCURRENCY:-4}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.9}

export PYTHONPATH="${REPO_ROOT}:${SLIME_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

python "${SLIME_DIR}/train.py" \
    --debug-rollout-only \
    --num-rollout 0 \
    --eval-interval 1 \
    --actor-num-nodes "${ROLLOUT_NUM_NODES}" \
    --actor-num-gpus-per-node "${ROLLOUT_NUM_GPUS_PER_NODE}" \
    --hf-checkpoint "${MODEL_PATH}" \
    --eval-prompt-data "${DATASET_NAME}" "${DATA_PATH}" \
    --eval-input-key "${INPUT_KEY}" \
    --metadata-key "${METADATA_KEY}" \
    --n-samples-per-eval-prompt "${N}" \
    --eval-temperature "${TEMPERATURE}" \
    --eval-top-p "${TOP_P}" \
    --eval-top-k "${TOP_K}" \
    --eval-max-response-len "${MAX_RESPONSE_LEN}" \
    --rollout-batch-size 1 \
    --rollout-max-prompt-len "${MAX_PROMPT_LEN}" \
    --rollout-max-response-len "${MAX_RESPONSE_LEN}" \
    --rollout-num-gpus "${ROLLOUT_NUM_GPUS}" \
    --rollout-num-gpus-per-engine "${TP}" \
    --sglang-server-concurrency "${SERVER_CONCURRENCY}" \
    --sglang-mem-fraction-static "${GPU_MEM_UTIL}" \
    --sglang-context-length "${MAX_CONTEXT_LEN}" \
    --custom-generate-function-path uni_agent.framework_v2.slime_adapter.generate \
    --custom-config-path "${SLIME_AGENT_CONFIG}" \
    --log-passrate \
    "$@"
