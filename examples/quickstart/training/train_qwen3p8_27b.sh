#!/usr/bin/env bash
# Qwen3.8-27B uses the Qwen3.5 dense architecture and XML tool calls.
# Run from the repository root. On ROCm set TRAIN_PYTHON to the cluster interpreter.
set -euo pipefail

export MODEL_PATH=${MODEL_PATH:-"${DATA_DIR}/models/Qwen3.8-27B"}
export PROJECT_NAME=${PROJECT_NAME:-Uni-Agent-Qwen3.8-27B}
export TP=${TP:-2} PP=${PP:-1} CP=${CP:-1} GEN_TP=${GEN_TP:-8}
export ENABLE_MTP=${ENABLE_MTP:-False} USE_DYNAMIC_BSZ=${USE_DYNAMIC_BSZ:-False}
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.60}
# Bound the initial multi-turn run to 32K tokens per session.
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192} MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-24576}
export NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
export NUM_WARMUP_BATCHES=${NUM_WARMUP_BATCHES:-0}

# Default to four 8-GPU nodes, shared or split between training and rollout.
mode=${TRAINER_MODE:-colocate_async}
pool_args=()
case "$mode" in
    sync|colocate_async)
        export NNODES=${NNODES:-4}
        ;;
    separate_async)
        export NNODES=${NNODES:-2}
        pool_args=(
            actor_rollout_ref.rollout.nnodes="${ROLLOUT_NNODES:-2}"
            actor_rollout_ref.rollout.n_gpus_per_node="${ROLLOUT_NGPUS_PER_NODE:-$NGPUS_PER_NODE}"
            trainer.v1.separate_async.num_warmup_batches="$NUM_WARMUP_BATCHES"
            trainer.v1.separate_async.parameter_sync_step="${PARAMETER_SYNC_STEP:-4}"
        )
        ;;
    *)
        echo "Unsupported TRAINER_MODE=$mode" >&2
        exit 2
        ;;
esac

# Follow verl's Qwen3.8-27B Megatron recipe for padded microbatches.
# Keep the shared agent runner, reward, data and trailing user overrides.
exec bash "$(dirname "${BASH_SOURCE[0]}")/train_qwen3p5_dense.sh" \
    trainer.v1.trainer_mode="$mode" \
    "${pool_args[@]}" \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.mtp.enable=False \
    actor_rollout_ref.actor.megatron.use_remove_padding=False \
    actor_rollout_ref.actor.megatron.sequence_parallel=False \
    actor_rollout_ref.ref.megatron.sequence_parallel=False \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto \
    ++actor_rollout_ref.ref.megatron.override_transformer_config.attention_backend=auto \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=False \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    "$@"
