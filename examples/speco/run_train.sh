#!/usr/bin/env bash
set -euo pipefail

speco_commit=325914d7f05e7952b079843777d949cf41c4879a
case "${1:-run}:$#" in
    revision:1) printf '%s\n' "$speco_commit"; exit 0 ;;
    run:0|run:1) ;;
    *) printf 'Usage: bash %s [run|revision]\n' "$0" >&2; exit 2 ;;
esac

# The README prepares these shared paths and the staged source checkouts.
for key in MODEL_PATH DRAFTER_PATH TRAIN_FILE VAL_FILE TASK_CONFIG RUNTIME_ENV \
    SPECO_ROOT UNI_AGENT_ROOT VERL_SPECO_UPSTREAM_ROOT; do
    path=${!key:-}
    [[ $path = /* && -e $path ]] || { echo "Set $key to an existing absolute path" >&2; exit 2; }
done
[[ ${OUTPUT_DIR:-} = /* ]] || { echo "Set OUTPUT_DIR to an absolute path" >&2; exit 2; }
[[ ${SANDBOX_NAME_PREFIX:-} =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Set a valid SANDBOX_NAME_PREFIX" >&2; exit 2; }

[[ $(git -C "$SPECO_ROOT" rev-parse HEAD) = "$speco_commit" ]] || { echo "Use SpeCo $speco_commit" >&2; exit 2; }
session="$UNI_AGENT_ROOT/uni_agent/gateway/session/session.py"
server="$VERL_SPECO_UPSTREAM_ROOT/verl/workers/rollout/vllm_rollout/vllm_async_server.py"
if ! grep -qF 'rollout_session_sampling_params(' "$session" ||
   ! grep -qF 'rollout_session_trajectory_fields(' "$session" ||
   ! grep -qF 'bind_rolling_capture_target(' "$server"; then
    echo "Stage the session bridge as shown in the README" >&2
    exit 2
fi

python_bin=${PYTHON_BIN:-python3}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-12}
ROLLOUT_N=${ROLLOUT_N:-4}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-6}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8000}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-64000}
MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-$(basename "$MODEL_PATH")}

# Use a fresh path on each node for this run's capture windows.
run_id=$("$python_bin" -c 'import uuid; print(uuid.uuid4().hex)')
export SANDBOX_NAME_PREFIX
export SPECO_ONLINE_ROLLOUT_HIDDEN_DIR="/tmp/speco-$run_id/windows"
export SPECO_VLLM_ACCEPTANCE_SHM_DIR="/dev/shm/speco-$run_id"
export SPECO_ONLINE_ROLLOUT_HIDDEN_INTERVAL=1
export SPECO_ONLINE_ROLLOUT_HIDDEN_MAX_SESSIONS=10
export SPECO_ONLINE_ROLLOUT_HIDDEN_ROWS=2144
export VLLM_USE_V1=1 VLLM_USE_V2_MODEL_RUNNER=1
runtime_keys=(
    SANDBOX_NAME_PREFIX VLLM_USE_V1 VLLM_USE_V2_MODEL_RUNNER
    SPECO_ONLINE_ROLLOUT_HIDDEN_DIR SPECO_VLLM_ACCEPTANCE_SHM_DIR
    SPECO_ONLINE_ROLLOUT_HIDDEN_INTERVAL SPECO_ONLINE_ROLLOUT_HIDDEN_MAX_SESSIONS
    SPECO_ONLINE_ROLLOUT_HIDDEN_ROWS
)

# Preserve the private runtime YAML and use the same staged sources on Ray workers.
umask 077
runtime=$(mktemp --suffix=.yaml)
trap 'rm -f -- "$runtime"' EXIT
"$python_bin" - "$RUNTIME_ENV" "$runtime" "$SPECO_ROOT" "$UNI_AGENT_ROOT" \
    "$VERL_SPECO_UPSTREAM_ROOT" "${runtime_keys[@]}" <<'PY'
import os
import sys
from pathlib import Path

import yaml

source, output, speco, agent, verl, *keys = sys.argv[1:]
runtime = yaml.safe_load(Path(source).read_text(encoding="utf-8")) or {}
env = runtime.setdefault("env_vars", {})
for key in keys:
    value = os.environ[key]
    if key in env and str(env[key]) != value:
        raise SystemExit(f"Conflicting runtime value for {key}")
    env[key] = value
env["VERL_SPECO_UPSTREAM_ROOT"] = verl
paths = [speco, agent, verl, *env.get("PYTHONPATH", "").split(os.pathsep)]
env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(filter(None, paths)))
Path(output).write_text(yaml.safe_dump(runtime), encoding="utf-8")
PY

# Quoted Hydra values preserve spaces and commas in paths and model names.
hydra_string() {
    local value=$1
    local escaped= suffix=
    local i char
    for ((i=0; i<${#value}; i++)); do
        char=${value:i:1}
        case $char in
            '\') suffix+='\' ;;
            '"') escaped+="$suffix$suffix\\\""; suffix= ;;
            '$')
                if [[ ${value:i+1:1} == '{' ]]; then
                    # OmegaConf needs 2n+1 backslashes before a literal interpolation.
                    escaped+="$suffix$suffix\\"
                else
                    escaped+="$suffix"
                fi
                escaped+='$'
                suffix=
                ;;
            *) escaped+="$suffix$char"; suffix= ;;
        esac
    done
    printf '"%s%s%s"' "$escaped" "$suffix" "$suffix"
}

actor=actor_rollout_ref.actor
rollout=actor_rollout_ref.rollout
agent=$rollout.custom.agent_framework
task=$agent.agent_runners.task
draft=$rollout.drafter
# Override the pinned SpeCo profile for the two-node Uni-Agent workload.
train=(
    "$python_bin" -m verl_speco.main --config-name=speco_v1_trainer
    model_engine=megatron
    trainer.v1.trainer_mode=colocate_async
    trainer.v1.pre_fit_rollout_warmup=false
    ++trainer.v1.colocate_async.parameter_sync_step=1
    ++trainer.v1.colocate_async.num_warmup_batches=1
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=4
    actor_rollout_ref.ref.megatron.context_parallel_size=2
    algorithm.adv_estimator=grpo
    "data.train_files=$(hydra_string "${TRAIN_FILE}")"
    "data.val_files=$(hydra_string "${VAL_FILE}")"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    "actor_rollout_ref.model.path=$(hydra_string "${MODEL_PATH}")"
    "${actor}.megatron.param_offload=true"
    "${actor}.megatron.optimizer_offload=true"
    "${actor}.megatron.tensor_model_parallel_size=4"
    "${actor}.megatron.context_parallel_size=2"
    "${actor}.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    "${actor}.ppo_micro_batch_size_per_gpu=1"
    "${rollout}.name=vllm"
    "${rollout}.nnodes=2"
    "${rollout}.n_gpus_per_node=16"
    "++${rollout}.enable_prefix_caching=true"
    "${rollout}.gpu_memory_utilization=0.4"
    "${rollout}.max_num_seqs=96"
    "${rollout}.agent.num_workers=32"
    "++${rollout}.engine_kwargs.vllm.async_scheduling=false"
    "++${rollout}.engine_kwargs.vllm.mamba_cache_mode=align"
    "++${rollout}.engine_kwargs.vllm.additional_config.rl_config.enabled=true"
    "++${rollout}.engine_kwargs.vllm.additional_config.enable_cpu_binding=true"
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"'
    "++${actor}.megatron.override_transformer_config.use_ascend_gdn=true"
    "${rollout}.n=${ROLLOUT_N}"
    "${rollout}.tensor_model_parallel_size=4"
    "${rollout}.prompt_length=${MAX_PROMPT_LENGTH}"
    "${rollout}.response_length=${MAX_RESPONSE_LENGTH}"
    "${rollout}.max_model_len=${MAX_MODEL_LEN}"
    "${rollout}.max_num_batched_tokens=${MAX_MODEL_LEN}"
    "${rollout}.log_prob_micro_batch_size_per_gpu=1"
    "${rollout}.multi_turn.enable=true"
    "++${rollout}.multi_turn.format=qwen3_coder"
    "++${rollout}.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter"
    "++${agent}.gateway_count=${GATEWAY_COUNT:-8}"
    "++${agent}.log_dir=$(hydra_string "${OUTPUT_DIR}/agent-logs")"
    "++${task}.runner_fqn=uni_agent.framework.task_runner.run_task"
    "++${task}.dispatch_mode=ray_task"
    "++${task}.trajectory_selection=longest"
    "++${task}.session_timeout_seconds=8900"
    "++${agent}.mask_unfinished_episode=false"
    "++${task}.max_concurrent_sessions=${CONCURRENCY:-64}"
    "++${task}.runner_kwargs.task_config_path=$(hydra_string "${TASK_CONFIG}")"
    "++${task}.runner_kwargs.model_name=$(hydra_string "${SERVED_MODEL_NAME}")"
    "++${task}.runner_kwargs.report_reward=true"
    reward.reward_manager.name=dapo
    reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner
    reward.custom_reward_function.name=score_from_runner_result
    "${draft}.model_path=$(hydra_string "${DRAFTER_PATH}")"
    "${draft}.rollout.spec_steps=1"
    "${draft}.rollout.spec_verify_tokens=7"
    "${draft}.vllm.acceptance_sidecar_enabled=false"
    "${draft}.training.collect_hidden_states_from_old_logprob=false"
    "${draft}.training.collect_hidden_states_from_rollout=true"
    "${draft}.training.rollout_hidden_node_local=true"
    "${draft}.training.hidden_state_window_tokens_per_sample=2144"
    "${draft}.training.hidden_state_window_min_rows=16"
    "${draft}.training.dspark_block_size=16"
    "${draft}.training.dspark_max_window=2145"
    "${draft}.training.dspark_intermediate_size=17408"
    "${draft}.training.dspark_mask_token_id=248070"
    "${draft}.training.dspark_num_anchors=4"
    "${draft}.training.dspark_distribution_loss_impl=eager"
    "${draft}.training.dspark_l1_chunk_size=8"
    "${draft}.training.lr=5e-5"
    "${draft}.training.step=1"
    "${draft}.training.batch_size_per_gpu=8"
    "${draft}.training.data_buffer_max_size=128"
    "${draft}.training.max_collect_samples_per_step_per_replica=20"
    "${draft}.training.max_collect_tokens_per_step_per_replica=51220"
    "${draft}.training.fsdp_shard_size=4"
    "${draft}.training.park_hccl_after_drafter_training=true"
    "${draft}.training.npu_publish_numpy_transport=true"
    "${draft}.training.draft_update_shm_ack_timeout_s=180"
    "${draft}.training.draft_update_weights_bucket_megabytes=256"
    "${draft}.training.draft_update_flush_before=false"
    "${draft}.training.target_lm_head_row_restricted_sync=false"
    "${draft}.training.save_full_drafter_checkpoint=false"
    "${draft}.training.strategy=fsdp2"
    "${draft}.training.is_offload_param=true"
    "${draft}.training.is_offload_optimizer=true"
    "${draft}.training.use_data_buffer=true"
    "${draft}.training.collect_interval_steps=1"
    "${draft}.training.training_interval_steps=2"
    "${draft}.training.require_full_batch=true"
    "${draft}.training.sample_last_n_steps=1"
    "${draft}.training.publish_dtype=bf16"
    trainer.device=npu
    trainer.nnodes=2
    trainer.n_gpus_per_node=16
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-100}"
    trainer.val_before_train=false
    "trainer.test_freq=${TEST_FREQ:--1}"
    "trainer.save_freq=${SAVE_FREQ:--1}"
    'trainer.logger=[console]'
    "trainer.default_local_dir=$(hydra_string "${OUTPUT_DIR}/checkpoints")"
    ++ray_kwargs.ray_init.address=auto
)

for key in "${runtime_keys[@]}"; do
    train+=("++ray_kwargs.ray_init.runtime_env.env_vars.$key=$(hydra_string "${!key}")")
done

ray job submit --runtime-env "$runtime" -- \
    env RAY_OVERRIDE_JOB_RUNTIME_ENV=1 PYTHONUNBUFFERED=1 "${train[@]}"
