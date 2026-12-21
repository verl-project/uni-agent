#!/usr/bin/env bash
# Run from a checkout available to all Ray workers, or submit it as a Ray job.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD:$PWD/verl:${PYTHONPATH:-}"

MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen3.6-35B-A3B}"
TRAIN_DATA="${TRAIN_DATA:-$HOME/data/swe_agent/swe_rebench_filtered.parquet}"
VAL_DATA="${VAL_DATA:-$HOME/data/swe_agent/swe_bench_verified.parquet}"
TASK_CONFIG="${TASK_CONFIG:-examples/cline_swe_task/task_config_cline.yaml}"
PROJECT_NAME="${PROJECT_NAME:-cline_swe_task}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-cline_$(date +%Y%m%d_%H%M%S)}"

# Separate Megatron training and vLLM rollout pools.
NNODES="${NNODES:-8}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
ROLLOUT_NNODES="${ROLLOUT_NNODES:-2}"
ROLLOUT_NGPUS_PER_NODE="${ROLLOUT_NGPUS_PER_NODE:-8}"
TRAIN_TP="${TRAIN_TP:-4}"
TRAIN_PP="${TRAIN_PP:-4}"
TRAIN_CP="${TRAIN_CP:-4}"
TRAIN_EP="${TRAIN_EP:-8}"
GEN_TP="${GEN_TP:-2}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-10}"
N="${N:-8}"
PROMPT_LENGTH="${PROMPT_LENGTH:-13000}"
RESPONSE_LENGTH="${RESPONSE_LENGTH:-243000}"
MAX_CONCURRENT_SESSIONS="${MAX_CONCURRENT_SESSIONS:-256}"

actor=actor_rollout_ref.actor
rollout=actor_rollout_ref.rollout
framework=$rollout.custom.agent_framework
runner=$framework.agent_runners.task

cmd=(
    -m verl.trainer.main_ppo --config-name=ppo_trainer model_engine=megatron
    "++ray_kwargs.ray_init.address=${RAY_INIT_ADDRESS:-auto}"
    trainer.use_v1=True trainer.v1.trainer_mode=separate_async transfer_queue.enable=True
    "trainer.device=${DEVICE:-cuda}"
    "trainer.nnodes=$NNODES" "trainer.n_gpus_per_node=$N_GPUS_PER_NODE"
    "trainer.v1.separate_async.num_warmup_batches=${NUM_WARMUP_BATCHES:-4}"
    trainer.v1.separate_async.parameter_sync_step=1
    "trainer.project_name=$PROJECT_NAME" "trainer.experiment_name=$EXPERIMENT_NAME"
    "trainer.default_local_dir=${CKPTS_DIR:-checkpoints/$PROJECT_NAME/$EXPERIMENT_NAME}"
    'trainer.logger=[console]' "trainer.total_epochs=${TOTAL_EPOCHS:-1}"
    "trainer.save_freq=${SAVE_FREQ:-10}" "trainer.test_freq=${TEST_FREQ:-10}"
    "trainer.val_before_train=${VAL_BEFORE_TRAIN:-False}"

    "data.train_files=[\"$TRAIN_DATA\"]" "data.val_files=[\"$VAL_DATA\"]"
    data.return_raw_chat=True data.truncation=error data.filter_overlong_prompts=True
    "data.max_prompt_length=$PROMPT_LENGTH" "data.max_response_length=$RESPONSE_LENGTH"
    "data.train_batch_size=$TRAIN_BATCH_SIZE" "data.gen_batch_size=$TRAIN_BATCH_SIZE"

    "actor_rollout_ref.model.path=$MODEL_PATH" actor_rollout_ref.hybrid_engine=False
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False
    algorithm.rollout_correction.bypass_mode=True
    "$actor.use_kl_loss=False" "$actor.entropy_coeff=0" "$actor.optim.lr=${ACTOR_LR:-1e-6}"
    "$actor.clip_ratio_low=0.2" "$actor.clip_ratio_high=0.28" "$actor.clip_ratio_c=10.0"
    "$actor.ppo_mini_batch_size=$TRAIN_BATCH_SIZE" "$actor.ppo_micro_batch_size_per_gpu=1"
    "$actor.entropy_from_logits_with_chunking=True"
    "$actor.megatron.tensor_model_parallel_size=$TRAIN_TP"
    "$actor.megatron.pipeline_model_parallel_size=$TRAIN_PP"
    "$actor.megatron.context_parallel_size=$TRAIN_CP"
    "$actor.megatron.expert_model_parallel_size=$TRAIN_EP"
    "$actor.megatron.expert_tensor_parallel_size=1"
    "$actor.optim.use_precision_aware_optimizer=True"
    "+$actor.optim.override_optimizer_config.optimizer_cpu_offload=True"
    "+$actor.optim.override_optimizer_config.optimizer_offload_fraction=1.0"
    "+$actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True"
    "$actor.megatron.param_offload=True" "$actor.megatron.optimizer_offload=True"
    "$actor.megatron.override_transformer_config.recompute_granularity=full"
    "$actor.megatron.override_transformer_config.recompute_method=uniform"
    "$actor.megatron.override_transformer_config.recompute_num_layers=1"

    "$rollout.name=vllm" "$rollout.mode=async" "$rollout.checkpoint_engine.backend=nccl"
    "$rollout.nnodes=$ROLLOUT_NNODES" "$rollout.n_gpus_per_node=$ROLLOUT_NGPUS_PER_NODE"
    "$rollout.tensor_model_parallel_size=$GEN_TP" "$rollout.n=$N"
    "$rollout.prompt_length=$PROMPT_LENGTH" "$rollout.response_length=$RESPONSE_LENGTH"
    "$rollout.max_model_len=$((PROMPT_LENGTH + RESPONSE_LENGTH))"
    "$rollout.max_num_batched_tokens=8192" "$rollout.enable_chunked_prefill=True"
    "$rollout.gpu_memory_utilization=0.7" "$rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-32}"
    "$rollout.calculate_log_probs=True" "$rollout.log_prob_micro_batch_size_per_gpu=1"
    "$rollout.multi_turn.enable=True" "$rollout.multi_turn.format=${TOOL_PARSER:-qwen3_coder}"
    "$rollout.val_kwargs.n=1"
    "++$rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter"
    "++$framework.gateway_count=${GATEWAY_COUNT:-1}"
    "++$framework.log_dir=${AGENT_LOG_DIR:-$HOME/uni_agent_logs/$EXPERIMENT_NAME}"
    "++$framework.mask_unfinished_episode=True"
    "++$runner.runner_fqn=uni_agent.framework.task_runner.run_task"
    "++$runner.dispatch_mode=ray_task" "++$runner.trajectory_selection=longest"
    "++$runner.max_concurrent_sessions=$MAX_CONCURRENT_SESSIONS"
    "++$runner.session_timeout_seconds=${SESSION_TIMEOUT_SECONDS:-3600}"
    "++$runner.runner_kwargs.task_config_path=$TASK_CONFIG"
    "++$runner.runner_kwargs.model_name=${SERVED_MODEL_NAME:-${MODEL_PATH##*/}}"

    reward.reward_manager.name=dapo
    reward.custom_reward_function.path=pkg://examples.cline_swe_task.custom_reward
    reward.custom_reward_function.name=compute_score
)

case "${RAY_SUBMIT_MODE:-local}" in
    local) exec "${PYTHON:-python3}" "${cmd[@]}" "$@" ;;
    job)
        # Keep the remote driver and workers on the same locked GPU environment.
        uv_run=(uv run --locked --all-packages --python 3.12 --extra vllm --extra megatron --extra swebench)
        runtime_env="${RUNTIME_ENV:-examples/quickstart/training/runtime_env_uv.yaml}"
        exec ray job submit --working-dir . --runtime-env "$runtime_env" -- \
            env RAY_OVERRIDE_JOB_RUNTIME_ENV=1 "${uv_run[@]}" python "${cmd[@]}" \
            "ray_kwargs.ray_init.runtime_env.py_executable='${uv_run[*]} python'" "$@"
        ;;
    *) echo "RAY_SUBMIT_MODE must be local or job" >&2; exit 2 ;;
esac
