#!/usr/bin/env bash
# One GRPO step on Qwen3.5-4B with verl, Megatron, vLLM and the ReAct SWE task.
# Set DATA_DIR, RUNTIME_DIR and a private RUNTIME_ENV for the Ray cluster.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${RUNTIME_DIR:?Set RUNTIME_DIR to a shared output directory}"
MODEL_PATH=${MODEL_PATH:-"${DATA_DIR:?Set DATA_DIR or MODEL_PATH}/models/Qwen3.5-4B"}
TRAIN_FILE=${TRAIN_FILE:-"${DATA_DIR:?Set DATA_DIR or TRAIN_FILE}/data/uni_agent/swe_rebench_filtered_1150.parquet"}
TEST_FILE=${TEST_FILE:-"${DATA_DIR:?Set DATA_DIR or TEST_FILE}/data/uni_agent/swe_bench_verified.parquet"}
RUNTIME_ENV=${RUNTIME_ENV:-examples/quickstart/training/runtime_env_uv.yaml}
TASK_CONFIG=${TASK_CONFIG:-examples/quickstart/training/task_config_react.yaml}
EXP_NAME=${EXP_NAME:-"qwen3p5_v2_$(date +%Y%m%d%H%M%S)"}
ROLLOUT_NAME=${ROLLOUT_NAME:-vllm}
TRAIN_PROMPT_BSZ=${TRAIN_PROMPT_BSZ:-4}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-32768}
MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
CP=${CP:-4}

# verl loads the adapter directly as its agent loop manager.
framework_args=(
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework_v2.verl_adapter.VerlRolloutAdapter
    actor_rollout_ref.rollout.agent.num_workers="${AGENT_NUM_WORKERS:-2}"
    +agent_framework.gateway_count="${GATEWAY_COUNT:-2}"
    +agent_framework.log_dir="${RUNTIME_DIR}/logs/${EXP_NAME}"
    +agent_framework.trajectory_selection=longest
    +agent_framework.runner_kwargs.task_config_path="${TASK_CONFIG}"
    +agent_framework.runner_kwargs.model_name="${SERVED_MODEL_NAME:-$(basename "${MODEL_PATH}")}"
    reward.reward_manager.name=dapo
    reward.custom_reward_function.path=pkg://uni_agent.framework_v2.task_runner
    reward.custom_reward_function.name=score_from_runner_result
)

# Use the same locked Python environment on the Ray driver and workers.
uv_run=(uv run --locked --all-packages --python 3.12 --extra "${ROLLOUT_NAME}" --extra megatron
    --extra swebench --extra "${UV_SANDBOX_EXTRA:-vefaas}")
printf -v worker_python '%q ' "${uv_run[@]}" python

ray job submit --no-wait --working-dir . --runtime-env "${RUNTIME_ENV}" \
    -- env RAY_OVERRIDE_JOB_RUNTIME_ENV=1 "${uv_run[@]}" python -m verl.trainer.main_ppo \
    --config-name=ppo_trainer model_engine=megatron \
    "ray_kwargs.ray_init.runtime_env.py_executable='${worker_python% }'" \
    trainer.use_v1=True \
    trainer.v1.trainer_mode=colocate_async \
    trainer.v1.colocate_async.num_warmup_batches="${NUM_WARMUP_BATCHES:-0}" \
    transfer_queue.enable=True \
    data.train_files="${TRAIN_FILE}" data.val_files="${TEST_FILE}" \
    data.prompt_key=prompt data.return_raw_chat=True data.filter_overlong_prompts=True \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.train_batch_size="${TRAIN_PROMPT_BSZ}" \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr="${LR:-1e-6}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-${TRAIN_PROMPT_BSZ}}" \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$(((MAX_MODEL_LEN + CP - 1) / CP))" \
    actor_rollout_ref.actor.megatron.context_parallel_size="${CP}" \
    actor_rollout_ref.actor.megatron.param_offload=True \
    actor_rollout_ref.actor.megatron.optimizer_offload=True \
    actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.name="${ROLLOUT_NAME}" actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n="${N_RESP_PER_PROMPT:-2}" actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format="${TOOL_PARSER:-qwen3_coder}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${GEN_TP:-1}" \
    actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LEN}" \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    "${framework_args[@]}" \
    trainer.project_name=Uni-Agent-framework-v2 trainer.experiment_name="${EXP_NAME}" \
    trainer.default_local_dir="${RUNTIME_DIR}/ckpts/${EXP_NAME}" \
    trainer.nnodes="${NNODES:-1}" trainer.n_gpus_per_node="${NGPUS_PER_NODE:-8}" \
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS:-1}" \
    trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq="${SAVE_FREQ:--1}" \
    'trainer.logger=[console]' \
    "$@"
