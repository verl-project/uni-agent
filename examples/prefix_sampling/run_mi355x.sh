#!/usr/bin/env bash
# Independent V1 launcher for SWE harnesses on an existing ROCm Ray cluster.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
case "${1:-}" in
    mini)   default_task=examples/mini_swe_agent/task_config_mini_swe_agent.yaml ;;
    claude) default_task=examples/quickstart/training/task_config_claude_code.yaml ;;
    react)  default_task=examples/quickstart/training/task_config_react.yaml ;;
    *.yaml|*.yml) default_task="$1" ;;
    *) echo "Usage: bash $0 mini|claude|react|path/to/task.yaml [--dry-run] [Hydra overrides...]" >&2; exit 2 ;;
esac
shift
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then dry_run=true; shift; fi
export TASK_CONFIG="${TASK_CONFIG:-$default_task}"
[[ -f "$TASK_CONFIG" ]] || { echo "Missing task YAML: $TASK_CONFIG" >&2; exit 2; }
export TRAINER_MODE="${TRAINER_MODE:-sync}"
export PREFIX_SAMPLING="${PREFIX_SAMPLING:-true}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
export TRAIN_TP="${TRAIN_TP:-4}" TRAIN_PP="${TRAIN_PP:-1}" TRAIN_CP="${TRAIN_CP:-2}" GEN_TP="${GEN_TP:-2}"
export N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}" PARAMETER_SYNC_STEP="${PARAMETER_SYNC_STEP:-4}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}" NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-0}"
export NUM_WARMUP_BATCHES="${NUM_WARMUP_BATCHES:-1}"
export RAY_STATUS_TIMEOUT="${RAY_STATUS_TIMEOUT:-30}"
case "$TRAINER_MODE" in
    sync)
        export NNODES="${NNODES:-4}" ROLLOUT_NNODES=0 NUM_WARMUP_BATCHES=0
        buffer=BudgetSyncBuffer ;;
    colocate_async)
        export NNODES="${NNODES:-4}" ROLLOUT_NNODES=0
        buffer=BudgetAsyncBuffer ;;
    separate_async)
        export NNODES="${NNODES:-2}" ROLLOUT_NNODES="${ROLLOUT_NNODES:-2}"
        [[ "$PARAMETER_SYNC_STEP" =~ ^[1-9][0-9]*$ && "$TRAIN_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || exit 2
        export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-$((TRAIN_BATCH_SIZE/PARAMETER_SYNC_STEP))}"
        if (( TRAIN_BATCH_SIZE != PARAMETER_SYNC_STEP * PPO_MINI_BATCH_SIZE )); then
            echo "separate_async requires TRAIN_BATCH_SIZE = PARAMETER_SYNC_STEP * PPO_MINI_BATCH_SIZE" >&2
            exit 2
        fi
        buffer=BudgetAsyncBuffer ;;
    *) echo "Use sync, colocate_async or separate_async" >&2; exit 2 ;;
esac
[[ "$TRAIN_BATCH_SIZE" =~ ^[1-9][0-9]*$ && "$NUM_WARMUP_BATCHES" =~ ^(0|[1-9][0-9]*)$ ]] || exit 2

af=actor_rollout_ref.rollout.custom.agent_framework
model=${MODEL_PATH:-$HOME/models/Qwen3.5-9B}
train=${TRAIN_DATA:-$HOME/data/swe_agent/swe_rebench_filtered.parquet}
val=${VAL_DATA:-$HOME/data/swe_agent/swe_bench_verified.parquet}
exp=${EXPERIMENT_NAME:-ps_${TRAINER_MODE}_$(date +%Y%m%d_%H%M%S)}
prompt=${PROMPT_LENGTH:-4096}
response=${RESPONSE_LENGTH:-32768}
defaults=(
    trainer.use_v1=true transfer_queue.enable=true
    "trainer.nnodes=$NNODES" "trainer.n_gpus_per_node=$N_GPUS_PER_NODE"
    "trainer.project_name=${PROJECT_NAME:-prefix_sampling}" "trainer.experiment_name=$exp"
    "trainer.default_local_dir=${CKPTS_DIR:-checkpoints/$exp}"
    "trainer.total_epochs=${TOTAL_EPOCHS:-1}" "trainer.val_before_train=${VAL_BEFORE_TRAIN:-false}"
    'trainer.logger=[console]' "trainer.test_freq=${TEST_FREQ:--1}" "trainer.save_freq=${SAVE_FREQ:--1}"
    '++ray_kwargs.ray_init.address=auto' '++ray_kwargs.ray_init.runtime_env.env_vars.TRANSFER_QUEUE_ENABLE=""'
    "data.train_files=['$train']" "data.val_files=['$val']"
    data.return_raw_chat=true data.trust_remote_code=true data.truncation=left data.dataloader_num_workers=0
    "data.max_prompt_length=$prompt" "data.max_response_length=$response"
    "actor_rollout_ref.model.path=$model" actor_rollout_ref.model.use_remove_padding=false
    actor_rollout_ref.actor.megatron.use_remove_padding=false
    "actor_rollout_ref.actor.optim.lr=${ACTOR_LR:-1e-6}"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-16}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.rollout.name=${ENGINE:-vllm}" actor_rollout_ref.rollout.mode=async
    "actor_rollout_ref.rollout.prompt_length=$prompt" "actor_rollout_ref.rollout.response_length=$response"
    "actor_rollout_ref.rollout.max_model_len=$((prompt+response))"
    "actor_rollout_ref.rollout.max_num_batched_tokens=$((prompt+response))"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL:-0.7}"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$GEN_TP"
    "actor_rollout_ref.rollout.nnodes=$ROLLOUT_NNODES" "actor_rollout_ref.rollout.n_gpus_per_node=$N_GPUS_PER_NODE"
    "actor_rollout_ref.rollout.checkpoint_engine.backend=${CE_BACKEND:-nccl}"
    actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.rollout.multi_turn.enable=true actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1
    "actor_rollout_ref.rollout.multi_turn.format=${TOOL_PARSER:-qwen3_coder}"
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter
    "++$af.gateway_count=${GATEWAY_COUNT:-8}"
    "++$af.log_dir=${AGENT_LOG_DIR:-outputs/$exp}"
    "++$af.agent_runners.task.runner_fqn=${RUNNER_FQN:-uni_agent.framework.task_runner.run_task}"
    "++$af.agent_runners.task.runner_kwargs.model_name=${SERVED_MODEL_NAME:-${model##*/}}"
    "++$af.agent_runners.task.dispatch_mode=ray_task"
    "++$af.agent_runners.task.max_concurrent_sessions=${MAX_CONCURRENT_SESSIONS:-256}"
    "++$af.agent_runners.task.session_timeout_seconds=${SESSION_TIMEOUT_SECONDS:-3600}"
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false
    reward.reward_manager.name=dapo reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner
    reward.custom_reward_function.name=score_from_runner_result
)
for role in actor ref; do
    defaults+=(
        "actor_rollout_ref.$role.megatron.tensor_model_parallel_size=$TRAIN_TP"
        "actor_rollout_ref.$role.megatron.pipeline_model_parallel_size=$TRAIN_PP"
        "actor_rollout_ref.$role.megatron.context_parallel_size=$TRAIN_CP"
        "actor_rollout_ref.$role.megatron.param_offload=${OFFLOAD:-true}"
    )
done
if [[ -n "${TOTAL_TRAINING_STEPS:-}" ]]; then defaults+=("trainer.total_training_steps=$TOTAL_TRAINING_STEPS"); fi

overrides=(
    "++$af.framework_class_fqn=uni_agent.prefix_framework.PrefixFramework"
    "++$af.prefix_sampling=$PREFIX_SAMPLING"
    "++$af.rollout_dispatch_size=${PS_DISPATCH_SIZE:-0}"
    "++$af.agent_runners.task.runner_kwargs.task_config_path=$TASK_CONFIG"
    "trainer.v1.trainer_mode=$TRAINER_MODE"
    "trainer.v1.colocate_async.num_warmup_batches=$NUM_WARMUP_BATCHES"
    "trainer.v1.separate_async.num_warmup_batches=$NUM_WARMUP_BATCHES"
    "trainer.v1.separate_async.parameter_sync_step=$PARAMETER_SYNC_STEP"
    trainer.v1.sampler.max_off_policy_strategy=wait
    trainer.v1.sampler.sync_refill_failed_groups=false
    trainer.v1.sampler.custom_sampler.path=pkg://uni_agent.prefix_buffer
    "trainer.v1.sampler.custom_sampler.name=$buffer"
    algorithm.filter_groups.enable=false
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    actor_rollout_ref.rollout.n=8
    "++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE=\"$NCCL_P2P_DISABLE\""
    "++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE=\"$NCCL_SHM_DISABLE\""
)
if [[ "$TRAINER_MODE" == separate_async ]]; then
    overrides+=("actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE")
fi
command=(python3 -m verl.trainer.main_ppo --config-name=ppo_megatron_trainer "${defaults[@]}" "$@" "${overrides[@]}")
echo "task=$TASK_CONFIG mode=$TRAINER_MODE trainer_nodes=$NNODES rollout_nodes=$ROLLOUT_NNODES groups=$TRAIN_BATCH_SIZE sessions=$((TRAIN_BATCH_SIZE*8)) warmup_sessions=$((NUM_WARMUP_BATCHES*TRAIN_BATCH_SIZE*8)) prefix_sampling=$PREFIX_SAMPLING"
if "$dry_run"; then
    printf '%q ' "${command[@]}"; echo
    exit 0
fi
# The image must already contain the ROCm dependencies on all nodes.
timeout "$RAY_STATUS_TIMEOUT" ray status >/dev/null || { echo "Start the Ray GPU cluster first." >&2; exit 1; }
python3 - <<'PY'
import os
import ray
import torch

if not torch.version.hip:
    raise SystemExit("Use a ROCm PyTorch training image")
ray.init(address="auto", logging_level="ERROR")
required = int(os.environ["NNODES"]) + int(os.environ["ROLLOUT_NNODES"])
gpus = int(os.environ["N_GPUS_PER_NODE"])
if sum(n["Alive"] and n["Resources"].get("GPU", 0) >= gpus for n in ray.nodes()) < required:
    raise SystemExit(f"Need {required} live Ray nodes with {gpus} GPUs each")
ray.shutdown()
PY
if [[ "${RAY_SUBMIT_MODE:-job}" == local ]]; then
    export PYTHONPATH="$PWD:$PWD/verl:${PYTHONPATH:-}"
    exec "${command[@]}"
fi
ray_args=(job submit --no-wait --working-dir "${WORKING_DIR:-$PWD}")
if [[ -n "${RUNTIME_ENV:-}" ]]; then ray_args+=(--runtime-env "$RUNTIME_ENV"); fi
exec ray "${ray_args[@]}" -- "${command[@]}"
