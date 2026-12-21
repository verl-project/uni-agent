#!/usr/bin/env bash
# Qwen3.8-27B agent RL. Run from the Uni-Agent root. Edit the defaults here
# or export the same variables. Trailing Hydra arguments have final precedence.
set -euo pipefail

# ---- Model and datasets (paths visible to all Ray nodes) ------------------
DATA_DIR=${DATA_DIR:-/mnt/shared}
RUNTIME_DIR=${RUNTIME_DIR:-"$DATA_DIR/runs"}
MODEL_PATH=${MODEL_PATH:-"$DATA_DIR/models/Qwen3.8-27B"}
TRAIN_FILE=${TRAIN_FILE:-"$DATA_DIR/data/uni_agent/swe_rebench_filtered_1150.parquet"}
TEST_FILE=${TEST_FILE:-"$DATA_DIR/data/uni_agent/swe_bench_verified.parquet"}

# ---- Harness, sandbox and runtime ------------------------------------------
HARNESS=${HARNESS:-react}       # react | claude_code | mini_swe_agent | toy
TOY_K=${TOY_K:-2}                # Synthetic successes per 8 sessions: 1, 2, 6 or 7.
SANDBOX=${SANDBOX:-auto}        # auto (YAML/sample), docker, e2b, modal, vefaas, openyuanrong, ...
TASK_CONFIG=${TASK_CONFIG:-}    # Optional custom YAML takes precedence over HARNESS.
RUNTIME_ENV=${RUNTIME_ENV:-examples/quickstart/training/runtime_env_uv.yaml}  # Ray env and credentials
TRAIN_PYTHON=${TRAIN_PYTHON:-}  # On ROCm set the absolute Python path on every node. Empty uses locked uv.
TOOL_PARSER=${TOOL_PARSER:-qwen3_coder}
GATEWAY_COUNT=${GATEWAY_COUNT:-32}
CONCURRENCY=${CONCURRENCY:-1024}

# ---- Cluster and rollout budget -------------------------------------------
TRAINER_MODE=${TRAINER_MODE:-colocate_async}  # sync | colocate_async | separate_async
NNODES=${NNODES:-}              # Auto: 4 shared, or 2 trainer nodes in separate_async.
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-2}
ROLLOUT_NGPUS_PER_NODE=${ROLLOUT_NGPUS_PER_NODE:-$NGPUS_PER_NODE}
PARAMETER_SYNC_STEP=${PARAMETER_SYNC_STEP:-4}
train_prompt_bsz=${TRAIN_PROMPT_BSZ:-64}
n_resp_per_prompt=${N_RESP_PER_PROMPT:-8}
train_prompt_mini_bsz=${PPO_MINI_BATCH_SIZE:-16}
num_warmup_batches=${NUM_WARMUP_BATCHES:-0}
total_training_steps=${TOTAL_TRAINING_STEPS:-null}
train_tp=${TP:-2}
train_pp=${PP:-1}
train_cp=${CP:-1}
gen_tp=${GEN_TP:-8}
max_prompt_length=${MAX_PROMPT_LENGTH:-8192}
max_response_length=${MAX_RESPONSE_LENGTH:-24576}

# ---- Output ---------------------------------------------------------------
project_name=${PROJECT_NAME:-Uni-Agent-Qwen3.8-27B}
exp_name=${EXP_NAME:-"$(date +%Y%m%d%H)_exp"}
CKPTS_DIR=${CKPTS_DIR:-"$RUNTIME_DIR/ckpts/$project_name/$exp_name"}
AGENT_LOG_DIR=${AGENT_LOG_DIR:-"$RUNTIME_DIR/logs/$project_name/$exp_name"}

# ---- Resolve the task recipe without modifying YAML on disk ---------------
provider=$SANDBOX
runner_fqn=uni_agent.framework.task_runner.run_task
dispatch_mode=ray_task
toy_args=()
if [[ "$HARNESS" == toy ]]; then
    case "$TOY_K" in
        1|2|6|7) ;;
        *) echo "TOY_K must be 1, 2, 6 or 7 to trigger replay at n=8." >&2; exit 2 ;;
    esac
    echo "TOY ONLY: synthetic rewards ($TOY_K/8), no sandbox, no checkpoint. Ignoring task and dataset paths." >&2
    TRAIN_FILE=examples/prefix_sampling/toy.jsonl
    TEST_FILE=$TRAIN_FILE
    runner_fqn=uni_agent.prefix_toy.run_toy
    dispatch_mode=inline_async
    provider=none
    train_prompt_bsz=16
    train_prompt_mini_bsz=4
    n_resp_per_prompt=8
    num_warmup_batches=0
    total_training_steps=1
    LR_WARMUP_STEPS=0  # Megatron requires warmup shorter than the one-step schedule.
    max_prompt_length=1024
    max_response_length=1024
    toy_args=(
        ++data.apply_chat_template_kwargs.enable_thinking=False
        ++actor_rollout_ref.rollout.custom.agent_framework.rollout_dispatch_size=8
        trainer.resume_mode=disable trainer.save_freq=-1 trainer.test_freq=-1
        "trainer.logger=['console']"
    )
elif [[ -z "$TASK_CONFIG" ]]; then
    case "$HARNESS" in
        react)
            TASK_CONFIG=examples/quickstart/training/task_config_react.yaml
            if [[ "$provider" == auto ]]; then provider=vefaas; fi
            ;;
        claude_code)
            TASK_CONFIG=examples/quickstart/training/task_config_claude_code.yaml
            if [[ "$provider" == auto ]]; then provider=modal; fi
            if [[ "$provider" == openyuanrong ]]; then
                TASK_CONFIG=examples/claude_code_swe_task/task_config_claude_code_openyuanrong.yaml
            fi
            ;;
        mini_swe_agent)
            TASK_CONFIG=examples/mini_swe_agent/task_config_mini_swe_agent.yaml
            if [[ "$provider" != auto && "$provider" != openyuanrong ]]; then
                echo "The bundled Mini-SWE-Agent YAML needs OpenYuanrong mounts and a tunnel. Set TASK_CONFIG for $provider." >&2
                exit 2
            fi
            ;;
        *)
            echo "Unknown HARNESS=$HARNESS. Supply TASK_CONFIG for a custom harness." >&2
            exit 2
            ;;
    esac
fi

runner=++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task
if [[ "$HARNESS" == toy ]]; then
    runner_args=("$runner.runner_kwargs.successes=$TOY_K")
else
    runner_args=("$runner.runner_kwargs.task_config_path=$TASK_CONFIG")
    if [[ "$SANDBOX" != auto ]]; then
        runner_args+=("$runner.runner_kwargs.sandbox_provider=$SANDBOX")
    fi
fi

pool_args=()
case "$TRAINER_MODE" in
    sync|colocate_async) NNODES=${NNODES:-4} ;;
    separate_async)
        NNODES=${NNODES:-2}
        pool_args=(
            actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES"
            actor_rollout_ref.rollout.n_gpus_per_node="$ROLLOUT_NGPUS_PER_NODE"
            trainer.v1.separate_async.num_warmup_batches="$num_warmup_batches"
            trainer.v1.separate_async.parameter_sync_step="$PARAMETER_SYNC_STEP"
        )
        ;;
    *)
        echo "Unsupported TRAINER_MODE=$TRAINER_MODE" >&2
        exit 2
        ;;
esac

SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-"$(basename "$MODEL_PATH")"}
MASK_UNFINISHED_EPISODE=${MASK_UNFINISHED_EPISODE:-False}
rollout_mode=${ROLLOUT_MODE:-async}
rollout_name=${ROLLOUT_NAME:-vllm}

if [[ -n "$TRAIN_PYTHON" ]]; then
    PYTHON_CMD=("$TRAIN_PYTHON")
else
    PYTHON_CMD=(uv run --locked --all-packages --python 3.12
        --extra "$rollout_name" --extra megatron --extra "${UV_TASK_EXTRA:-swebench}")
    case "$provider" in
        modal|e2b|boxd|vefaas) default_extra=$provider ;;
        gke_agent_sandbox) default_extra=gke ;;
        *) default_extra="" ;;
    esac
    sandbox_extra=${UV_SANDBOX_EXTRA:-$default_extra}
    if [[ -n "$sandbox_extra" ]]; then PYTHON_CMD+=(--extra "$sandbox_extra"); fi
    PYTHON_CMD+=(python)
fi
printf -v RAY_PY_EXECUTABLE '%q ' "${PYTHON_CMD[@]}"
RAY_PY_EXECUTABLE=${RAY_PY_EXECUTABLE% }

# Algorithm parameters
adv_estimator=${ADV_ESTIMATOR:-grpo}

use_kl_in_reward=${USE_KL_IN_REWARD:-False}
kl_coef=${KL_COEF:-0.0}
use_kl_loss=${USE_KL_LOSS:-True}
kl_loss_coef=${KL_LOSS_COEF:-1e-3}

clip_ratio_low=${CLIP_RATIO_LOW:-0.2}
clip_ratio_high=${CLIP_RATIO_HIGH:-0.28}
clip_ratio_c=${CLIP_RATIO_C:-10}

# Response length parameters
enable_overlong_buffer=${ENABLE_OVERLONG_BUFFER:-False}
overlong_buffer_len=${OVERLONG_BUFFER_LEN:-$((1024 * 4))}  # unused
overlong_penalty_factor=${OVERLONG_PENALTY_FACTOR:-1.0}

loss_agg_mode=${LOSS_AGG_MODE:-"seq-mean-token-mean"}
loss_mode=${LOSS_MODE:-vanilla}
# Evict groups whose rewards are all equal (zero GRPO advantage).
filter_zero_adv_groups=${FILTER_ZERO_ADV_GROUPS:-False}

# Sampling
temperature=${TEMPERATURE:-1.0}
top_p=${TOP_P:-1.0}
top_k=${TOP_K:--1}
val_temperature=${VAL_TEMPERATURE:-1.0}
val_top_p=${VAL_TOP_P:-0.95}
val_top_k=${VAL_TOP_K:--1}

# Optimizer
lr=${LR:-1e-6}
lr_warmup_steps=${LR_WARMUP_STEPS:-10}
lr_decay_steps=${LR_DECAY_STEPS:-null}
# Resume restores the LR scheduler step from the checkpoint instead of restarting warmup.
use_ckpt_lr_scheduler=${USE_CKPT_LR_SCHEDULER:-True}

# Performance Related Parameter
use_dynamic_bsz=${USE_DYNAMIC_BSZ:-False}
offload=${OFFLOAD:-True}
actor_ppo_max_token_len=$(((max_prompt_length + max_response_length) / train_cp))
infer_ppo_max_token_len=$(((max_prompt_length + max_response_length) / train_cp))
gpu_memory_utilization=${GPU_MEM_UTIL:-0.60}
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-32768}
optimizer_offload_fraction=${OFFLOAD_FRACTION:-1.0}
CE_BACKEND=${CE_BACKEND:-nccl}  # weight-sync checkpoint engine

# Rollout-only speculative decoding with the checkpoint's MTP layer. Weight sync does not
# carry the MTP layer, so the rollout engine loads the real checkpoint (load_format=auto).
ENABLE_MTP=${ENABLE_MTP:-False}
MTP_NUM_SPECULATIVE_TOKENS=${MTP_NUM_SPECULATIVE_TOKENS:-2}

USE_MBRIDGE=${USE_MBRIDGE:-True}
USE_DIST_CKPT=${USE_DIST_CKPT:-False}

test_freq=${TEST_FREQ:--1}
save_freq=${SAVE_FREQ:-10}

# ============================================================================
# PPO clips pi_current/pi_old; token-level TIS separately corrects pi_old/pi_rollout.
# ============================================================================
bypass_mode=${BYPASS_MODE:-False}                                # True => old_log_prob = rollout_log_prob
bypass_loss_type=${BYPASS_LOSS_TYPE:-ppo_clip}                   # ppo_clip | reinforce
rollout_is=${ROLLOUT_IS:-token}
rollout_is_threshold=${ROLLOUT_IS_THRESHOLD:-2.0}                # single float => TIS upper clamp; "lo_hi" string => IcePop
rollout_is_batch_normalize=${ROLLOUT_IS_BATCH_NORMALIZE:-False}  # normalize IS weights to mean=1.0 within a batch
rollout_rs=${ROLLOUT_RS:-null}                                   # no rejection sampling
rollout_rs_threshold=${ROLLOUT_RS_THRESHOLD:-null}

if [[ "${ENABLE_MTP}" == "True" ]]; then
    mtp_overrides=(
        ++actor_rollout_ref.rollout.mtp._target_=verl.workers.config.MtpConfig
        ++actor_rollout_ref.rollout.mtp.enable=True
        ++actor_rollout_ref.rollout.mtp.enable_rollout=True
        ++actor_rollout_ref.rollout.mtp.method=mtp
        ++actor_rollout_ref.rollout.mtp.num_speculative_tokens="${MTP_NUM_SPECULATIVE_TOKENS}"
        actor_rollout_ref.rollout.load_format=auto
    )
else
    mtp_overrides=()
fi

ray job submit --no-wait --working-dir . --runtime-env "${RUNTIME_ENV}" \
    -- env RAY_OVERRIDE_JOB_RUNTIME_ENV=1 \
    "${PYTHON_CMD[@]}" -m uni_agent.train \
    --config-name=ppo_megatron_trainer \
    "ray_kwargs.ray_init.runtime_env.py_executable='${RAY_PY_EXECUTABLE}'" \
    trainer.use_v1=True \
    trainer.v1.trainer_mode="$TRAINER_MODE" \
    "${pool_args[@]}" \
    trainer.v1.colocate_async.num_warmup_batches=${num_warmup_batches} \
    transfer_queue.enable=True \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.prompt_key=prompt \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_prompt_bsz} \
    data.return_raw_chat=True \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.norm_adv_by_std_in_grpo=True \
    algorithm.filter_groups.enable=${filter_zero_adv_groups} \
    algorithm.filter_groups.metric=reward \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=${clip_ratio_c} \
    +actor_rollout_ref.model.override_config.model_config.max_position_embeddings=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.mtp.enable=False \
    actor_rollout_ref.actor.megatron.use_remove_padding=False \
    actor_rollout_ref.actor.megatron.sequence_parallel=False \
    actor_rollout_ref.ref.megatron.sequence_parallel=False \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.actor.optim.optimizer=adam \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=${lr_warmup_steps} \
    actor_rollout_ref.actor.optim.lr_decay_style='constant' \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.optim.betas='[0.9,0.98]' \
    actor_rollout_ref.actor.optim.lr_decay_steps=${lr_decay_steps} \
    actor_rollout_ref.actor.optim.use_checkpoint_opt_param_scheduler=${use_ckpt_lr_scheduler} \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=${optimizer_offload_fraction} \
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True \
    actor_rollout_ref.actor.megatron.use_mbridge=$USE_MBRIDGE \
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=$USE_DIST_CKPT \
    actor_rollout_ref.actor.megatron.param_offload=${offload} \
    actor_rollout_ref.actor.megatron.optimizer_offload=${offload} \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${train_tp} \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${train_pp} \
    actor_rollout_ref.actor.megatron.context_parallel_size=${train_cp} \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto \
    ++actor_rollout_ref.ref.megatron.override_transformer_config.attention_backend=auto \
    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=False \
    +actor_rollout_ref.actor.megatron.override_transformer_config.masked_softmax_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.bias_activation_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.bias_dropout_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=False \
    +actor_rollout_ref.actor.megatron.override_transformer_config.deallocate_pipeline_outputs=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.persist_layer_norm=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1 \
    algorithm.rollout_correction.bypass_mode=${bypass_mode} \
    algorithm.rollout_correction.rollout_is=${rollout_is} \
    algorithm.rollout_correction.rollout_is_threshold=${rollout_is_threshold} \
    algorithm.rollout_correction.rollout_is_batch_normalize=${rollout_is_batch_normalize} \
    algorithm.rollout_correction.rollout_rs=${rollout_rs} \
    algorithm.rollout_correction.rollout_rs_threshold="${rollout_rs_threshold}" \
    algorithm.rollout_correction.loss_type=${bypass_loss_type} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=${bypass_mode} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=${rollout_is} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold=${rollout_is_threshold} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize=${rollout_is_batch_normalize} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs=${rollout_rs} \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs_threshold="${rollout_rs_threshold}" \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=${bypass_loss_type} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    "+actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model','optimizer','extra']" \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    ++actor_rollout_ref.rollout.multi_turn.format=${TOOL_PARSER} \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter \
    ++actor_rollout_ref.rollout.custom.agent_framework.gateway_count=${GATEWAY_COUNT} \
    ++actor_rollout_ref.rollout.custom.agent_framework.log_dir=${AGENT_LOG_DIR} \
    "$runner.runner_fqn=$runner_fqn" \
    ++actor_rollout_ref.rollout.custom.agent_framework.allowed_request_sampling_param_keys="[temperature,top_p,top_k]" \
    "$runner.dispatch_mode=$dispatch_mode" \
    $runner.max_concurrent_sessions=${CONCURRENCY} \
    $runner.trajectory_selection=longest \
    "${runner_args[@]}" \
    "$runner.runner_kwargs.model_name=$SERVED_MODEL_NAME" \
    ++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode=${MASK_UNFINISHED_EPISODE} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.checkpoint_engine.backend=${CE_BACKEND} \
    actor_rollout_ref.rollout.prompt_length=${max_prompt_length} \
    actor_rollout_ref.rollout.response_length=${max_response_length} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens} \
    actor_rollout_ref.rollout.max_model_len=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.temperature=${val_temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${val_top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.nccl_timeout=9600 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    "${mtp_overrides[@]}" \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.ref.megatron.use_dist_checkpointing=${USE_DIST_CKPT} \
    actor_rollout_ref.ref.megatron.param_offload=${offload} \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${train_tp} \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${train_pp} \
    actor_rollout_ref.ref.megatron.context_parallel_size=${train_cp} \
    reward.reward_manager.name=dapo \
    reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner \
    reward.custom_reward_function.name=score_from_runner_result \
    +reward.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} \
    +reward.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len} \
    +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor} \
    +reward.reward_kwargs.overlong_buffer_cfg.log=False \
    +reward.reward_kwargs.max_resp_len=${max_response_length} \
    "trainer.logger=['console','wandb']" \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.val_before_train=False \
    trainer.save_freq=${save_freq} \
    trainer.total_epochs=10 \
    trainer.total_training_steps="${total_training_steps}" \
    trainer.resume_mode=auto \
    trainer.log_val_generations=10 \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.nnodes="${NNODES}" \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.test_freq="${test_freq}" \
    "${toy_args[@]}" \
    "$@"
