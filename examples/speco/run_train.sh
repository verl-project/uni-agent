#!/usr/bin/env bash
set -euo pipefail

speco_commit=325914d7f05e7952b079843777d949cf41c4879a
mode=${1:-check}
case "$mode" in
    revision)
        printf '%s\n' "$speco_commit"
        exit 0
        ;;
    check|smoke|plan|run) ;;
    *)
        printf 'Usage: bash %s [revision|check|smoke|plan|run] [Hydra overrides for plan or run]\n' "$0" >&2
        exit 2
        ;;
esac
if (( $# )); then
    shift
fi

if [[ $mode == check || $mode == smoke ]]; then
    if (( $# )); then
        printf '%s uses a fixed profile. Use plan or run for Hydra overrides.\n' "$mode" >&2
        exit 2
    fi
    NNODES=2 NDEVICES_PER_NODE=16 ACTOR_TP=4 ACTOR_CP=2 ROLLOUT_TP=4
    TRAIN_BATCH_SIZE=12 ROLLOUT_N=4 PPO_MINI_BATCH_SIZE=6
    MAX_PROMPT_LENGTH=8000 MAX_RESPONSE_LENGTH=64000
    GATEWAY_COUNT=8 CONCURRENCY=64 TOTAL_TRAINING_STEPS=3 TEST_FREQ=-1 SAVE_FREQ=-1
fi

if [[ $mode == check ]]; then
    # Hydra composes the config without opening any of these paths.
    MODEL_PATH=./policy DRAFTER_PATH=./draft SERVED_MODEL_NAME=policy
    TRAIN_FILE=./train.parquet VAL_FILE=./validation.parquet
    TASK_CONFIG=./task.yaml OUTPUT_DIR=./output
fi

: "${MODEL_PATH:?Set MODEL_PATH to the policy checkpoint}"
: "${DRAFTER_PATH:?Set DRAFTER_PATH to a compatible DSpark checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the prepared training parquet}"
: "${VAL_FILE:?Set VAL_FILE to the prepared validation parquet}"
: "${TASK_CONFIG:?Set TASK_CONFIG to the Uni-Agent task YAML}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a directory visible to the Ray workers}"

NNODES=${NNODES:-2}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-16}
ACTOR_TP=${ACTOR_TP:-4}
ACTOR_CP=${ACTOR_CP:-2}
ROLLOUT_TP=${ROLLOUT_TP:-4}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-12}
ROLLOUT_N=${ROLLOUT_N:-4}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-6}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8000}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-64000}
MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-$(basename "$MODEL_PATH")}

if [[ "$NNODES:$NDEVICES_PER_NODE:$ACTOR_TP:$ACTOR_CP:$ROLLOUT_TP" != 2:16:4:2:4 ]]; then
    echo "This profile requires two 16-NPU nodes, Actor TP4/CP2 and rollout TP4." >&2
    exit 2
fi
python_bin=${PYTHON_BIN:-python3}
# Keep stdin available for Hydra's resolved YAML.
validate_recipe() {
    "$python_bin" -c '
# Licensed under the Apache License, Version 2.0
"""Check the resolved recipe and the source bridge before Ray submission."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path


def package_dir(name):
    spec = find_spec(name)
    if spec is None or not spec.origin:
        raise SystemExit(f"Cannot find {name} in this Python environment")
    return Path(spec.origin).resolve().parent


def check_speco_revision(expected):
    for package, variable in (("uni_agent", "UNI_AGENT_ROOT"), ("verl", "VERL_SPECO_UPSTREAM_ROOT")):
        configured = os.environ.get(variable)
        if configured and package_dir(package) != (Path(configured) / package).resolve():
            raise SystemExit(
                f"Python found {package} in {package_dir(package)}. "
                f"Check {variable} and PYTHONPATH, then run from the staged Uni-Agent checkout."
            )
    root = package_dir("verl_speco").parent
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    actual = result.stdout.strip()
    if result.returncode != 0 or actual != expected:
        found = actual or "no Git revision"
        raise SystemExit(f"SpeCo checkout at {root} has {found}. Expected {expected}. See README setup.")


def check_bridge(submitting):
    from verl_speco.integration.uni_agent_rollout_bridge import stage_session_bridge

    # Exercise both source anchors on private copies, never patch an installed package.
    targets = {
        "uni_agent": "gateway/session/session.py",
        "verl": "workers/rollout/vllm_rollout/vllm_async_server.py",
    }
    with tempfile.TemporaryDirectory() as tmp:
        pairs = []
        for package, relative in targets.items():
            src = package_dir(package) / relative
            dst = Path(tmp) / package / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            pairs.append((src, dst))
        stage_session_bridge(Path(tmp) / "uni_agent", Path(tmp) / "verl")
        if submitting:
            for src, staged in pairs:
                if src.read_text(encoding="utf-8") != staged.read_text(encoding="utf-8"):
                    raise SystemExit(f"Stage the Uni-Agent bridge before submission. Missing edits in {src}")


def main():
    mode = sys.argv[1]
    if mode == "revision":
        check_speco_revision(sys.argv[2])
        return

    import yaml
    from omegaconf import OmegaConf
    from verl_speco.trainer.v1.training_config import validate_v1_training_config

    source = sys.stdin.read()
    if not source.strip():
        raise SystemExit("No resolved Hydra config. Check the launcher errors above.")
    cfg = OmegaConf.create(source)
    validate_v1_training_config(cfg)
    task = "actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task"
    expected = {
        "trainer.nnodes": 2,
        "trainer.n_gpus_per_node": 16,
        "trainer.v1.trainer_mode": "colocate_async",
        "actor_rollout_ref.actor.megatron.context_parallel_size": 2,
        "actor_rollout_ref.actor.megatron.tensor_model_parallel_size": 4,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 4,
        "actor_rollout_ref.rollout.drafter.enable": True,
        "actor_rollout_ref.rollout.drafter.enable_drafter_training": True,
        "actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_rollout": True,
        "actor_rollout_ref.rollout.drafter.training.rollout_hidden_node_local": True,
        "actor_rollout_ref.rollout.drafter.training.dspark_max_window": 2145,
        "actor_rollout_ref.rollout.drafter.training.dspark_block_size": 16,
        "actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens": 7,
        "actor_rollout_ref.rollout.drafter.training.training_interval_steps": 2,
        "actor_rollout_ref.rollout.drafter.training.packing.enable": False,
        "actor_rollout_ref.rollout.drafter.vllm.acceptance_sidecar_enabled": False,
        f"{task}.runner_fqn": "uni_agent.framework.task_runner.run_task",
    }
    if mode in ("check", "smoke"):
        expected.update(
            {
                "data.train_batch_size": 12,
                "data.max_prompt_length": 8000,
                "data.max_response_length": 64000,
                "actor_rollout_ref.rollout.n": 4,
                "actor_rollout_ref.rollout.drafter.training.lr": 5e-5,
                "actor_rollout_ref.rollout.drafter.training.dspark_confidence_loss_alpha": 0.0,
                "actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu": 8,
                "trainer.resume_mode": "disable",
                "trainer.total_training_steps": 3,
            }
        )
    for key, value in expected.items():
        actual = OmegaConf.select(cfg, key)
        if actual != value:
            raise SystemExit(f"{key} expected {value!r}, got {actual!r}")

    submitting = mode in ("run", "smoke")
    check_bridge(submitting)
    if mode == "plan":
        print(source, end="")
        return
    if submitting:
        output, runtime_file = map(Path, sys.argv[2:])
        runtime = yaml.safe_load(runtime_file.read_text(encoding="utf-8")) or {}
        env = runtime.setdefault("env_vars", {})
        if env.get("SANDBOX_NAME_PREFIX", os.environ["SANDBOX_NAME_PREFIX"]) != os.environ["SANDBOX_NAME_PREFIX"]:
            raise SystemExit("Conflicting sandbox prefixes in the shell and Ray runtime")
        overrides = cfg.ray_kwargs.ray_init.runtime_env.env_vars
        for key, value in overrides.items():
            if key in os.environ and str(value) != os.environ[key]:
                raise SystemExit(f"Conflicting runtime value for {key}")
            env[key] = str(value)
        roots = [str(package_dir(name).parent) for name in ("verl_speco", "uni_agent", "verl")]
        env["VERL_SPECO_UPSTREAM_ROOT"] = str(package_dir("verl").parent)
        env["PYTHONPATH"] = os.pathsep.join(
            dict.fromkeys(roots + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        )
        fields = {
            "MODEL_PATH": "actor_rollout_ref.model.path",
            "DRAFTER_PATH": "actor_rollout_ref.rollout.drafter.model_path",
            "TRAIN_FILE": "data.train_files",
            "VAL_FILE": "data.val_files",
            "TASK_CONFIG": f"{task}.runner_kwargs.task_config_path",
        }
        if not Path(os.environ["OUTPUT_DIR"]).is_absolute():
            raise SystemExit("OUTPUT_DIR must be an absolute path")
        for key, field in fields.items():
            if OmegaConf.select(cfg, field) != os.environ[key]:
                raise SystemExit(f"Set {key} instead of overriding {field}")
            if not Path(os.environ[key]).is_absolute() or not Path(os.environ[key]).exists():
                raise SystemExit(f"Set {key} to an existing absolute path on all nodes")
        if not (Path(os.environ["DRAFTER_PATH"]) / "model.safetensors").is_file():
            raise SystemExit("Missing DSpark model.safetensors")
        draft = json.loads((Path(os.environ["DRAFTER_PATH"]) / "config.json").read_text(encoding="utf-8"))
        if (
            draft.get("architectures") != ["Qwen3DSparkModel"]
            or draft.get("block_size") != 7
            or draft.get("training_block_size") != 16
        ):
            raise SystemExit("Expected Qwen3DSparkModel with block_size=7 and training_block_size=16")
        output.write_text(yaml.safe_dump(runtime), encoding="utf-8")
    print(f"PASS: {cfg.trainer.total_training_steps} steps, TP4/CP2, rollout windows, Ray prefetch, DSpark")


if __name__ == "__main__":
    main()
' "$@"
}

validate_recipe revision "$speco_commit"

if [[ $mode == check || $mode == plan ]]; then
    export SANDBOX_NAME_PREFIX=${SANDBOX_NAME_PREFIX:-cc-speco}
else
    : "${SANDBOX_NAME_PREFIX:?Set SANDBOX_NAME_PREFIX for your sandbox deployment}"
    export SANDBOX_NAME_PREFIX
fi
if [[ ! $SANDBOX_NAME_PREFIX =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Use letters, numbers, underscores or hyphens for SANDBOX_NAME_PREFIX" >&2
    exit 2
fi
# Both nodes use the same path on their own filesystems. Never reuse counters.
run_id=$("$python_bin" -c 'import uuid; print(uuid.uuid4().hex)')
export SPECO_ONLINE_ROLLOUT_HIDDEN_DIR="/tmp/speco-$run_id/windows"
export SPECO_VLLM_ACCEPTANCE_SHM_DIR="/dev/shm/speco-$run_id"
export SPECO_ONLINE_ROLLOUT_HIDDEN_INTERVAL=1
export SPECO_ONLINE_ROLLOUT_HIDDEN_MAX_SESSIONS=10
export SPECO_ONLINE_ROLLOUT_HIDDEN_ROWS=2144
export VLLM_USE_V1=1 VLLM_USE_V2_MODEL_RUNNER=1

train=(
    "$python_bin" -m verl_speco.main --config-name=speco_v1_trainer
    model_engine=megatron
    trainer.use_v1=true
    trainer.v1.trainer_mode=colocate_async
    trainer.v1.pre_fit_rollout_warmup=false
    ++trainer.v1.colocate_async.parameter_sync_step=1
    ++trainer.v1.colocate_async.num_warmup_batches=1
    transfer_queue.enable=true
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=4
    actor_rollout_ref.ref.megatron.context_parallel_size=2
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=1
    algorithm.adv_estimator=grpo
    algorithm.rollout_correction.bypass_mode=false
    algorithm.use_kl_in_reward=false
    "data.train_files=${TRAIN_FILE}"
    "data.val_files=${VAL_FILE}"
    data.prompt_key=prompt
    data.return_raw_chat=true
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    "actor_rollout_ref.model.path=${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=true
    actor_rollout_ref.actor.megatron.param_offload=true
    actor_rollout_ref.actor.megatron.optimizer_offload=true
    "actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${ACTOR_TP}"
    "actor_rollout_ref.actor.megatron.context_parallel_size=${ACTOR_CP}"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=false
    actor_rollout_ref.actor.use_kl_loss=false
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.nnodes=2
    actor_rollout_ref.rollout.n_gpus_per_node=16
    actor_rollout_ref.rollout.calculate_log_probs=true
    ++actor_rollout_ref.rollout.enable_prefix_caching=true
    actor_rollout_ref.rollout.free_cache_engine=true
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4
    actor_rollout_ref.rollout.max_num_seqs=96
    actor_rollout_ref.rollout.agent.num_workers=32
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_cache_mode=align
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=true
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=true
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"'
    ++actor_rollout_ref.actor.megatron.override_transformer_config.use_ascend_gdn=true
    actor_rollout_ref.rollout.mode=async
    "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}"
    "actor_rollout_ref.rollout.prompt_length=${MAX_PROMPT_LENGTH}"
    "actor_rollout_ref.rollout.response_length=${MAX_RESPONSE_LENGTH}"
    "actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}"
    "actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_MODEL_LEN}"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false
    actor_rollout_ref.rollout.multi_turn.enable=true
    ++actor_rollout_ref.rollout.multi_turn.format=qwen3_coder
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter
    "++actor_rollout_ref.rollout.custom.agent_framework.gateway_count=${GATEWAY_COUNT:-8}"
    "++actor_rollout_ref.rollout.custom.agent_framework.log_dir=${OUTPUT_DIR}/agent-logs"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection=longest
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.session_timeout_seconds=8900
    ++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode=false
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions=${CONCURRENCY:-64}"
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path=${TASK_CONFIG}"
    "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name=${SERVED_MODEL_NAME}"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.report_reward=true
    reward.reward_manager.name=dapo
    reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner
    reward.custom_reward_function.name=score_from_runner_result
    actor_rollout_ref.rollout.drafter.enable=true
    actor_rollout_ref.rollout.drafter.enable_drafter_training=true
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK
    "actor_rollout_ref.rollout.drafter.model_path=${DRAFTER_PATH}"
    actor_rollout_ref.rollout.drafter.rollout.spec_steps=1
    actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens=7
    actor_rollout_ref.rollout.drafter.vllm.acceptance_sidecar_enabled=false
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_old_logprob=false
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_vllm=false
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_sgl=false
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_rollout=true
    actor_rollout_ref.rollout.drafter.training.rollout_hidden_node_local=true
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_tokens_per_sample=2144
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_min_rows=16
    actor_rollout_ref.rollout.drafter.training.hidden_state_max_tokens_per_sample=null
    actor_rollout_ref.rollout.drafter.training.packing.enable=false
    actor_rollout_ref.rollout.drafter.training.dspark_block_size=16
    actor_rollout_ref.rollout.drafter.training.dspark_max_window=2145
    actor_rollout_ref.rollout.drafter.training.dspark_num_target_layers=5
    actor_rollout_ref.rollout.drafter.training.dspark_num_hidden_layers=5
    actor_rollout_ref.rollout.drafter.training.dspark_intermediate_size=17408
    actor_rollout_ref.rollout.drafter.training.dspark_sliding_window=null
    actor_rollout_ref.rollout.drafter.training.dspark_mask_token_id=248070
    actor_rollout_ref.rollout.drafter.training.dspark_markov_rank=256
    actor_rollout_ref.rollout.drafter.training.dspark_markov_head_type=vanilla
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_head_with_markov=true
    actor_rollout_ref.rollout.drafter.training.dspark_num_anchors=4
    actor_rollout_ref.rollout.drafter.training.dspark_loss_mode=full_vocab
    actor_rollout_ref.rollout.drafter.training.dspark_ce_loss_alpha=0.1
    actor_rollout_ref.rollout.drafter.training.dspark_l1_loss_alpha=0.9
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_loss_alpha=0.0
    actor_rollout_ref.rollout.drafter.training.dspark_distribution_loss_impl=eager
    actor_rollout_ref.rollout.drafter.training.dspark_l1_chunk_size=8
    actor_rollout_ref.rollout.drafter.training.lr=5e-5
    actor_rollout_ref.rollout.drafter.training.step=1
    actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=8
    actor_rollout_ref.rollout.drafter.training.data_buffer_max_size=128
    actor_rollout_ref.rollout.drafter.training.feature_store.shuffle=true
    actor_rollout_ref.rollout.drafter.training.dspark_collect_samples_per_step=80
    actor_rollout_ref.rollout.drafter.training.max_collect_samples_per_step_per_replica=20
    actor_rollout_ref.rollout.drafter.training.max_collect_tokens_per_step_per_replica=51220
    actor_rollout_ref.rollout.drafter.training.fsdp_shard_size=4
    actor_rollout_ref.rollout.drafter.training.park_hccl_after_drafter_training=true
    actor_rollout_ref.rollout.drafter.training.npu_publish_numpy_transport=true
    actor_rollout_ref.rollout.drafter.training.draft_update_shm_ack_timeout_s=180
    actor_rollout_ref.rollout.drafter.training.draft_update_weights_bucket_megabytes=256
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_before=false
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_after=true
    actor_rollout_ref.rollout.drafter.training.publish_async=false
    actor_rollout_ref.rollout.drafter.training.target_lm_head_row_restricted_sync=false
    actor_rollout_ref.rollout.drafter.training.save_full_drafter_checkpoint=false
    actor_rollout_ref.rollout.drafter.training.strategy=fsdp2
    actor_rollout_ref.rollout.drafter.training.is_offload_param=true
    actor_rollout_ref.rollout.drafter.training.is_offload_optimizer=true
    actor_rollout_ref.rollout.drafter.training.use_data_buffer=true
    actor_rollout_ref.rollout.drafter.training.collect_interval_steps=1
    actor_rollout_ref.rollout.drafter.training.training_interval_steps=2
    actor_rollout_ref.rollout.drafter.training.require_full_batch=true
    actor_rollout_ref.rollout.drafter.training.sample_last_n_steps=1
    actor_rollout_ref.rollout.drafter.training.publish_interval_steps=0
    actor_rollout_ref.rollout.drafter.training.publish_dtype=bf16
    trainer.device=npu
    "trainer.nnodes=${NNODES}"
    "trainer.n_gpus_per_node=${NDEVICES_PER_NODE}"
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-100}"
    trainer.val_before_train=false
    "trainer.test_freq=${TEST_FREQ:--1}"
    "trainer.save_freq=${SAVE_FREQ:--1}"
    'trainer.logger=[console]'
    "trainer.default_local_dir=${OUTPUT_DIR}/checkpoints"
    ++ray_kwargs.ray_init.address=auto
)

for key in SANDBOX_NAME_PREFIX SPECO_ONLINE_ROLLOUT_HIDDEN_DIR SPECO_VLLM_ACCEPTANCE_SHM_DIR \
    SPECO_ONLINE_ROLLOUT_HIDDEN_INTERVAL SPECO_ONLINE_ROLLOUT_HIDDEN_MAX_SESSIONS \
    SPECO_ONLINE_ROLLOUT_HIDDEN_ROWS VLLM_USE_V1 VLLM_USE_V2_MODEL_RUNNER; do
    train+=("++ray_kwargs.ray_init.runtime_env.env_vars.$key='${!key}'")
done

if [[ $mode == check || $mode == smoke ]]; then
    train+=(data.shuffle=false trainer.resume_mode=disable)
fi

if [[ $mode == check || $mode == plan ]]; then
    "${train[@]}" "$@" --cfg job --resolve | validate_recipe "$mode"
    exit 0
fi

: "${RUNTIME_ENV:?Set RUNTIME_ENV to the Ray runtime environment YAML}"
umask 077
runtime=$(mktemp --suffix=.yaml)
trap 'rm -f -- "$runtime"' EXIT
"${train[@]}" "$@" --cfg job --resolve | validate_recipe "$mode" "$runtime" "$RUNTIME_ENV"
ray job submit --runtime-env "$runtime" -- \
    env RAY_OVERRIDE_JOB_RUNTIME_ENV=1 PYTHONUNBUFFERED=1 "${train[@]}" "$@"
