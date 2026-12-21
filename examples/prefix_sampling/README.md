# Prefix sampling for Uni-Agent

Choose an existing Uni-Agent **V1 PPO** training script and append one Hydra override. Keep the recipe's model, data, task YAML, sandbox and cluster settings. From the repository root, for example,

```bash
bash examples/quickstart/training/train_qwen3p5_dense.sh \
  ++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=true
```

The same flag works with `train_qwen3_moe.sh` and the Uni-Agent harness recipes. Use the recipe's normal mode selection. Examples below are separate jobs.

```bash
ps_flag=++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=true

# Use the model recipe's colocated async default.
bash examples/quickstart/training/train_qwen3_moe.sh "$ps_flag"

# Select sync via Hydra.
bash examples/quickstart/training/train_qwen3p5_dense.sh trainer.v1.trainer_mode=sync "$ps_flag"

# Use a recipe that already provisions separate trainer and rollout pools.
TRAINER_MODE=separate_async bash examples/mini_swe_agent/run_train.sh "$ps_flag"
```

The Qwen GPU quickstarts default to the locked uv environment. On a preconfigured ROCm cluster, set `TRAIN_PYTHON` to the same absolute Python path on every node to bypass uv for the Ray driver and workers. Install the pinned verl, Uni-Agent, backend and task dependencies there first. When using uv, `UV_TASK_EXTRA` selects the task extra. Existing example data, device and parallelism defaults still belong to each recipe. Check them before submitting.

## Three-turn replay smoke test

Run from this checkout on an existing Ray cluster. Keep the normal model, node settings and ROCm interpreter. No external dataset, task YAML, sandbox or provider key is needed. Use a runtime environment accessible to Ray.

```bash
HARNESS=toy TOY_K=2 TRAINER_MODE=sync \
  bash examples/quickstart/training/train_qwen3p8_27b.sh \
  ++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=true
```

The usual prefix flag is required for replay. For the matched control replace it with `++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=true`. Both async trainer modes use the same toy settings.

- The launcher uses the bundled [16-row JSONL](toy.jsonl) for both splits, ignoring `TRAIN_FILE`, `TEST_FILE`, `TASK_CONFIG` and `SANDBOX`. It runs one training step, with no warmup, validation, checkpoint loading or saving. Leave the batch and step settings unchanged for this check.
- Each episode sends three chat requests through the real Gateway. The runner simulates a terminal with two deterministic observations. The first `TOY_K` rollout slots in every group receive 1, all others receive 0 regardless of their answer. Set `TOY_K` to 1, 2, 6 or 7 out of 8. The first two values select a successful trace and the last two a failed trace. This synthetic reward checks execution only. Do not use it for model evaluation or resume training from this run.
- With valid generations the first eight groups enqueue one prefix each. The next eight groups replay the first assistant response and generate turns two and three. Inspect the **framework worker** logs for `prefix_sampling replay bucket=2 turns=1 k=2` (default) and the following submission counters:

```text
fresh_groups=8 rerollout_groups=8 requested_sessions=128 filtered_groups=0 training_rows=128
```

The matched control should show 16 fresh and zero replay groups. Both make 384 chat requests. The replay run needs 320 fresh model calls, versus 384 in the control. Confirm the trainer completes the update. A different count, failed request or truncated response means the check did not pass. This test does not exercise real sandbox state restoration or tool execution.

## Qwen3.8-27B on 32 GPUs

The [standalone 27B launch script](../quickstart/training/train_qwen3p8_27b.sh) submits directly to Ray. The [model config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) specifies the Qwen3.5 architecture. Its [chat template](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/chat_template.jinja) uses XML tool calls compatible with the existing `qwen3_coder` parser.

Edit the defaults at the top of the script or export the corresponding variables. Use paths accessible to all Ray nodes. On MI355X, point `TRAIN_PYTHON` at the preinstalled ROCm environment on every node. Without it the script uses the locked CUDA environment.

| Setting | Effect |
| --- | --- |
| `DATA_DIR`, `RUNTIME_DIR`, `MODEL_PATH` | Shared data root, output root and checkpoint. The default model is `$DATA_DIR/models/Qwen3.8-27B`. |
| `TRAIN_FILE`, `TEST_FILE` | Training and validation parquet paths. Each row needs a task name matching an entry in the selected YAML. |
| `HARNESS` | Selects a complete task YAML. Bundled defaults are `react` with veFaaS, `claude_code` with Modal, and `mini_swe_agent` with OpenYuanrong. |
| `TASK_CONFIG` | Optional custom YAML. Takes precedence over the harness presets. Use this for other tasks or providers with specific mounts, tunnels or image mappings. |
| `SANDBOX` | `auto` keeps the YAML and sample settings. Explicit values like `e2b` or `docker` replace the provider for training and validation, keeping the image and other settings. Claude Code with `openyuanrong` selects its dedicated YAML. The bundled Mini-SWE-Agent recipe requires OpenYuanrong. |
| `RUNTIME_ENV` | Private Ray runtime YAML for provider credentials and environment settings. Install the relevant SDK on each ROCm node. For custom YAML with locked uv, set `UV_SANDBOX_EXTRA` if needed. |

Example for ReAct and E2B with prepared datasets and a private Ray runtime file:

```bash
export TRAIN_PYTHON=/path/to/rocm/env/bin/python
export DATA_DIR=/mnt/shared
export TRAIN_FILE=/mnt/shared/data/train.parquet
export TEST_FILE=/mnt/shared/data/val.parquet
export HARNESS=react SANDBOX=e2b
export RUNTIME_ENV=/path/to/private/runtime_env_e2b.yaml
export TRAINER_MODE=colocate_async
export TOTAL_TRAINING_STEPS=3
recipe=examples/quickstart/training/train_qwen3p8_27b.sh

EXP_NAME=q38_prefix_smoke bash "$recipe" \
  ++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=true
```

After that job finishes, run the matched baseline with a different output directory.

```bash
EXP_NAME=q38_baseline_smoke bash "$recipe" \
  ++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=true
```

- Select `TRAINER_MODE` **before submission** so the script allocates the right pools. Both `sync` and `colocate_async` share 4 × 8 GPUs. In `separate_async`, `NNODES=2` and `ROLLOUT_NNODES=2` reserve 16 GPUs for each pool.
- Initial settings use Megatron TP 2, PP 1, CP 1, rollout TP 8, padded microbatches of one, 8,192 prompt tokens and 24,576 response tokens. MTP and sequence parallelism default to off. These are configuration-tested starting values. Check actual memory use, tool parsing and generation on your ROCm stack.
- The 27B recipe defaults to `NUM_WARMUP_BATCHES=0` to avoid a prefetch surplus. This reduces overlap. Raising it leaves the existing async end-of-run behavior unchanged. Compare submitted and completed sessions separately.

## Experiment controls

- Omit the flag or set it to `false` for the regular recipe. For a matched baseline, **replace** the flag with `++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=true`. This uses identical filtering and budget accounting with no replay.
- `uni_agent.train` configures the framework and sampler before entering verl PPO. Sync uses `BudgetSyncBuffer`. Both async modes use `BudgetAsyncBuffer` with the wait strategy. Keep `train_batch_size = parameter_sync_step × ppo_mini_batch_size` in separate async. Multi-policy training has a different entry point.
- Each submission spends `number of prompt groups × rollout.n` sessions before filtering. A replay takes the next available group slot and displaces a fresh task. Replays never produce another replay. Validation follows the original framework. No replacement sampling occurs for filtered groups. A partial write or an update with zero usable rows stops training.
- By default each submission is one wave. For earlier replay within a large submission, optionally set `++actor_rollout_ref.rollout.custom.agent_framework.rollout_dispatch_size=32`. Async workers can have several submissions in flight. Include warmup submissions and report unfinished work separately.
- Inspect `prefix_sampling submission_step=`, `start`, `replay` and `discard` logs. Check that fresh plus replay groups match the requested group count and that the baseline has zero replay groups. Compare actual decode tokens, tool time and optimizer updates separately.

## Task requirements

Use a single linear gateway session per rollout, with repeatable initial state, at least two model turns for a reusable trace, and binary rewards. There is no task-name, image or instance-ID check. Each replay re-executes tools in a fresh episode. Messages and tool schemas must match through the first fresh model request. Only the continuation contributes to loss. Changed observations, timestamps, parallel calls and unstable tool IDs can invalidate a replay. Matching messages cannot verify hidden sandbox state.

Use a constant `rollout.n >= 3`. With eight samples the sampler picks a success from groups with 1–2 successes or a failure from groups with 6–7 successes. For other group sizes it uses the minority outcome when its count is between 1 and `max(1, floor(n / 4))`. Recipes defaulting to two samples, such as DeepEyes, need a larger group (e.g. `ROLLOUT_N=4`) and compatible rewards. The queues and per-bucket controllers live in worker memory. Monitor deferred tasks and memory usage. They are lost on restart.

## CPU checks

```bash
git submodule update --init verl
python -m pytest -q tests/uni_agent/test_prefix_config_on_cpu.py tests/uni_agent/test_prefix_sampling.py tests/uni_agent/test_uv_training_examples.py
```

The config tests compose the pinned verl YAML. Rollout tests use simulated generation and storage. Run a short distributed job with the chosen harness before scaling up.
