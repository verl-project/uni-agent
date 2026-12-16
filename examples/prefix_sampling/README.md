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
python -m pytest -q tests/uni_agent/test_prefix_config_on_cpu.py tests/uni_agent/test_prefix_sampling.py
```

The config tests compose the pinned verl YAML. Rollout tests use simulated generation and storage. Run a short distributed job with the chosen harness before scaling up.
