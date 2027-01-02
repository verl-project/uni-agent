# Uni-Agent `framework_v2`

[`EpisodeExecutor`](../../uni_agent/framework_v2/executor.py) is a lightweight, trainer-agnostic runtime for executing a single agent episode. Given an [`EpisodeRequest`](../../uni_agent/framework_v2/base.py), it manages the Gateway session lifecycle, runs the configured async runner, applies trajectory selection/postprocessing/masking, and returns an [`EpisodeResult`](../../uni_agent/framework_v2/base.py) with all retained and dropped `Trajectory` chains.

Batching, `n`-sampling, filtering, and weight synchronization stay in each RL backend's native scheduler. Global session concurrency is controlled via `agent_framework.max_concurrent_sessions` on `verl` and via native `--sglang-server-concurrency` on `slime`. `uni_agent/framework_v2` coexists alongside `uni_agent/framework` (v1), so existing training recipes remain unchanged.

## Module Layout

| Module | Responsibility |
| --- | --- |
| [`base.py`](../../uni_agent/framework_v2/base.py) | Core `EpisodeRequest` and `EpisodeResult` contracts |
| [`executor.py`](../../uni_agent/framework_v2/executor.py) | Single-episode lifecycle (`create_session` → `runner` → `finalize_session` / `abort_session`), selection, postprocessing, unfinished masking |
| [`task_runner.py`](../../uni_agent/framework_v2/task_runner.py) | Built-in `run_task` runner resolving Task configs, dataset prompts, Gateway URLs, and sandbox reverse tunnels |
| [`artifacts.py`](../../uni_agent/framework_v2/artifacts.py) | Best-effort off-loop JSON + compressed NPZ export for kept and dropped trajectories |
| [`verl_adapter/`](../../uni_agent/framework_v2/verl_adapter/) | `verl` V1 `AgentLoopManager` (`VerlRolloutAdapter`), persistent `VerlRolloutWorker`, `RewardClient`, and `TQEncoder` |
| [`slime_adapter/`](../../uni_agent/framework_v2/slime_adapter/) | `slime` custom generate callback (`rollout.generate`), `SlimeRolloutAdapter`, and token-level `SlimeSGLangClient` |

## Direct Usage (`EpisodeExecutor`)

Any trainer or standalone evaluator can compose `EpisodeExecutor` directly without depending on `verl` or `slime`. Custom runners implement `async def run(*, session, agent_input) -> TaskResult | None`.

```python
from uni_agent.framework_v2 import EpisodeExecutor, EpisodeRequest
from uni_agent.framework_v2.task_runner import run_task

executor = EpisodeExecutor(
    gateway_manager=gateway_manager,
    runner=run_task,
    session_timeout_seconds=1200,
    trajectory_selection="longest",
)

result = await executor.run_episode(
    EpisodeRequest(
        agent_input={"raw_prompt": messages, "task": task_config},
        sampling_params={"temperature": 0.7, "logprobs": True},
    )
)
trajectories = result.trajectories
```

You can also instantiate it from a flat `agent_framework` mapping via `EpisodeExecutor.from_config(config=settings, gateway_manager=gateway)`.

Key runtime semantics:
- `session_timeout_seconds` bounds runner execution only.
- Any runner error, timeout, cancellation, or finalization error aborts the Gateway session and preserves the original exception.
- `trajectory_selection` supports `"all"`, `"longest"`, or a custom selector callable (`from_config` also resolves `{custom_select_function: {path, name}}`).
- `mask_unfinished_episode` zeroes `response_mask` uniformly inside `EpisodeExecutor` when `task_result.finished is False`.
- Disk artifacts (`task.log`, `trajectory.{json,npz}`, `dropped_trajectory.{json,npz}`) are opt-in via `log_dir` (`VerlRolloutWorker` and the inference CLIs also fall back to `UNI_AGENT_LOG_DIR` when `log_dir` is unset).

## `verl` V1 Integration

### Training

[`train_qwen3p5_dense_v2.sh`](train_qwen3p5_dense_v2.sh) runs a Qwen3.5-4B ReAct GRPO step on 8 GPUs using `verl` V1 (`colocate_async` + TransferQueue), Megatron, and vLLM. First start Ray following the [GPU environment guide](../../docs/source/quickstart/uv.md#gpu-training-examples) and copy [`runtime_env_uv.yaml`](../quickstart/training/runtime_env_uv.yaml) outside the repo with your sandbox credentials.

```bash
DATA_DIR=/path/to/data \
RUNTIME_DIR=/path/to/output \
RUNTIME_ENV="$HOME/runtime_env_uv.yaml" \
bash examples/framework_v2/train_qwen3p5_dense_v2.sh
```

To migrate an existing `verl` V1 + TransferQueue recipe to `framework_v2`, replace the agent loop manager and move `agent_framework` settings to the flat top-level namespace:

```bash
++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework_v2.verl_adapter.VerlRolloutAdapter \
actor_rollout_ref.rollout.agent.num_workers=2 \
+agent_framework.gateway_count=2 \
+agent_framework.max_concurrent_sessions=128 \
+agent_framework.runner_fqn=uni_agent.framework_v2.task_runner.run_task \
reward.custom_reward_function.path=pkg://uni_agent.framework_v2.task_runner \
reward.custom_reward_function.name=score_from_runner_result
```

[`VerlRolloutAdapter`](../../uni_agent/framework_v2/verl_adapter/adapter.py) spawns one shared `GatewayManager` Ray Actor and `rollout.agent.num_workers` persistent [`VerlRolloutWorker`](../../uni_agent/framework_v2/verl_adapter/worker.py) actors, matching upstream `AgentLoopManagerTQ` / `AgentLoopWorkerTQ` semantics (non-blocking prompt sharding, per-prompt `__rollout_n__` / `__do_sample__`, `RewardClient` score broadcasting, `TQEncoder` ragged nested tensors with multimodal/M-RoPE, top-k score centering, and R3 routing). When `agent_framework.max_concurrent_sessions` is positive, `VerlRolloutAdapter` splits the concurrency budget across workers so total in-flight sessions stay within the cap (`0` or unset disables the limit).

#### Prompts With Failed Sessions

A prompt runs `n` sessions, and some of them can fail. `agent_framework.max_failed_session_ratio` (between `0` and `1`, default `0`) sets how many may fail before the whole group is dropped:

| Failed sessions / `n` | Prompt status | `verl` in the async trainer modes |
| --- | --- | --- |
| At or below the ratio | `finished` | Trains on the sessions that succeeded |
| Above the ratio, or all sessions failed | `failure` | Evicts the group and refills it with a new prompt |

- With the default, one failed session drops the group, as in upstream `AgentLoopWorkerTQ`. `uni_agent/framework` (v1) keeps a group as long as one session succeeded, which corresponds to a ratio of `1`.
- `trainer_mode=sync` and validation sample `failure` groups too, so there the ratio does not decide which groups are used. The exception is sync training with DAPO group filtering, which only looks at `finished` groups.
- A kept group has fewer than `n` sessions, so group-relative advantages such as GRPO are computed over fewer samples.

### Parallel Inference

[`parallel_infer_verl.py`](parallel_infer_verl.py) runs end-to-end parallel evaluation using `verl`'s `LLMServerManager`, `VerlRolloutAdapter`, and TransferQueue:

```bash
python examples/framework_v2/parallel_infer_verl.py \
    --data-path ~/data/swe_agent/swe_bench_verified.parquet \
    --model-path ~/models/Qwen3.5-4B \
    --task-config examples/quickstart/training/task_config_react.yaml \
    --tool-parser qwen3_coder --tp 1 --n-gpus-per-node 1 \
    --concurrency 8 --limit 4 --n 2
```

## `slime` Integration

Requires `slime >= v0.4.0` (kept as an optional external dependency rather than pinned in `pyproject.toml`; verified compatible with `Ascend/slime-ascend` `main` at upstream baseline `e3b669fd`).

### Training

Add the custom generate callback and config file to your `slime` training command (requires `fully_async_rollout`, optionally with `--partial-rollout`):

```bash
--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async \
--custom-generate-function-path uni_agent.framework_v2.slime_adapter.generate \
--custom-config-path examples/framework_v2/slime_agent_framework.yaml \
--partial-rollout
```

See [`slime_agent_framework.yaml`](slime_agent_framework.yaml) for all supported `agent_framework` keys.

- On the first call, [`rollout.py`](../../uni_agent/framework_v2/slime_adapter/rollout.py) lazily builds a shared `GatewayManager` pool and [`SlimeRolloutAdapter`](../../uni_agent/framework_v2/slime_adapter/adapter.py) on `slime`'s process-level `GenerateState` (reusing `slime`'s tokenizer and processor).
- Concurrency on `slime` is governed natively by `--sglang-server-concurrency` (scaled by the number of SGLang engines via `GenerateState.semaphore`); `slime_adapter` rejects `agent_framework.max_concurrent_sessions` when set to avoid double-gating against Slime's scheduler.
- [`SlimeSGLangClient`](../../uni_agent/framework_v2/slime_adapter/client.py) sends token-level requests to the SGLang Router `/generate` endpoint with consistent hashing, `/abort_request` on cancellation/errors, and transparent single-turn continuation when `--partial-rollout` pauses generation for weight updates (keeping sandboxes and agents alive).
- Supports single-policy text and image multimodal episodes, `--use-rollout-routing-replay` (R3), and `--use-score-centering` (with training `top_p == 1.0`; evaluation `top_p` is unrestricted). Video inputs, `--mask-offpolicy-in-partial-rollout`, `group_rm`, and dict rewards are not yet supported.

### Evaluation

[`eval_slime.sh`](eval_slime.sh) runs native `slime` eval-only mode (`train.py --debug-rollout-only --num-rollout 0 --eval-interval 1`) with `uni_agent.framework_v2.slime_adapter.generate`. Copy [`slime_agent_framework.yaml`](slime_agent_framework.yaml) and set `tool_parser_name` and `runner_kwargs.task_config_path` for your task:

```bash
SLIME_DIR=/path/to/slime \
MODEL_PATH=~/models/Qwen3.5-4B \
DATA_PATH=~/data/swe_agent/swe_bench_verified.parquet \
SLIME_AGENT_CONFIG=/path/to/slime_agent_framework.yaml \
bash examples/framework_v2/eval_slime.sh
```

Append any native Slime flags (for example `--rollout-external-engine-addrs host:port ...`, `--eval-config ...`, or `--save-debug-rollout-data ...`) as trailing arguments.
