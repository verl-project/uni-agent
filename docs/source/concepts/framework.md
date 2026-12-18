# Framework

The **Framework** layer orchestrates concurrent long-horizon episodes at scale, pairing Task Runner workflows with Gateway sessions and bridging finalized trajectories into pluggable RL backends such as `verl` and [Laminar](https://github.com/verl-project/laminar).

## Responsibilities

```text
Prompts from RL Backend
    -> AgentFrameworkRolloutAdapter / AgentFrameworkWorker
        -> Allocate Gateway session (session-scoped model URL)
        -> Dispatch Agent Runner (async coroutine or Ray task)
        -> Enforce session timeout, concurrency cap, and fault isolation
        -> Finalize Gateway session -> select & postprocess chains
        -> Attach / broadcast rewards -> mask unfinished episodes (optional)
    -> Stream aligned training records to TransferQueue
```

## Concurrent Dispatch & Mixed-Harness Routing

Framework workers schedule thousands of concurrent episodes via local asynchronous coroutines or distributed Ray tasks:

- **Per-sample runner routing**: Each dataset row can select a named runner from `agent_runners`, allowing a single training batch to mix white-box agents, black-box harnesses (e.g., Claude Code alongside mini-SWE-agent), and heterogeneous task suites.
- **Per-runner concurrency caps**: Configure `agent_runners.<name>.max_concurrent_sessions` to apply a per-runner semaphore and prevent sandbox backends or external services from being overloaded while keeping rollout replicas saturated.

## Fault Isolation & Bounded Timeouts

Long-horizon agent execution inevitably encounters external infrastructure faults such as container OOMs, transient network drops, or hung RPCs. The Framework isolates these failures at the **session boundary**:

- **Bounded session timeouts**: Configure `agent_runners.<name>.session_timeout_seconds` to cap wall-clock episode duration independently of agent-internal step limits.
- **Request-idle timeout**: Configure `agent_runners.<name>.agent_request_idle_timeout_seconds` to fail a Ray-dispatched episode when the external agent stops sending model requests after a tool call. An in-flight Gateway request is never counted as idle, and a runner or external harness can report `agent_finished` on the session's `activity_url` so a long grading phase is exempt (the standard `run_task` does not post it automatically). Idle detection is supported for linear Gateway sessions behind the standard `GatewayManager`; tree-trajectory sessions and multi-policy managers do not publish live activity state and fall back to the wall timeout. After history compaction, an orphaned tool-call chain still counts as awaiting, so a final assistant turn followed by long grading should report `agent_finished` or keep the last assistant turn free of tool calls. The wall timeout remains the final backstop.
- **Per-dataset wall timeouts**: `agent_runners.<name>.trajectory_timeout_by_dataset` maps `dataset_type` (read from `extra_info` or `tools_kwargs`) to a wall timeout override, allowing a mixed validation batch to give longer tasks a larger budget.
- **Two-stage cancellation**: When an episode times out or is cancelled, the Framework first cancels the runner gracefully so the `Task` can stop and tear down its `Sandbox`, and force-cancels unresponsive tasks after cleanup bounds expire so concurrency slots are reclaimed.
- **Sibling isolation**: A crashed or timed-out episode aborts only its own Gateway session without discarding sibling rollouts in the same GRPO prompt group.
- **Repetition guard**: `actor_rollout_ref.rollout.custom.agent_framework.repetition_detect` (disabled by default) scans each model generation span for a repeated n-gram (`ngram_size=300`, `window_size=8300`, `min_content_length=16384`, `min_repeat=15`). Detected spans are projected into a `repetition_mask` field and `repetition_*` TransferQueue tags; with `zero_reward: true`, any hit in a session forces every trajectory's reward to 0 while preserving the original value under `extra_fields.repetition_original_reward`. With the guard disabled, no repetition field or tag is written.

## Trajectory Finalization & Packaging

When an episode finishes, the Framework executes a deterministic finalization pipeline:

1. **Gateway finalization**: Closes active chains (or tree tips) and emits exact token-level `Trajectory` records with aligned `response_mask`, rollout log probabilities, MoE routing metadata, and optional sampler top-k heads.
2. **Trajectory selection**: Applies `agent_runners.<name>.trajectory_selection` (`all`, `longest`, or a `custom_select_function`). Discarded chains can be inspected alongside kept artifacts when `log_dir` is set.
3. **Postprocessing**: Optionally invokes `trajectory_postprocessor_fqn` with a deep copy of `TaskResult` for filtering, cropping, or custom trajectory transforms.
4. **Reward resolution & broadcast**: Resolves scores from in-task verifiers or asynchronous reward workers, broadcasting the episode outcome reward across chains split from the same session so group baselines remain unbiased.
5. **Unfinished masking & TransferQueue streaming**: Optionally zeroes loss masks on unfinished episodes (`mask_unfinished_episode: true`), computes position IDs and multimodal inputs, and streams training-ready records into the backend's experience buffer.

See [Gateway and Trajectories](gateway-and-trajectories.md#trajectory-selection) for the exact configuration syntax of trajectory selectors and postprocessors.

## Runtime Observability

Every episode receives an immutable session trace identity and integrates with [RL-Insight](rl-insight-integration.md) and structured [Logging](logging.md). The Framework emits hierarchical trace spans across session lifecycle, Task Runner execution, per-turn Gateway generations, and router telemetry—capturing turn-level token counts, tool calls, latency breakdowns, rewards, and failure categories for live monitoring and post-mortem debugging.
