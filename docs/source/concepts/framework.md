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
- **Two-stage cancellation**: When an episode times out or is cancelled, the Framework first cancels the runner gracefully so the `Task` can stop and tear down its `Sandbox`, and force-cancels unresponsive tasks after cleanup bounds expire so concurrency slots are reclaimed.
- **Sibling isolation**: A crashed or timed-out episode aborts only its own Gateway session without discarding sibling rollouts in the same GRPO prompt group.
- **Repetition guard**: Optional generation-span n-gram detection (`repetition_detect`, disabled by default) zeroes rewards session-wide when configured and annotates retained trajectories with masks, tags, and provenance; see [Repetition Guard](#repetition-guard).

## Repetition Guard

`actor_rollout_ref.rollout.custom.agent_framework.repetition_detect` is disabled by default. When enabled, the Framework scans each model generation span (`Trajectory.generation_spans`) of every finalized trajectory in a session for a repeated n-gram (`ngram_size=300`, `window_size=8300`, `min_content_length=16384`, `min_repeat=15`). Zero-width rollback tombstones are not scanned.

- **Session-wide verdict**: detection runs on all finalized trajectories before `trajectory_selection`, and again on the retained trajectories after postprocessing. The session hit verdict is `pre_selection_hit_any_finalized or any(retained postprocessed hits)`: a repetitive shorter chain dropped by `longest` still marks the session as hit, and a postprocessor may remove an existing hit or introduce a new one. Each retained trajectory records its own evidence in `extra_fields` (`repetition_hit`, `repetition_hit_segments`) and is projected onto response-token offsets as the `repetition_mask` field plus the `repetition_alignment`, `repetition_segment_count`, `repetition_hit`, and `repetition_zeroed_reward` TransferQueue tags.
- **Reward override**: with `zero_reward: true`, any session hit forces every retained trajectory's `reward_score` to `0.0`, including clean siblings that did not hit themselves (their `repetition_hit` stays `false` and their mask stays zero). The original reward is preserved in `extra_fields.repetition_original_reward` and `extra_fields.repetition_zeroed_reward` is `true`. `zero_reward: true` requires streaming reward worker handles (`reward_loop_worker_handles`) so the Framework owns scoring and writes the zeroed `rm_scores`; without streaming handles, colocated VERL scoring replaces `rm_scores` and would bypass the override, so Framework construction raises `ValueError`. With `zero_reward: false` (or omitted), masks and tags are still emitted while rewards are kept, and streaming handles are not required. With the guard disabled, no repetition field or tag is written.
- **Artifacts and provenance**: when the guard is enabled, trajectory dumps include `generation_spans` in `trajectory.json` and `traj{i}_generation_spans` in `trajectory.npz` for both kept and dropped trajectories; disabled runs omit both fields. `Trajectory.generation_spans` is still tracked in memory regardless. When the guard is enabled, any postprocessor that changes `response_ids` must remap or trim `generation_spans` (or explicitly clear them with `generation_spans=[]`); the Framework validates every returned trajectory (`0 <= start <= end <= len(response_ids)`, integer pairs) and rejects stale provenance with `ValueError`. With the guard disabled, spans are ignored and postprocessors keep the historical contract, so legacy transforms that rewrite `response_ids` without touching `generation_spans` continue to work.

## Trajectory Finalization & Packaging

When an episode finishes, the Framework executes a deterministic finalization pipeline:

1. **Gateway finalization**: Closes active chains (or tree tips) and emits exact token-level `Trajectory` records with aligned `response_mask`, rollout log probabilities, MoE routing metadata, and optional sampler top-k heads.
2. **Trajectory selection**: Applies `agent_runners.<name>.trajectory_selection` (`all`, `longest`, or a `custom_select_function`). Discarded chains can be inspected alongside kept artifacts when `log_dir` is set.
3. **Postprocessing**: Optionally invokes `trajectory_postprocessor_fqn` with a deep copy of `TaskResult` for filtering, cropping, or custom trajectory transforms. When the repetition guard is enabled, transformations that change `response_ids` must preserve valid `generation_spans` provenance; see [Postprocessing](gateway-and-trajectories.md#postprocessing).
4. **Reward resolution & broadcast**: Resolves scores from in-task verifiers or asynchronous reward workers, broadcasting the episode outcome reward across chains split from the same session so group baselines remain unbiased.
5. **Unfinished masking & TransferQueue streaming**: Optionally zeroes loss masks on unfinished episodes (`mask_unfinished_episode: true`), computes position IDs and multimodal inputs, and streams training-ready records into the backend's experience buffer.

See [Gateway and Trajectories](gateway-and-trajectories.md#trajectory-selection) for the exact configuration syntax of trajectory selectors and postprocessors.

## Runtime Observability

Every episode receives an immutable session trace identity and integrates with [RL-Insight](rl-insight-integration.md) and structured [Logging](logging.md). The Framework emits hierarchical trace spans across session lifecycle, Task Runner execution, per-turn Gateway generations, and router telemetry—capturing turn-level token counts, tool calls, latency breakdowns, rewards, and failure categories for live monitoring and post-mortem debugging.
