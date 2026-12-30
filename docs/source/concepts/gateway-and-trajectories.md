# Gateway and Trajectories

The Uni-Agent Gateway connects Agent runtimes to a verl-managed rollout engine. It exposes familiar model APIs to Agents while preserving the token IDs, masks, log probabilities, and rewards required by training.

The Gateway is not an inference engine. vLLM or SGLang generates tokens; the Gateway owns session routing, protocol conversion, and trajectory materialization.

## Two Inference Paths

External API inference bypasses the Gateway:

```text
Task -> Agent -> external model API
```

It is useful for evaluation, but it does not produce Gateway token-level training trajectories.

verl-managed inference and training use the full path:

```text
verl LLMServerManager
    -> AgentFrameworkRolloutAdapter
    -> Uni-Agent Gateway session
    -> Agent Runner
    -> Task / Agent / Sandbox
    -> TransferQueue
```

Use this path when inference must match training or when trajectories are needed as training data.

## Session Lifecycle

For each rollout session, the Agent Framework:

1. Chooses a Gateway actor and creates a session.
2. Receives a session-scoped model `base_url`.
3. Launches the configured Agent Runner, such as `run_task`.
4. The runner injects the session endpoint into `agent.model`.
5. The Agent sends OpenAI Chat Completions, Responses, or Anthropic Messages requests to the session URL.
6. The Gateway forwards tokenized requests to the verl rollout engine.
7. The managed Agent Runner returns a `TaskResult`, or `None` when it provides no episode annotations.
8. The Framework finalizes the session, attaches reward/status/metrics, and writes trajectories to TransferQueue.

The model-facing endpoints are:

```text
POST /sessions/{session_id}/v1/chat/completions
POST /sessions/{session_id}/v1/responses
POST /sessions/{session_id}/v1/messages
```

Sessions are held in Gateway memory until they are finalized or aborted.

## Gateway Network Address

If external agents reach a Gateway through a different address than its Ray
node IP, set `UNI_AGENT_GATEWAY_BIND_ADDRESS` to that node's reachable, bare
IPv4 or IPv6 address before `ray start`. Set each node's value separately.

```bash
export UNI_AGENT_GATEWAY_BIND_ADDRESS="2001:db8:1::10"
```

The Gateway uses this address for HTTP listening and session URLs. If the
variable is unset or empty, it uses the Ray node IP.

## Agent Identity

Gateway can preserve the identity of agents sharing one rollout session. Claude
Code requests are recognized by `x-claude-code-session-id`,
`x-claude-code-agent-id`, and `x-claude-code-parent-agent-id`. Header availability
depends on the Claude Code version; enabling subagents alone does not guarantee
these headers. No launcher change or hook is required when the client sends them.

The Chat Completions, Responses, and Anthropic Messages routes lower these
headers into an optional `AgentContext`:

```python
{
    "provider": "claude_code",
    "session_id": "claude-session",  # Harness session, not the Gateway rollout ID.
    "agent_id": "child-a",          # None for a main-agent request.
    "parent_agent_id": "parent-a",  # None when no explicit parent was supplied.
}
```

An absent parent stays unknown: Gateway does not infer a direct parent from the
root session. Identity values are opaque, limited to 512 characters, and must
not contain control characters. Child identity requires a nonempty harness
session ID; a parent requires a distinct child ID. Invalid headers return HTTP
400. Other headers, including credentials and backend routing headers, are not
copied into the context. A JSON body field named `agent_context` is not used.

Gateway scopes chain matching, rollback candidates, and exact in-flight request
coalescing to the complete context. Identical requests from different agents
therefore generate independently. Requests with matching identity retain the
existing chain and coalescing rules; one agent can still produce multiple
chains. Clients should supply consistent identity on every turn. Requests with
no identity keep the existing behavior and do not attach to identified chains.
Finalized trajectories carry the context in `trajectory.extra_fields["agent_context"]`.

A backend explicitly opts into receiving the context:

```python
class MyBackend:
    supports_agent_context = True

    async def generate(self, request_id, *, agent_context=None, **generation_kwargs):
        # request_id is still the outer Gateway session ID.
        # Combine it with agent_context for backend-specific routing if needed.
        ...
```

Only backends with `supports_agent_context is True` receive the additional
keyword, and only on requests that have context. Existing backends need no
signature change. The backend receives its own copy; context does not enter
model messages, tokenization, or sampling parameters. Python callers may also
set `InternalGenerationRequest.agent_context` directly for other harnesses.
Backend session naming and resource release remain the backend integration's
responsibility; this interface does not add agent lifecycle hooks.

## Responses Capability Boundaries

Responses streaming uses the same completed-outcome flow as Chat Completions:
the handler waits for generation to finish, then emits the SSE item and content
events followed by a terminal response. Generation errors use the HTTP error
path before stream headers are sent. The SSE response is a serialization of the
completed outcome; it does not deliver tokens as the model generates them.

The Responses adapter validates requests before starting generation, including
streaming requests. Unsupported capabilities return HTTP 400.

- `parallel_tool_calls` may be omitted or `true`. `false` is rejected because
  the current backend cannot enforce a single tool call per response.
- `tool_choice` supports the strings `auto` and `none`, normalized to lowercase.
  `none` removes tools from the model request. Other strings and all object
  forms are rejected; required or named tool selection is not enforced.
- The wire field is `max_output_tokens`. The adapter maps it to the internal
  `max_tokens` sampling key, subject to the Gateway sampling allowlist. A
  request containing the Chat Completions field `max_tokens` is rejected,
  including when both fields are supplied. Omission or `null` leaves the
  configured output budget unchanged.
- Message items require a `system`, `developer`, `user`, or `assistant` role.
  The adapter maps `developer` to the backend's `system` role. Unknown, missing,
  or non-string roles are rejected. Tool results use `function_call_output` or
  `custom_tool_call_output` items with a `call_id`, rather than a `tool` message.


- Function/custom tool outputs preserve strings and arrays of `input_text` and
  `input_image` blocks. Supported image URLs or inline data use the same content
  normalization as user images; unsupported sources, files and content types
  return HTTP 400 rather than becoming JSON text.
- Image-enabled models can receive additional images in later tool or user
  messages. The shared session retains the complete image history for continuous
  token merging. Models without a multimodal processor reject image content with
  HTTP 400. Adding videos after generation has begun remains unsupported.


- Remote `compaction` / `compaction_summary` items contain opaque state that this
  Gateway cannot interpret and return HTTP 400. Notification-only
  `context_compaction` items are skipped; ordinary user-text compaction summaries
  remain supported. Images encountered in text-only fields return HTTP 400
  instead of an image-omitted placeholder.

See the [Responses API reference](https://developers.openai.com/api/reference/python/resources/responses/methods/create)
and [message-to-item migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
for the public wire format. These Gateway capability limits are narrower than
the full OpenAI API.

## Token-Level Trajectories

Reasoning models that emit `<think>...</think>` are split at decode time when
the template leaves the tags to the model or owns only the opening tag in its
generation prompt. The text before the closing tag becomes
`assistant_msg.reasoning_content`; the remainder becomes the visible
`content`, so it does not leak into the client-visible reply or the next
assistant history turn. Completions without thinking markup keep the historical
decode path for visible content, including special-token removal and trailing
whitespace. Tagged completions keep the think markers long enough to split, then
drop the tokenizer's other special-token spellings from both visible content and
reasoning while preserving surrounding whitespace. Tool-call decoding strips
trailing tokenizer EOS text from the parser-reported `content`; when an EOS
suffix is removed, whitespace immediately before the final EOS is preserved,
while trailing whitespace after the final EOS and separator whitespace between
repeated EOS spellings are dropped.
Adapters that expose reasoning (OpenAI `reasoning_content` and Anthropic
`thinking` blocks) serialize this field; Anthropic clients can replay
`thinking` blocks in history and the adapter maps them back to
`reasoning_content`. Prefix comparison ignores `reasoning_content`, so OpenAI
Chat clients that replay only `content` and `tool_calls` continue the existing
chain instead of triggering a last-assistant rollback. When a replay omits
reasoning for retained assistant turns, the linear session backfills their
stored `reasoning_content` into the committed history without overriding
explicit incoming values; the tree session keeps each node's decoded evidence
in place. Explicit reasoning conflicts reject exact chain reuse and also
reject a last-assistant rollback whose retained prefix conflicts; a conflict
on the replaced last turn alone does not block rollback. If a template-opened
think block never closes, its text stays visible (fail open) and decode
attaches internal trace-only metadata (`_reasoning_unclosed=True`) so observers
can still report it as reasoning. When a closed completion's visible content
still contains literal `<think>`/`</think>` text, decode records
`_reasoning_unclosed=False` so observers trust the codec's split instead of
re-splitting visible content. Both marker values are excluded from prefix
hashing, stored history, and wire serialization.

A finalized trajectory contains:

- `prompt_ids`: encoded initial prompt.
- `response_ids`: generated tokens plus inter-turn continuation tokens.
- `response_mask`: `1` for model-generated tokens and `0` for Tool results or other continuation context.
- Optional rollout log probabilities and sampler top-k heads (`response_topk_ids`, `response_topk_log_probs`, and optional `response_support_complete`) when `actor_rollout_ref.rollout.topk_log_probs > 0` is configured for score centering.
- Session and materialization metadata. The Agent Framework attaches reward
  annotations only after the managed Runner returns.

Before writing to TransferQueue, the Agent Framework derives the full training record, including `input_ids`, attention masks, position IDs, loss masks, sparse `rm_scores`, and full-sequence `rollout_topk_ids` / `rollout_topk_log_probs` (plus `rollout_support_complete` when provided by the rollout backend).

The Gateway uses a `MessageCodec` to:

- Apply the model chat template.
- Incrementally encode Tool observations between turns.
- Decode model tokens into text and Tool calls.
- Handle OpenAI and Anthropic wire formats.
- Extract multimodal inputs when a processor is configured.

The configured Tool parser must match the model's chat template.

Both hooks sit around the same pipeline. The order is:

```text
Gateway finalization
    -> Runner trajectory_selection (all, longest, or a custom function)
    -> trajectory postprocessor
    -> reward scoring
    -> trajectory logs and TransferQueue
```

### Trajectory selection

A session can split into several trajectories (compaction, subagent switches,
title generation, branch rollback). `agent_runners.<name>.trajectory_selection`
decides which are kept. The form of the value is the mode:

```yaml
agent_runners:
  <name>:
    trajectory_selection: all        # default | longest
    # or: call a user-owned function and keep what it returns
    trajectory_selection:
      custom_select_function:
        path: /abs/path/to/my_select.py   # or pkg://my_pkg.trajectory_select
        name: select_trajectories
```

`longest` keeps the trajectory with the most model-generated tokens, breaking
ties by response length, turn count, then input order.

Custom functions are loaded at start-up through the same `{path, name}` pattern
as `reward.custom_reward_function`, so a bad reference fails immediately rather
than on the first session. Each runner owns its function, so a framework with
several `agent_runners` can mix selectors. Sync and async are both supported.

```python
def select_trajectories(session_id: str, trajectories: list[Trajectory]) -> list[Trajectory]:
    return trajectories
```

It is called once per session, after finalization and before the postprocessor.
The list arrives in the gateway's **close order**, most recently active last, and
reward scoring dispatches whichever entry you return last -- so in close order
that is the chain holding the task result. Each entry carries `chain_id` (creation
order, from 1) plus the usual structural signals, and in custom mode
`extra_fields["message_history"]` -- a shallow copy of the chain's chat text,
shared with the session, so treat it as read-only.

The returned list is kept verbatim and in order. An empty return means "drop
this session": it takes the existing `status="empty"` path and counts as a
failure. A raised exception falls back to keeping everything. `message_history`
is released right after the call -- before reward scoring, artifact logging and
the TQ write -- so the text never reaches training data.

Whatever the policy discards is written next to the session artifacts as
`dropped_trajectory.json` / `dropped_trajectory.npz`, in the same format as the
kept files, gated only by the existing `log_dir`. Nothing is written when
nothing was dropped.

`all` / `longest` never load a function and never copy message text, so
unconfigured runs keep their historical zero-copy behaviour.

Sample selectors for title generation, compaction replays and subagent shells live
in [`examples/quickstart/trajectory_selectors/`](https://github.com/verl-project/uni-agent/tree/main/examples/quickstart/trajectory_selectors/README.md).

### Postprocessing

An optional postprocessor can filter, reorder, or replace the
finalized trajectories. Configure a postprocessor at the Framework level:

```yaml
actor_rollout_ref:
  rollout:
    custom:
      agent_framework:
        trajectory_postprocessor_fqn: my_recipe.trajectory.process_trajectories
        trajectory_postprocessor_kwargs:
          max_total_tokens: 262144  # 256K prompt + response tokens
```

The FQN is imported when the Agent Framework starts, so it must be available in
the AgentFrameworkWorker environment. A configured FQN must be a non-empty
string, and `trajectory_postprocessor_kwargs` must be a mapping. Invalid
explicit configuration, import failures, and non-callable targets fail during
Framework initialization. The callable must follow this contract:

```python
from uni_agent.gateway.session import Trajectory
from uni_agent.tasks import TaskResult


def process_trajectories(
    trajectories: tuple[Trajectory, ...],
    *,
    task_result: TaskResult,
    max_total_tokens: int = 262_144,
) -> list[Trajectory]:
    return [
        trajectory
        for trajectory in trajectories
        if len(trajectory.prompt_ids) + len(trajectory.response_ids) <= max_total_tokens
    ]
```

The processor receives a trajectory tuple and must return `list[Trajectory]`;
returning an empty list filters the session out. An `async def` processor is
also supported and is awaited. Returned trajectories must preserve the finalized
session `finished`, `reward_score`, and `reward_metrics` fields and keep their
token arrays aligned because reward scoring, unfinished masking, and
TransferQueue materialization run later. Use `dataclasses.replace` when
constructing transformed trajectories so unrelated fields remain intact.

The Framework automatically passes a deep copy of the Runner's `TaskResult` to
the postprocessor as the `task_result` keyword argument. Use `task_result.extra_info`
to access task context. Modifying this copy does not affect the original result
or later scoring. `trajectory_postprocessor_kwargs` supplies additional keyword
arguments; do not include `task_result` in this configuration.

A processor may define additional keyword arguments or just accept `task_result`.
`max_total_tokens` above is defined by the example processor.
This compact example drops oversized trajectories; a processor that
crops them must preserve token-array alignment and valid turn boundaries.

The hook is disabled when `trajectory_postprocessor_fqn` is omitted or `null`.
In that case no extension is imported or called, and finalized trajectories
continue through the original scoring, logging, and TransferQueue path.

## Multiple Turns and Chains

External harnesses communicate via stateless text and multimodal message APIs, sending full conversation histories on every turn. Re-tokenizing decoded histories can shift prior BPE token boundaries and break KV-cache prefixes, whereas treating each API call as a standalone sample fragments long trajectories.

To solve this, the Gateway keeps a **token-native incremental buffer** per session: each turn encodes only the newly added observation delta (`response_mask=0`), concatenates it onto the exact prior token buffer, and dispatches token IDs directly to the rollout engine so generated actions (`response_mask=1`), rollout log probabilities, parameter versions, and MoE routing metadata stay bit-aligned.

Online, the Gateway matches incoming requests against active chains via rolling message hashes and handles real-world harness behaviors through three primitives:

- **Trajectory Append**: Extends the active chain in place when incoming messages match the prior prefix and tool schema.
- **Trajectory Split**: Starts a new chain (encoding the revised context as its masked prompt) when context compaction, summarization, or subagent branching diverges from existing tips, ensuring every generated action token is trained once.
- **Trajectory Rollback**: Rolls back the token buffer, loss masks, and per-token metadata to the pre-turn snapshot when the client rewrites only the latest assistant message, avoiding redundant trajectory splits.

![Dynamic token-level trajectory reconstruction in the Uni-Agent Gateway](../assets/gateway-trajectory-reconstruction.png){ width="960" }

Concurrent requests may create multiple chains within one session. Chains sharing a message prefix and agent context reuse the same encoded context where possible, then materialize as separate trajectories during finalization.

When a transport retry resends an identical request while the original request
is still in flight, `coalesce_reserved_exact_requests` makes the retry await the
original request by default. The owner response is returned
to all waiters, so the backend generation and trajectory commit happen once.
If the owner fails or is cancelled, the same failure is delivered to its
waiters and the coordination state is cleared so a later retry can try again.
The fingerprint is computed from the provider-normalized `messages`, `tools`,
`sampling_params`, and optional `agent_context` fields; differences in any of these fields are treated as
different requests. JSON object key order and wire-format whitespace do not
affect matching. Coalescing is scoped to one Gateway session and includes first
turns and requests that start a new chain. A retry that arrives after the owner
finishes follows normal chain selection and can generate independently; results
are not cached for later retries. Cancelling a waiter does not cancel the owner.

This policy treats identical in-flight requests as transport retries. Intentional
concurrent sampling of identical normalized requests in the same session also
shares one result. To retain independent samples for those requests, disable it:

```yaml
actor_rollout_ref:
  rollout:
    custom:
      agent_framework:
        coalesce_reserved_exact_requests: false
```

`rollout.n` creates separate Gateway sessions, so its samples are not coalesced
with one another. The option name is retained for configuration compatibility;
coalescing also applies when no existing chain is reserved.
`GatewaySession.snapshot_state()` reports the cumulative number of joined waiters
in `num_coalesced_requests`, including waiters that later cancel. The first
coalesce in a session emits a warning with a short request fingerprint and the
option to disable coalescing for independent sampling. Finalization logs the
session totals for coalescing, rollback count, and dropped trainable tokens.

Each trajectory's `extra_fields` records its own chain's
`num_coalesced_requests`, `rollback_count`, and
`rollback_dropped_trainable_tokens_total` when the corresponding operation occurs.
Waiters are attributed to the owner's chain at successful commit, including
first-turn and new-chain owners. These counters survive later continuations and
rollbacks of that chain. Coalesces whose owner fails to commit, and operations on
chains removed completely by rollback, remain visible only in session totals.
The Framework includes the per-trajectory counters in its summary log,
`trajectory.json`, and TransferQueue metadata.

When a client rewrites only the most recent Assistant message, the Gateway rolls
the matching chain back to the start of that Assistant turn and re-encodes the
replacement suffix. This preserves token, mask, and rollout-log-probability
alignment without materializing a redundant trajectory. The behavior is enabled
by default and can be disabled with
`actor_rollout_ref.rollout.custom.agent_framework.enable_last_assistant_rollback=false`.

## Multiple Turns and Trees

`GatewaySession` directly manages Chain trajectories by default. The Gateway
Actor selects `TreeGatewaySession` when `use_tree_trajectory_manager` is `true`
(default: `false`). `TreeGatewaySession`, defined in
`uni_agent/gateway/session/tree_session.py`, directly manages shared message
prefixes as a tree instead of maintaining separate chain buffers:

```yaml
actor_rollout_ref:
  rollout:
    custom:
      agent_framework:
        use_tree_trajectory_manager: true
```

Each `MessageNode` holds one generation and the unmatched request context needed
to reach it, including token deltas, optional log probabilities, and multimodal
inputs. Requests reuse matching message prefixes and Tool schemas, then extend
the current path or fork from a shared ancestor. Pending nodes become completed
when generation commits; failed or cancelled generations remove their pending
branch and restore any temporarily replaced node.

Exact in-flight request coalescing also applies in Tree mode. Last-Assistant
rewrites replace an eligible unbranched leaf when rollback is enabled; otherwise
they create a branch so existing descendants remain intact.

Capacity exhaustion closes the selected chain, applying any last-Assistant
rollback before materialization, as in Chain mode. Closed chains cannot be
continued or rewritten in place. Their history remains available as a shared
prefix for new chains.

At finalization, each committed chain tip is expanded into the same `Trajectory`
record type used by Chain mode, ordered by its latest commit or capacity
materialization. Each chain trains only its own generated tokens. Shared history
from another chain becomes part of the initial prompt; subsequent continuation
context receives mask `0`. Training
ownership is fixed by chain ID and does not change when trajectories are filtered
or reordered.
The Framework then applies its existing trajectory selection, postprocessing,
reward scoring, and TransferQueue flow.

When `log_dir` is configured, finalization attempts to write `trajectory_tree.pkl`
in the session log directory before releasing the in-memory tree. Abort attempts to
write `trajectory_tree_abort.pkl`. These are end-of-session diagnostic snapshots,
not per-turn checkpoints; without `log_dir`, no tree pickle is written.
Snapshots store child links in a flat `node_children` table, without parent
references, so serialization depth does not grow with conversation length.

## Reward Flow

The built-in Agent Runner returns:

```python
TaskResult(
    reward=1.0,
    accuracy=1.0,
    finished=True,
    extra_info={...},
)
```

How the Agent Framework consumes the result depends on the reward topology:

- With streaming Reward Loop Worker handles, a configured custom scorer processes the finalized trajectory and receives the Runner result under `extra_info["runner_reward_info"]`. Without a custom scorer, a non-`None` Runner reward is retained directly; the Worker is consulted only when the Runner did not return a reward.
- Without streaming handles, the Framework retains the Runner reward and accuracy and writes a sparse token-level `rm_scores` tensor with the reward on the final token. This is the final result for standalone/inference. TQ training subsequently runs its colocated reward pass and replaces `rm_scores`.

The colocated TQ pass replaces `rm_scores` and writes scorer metrics as top-level
TQ fields, while validation currently reads metrics only from the pre-existing
`extra_fields["reward_extra_info"]`. Consequently, Runner metrics remain visible
and colocated scorer metrics are not included in validation aggregation. Use
streaming handles when Worker-produced validation metrics must be canonical.

Validation metrics are serialized under `extra_fields["reward_extra_info"]`, matching the trainer's TQ contract.
Custom validation scorers should return a stable metric-key set across samples; downstream aggregation may fail when only some samples omit a key.

The result fields have separate contracts:

- `reward` is the Runner's scalar outcome reward. A streaming Worker receives it as scorer input and decides the final score.
- `accuracy` becomes the Runner-provided `acc` validation metric.
- `finished` is a tri-state episode fact, not a validation metric.
- `extra_info` is available to postprocessors through the copied `TaskResult` and may contain structured scorer input. A streaming Worker receives it as `extra_info["runner_reward_info"]["reward_context"]`; it is never aggregated directly as a validation metric.

The names at the two boundaries are intentional: `Trajectory.reward_metrics` is
the Framework's internal field, while VERL's Worker response calls the same
output channel `reward_extra_info` when it is serialized under
`extra_fields["reward_extra_info"]`. `TaskResult.extra_info` is a separate
context channel and is not copied into either metrics field.

Runner and Worker metrics are not merged in streaming mode. The Worker's
`reward_extra_info` is the complete final metric/metadata set returned by the
Worker. Values are passed through using VERL's permissive interface; downstream
validation aggregates only values it recognizes as metrics.

Agent completion is factual episode metadata; the Framework, not the Task, decides how training consumes it. When the training configuration enables `mask_unfinished_episode`, an episode with `finished=False` is still written and tagged as successful, but its TransferQueue `response_mask` and `loss_mask` are all zero so it does not contribute policy gradients, loss-normalization counts, or auxiliary losses.

Masking stops at the loss. The trajectory keeps its reward in `rm_scores`, so a group-relative estimator such as GRPO or RLOO still folds that reward into the group mean and standard deviation, shifting the advantages of the sibling rollouts sharing its `uid`. The masked trajectory itself gets a zero advantage, and it still costs a full forward and backward pass. Treat unfinished episodes as evidence that keeps the baseline honest, not as samples removed from the batch.

For Agent Runners that always return a reward, the built-in
`uni_agent.framework.task_runner.score_from_runner_result` scorer passes that reward and its
accuracy through the streaming Worker. Configure it through verl's existing
`reward.custom_reward_function` interface. Custom scorers can instead combine
the Runner payload with trajectory-dependent signals. When streaming handles
exist, a configured custom scorer owns the final reward; otherwise a non-`None`
Runner reward is used directly, and the Worker is only consulted when the Runner
did not return a reward.

The former `compute_score` name remains as a compatibility alias for existing
configs; new configs should use `score_from_runner_result` to make the payload
source explicit.

Without streaming handles, a missing Runner reward leaves `rm_scores` at zero
and the Framework logs this at info level. A TQ training reward pass does not
receive `runner_reward_info`, so its scorer must operate on the regular posthoc
reward inputs. When a custom reward function is configured with a colocated
reward model, the Framework warns that hybrid scoring with the Runner result is
not supported by the current TQ contract.

The current `TaskResult` and Reward Loop Worker integration supports scalar
episode rewards only. verl can train from token-level reward tensors, but
producing process rewards through a Worker requires a separate token- or
step-aligned output contract rather than placing arrays in validation metrics.

## TransferQueue

TransferQueue decouples asynchronous rollout generation from the trainer.

Prompt-level records use:

```text
{uid}
```

Trajectory records use:

```text
{uid}_{session_index}_{trajectory_index}
```

A prompt begins as `pending` and ends as:

- `finished` when at least one session succeeds.
- `failure` when all sessions fail.

Individual trajectory records contain token tensors, masks, log probabilities, rewards, Task metadata, Agent name, session ID, and rollout status.

The trainer's ReplayBuffer consumes completed records independently of rollout timing.

## Failure Handling

- A Runner exception aborts its Gateway session.
- One failed session does not discard successful sibling sessions.
- A prompt is marked `finished` when any of its sessions succeeds.
- A prompt is marked `failure` when all sessions fail.
- A batch raises only when every rollout fails.
- An invalid Runner result fails that session and leaves sibling sessions isolated.

This isolation is important for long-horizon workloads, where session latency and failure modes vary widely.

## Configuration

The main Agent Framework settings live under:

```text
actor_rollout_ref.rollout.custom.agent_framework
```

Important knobs include:

- `gateway_count`: Gateway actor pool size.
- `mask_unfinished_episode`: zeroes training masks for sessions that report
  `finished=False`. Sessions without completion metadata remain trainable.
  Defaults to `false`.
- `enable_last_assistant_rollback`: reuses a chain when only its latest Assistant
  message is rewritten. Defaults to `true`; set it to `false` to preserve the
  previous split-on-rewrite behavior.
- `coalesce_reserved_exact_requests`: makes exact provider-normalized requests
  in the same session await and reuse an in-flight owner result, including
  first-turn/new-chain requests. Defaults to `true`; set it to `false` for
  independent concurrent sampling of identical requests. Retries arriving after
  the owner completes are not coalesced.
- `trajectory_postprocessor_fqn`: optional import path for a sync or async
  callable that postprocesses finalized trajectories before reward scoring.
- `trajectory_postprocessor_kwargs`: optional keyword arguments passed to the
  postprocessor.
- `tracing.episode_tracer` and `tracing.generation_tracer`: optional import
  paths that replace the rl-insight tracers; see
  [Custom tracers](rl-insight-integration.md#custom-tracers).
- `agent_runners`: Runner import paths and arguments. With multiple entries, each
  registry key must match the sample's `agent_name`.
- `dispatch_mode`: inline async execution or Ray tasks.
- `max_concurrent_sessions`: per-Runner concurrency limit.
- `log_dir`: runtime log root. Sessions with a global step write `framework.log`, `task.log`, and trajectory artifacts under `step_<global_step>/<log_id>/`; Sessions whose `global_steps` is `None` write directly under `<log_id>/`.
- `rollout.n`: sessions per prompt.
- `rollout.multi_turn.format`: model-specific Tool parser.
- `transfer_queue.enable`: enables asynchronous trajectory storage.

## Sampling Configuration

OpenAI Chat Completions accepts `max_completion_tokens` as an alias for
`max_tokens`. The adapter normalizes it to the canonical `max_tokens` sampling
parameter before applying the request allowlist and native trajectory-capacity
limit. The alias must be a positive integer, not a boolean. If both spellings
are supplied, they must contain the same positive integer; conflicting values
are rejected rather than silently choosing one. An omitted limit retains the
session default. This alias does not enable additional sampling overrides.

`actor_rollout_ref.rollout.temperature`, `top_p`, and `top_k` provide the Gateway
session defaults (`rollout.val_kwargs` supplies validation sampling). Agent HTTP
requests can override only `max_tokens` and `stop` by default. Configure
`allowed_request_sampling_param_keys` to permit additional request keys when a
white-box Agent needs request-level overrides. This list is additive, so
`max_tokens` and `stop` remain permitted:

```yaml
actor_rollout_ref:
  rollout:
    custom:
      agent_framework:
        allowed_request_sampling_param_keys: [temperature, top_p, top_k]
        # Effective allowlist: max_tokens, stop, temperature, top_p, top_k
```

Training launchers set this framework field with Hydra list syntax:

```bash
++actor_rollout_ref.rollout.custom.agent_framework.allowed_request_sampling_param_keys="[temperature,top_p,top_k]"
```

The verl inference entrypoints expose the same list through argparse, whose
multi-value syntax is space-separated:

```bash
--allowed-request-sampling-param-keys temperature top_p top_k
```

Both forms produce the same permission list. They do not set sampling values;
those come from the rollout defaults or a white-box Agent request.

White-box Agents place explicit request values in
`agent.sampling_params_override`, a `RequestSamplingConfig`:

```yaml
agent:
  name: react
  sampling_params_override:
    temperature: 0.8
    top_p: 0.9
    top_k: 20
    max_tokens_per_turn: 8192
```

Omitted fields inherit the session defaults. Allowed request values override
session values. When a request tries to replace a session sampling default without
permission, the Gateway ignores it and logs a warning once per key and actor. The
permission applies to every request handled by that Gateway, including black-box
harness requests in a mixed workload.

`max_tokens` and `stop` are defaults because they control individual calls:
a harness may use different output budgets for normal replies and context
summarization, or stop generation at a protocol delimiter. `max_tokens` remains
subject to the available Gateway and model context capacity; it cannot bypass
those limits. Sampling distribution controls (`temperature`, `top_p`, `top_k`)
normally belong to the training configuration, while white-box loops can opt in
to overriding them for algorithm-specific needs.

## Extension Boundaries

Customize the layer that owns the behavior:

- Implement an Agent Runner to launch a different workload against a Gateway session.
- Return `TaskResult` from a managed Agent Runner when it provides episode annotations; a trajectory-only Runner may return `None`.
- Add a Gateway adapter for a new model API wire format.
- Customize Task, Agent, Tool, and Sandbox behavior through their registries.
- Implement a trajectory postprocessor for use-case-specific filtering or
  transformation after finalization and before scoring.
- Customize reward scoring in the Task or a verl Reward Loop Worker.

Do not put Task logic inside Gateway routes or bypass the Gateway token buffers when training-format trajectories are required.

### Runner scoring context

Framework preserves the runner's original scoring evidence in each trajectory's
`extra_fields.runner_reward_info`: `reward` contains the runner reward, `metrics`
contains `acc` when available, and `reward_context` contains `TaskResult.extra_info`.
This context is independent of final reward-worker scores and training masks.
For SWE-bench, the context includes `eval_exit_code`, per-test
`eval_report.status_map`, and an `agent_error` when the agent reports one.
These diagnostics do not change the task's resolution criteria.
