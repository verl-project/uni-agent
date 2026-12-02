# Architecture: which layer owns a change?

Checked against `be7acb0039dc4302ceb19c1c04cf3c085641d76a`. Paths are relative to the repository. Use this guide when adding an agent, task, tool, environment, or training integration; check the entry points again at your target revision.

| Layer | Owns | Start here |
| --- | --- | --- |
| Task | The problem, how to use the environment, invoking the solver, and scoring the result | `Task.run()` and the concrete task |
| Agent | Solving the problem in an environment that is already running and returning the result | `Agent.run()` and the concrete agent |
| Sandbox | Commands, files, and the environment lifecycle | `Sandbox` and the provider implementation |
| Toolbox | Tool schemas, argument validation, and dispatch to tool instances | `Toolbox.call()` |
| Gateway | Model requests, sessions, and token trajectories | `GatewayActor`, `GatewaySession` |
| Framework | Scheduling the runner, finalizing sessions, handling rewards, and writing training data | `GatewayAgentFramework` |
| Router | Selecting a model-serving replica | `KVCAwareBalancer` |

## Trace one training rollout

```text
AgentFrameworkRolloutAdapter
  -> build_gateway_manager / build_agent_framework
  -> GatewayAgentFramework.generate_sequences
  -> _run_prompt_rollouts (one UID) -> _run_session_rollout (one session for that UID)
  -> _run_agent_episode creates a Gateway session and calls AgentRunner
       -> default run_task -> Task.run -> Agent.run
           -> model HTTP request -> Gateway -> model backend
           -> tool call -> Sandbox
  -> finalize_session -> select/process trajectories and attach rewards -> write this session's trajectories
  -> write a per-session status marker when supported -> aggregate UID status after all sessions finish
```

The runner is a configurable callable. The supplied `run_task` invokes a Task, but another runner need not do so. Task/Agent inference can also run without the training Framework. Confirm the path the script actually takes.

## Where to read

- [framework/entry.py](../../../../uni_agent/framework/entry.py): `AgentFrameworkRolloutAdapter` and the two build factories wire the components together.
- [framework/base.py](../../../../uni_agent/framework/base.py): the `AgentRunner` and `AgentFramework` contracts.
- [framework/framework.py](../../../../uni_agent/framework/framework.py): `_run_agent_episode` produces trajectories; `_run_session_rollout` calls `_write_session_trajectories_to_tq` per session; `_run_prompt_rollouts` aggregates the results for a UID.
- [framework/task_runner.py](../../../../uni_agent/framework/task_runner.py): `run_task` merges task configuration and injects the current endpoint.
- [tasks/base.py](../../../../uni_agent/tasks/base.py): `TaskConfig`, `TaskResult`, and `Task`.
- [agents/base.py](../../../../uni_agent/agents/base.py): `AgentConfig`, `AgentResult`, and `Agent`.

## Conditions that change the interpretation

- `AgentResult` describes the solver's output. Returning a result does not establish task correctness; the Task/Framework owns scoring. `finished` can be `True`, `False`, or `None`. An unknown completion state alone does not make a sample untrainable.
- In `_run_agent_episode`, the try block protects the runner, finalize, and selection phases. On a caught exception or cancellation it attempts to abort. Session creation precedes that block; postprocessing and reward follow it. Whether a trajectory already exists depends on where the failure occurred.
- `_run_session_rollout` treats an empty trajectory set as a failure. It writes per-session markers only if the installed verl provides `tq_schema`. On the normal path it writes **all** of the session's trajectories before marking `SESSION_FINISHED`. An ordinary exception goes through `SESSION_FAILURE`; cancellation is a distinct path.
- `_run_prompt_rollouts` first marks the UID `running`. Once all results are in, one successful session is enough for UID status `finished`; if all sessions fail with ordinary failures, the status is `failure`. A finished session does not imply that its siblings have settled. A finished UID does not establish training-side consumption.
- Gateway actor load balancing and KV-aware routing of inference replicas select different resources. See the Gateway and Routing guides.

## Verify a change

1. Read the effective `framework_class_fqn` and runner's `runner_fqn`; confirm the concrete classes instead of assuming the defaults.
2. Trace finalize/abort in `_run_agent_episode`, then writes and markers in `_run_session_rollout`, then the successful/failed session counts for the same UID in `_run_prompt_rollouts`.
3. In [test_generate_sequences_on_cpu.py](../../../../tests/uni_agent/framework/test_generate_sequences_on_cpu.py), compare `test_generate_sequences_finishes_session_before_siblings_settle` with `test_generate_sequences_keeps_successful_sessions_when_one_session_fails`. They check session completion order and partial success, respectively.
4. For the layer you change, verify its current entry point and any provider-specific contract in the corresponding module guide and implementation.
