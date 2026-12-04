# Agent integration: inputs, launch, and results

Checked against `be7acb0039dc4302ceb19c1c04cf3c085641d76a`. Paths are relative to the repository. Use this guide for a new Agent, a third-party harness launcher, or an input, endpoint, or output mismatch.

`Agent.run(*, sandbox, messages, workdir=None)` receives an already started Sandbox and messages in OpenAI chat format. The model endpoint and name come from `AgentConfig.model`. The Agent returns an `AgentResult`; the Task decides how to use and score it. The base Agent documentation assigns subsequent environment shutdown to the Task.

| Interface | Purpose |
| --- | --- |
| `AgentConfig` / `ModelConfig` | Agent parameters and model connection details |
| `AgentResult` | Output, transcript, info, and finished state |
| `register_agent` / `build_agent` | Resolve the registered name and construct the configured implementation |
| `Task.build_agent` | Construct the concrete Agent inside the Task |
| `run_task` | Pass the live Gateway endpoint from the training runner to the task configuration |

## Follow an actual call

```text
run_task(session, raw_prompt, tools_kwargs)
  -> TaskConfigResolver.resolve(runtime_model=...)
  -> get_task -> Task.run
       -> build_sandbox + async with
       -> build_agent -> Agent.run
       -> task-specific reward -> TaskResult
```

`run_task` writes `raw_prompt` into a copy of the serialized Task configuration, then resolves the runtime model configuration with `session.base_url`. It injects a tunnel only if **both** a `proxy_port` and a live address are present. The Agent consumes the resulting endpoint; it should not rewrite it again. Individual tasks can bypass the Agent: SWE-bench oracle mode applies the gold patch and scores it directly.

## Two launch patterns

- [react/agent.py](../../../../uni_agent/agents/react/agent.py): `ReActAgent.run` builds a Toolbox and dispatches calls through `toolbox.call` inside its loop.
- [hermes/agent.py](../../../../uni_agent/agents/hermes/agent.py): `HermesAgent.run` writes `input.json`, constructs the runner command, and starts the harness loop through `sandbox.exec_shell`. When the command does not time out, Hermes reads the result file first and falls back to parsing stdout if it cannot obtain a valid result. An `exit_code=-1` takes the timeout-result branch. The run timeout, terminal timeout, and final output collection have distinct configuration or control paths; preserve them separately when adapting this example.

## Where to read

- [agents/base.py](../../../../uni_agent/agents/base.py): `Agent.run` and result fields.
- [agents/registry.py](../../../../uni_agent/agents/registry.py): lazy loading via `AGENT_MODULES`, `config_model`, and `build_agent`.
- [tasks/base.py](../../../../uni_agent/tasks/base.py): boundary between Task/Agent configuration and runtime instances.
- [framework/task_runner.py](../../../../uni_agent/framework/task_runner.py): `run_task` and runtime endpoint injection.
- [swe_bench/task.py](../../../../uni_agent/tasks/swe_bench/task.py): how a concrete task combines its environment, Agent, and reward.

## Verify an integration

1. Resolve the configured name to its registered class and `config_model`, and identify the actual Sandbox provider.
2. Follow the original messages, merged model endpoint, runner input inside the Sandbox, and parsed result. The Agent transcript records the solver's work; the Gateway captures training token trajectories. Neither substitutes for the other. Preserve `finished=None` as unknown.
3. Use [test_task_runner.py](../../../../tests/uni_agent/framework/test_task_runner.py) to check configuration and injection boundaries. Built-in ReAct uses the uni-agent Toolbox; a third-party harness can run its own tools without it.
4. Run a minimal example with the actual Agent and Task scoring. Successful import or registration establishes only that the name resolves, not that the interpreter, runner, or dependencies are installed in the target Sandbox.
