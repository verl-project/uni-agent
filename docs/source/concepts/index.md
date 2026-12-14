# Core Abstractions

Uni-Agent decouples agent execution from RL training backends through a three-layer architecture:

1. **Task Runner** — executes an agent workflow inside an isolated sandbox to produce a verified `TaskResult`, usable identically in standalone evaluation and RL training.
2. **Gateway** — exposes session-scoped OpenAI and Anthropic model APIs while maintaining exact token-level trajectories across multi-turn interactions.
3. **Framework** — orchestrates thousands of concurrent sessions with fault isolation, packages finalized trajectories with rewards, and streams training records into pluggable RL backends (`verl`, `Laminar`, and others).

![Uni-Agent modular agent infrastructure and RL backend interface](../assets/agent-infra-architecture.png){ width="960" }

## Task Runner Contracts

Within the Task Runner layer, episode execution is decomposed into four orthogonal abstractions:

- **Task** defines what problem to solve and how success is measured. It owns the episode lifecycle, sample metadata, and reward verification independently of the agent or sandbox backend.
- **Agent** defines how to solve the task — either via a white-box loop or an external black-box harness running inside the sandbox.
- **Tool and Toolbox** define model-visible actions and host-side cross-turn state for white-box agents over a narrow sandbox data-plane protocol.
- **Sandbox** provides the isolated execution environment (lifecycle, command execution, file transfer, optional `image_mounts` and reverse tunnel).

![Workflow control and decoupled contracts in the Task Runner](../assets/task-runner-contracts.png){ width="960" }

## Workflow Customization

Users compose workflows declaratively via YAML across three granularities without modifying runner or trainer code:

1. **Task-Level Integration**: Delegate an external benchmark suite (such as [Harbor](../quickstart/harbor-integration.md)) directly to a self-contained `Task` to reuse its native orchestration and grading out of the box.
2. **Harness and Verifier Pairing**: Combine unmodified external harnesses (Claude Code, Codex, mini-SWE-agent, DeepSeek Harness, Hermes, OpenClaw) with custom Task verifiers ranging from unit tests to rubric judges.
3. **White-Box Loop Customization**: Compose white-box `Agent` loops (`react`, `deepeyes`, `mem_agent`) with host-side `Toolbox` definitions to customize prompts, tool schemas, and stopping logic.

## Execution Lifecycle

A normal episode runs from the top down:

1. A runner resolves the Task Configuration for one dataset sample.
2. The `Task` starts its `Sandbox` and builds the configured `Agent`.
3. The `Agent` interacts with the sandbox directly (black-box agent) or through a `Toolbox` (white-box agent).
4. The `Task` evaluates the resulting sandbox state via its verifier / reward logic.
5. The task returns a `TaskResult` containing reward, accuracy, completion state, and evaluation details.

```text
Task
├── Sandbox
├── Agent
│   └── Tool and Toolbox (Optional)
└── Reward / Verification
```

When inference or training uses the verl-managed rollout path, the [Gateway](gateway-and-trajectories.md) and [Framework](framework.md) additionally route model calls to rollout engines, reconstruct token-level trajectories, isolate session faults, and write aligned records to the experience buffer.

## Ownership

- **Framework** owns high-concurrency session dispatch, timeout and fault isolation, chain selection, postprocessing, reward attachment, and backend packaging.
- **Gateway** owns session-scoped model APIs, token-native incremental encoding, and dynamic trajectory reconstruction.
- **Task** owns the episode lifecycle, task metadata, prompt rendering, and reward verification.
- **Agent** owns the solving strategy (white-box loop or black-box harness adapter).
- **Tool** owns one model-visible action and any host-side state required by that action. **Toolbox** owns a set of tool instances bound to one sandbox.
- **Sandbox** owns the execution environment, filesystem, and command data plane.

## Task Configuration

Uni-Agent uses two Task Config layers for both standalone inference and training:

1. **Task Config:** run-level defaults shared by the workload.
2. **Sample Config:** sample-wise values, merged on top of the Task Config.

The run-level Task Config defines common behavior such as the Agent, Tools, Sandbox provider, and sampling settings:

```yaml
- name: swe_bench
  sandbox:
    provider: modal
  agent:
    name: react
    tools:
      - name: str_replace_editor
      - name: stateful_shell
      - name: submit
    sampling_params_override:
      temperature: 0.8
      top_p: 0.9
```

Each sample can then provide or override fields such as its prompt, metadata, sandbox image, budgets, or other nested Task settings:

```yaml
name: swe_bench
sandbox:
  image: swebench/sweb.eval.x86_64.example
agent:
  max_steps: 300
prompt:
  - role: user
    content: Fix the issue in /testbed.
metadata:
  instance_id: example
```

Nested dictionaries are merged recursively, while lists and scalar values from the Sample Config replace Task Config defaults. This allows one batch to contain heterogeneous tasks or sandbox environments while still sharing a common Agent and rollout configuration.

The live model endpoint, API key, and served model name are injected after both layers. They are runtime state rather than a third user-configurable layer, so Sample Config cannot replace the active policy endpoint.

`TaskConfigResolver` is the shared entry point used by standalone inference and the Agent Framework:

```python
from uni_agent.tasks import TaskConfigResolver

resolver = TaskConfigResolver.from_file("task_config.yaml")
resolved = resolver.resolve(
    sample_config,
    runtime_model={
        "base_url": model_endpoint,
        "api_key": api_key,
        "model_name": model_name,
    },
)
```

The resolver loads every named Task Config, routes each Sample by `name`, applies the merge order, and validates missing or duplicate routes consistently.

## Customize Bottom-Up

The overview is top-down, but customization is easier in dependency order:

1. [Sandbox](sandbox.md) — add an execution backend.
2. [Tool and Toolbox](tool-and-toolbox.md) — expose new actions.
3. [Agent](agent.md) — implement a white-box loop or integrate a black-box harness.
4. [Task and Reward](task-and-reward.md) — compose the lower layers into a scored workload.
5. [Gateway and Trajectories](gateway-and-trajectories.md) — understand token-native trajectory reconstruction.
6. [Framework](framework.md) — understand concurrent session orchestration and packaging.
7. [RL Systems](rl-systems.md) — understand rollout serving, async scheduling, and consistency optimizations.
