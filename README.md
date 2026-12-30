<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/uni-agent-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/uni-agent-wordmark.svg">
    <img src="./assets/uni-agent-wordmark.svg" width="380" alt="Uni-Agent">
  </picture>
</p>

<p><strong>An Open Training Framework Towards Frontier Agentic Intelligence</strong></p>

<p>
  <a href="https://uni-agent.readthedocs.io/en/latest/index.html"><img src="https://img.shields.io/badge/Docs-Read%20the%20Docs-6D28D9?style=flat-square" alt="Read the Uni-Agent documentation"></a>
  <a href="https://github.com/verl-project/uni-agent/stargazers"><img src="https://img.shields.io/github/stars/verl-project/uni-agent?style=flat-square&logo=github&label=Stars" alt="GitHub Stars"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2563EB?style=flat-square" alt="Apache 2.0 License"></a>
  <a href="https://applink.larkoffice.com/client/chat/chatter/add_by_link?link_token=eb9v3462-ac3e-4972-89eb-22d170accd53"><img src="https://img.shields.io/badge/Lark%20Group-Dev%20Community-00B8A9?style=flat-square" alt="Join the Dev Community Lark group"></a>
</p>

</div>

---

**Uni-Agent** is a framework for building, evaluating, and training long-horizon agents. With **Uni-Agent**, you can:

- **Train agents towards frontier intelligence**: validated in large-scale RL on frontier models (e.g., DeepSeek-V4-Flash, Qwen3.8-Flash-Next) with significant gains and reproducible recipes.
- **Customize agent workflows with ease**: compose tasks, tools, and sandboxes via YAML; plug in external harnesses or any Harbor-compatible tasks and agents; or build custom loops.
- **Scale end-to-end RL throughput**: run highly concurrent long-horizon rollouts and efficient asynchronous RL training across NVIDIA, AMD, and Ascend hardware.

<p align="center">
  <img src="./assets/abstract_figure.png" width="95%" alt="Uni-Agent RL system optimization and frontier model agent RL results">
</p>

## Architecture 🏗️

<p align="center">
  <img src="./assets/agent-infra-architecture.png" width="95%" alt="Uni-Agent modular agent infrastructure and RL backend interface">
</p>

- **[Task Runner](https://uni-agent.readthedocs.io/en/latest/concepts/index.html)**: *Execute agents in isolated environments.* Runs modular workflows across standalone evaluation and RL training via four orthogonal components:
  - **[Task](https://uni-agent.readthedocs.io/en/latest/concepts/task-and-reward.html)**: defines what problem to solve and how success is measured (lifecycle and verification).
  - **[Agent](https://uni-agent.readthedocs.io/en/latest/concepts/agent.html)**: defines how to solve the task over a sandbox, from external harnesses to white-box loops.
  - **[Tool and Toolbox](https://uni-agent.readthedocs.io/en/latest/concepts/tool-and-toolbox.html)**: define model-visible actions and cross-turn state for white-box agents.
  - **[Sandbox](https://uni-agent.readthedocs.io/en/latest/concepts/sandbox.html)**: provides the isolated execution environment under a unified lifecycle and I/O contract.
- **[Gateway](https://uni-agent.readthedocs.io/en/latest/concepts/gateway-and-trajectories.html)**: *Bridge model APIs to training-ready trajectories.* Exposes OpenAI- and Anthropic-compatible endpoints while reconstructing exact token-level trajectories online across multi-turn appends, context splits, and rollbacks.
- **[Framework](https://uni-agent.readthedocs.io/en/latest/concepts/framework.html)**: *Orchestrate high-concurrency agent sessions.* Manages asynchronous rollout dispatch, session-level fault isolation, trajectory packaging, and end-to-end [RL-Insight](https://github.com/verl-project/rl-insight) tracing.
- **[RL Backends](https://uni-agent.readthedocs.io/en/latest/concepts/rl-systems.html)**: *Pluggable rollout and training engines (e.g., verl, Laminar).* Applies cache-aware routing and asynchronous scheduling strategies with streaming dispatch to sustain high end-to-end throughput.

## Supported Ecosystem 🧩

| Layer | Built-in Support |
| --- | --- |
| **Tasks & Benchmarks** | [AutomationBench](./examples/automation_bench/README.md), SWE-bench (Verified / Multilingual / Pro / reBench), R2E-Gym, Terminal-Bench, DeepEyes, HotpotQA, Triton Kernel, and any [Harbor](https://github.com/laude-institute/harbor) task |
| **Agent Harnesses** | Claude Code, Codex, mini-SWE-agent, DeepSeek Harness, Hermes, OpenClaw, ReAct, DeepEyes, MemAgent, plus Harbor-compatible harnesses and custom loops |
| **Sandboxes** | Local, Docker, veFaaS, Modal, E2B, AgentKit, OpenYuanRong, OpenJiuwen AgentDX, GKE Agent Sandbox, boxd |
| **RL Backends** | [verl](https://github.com/verl-project/verl) (Megatron-LM, [VeOmni](https://github.com/ByteDance-Seed/VeOmni), FSDP2), [Laminar](https://github.com/verl-project/laminar) |

## Quickstart 🚀

### 1. Install

```bash
git clone https://github.com/verl-project/uni-agent.git && cd uni-agent
git submodule update --init --recursive
```

See the [Installation Guide](https://uni-agent.readthedocs.io/en/latest/quickstart/installation.html) for environment setup, or the [uv Guide](https://uni-agent.readthedocs.io/en/latest/quickstart/uv.html) for a lockfile-managed setup.

> **verl compatibility note:** The core `uni_agent` stack (`framework`, `framework_v2`, `gateway`, `rl_insight`, and `examples/{inference,framework_v2}/parallel_infer_verl.py`) tracks the pinned `verl` submodule (`main` @ `be6529b`). The `examples/multi_policy/` and `uni_agent/agent_aware_router/` recipes—as well as the checked-in training shell scripts under `examples/`—currently target `verl <= release/v0.10.0` (`6ae5e92`); when running those training scripts against newer `verl` `main`, replace `num_warmup_batches` with `watermark_batches` (`verl#8203`) and use `use_remove_padding=True` (`verl#9077`).

### 2. Define a Task Workflow

Compose built-in harnesses, [Harbor](https://uni-agent.readthedocs.io/en/latest/quickstart/harbor-integration.html) tasks, or custom ReAct loops declaratively in YAML:

<table width="100%">
<tr>
<th width="32%"><a href="./examples/quickstart/inference/task_config_claude_code.yaml">Built-in Task &amp; Harness</a></th>
<th width="32%"><a href="./examples/quickstart/harbor/task_config.yaml">Harbor Task &amp; Agent</a></th>
<th width="36%"><a href="./examples/quickstart/inference/task_config_react.yaml">Custom ReAct Loop</a></th>
</tr>
<tr>
<td valign="top">

```yaml
- name: swe_bench
  sandbox:
    provider: e2b
    runtime_timeout: 7200
    sandbox_kwargs:
      memory_mb: 8192
  agent:
    name: claude_code
    max_turns: 200
    run_timeout: 4800
```

</td>
<td valign="top">

```yaml
- name: harbor
  harbor_env: modal
  timeout_multiplier: 1.0
  override_cpus: 4
  override_memory_mb: 8192
  agent:
    name: mini-swe-agent
    timeout_sec: 4800
    kwargs:
      step_limit: 100
```

</td>
<td valign="top">

```yaml
- name: swe_bench
  sandbox:
    provider: vefaas
  agent:
    name: react
    max_steps: 200
    tools:
      - name: str_replace_editor
      - name: stateful_shell
      - name: submit
```

</td>
</tr>
</table>

### 3. Run & Train

- **[Launch a Sandbox](https://uni-agent.readthedocs.io/en/latest/quickstart/launch-sandbox.html)**: verify local Docker or remote sandbox backends (veFaaS, Modal, E2B, boxd, etc.).
- **[Run Agent Inference](https://uni-agent.readthedocs.io/en/latest/quickstart/agent-inference.html)**: evaluate agents via external APIs or verl rollout engines, or run [Harbor tasks](https://uni-agent.readthedocs.io/en/latest/quickstart/harbor-integration.html).
- **[Train Agents with RL](https://uni-agent.readthedocs.io/en/latest/quickstart/rl-training.html)**: launch end-to-end RL on [NVIDIA](https://uni-agent.readthedocs.io/en/latest/quickstart/rl-training.html), [AMD ROCm](https://uni-agent.readthedocs.io/en/latest/quickstart/amd-training.html), or [Ascend NPU](https://uni-agent.readthedocs.io/en/latest/quickstart/npu-training.html) clusters, or explore [Recipes](https://uni-agent.readthedocs.io/en/latest/recipes/index.html).

## Documentation 📖

The [Uni-Agent documentation](https://uni-agent.readthedocs.io/en/latest/) is organized around distinct reading goals:

- **[Quickstart](https://uni-agent.readthedocs.io/en/latest/quickstart/installation.html)**: *For users getting started.* Hands-on guides to install Uni-Agent, launch sandboxes, run inference or Harbor tasks, and kick off RL training.
- **[Concepts](https://uni-agent.readthedocs.io/en/latest/concepts/index.html)**: *Deep reference for developers and coding agents.* Detailed interface contracts, lifecycle semantics, trajectory invariants, and RL system internals, designed to serve both as a technical reference and as direct context for coding agents extending the repo (raw markdown in [`docs/source/concepts/`](./docs/source/concepts/)).
- **[Recipes](https://uni-agent.readthedocs.io/en/latest/recipes/index.html)**: *Runnable end-to-end playbooks.* Reproducible configs and launch scripts across tasks, harnesses, multi-policy MARL, and NVIDIA, AMD, and Ascend clusters.
- **[Benchmarks](https://uni-agent.readthedocs.io/en/latest/benchmark/index.html)**: *Reference results.* Evaluation baselines, RL training curves, and system throughput benchmarks.

## Results 📊

- **Reproducible RL Recipes**: end-to-end agent RL across SWE, multimodal, kernel, and long-context tasks on NVIDIA, AMD ROCm, and Ascend NPU ([Recipes](https://uni-agent.readthedocs.io/en/latest/recipes/index.html), [RL Training Benchmarks](https://uni-agent.readthedocs.io/en/latest/benchmark/rl-training.html)).
- **Multi-Policy Black-Box MARL** ([`examples/multi_policy/`](./examples/multi_policy/)): trains three independent `Qwen3-4B` policies on an unmodified external Search-MAS workflow (**5.0% → 35.0%**, **3.6×** asynchronous speedup).
- **Multimodal Perception Recipe** ([`examples/deepeyes/`](./examples/deepeyes/)): visual question answering via the pipeline of "active observation — tool calling — visual feedback — subsequent decision-making" (**50.0% → 79.2%**).
- **Online Speculative Co-Training** ([verl-SpeCo](https://github.com/verl-project/verl-SpeCo)): co-trains and hot-updates the speculative drafter online during long-horizon RL rollouts (**2.3×** rollout speedup, **2.0×** end-to-end step speedup).
- **Parallel Inference & Verification**: high-concurrency evaluation across SWE-Bench, Terminal-Bench, and [Harbor](https://github.com/laude-institute/harbor) tasks ([Inference and Verification](https://uni-agent.readthedocs.io/en/latest/benchmark/inference.html)).

## Roadmap 🗺️

See the [Uni-Agent Roadmap](https://github.com/verl-project/uni-agent/issues/79) and open issues for current priorities and upcoming integrations.

## Acknowledgement 🙏

We thank [Volcengine veFaaS](https://www.volcengine.com/product/vefaas), [Modal](https://modal.com), and [Verda](https://verda.com) for supporting the remote sandbox infrastructure used by Uni-Agent, enabling large-scale parallel agent execution and evaluation.

We are also grateful to the [verl](https://github.com/verl-project) ecosystem maintainers and the broader open-source community for their contributions and support.

## Citation 📚

If you find Uni-Agent helpful in your research or engineering, please cite:

```bibtex
@misc{uniagent_github,
  author       = {Yuyang Ding and Bo Wen and Xubo Cao and Zhiqiang Zhai and Guangming Sheng and Xibin Wu and Juntao Li and Min Zhang and Uni-Agent Contributors},
  title        = {Uni-Agent: Build, Run, and Train Agents at Scale},
  year         = {2026},
  howpublished = {\url{https://github.com/verl-project/uni-agent}},
  note         = {GitHub repository. Supervisor: Xibin Wu and Juntao Li},
  urldate      = {2026-03-27}
}
```

## Contributing 🤝

Community contributions are welcome across agent harnesses, tasks, sandboxes, RL system optimizations, and reproducible recipes. See [CONTRIBUTING.md](./CONTRIBUTING.md) for guidelines on how to get started.
