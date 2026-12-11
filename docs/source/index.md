---
hide:
  - toc
---

<div class="ua-hero" markdown>
<h1 class="ua-hero-wordmark">
  <img src="assets/uni-agent-wordmark.svg" width="340" alt="Uni-Agent" class="ua-wordmark-light">
  <img src="assets/uni-agent-wordmark-dark.svg" width="340" alt="Uni-Agent" class="ua-wordmark-dark">
</h1>

<p class="ua-hero-tagline">An Open Training Framework Towards Frontier Agentic Intelligence</p>

<div class="ua-hero-actions" markdown>
[Get started](quickstart/installation.md){ .md-button .md-button--primary }
[Explore Recipes](recipes/index.md){ .md-button }
[View on GitHub](https://github.com/verl-project/uni-agent){ .md-button }
</div>
</div>

<div class="grid cards ua-feature-grid" markdown>

-   **Frontier Agentic RL**

    Validated in large-scale RL on frontier models with reproducible recipes.

-   **Modular & Declarative**

    Compose tasks, tools, and sandboxes via YAML; plug in external harnesses or Harbor tasks; or build custom loops.

-   **Token-Native Gateway**

    Bridge OpenAI- and Anthropic-compatible APIs to exact token-level trajectories across multi-turn conversations.

-   **High-Throughput Scaling**

    Run highly concurrent long-horizon rollouts and asynchronous RL training.

</div>

![Uni-Agent modular agent infrastructure and RL backend interface](assets/agent-infra-architecture.png){ .ua-arch-diagram }

## How the Docs Are Organized

- **[Quickstart](quickstart/installation.md)**: *For users getting started.* Hands-on guides to [install Uni-Agent](quickstart/installation.md), [launch a sandbox](quickstart/launch-sandbox.md), [run agent inference](quickstart/agent-inference.md) or [Harbor tasks](quickstart/harbor-integration.md), and [train with RL](quickstart/rl-training.md).
- **[Concepts](concepts/index.md)**: *Deep reference for developers and coding agents.* Detailed interface contracts, lifecycle semantics, trajectory invariants, and RL system internals across [Task Runner](concepts/task-and-reward.md), [Gateway](concepts/gateway-and-trajectories.md), [Framework](concepts/framework.md), and [RL Systems](concepts/rl-systems.md).
- **[Recipes](recipes/index.md)**: *Runnable end-to-end playbooks.* Tested configurations across [Multi-Policy MARL](recipes/multi-policy-marl.md) and [Multi-Scenario & Black-Box Harnesses](recipes/multi-scenario.md).
- **[Benchmarks](benchmark/index.md)**: *Reference results.* Evaluation baselines for [Inference and Verification](benchmark/inference.md) and [RL Training & System Scaling](benchmark/rl-training.md).
