# Benchmark

This section collects reproducible reference results for agent inference, verification, RL training recipes, emerging RL paradigms, and RL system optimizations.

## Sections

- [Inference and Verification](inference.md) covers SWE-Bench Verified, SWE-Bench Multilingual, and Terminal-Bench v2.0 / v2.1 across white-box and black-box agents (including Harbor).
- [RL Training](rl-training.md) covers end-to-end multi-scenario RL recipes, emerging paradigms (Multi-Policy MARL and online speculative co-training), RL system benchmarks (KVC-aware routing and asynchronous scheduling), and representative training dashboards.

## Metric Conventions

- **Avg@N** is the average pass rate across `N` independently sampled rollouts per task.
- **Pass@1** reports one rollout per task.
- **Before / Base** is the model score before Uni-Agent RL training.
- **After / RL** is the score after training with the listed recipe.

## How to Read the Results

!!! note "Reference results, not a controlled leaderboard"
    Results were produced across different model sizes, context lengths, turn limits, sampling settings, engines, hardware backends, and code revisions. Compare rows only after checking the full setting.

A complete reproducible result records:

- Model checkpoint and tokenizer.
- Benchmark version, split, and preprocessing revision.
- Agent, Task, Sandbox, and reward configuration.
- Sampling parameters, context length, turn limit, and rollout count.
- Training engine, inference engine, parallelism, nodes, and accelerators.
- Uni-Agent and `verl` commits, exact launch script, Task Config, and result artifacts.

## Reproduce

- Inference entry points live under [`examples/inference/`](https://github.com/verl-project/uni-agent/tree/main/examples/inference) and [`examples/quickstart/inference/`](https://github.com/verl-project/uni-agent/tree/main/examples/quickstart/inference).
- End-to-end RL recipes are indexed in the [Recipes Guide](../recipes/index.md) and live under [`examples/`](https://github.com/verl-project/uni-agent/tree/main/examples).
