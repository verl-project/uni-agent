# RL Training

Uni-Agent trains long-horizon agents with the same decoupled interaction stack used for inference: each rollout launches an isolated sandbox, executes a white-box or black-box agent, evaluates task-owned rewards, and returns exact token-level trajectories to pluggable RL backends.

## Multi-Scenario End-to-End Recipes

All recipes below are open-source and reproducible across diverse tasks, harnesses, training engines, and accelerators (NVIDIA GPUs, AMD ROCm GPUs, and Huawei Ascend NPUs):

| Scenario | Model | Harness | Engine / Hardware | Evaluation | Before → After (Δ) | Recipe |
| --- | --- | --- | --- | --- | :---: | --- |
| SWE | Qwen3-Coder-30B-A3B | Custom ReAct | Megatron / NVIDIA | SWE-Verified | 47.8% → **55.4%** (**+7.6**) | [Quickstart RL](../quickstart/rl-training.md#case-1-react-agent-rl) |
| SWE | Qwen3-Coder-30B-A3B | Custom ReAct | Megatron / AMD ROCm | SWE-Verified | 47.8% → **53.4%** (**+5.6**) | [AMD Training](../quickstart/amd-training.md) |
| SWE | Qwen3.5-4B | Claude Code | VeOmni / NVIDIA | SWE-Verified | 46.6% → **59.0%** (**+12.4**) | [`claude_code_swe_task`](https://github.com/verl-project/uni-agent/tree/main/examples/claude_code_swe_task) |
| SWE | Qwen3.5-9B | DeepSeek Harness | Megatron / Ascend | SWE-Verified | 53.6% → **59.4%** (**+5.8**) | [DeepSeek Harness](../quickstart/rl-training.md#case-4-deepseek-harness-rl) |
| Multimodal | Qwen3.5-4B | Custom ReAct | FSDP2 / Ascend | DeepEyes Val | 50.0% → **79.2%** (**+29.2**) | [DeepEyes](../recipes/multi-scenario.md#multimodal-active-perception-deepeyes) |
| Kernel | Qwen3.6-35B | Claude Code | Megatron / GPU+NPU | DrKernel Val | 20.3 → **36.9** (**+16.6**) | [DrKernel](../recipes/multi-scenario.md#ascend-triton-kernel-optimization-drkernel) |
| Long-Ctx | Qwen3-4B | MemAgent | FSDP2 / NVIDIA | HotpotQA 8K–1M | 53.5 → **58.0** (**+4.5**) | [MemAgent](../recipes/multi-scenario.md#ultra-long-context-reasoning-memagent) |

Additional historical SWE baseline runs (including R2E-Gym and `Qwen3.5-4B` ReAct) are documented in [Run Agent RL Training](../quickstart/rl-training.md).

## Representative Training Dynamics

### Qwen3-Coder-30B-A3B + Custom ReAct (SWE-reBench 1150)

Trained on NVIDIA GPUs with Megatron-LM, Colocated Async, and R3 MoE router replay. SWE-bench Verified Pass@1 rises from **47.8% → 55.4%** (**+7.6 pts**) while mean staleness stays below `0.7` steps and rollout–actor K3 KL remains near `10⁻³`.

![Training and evaluation dynamics for Qwen3-Coder-30B-A3B with Custom ReAct](../assets/recipe-qwen3-coder-30b-react.png){ width="1000" }

### Qwen3.5-4B + Black-Box Claude Code (SWE-reBench 1150)

Trained on NVIDIA GPUs with VeOmni and unmodified black-box Claude Code. SWE-bench Verified Pass@1 climbs by **+12.4 pts** (`46.6% → 59.0%`) over 70 steps as the model learns deeper multi-turn exploration (response length `48.3K → 88.9K` tokens, turns `115 → 240`).

![Training and evaluation dynamics for Qwen3.5-4B with black-box Claude Code](../assets/recipe-qwen35-4b-claude-code.png){ width="1000" }

### Qwen3.5-9B + Black-Box DeepSeek Harness (Ascend NPU)

Trained on Huawei Ascend NPUs with Megatron-LM (`separate_async`), sidecar `dsh` image mounts, and Gateway reverse tunneling. SWE-bench Verified improves from **53.6% → 59.4%** (**+5.8 pts**) over 119 steps while converging to slightly fewer turns (`76 → 66`) with denser outputs (`46.0K → 50.2K` tokens).

![Training and evaluation dynamics for Qwen3.5-9B with black-box DeepSeek Harness](../assets/recipe-qwen35-9b-dsh.png){ width="1000" }

### Multimodal (DeepEyes) & Ascend Triton Kernel (DrKernel)

Beyond software engineering, the same decoupled Task Runner and Gateway stack trains multimodal active-perception agents (`Qwen3.5-4B` on Ascend NPU via FSDP2, validation accuracy **50.0% → 79.2%**, **+29.2 pts**) and heterogeneous GPU+NPU Triton kernel optimization agents (`Qwen3.6-35B` with black-box Claude Code, DrKernel score **20.3 → 36.9**, **+16.6**).

![Training and evaluation dynamics for DeepEyes multimodal perception and DrKernel Triton optimization](../assets/recipe-deepeyes-kernel.png){ width="1000" }

## Emerging RL Paradigms

### Multi-Policy Black-Box MARL (Search-MAS)

Three independent `Qwen3-4B` policies (Verifier, Searcher, Answerer) trained jointly via [`examples/multi_policy/`](https://github.com/verl-project/uni-agent/tree/main/examples/multi_policy). Validation accuracy improves by **+30.0 pts** (`5.0% → 35.0%`), while asynchronous multi-policy scheduling delivers a **3.6×** speedup over synchronous training (`5.88 h → 1.63 h` over 30 steps). See [Multi-Policy MARL](../recipes/multi-policy-marl.md).

![Multi-policy black-box MARL on Search-MAS](../assets/marl-search-mas.png){ width="1000" }

### Online Speculative Co-Training (`verl-SpeCo`)

Evaluated on `Qwen3.8-27B` (`8K` prompt, `64K` response, 100 RL steps) with [verl-SpeCo](https://github.com/verl-project/verl-SpeCo). Online drafter adaptation raises mean acceptance length to **3.73** tokens, yielding a **2.3×** rollout speedup over autoregressive decoding and cutting end-to-end RL step time by **50%** (**2.0×** speedup). See [Online Speculative Co-Training](../recipes/multi-scenario.md#online-speculative-co-training-verl-speco).

![Online speculative co-training with verl-SpeCo](../assets/spec-cotraining.png){ width="1000" }

## RL System Scaling

### Asynchronous RL Scheduling Throughput

Benchmarked on `Qwen3-Coder-MoE` across a 64-GPU pool comparing Synchronous RL, Standalone Async (`separate_async`), Colocated Async (`colocate_async`), and Hybrid Async across both single-turn math reasoning (`32K`, 1 turn) and long-horizon agent rollouts (`128K`, 200 turns):

![Training throughput speedup across math reasoning and long-horizon agent workloads](../assets/async-speedup.png){ width="680" }

- **Standalone Async**: `1.56×` on math reasoning, `2.10×` on long-horizon agent rollouts.
- **Colocated Async**: `1.56×` on math reasoning, `2.80×` on long-horizon agent rollouts (up to `3.0×` with streaming dispatch).
- **Hybrid Async**: `1.76×` on math reasoning, `2.98×` on long-horizon agent rollouts (up to `3.2×` with streaming dispatch).

See [RL Systems — Asynchronous RL Scheduling](../concepts/rl-systems.md#asynchronous-rl-scheduling) for architectural details.

### Rollout Serving: L2 KV Sharing & KVC-Aware Routing

Pairing Mooncake host-DRAM L2 KV caching with Uni-Agent's [Agent Aware Router](../concepts/agent-aware-router.md) eliminates multi-turn KV eviction thrashing and balances tail drain across replicas:

![Rollout replica load during tail drain: Sticky vs KVC-Aware routing with Mooncake](../assets/routing-load-heatmap.png){ width="680" }

KVC-aware routing drains all 16 replicas evenly, cutting the P100 rollout tail barrier from **280.3 min → 259.3 min** (`-21.0 min`) and improving rollout serving throughput by **1.35×**.

## Reproduce

Start from the [Recipes Guide](../recipes/index.md) or [Run Agent RL Training](../quickstart/rl-training.md). For every published result, retain:

- The exact launch script, Hydra overrides, and Task Config.
- Model, optimizer, parallelism, and rollout configuration.
- Dataset preprocessing revision and validation split definition.
- Hardware topology, training engine, and inference engine versions.
- Reward, validation, staleness, KL, response length, and turn curves.
- Uni-Agent and `verl` commit hashes.
