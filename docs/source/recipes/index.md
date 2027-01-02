# Recipes

!!! note "verl version scope for example launch scripts"
    Core `uni_agent` modules track the pinned `verl` `main` submodule (`be6529b`). Checked-in training shell scripts under `examples/`, as well as `examples/multi_policy/` and `uni_agent/agent_aware_router/`, currently target `verl <= release/v0.10.0` (`6ae5e92`). When launching those training scripts on `verl` `main`, replace `num_warmup_batches` with `watermark_batches` (`verl#8203`) and set `use_remove_padding=True` (`verl#9077`).

Because Uni-Agent decouples **what problem is solved** (`Task`), **how it is solved** (`Agent` / Harness), **where it executes** (`Sandbox`), and **how the policy trains** (Engine / Hardware), recipes can recombine all four axes declaratively without modifying runner or training code.

For example:

- The same **SWE-reBench 1,150** training task pairs with white-box Custom ReAct (`Qwen3-Coder-30B-A3B`), black-box Claude Code (`Qwen3.5-4B`), and black-box DeepSeek Harness (`Qwen3.5-9B`).
- The same **Custom ReAct** loop moves from software engineering to multimodal active perception simply by swapping its toolbox for an image-cropping tool (`DeepEyes`).
- Unmodified **Claude Code** drives both SWE issue resolution and Ascend Triton kernel synthesis (`DrKernel`).

## End-to-End Agent RL Recipes

| Scenario | Model | Harness | Engine / Hardware | Evaluation | Before → After (Δ) | Entry Point |
| --- | --- | --- | --- | --- | :---: | --- |
| SWE | Qwen3-Coder-30B-A3B | Custom ReAct | Megatron / NVIDIA | SWE-Verified | 47.8% → **55.4%** (**+7.6**) | [Quickstart RL](../quickstart/rl-training.md#case-1-react-agent-rl) |
| SWE | Qwen3-Coder-30B-A3B | Custom ReAct | Megatron / AMD ROCm | SWE-Verified | 47.8% → **53.4%** (**+5.6**) | [AMD Training Guide](../quickstart/amd-training.md) |
| SWE | Qwen3.5-4B | Claude Code | VeOmni / NVIDIA | SWE-Verified | 46.6% → **59.0%** (**+12.4**) | [`examples/claude_code_swe_task/`](https://github.com/verl-project/uni-agent/tree/main/examples/claude_code_swe_task) |
| SWE | Qwen3.5-9B | DeepSeek Harness | Megatron / Ascend | SWE-Verified | 53.6% → **59.4%** (**+5.8**) | [DeepSeek Harness RL](../quickstart/rl-training.md#case-4-deepseek-harness-rl) |
| Multimodal | Qwen3.5-4B | Custom ReAct | FSDP2 / Ascend | DeepEyes Val | 50.0% → **79.2%** (**+29.2**) | [DeepEyes](multi-scenario.md#multimodal-active-perception-deepeyes) |
| Kernel | Qwen3.6-35B | Claude Code | Megatron / GPU+NPU | DrKernel Val | 20.3 → **36.9** (**+16.6**) | [Ascend Triton Kernel](multi-scenario.md#ascend-triton-kernel-optimization-drkernel) |
| Long-Ctx | Qwen3-4B | MemAgent | FSDP2 / NVIDIA | HotpotQA 8K–1M | 53.5 → **58.0** (**+4.5**) | [MemAgent](multi-scenario.md#ultra-long-context-reasoning-memagent) |

## Emerging RL Paradigms

- **[Multi-Policy Multi-Agent RL (MARL)](multi-policy-marl.md)**: Train multiple independent or shared policies on unmodified external multi-agent systems (`Search-MAS`, 3× `Qwen3-4B`: `5.0% → 35.0%`, `3.6×` async speedup).
- **[Online Speculative Co-Training (`verl-SpeCo`)](multi-scenario.md#online-speculative-co-training-verl-speco)**: Co-train and hot-update a speculative drafter online during RL rollouts (`2.3×` rollout speedup, `2.0×` faster end-to-end steps).

## Additional Harness & Infrastructure Recipes

- **In-Sandbox Black-Box Coding Harnesses**: [`mini_swe_agent`](https://github.com/verl-project/uni-agent/tree/main/examples/mini_swe_agent), [`codex_swe_task`](https://github.com/verl-project/uni-agent/tree/main/examples/blackbox_recipes/codex_swe_task), [`hermes_swe_task`](https://github.com/verl-project/uni-agent/tree/main/examples/blackbox_recipes/hermes_swe_task), and [`openclaw_swe_task`](https://github.com/verl-project/uni-agent/tree/main/examples/blackbox_recipes/openclaw_swe_task). See [Multi-Scenario & Harnesses](multi-scenario.md#additional-black-box-coding-harnesses).
- **Agent-Aware Router & Mooncake L2 KV Store**: [`examples/agent_aware_router/`](https://github.com/verl-project/uni-agent/tree/main/examples/agent_aware_router) and [`examples/agent_aware_router/mooncake_store/`](https://github.com/verl-project/uni-agent/tree/main/examples/agent_aware_router/mooncake_store).
- **Custom Trajectory Selectors**: [`examples/quickstart/trajectory_selectors/`](https://github.com/verl-project/uni-agent/tree/main/examples/quickstart/trajectory_selectors) and [`examples/multi_policy/trajectory_selectors/`](https://github.com/verl-project/uni-agent/tree/main/examples/multi_policy/trajectory_selectors).
- **Local Gateway Debugging**: [`examples/gateway/`](https://github.com/verl-project/uni-agent/tree/main/examples/gateway) (`debug_launcher.py`).
