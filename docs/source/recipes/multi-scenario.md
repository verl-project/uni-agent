# Multi-Scenario & Harness Recipes

Beyond software engineering quickstarts ([NVIDIA](../quickstart/rl-training.md), [AMD ROCm](../quickstart/amd-training.md), and [Ascend NPU](../quickstart/npu-training.md)), Uni-Agent includes runnable recipes across multimodal perception, kernel optimization, ultra-long-context reasoning, additional black-box harnesses, and online speculative co-training.

---

## Multimodal Active Perception (DeepEyes)

- **Recipe**: [`examples/deepeyes/`](https://github.com/verl-project/uni-agent/tree/main/examples/deepeyes)
- **Task & Agent**: `deepeyes` (`Qwen3.5-4B`, white-box ReAct loop with `ImageZoomInTool`)
- **Dataset**: [`ChenShawn/DeepEyes-Datasets-47k`](https://huggingface.co/datasets/ChenShawn/DeepEyes-Datasets-47k) (visual-toolbox split)
- **Reward**: OpenAI-compatible LLM Judge evaluating semantic answer equivalence
- **Result**: Lifts `Qwen3.5-4B` validation accuracy on the fixed 48-sample DeepEyes validation split from **50.0% → 79.2%** (**+29.2 pts**), with training reward climbing from `0.97 → 1.80` on FSDP2 / Ascend.

```bash
# 1. Preprocess dataset
python -m uni_agent.tasks.deepeyes.preprocess --local-save-dir /path/to/deepeyes-data

# 2. Launch training (with an OpenAI-compatible Judge running at LLM_AS_A_JUDGE_BASE)
MODEL_PATH=/path/to/Qwen3.5-4B \
TRAIN_FILE=/path/to/deepeyes-data/train.parquet \
VAL_FILE=/path/to/deepeyes-data/val.parquet \
LLM_AS_A_JUDGE_BASE=http://127.0.0.1:18901/v1 \
LLM_AS_A_JUDGE_MODEL=Qwen3.5-4B \
bash examples/deepeyes/train_deepeyes.sh
```

---

## Ascend Triton Kernel Optimization (DrKernel)

- **Recipe**: [`examples/claude_code_kernel_task/`](https://github.com/verl-project/uni-agent/tree/main/examples/claude_code_kernel_task)
- **Task & Agent**: `npu_triton_kernel` + unmodified black-box `claude_code` (`Qwen3.6-35B`)
- **Dataset**: [`AhNr/dr-kernel-RL`](https://huggingface.co/datasets/AhNr/dr-kernel-RL)
- **Execution Topology**: Hybrid cross-cluster setup—Megatron policy training runs on GPUs while Triton operator verification runs on remote Ascend NPU Docker hosts via SSH with per-device lock pools.
- **Reward**: Composite score combining AST check, compilation, NPU numerical correctness, and latency speedup, paired with a best-prefix trajectory postprocessor.
- **Result**: Lifts held-out DrKernel validation score from **20.3 → 36.9** (**+16.6**) over 30 steps.

See [`examples/claude_code_kernel_task/README.md`](https://github.com/verl-project/uni-agent/blob/main/examples/claude_code_kernel_task/README.md) for NPU host image builds, device lock setup, preprocessing, and launch commands.

---

## Ultra-Long-Context Reasoning (MemAgent)

- **Recipe**: [`examples/mem_agent/`](https://github.com/verl-project/uni-agent/tree/main/examples/mem_agent)
- **Task & Agent**: `hotpotqa` + white-box `mem_agent` (`Qwen3-4B`)
- **Dataset**: [`BytedTsinghua-SIA/hotpotqa`](https://huggingface.co/datasets/BytedTsinghua-SIA/hotpotqa) (32K train split; evaluated across 8 context lengths from `8K` to `1M`)
- **Workflow**: Reads long documents in token-bounded chunks, resets context per chunk while carrying a compact memory state forward, and answers from the final memory using FSDP2 / NVIDIA (`separate_async`).
- **Result**: Lifts the 8K–1M HotpotQA macro score (`mean_boxed_answer_token_lcs`) from **53.5 → 58.0** (**+4.5**).

```bash
CONDA_ENV_DIR=/path/to/conda/env \
MODEL_PATH=/path/to/Qwen3-4B \
GPU_IDS=0,1,2,3,4,5,6,7 \
EXPERIMENT_NAME=mem_agent_qwen3_4b_hotpotqa_32k \
bash ./examples/mem_agent/train_mem_agent.sh
```

---

## Additional Black-Box Coding Harnesses

Uni-Agent ships sidecar tool-image builds and Task Configs for running unmodified external coding harnesses inside isolated sandboxes (with `image_mounts` and optional reverse tunnels):

| Harness | Mode | Model Protocol | Recipe Directory |
| --- | --- | --- | --- |
| **Claude Code** | Training & Inference | Anthropic Messages | [`examples/claude_code_swe_task/`](https://github.com/verl-project/uni-agent/tree/main/examples/claude_code_swe_task) |
| **DeepSeek Harness (`dsh`)** | Training & Inference | OpenAI Chat Completions | [`examples/deepseek_harness/`](https://github.com/verl-project/uni-agent/tree/main/examples/deepseek_harness) |
| **mini-SWE-agent** | Training & Inference | OpenAI Chat Completions | [`examples/mini_swe_agent/`](https://github.com/verl-project/uni-agent/tree/main/examples/mini_swe_agent) |
| **Codex CLI** | Inference | OpenAI Responses | [`examples/blackbox_recipes/codex_swe_task/`](https://github.com/verl-project/uni-agent/tree/main/examples/blackbox_recipes/codex_swe_task) |
| **Hermes Agent** | Inference | OpenAI Chat Completions | [`examples/blackbox_recipes/hermes_swe_task/`](https://github.com/verl-project/uni-agent/tree/main/examples/blackbox_recipes/hermes_swe_task) |
| **OpenClaw CLI** | Inference | OpenAI Chat Completions | [`examples/blackbox_recipes/openclaw_swe_task/`](https://github.com/verl-project/uni-agent/tree/main/examples/blackbox_recipes/openclaw_swe_task) |

---

## Online Speculative Co-Training (`verl-SpeCo`)

Because long-horizon agent rollouts are heavily decode-bound, speculative decoding can substantially accelerate trajectory collection. Keeping a static drafter frozen during RL, however, causes policy–drafter drift as the target policy adapts.

Uni-Agent integrates [**verl-SpeCo**](https://github.com/verl-project/verl-SpeCo), a non-intrusive extension of `verl` that runs an online **collect → train → publish** loop: reusing rollout trajectories and target-policy features to adapt the speculative drafter online and hot-updating drafter weights on rollout engines at safe sync points without restarting the RL job.

![Online speculative co-training with verl-SpeCo on Qwen3.8-27B (8K prompt, 64K response, 100 RL steps)](../assets/spec-cotraining.png){ width="960" }

On `Qwen3.8-27B` (`8K` prompt, `64K` response over 100 RL steps), online speculative co-training:

- Lifts mean accepted tokens per verification round from `~2.8` (fixed drafter) to a peak of **3.73** tokens.
- Delivers a **2.3×** rollout speedup over autoregressive decoding (**1.25×** over a fixed drafter).
- Cuts end-to-end RL step time by **50%** (**2.0×** speedup over baseline; **20%** faster than fixed draft) while preserving matched reward convergence and producing a post-RL drafter already aligned with the final policy.
