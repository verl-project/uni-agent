# Online DSpark Co-Training with Uni-Agent and SpeCo

This recipe trains Qwen3.8-27B to solve SWE-reBench tasks through
Claude Code. It pairs Uni-Agent with [SpeCo](https://github.com/verl-project/verl-SpeCo),
a veRL extension that trains a draft model alongside the policy.

## Why combine SpeCo and Uni-Agent?

**Uni-Agent turns agent interactions into training data.** As Claude Code
edits files and runs tests, Uni-Agent records the actions and tool results
in a rollout trajectory and marks which tokens the policy generated.
Group Relative Policy Optimization (GRPO) compares rewards across attempts
at the same task to update the policy.

**SpeCo speeds up generation within each rollout.** The policy can generate
tens of thousands of tokens across a single attempt. With speculative
decoding, a smaller DSpark model proposes several tokens at a time, and
the policy verifies them in one forward pass.

**Online co-training helps sustain that speedup.** GRPO updates change
the policy's next-token distribution, so the policy may reject more
proposals from a fixed draft model. This reduces **mean acceptance length**,
the average number of output tokens per verification round. The policy
then needs more forward passes to generate the same amount of text.
SpeCo uses hidden states from recent rollouts to train DSpark and sends
the updated weights to vLLM.

## Results

**Qwen3.8-27B · 8K prompt limit · 64K response limit · 2 nodes × 16 Ascend NPUs**

Each of four historical runs covered 100 RL steps with 12 prompts per step
and four responses per prompt. The two online runs achieved the following
speedups over each baseline.

| Baseline | Rollout speedup | End-to-end speedup |
| --- | ---: | ---: |
| No draft | **2.16–2.58×** | **1.84–1.91×** |
| Fixed DSpark | **1.23–1.47×** | **1.19–1.23×** |

![Mean acceptance length, rollout time, end-to-end step time and training reward](benchmark-two-node.png)

Exp. 1 (green) used the original online training implementation. Exp. 2
(purple) used Ray prefetch, as does this recipe. Shading spans the two
trailing means, each computed over up to ten steps.

| Run | Mean response length (tokens) | Mean acceptance length | Response tokens/s/NPU | Total tokens/s (cluster) | Rollout (min/step) | End-to-end (min/step) | Training reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No draft | 41,882 | — | 31.72 | 1,063 | 34.12 | 38.05 | 0.651 |
| Fixed DSpark | 49,179 | 2.808 | 65.16 | 2,168 | 19.48 | 24.46 | 0.618 |
| **Online Co-Training (Exp. 1)** | 36,050 | 3.188 | **71.55** | 2,420 | **13.24** | **19.87** | 0.650 |
| Online Co-Training (Exp. 2) | 38,875 | 3.021 | 65.83 | 2,214 | 15.81 | 20.63 | 0.636 |

Speedup is the baseline mean time divided by the online run's mean time.
Response lengths varied across runs. Cluster throughput includes prompt and
response tokens. Acceptance length includes the target token per verification round.

## Requirements

- Two Ray nodes with 16 available Ascend NPUs each, a shared working directory
  and writable node-local `/tmp` and `/dev/shm`.
- Linux, Bash, Git and the same Python 3.10–3.12 environment on both nodes.
  Install the [Uni-Agent training dependencies](https://github.com/verl-project/uni-agent/blob/be33f0fa1fc684546bcb7267afd84d234b0bee69/docs/source/quickstart/installation.md),
  torch-npu, Megatron, TransferQueue and a vLLM-Ascend build with native DSpark
  support in Model Runner V2 (MRV2). See [SpeCo runtime compatibility](https://github.com/verl-project/verl-SpeCo/blob/325914d7f05e7952b079843777d949cf41c4879a/docs/usage.md#runtime-compatibility).
- A [Claude Code SWE task configuration](https://github.com/verl-project/uni-agent/blob/be33f0fa1fc684546bcb7267afd84d234b0bee69/examples/claude_code_swe_task/README.md)
  and a private [Ray runtime environment YAML](https://github.com/verl-project/uni-agent/blob/be33f0fa1fc684546bcb7267afd84d234b0bee69/docs/source/quickstart/installation.md#ray-runtime-environments)
  with [OpenYuanrong sandbox access](https://github.com/verl-project/uni-agent/blob/be33f0fa1fc684546bcb7267afd84d234b0bee69/docs/source/quickstart/launch-sandbox.md#L224-L277).

## 1. Set up the pinned sources

On the Ray head, start in the extracted ZIP directory or the Uni-Agent
repository root containing `examples/speco/run_train.sh`. Run all commands in the same Bash
session so the launcher can use the staged checkout paths. Replace `/path/to/shared/speco` with a writable
directory mounted at the same absolute path on both nodes. The commands
below put the source checkouts, model weights, datasets and run outputs there.

The launcher pins [SpeCo `325914d7f05e7952b079843777d949cf41c4879a`](https://github.com/verl-project/verl-SpeCo/commit/325914d7f05e7952b079843777d949cf41c4879a).
The session bridge edits the staged Uni-Agent and veRL sources to associate
rollout requests with training trajectories. The commands switch to the
staged checkout so Python imports those edits.

```bash
set -euo pipefail
export WORK_DIR=/path/to/shared/speco  # absolute path shared by both nodes
export UNI_AGENT_ROOT="$WORK_DIR/uni-agent-runtime"
export SPECO_ROOT="$WORK_DIR/verl-SpeCo-runtime"
export VERL_SPECO_UPSTREAM_ROOT="$UNI_AGENT_ROOT/verl"
mkdir -p "$WORK_DIR"

git init "$UNI_AGENT_ROOT"
git -C "$UNI_AGENT_ROOT" fetch --depth 1 https://github.com/verl-project/uni-agent.git \
    be33f0fa1fc684546bcb7267afd84d234b0bee69
git -C "$UNI_AGENT_ROOT" checkout --detach FETCH_HEAD
git -C "$UNI_AGENT_ROOT" submodule update --init --depth 1 verl
test "$(git -C "$VERL_SPECO_UPSTREAM_ROOT" rev-parse HEAD)" = 2bc6ac46043e31855cea194236ff7548c91817c8

export RECIPE_SCRIPT="$PWD/examples/speco/run_train.sh"
speco_commit=$(bash "$RECIPE_SCRIPT" revision)
git init "$SPECO_ROOT"
git -C "$SPECO_ROOT" fetch --depth 1 https://github.com/verl-project/verl-SpeCo.git "$speco_commit"
git -C "$SPECO_ROOT" checkout --detach "$speco_commit"

export PYTHONPATH="$SPECO_ROOT:$UNI_AGENT_ROOT:$VERL_SPECO_UPSTREAM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$UNI_AGENT_ROOT"
python3 -m verl_speco.integration.uni_agent_rollout_bridge \
    --uni-agent "$UNI_AGENT_ROOT/uni_agent" --verl "$VERL_SPECO_UPSTREAM_ROOT/verl"
```

## 2. Prepare the checkpoints and datasets

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
and the Python `datasets` package. If you already have the pinned checkpoints,
set `MODEL_PATH` and `draft_source` to absolute paths available on both nodes
and skip the two `hf download` commands.

- `MODEL_PATH` holds the Qwen policy that GRPO updates.
- `draft_source` holds the original RadixArk DSpark v2 checkpoint. The Python
  block creates `DRAFTER_PATH` with the architecture name vLLM expects
  (`Qwen3DSparkModel`). Keep the source directory available on both nodes
  because the new directory links to its weights.
- The preprocessors write SWE-reBench training tasks to `TRAIN_FILE` and
  SWE-bench Verified tasks to `VAL_FILE`. The launcher checks both paths
  even when validation is disabled.

```bash
export MODEL_PATH="${MODEL_PATH:-$WORK_DIR/models/Qwen3.8-27B}"
draft_source="${draft_source:-$WORK_DIR/models/Qwen3.8-27B-DSpark-v2}"
export DRAFTER_PATH="${draft_source}-vllm"

hf download Qwen/Qwen3.8-27B \
    --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir "$MODEL_PATH"
hf download RadixArk/Qwen3.8-27B-DSpark \
    --revision b9a5dbdf03bc999c6c73c426b19c2d9041cea393 --local-dir "$draft_source"

python3 - "$draft_source" "$DRAFTER_PATH" <<'PY'
import json
import sys
from pathlib import Path

source = Path(sys.argv[1]).resolve(strict=True)
alias = Path(sys.argv[2])
config = json.loads((source / "config.json").read_text(encoding="utf-8"))
if config["architectures"] != ["DSparkDraftModel"]:
    raise SystemExit("Expected the RadixArk DSpark v2 source config")
files = [source / name for name in ("model.safetensors", "dflash.py", "dspark.py")]
for file in files:
    if not file.is_file():
        raise SystemExit(f"Missing checkpoint file: {file}")

alias.mkdir(exist_ok=True)
for file in files:
    link = alias / file.name
    if link.is_symlink() and link.resolve() == file:
        continue
    link.symlink_to(file)
config["architectures"] = ["Qwen3DSparkModel"]
(alias / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

data_dir="$WORK_DIR/data/full"
python3 -m uni_agent.tasks.swe_rebench.preprocess --local-save-dir "$data_dir"
python3 -m uni_agent.tasks.swe_bench.preprocess --local-save-dir "$data_dir"
export TRAIN_FILE="$data_dir/swe_rebench_filtered.parquet"
export VAL_FILE="$data_dir/swe_bench_verified.parquet"
```

## 3. Launch training

Use the files prepared under [Requirements](#requirements). Point `TASK_CONFIG`
to the Claude Code task YAML and `RUNTIME_ENV` to the private Ray runtime
YAML. Replace `cc-speco` with your assigned sandbox prefix. If the runtime
YAML also sets `SANDBOX_NAME_PREFIX`, the two values must match.

Choose a fresh `OUTPUT_DIR` for each run. Submit once from the Ray head
using its dashboard address.

```bash
export TASK_CONFIG="${TASK_CONFIG:-$WORK_DIR/task.yaml}"
export RUNTIME_ENV="${RUNTIME_ENV:-$WORK_DIR/ray-runtime.yaml}"
export OUTPUT_DIR="$WORK_DIR/runs/formal"
export SANDBOX_NAME_PREFIX=cc-speco  # use your assigned sandbox prefix
export RAY_API_SERVER_ADDRESS=http://127.0.0.1:8265
bash "$RECIPE_SCRIPT" run
```

By default, the actor uses 4-way tensor parallelism and 2-way context
parallelism in a single pipeline stage. Each vLLM rollout replica uses
4-way tensor parallelism. Each of the 100 RL steps samples 12 tasks with
four attempts per task. The prompt and response limits are 8,000 and
64,000 tokens, respectively.

Set `TOTAL_TRAINING_STEPS` to change the run length. Validation and checkpoint
saving are disabled by default. Set `TEST_FREQ` and `SAVE_FREQ` to positive
step intervals to enable them individually.

## 4. Monitor online co-training

Use the Ray driver logs to follow draft training and the vLLM worker logs
to confirm that both nodes use the new weights. Individual task traces are
under `$OUTPUT_DIR/agent-logs`.

| What to check | What to look for |
| --- | --- |
| Data collection | Check that `drafter/rollout_hidden_collected` is positive. It counts samples collected from rollout windows. |
| Draft update | SpeCo attempts an update every two steps. With a full eligible batch, look for `drafter/trained=1` and `drafter/published=1`. |
| Draft use | After the first publication, look for `draft_revision=1` in subsequent rollout logs on both nodes. |

If an update is skipped, check how many samples were collected and whether
enough passed verification to form a full batch. If publication succeeds
but generation stays slow, check the draft revision on each node before
comparing acceptance lengths.

To assess the overall benefit, compare response tokens
per second per NPU and end-to-end step time alongside response length and
task reward. Time spent running tools and tests also contributes to rollout time.
