# Cline GUI on SWE-reBench

Run the public Cline extension in the task sandbox's editor. Each dataset
row selects the repository image, commit and verifier. The Docker provider
mounts a separate tool image at `/opt/cline`. It contains Cline 3.32.7,
code-server 4.104.2 and a headless Chromium GUI driver for Linux amd64.
Both the editor and verifier use the same `/testbed` checkout.

## Prepare the tools and data

Run from the repository root on a Docker daemon with containerd image storage
and support for `--mount type=image`. Build the tool image on each worker
daemon, or publish it to a registry accessible to the workers and set
`sandbox.image_mounts[0].image` in the recipe YAML.

```bash
examples/cline_swe_task/build_tool.sh
python -m uni_agent.tasks.swe_rebench.preprocess --local-save-dir ~/data/swe_agent
python -m uni_agent.tasks.swe_bench.preprocess --local-save-dir ~/data/swe_agent
```

## Run one episode

Use the UniAgent inference environment with the SWE-bench extra and a model
checkpoint. The Gateway address advertised to the sandbox must be reachable
from the container network.

```bash
python examples/inference/parallel_infer_verl.py \
  --data-path ~/data/swe_agent/swe_rebench_filtered.parquet \
  --model-path "$MODEL_PATH" \
  --task-config examples/cline_swe_task/task_config_cline.yaml \
  --limit 1 --n 1 --concurrency 1
```

## Train with the Cline rubric

Use a Ray cluster with Docker access on the task workers. Each task worker
needs Linux amd64 containers and a route from the task container to the
Gateway. Make the model, data and checkpoint paths accessible across nodes.
For a preinstalled Uni-Agent, verl, Megatron, vLLM and SWE-bench environment,
run the driver from a shared checkout with the verl submodule initialized.
The default `RAY_SUBMIT_MODE=local` connects to an existing cluster.

```bash
export MODEL_PATH="$HOME/models/Qwen3.6-35B-A3B"
export TRAIN_DATA="$HOME/data/swe_agent/swe_rebench_filtered.parquet"
export VAL_DATA="$HOME/data/swe_agent/swe_bench_verified.parquet"
bash examples/cline_swe_task/run_train.sh --cfg job  # inspect without launching
bash examples/cline_swe_task/run_train.sh
```

For Ray Jobs on GPU clusters, set `RAY_SUBMIT_MODE=job` and `RAY_ADDRESS`
to the dashboard URL. This mode ships the checkout and uses the project's
locked uv environment. Set `CKPTS_DIR` and `AGENT_LOG_DIR` to persistent storage.

The launcher runs GRPO with separate asynchronous training and rollout pools.
Adjust the following environment variables for the model and cluster.

| Setting | Defaults |
| --- | --- |
| Megatron training | `NNODES=8`, `N_GPUS_PER_NODE=8`, `TRAIN_TP=4`, `TRAIN_PP=4`, `TRAIN_CP=4`, `TRAIN_EP=8` |
| vLLM rollouts | `ROLLOUT_NNODES=2`, `ROLLOUT_NGPUS_PER_NODE=8`, `GEN_TP=2` |
| Sampling | `TRAIN_BATCH_SIZE=10` prompts, `N=8` rollouts per prompt, `MAX_CONCURRENT_SESSIONS=256` |
| Token limits | `PROMPT_LENGTH=13000`, `RESPONSE_LENGTH=243000` |
| Schedule | `TOTAL_EPOCHS=1`, `SAVE_FREQ=10`, `TEST_FREQ=10`, `VAL_BEFORE_TRAIN=False` |

The model must support the combined sequence length. Lower the session cap
to match Docker capacity. Set `TOOL_PARSER` to match the model's chat template.
The default device is CUDA. For an existing Ascend environment use the local
driver with `DEVICE=npu` and a compatible Megatron and vLLM installation.
Additional Hydra overrides can be passed on the command line.

### Scoring

The stock SWE-reBench verifier runs once per episode. The launcher's
`reward.custom_reward_function` loads [compute_score](custom_reward.py) from
the recipe. For rows produced by the SWE-reBench preprocessor
(`nebius/SWE-rebench`), it grades the two groups in the verifier's test report.

| Test group | All reported tests pass | Any failure | Empty group |
| --- | ---: | ---: | ---: |
| `FAIL_TO_PASS` (fix) | +1.0 | −1.0 | 0 |
| `PASS_TO_PASS` (regression) | +0.5 | −0.5 | 0 |

The training score is `max(-1.0, fix + regression)`, with a maximum of 1.5.
A missing test output block scores −1.0. The shared verifier supplies one
report for both groups, so the rubric cannot distinguish per-group timeouts.
The original binary `acc` is preserved. Unfinished episodes are masked from
the loss. SWE-bench Verified validation and standalone inference retain the
stock binary reward.

## What runs in each rollout

The adapter invokes the mounted driver with the user prompt in a temporary
file. The driver opens a fresh editor profile and configures Cline's OpenAI
Compatible provider with the session endpoint, API key and model. It submits
the prompt in Act mode and approves repository edits, shell commands and
browser launches inside the task sandbox. The UniAgent Gateway records
Cline's model calls.

The driver waits for the current task's final `ask: completion_result` record.
An intermediate result displayed by the plugin can still be followed by a
command approval and execution. On completion the driver closes the editor
and browser and returns the Cline task ID. A driver error propagates to the
runner.

A timeout reports an unfinished episode. If Cline logged a shell integration
warning anywhere in the task, the driver cannot confirm command exit and
reports an unfinished episode with `command_exit_unknown`. The stock
SWE-reBench task evaluates the workspace in either case.

## Tests

The CPU tests require Node.js 22 and run the GUI driver tests through pytest
without launching an editor. Agent tests use the Local backend with a stand-in
driver. The opt-in Docker test uses the real extension and verifier with two
scripted Gateway responses.
Supply processed SWE-reBench parquet containing `NOhs__dkey-18`; the fixture
edits a source file and checks the binary result, rubric score and recorded
model trajectory. Set `UNI_AGENT_GATEWAY_BIND_ADDRESS` to a host interface
reachable from Docker when the default Ray node address is unsuitable.

```bash
python -m pytest -q tests/uni_agent/agents/test_cline_{agent,training}.py
CLINE_SMOKE_PARQUET=~/data/swe_agent/swe_rebench_filtered.parquet \
  python -m pytest -q tests/uni_agent/agents/test_cline_docker_smoke.py
```
