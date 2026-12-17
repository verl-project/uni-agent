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
examples/blackbox_recipes/cline_swe_task/build_tool.sh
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
  --task-config examples/blackbox_recipes/cline_swe_task/task_config_cline.yaml \
  --limit 1 --n 1 --concurrency 1
```

For RL, use SWE-reBench (`swe_rebench`) for training and SWE-bench Verified
(`swe_bench`) for validation. Both tasks use the same Cline tool image and
select the verifier by task name. Set the model and cluster variables required
by the shared launcher.

```bash
TASK_CONFIG=examples/blackbox_recipes/cline_swe_task/task_config_cline.yaml \
TRAIN_FILE="$HOME/data/swe_agent/swe_rebench_filtered.parquet" \
TEST_FILE="$HOME/data/swe_agent/swe_bench_verified.parquet" \
CONCURRENCY=1 bash examples/quickstart/training/train_qwen3_moe.sh
```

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
edits a source file in that repository and checks both the reward and recorded
model trajectory. Set `UNI_AGENT_GATEWAY_BIND_ADDRESS` to a host interface
reachable from Docker when the default Ray node address is unsuitable.

```bash
python -m pytest -q tests/uni_agent/agents/test_cline_agent.py
CLINE_SMOKE_PARQUET=~/data/swe_agent/swe_rebench_filtered.parquet \
  python -m pytest -q tests/uni_agent/agents/test_cline_docker_smoke.py
```
