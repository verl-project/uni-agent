# DeepSeek-V4-Flash-0731 Inference & RL Recipe (Harbor + E2B)

End-to-end recipe for running and training **DeepSeek-V4-Flash-0731** on
[DeepSWE v1.1](https://github.com/datacurve-ai/deep-swe) (113 tasks) and
[MiMo V2.6 Code + Terminal](https://huggingface.co/datasets/dyyyyyyyy/mimo-v26-rl-oss-code-terminal-harbor)
(2,762 tasks) with **mini-swe-agent 2.4.6** and **Claude Code 2.1.148** through Harbor and self-hosted E2B:

- **Standalone inference (`run_infer.sh`)**: 1 node × 8 NVIDIA B200 GPUs (vLLM `TP=4`, 2 replicas).
- **GRPO RL training (`run_train.sh`)**: 8 nodes × 8 NVIDIA B200 GPUs = **64 GPUs** (`colocate_async`, VeOmni FSDP2 + Ulysses `SP=4` + `EP=8` + TileLang DSA/mHC + FP8 blockwise QAT, paired with vLLM `TP=4, EP=4` at `gpu_memory_utilization=0.7`, 16 rollout replicas, 163,840-token context, and 1,024 concurrent E2B sessions). *(To scale up to 16 nodes / 128 GPUs, simply export `NNODES=16`.)*

---

## 1. Cluster, Storage & Network Prerequisites

Verify the following infrastructure requirements before provisioning containers:

### Compute & Interconnect
- **Training cluster**: 8 nodes × 8 NVIDIA B200 GPUs (64 GPUs total; SM90+ required for DeepSeek-V4 TileLang DSA, mHC, and FP8 QAT kernels).
- **Host memory**: `DeepSeek-V4-Flash-0731` (~304B total parameters) trains with VeOmni FSDP2 CPU offload (`enable_fsdp_offload=True`) and stream-based async activation offload (`enable_async_activation_offload=True`). Full-parameter FP32 master weights + AdamW states total **~3.5 TiB** across the cluster (~450 GiB per node across 8 nodes), plus async offloaded Hyper-Connection activations; provision **≥1.2 TiB host RAM per node** (standard 8×B200 hosts provide ~1.3–1.5 TiB) and RDMA (InfiniBand / RoCE) across all 8 nodes.
- **Inference-only**: 1 node × 8 NVIDIA B200 GPUs.

### Shared Storage Layout
Mount shared storage at identical absolute paths across **all 8 nodes** (examples below use `/data` for weights/datasets/outputs and `/workspace` for repositories):
- `/data/models/DeepSeek-V4-Flash-0731`: model checkpoint (~156 GiB).
- `/data/dataset/...`: offline DeepSWE v1.1 and MiMo V2.6 Harbor task directories plus generated Parquet files. **`prepare_data.py` embeds absolute `task_path`s inside the Parquet rows**, so every Ray node must mount the task directories at the exact same path.
- `/data/outputs`: shared output root for agent trajectory logs and checkpoints. By default `run_train.sh` saves `model`, `optimizer`, `extra`, and `hf_model` (`actor/huggingface/`) **every 10 steps** (`SAVE_FREQ=10`) and retains **all** saved checkpoints (`max_actor_ckpt_to_keep=null`). Each saved checkpoint is **~3.65 TiB** (~3.5 TiB sharded training state + ~156 GiB exported FP8/FP4 HuggingFace weights), so 50 checkpoints across 500 steps require **~180+ TiB** on shared storage *(if storage is bounded, pass `trainer.max_actor_ckpt_to_keep=<K>`, increase `SAVE_FREQ`, or override `'actor_rollout_ref.actor.checkpoint.save_contents=[hf_model]' trainer.resume_mode=disable` for ~156 GiB per checkpoint)*.

### Network & Self-Hosted E2B Connectivity
1. **GPU node ↔ GPU node**: Containers run with `--network host --ipc host` so Ray (`6379` + worker ports), NCCL/RDMA, and vLLM collectives communicate directly.
2. **All 8 GPU nodes → E2B endpoints**: Harbor CLI processes spawn across Ray workers on all nodes and connect to `E2B_API_URL` and `E2B_SANDBOX_URL` (up to `CONCURRENCY=1024` in-flight trials).
3. **E2B sandboxes → All 8 GPU nodes (Gateway callbacks)**: During rollouts, 16 `_GatewayActor` instances listen on dynamic TCP ports across the GPU nodes' cluster IPs. `HarborTask` automatically passes `--allow-agent-host <gateway-ip>` so agent-phase `no-network` sandboxes allowlist the Gateway host, **provided your E2B sandbox network routes TCP traffic back to all 8 GPU nodes** *(if sandboxes reach a different NIC IP than Ray's `--node-ip-address`, export `UNI_AGENT_GATEWAY_BIND_ADDRESS=<sandbox-reachable-ip>` before `ray start`)*.
4. **E2B sandboxes → Outbound package mirrors**: Harbor's setup and verification phases use `public` network mode and install `mini-swe-agent==2.4.6` (`astral.sh`, PyPI) and `claude-code==2.1.148` (`downloads.claude.ai`). Ensure sandbox DNS and egress handle up to 1,024 concurrent trials without throttling.

---

## 2. Container & Environment Setup (Every Node)

Both inference and RL training share a single unified Python 3.12 environment built on top of `verlai/verl:uv.cu130`.

### 2.1 Clone repositories on shared storage (run once if `/workspace` is shared)

```bash
mkdir -p /workspace /data

git clone -b dsv4f_recipe https://github.com/verl-project/uni-agent.git /workspace/uni-agent

git clone https://github.com/verl-project/verl.git /workspace/verl-dsv4
git -C /workspace/verl-dsv4 checkout d577845e4e5c55bf8cebb57928e01552b271440c
```

### 2.2 Start the `verlai/verl:uv.cu130` container on each node

Use the verified image digest below so every node runs the identical CUDA 13.0 / PyTorch `2.11.0+cu130` / vLLM `0.24.0` base.

> **Important**: Mount `/workspace/uni-agent` and `/workspace/verl-dsv4` individually rather than `-v /workspace:/workspace`. The image bakes `/workspace/verl` (including its offline `uv` cache and `/workspace/verl/.venv` `PATH` entry) inside the container filesystem.

```bash
IMAGE="verlai/verl@sha256:53aa78ecb8c86637d41636a21e88bdd8b18bfb9a753e812dbe321fd6f922deb5"
docker pull "${IMAGE}"

docker run -d \
  --name verl-b200 \
  --gpus all \
  --network host \
  --ipc host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --restart unless-stopped \
  -v /data:/data \
  -v /workspace/uni-agent:/workspace/uni-agent \
  -v /workspace/verl-dsv4:/workspace/verl-dsv4 \
  -w /workspace/uni-agent \
  "${IMAGE}" \
  sleep infinity
```

### 2.3 Initialize and verify the Python environment in each container

Run `examples/dsv4_rl/setup_env.sh` inside `verl-b200` on **every node** (if `/workspace` is on shared NFS/Lustre, run it on node 0 first, then on the remaining 7 nodes so each container's local `/workspace/verl/.venv` is populated):

```bash
docker exec -it verl-b200 bash /workspace/uni-agent/examples/dsv4_rl/setup_env.sh
```

`setup_env.sh` performs four steps and verifies the result:
1. Materializes `/workspace/verl/.venv` (`torch==2.11.0+cu130`, `vllm==0.24.0`, `flash-attn==2.8.3`) from the container's baked `uv` cache.
2. Ensures `/workspace/verl-dsv4` is checked out at `d577845e4e5c55bf8cebb57928e01552b271440c` (includes DeepSeek-V4 reasoning-effort/prompt-order fix `verl#8822` and vLLM `length` stop-reason fix `verl#8680`).
3. Installs `harbor[e2b] @ dba6b9de`, `veomni @ 19e3d3dd` (`--no-deps`), `transformers==5.16.0`, `tokenizers==0.23.1`, `tilelang==0.1.9`, `tile-kernels==1.0.0`, `TransferQueue==0.1.12`, plus editable `verl-dsv4` and `uni-agent`.
4. Validates GPU SM90+ capability, package versions, DeepSeek-V4 VeOmni ops (`qat_implementation=fp8_blockwise`, `mhc_implementation=tilelang`, `dsa_*_implementation=tilelang`), and (when `E2B_API_URL` is exported) E2B HTTP reachability.

To re-verify any node later without reinstalling packages:

```bash
docker exec -it \
  -e E2B_API_URL="http://<your-e2b-api-host>:<port>" \
  verl-b200 bash /workspace/uni-agent/examples/dsv4_rl/setup_env.sh --check-only
```

> **Do not invoke `uv run --frozen`** after running `setup_env.sh`: `uv run` replays `/workspace/verl/uv.lock` and will overwrite `verl`, `veomni`, `transformers`, and `TransferQueue`. Inside `verl-b200`, `/workspace/verl/.venv/bin` is already first on `PATH`, so `python`, `ray`, and `harbor` use the prepared environment directly.

---

## 3. Stage Model & Prepare Datasets Offline

Run the commands in this section once (inside `verl-b200` on node 0) with `/data` mounted on shared storage.

### 3.1 Stage model weights and raw Harbor task repositories

Place `DeepSeek-V4-Flash-0731` at `/data/models/DeepSeek-V4-Flash-0731`, then fetch the pinned dataset snapshots:

```bash
mkdir -p /data/dataset

# DeepSWE v1.1 (113 tasks, snapshot 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea)
git clone https://github.com/datacurve-ai/deep-swe.git /data/dataset/deep-swe-v1.1
git -C /data/dataset/deep-swe-v1.1 checkout 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea

# MiMo V2.6 Code + Terminal (2,762 tasks, snapshot 5c2daf06daf877894547b49ad06203dfa0e0be64)
# Using git clone + git-lfs avoids Hugging Face's per-file HTTP 429 rate limits on 2,762 task folders.
git lfs install
git clone https://huggingface.co/datasets/dyyyyyyyy/mimo-v26-rl-oss-code-terminal-harbor \
  /data/dataset/mimo-v26-rl-oss-code-terminal-harbor
git -C /data/dataset/mimo-v26-rl-oss-code-terminal-harbor checkout 5c2daf06daf877894547b49ad06203dfa0e0be64
```

This MiMo revision removes the setup hosts blocklist while keeping `network_mode = "no-network"` during agent execution (with the model Gateway host automatically allowlisted) and `public` during setup and verification.

### 3.2 Build Parquet files (`prepare_data.py`)

Run from `/workspace/uni-agent` inside `verl-b200`:

**A. Dual-harness RL training & validation Parquets** (writes `mini-swe-agent 2.4.6` + `claude-code 2.1.148`, `harbor_env=e2b`, `timeout_sec=18000` per task):

```bash
# MiMo V2.6 dual-harness training set -> 5,524 rows (2,762 tasks × 2 harnesses)
python examples/dsv4_rl/prepare_data.py \
  --task-name mimo \
  --task-root /data/dataset/mimo-v26-rl-oss-code-terminal-harbor/tasks \
  --harness '["mini-swe-agent", "claude-code"]' \
  --output /data/dataset/mimo_rl_trial.parquet

# DeepSWE v1.1 dual-harness set -> 226 rows (113 tasks × 2 harnesses; optional held-out VAL_FILE)
python examples/dsv4_rl/prepare_data.py \
  --task-name deepswe \
  --task-root /data/dataset/deep-swe-v1.1/tasks \
  --harness '["mini-swe-agent", "claude-code"]' \
  --output /data/dataset/deepswe_v11_2harness.parquet
```

*(Pass `--harness '["claude-code"]'` or `--harness '["mini-swe-agent"]'` if you want single-harness training rows.)*

**B. Plain Harbor index Parquets** (used by `run_infer.sh` and the E2B oracle preflight check):

```bash
# DeepSWE v1.1 inference index -> 113 rows
python examples/dsv4_rl/prepare_data.py \
  --task-name deepswe \
  --task-root /data/dataset/deep-swe-v1.1/tasks \
  --output /data/dataset/deepswe_v11.parquet

# MiMo V2.6 inference index -> 2,762 rows
python examples/dsv4_rl/prepare_data.py \
  --task-name mimo \
  --task-root /data/dataset/mimo-v26-rl-oss-code-terminal-harbor/tasks \
  --output /data/dataset/harbor_mimo-v26-rl-oss-code-terminal-harbor.parquet
```

---

## 4. Pre-Flight & Smoke Tests (Recommended Before Full 8-Node Run)

Run these checks inside `verl-b200` on node 0 (`docker exec -it verl-b200 bash`) to validate E2B sandboxes, verifier downloads, and Gateway callbacks before starting the 64-GPU job.

Export your E2B endpoints and model path first (use full `http://` or `https://` URLs):

```bash
export E2B_API_KEY="<your-e2b-api-key>"
export E2B_API_URL="http://<your-e2b-api-host>:<port>"
export E2B_SANDBOX_URL="http://<your-e2b-sandbox-host>:<port>"
export MODEL_PATH="/data/models/DeepSeek-V4-Flash-0731"
```

### 4.1 Verify E2B sandbox creation & verifier pipeline without GPUs (~1 min)

Runs 1 DeepSWE reference solution in E2B and scores it with the task verifier:

```bash
python examples/inference/parallel_infer_api.py \
  --data-path /data/dataset/deepswe_v11.parquet \
  --task-config examples/dsv4_rl/task_config_oracle.yaml \
  --base-url http://unused.invalid/v1 \
  --limit 1 --concurrency 1 \
  --log-dir /data/outputs/preflight/oracle/logs \
  --result-path /data/outputs/preflight/oracle/results.json
```

Expected: `results.json` reports `1` completed session with `reward = 1.0`.

### 4.2 Verify single-node model serving + Gateway + E2B callback (1×8 B200, ~5–10 min)

Ensure no Ray cluster is running (`ray stop -f`), then test 1 rollout with each harness:

```bash
# Test mini-swe-agent 2.4.6 -> Gateway -> DeepSeek-V4-Flash-0731
OUTPUT_DIR=/data/outputs/preflight/infer_mini \
LIMIT=1 CONCURRENCY=1 N=1 bash examples/dsv4_rl/run_infer.sh

# Test Claude Code 2.1.148 -> Gateway -> DeepSeek-V4-Flash-0731
TASK_CONFIG=examples/dsv4_rl/task_config_claude_code.yaml \
OUTPUT_DIR=/data/outputs/preflight/infer_claude \
LIMIT=1 CONCURRENCY=1 N=1 bash examples/dsv4_rl/run_infer.sh
```

*(Optional full-dataset inference benchmark on 1×8 B200: set `DATASET=deepswe_v11` or `DATASET=mimo_v26`, omit `LIMIT`, and set `CONCURRENCY=64 N=4`; full runs produce 452 rollouts on DeepSWE or 11,048 on MiMo.)*

---

## 5. Launch 8-Node GRPO RL Training (`run_train.sh`)

### 5.1 Start the 8-node Ray cluster

> **Critical**: Export `E2B_API_KEY`, `E2B_API_URL`, `E2B_SANDBOX_URL`, `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`, and `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0` inside `verl-b200` on **every** node **before** executing `ray start`, so all Ray workers inherit them from the host daemon.

On the **head node** (set `RAY_HEAD_IP` to the head node's internal cluster/VPC IP reachable by all GPU nodes and E2B sandboxes):

```bash
docker exec -it verl-b200 bash -lc '
  RAY_HEAD_IP="<head-node-cluster-ip>"
  export E2B_API_KEY="<your-e2b-api-key>"
  export E2B_API_URL="http://<your-e2b-api-host>:<port>"
  export E2B_SANDBOX_URL="http://<your-e2b-sandbox-host>:<port>"
  export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  ray stop -f >/dev/null 2>&1 || true
  ray start --head --node-ip-address="${RAY_HEAD_IP}" --port=6379 --disable-usage-stats
'
```

On **each of the 7 worker nodes** (set `NODE_IP` to that worker node's internal cluster/VPC IP, **not** a firewalled public IP):

```bash
docker exec -it verl-b200 bash -lc '
  RAY_HEAD_IP="<head-node-cluster-ip>"
  NODE_IP="<this-worker-cluster-ip>"
  export E2B_API_KEY="<your-e2b-api-key>"
  export E2B_API_URL="http://<your-e2b-api-host>:<port>"
  export E2B_SANDBOX_URL="http://<your-e2b-sandbox-host>:<port>"
  export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  ray stop -f >/dev/null 2>&1 || true
  ray start --address="${RAY_HEAD_IP}:6379" --node-ip-address="${NODE_IP}" --disable-usage-stats
'
```

Verify on the head node that all 8 nodes and **64 GPUs** are registered:

```bash
docker exec -it verl-b200 ray status
```

### 5.2 Run a 1-step RL smoke test on 8 nodes (~15–25 min)

Before starting the 500-step run, validate weight loading, vLLM rollout sync, dual-harness E2B execution, and TileLang backward kernels in 1 GRPO step (`train_batch_size=16` matches `dp_size = 64 / 4 = 16`):

```bash
docker exec -it verl-b200 bash -lc '
  export RAY_ADDRESS="<head-node-cluster-ip>:6379"
  export E2B_API_KEY="<your-e2b-api-key>"
  export E2B_API_URL="http://<your-e2b-api-host>:<port>"
  export E2B_SANDBOX_URL="http://<your-e2b-sandbox-host>:<port>"
  export MODEL_PATH=/data/models/DeepSeek-V4-Flash-0731
  export TRAIN_FILE=/data/dataset/mimo_rl_trial.parquet
  export OUTPUT_DIR=/data/outputs
  export WANDB_MODE=offline

  CONCURRENCY=32 \
  EXP_NAME=dsv4_flash_smoke \
  bash /workspace/uni-agent/examples/dsv4_rl/run_train.sh \
    data.train_batch_size=16 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.rollout.n=2 \
    algorithm.filter_groups.enable=False \
    trainer.v1.colocate_async.num_warmup_batches=0 \
    trainer.total_training_steps=1 \
    trainer.total_epochs=1 \
    trainer.save_freq=-1 \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.session_timeout_seconds=900
'
```

Confirm the smoke test succeeded:
- Step 1 completes with `step:1 - ... - actor/loss:... - actor/grad_norm:... - training/global_step:1`.
- Trajectories are written under `/data/outputs/Uni-Agent-DeepSeek-V4/dsv4_flash_smoke/logs/step_1/`.
- *(Optional: change `trainer.save_freq=-1` to `trainer.save_freq=1` if you also want to verify checkpoint + `actor/huggingface/` export on shared storage.)*

### 5.3 Launch the full 8-node GRPO training run

Authenticate W&B (`export WANDB_API_KEY=...`), or set `export WANDB_MODE=offline` (or `export LOGGER='[console]'`) if running without cloud W&B access. Launch once from the **head node**:

```bash
mkdir -p /data/outputs/launcher_logs
RUN_TS="$(date -u +%Y%m%d-%H%M%S)"

docker exec -d -e RUN_TS="${RUN_TS}" verl-b200 bash -lc '
  export RAY_ADDRESS="<head-node-cluster-ip>:6379"
  export E2B_API_KEY="<your-e2b-api-key>"
  export E2B_API_URL="http://<your-e2b-api-host>:<port>"
  export E2B_SANDBOX_URL="http://<your-e2b-sandbox-host>:<port>"
  export WANDB_API_KEY="<your-wandb-api-key>"   # or set WANDB_MODE=offline
  export MODEL_PATH=/data/models/DeepSeek-V4-Flash-0731
  export TRAIN_FILE=/data/dataset/mimo_rl_trial.parquet
  export OUTPUT_DIR=/data/outputs

  exec bash /workspace/uni-agent/examples/dsv4_rl/run_train.sh \
    > "/data/outputs/launcher_logs/dsv4_rl_${RUN_TS}.log" 2>&1
'

echo "Tail logs with: tail -f /data/outputs/launcher_logs/dsv4_rl_${RUN_TS}.log"
```

Outputs are organized under `$OUTPUT_DIR/$PROJECT_NAME/$EXP_NAME/` (default `/data/outputs/Uni-Agent-DeepSeek-V4/deepseek_v4_flash_exp/`):
- `logs/`: per-step, per-session Harbor trial outputs (`harbor/result.json`, `harbor/trial.log`) and serialized token trajectories.
- `ckpts/`: all `global_step_<N>/` checkpoints saved every `SAVE_FREQ` (default `10`) steps, containing both distributed VeOmni `model` / `optimizer` / `extra` shards and ready-to-serve HuggingFace weights under `global_step_<N>/actor/huggingface/`.

**Optional held-out validation**: validation is disabled by default (`TEST_FREQ=-1`). To evaluate on held-out DeepSWE v1.1 every 10 steps:

```bash
VAL_FILE=/data/dataset/deepswe_v11_2harness.parquet \
TEST_FREQ=10 \
bash examples/dsv4_rl/run_train.sh
```

---

## 6. Key Environment Variables & Troubleshooting

### Launcher Environment Variables (`run_train.sh`)
- `MODEL_PATH` *(required)*: local/shared path to `DeepSeek-V4-Flash-0731`.
- `TRAIN_FILE` *(required)*: dual-harness Parquet generated by `prepare_data.py --harness ...`.
- `VAL_FILE` *(default: `$TRAIN_FILE`)*: validation Parquet.
- `OUTPUT_DIR` *(default: `$PWD/outputs`)*: shared root for `$PROJECT_NAME/$EXP_NAME/{logs,ckpts}`.
- `E2B_API_KEY`, `E2B_API_URL`, `E2B_SANDBOX_URL` *(required)*: self-hosted E2B credentials and full HTTP(S) endpoints.
- `NNODES` / `N_GPUS_PER_NODE` *(default: `8` / `8`)*: B200 cluster topology (64 GPUs). Pass `NNODES=16` (and optionally `GATEWAY_COUNT=32`) to scale directly to 16×8 B200 without changing parallelism flags.
- `usp_size` / `expert_size` / `ACTOR_MAX_TOKEN_LEN_PER_GPU` *(default: `4` / `8` / `49152`)*: VeOmni Ulysses SP, intra-node MoE EP, and per-GPU dynamic token budget (`48K × 4 = 192K` covers the full 160K context).
- `INFER_TP` / `INFER_EP` / `GPU_MEMORY_UTILIZATION` *(default: `4` / `4` / `0.7`)*: vLLM rollout tensor/expert parallelism and B200 HBM fraction (2 replicas per 8-GPU node, 16 replicas across 8 nodes).
- `ENABLE_ASYNC_ACT_OFFLOAD` *(default: `True`)*: stream-based async CPU offload for DeepSeek-V4's 4-stream Hyper-Connection layer-boundary activations.
- `CONCURRENCY` *(default: `1024`)* / `GATEWAY_COUNT` *(default: `16`)*: max concurrent Harbor E2B sessions and Gateway actors.
- `ENABLE_THINKING` *(default: `True`)*, `REASONING_EFFORT` *(default: `low`)*, `DROP_THINKING` *(default: `False`)*: DeepSeek-V4 chat template controls.
- `LOGGER` *(default: `[console,wandb]`)* / `WANDB_MODE` *(set `offline` for air-gapped clusters)*.
- `SAVE_FREQ` *(default: `10`)*, `TEST_FREQ` *(default: `-1`)*, `TOTAL_STEPS` *(default: `500`)*, `TOTAL_EPOCHS` *(default: `10`)*.

### Common Troubleshooting
- **Harbor workers fail with missing `E2B_API_KEY` / `E2B_API_URL` on remote nodes**: `E2B_*` variables were exported *after* `ray start` on a worker node. Re-run `ray stop -f` inside that node's container, export the variables, and re-join with `ray start --address="$RAY_HEAD_IP:6379" --node-ip-address="$NODE_IP"`.
- **Harbor trials start in E2B but send 0 tokens to Gateway / time out connecting**: Check routing/firewall rules from the E2B sandbox subnet back to **all 8 GPU nodes** on ephemeral TCP ports (`1024–65535`).
- **Claude Code or mini-swe-agent fails during `agent_setup`**: Check sandbox outbound DNS and HTTPS access to `downloads.claude.ai`, `astral.sh`, and PyPI under 1,024 concurrency (inspect `.../logs/step_<N>/<session>/harbor/trial.log` and `result.json`).
- **First training step appears paused for 2–4 minutes before step 1 finishes**: Normal on first run — TileLang JIT-compiles SM100 DeepSeek-V4 DSA, mHC, and FP8 QAT kernels into `/root/.tilelang` inside each container and reuses the cache on subsequent steps.
- **Cleanly stopping a run**: Stop the launcher on the head node, then run `ray stop -f` inside `verl-b200` on all 8 nodes to ensure vLLM and Ray worker processes release GPU memory completely.
