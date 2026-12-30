# DeepSeek-V4-Flash-0731 Inference & RL Recipe (Harbor + E2B)

End-to-end recipe for evaluating and training **DeepSeek-V4-Flash-0731** on
[DeepSWE v1.1](https://github.com/datacurve-ai/deep-swe) (113 tasks) and
[MiMo V2.6 Code + Terminal](https://huggingface.co/datasets/dyyyyyyyy/mimo-v26-rl-oss-code-terminal-harbor)
(2,762 tasks) with **mini-swe-agent 2.4.6** and **Claude Code 2.1.148** via Harbor and self-hosted E2B.

- **Inference (`run_infer.sh`)**: 1 × 8 GPUs (vLLM `TP=4`, 2 replicas, 512K context, `reasoning_effort=max`).
- **GRPO RL training (`run_train.sh`)**: 8 × 8 GPUs (`colocate_async`, VeOmni FSDP2 + Ulysses `SP=4` + `EP=8` + TileLang DSA/mHC + full per-family QAT, vLLM `TP=4, EP=4`, 160K context, 1,024 concurrent E2B sessions; set `NNODES=16` to scale to 128 GPUs).

## Files

- `prepare_data.py`: builds Harbor Parquet datasets for RL training (with embedded harness config) or standalone inference.
- `run_infer.sh`: launches single-node vLLM + Gateway evaluation via `uv run`.
- `run_train.sh`: launches multi-node GRPO RL training via `uv run`.
- `task_config*.yaml`: Harbor task configs for `mini-swe-agent`, `claude-code`, and `oracle`.

## 1. Clone & Start Containers

Clone Uni-Agent with its pinned `verl` (`release/v0.10.0`) submodule (once on shared `/workspace`):

```bash
mkdir -p /workspace /data
git clone --recursive https://github.com/verl-project/uni-agent.git /workspace/uni-agent
```

Start the container on every node (mount `/workspace/uni-agent` directly rather than `-v /workspace:/workspace`):

```bash
IMAGE="verlai/verl:uv.cu130.dev5"
docker pull "${IMAGE}"

docker run -d \
  --name verl-dsv4 \
  --gpus all --network host --ipc host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --restart unless-stopped \
  -v /data:/data \
  -v /workspace/uni-agent:/workspace/uni-agent \
  -w /workspace/uni-agent \
  "${IMAGE}" sleep infinity
```

`verlai/verl:uv.cu130.dev5` is the CUDA 13.0 + `uv` base image (its baked wheel cache predates `verl v0.10.0` and does not include `vllm 0.34.0` / `torch 2.14.0+cu130`). Sync the shared `.venv` once on node 0 against Uni-Agent's pinned `verl` submodule and `uv.lock` (first sync requires network access; for offline clusters, build from `verl/docker/Dockerfile.uv.cu130`):

```bash
docker exec -it verl-dsv4 uv sync --locked --all-packages --python 3.12 \
  --extra vllm --extra veomni --extra e2b
```

Locked stack: `verl` `release/v0.10.0` (`6ae5e9277fb4`, `v0.10.0` + [verl-project/verl#9597](https://github.com/verl-project/verl/pull/9597)), Python 3.12, `torch 2.14.0+cu130`, `vllm 0.34.0`, `veomni 0.1.12`, `tilelang 0.1.15`, `TransferQueue 0.1.12` (runtime `--with` overlays: `harbor[e2b]`, `transformers 5.16.1`, `tile-kernels 1.0.0`).

## 2. Prepare Model & Datasets

Inside `verl-dsv4` on node 0 (shared `/data`), place `DeepSeek-V4-Flash-0731` at `/data/models/DeepSeek-V4-Flash-0731` and fetch the pinned task snapshots:

```bash
mkdir -p /data/dataset

# DeepSWE v1.1 (113 tasks)
git clone https://github.com/datacurve-ai/deep-swe.git /data/dataset/deep-swe-v1.1
git -C /data/dataset/deep-swe-v1.1 checkout 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea

# MiMo V2.6 Code + Terminal (2,762 tasks)
git lfs install
git clone https://huggingface.co/datasets/dyyyyyyyy/mimo-v26-rl-oss-code-terminal-harbor \
  /data/dataset/mimo-v26-rl-oss-code-terminal-harbor
git -C /data/dataset/mimo-v26-rl-oss-code-terminal-harbor checkout 5c2daf06daf877894547b49ad06203dfa0e0be64
```

Build the Parquet files from `/workspace/uni-agent` (every node must mount `/data` at the same path):

```bash
# Dual-harness RL training set (MiMo: 2,762 × 2 = 5,524 rows)
uv run --no-project --with datasets --with pyyaml python examples/dsv4_rl/prepare_data.py \
  --task-name mimo \
  --task-root /data/dataset/mimo-v26-rl-oss-code-terminal-harbor/tasks \
  --harness '["mini-swe-agent", "claude-code"]' \
  --output /data/dataset/mimo_rl_trial.parquet

# Inference index (DeepSWE; omit --harness on MiMo tasks similarly for MiMo eval)
uv run --no-project --with datasets --with pyyaml python examples/dsv4_rl/prepare_data.py \
  --task-name deepswe \
  --task-root /data/dataset/deep-swe-v1.1/tasks \
  --output /data/dataset/deepswe_v11.parquet
```

## 3. Standalone Inference

Inside `verl-dsv4` on node 0 (stop any running Ray cluster first with `ray stop -f`), export the model path and E2B endpoints, then run `run_infer.sh` (1 × 8 GPUs; omit `LIMIT` for full evaluation, or override `DATA_PATH` / `TASK_CONFIG`):

```bash
export E2B_API_KEY="<your-e2b-api-key>"
export E2B_API_URL="http://<e2b-api-host>:<port>"
export E2B_SANDBOX_URL="http://<e2b-sandbox-host>:<port>"
export MODEL_PATH="/data/models/DeepSeek-V4-Flash-0731"

# mini-swe-agent 2.4.6 (default TASK_CONFIG)
LIMIT=1 CONCURRENCY=1 N=1 bash examples/dsv4_rl/run_infer.sh

# Claude Code 2.1.148
TASK_CONFIG=examples/dsv4_rl/task_config_claude_code.yaml \
LIMIT=1 CONCURRENCY=1 N=1 bash examples/dsv4_rl/run_infer.sh
```

## 4. Multi-Node GRPO RL Training

### VeOmni QAT Configuration

With Uni-Agent's pinned `verl` `release/v0.10.0` submodule (`6ae5e9277fb4`, including [verl-project/verl#9597](https://github.com/verl-project/verl/pull/9597)) and `veomni==0.1.12` (`3336c403`), `run_train.sh` enables all four per-family QAT selectors by default to align actor training with DeepSeek-V4-Flash's native FP8/FP4 quantization:

- `actor_rollout_ref.actor.veomni.moe_implementation=qat` — routed MoE experts (FP8 activation × FP4 weight fake-quant)
- `actor_rollout_ref.actor.veomni.gated_mlp_implementation=qat` — dense / shared-expert gated MLPs (FP8 W8A8 fake-quant)
- `actor_rollout_ref.actor.veomni.linear_implementation=qat` — attention & DSA indexer dense linear projections (`q_a_proj` / `q_b_proj` / `kv_proj` / `o_a_proj` / `o_b_proj` / indexer `q_b_proj`, FP8 W8A8 fake-quant)
- `actor_rollout_ref.actor.veomni.kv_round_implementation=triton` — KV cache (`window_kv` / `hca_kv` / `csa_kv`) & indexer Q/K FP8 rounding

### Start the 8-node Ray cluster

Export `E2B_*`, `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`, and `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0` **before** `ray start` on every node so Ray workers inherit them. Use internal cluster/VPC IPs reachable by all GPU nodes and E2B sandboxes.

Head node:

```bash
docker exec -it verl-dsv4 bash -lc '
  RAY_HEAD_IP="<head-node-ip>"
  export E2B_API_KEY="<your-e2b-api-key>"
  export E2B_API_URL="http://<e2b-api-host>:<port>"
  export E2B_SANDBOX_URL="http://<e2b-sandbox-host>:<port>"
  export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  UV_RAY=(uv run --locked --all-packages --python 3.12 --extra vllm --extra veomni --extra e2b)
  "${UV_RAY[@]}" ray stop -f >/dev/null 2>&1 || true
  "${UV_RAY[@]}" ray start --head --node-ip-address="${RAY_HEAD_IP}" --port=6379 --disable-usage-stats
'
```

Each worker node:

```bash
docker exec -it verl-dsv4 bash -lc '
  RAY_HEAD_IP="<head-node-ip>"
  NODE_IP="<this-worker-ip>"
  export E2B_API_KEY="<your-e2b-api-key>"
  export E2B_API_URL="http://<e2b-api-host>:<port>"
  export E2B_SANDBOX_URL="http://<e2b-sandbox-host>:<port>"
  export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  UV_RAY=(uv run --locked --all-packages --python 3.12 --extra vllm --extra veomni --extra e2b)
  "${UV_RAY[@]}" ray stop -f >/dev/null 2>&1 || true
  "${UV_RAY[@]}" ray start --address="${RAY_HEAD_IP}:6379" --node-ip-address="${NODE_IP}" --disable-usage-stats
'
```

Verify all 8 nodes (64 GPUs) are registered:

```bash
docker exec -it verl-dsv4 uv run --locked --all-packages --python 3.12 --extra vllm --extra veomni --extra e2b ray status
```

### Optional: 1-step RL smoke test (~15–25 min)

```bash
docker exec -it verl-dsv4 bash -lc '
  export RAY_ADDRESS="<head-node-ip>:6379"
  export E2B_API_KEY="<your-e2b-api-key>"
  export E2B_API_URL="http://<e2b-api-host>:<port>"
  export E2B_SANDBOX_URL="http://<e2b-sandbox-host>:<port>"
  export MODEL_PATH=/data/models/DeepSeek-V4-Flash-0731
  export TRAIN_FILE=/data/dataset/mimo_rl_trial.parquet
  export OUTPUT_DIR=/data/outputs
  export WANDB_MODE=offline

  CONCURRENCY=32 EXP_NAME=dsv4_flash_smoke \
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

### Launch full training

Run once from the head node (set `WANDB_MODE=offline` or `LOGGER='[console]'` if running without cloud W&B):

```bash
mkdir -p /data/outputs/launcher_logs
RUN_TS="$(date -u +%Y%m%d-%H%M%S)"

docker exec -d -e RUN_TS="${RUN_TS}" verl-dsv4 bash -lc '
  export RAY_ADDRESS="<head-node-ip>:6379"
  export E2B_API_KEY="<your-e2b-api-key>"
  export E2B_API_URL="http://<e2b-api-host>:<port>"
  export E2B_SANDBOX_URL="http://<e2b-sandbox-host>:<port>"
  export WANDB_API_KEY="<your-wandb-api-key>"
  export MODEL_PATH=/data/models/DeepSeek-V4-Flash-0731
  export TRAIN_FILE=/data/dataset/mimo_rl_trial.parquet
  export OUTPUT_DIR=/data/outputs

  exec bash /workspace/uni-agent/examples/dsv4_rl/run_train.sh \
    > "/data/outputs/launcher_logs/dsv4_rl_${RUN_TS}.log" 2>&1
'
```

Outputs are written under `$OUTPUT_DIR/$PROJECT_NAME/$EXP_NAME/` (default `/data/outputs/Uni-Agent-DeepSeek-V4/deepseek_v4_flash_exp/`):
- `logs/step_<N>/<session>/`: Harbor trial logs (`harbor/result.json`, `harbor/trial.log`) and trajectories.
- `ckpts/global_step_<N>/`: VeOmni training shards and exported HuggingFace weights (`actor/huggingface/`).

## Key Environment Variables (`run_train.sh`)

Extra Hydra overrides can be passed directly as CLI arguments to `run_train.sh`.

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_PATH` / `TRAIN_FILE` | *(required)* | Model directory and `--harness` training Parquet |
| `E2B_API_KEY` / `E2B_API_URL` / `E2B_SANDBOX_URL` | *(required)* | Self-hosted E2B credentials and HTTP(S) endpoints |
| `OUTPUT_DIR` | `$PWD/outputs` | Shared root for `$PROJECT_NAME/$EXP_NAME/{logs,ckpts}` |
| `NNODES` / `N_GPUS_PER_NODE` | `8` / `8` | Cluster topology (set `NNODES=16` for 128 GPUs) |
| `usp_size` / `expert_size` / `ACTOR_MAX_TOKEN_LEN_PER_GPU` | `4` / `8` / `49152` | VeOmni Ulysses SP, MoE EP, and per-GPU token budget |
| `INFER_TP` / `INFER_EP` / `GPU_MEMORY_UTILIZATION` | `4` / `4` / `0.7` | vLLM rollout parallelism and HBM utilization |
| `CONCURRENCY` / `GATEWAY_COUNT` | `1024` / `16` | Max concurrent E2B trials and Gateway actors |
| `ENABLE_THINKING` / `REASONING_EFFORT` / `DROP_THINKING` | `True` / `low` / `False` | DeepSeek-V4 chat template settings |
| `SAVE_FREQ` / `TOTAL_STEPS` / `TOTAL_EPOCHS` | `10` / `500` / `10` | Checkpointing interval and training schedule |
| `LOGGER` / `WANDB_MODE` | `[console,wandb]` / *(unset)* | Logger backends (`offline` for air-gapped W&B) |
