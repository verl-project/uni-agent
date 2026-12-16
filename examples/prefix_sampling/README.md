# Prefix sampling for SWE rollouts

This experimental recipe uses the [Rollout-PRC](https://arxiv.org/abs/2605.05112) SWE budget of 64 prompt groups × 8 sessions **before filtering**. It runs the same Uni-Agent task runner with different harness YAMLs. The policy is the model served by the training cluster.

## Quick start

From the Uni-Agent checkout, initialize the pinned verl submodule and use a Linux ROCm image with compatible PyTorch, Ray, vLLM, Megatron, TransferQueue and Uni-Agent dependencies on every node. Run the CPU tests in an environment with the training dependencies installed.

```bash
git submodule update --init verl
python -m pytest -q tests/uni_agent/test_prefix_sampling.py

run=examples/prefix_sampling/run_mi355x.sh
TRAINER_MODE=colocate_async bash "$run" mini --dry-run
TRAINER_MODE=separate_async bash "$run" claude --dry-run
bash "$run" react --dry-run
```

Use `mini` (OpenYuanrong), `claude` (Modal), `react` (veFaaS), or a task YAML available to Ray workers. `TASK_CONFIG` overrides the positional choice. Provide sandbox credentials through a private Ray runtime environment outside the uploaded working directory. Use disposable sandboxes because each replay executes the saved actions again.

For a first pair of runs, point the paths below at shared storage. Use the same model, dataset, seed, topology, warmup and task YAML for both jobs. The default Ray job submission returns immediately. Wait for the first job to finish before launching the second on the same GPUs.

```bash
export MODEL_PATH=/shared/models/Qwen3.5-9B
export TRAIN_DATA=/shared/data/swe_rebench_filtered.parquet
export VAL_DATA=/shared/data/swe_bench_verified.parquet
export RUNTIME_ENV=/private/ray-runtime.yaml
export TRAINER_MODE=colocate_async NUM_WARMUP_BATCHES=0 TOTAL_TRAINING_STEPS=3
export MAX_CONCURRENT_SESSIONS=64
PREFIX_SAMPLING=false EXPERIMENT_NAME=control bash "$run" mini trainer.resume_mode=disable data.seed=42
# After the control finishes
PREFIX_SAMPLING=true EXPERIMENT_NAME=prefix bash "$run" mini trainer.resume_mode=disable data.seed=42
```

Adjust `TOOL_PARSER` to the model and `MAX_CONCURRENT_SESSIONS` to the sandbox quota. Additional Hydra arguments override recipe defaults. Use environment variables for the mode, sampler, batch size and other settings pinned at the end of the launcher. `--dry-run` prints the command without checking cluster readiness.

## Scheduling and accounting

| TRAINER_MODE | Default 8-GPU nodes | Warmup batches |
| --- | --- | --- |
| sync (default) | 4 shared | 0 |
| colocate_async | 4 shared | 1 |
| separate_async | 2 trainer + 2 rollout | 1 |

- Every full submission reserves `TRAIN_BATCH_SIZE` slots. Replay gets FIFO priority, followed by displaced tasks and new tasks. Each slot uses its current UID. A replay never spawns another replay. Validation always uses the original framework.
- Default dispatch sends an entire batch. New prefixes take the next available slots. With `PS_DISPATCH_SIZE=32`, the second wave can consume prefixes from the first. Async jobs can have multiple submissions in flight.
- For T full steps with W whole warmup batches, plan for `(T + W) × TRAIN_BATCH_SIZE × 8` requested training sessions. Report unfinished work, actual decode tokens, tool time, optimizer updates and evaluation separately. `NUM_WARMUP_BATCHES=0` removes initial prefetch and can reduce overlap.
- In separate_async, `TRAIN_BATCH_SIZE = PARAMETER_SYNC_STEP × PPO_MINI_BATCH_SIZE` (default 64 = 4 × 16). Each local update needs at least one valid group. Filtered groups consume their slots. The sampler waits for stale groups and never refills. A partial write or a completely empty update stops the run.
- Compare framework INFO logs for `prefix_sampling submission_step=`, `start`, `replay` and `discard`. Check that fresh + replay groups equal the budget, baseline replay is zero, and at least one experimental replay has 1–7 successes. Check the trainer logs for actual updates. Async submissions and updates need not line up.

## Scope and limitations

Use binary, single-chain `swe_rebench` or `swe_bench` tasks with `metadata.instance_id` and `sandbox.image`. The sampler captures a successful trace for 1–2 successes or a failed trace for 6–7, adjusting the prefix fraction per bucket. The gateway checks the messages and tools through the first fresh request. It re-encodes prior actions as prompt context so only the continuation contributes to loss.

Dynamic tool IDs, timestamps, concurrent agents and changed observations can invalidate replay. Matching messages cannot verify hidden filesystem state. The framework keeps controllers and queues in worker memory without checkpoint recovery. Monitor `deferred_tasks` and worker memory during long runs because the loader continues supplying full batches. No KV cache or sandbox snapshots are reused. CPU tests exercise mocked generation and storage. Real distributed ROCm training still needs validation.
