# Harbor Integration

Beyond its built-in task implementations, Uni-Agent integrates [Harbor](https://harborframework.com/) as a task backend through the Harbor CLI, adding support for Harbor-compatible datasets, agents, sandbox providers, and verifiers. Model-backed evaluations can call an external API directly or route through the Uni-Agent Gateway to capture rollout trajectories.

This guide demonstrates three evaluation workflows, each with a dedicated task configuration shown below:

| Benchmark | Agent | Model | Model Access |
| --- | --- | --- | --- |
| SWE-bench Verified | Oracle | — | — |
| Terminal-Bench 2.1 | Terminus-2 | GLM-5.2-733B-A40B | External API Service |
| SWE-bench Verified | Terminus-2 | Qwen3.6-35B-A3B | Uni-Agent Gateway |

## Install Harbor

Install Harbor in every Ray worker environment, using the extra for your sandbox provider:

```bash
pip install "harbor>=0.16.1"         # Docker
pip install "harbor[modal]>=0.16.1"  # Modal
pip install "harbor[e2b]>=0.16.1"    # E2B
```

See the [Harbor sandbox guide](https://harborframework.com/docs/run-jobs/cloud-sandboxes) for other providers and authentication instructions.

## Prepare a Dataset

Select a dataset from [Harbor Hub](https://hub.harborframework.com/), or index a local dataset that follows Harbor's [task format](https://harborframework.com/docs/tasks):

=== "SWE-bench Verified"

    ```bash
    python -m uni_agent.tasks.harbor.preprocess \
        --dataset-ref swe-bench/swe-bench-verified \
        --local-save-dir /mnt/shared/data/uni_agent
    ```

=== "Terminal-Bench 2.1"

    ```bash
    python -m uni_agent.tasks.harbor.preprocess \
        --dataset-ref terminal-bench/terminal-bench-2-1 \
        --local-save-dir /mnt/shared/data/uni_agent
    ```

=== "SWE-bench Pro"

    ```bash
    python -m uni_agent.tasks.harbor.preprocess \
        --dataset-ref scale-ai/swe-bench-pro \
        --local-save-dir /mnt/shared/data/uni_agent
    ```

=== "Custom dataset"

    ```bash
    python -m uni_agent.tasks.harbor.preprocess \
        --task-root /path/to/your/harbor/tasks \
        --local-save-dir /mnt/shared/data/uni_agent
    ```

Each command writes a parquet file under `/mnt/shared/data/uni_agent`. Harbor Hub tasks are stored under `/mnt/shared/data/uni_agent/harbor`.

!!! note "Shared storage for multi-node Ray"
    Harbor tasks run across Ray worker nodes and read their task assets directly from storage. For multi-node jobs, shared storage is recommended because each row in the Parquet index references an absolute `task_path` in the exported task tree.

Use `--max-instances N` to limit preprocessing to the first N tasks.

## Configure Harbor

The evaluation commands below use these task configurations:

=== "Oracle"

    `examples/quickstart/harbor/task_config_oracle.yaml`

    ```yaml
    - name: harbor
      agent:
        name: oracle
      harbor_env: modal
      timeout_multiplier: 1.0
    ```

=== "GLM-5.2 + Terminus-2 (Model API)"

    `examples/quickstart/harbor/task_config_glm52.yaml`

    ```yaml
    - name: harbor
      agent:
        name: terminus-2
        timeout_sec: 14400
        kwargs:
          parser_name: json
          temperature: 1.0
          reasoning_effort: max
          max_turns: 500
          suppress_max_turns_warning: true
          model_info:
            max_input_tokens: 262144
            max_output_tokens: 49152
          llm_call_kwargs:
            top_p: 1.0
            max_tokens: 49152
      harbor_env: modal
      timeout_multiplier: 1.0
      override_cpus: 4
      override_memory_mb: 8192
    ```

=== "Qwen3.6 + Terminus-2 (Hosted Engine)"

    `examples/quickstart/harbor/task_config_terminus2_rollout.yaml`

    ```yaml
    - name: harbor
      agent:
        name: terminus-2
        timeout_sec: 14400
        kwargs:
          parser_name: json
          max_turns: 200
          enable_summarize: true
          proactive_summarization_threshold: 8192
          record_terminal_session: true
          model_info:
            max_input_tokens: 114688
            max_output_tokens: 16384
            input_cost_per_token: 0.0
            output_cost_per_token: 0.0
          llm_call_kwargs:
            max_tokens: 16384
      harbor_env: modal
      timeout_multiplier: 1.0
    ```

Supported fields are:

- `name`: must be `harbor`.
- `agent.name`: a built-in Harbor agent, such as `terminus-2`, `claude-code`, `codex`, `openhands`.
- `agent.kwargs`: agent-specific parameters passed as repeated Harbor `--agent-kwarg` options.
- `agent.timeout_sec`: an optional Harbor agent timeout in seconds.
- `harbor_env`: the Harbor environment backend, such as `docker`, `modal`, or `e2b`.
- `add_model_host_to_allowlist`: whether to add the model endpoint host to the agent-phase network allowlist.
  Set this to `false` when the task environment does not connect to the model endpoint directly.
- `timeout_multiplier`: a positive multiplier applied to Harbor's task timeouts; the default is `1.0`.
- `override_cpus` / `override_memory_mb`: optional environment resource overrides.
- `agent.model`: the model endpoint, API key, and model name injected by the inference runner at runtime.

Do not set the Uni-Agent `sandbox` field because Harbor manages the task environment.

## Agent Evaluation

### Run Oracle Solution

Use Harbor's `oracle` agent to validate the task environment and verifier with the task's reference solution:

```bash
NUM_WORKERS=8 \
GLOBAL_CONCURRENCY=128 \
python examples/inference/parallel_infer_api.py \
    --data-path /mnt/shared/data/uni_agent/harbor_swe-bench_swe-bench-verified.parquet \
    --task-config examples/quickstart/harbor/task_config_oracle.yaml \
    --base-url http://unused.invalid/v1 \
    --log-dir /path/to/log_dir
```

The oracle ignores the required `--base-url` placeholder.

### External API

The following example evaluates `GLM-5.2` on Terminal-Bench 2.1 with Terminus-2 through an external API:

```bash
BASE_URL="https://ark.cn-beijing.volces.com/api/v3" \
API_KEY="replace-with-api-key" \
MODEL="openai/glm-5-2-260617" \
NUM_WORKERS=8 \
python examples/inference/parallel_infer_api.py \
    --data-path /mnt/shared/data/uni_agent/harbor_terminal-bench_terminal-bench-2-1.parquet \
    --task-config examples/quickstart/harbor/task_config_glm52.yaml \
    --log-dir /path/to/log_dir
```

The endpoint must be reachable from the Harbor agent process.

!!! success "Result"
    Terminus-2 with `GLM-5.2-733B-A40B` achieved a **67.4** score on Terminal-Bench 2.1.

### Gateway Rollout

The following example evaluates `Qwen3.6-35B-A3B` on SWE-bench Verified with Terminus-2 through the Uni-Agent Gateway:

```bash
ray job submit --no-wait \
    --runtime-env examples/quickstart/harbor/runtime_env.yaml \
    --working-dir . \
    -- python3 examples/inference/parallel_infer_verl.py \
    --data-path /mnt/shared/data/uni_agent/harbor_swe-bench_swe-bench-verified.parquet \
    --model-path Qwen/Qwen3.6-35B-A3B \
    --served-model-name hosted_vllm/Qwen3.6-35B-A3B \
    --task-config examples/quickstart/harbor/task_config_terminus2_rollout.yaml \
    --engine vllm \
    --tool-parser qwen3_coder \
    --tensor-parallel-size 4 \
    --nnodes 8 \
    --n-gpus-per-node 4 \
    --log-dir /mnt/shared/uni_agent_logs \
    --concurrency 512 \
    --response-length 131072
```

!!! note "Model prefix"
    Keep the `hosted_vllm/` prefix in `--served-model-name`; Harbor uses it to select LiteLLM's hosted-vLLM provider for the Gateway endpoint.

!!! note "Gateway reachability by harness"
    Terminus-2 sends model requests from Ray workers, while sandbox-installed harnesses such as Claude Code and Codex send them from the Harbor environment. Ensure the corresponding request origin can reach the Gateway.

!!! success "Result"
    Terminus-2 with `Qwen3.6-35B-A3B` achieved a **69.8** score on SWE-bench Verified.

The dedicated launchers expect Harbor-formatted datasets and task trees on the
shared filesystem:

```bash
python -m uni_agent.tasks.harbor.preprocess \
    --dataset-ref swe-bench/swe-bench-verified \
    --local-save-dir /mnt/shared/data/uni_agent

python -m uni_agent.tasks.harbor.preprocess \
    --dataset-ref terminal-bench/terminal-bench-2-1 \
    --local-save-dir /mnt/shared/data/uni_agent

bash examples/quickstart/harbor/run_infer_terminus2.sh
```

The launcher's data, model, hardware, and concurrency settings are intentionally
inlined like the other quickstart launchers. Harbor receives the configured
`--served-model-name` unchanged.

## Results and Rewards

Set `--log-dir` to persist each rollout's logs and Harbor artifacts under a unique log ID:

```text
<log-dir>/<log-id>/
├── task.log
├── trajectory.json  # Gateway Rollout only
└── harbor/
    ├── result.json
    ├── trial.log
    ├── agent/
    ├── verifier/
    └── artifacts/
```

Use a shared `--log-dir` when Ray workers run on different nodes.

The adapter reads `result.json` and returns a Uni-Agent `TaskResult`.

For scalar reporting, it follows Harbor's primary reward convention:

1. Use the `reward` key when present.
2. Otherwise, use the only reward when exactly one key exists.
3. Mark evaluation incomplete when multiple keys exist without `reward`, when
   no verifier reward exists, or when the trial records an exception.

Incomplete trials keep a zero fallback for evaluation. When Harbor supplies
the training reward, the Framework excludes these sessions. Valid siblings
remain eligible even if only one survives. Group filtering is unchanged.
If every session fails, the existing all-rollouts-failed error still applies.
The built-in `task_runner.score_from_runner_result` and `task_runner.compute_score`
adapters forward Harbor scores and follow the same exclusion rule. Independent
custom scorers and colocated reward models retain their scoring paths.
A finite, valid zero still counts as a training example. Tasks that grade the workspace
after timeout can set `accept_scored_timeouts: true` in the Harbor task config.
This accepts only `AgentTimeoutError` with a successful CLI exit and a valid verifier
score. The agent still has `finished=False`, so `mask_unfinished_episode: true`
masks training tokens without discarding the score. The exception remains in
`eval_report`. Other errors and non-finite scores remain ineligible.

API inference reports finite scores even when they exceed the float32 range.
The Framework cannot store those scores in TransferQueue's `rm_scores`, so it
excludes them from runner-supervised training and uses zero for validation.

For multi-step tasks, Harbor first computes the configured top-level aggregate
reward. Uni-Agent reads that top-level result and includes per-step summaries in
`eval_report`.

Uni-Agent's per-rollout `task.log` records orchestration messages. Harbor's
trial directory contains the complete agent, verifier, and artifact output.
