# AutomationBench

Run [Zapier AutomationBench 1.5.0.1](https://github.com/zapier/AutomationBench/tree/e1d85becb7390225abee492e154712c9a2566098)
tasks in-process with Uni-Agent's `ReActAgent` and the four official API tools
(`api_search`, `api_fetch`, `base64_encode`, `get_current_time`).

- **No sandbox required by default** (`sandbox: None`; add a `sandbox` block if needed).
- **Scoring**: `reward` defaults to `partial_credit` (`0.0–1.0`, or set `reward_mode: binary` for strict `0/1`); `accuracy` always reports strict `task_completed_correctly` (`0/1`).
- **Safety**: when `OPENAI_API_KEY` is set on workers, the simulated `chatgpt` service is disabled to prevent billable live requests.

## 1. Install

In an existing Python 3.12 Uni-Agent environment:

```bash
python -m pip install datasets jsonschema
python -m pip install --no-deps --ignore-requires-python \
  "automation-bench @ git+https://github.com/zapier/AutomationBench.git@e1d85becb7390225abee492e154712c9a2566098"
```

## 2. Prepare Data

```bash
# 200 single-/two-step baseline tasks -> ~/data/automation_bench/automation_bench_simple.parquet
python -m uni_agent.tasks.automation_bench.preprocess --domains simple

# 30 scored public tasks (6 domains) -> ~/data/automation_bench/automation_bench.parquet
python -m uni_agent.tasks.automation_bench.preprocess
```

## 3. Run Inference

### External API Mode

```bash
BASE_URL=http://localhost:8000/v1 MODEL=your-served-model API_KEY=EMPTY \
python examples/inference/parallel_infer_api.py \
  --task-config examples/automation_bench/task_config.yaml \
  --data-path ~/data/automation_bench/automation_bench.parquet \
  --concurrency 16 \
  --result-path /tmp/automation_bench_api_results.json
```

### VERL Rollout Mode

```bash
python examples/inference/parallel_infer_verl.py \
  --data-path ~/data/automation_bench/automation_bench.parquet \
  --model-path /path/to/your-model \
  --task-config examples/automation_bench/task_config.yaml \
  --engine vllm \
  --tool-parser qwen3_coder \
  --tensor-parallel-size 4 \
  --n-gpus-per-node 4 \
  --prompt-length 4096 \
  --response-length 131072 \
  --temperature 1.0 --top-p 0.95 --top-k 20 \
  --concurrency 16 \
  --result-path /tmp/automation_bench_verl_results.json
```

For quick smoke tests, pass `--data-path ~/data/automation_bench/automation_bench_simple.parquet --limit 8`.

## 4. Test

```bash
python -m pytest -q tests/uni_agent/tasks/test_automation_bench.py
```
