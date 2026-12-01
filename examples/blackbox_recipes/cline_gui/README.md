# Cline GUI training adapter

This recipe runs repository setup, a GUI driver and partial/full CI in one
sandbox per rollout. The task uses Uni-Agent's sandbox API. The Docker example
expects an image containing the editor, extension, browser, repositories and
their test environments. Set the image and command vectors in
`task_config.yaml` to the ones used by your deployment.

Convert JSONL rows for the training runner with:

```bash
python -m uni_agent.tasks.cline.preprocess samples.jsonl train.parquet
```

Each row supplies `messages`, `instance_id`, `repo`, `dataset`, `base_commit`,
and `extra_info` with `env`, `FAIL_TO_PASS`, `PASS_TO_PASS` and an optional
`test_patch`. The converter discards the reference solution patch. Set the
training runner's task config path to the YAML and use the converted parquet.

## Driver interface

The command vectors can point to existing programs or wrappers. Each gets a
temporary JSON file path as its final argument. A successful command exits zero,
logs diagnostics on stderr and writes one JSON object to stdout.

| Stage | Input | Result |
| --- | --- | --- |
| Setup | Instance, dataset, repo, commit, environment and test patch | Prepare the configured workdir and return `{}`. Failures exit nonzero. |
| GUI | Dataset messages, with the configured workdir as cwd | Return a boolean `finished`, plugin `session_id` and `end_reason`. |
| Evaluation | Setup fields plus `FAIL_TO_PASS` and `PASS_TO_PASS` | Return `partial` and `full` objects, each carrying a `status`. |

The GUI command receives the runner's exact per-rollout `OPENAI_BASE_URL`,
`OPENAI_MODEL` and `OPENAI_API_KEY`. Its launcher must configure the extension
to use that URL for every model turn. Extensions with a custom wire protocol
require a compatible adapter. The runner's gateway collects training tokens
and logprobs. Driver output only reports task completion and the plugin session.

Partial and full CI carry weights of 1 and 0.5. Pass and fail score +1 and -1
before weighting, timeout and error score -0.7, and skipped and unresolved
score zero. The combined reward has a lower bound of -1.

The integration test exercises the contract with deterministic stand-in drivers:

```bash
python -m pytest -q tests/uni_agent/tasks/test_cline_task.py
CLINE_TEST_DOCKER_IMAGE=python:3.12-slim python -m pytest -q tests/uni_agent/tasks/test_cline_task.py -k episode
```
