"""Run the original OfficeBench evaluator inside the benchmark sandbox."""
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


async def evaluate(sandbox, bench_root: Path, case: Path) -> float:
    task_dir = case.parents[1]
    task_id = task_dir.name
    subtask_id = case.stem

    # Match the directory layout used by OfficeBench's evaluation.py.
    eval_root = "/eval"
    eval_task_dir = f"{eval_root}/tasks/{task_id}"
    config_dir = f"{eval_task_dir}/subtasks"
    cache_testbed = f"{eval_task_dir}/cache/{subtask_id}/testbed"
    output_dir = f"{eval_task_dir}/outputs/{subtask_id}/run"
    output_testbed = f"{output_dir}/testbed"

    result = await sandbox.exec([
        "mkdir", "-p", f"{eval_root}/utils", config_dir, output_dir,
        f"{cache_testbed}/data", f"{cache_testbed}/emails", f"{cache_testbed}/calendar",
    ])
    if result.exit_code:
        raise RuntimeError(f"Preparing OfficeBench evaluator failed: {result.stderr}")

    await sandbox.upload(bench_root / "utils/evaluate.py", f"{eval_root}/utils/evaluate.py")
    await sandbox.upload(case, f"{config_dir}/{case.name}")

    # Reconstruct the original pre-agent snapshot and keep references in their
    # original task-relative locations. They are only needed after the agent runs.
    testbed = task_dir / "testbed"
    if testbed.is_dir():
        await sandbox.upload(testbed, cache_testbed)
    reference = task_dir / "reference"
    if reference.is_dir():
        await sandbox.upload(reference, f"{eval_task_dir}/reference")

    result = await sandbox.exec(["cp", "-a", "/testbed", output_dir])
    if result.exit_code:
        raise RuntimeError(f"Preparing OfficeBench output failed: {result.stderr}")

    # Call the upstream checks without importing its Python 3.12 CLI.
    script = """
import json
import sys

sys.path.insert(0, "/")
from utils import evaluate

try:
    with open(sys.argv[1]) as config:
        checks = json.load(config)["evaluation"]
    passed = all(
        getattr(evaluate, check["function"])(sys.argv[2], check["args"])
        for check in checks
    )
except Exception as exc:
    print(f"Evaluation failed: {exc}")
    passed = False
print(int(passed))
"""
    result = await sandbox.exec(
        ["python3", "-c", script, f"{config_dir}/{case.name}", output_testbed],
        workdir=eval_root, timeout=120,
    )
    if result.exit_code:
        raise RuntimeError(f"OfficeBench evaluator failed: {result.stderr or result.stdout}")

    for line in result.stdout.splitlines():
        if line.startswith("Evaluation failed:"):
            logger.warning("OfficeBench %s/%s: %s", task_id, subtask_id, line)

    score = result.stdout.rstrip().rsplit("\n", 1)[-1]
    if score in {"0", "1"}:
        return float(score)
    raise RuntimeError(f"OfficeBench evaluator returned no valid result: {result.stdout}")
