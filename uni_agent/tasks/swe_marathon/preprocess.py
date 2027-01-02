# ruff: noqa: E501
"""Preprocess SWE-Marathon (Harbor task format) into the uni-agent parquet schema.

Each row mirrors the SWE task format used by the agent framework (see
``uni_agent/tasks/swe_bench/preprocess.py``):

    data_source / reference_match_rank / prompt / agent_name
    extra_info.tools_kwargs.{task,env,reward}

``tools_kwargs.task`` is the Task Config that the framework runner
(``uni_agent.framework.task_runner.run_task``) resolves; it carries the sandbox
image and the full sample metadata. ``env``/``reward`` are kept for V1-side
compatibility but unused by the V2 runner.

The image ref is the registry location the OpenYuanrong sandbox service can
pull from; build and push the per-task images first.

Example::

    python -m uni_agent.tasks.swe_marathon.preprocess \
        --tasks-jsonl /data/swe-marathon/tasks.jsonl \
        --root-dir /data/swe-marathon \
        --image-base swr.cn-east-3.myhuaweicloud.com/openyuanrong/swe-marathon \
        --output /data/swe_marathon_train.parquet
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

import pandas as pd

SYSTEM_PROMPT = "You are a helpful assistant that can interact with a computer to solve tasks."

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.S)


def clean_instruction(text: str) -> str:
    """Strip the leading harbor-canary HTML comment from an instruction."""
    text = HTML_COMMENT_RE.sub("", text or "").strip("\n ")
    return text.strip()


def build_row(task: dict, root_dir: Path, image_base: str) -> dict:
    task_id = task["task_id"]
    task_dir = root_dir / task["task_dir"]

    test_script_path = task_dir / "tests" / "test.sh"
    if not test_script_path.exists():
        raise FileNotFoundError(f"{task_id}: missing {test_script_path}")
    test_script = test_script_path.read_text(encoding="utf-8")

    metadata = {
        "data_source": "swe_marathon",
        "instance_id": task_id,
        "task_id": task_id,
        "name": task.get("name", task_id),
        "description": task.get("description", ""),
        "difficulty": task.get("difficulty", ""),
        "category": task.get("category", ""),
        "instruction": clean_instruction(task.get("instruction", "")),
        "workdir": "/app",
        "verifier_path": "/opt/verifier/test.sh",
        "reward_file": "/logs/verifier/reward.txt",
        "metrics_file": "/logs/verifier/metrics.json",
        "verifier_timeout_sec": task.get("verifier_timeout_sec") or 1200.0,
        "agent_timeout_sec": task.get("agent_timeout_sec", 7200.0),
        "environment": task.get("environment", {}),
        "test_script_b64": base64.b64encode(test_script.encode("utf-8")).decode("ascii"),
    }

    image = f"{image_base}/{task_id}:latest"
    task_config = {
        "name": "swe_marathon",
        "sandbox": {"image": image},
        "metadata": metadata,
    }

    tools_kwargs = {
        "task": task_config,
        "env": {
            "image": image,
            "post_setup_cmd": "",
        },
        "reward": {
            "name": "swe_marathon",
            "metadata": metadata,
        },
    }

    return {
        "data_source": "swe_marathon",
        "reference_match_rank": 1,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": clean_instruction(task.get("instruction", ""))},
        ],
        "agent_name": "swe_agent",
        "extra_info": {"tools_kwargs": tools_kwargs},
    }


def build_swe_marathon(
    tasks_jsonl: str | Path,
    root_dir: str | Path,
    image_base: str = "swr.cn-east-3.myhuaweicloud.com/openyuanrong/swe-marathon",
    keep_tasks: list[str] | None = None,
) -> pd.DataFrame:
    tasks_jsonl = Path(tasks_jsonl)
    root_dir = Path(root_dir)

    rows: list[dict] = []
    with tasks_jsonl.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            task = json.loads(line)
            task_id = task["task_id"]
            if keep_tasks is not None and task_id not in keep_tasks:
                continue
            rows.append(build_row(task, root_dir, image_base))

    if keep_tasks is not None:
        by_id = {r["extra_info"]["tools_kwargs"]["task"]["metadata"]["task_id"]: r for r in rows}
        rows = [by_id[tid] for tid in keep_tasks if tid in by_id]

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SWE-Marathon tasks.jsonl into training parquet")
    parser.add_argument("--tasks-jsonl", required=True, help="Path to tasks.jsonl")
    parser.add_argument("--root-dir", required=True, help="Parent dir that contains tasks/ (the swe-marathon data dir)")
    parser.add_argument(
        "--image-base",
        default="swr.cn-east-3.myhuaweicloud.com/openyuanrong/swe-marathon",
    )
    parser.add_argument("--output", required=True, help="Output .parquet path")
    parser.add_argument("--task-ids", nargs="*", default=None, help="Optional subset of task_ids to keep")
    args = parser.parse_args()

    df = build_swe_marathon(
        tasks_jsonl=args.tasks_jsonl,
        root_dir=args.root_dir,
        image_base=args.image_base,
        keep_tasks=args.task_ids,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"Wrote {len(df)} tasks to {args.output}", flush=True)


if __name__ == "__main__":
    main()
