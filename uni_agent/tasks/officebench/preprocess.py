"""Convert the local OfficeBench cases into Uni-Agent parquet datasets."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def build_rows(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.glob("tasks/*/subtasks/*.json"),
                       key=lambda p: (*map(int, p.parents[1].name.split("-")), int(p.stem))):
        config = json.loads(path.read_text())
        task_id = path.parents[1].name
        metadata = {
            "instance_id": f"{task_id}/{path.stem}",
            "task_id": task_id,
            "subtask_id": path.stem,
            "username": config["username"],
            "date": config["date"],
            "weekday": config["weekday"],
            "time": config["time"],
            "problem_statement": config["task"],
        }
        rows.append({
            "data_source": "officebench",
            "prompt": [{"role": "user", "content": metadata["problem_statement"]}],
            "extra_info": {
                "tools_kwargs": {"task": {"name": "officebench", "metadata": metadata}}
            },
        })
    return rows


def split_rows(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    # Keep subtasks sharing a testbed together, stratified by app count.
    rows_by_task = defaultdict(list)
    tasks_by_category = defaultdict(set)
    for row in rows:
        task_id = row["extra_info"]["tools_kwargs"]["task"]["metadata"]["task_id"]
        rows_by_task[task_id].append(row)
        tasks_by_category[task_id.split("-")[0]].add(task_id)

    # Ref: https://github.com/awslabs/agentcore-rl-toolkit/blob/v0.3.0/src/agentcore_rl_toolkit/backends/verl/examples/office_bench_agent/preprocess_officebench.py
    rng = random.Random(seed)
    val_tasks = set()
    for category in sorted(tasks_by_category):
        task_ids = sorted(tasks_by_category[category])
        rng.shuffle(task_ids)
        val_tasks.update(task_ids[:round(len(task_ids) * val_ratio)])

    train, val = [], []
    for task_id, task_rows in rows_by_task.items():
        (val if task_id in val_tasks else train).extend(task_rows)
    if not train or not val:
        raise ValueError("val-ratio must leave at least one task in each split")
    return train, val


def main() -> None:
    from datasets import Dataset

    parser = argparse.ArgumentParser()
    parser.add_argument("--officebench-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio must be between 0 and 1")
    rows = build_rows(args.officebench_root)
    train, val = split_rows(rows, args.val_ratio, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("officebench", rows), ("officebench_train", train), ("officebench_val", val)):
        Dataset.from_list(subset).to_parquet(str(args.output_dir / f"{name}.parquet"))
        print(name, len(subset))


if __name__ == "__main__":
    main()
