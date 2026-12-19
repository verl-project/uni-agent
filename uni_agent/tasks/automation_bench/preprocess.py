"""Export the public AutomationBench tasks or the separate simple baseline to Parquet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset


def build_dataset(domains: list[str] | None = None, max_instances: int | None = None) -> Dataset:
    from automationbench.domains import PUBLIC_DOMAINS, get_combined_dataset

    dataset = get_combined_dataset(PUBLIC_DOMAINS if domains is None else list(dict.fromkeys(domains)))
    if max_instances is not None:
        dataset = dataset.select(range(max(0, min(max_instances, len(dataset)))))

    rows = []
    for example in dataset:
        # Preserve the upstream JSON string. Arrow would otherwise merge unrelated
        # world and assertion schemas across rows, introducing null fields.
        info = example["info"]
        instance_id = json.loads(info)["task_name"]
        metadata = {"instance_id": instance_id, "info": info}
        rows.append(
            {
                "data_source": "automation_bench/" + instance_id.split(".", 1)[0],
                "prompt": example["prompt"],
                "extra_info": {"tools_kwargs": {"task": {"name": "automation_bench", "metadata": metadata}}},
            }
        )
    return Dataset.from_list(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", help="Space-separated public domains (default: all six), or simple.")
    parser.add_argument("--max-instances", type=int)
    parser.add_argument("--local-save-dir", default="~/data/automation_bench")
    args = parser.parse_args()

    dataset = build_dataset(args.domains, args.max_instances)
    directory = Path(args.local_save_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    suffix = "_" + "_".join(args.domains) if args.domains else ""
    path = directory / f"automation_bench{suffix}.parquet"
    dataset.to_parquet(path)
    print(f"Wrote {len(dataset)} instances to {path}")


if __name__ == "__main__":
    main()
