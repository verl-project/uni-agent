"""Convert Cline JSONL samples to Uni-Agent training parquet."""

import argparse
import json
from pathlib import Path


def convert(row: dict) -> dict:
    extra = row["extra_info"]
    metadata = {key: row[key] for key in ("instance_id", "dataset", "repo", "base_commit")}
    metadata.update({key: extra[key] for key in ("env", "FAIL_TO_PASS", "PASS_TO_PASS")})
    metadata["test_patch"] = extra.get("test_patch", "")
    return {
        "data_source": row["dataset"],
        "prompt": row["messages"],
        "extra_info": {"tools_kwargs": {"task": {"name": "cline", "metadata": metadata}}},
    }


if __name__ == "__main__":
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as source:
        rows = [convert(json.loads(line)) for line in source if line.strip()]
    pq.write_table(pa.Table.from_pylist(rows), args.output)
