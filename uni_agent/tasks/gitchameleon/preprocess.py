"""Preprocess GitChameleon 2.0 into the Task format consumed by Uni-Agent.

Example::

    python -m uni_agent.tasks.gitchameleon.preprocess \
        --dataset-path /path/to/GitChameleonBenchmark/dataset/dataset.jsonl \
        --local-save-dir ~/data/gitchameleon
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

# Canonical dataset location on this machine (verified: 328 rows, 0 diff vs
# the official GitHub clone; 99 unique venvs already built under
# GitChameleonBenchmark/.dataset_venvs/).
DEFAULT_BENCHMARK_ROOT = "/path/to/GitChameleonBenchmark"
DEFAULT_DATASET_JSONL = f"{DEFAULT_BENCHMARK_ROOT}/dataset/dataset.jsonl"
DEFAULT_HIDDEN_TESTS_DIR = f"{DEFAULT_BENCHMARK_ROOT}/dataset/hidden_tests"
DEFAULT_GROUND_TRUTH_JSONL = f"{DEFAULT_BENCHMARK_ROOT}/dataset/ground_truth_solutions.jsonl"
DEFAULT_SAMPLE_OUT_DIR = f"{DEFAULT_BENCHMARK_ROOT}/prompts"

# GitChameleon D-variant sample-file templates (paper Fig.21b); the agent receives
# only PROMPT_TMPL (YAML prompt_template) and must edit this file in-sandbox, then
# save the completed file to output/. Mirrors docs/GitChameleon2.0/prompt_ai_coding.py
# (FILE_TMPL_PROB / FILE_TMPL_NOPROB) so preprocess embeds the exact content.
FILE_TMPL_PROB = (
    "# Complete using the following libraries and/or extra dependencies and their versions:\n"
    "# problem statement: {problem}\n"
    "# library: {library}\n"
    "# version: {version}\n"
    "# extra_dependencies: {extra_dependencies}\n"
    "{starting_code}"
)

FILE_TMPL_NOPROB = (
    "# Complete using the following libraries and/or extra dependencies and their versions:\n"
    "# library: {library}\n"
    "# version: {version}\n"
    "# extra_dependencies: {extra_dependencies}\n"
    "{starting_code}"
)


def comment_block(text: str) -> str:
    """Render a free-form field as an all-commented block.

    ``FILE_TMPL_*`` only prefixes the *first* line with ``'# '``, so a field whose
    value carries internal newlines (18 / 328 GitChameleon problems are wrapped by
    hand across several lines, e.g. example 113) would leave bare prose lines
    inside ``sample_<id>.py`` and make the starter unparseable. Such a row can
    never be won -- the hidden test cannot import the module no matter how good
    the completion is. Prefixing every continuation line keeps the file legal;
    single-line fields render byte-identically to before.
    """
    lines = (text or "").strip().splitlines() or [""]
    return "\n# ".join(lines)


def build_sample_file_content(row: dict, include_problem: bool = True) -> str:
    """Render the ``sample_{example_id}.py`` starter file the D-prof agent edits."""
    tmpl = FILE_TMPL_PROB if include_problem else FILE_TMPL_NOPROB
    return (
        tmpl.format(
            problem=comment_block(row.get("problem")),
            library=row.get("library", ""),
            version=row.get("version", ""),
            extra_dependencies=(row.get("additional_dependencies") or "none"),
            starting_code=row.get("starting_code", ""),
        )
        + "\n"
    )


def generate_venv_cache_key(python_version: str, library: str, version: str, extra_deps: str) -> str:
    """Hash the sample's interpreter/library pins into the 12-char venv key.

    Must stay in sync with the dataset's pre-built venv directory names:
    ``gcham_venv_<sha256(python_version-library-version-extra_deps)[:12]>``.
    """
    key_string = "-".join([python_version, library, version, extra_deps])
    return hashlib.sha256(key_string.encode("utf-8")).hexdigest()[0:12]


def build_gitchameleon_dataset(
    dataset_path: str = DEFAULT_DATASET_JSONL,
    max_instances: int | None = None,
    hidden_tests_dir: str | None = DEFAULT_HIDDEN_TESTS_DIR,
    ground_truth_path: str | None = DEFAULT_GROUND_TRUTH_JSONL,
    include_problem: bool = True,
    sample_out_dir: str | None = DEFAULT_SAMPLE_OUT_DIR,
) -> list[dict]:
    rows: list[dict] = []
    with open(dataset_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    # Keep only the first N rows when a smoke-test budget is given.
    if max_instances is not None:
        rows = rows[:max_instances]
        print(f"Capped to {len(rows)} instances", flush=True)

    # Official ground truth: complete runnable modules (dataset.jsonl's
    # `solution` is only the indented function body, useless for oracle scoring).
    reference_answers: dict[str, str] = {}
    if ground_truth_path and os.path.isfile(ground_truth_path):
        with open(ground_truth_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                reference_answers[str(rec.get("example_id"))] = rec.get("answer", "")
        print(f"Loaded {len(reference_answers)} reference answers from {ground_truth_path}", flush=True)

    samples: list[dict] = []
    hidden_found = 0
    for row in rows:
        example_id = str(row["example_id"])
        library = row["library"]
        version = row["version"]
        extra_deps = row.get("additional_dependencies") or "none"
        python_version = str(row["python_version"])
        venv_key = generate_venv_cache_key(python_version, library, version, extra_deps)

        # Hidden tests are tiny (~2 KB each, 1.7 MB total) so they ride the row
        # instead of a sandbox mount: remote providers (agent_dx) cannot see this
        # host's filesystem, and the reward falls back to a sandbox path only when
        # this field is absent.
        hidden_test = ""
        if hidden_tests_dir:
            hidden_path = os.path.join(hidden_tests_dir, f"test_sample_{example_id}.py")
            if os.path.isfile(hidden_path):
                with open(hidden_path, encoding="utf-8") as f:
                    hidden_test = f.read()
                hidden_found += 1

        # Agent-facing prompt: the version-conditioned code completion task.
        # The agent only sees the library pin, the natural-language problem,
        # and the stub code -- never the solution or the hidden tests.
        user_content = (
            "1. Required Library:\n\n"
            + f"{row['library']}=={row['version']}"
            + "\n\n\n2. Python version:\n\n"
            + row["python_version"]
            + "\n\n\n3. Coding Problem:\n\n"
            + row["problem"]
            + "\n\n\n4. Starter Code:\n\n"
            + row["starting_code"]
            + "\n"
        )
        # D-variant sample file: the agent edits <sample_dir>/sample_<id>.py in the
        # sandbox and saves the completed module to <sample_dir>/output/. The
        # content rides the row (like hidden_test) because agent_dx sandboxes cannot
        # mount this host's filesystem; it is also written to ``sample_out_dir`` so
        # the exact files can be inspected / re-used locally.
        sample_file = build_sample_file_content(row, include_problem=include_problem)
        if sample_out_dir:
            sample_dir_path = os.path.join(sample_out_dir, "d_samples")
            os.makedirs(sample_dir_path, exist_ok=True)
            with open(os.path.join(sample_dir_path, f"sample_{example_id}.py"), "w", encoding="utf-8") as f:
                f.write(sample_file)

        metadata = {
            "example_id": example_id,
            "library": library,
            "version": version,
            "python_version": python_version,
            "problem": row["problem"],
            "starting_code": row["starting_code"],
            "solution": row["solution"],
            "test": row["test"],
            "additional_dependencies": extra_deps,
            "venv_key": venv_key,
            "hidden_test": hidden_test,
            "reference_answer": reference_answers.get(example_id, ""),
            "sample_file_content": sample_file,
            "sample_variant": "prob" if include_problem else "no-prob",
        }
        task_config = {
            "name": "gitchameleon",
            "sandbox": {"image": f"gitchameleon/gcham_venv_{venv_key}"},
            "metadata": metadata,
        }
        samples.append(
            {
                "data_source": "GitChameleon2.0",
                "prompt": [{"role": "user", "content": user_content}],
                "extra_info": {"tools_kwargs": {"task": task_config}},
            }
        )
    print(f"Built {len(samples)} samples ({hidden_found} with hidden tests)", flush=True)
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-path",
        default=DEFAULT_DATASET_JSONL,
        help="Path to the GitChameleon dataset.jsonl file.",
    )
    parser.add_argument(
        "--local-save-dir",
        default="~/data/gitchameleon",
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Optional cap on the number of instances kept (smoke testing).",
    )
    parser.add_argument(
        "--hidden-tests-dir",
        default=DEFAULT_HIDDEN_TESTS_DIR,
        help="Directory with test_sample_<id>.py hidden tests; carried on each row so "
        "sandbox providers without host mounts still score correctly. "
        "Pass an empty string to disable.",
    )
    parser.add_argument(
        "--ground-truth-path",
        default=DEFAULT_GROUND_TRUTH_JSONL,
        help="ground_truth_solutions.jsonl providing the oracle `reference_answer` "
        "(complete modules, not just function bodies). Pass an empty string to disable.",
    )
    parser.add_argument(
        "--sample-variant",
        choices=["prob", "no-prob"],
        default="prob",
        help="D-variant sample file template: 'prob' keeps the problem-statement comment "
        "(FILE_TMPL_PROB), 'no-prob' omits it (FILE_TMPL_NOPROB, paper Table 3 ablation).",
    )
    parser.add_argument(
        "--sample-out-dir",
        default=DEFAULT_SAMPLE_OUT_DIR,
        help="Host directory where sample_<id>.py files are also written for inspection; "
        "pass an empty string to skip writing files (content still rides each row).",
    )
    parser.add_argument(
        "--allow-missing-hidden-tests",
        action="store_true",
        help="Do not fail when some rows have no hidden test file.",
    )
    args = parser.parse_args()

    save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(save_dir, exist_ok=True)

    samples = build_gitchameleon_dataset(
        dataset_path=args.dataset_path,
        max_instances=args.max_instances,
        hidden_tests_dir=args.hidden_tests_dir or None,
        ground_truth_path=args.ground_truth_path or None,
        include_problem=args.sample_variant != "no-prob",
        sample_out_dir=args.sample_out_dir or None,
    )
    missing = [s for s in samples if not s["extra_info"]["tools_kwargs"]["task"]["metadata"]["hidden_test"]]
    print(
        f"Hidden tests embedded: {len(samples) - len(missing)}/{len(samples)}",
        flush=True,
    )
    if missing and not args.allow_missing_hidden_tests:
        raise SystemExit(
            f"{len(missing)} rows have no hidden test (first: example_id="
            f"{missing[0]['extra_info']['tools_kwargs']['task']['metadata']['example_id']}). "
            "Check --hidden-tests-dir, or pass --allow-missing-hidden-tests."
        )
    out_path = f"{save_dir}/gitchameleon.parquet"
    import pandas as pd

    df = pd.DataFrame(samples)
    df.to_parquet(Path(out_path))
    print(f"Wrote {len(df)} instances to {out_path}", flush=True)
