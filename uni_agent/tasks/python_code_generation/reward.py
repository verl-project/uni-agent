from __future__ import annotations

import functools
import json
import logging
import os
import shlex
import textwrap
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Optional repo-local copy of the benchmark's grading tests. When present, reward
# stages the needed test from here instead of relying on the sandbox image's copy;
# override the location with GCHAM_HIDDEN_TESTS_DIR.
DEFAULT_LOCAL_HIDDEN_TESTS_DIR = str(Path(__file__).resolve().parents[3] / "datasets" / "hidden_tests")


# Code blocks containing these markers are prompt echoes / scratch drafts
# rather than a final answer and must never be scored.
_PLACEHOLDER_MARKERS = (
    "[Your code here",
    "[Additional code",
    "[Your solution here",
    "TODO",
    "# ...",
)


def _pick_final_block(text: str, pattern: str) -> str | None:
    """Pick the most likely *final answer* block for ``pattern``.

    The GitChameleon benchmark's own ``extract_code`` takes the FIRST fenced
    block, which is correct for its single-clean-block submission format but
    wrong for agent transcripts: they often contain multiple blocks (thinking,
    scratch drafts, and the final answer), and the first block is frequently a
    fragment (syntax error, missing imports). So: skip placeholder blocks, prefer
    the LAST candidate (final answers conventionally come last), and fall back to
    the longest candidate only when the last one looks like a fragment.
    """
    import re

    blocks = [m.group(1) for m in re.finditer(pattern, text, re.DOTALL)]
    if not blocks:
        return None
    real = [b for b in blocks if not any(m in b for m in _PLACEHOLDER_MARKERS)]
    pool = real or blocks
    # Final answers conventionally come last; prefer the LAST block. Only fall
    # back to the longest block when the last one is clearly a fragment
    # (< half the size of the biggest candidate).
    last = pool[-1]
    longest = max(pool, key=lambda b: len(b.strip()))
    if len(last.strip()) >= 0.5 * len(longest.strip()):
        return last
    return longest


def extract_code(text: str) -> str:
    """Extract the model's final code completion from its answer.

    Order: the best ``python`` fenced block, then the best fenced block of any
    language, else the raw text. "Best" = last non-placeholder block (see
    :func:`_pick_final_block`). This intentionally differs from the
    benchmark's first-block rule because the policy emits multi-block agent
    transcripts rather than a single clean submission; the prompt additionally
    asks for exactly one code block so both heuristics agree when obeyed.
    """
    block = _pick_final_block(text, r"```python\n(.*?)```")
    if block is not None:
        return block
    block = _pick_final_block(text, r"```(?:[a-zA-Z0-9_+\-]*)\n(.*?)```")
    if block is not None:
        return block
    return textwrap.dedent(text)


async def compute_reward(
    metadata: dict,
    sandbox,
    eval_timeout: float = 240.0,
    prompt: object = None,
    reward_alpha: float = 0.5,
) -> dict:
    """Score one GitChameleon instance inside the sandbox.

    Reward semantics (binary): run the *hidden* pytest tests against the
    reference solution from the dataset. ``resolved`` is true when the hidden
    tests all pass; ``eval_report`` carries the pytest output.

    The sandbox image (``gitchameleon/gcham_venv_<key>``) provides the
    version-pinned venv; hidden tests are staged into ``/tmp/hidden_tests``
    before pytest runs.

    """
    result: dict = {
        "eval_completed": False,
        "eval_execution_time": None,
        "eval_report": None,
        "resolved": False,
    }

    example_id = metadata.get("example_id", "?")
    code = extract_code(metadata.get("answer", ""))
    hidden_tests_dir = "/tmp/hidden_tests"
    venv_key = str(metadata.get("venv_key") or "")

    # Use the sample's version-locked venv.
    venv_python = f"/app/.dataset_venvs/gcham_venv_{venv_key}/bin/python"

    # Hidden test source, in order: the sample metadata, the repo-local copy
    # (``datasets/hidden_tests``), and only as a deprecated fallback the
    # in-sandbox ``/app/hidden_tests``. The in-sandbox copy is removed by task.py
    # before the agent starts, so the fallback should not fire in training.
    hidden_test = metadata.get("hidden_test")
    hidden_test_source = "metadata" if hidden_test else ""
    local_path = (
        Path(os.environ.get("GCHAM_HIDDEN_TESTS_DIR", DEFAULT_LOCAL_HIDDEN_TESTS_DIR)) / f"test_sample_{example_id}.py"
    )
    if not hidden_test:
        try:
            if local_path.is_file():
                hidden_test = local_path.read_text(encoding="utf-8", errors="replace")
                hidden_test_source = "local"
        except OSError as exc:  # noqa: BLE001 - fall through to the sandbox copy
            logger.warning("could not read hidden test from %s: %s", local_path.name, exc)

    result["hidden_test_source"] = hidden_test_source or "missing"
    if not hidden_test:
        return {**result, "resolved": False, "eval_report": "hidden test unavailable in sandbox"}

    # 1) Recreate a clean staging dir so stale files from any earlier eval in
    #    the same sandbox are never collected by pytest, then write the model's
    #    completion and the hidden tests into it.
    quoted_dir = shlex.quote(hidden_tests_dir)
    await sandbox.exec_shell(f"rm -rf {quoted_dir} && mkdir -p {quoted_dir}", timeout=30)
    sample_path = f"{hidden_tests_dir}/sample_{example_id}.py"
    test_path = f"{hidden_tests_dir}/test_sample_{example_id}.py"
    await sandbox.write_file(sample_path, code)
    await sandbox.write_file(test_path, hidden_test)

    # Run the hidden test suite with the sample's version-locked interpreter.
    logger.info(f"running eval for {example_id} (venv={venv_python}, timeout={eval_timeout:.0f}s)")
    execution_t0 = time.perf_counter()
    ld_prefix = ""
    resp = await sandbox.exec_shell(
        f"{ld_prefix}{venv_python} -m pytest --disable-warnings -q {hidden_tests_dir}",
        workdir="/tmp",
        timeout=eval_timeout,
    )
    # Merge stderr like the benchmark's eval_sample does (stdout + stderr) so
    # collection errors and tracebacks stay visible in eval_report.
    output = (resp.stdout or "") + (resp.stderr or "")
    exit_code = resp.exit_code
    execution_time = time.perf_counter() - execution_t0

    logger.info(
        f"eval {example_id}: extracted {len(code)} chars from answer "
        f"({len(metadata.get('answer') or '')} chars), exit_code={exit_code}"
    )
    result["eval_completed"] = exit_code == 0
    result["eval_exit_code"] = exit_code
    result["eval_execution_time"] = execution_time
    result["eval_report"] = output[-2000:] if isinstance(output, str) else ""
    result["resolved"] = exit_code == 0

    if not result["resolved"]:
        logger.warning(f"instance {example_id} did not pass hidden tests (exit_code={exit_code})")
    logger.info(f"reward for {example_id}: resolved={result['resolved']}")

    return result
