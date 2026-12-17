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

# Repo-local copy of the benchmark's grading tests (byte-identical to
# GitChameleonBenchmark/dataset/hidden_tests, 329 files). The trainer container
# cannot see the host's benchmark checkout, so the reward stages the single
# needed test into the sandbox from here instead of reading the image's copy.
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
    wrong for agent transcripts: measured on 652 training sessions, 94.6% of
    answers contain multiple blocks (thinking -> scratch drafts -> final
    answer), and the first block is frequently a fragment (syntax error,
    missing imports). 48% of the resulting failures were false negatives --
    the last block passed the hidden tests. So: skip placeholder blocks, then
    prefer the LAST candidate (final answers conventionally come last) and
    break ties by length.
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


# ---------------------------------------------------------------------------
# Shaped training reward (patch 0006 "add testcase pass ratio into reward")
#
# Binary resolved=0/1 gives one bit per episode: with n=4 rollouts per prompt
# most groups are all-0 or all-1, so the GRPO advantage is exactly 0 and the
# actor update is a no-op (actor/loss and grad_norm pinned at 0 -- observed on
# run 1201_1006 from step 3 on). The dense signal below keeps ``resolved`` as
# the evaluation metric while the *training* reward gets partial credit for the
# hidden tests that do pass.
# ---------------------------------------------------------------------------
def parse_pytest_counts(output: str | None) -> tuple[int, int]:
    """Return ``(passed, total)`` from a pytest summary (``1 failed, 7 passed``)."""
    import re as _re

    text = output or ""
    passed = failed = 0
    for num, kind in _re.findall(r"(\d+) (failed|passed|error|errors)", text):
        n = int(num)
        if kind == "passed":
            passed += n
        else:
            failed += n
    return passed, passed + failed


@functools.lru_cache(maxsize=4)
def load_stub_baseline(path: str) -> dict:
    """Load ``{example_id: {"passed": int, "total": int}}`` (unmodified starter results)."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        logger.info("loaded stub baseline: %d samples from %s", len(data), path)
        return data
    except Exception as exc:  # noqa: BLE001 - shaping degrades to stub=0
        logger.warning("could not load stub baseline %s: %s", path, exc)
        return {}


def shaped_reward(
    *,
    passed: int,
    total: int,
    stub_passed: int = 0,
    stub_total: int = 0,
    alpha: float = 0.5,
) -> float:
    """Training reward: stub-normalised per-test success ratio + full-pass bonus.

    ``ratio = clamp((p/n - s/n) / (1 - s/n), 0, 1)`` where ``s`` is the number of
    hidden tests the *unmodified starter code* already passes for this sample, so
    "do nothing" scores 0 and "all tests pass" scores 1. The final reward mixes it
    with a full-pass bonus:

        reward = alpha * ratio + (1 - alpha) * 1[p == n]

    ``alpha=0.5`` keeps dense partial signal while making a resolved sample
    strictly better than any partial one.
    """
    if total <= 0:
        return 0.0
    p_ratio = passed / total
    s_ratio = (stub_passed / stub_total) if stub_total > 0 else 0.0
    span = 1.0 - min(max(s_ratio, 0.0), 1.0)
    if span <= 1e-9:
        ratio = 0.0
    else:
        ratio = (p_ratio - s_ratio) / span
    ratio = min(max(ratio, 0.0), 1.0)
    full = 1.0 if passed >= total and total > 0 else 0.0
    return float(alpha * ratio + (1.0 - alpha) * full)


def _trunc(value: object, limit: int) -> object:
    """Truncate long string/bytes to ``limit`` chars with an ellipsis marker."""
    if not isinstance(value, str):
        return value
    if len(value) <= limit:
        return value
    return f"{value[:limit]}…[+{len(value) - limit} chars]"


def _compact_agent_trace(agent_trace: dict | None) -> dict | None:
    """Condense the agent transcript for the per-example reward record.

    Keeps, per message: role, thinking/content (truncated), reasoning_content if the
    model emits it separately, tool-call names + arguments (truncated), and tool
    results (truncated). The full transcript is saved separately by
    :func:`dump_reward_record` as ``<example_id>.trajectory.json``.
    """
    if not isinstance(agent_trace, dict):
        return None
    info = agent_trace.get("info") or {}
    messages = agent_trace.get("messages") or []
    compact = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        entry: dict[str, object] = {"role": msg.get("role")}
        if msg.get("content") is not None:
            entry["content"] = _trunc(msg.get("content"), 2000)
        if msg.get("reasoning_content") is not None:
            entry["reasoning_content"] = _trunc(msg.get("reasoning_content"), 2000)
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            entry["tool_calls"] = [
                {
                    "name": (tc.get("function") or {}).get("name"),
                    "arguments": _trunc((tc.get("function") or {}).get("arguments"), 1500),
                }
                for tc in tool_calls
                if isinstance(tc, dict)
            ]
        if msg.get("role") == "tool":
            entry["tool_call_id"] = msg.get("tool_call_id")
            entry["name"] = msg.get("name")
        compact.append(entry)
    return {
        "finished": agent_trace.get("finished"),
        "info": {
            k: info.get(k)
            for k in ("steps", "num_tool_calls", "timeouts", "errors", "total_tokens", "termination_reason")
            if k in info
        },
        "num_messages": len(messages),
        "messages": compact,
    }


def dump_reward_record(
    *,
    metadata: dict,
    code: str,
    output: str | None,
    exit_code: int | None,
    eval_report: str | None,
    resolved: bool,
    prompt: object = None,
    agent_trace: dict | None = None,
) -> str | None:
    """Write one per-example reward record to ``<root>/step_{n}/{example_id}.json``.

    The root comes from ``GC_REWARD_LOG_DIR`` (set by ``run_train_adx.sh`` to the
    experiment log dir ``.../logs/gc_v2_<mmdd_HHMM>`` and forwarded to the Ray
    actors via the verl runtime_env). The global step and train/val partition are
    injected by the framework through ``metadata["global_steps"]`` /
    ``metadata["partition_id"]`` (see ``framework.py`` / ``task_runner.py``).

    When ``agent_trace`` is provided (the react agent's transcript + stats), the
    record also embeds a condensed trace (thinking / chain-of-thought / tool
    calls / observations) and the FULL transcript is written to a sibling
    ``<example_id>.trajectory.json``.

    Best-effort: any failure only logs a warning -- it must never break the reward.
    """
    root = os.environ.get("GC_REWARD_LOG_DIR")
    if not root:
        return None
    try:
        example_id = str(metadata.get("example_id", "?"))
        if "/" in example_id or "\\" in example_id:
            example_id = example_id.replace("/", "_").replace("\\", "_")
        step = metadata.get("global_steps")
        step_dir = f"step_{int(step)}" if step is not None else "step_None"
        out_dir = os.path.join(root, step_dir)
        os.makedirs(out_dir, exist_ok=True)

        if agent_trace:
            # 1) full trajectory side-car file (thinking + every tool call + every observation)
            traj_payload = {
                "example_id": str(metadata.get("example_id", "?")),
                "global_steps": int(step) if step is not None else None,
                "partition_id": metadata.get("partition_id"),
                "finished": agent_trace.get("finished"),
                "info": agent_trace.get("info") or {},
                "messages": agent_trace.get("messages") or [],
            }
            traj_path = os.path.join(out_dir, f"{example_id}.trajectory.json")
            with open(f"{traj_path}.{os.getpid()}.tmp", "w", encoding="utf-8") as f:
                json.dump(traj_payload, f, ensure_ascii=False, indent=2)
            os.replace(f"{traj_path}.{os.getpid()}.tmp", traj_path)

        record = {
            "example_id": str(metadata.get("example_id", "?")),
            "global_steps": int(step) if step is not None else None,
            "partition_id": metadata.get("partition_id"),
            "prompt": prompt if prompt is not None else metadata.get("prompt"),
            "metadata_answer": metadata.get("answer", ""),
            "extracted_code": code,
            "output": output,
            "exit_code": exit_code,
            "eval_report": eval_report,
            "resolved": bool(resolved),
            "test_passed": metadata.get("_test_passed"),
            "test_total": metadata.get("_test_total"),
            "test_pass_ratio": ((metadata.get("_test_passed") or 0) / metadata.get("_test_total"))
            if metadata.get("_test_total")
            else 0.0,
            "stub_passed": metadata.get("_stub_passed"),
            "stub_total": metadata.get("_stub_total"),
            "shaped_reward": metadata.get("_shaped_reward"),
            # metadata | local | sandbox | missing -- "sandbox" means the
            # in-sandbox /app/hidden_tests copy was needed (deprecated path).
            "hidden_test_source": metadata.get("_hidden_test_source"),
            "agent_trace": _compact_agent_trace(agent_trace),
        }
        path = os.path.join(out_dir, f"{example_id}.json")
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return path
    except Exception as exc:  # noqa: BLE001 - best effort recording
        logger.warning("reward dump failed for example %s: %s", metadata.get("example_id"), exc)
        return None


async def compute_reward(
    metadata: dict,
    sandbox,
    eval_timeout: float = 240.0,
    compat_libs_dir: str | None = None,
    prompt: object = None,
    agent_trace: dict | None = None,
    stub_baseline_path: str | None = None,
    reward_alpha: float = 0.5,
) -> dict:
    """Score one GitChameleon instance inside the sandbox.

    Reward semantics (binary): run the *hidden* pytest tests against the
    reference solution from the dataset. ``resolved`` is true when the hidden
    tests all pass; ``eval_report`` carries the pytest output.

    The sandbox image (``gitchameleon/gcham_venv_<key>``) already contains the
    version-pinned venv and the hidden tests at ``/tmp/hidden_tests``.

    ``compat_libs_dir`` is prepended to ``LD_LIBRARY_PATH`` when the sandbox base
    image is newer than the one the venvs were built in: the pyenv interpreters
    are Ubuntu 20.04 builds, so on a 22.04 base they need ``libffi.so.7`` /
    ``libssl.so.1.1`` / ``libcrypto.so.1.1`` (see bootstrap.py).
    """
    result: dict = {
        "eval_completed": False,
        "eval_execution_time": None,
        "eval_report": None,
        "resolved": False,
        # shaped-reward fields (training signal; ``resolved`` stays the binary metric)
        "test_passed": 0,
        "test_total": 0,
        "test_pass_ratio": 0.0,
        "stub_passed": 0,
        "stub_total": 0,
        "shaped_reward": 0.0,
    }

    example_id = metadata.get("example_id", "?")
    code = extract_code(metadata.get("answer", ""))
    hidden_tests_dir = "/tmp/hidden_tests"
    venv_key = str(metadata.get("venv_key") or "")

    # Prefer the sample's version-locked venv, else the reference venv.
    venv_python = (
        f"/app/.dataset_venvs/gcham_venv_{venv_key}/bin/python"
        if venv_key
        else "/app/.dataset_venvs/gcham_venv_927f7310e738/bin/python"
    )
    # Hidden test source, in order: the sample metadata, the repo-local copy
    # (``datasets/hidden_tests``), and only as a deprecated fallback the
    # in-sandbox ``/app/hidden_tests``. The fallback matters because the image
    # ships the grading tests inside the agent's own workspace: on 1211_0726 the
    # policy learned to ``ls``/``cat``/``unittest`` them (0% -> 44% of rollouts
    # over 51 steps), which inflates validation. ``task.py`` deletes that dir
    # before the agent starts, so the fallback should never fire in training.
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
            logger.warning("could not read hidden test from %s: %s", local_path, exc)
    if not hidden_test:
        logger.warning(
            "hidden test for %s not in metadata nor %s -- falling back to the "
            "in-sandbox copy /app/hidden_tests/test_sample_%s.py (deprecated: the "
            "agent can read that file; task.py removes it before the agent runs)",
            example_id,
            local_path,
            example_id,
        )
        try:
            raw = await sandbox.read_file(f"/app/hidden_tests/test_sample_{example_id}.py")
            hidden_test = raw.decode("utf-8", errors="replace")
            hidden_test_source = "sandbox"
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.warning("could not read hidden test from sandbox: %s", exc)
            hidden_test = ""
    result["hidden_test_source"] = hidden_test_source or "missing"
    if not hidden_test:
        result = {**result, "eval_report": "hidden test unavailable in sandbox"}
        dump_reward_record(
            metadata=metadata,
            code=code,
            output=None,
            exit_code=None,
            eval_report="hidden test unavailable in sandbox",
            resolved=False,
            prompt=prompt,
            agent_trace=agent_trace,
        )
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
    if compat_libs_dir:
        # bash expands the default-value form, so an existing LD_LIBRARY_PATH is kept.
        # (plain string, not f-string: the braces must reach bash unescaped)
        ld_prefix = "LD_LIBRARY_PATH=" + shlex.quote(compat_libs_dir) + "${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} "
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

    # ---- shaped training reward: stub-normalised per-test ratio + full-pass bonus ----
    passed, total = parse_pytest_counts(output)
    stub = load_stub_baseline(stub_baseline_path) if stub_baseline_path else {}
    stub_entry = stub.get(str(example_id)) or {}
    stub_passed = int(stub_entry.get("passed", 0) or 0)
    stub_total = int(stub_entry.get("total", 0) or 0)
    if total == 0 and result["resolved"]:
        # e.g. zero tests collected but exit 0 -> treat as full pass of one case
        passed, total = 1, 1
    shaped = shaped_reward(
        passed=passed,
        total=total,
        stub_passed=stub_passed,
        stub_total=stub_total,
        alpha=reward_alpha,
    )
    result.update(
        {
            "test_passed": passed,
            "test_total": total,
            "test_pass_ratio": (passed / total) if total else 0.0,
            "stub_passed": stub_passed,
            "stub_total": stub_total,
            "shaped_reward": shaped,
        }
    )
    logger.info(
        "shaped reward for %s: passed=%d/%d stub=%d/%d -> ratio=%.3f shaped=%.3f (resolved=%s)",
        example_id,
        passed,
        total,
        stub_passed,
        stub_total,
        result["test_pass_ratio"],
        shaped,
        result["resolved"],
    )

    if not result["resolved"]:
        logger.warning(f"instance {example_id} did not pass hidden tests (exit_code={exit_code})")
    logger.info(f"reward for {example_id}: resolved={result['resolved']}")

    dump_reward_record(
        metadata={
            **metadata,
            "_test_passed": result.get("test_passed"),
            "_test_total": result.get("test_total"),
            "_stub_passed": result.get("stub_passed"),
            "_stub_total": result.get("stub_total"),
            "_shaped_reward": result.get("shaped_reward"),
            "_hidden_test_source": result.get("hidden_test_source"),
        },
        code=code,
        output=output,
        exit_code=exit_code,
        eval_report=result["eval_report"],
        resolved=result["resolved"],
        prompt=prompt,
        agent_trace=agent_trace,
    )

    return result
