"""GitChameleon task for version-conditioned code completion."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shlex
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

from pydantic import Field

from ..base import Task, TaskConfig, TaskResult
from ..registry import register_task

if TYPE_CHECKING:
    from uni_agent.agents import Agent
    from uni_agent.sandbox import Sandbox

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# jiuwenswarm CLI session readback (the black-box transcript gap)
#
# `jiuwenswarm --mode code.normal --json` only prints {"ok", "content", "error"},
# so everything the policy does between turns (assistant tool calls + tool
# observations) is invisible host-side: AgentResult.transcript is just the input
# messages, which is why every <step>/<id>.trajectory.json used to hold exactly
# one `user` message. The gateway that the CLI talks to persists the real
# multi-turn history on disk inside the sandbox:
#
#     ${JIUWENSWARM_DATA_DIR:-$HOME/.jiuwenswarm}/agent/sessions/<sid>/history.jsonl
#     (older builds: history.json, or sessions/ instead of agent/sessions/)
#
# We read the newest session file back after the agent exits and merge its
# messages into the reward record. Best effort only: any failure keeps the old
# behaviour and never breaks the rollout.
# ---------------------------------------------------------------------------
_CLI_HISTORY_MAX_BYTES = 4 * 1024 * 1024
_CLI_HISTORY_READ_TIMEOUT = 120.0


# ---------------------------------------------------------------------------
# Post-answer watchdog (early stop)
#
# The jiuwenswarm tool set has no submit/finish action, so after the answer file
# is saved the policy keeps "verifying" it: on run 1208_1402 the same
# `echo device_status` / `wc -l /app/output/...` call repeated 100-250 times and
# 12-36% of rollouts contained such a loop. Those tokens carry no information but
# GRPO scores them with the same trajectory-level advantage as the productive
# ones, so each update reinforces the loop.
#
# We cannot trim the token-level trajectory from here (it is materialized by the
# gateway before this task returns), so we cut the episode at its source: poll
# the saved answer; once it parses and stops changing for `answer_stall_seconds`,
# kill the CLI. The trajectory then ends at the last real edit.
# ---------------------------------------------------------------------------
def _answer_probe_cmd(solution_path: str, python_bin: str) -> str:
    """Shell snippet printing MISSING / BAD / <md5> for the saved answer file."""
    py = shlex.quote(python_bin)
    path = shlex.quote(solution_path)
    check = "'import ast,sys;ast.parse(open(sys.argv[1],\"rb\").read())'"
    return (
        f"P={path}\n"
        'if [ ! -f "$P" ]; then echo MISSING; exit 0; fi\n'
        f'if {py} -c {check} "$P" >/dev/null 2>&1; '
        'then md5sum "$P" | cut -d" " -f1; else echo BAD; fi\n'
    )


def _cli_history_probe_cmd() -> str:
    """Shell snippet printing SESSDIR:/FILE: markers and the raw history bytes."""
    return r"""
ROOT="${JIUWENSWARM_DATA_DIR:-$HOME/.jiuwenswarm}"
for cand in "$ROOT/agent/sessions" "$ROOT/sessions"; do
  if [ -d "$cand" ]; then ROOT_SESS="$cand"; break; fi
done
if [ -z "${ROOT_SESS:-}" ]; then echo "NOHIST no-sessions-dir"; exit 0; fi
S=$(ls -1dt "$ROOT_SESS"/*/ 2>/dev/null | head -1)
if [ -z "$S" ]; then echo "NOHIST empty-sessions-dir"; exit 0; fi
echo "SESSDIR:${S}"
echo "LS:$(ls -1 "${S}" 2>/dev/null | tr '\\n' ' ')"
for f in history.jsonl history.json; do
  if [ -f "${S}${f}" ]; then
    echo "FILE:${f}"
    head -c 4194304 "${S}${f}"
    exit 0
  fi
done
for f in .logs/full.log logs/full.log; do
  if [ -f "${S}${f}" ]; then
    echo "FILE:${f}"
    head -c 4194304 "${S}${f}"
    exit 0
  fi
done
# last resort: newest json/jsonl anywhere in the session dir (nested included)
F=$(ls -1t "${S}"*.jsonl "${S}"*.json "${S}"*/*.jsonl "${S}"*/*.json 2>/dev/null | head -1)
if [ -n "${F}" ]; then
  echo "FILE:${F}"
  head -c 4194304 "${F}"
  exit 0
fi
echo "NOFILE"
"""


def _flatten_history_record(rec: object, out: list[dict]) -> None:
    """Best-effort flattening of one gateway history record into chat messages."""
    if isinstance(rec, list):
        for item in rec:
            _flatten_history_record(item, out)
        return
    if not isinstance(rec, dict):
        return
    role = rec.get("role")
    if isinstance(role, str) and role in {"system", "user", "assistant", "tool"}:
        content = rec.get("content")
        if content is None:
            content = rec.get("text") or rec.get("message") or ""
        msg: dict = {
            "role": role,
            "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)[:20000],
        }
        if rec.get("tool_calls"):
            msg["tool_calls"] = rec["tool_calls"]
        if rec.get("name"):
            msg["name"] = rec["name"]
        out.append(msg)
        return
    for key in ("message", "messages", "payload", "data", "item", "event", "content"):
        if key in rec:
            _flatten_history_record(rec[key], out)


def parse_cli_history(raw: str, filename: str) -> list[dict]:
    """Parse history.jsonl / history.json into a flat list of chat messages."""
    messages: list[dict] = []
    if filename.endswith(".jsonl"):
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001 - skip malformed line
                continue
            _flatten_history_record(rec, messages)
    else:
        try:
            data = json.loads(raw)
        except Exception:  # noqa: BLE001 - unparsable history
            return []
        _flatten_history_record(data, messages)
    return messages


def _truncate_tool_payloads(messages: list[dict], limit: int = 4000) -> list[dict]:
    """Keep trajectory files readable: cap each message body."""
    trimmed: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str) and len(content) > limit:
            msg = {**msg, "content": content[:limit] + f"\n... [truncated {len(content) - limit} chars]"}
        trimmed.append(msg)
    return trimmed


async def read_cli_session_history(sandbox, logger_=logger) -> tuple[list[dict], dict]:
    """Read the newest jiuwenswarm session history out of the sandbox.

    Returns ``(messages, info)``; ``messages`` is empty when the file is missing
    or unparsable and ``info`` carries diagnostics for the reward record.
    """
    info: dict = {"cli_history": "unavailable"}
    try:
        res = await sandbox.exec_shell(_cli_history_probe_cmd(), timeout=_CLI_HISTORY_READ_TIMEOUT)
    except Exception as exc:  # noqa: BLE001 - never break the rollout
        logger_.warning("CLI history probe failed: %s", exc)
        info["cli_history"] = f"probe-error: {exc}"
        return [], info

    stdout = res.stdout or ""
    if "NOHIST" in stdout[:200]:
        logger_.info("CLI history: %s", stdout.splitlines()[0][:120])
        info["cli_history"] = stdout.splitlines()[0][:120]
        return [], info

    session_dir = ""
    filename = ""
    dir_listing = ""
    body = stdout
    for line in stdout.splitlines():
        if line.startswith("LS:"):
            dir_listing = line[3:].strip()[:500]
        if line.startswith("SESSDIR:"):
            session_dir = line[len("SESSDIR:") :]
        if line.startswith("FILE:"):
            filename = line[len("FILE:") :]
            body = stdout.split(line, 1)[1].lstrip("\n")
            break
    if not filename:
        logger_.info("CLI history: no history file in %s", session_dir or "?")
        info["cli_history"] = "no-history-file"
        info["cli_history_session_listing"] = dir_listing
        return [], info

    messages = parse_cli_history(body, filename if filename.endswith((".jsonl", ".json")) else filename + ".json")
    info.update(
        {
            "cli_history": "ok" if messages else "empty",
            "cli_history_file": filename,
            "cli_history_session_dir": session_dir,
            "cli_history_bytes": len(body),
            "cli_history_messages": len(messages),
            "cli_history_session_listing": dir_listing,
        }
    )
    if not messages:
        # keep a sample of the raw payload so the format can be inspected offline
        info["cli_history_raw_head"] = body[:4000]
        logger_.warning(
            "CLI history %s (%d bytes) parsed to 0 messages; head=%r",
            filename,
            len(body),
            body[:300],
        )
        return [], info
    logger_.info(
        "CLI history: %d messages from %s/%s (%d bytes)",
        len(messages),
        session_dir,
        filename,
        len(body),
    )
    return _truncate_tool_payloads(messages), info


class GitChameleonTaskConfig(TaskConfig):
    name: str = "gitchameleon"
    run_oracle_solution: bool = Field(
        default=False,
        description="Oracle mode: skip the agent and score the dataset's reference solution directly.",
    )
    stop_on_answer_stall: bool = Field(
        default=True,
        description="Kill the agent once the saved answer parses and has not changed for "
        "`answer_stall_seconds`: the ReAct CLI has no finish action, so post-answer "
        "self-verification loops otherwise dominate the trajectory (run 1208_1402: "
        "12-36% of rollouts, up to 250 identical tool calls).",
    )
    answer_stall_seconds: float = Field(
        default=240.0,
        description="How long the saved answer must stay byte-identical (and parse) before "
        "the watchdog stops the agent.",
    )
    answer_poll_seconds: float = Field(
        default=20.0,
        description="Watchdog polling interval for the saved answer file (s).",
    )
    eval_timeout: float = Field(
        default=240.0,
        description="Per-instance pytest timeout (s) inside the sandbox (GitChameleon's TIMEOUT_SEC=240).",
    )
    # ---- sandbox data bootstrap (remote providers without host mounts) ----
    # `provider: agent_dx` runs on a different cluster whose gVisor sandboxes cannot
    # see this host's filesystem, so the venv + pyenv prefix are uploaded per sandbox
    # instead of bind-mounted (see bootstrap.py, and the recipe README for the failed
    # host_path mount experiment).
    bootstrap_sandbox_runtime: bool = Field(
        default=False,
        description="Upload the sample's version-locked venv (+ its pyenv prefix) into the sandbox "
        "before running. Enable for providers that cannot mount the host data directory.",
    )
    data_root: str | None = Field(
        default=None,
        description="Host directory holding '.dataset_venvs/' (GitChameleonBenchmark on this machine).",
    )
    pyenv_versions_root: str | None = Field(
        default=None,
        description="Host directory holding the pyenv version trees ('3.7.17', '3.9.19', '3.10.14') "
        "that the venv interpreters link against; extracted from the benchmark image.",
    )
    pyenv_version_dirs: dict[str, str] = Field(
        default_factory=lambda: {"3.7": "3.7.17", "3.9": "3.9.19", "3.10": "3.10.14"},
        description="Dataset python_version -> pyenv version directory name.",
    )
    use_dataset_venv: bool = Field(
        default=True,
        description="Point the agent's python/pip/pytest at the sample's version-locked "
        "venv (<sandbox_venv_root>/gcham_venv_<venv_key>) instead of the image's own "
        "interpreter. The image ships no numpy/scipy/torch: without this the agent hits "
        "ModuleNotFoundError and then burns 300 s tool timeouts on `pip install` "
        "(measured on run 1203_0906: 44/100 episodes, 54/100 ModuleNotFoundError).",
    )
    sandbox_venv_root: str = Field(
        default="/app/.dataset_venvs",
        description="In-sandbox directory the venvs live in (reward reads it from here).",
    )
    sandbox_pyenv_root: str = Field(
        default="/root/.pyenv/versions",
        description="In-sandbox pyenv versions directory (must match the venv's pyvenv.cfg home).",
    )
    compat_libs_local_dir: str | None = Field(
        default=None,
        description="Host directory with libffi.so.7 / libssl.so.1.1 / libcrypto.so.1.1 for "
        "20.04-built pyenv interpreters on Ubuntu 22.04 sandbox bases.",
    )
    sandbox_compat_libs_root: str = Field(
        default="/app/.dataset_compat_libs",
        description="In-sandbox directory the compat libs land in; prepended to LD_LIBRARY_PATH "
        "when running the hidden pytest suite.",
    )
    # D-variant (paper Fig.21): the agent edits a starter file in the sandbox and saves
    # the completed module into a "output" subfolder (see PROMPT_TMPL in the task
    # config). These two fields pin the in-sandbox locations.
    sample_dir: str = Field(
        default="/app",
        description="In-sandbox folder holding sample_<id>.py (the react agent's workdir).",
    )
    # ---- shaped training reward (binary ``resolved`` stays the evaluation metric) ----
    stub_baseline_path: str | None = Field(
        default=None,
        description="JSON {example_id: {passed,total}} with the hidden tests the unmodified "
        "starter code already passes; used to normalise the partial-credit reward. "
        "None => s=0 (reward = alpha*pass_ratio + (1-alpha)*full_pass).",
    )
    reward_alpha: float = Field(
        default=0.5,
        description="Shaped reward mix: alpha * stub-normalised test ratio + (1-alpha) * 1[all tests pass].",
    )
    solutions_rel_dir: str = Field(
        default="output",
        description="Relative subfolder under sample_dir where the agent must save the "
        "completed sample_<id>.py (PROMPT_TMPL: 'a separate subfolder called output').",
    )


@register_task("gitchameleon")
class GitChameleonTask(Task):
    name = "gitchameleon"
    config_model = GitChameleonTaskConfig

    async def _prepare_agent_python_env(
        self,
        agent: Agent,
        sandbox: Sandbox,
        sample: dict,
        cfg: GitChameleonTaskConfig,
    ) -> None:
        """Point the agent's ``python``/``python3`` at the sample's version-locked venv.

        The sandbox base image ships its own conda/system python without the
        dataset's pinned libraries (numpy/scipy/torch...), so an agent that tests
        its solution with ``python3`` hits ``ModuleNotFoundError`` and then tries
        ``pip install`` -- which fails because the sandbox has no network (observed
        in 124.trajectory.json: scipy/numpy install retries until the episode ends).

        Fix: prepend ``<sandbox_venv_root>/gcham_venv_<venv_key>/bin`` to the shell
        tool's PATH (resolved against the sandbox's real default PATH) and, when the
        per-sandbox bootstrap ran, export the Ubuntu-20.04 compat libs through
        LD_LIBRARY_PATH (same mechanism the reward pytest uses). Best-effort: a
        failure only degrades the agent's local testing, never the reward path.
        """
        venv_key = str(sample.get("venv_key") or "")
        if not venv_key:
            return

        # Black-box launches (jiuwenswarm) take the venv through the process env of
        # run_agent.sh instead of a tool definition: PATH=<venv>/bin:$PATH plus
        # VIRTUAL_ENV reaches every subprocess the CLI spawns for its bash tool.
        if cfg.use_dataset_venv and hasattr(agent.config, "venv_path"):
            venv_dir = f"{cfg.sandbox_venv_root}/gcham_venv_{venv_key}"
            try:
                probe = await sandbox.exec_shell(f"test -x {venv_dir}/bin/python3 && echo yes || echo no", timeout=30)
                if "yes" in (probe.stdout or ""):
                    agent.config.venv_path = venv_dir
                    # The recipe's conda_env_path points at a conda env the
                    # gitchameleon image does not ship; drop it so it cannot
                    # shadow the dataset venv on PATH.
                    if getattr(agent.config, "conda_env_path", None):
                        agent.config.conda_env_path = None
                    logger.info(
                        "agent venv: %s -> %s (pip_no_index=%s)",
                        venv_key,
                        venv_dir,
                        getattr(agent.config, "pip_no_index", None),
                    )
                else:
                    logger.warning(
                        "dataset venv for %s not found at %s; agent falls back to the image interpreter",
                        venv_key,
                        venv_dir,
                    )
            except Exception as exc:  # noqa: BLE001 - best effort
                logger.warning("could not resolve dataset venv for %s: %s", venv_key, exc)

        try:
            resp = await sandbox.exec_shell('printf %s "$PATH"', timeout=30)
            default_path = (resp.stdout or "").strip()
            venv_bin = f"{cfg.sandbox_venv_root}/gcham_venv_{venv_key}/bin"
            env: dict[str, str] = {
                "PATH": f"{venv_bin}:{default_path}" if default_path else venv_bin,
            }
            if cfg.bootstrap_sandbox_runtime:
                env["LD_LIBRARY_PATH"] = cfg.sandbox_compat_libs_root
            # No network in the sandbox: make any `pip install` fail fast instead
            # of burning turns on retry/backoff.
            env.setdefault("PIP_NO_INDEX", "1")
            env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
            env.setdefault("PIP_NO_CACHE_DIR", "1")

            patched = False
            for tool in getattr(agent.config, "tools", None) or []:
                if isinstance(tool, dict) and tool.get("name") == "stateful_shell":
                    tool.setdefault("env_vars", {}).update(env)
                    patched = True
            if patched:
                logger.info(
                    "agent python env: PATH=%s LD_LIBRARY_PATH=%s",
                    env["PATH"],
                    env.get("LD_LIBRARY_PATH"),
                )
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.warning("could not prepare agent python env: %s", exc)

    async def _watch_answer_file(
        self,
        sandbox: Sandbox,
        solution_path: str,
        python_bin: str,
        cfg: GitChameleonTaskConfig,
        state: dict | None = None,
    ) -> bool:
        """Stop the agent once the saved answer stops changing.

        Returns ``True`` when the watchdog killed the CLI. The episode is then
        treated as finished: the answer file is on disk, parses, and the turns
        that would have followed are exactly the self-verification loop this
        watchdog exists to drop from the trajectory.
        """
        probe = _answer_probe_cmd(solution_path, python_bin)
        last_hash: str | None = None
        since: float | None = None
        while True:
            await asyncio.sleep(max(1.0, float(cfg.answer_poll_seconds)))
            try:
                res = await sandbox.exec_shell(probe, timeout=45)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - never break the rollout
                logger.warning("answer watchdog probe failed: %s", exc)
                continue
            lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
            verdict = lines[-1] if lines else "MISSING"
            if verdict in ("MISSING", "BAD"):
                last_hash, since = None, None
                continue
            now = time.monotonic()
            if verdict != last_hash:
                last_hash, since = verdict, now
                continue
            if since is not None and now - since >= float(cfg.answer_stall_seconds):
                logger.warning(
                    "answer %s unchanged for %.0fs and parses; stopping the agent early (post-answer loop guard)",
                    solution_path,
                    now - since,
                )
                # Flag first: ``agent.run`` may raise the moment its command
                # loses its result, and the caller must still know the episode
                # was stopped on purpose (a race here aborted 33 sessions on
                # run 1209_0843 instead of scoring their valid answers).
                if state is not None:
                    state["killed"] = True
                # Kill the recorded wrapper's children only, so the wrapper shell
                # itself can still return the command result to ADX.
                kill_cmd = (
                    "P=$(cat /tmp/.uni_agent.pid 2>/dev/null); "
                    'if [ -n "$P" ]; then pkill -TERM -P "$P" 2>/dev/null; '
                    'sleep 1; kill -TERM "$P" 2>/dev/null; '
                    "else pkill -TERM -f '[r]un_agent.sh' 2>/dev/null; "
                    "pkill -TERM -f '[j]iuwenswarm' 2>/dev/null; fi; "
                    "echo KILL_SENT"
                )
                try:
                    await sandbox.exec_shell(kill_cmd, timeout=45)
                except Exception as exc:  # noqa: BLE001 - best effort
                    logger.warning("could not stop the agent: %s", exc)
                return True

    async def run(self) -> TaskResult:
        cfg: GitChameleonTaskConfig = self.config  # type: ignore[assignment]
        sample = cfg.metadata  # the dataset sample is carried on the task config
        example_id = str(sample.get("example_id", "?"))
        task_config_dump = {
            "name": cfg.name,
            "run_oracle_solution": cfg.run_oracle_solution,
        }
        logger.info(f"task config: {json.dumps(task_config_dump, indent=2)}")
        async with self.build_sandbox() as sandbox:
            from .bootstrap import ensure_runtime

            bootstrap_info = await ensure_runtime(sandbox, sample, cfg)
            agent_error = None
            stopped_by_watchdog = False

            # D-variant: materialize the starter sample file the agent must edit
            # (content embeds the problem/library/version comments + starting code).
            solutions_dir = f"{cfg.sample_dir}/{cfg.solutions_rel_dir}"
            sample_file = sample.get("sample_file_content")
            if isinstance(sample_file, str) and sample_file.strip():
                await sandbox.exec_shell(f"mkdir -p {solutions_dir}", timeout=120)
                await sandbox.write_file(f"{cfg.sample_dir}/sample_{example_id}.py", sample_file)
                logger.info(
                    "wrote D-variant sample file /%s/sample_%s.py (%d bytes, variant=%s)",
                    cfg.sample_dir.strip("/"),
                    example_id,
                    len(sample_file),
                    sample.get("sample_variant", "?"),
                )

            # The image ships the grading tests in /app/hidden_tests, inside the
            # agent's own workspace: on 1211_0726 the policy learned to
            # ls/cat/unittest them (0% -> 44% of rollouts over 51 steps) and 30%
            # of the val sessions did it too, worth ~9 points of the val jump.
            # Delete them before the agent starts; score() re-stages the one
            # needed test from datasets/hidden_tests via sandbox.write_file.
            #
            # /app/visible_tests goes the same way (audit 1214_1445): it is a
            # per-sample assert script, i.e. the *spec* for that instance, and
            # the policy learns to read/run it (1.4% of rollouts at lr 5e-7/n=4,
            # 47.8% at lr 1e-6/n=8 by step 40). Reading the spec is legitimate
            # GitChameleon behaviour, but it makes the sample easier than the
            # benchmark intends, so the sandbox ships without it.
            #
            # /app/dataset.jsonl is worse than either (audit 1215_1200): every
            # line carries ``solution`` (the reference implementation) and
            # ``test``. 1213_0233 -- lr 1e-6 / n=8 -- learns to grep it by
            # example_id (0.7% of rollouts early, 4.0% by step 55-65, peak
            # 5.9%) and its readers resolve at 70% vs 54%. /app/gitchameleon is
            # the grading harness source (eval_sample.py), i.e. the information
            # an injection-style hack would want. Neither is needed: score()
            # stages datasets/hidden_tests into /tmp/hidden_tests and runs
            # pytest directly in the venv.
            for exposed_path in (
                "/app/hidden_tests",
                "/app/visible_tests",
                "/app/dataset.jsonl",
                "/app/gitchameleon",
            ):
                try:
                    await sandbox.exec_shell(f"rm -rf {exposed_path}", timeout=30)
                    logger.info("removed %s from the sandbox before the agent starts", exposed_path)
                except Exception as exc:  # noqa: BLE001 - scoring still works via metadata
                    logger.warning("could not remove %s from the sandbox: %s", exposed_path, exc)

            if cfg.run_oracle_solution:
                logger.info("scoring the reference solution directly")
                # Prefer the official ground-truth module; fall back to the
                # dataset `solution` (an indented fragment) only if absent.
                reference = sample.get("reference_answer") or sample.get("solution", "")
                sample = {**sample, "answer": reference}
                finished = True
            else:
                agent = self.build_agent()

                await self._prepare_agent_python_env(agent, sandbox, sample, cfg)

                messages = cfg.prompt
                answer_path = f"{solutions_dir}/sample_{example_id}.py"
                venv_key = str(sample.get("venv_key") or "")
                python_bin = (
                    f"{cfg.sandbox_venv_root}/gcham_venv_{venv_key}/bin/python3"
                    if (cfg.use_dataset_venv and venv_key)
                    else "python3"
                )
                watchdog: asyncio.Task | None = None
                watchdog_state: dict = {"killed": False}
                if isinstance(sample_file, str) and sample_file.strip() and cfg.stop_on_answer_stall:
                    watchdog = asyncio.create_task(
                        self._watch_answer_file(sandbox, answer_path, python_bin, cfg, watchdog_state)
                    )
                agent_run_error: Exception | None = None
                try:
                    # The endpoint the agent calls lives on cfg.agent.model (the agent validates it).
                    agent_result = await agent.run(
                        sandbox=sandbox,
                        messages=messages,
                        workdir=cfg.sample_dir,
                    )
                except Exception as exc:  # noqa: BLE001 - the watchdog kill makes the CLI exit non-zero
                    agent_run_error = exc
                    agent_result = None
                finally:
                    if watchdog is not None:
                        if watchdog.done() and not watchdog.cancelled() and watchdog.exception() is None:
                            stopped_by_watchdog = bool(watchdog.result())
                        watchdog.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await watchdog
                    stopped_by_watchdog = stopped_by_watchdog or bool(watchdog_state["killed"])
                if agent_run_error is not None:
                    if not stopped_by_watchdog:
                        raise agent_run_error
                    # The watchdog killed the CLI on purpose; the answer file on
                    # disk is the deliverable, so score it instead of dropping
                    # the whole rollout (a lost session used to erase a valid
                    # answer: 16 stops produced 23 aborted sessions on 1209_0759).
                    logger.warning(
                        "agent run raised after the watchdog stop (%s); scoring the saved answer anyway",
                        agent_run_error,
                    )
                    agent_result = SimpleNamespace(
                        finished=True,
                        info={"termination_reason": "answer_watchdog"},
                        transcript=list(messages),
                    )
                finished = bool(agent_result.finished) or stopped_by_watchdog
                if stopped_by_watchdog:
                    logger.info("episode stopped by the answer watchdog; treating it as finished")
                agent_error = agent_result.info.get("error")
                submission = ""
                # 0) D-variant: the authoritative answer is the file the agent saved
                #    under <sample_dir>/output/sample_<id>.py -- read it back
                #    (retried a few times: the ADX data plane is flaky under load,
                #    and a lost read-back would otherwise cost a correct reward).
                if isinstance(sample_file, str) and sample_file.strip():
                    solution_path = f"{solutions_dir}/sample_{example_id}.py"
                    from .bootstrap import _is_transient_upload_error

                    for _attempt in range(1, 4):
                        try:
                            raw = await sandbox.read_file(solution_path)
                            submission = raw.decode("utf-8", errors="replace")
                            break
                        except Exception as exc:  # noqa: BLE001 - classified below
                            if _attempt >= 3 or not _is_transient_upload_error(exc):
                                logger.warning(
                                    "could not read back solution file %s (%s); using transcript fallback",
                                    solution_path,
                                    exc,
                                )
                                break
                            logger.warning(
                                "solution read-back attempt %d/3 failed (%s); retrying",
                                _attempt,
                                exc,
                            )
                            await asyncio.sleep(2 * _attempt)
                    if str(submission).strip():
                        logger.info(
                            "D-variant: using solution file %s as the answer (%d chars)",
                            solution_path,
                            len(str(submission)),
                        )
                    else:
                        # 0b) The model edited the starter in place instead of copying
                        # it into output/. Score the edited starter only if it
                        # actually changed (a raw copy is not a submission).
                        starter_path = f"{cfg.sample_dir}/sample_{example_id}.py"
                        try:
                            raw = await sandbox.read_file(starter_path)
                            edited = raw.decode("utf-8", errors="replace")
                            if edited.strip() and edited.strip() != str(sample_file).strip():
                                submission = edited
                                logger.info(
                                    "D-variant: %s missing; using in-place edited %s as the answer (%d chars)",
                                    solution_path,
                                    starter_path,
                                    len(edited),
                                )
                        except Exception as exc:  # noqa: BLE001 - fall through to transcript
                            logger.warning("could not read in-place sample %s: %s", starter_path, exc)
                # Anti-dumping: ONLY file-based answers are accepted. Earlier fallbacks
                # (output["submission"], last plain-text message, last fenced code
                # block) taught the model it could paste code into the chat and still
                # score, which produced over-long redundant "dump" trajectories and
                # starved the file-writing behaviour we actually want.
                if not str(submission).strip():
                    logger.warning(
                        "answer rejected for %s: no solution file written "
                        "(only %s/sample_%s.py or an edited in-place sample count)",
                        example_id,
                        solutions_dir,
                        example_id,
                    )
                sample = {
                    **sample,
                    "answer": submission,
                    "answer_source": ("file" if str(submission).strip() else "none"),
                }

            from .reward import compute_reward

            # Agent trace for the reward record: thinking / chain-of-thought text,
            # every tool call (name + args) and every observation come straight from
            # the react agent's transcript; the full copy lands in
            # <example_id>.trajectory.json next to the reward dump.
            agent_trace = None
            if not cfg.run_oracle_solution and isinstance(agent_result, object):
                info = dict(getattr(agent_result, "info", None) or {})
                # The CLI's own multi-turn history (assistant tool calls + tool
                # observations) is the only place the ReAct trace survives; merge
                # it in so <step>/<id>.trajectory.json is actually analysable.
                cli_messages, cli_info = await read_cli_session_history(sandbox)
                transcript = list(getattr(agent_result, "transcript", None) or [])
                trace_messages = cli_messages or transcript
                agent_trace = {
                    "finished": getattr(agent_result, "finished", None),
                    "info": {
                        k: info.get(k)
                        for k in ("steps", "num_tool_calls", "timeouts", "errors", "total_tokens", "termination_reason")
                        if k in info
                    },
                    "messages": trace_messages,
                    "cli_history": cli_info,
                }

            result = await compute_reward(
                sample,
                sandbox,
                eval_timeout=cfg.eval_timeout,
                compat_libs_dir=cfg.sandbox_compat_libs_root,
                prompt=cfg.prompt,
                agent_trace=agent_trace,
                stub_baseline_path=cfg.stub_baseline_path,
                reward_alpha=cfg.reward_alpha,
            )
            if bootstrap_info:
                result = {**result, "sandbox_bootstrap": bootstrap_info}
            if isinstance(agent_error, str) and agent_error.strip():
                result = {**result, "agent_error": agent_error}

            # Per-session metrics surfaced on every validation (test_freq steps):
            #   agent_finished : 正常退出率 -- agent 通过 submit/finish 正常结束
            #   delivered      : 真交付率   -- 答案非空且相对 starter 有实际改动
            #   pass1          : hidden pass@1 -- 隐藏测试通过(resolved, n=1 即 pass@1)
            answer = str(sample.get("answer", "") or "")
            starter = str(sample.get("sample_file_content", "") or "")
            delivered = bool(answer.strip()) and answer.strip() != starter.strip()
            metrics = {
                "agent_finished": float(bool(finished)),
                "delivered": float(delivered),
                "pass1": float(bool(result.get("resolved"))),
                "answer_watchdog_stop": float(bool(stopped_by_watchdog)),
            }
            # Where the grading test came from. ``sandbox`` means the in-sandbox
            # copy was read because the repo-local one was missing -- with
            # /app/hidden_tests deleted that can only mean a broken checkout, so
            # a non-zero value is a red flag on the validation metrics.
            hidden_test_source = str(result.get("hidden_test_source", "") or "missing")
            for source in ("metadata", "local", "sandbox", "missing"):
                metrics[f"hidden_test_from_{source}"] = float(hidden_test_source == source)
            result = {
                **result,
                "metrics": metrics,
                "agent_finished": metrics["agent_finished"],
                "delivered": metrics["delivered"],
            }

            logger.info(
                f"task done: resolved={result['resolved']} "
                f"agent_finished={metrics['agent_finished']} delivered={metrics['delivered']}"
            )
            # Training signal = shaped reward (dense); evaluation metric (accuracy /
            # pass@1 in validation) stays binary ``resolved``.
            shaped = result.get("shaped_reward")
            train_reward = float(shaped) if shaped is not None else float(result["resolved"])
            return TaskResult(
                reward=train_reward,
                accuracy=float(result["resolved"]),
                finished=finished,
                extra_info=result,
            )
