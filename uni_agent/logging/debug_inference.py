"""Opt-in per-trajectory / per-turn / per-tool-call timing logs (``DEBUG_INFERENCE_LOGS=1``).

With ``DEBUG_INFERENCE_LOGS=1`` (or ``UNI_AGENT_DEBUG_INFERENCE_LOGS=1``) in the agent workers' environment, the task
runner, tasks and agents report how long every trajectory, trajectory phase, turn, model call and tool call took:

* a plain ``[DEBUG_INFERENCE] ...`` line on the ``uni_agent`` logger (the per-sample agent log files), e.g.::

      [DEBUG_INFERENCE] tool rid=session-sample-3-rollout-7-... dur=1.204s turn=4 tool=stateful_shell status=ok

* one machine-readable span on stdout, in the RL timeline format of verl-hardware-plugin
  (``VERL_TIMELINE{"name":"tool","group":"agent","lane":"<rid>","ts":...,"dur":...,"args":{...}}``). Ray forwards it
  into the job log, where ``verl_hardware_plugin.accelerators.tpu.profilers.agent_trajectories`` joins it with the
  rollout server's ``request`` spans (which carry the same ``rid``: the gateway session id is the request id of every
  turn) to rebuild each trajectory's waterfall. The line has no spaces, so Ray's log deduplication never folds it.

Span names: ``trajectory`` (one task run), its phases ``sandbox`` / ``setup`` / ``agent`` / ``reward``, and per turn
``model``, ``tool`` and ``turn``. Nothing is printed, and no extra work is done, when the variable is unset.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import sys
import time
from collections.abc import Iterator
from typing import Any

__all__ = ["ENV_VARS", "MARKER", "GROUP", "enabled", "bind_rid", "current_rid", "emit", "span"]

logger = logging.getLogger(__name__)

ENV_VARS = ("DEBUG_INFERENCE_LOGS", "UNI_AGENT_DEBUG_INFERENCE_LOGS")
MARKER = "VERL_TIMELINE"
GROUP = "agent"
_FALSE_VALUES = ("", "0", "false", "no", "off")

_rid: contextvars.ContextVar[str | None] = contextvars.ContextVar("uni_agent_debug_inference_rid", default=None)


def enabled() -> bool:
    """Whether ``DEBUG_INFERENCE_LOGS`` (or ``UNI_AGENT_DEBUG_INFERENCE_LOGS``) is set to a true value."""
    return any(os.environ.get(name, "").strip().lower() not in _FALSE_VALUES for name in ENV_VARS)


@contextlib.contextmanager
def bind_rid(rid: str | None) -> Iterator[None]:
    """Attribute the spans emitted in this context (and the tasks it spawns) to trajectory ``rid``."""
    token = _rid.set(rid)
    try:
        yield
    finally:
        _rid.reset(token)


def current_rid() -> str | None:
    """The trajectory (gateway session) id bound by :func:`bind_rid`, if any."""
    return _rid.get()


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def emit(name: str, ts: float, dur: float, **args: Any) -> None:
    """Report one finished span that started at epoch time ``ts`` and lasted ``dur`` seconds (no-op when off)."""
    if not enabled():
        return
    rid = current_rid() or "unknown"
    args = {k: v for k, v in args.items() if v is not None}
    try:
        event: dict[str, Any] = {
            "name": name,
            "group": GROUP,
            "lane": rid,
            "ts": round(ts, 6),
            "dur": round(max(dur, 0.0), 6),
        }
        if args:
            event["args"] = args
        line = MARKER + json.dumps(event, separators=(",", ":"), default=str).replace(" ", "\\u0020")
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
        details = " ".join(f"{k}={_fmt(v)}" for k, v in args.items())
        logger.info("[DEBUG_INFERENCE] %s rid=%s dur=%.3fs %s", name, rid, dur, details)
    except Exception:  # noqa: BLE001 - telemetry must never break the rollout
        logger.debug("debug-inference emit failed", exc_info=True)


@contextlib.contextmanager
def span(name: str, **args: Any) -> Iterator[dict[str, Any]]:
    """Time the body and report it as one span when it ends (also on an exception, with ``status=error``).

    Yields:
        A dict of extra details: entries added inside the body are reported with the span.
    """
    if not enabled():
        yield {}
        return
    details = dict(args)
    start = time.time()
    try:
        yield details
    except BaseException as exc:
        details.setdefault("status", "error")
        details.setdefault("error", type(exc).__name__)
        raise
    finally:
        emit(name, start, time.time() - start, **details)
