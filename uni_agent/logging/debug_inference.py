"""Opt-in trajectory / phase / model-call / tool-call timing spans (``DEBUG_INFERENCE_LOGS=1``).

Each span is printed to stdout as one line in verl-hardware-plugin's RL timeline format::

    VERL_TIMELINE{"name":"tool","group":"agent","lane":"<rid>","ts":...,"dur":...,"args":{...}}

``rid`` is the gateway session id, which is also the rollout server's request id for every turn, so
``verl_hardware_plugin...profilers.agent_trajectories`` can join these spans with the server's ``request`` spans.
Ray forwards stdout to the job log; the line contains no spaces, so Ray's log deduplication never folds it.

Span names: ``trajectory``; its phases ``sandbox``, ``setup``, ``agent``, ``reward``; per turn ``model`` and ``tool``.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import time
from collections.abc import Iterator
from typing import Any

MARKER = "VERL_TIMELINE"

_rid: contextvars.ContextVar[str | None] = contextvars.ContextVar("debug_inference_rid", default=None)


def enabled() -> bool:
    return os.environ.get("DEBUG_INFERENCE_LOGS", "").strip().lower() not in ("", "0", "false", "no", "off")


@contextlib.contextmanager
def bind_rid(rid: str | None) -> Iterator[None]:
    """Attribute spans emitted in this context (and the asyncio tasks it spawns) to trajectory ``rid``."""
    token = _rid.set(rid)
    try:
        yield
    finally:
        _rid.reset(token)


def emit(name: str, start: float, **args: Any) -> None:
    """Report a span that started at epoch time ``start`` and ends now (no-op unless enabled)."""
    if not enabled():
        return
    event = {
        "name": name,
        "group": "agent",
        "lane": _rid.get() or "unknown",
        "ts": round(start, 6),
        "dur": round(time.time() - start, 6),
        "args": {k: v for k, v in args.items() if v is not None},
    }
    print(MARKER + json.dumps(event, separators=(",", ":"), default=str).replace(" ", "\\u0020"), flush=True)


@contextlib.contextmanager
def span(name: str, **args: Any) -> Iterator[dict[str, Any]]:
    """Time the body as one span; the yielded dict collects extra args (``status=error`` on an exception)."""
    start = time.time()
    try:
        yield args
    except BaseException as exc:
        args.update(status="error", error=type(exc).__name__)
        raise
    finally:
        emit(name, start, **args)
