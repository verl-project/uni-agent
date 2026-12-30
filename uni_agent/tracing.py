"""Pluggable episode and generation tracers, with rl-insight as the default.

The framework opens one episode trace per agent session and each Gateway
session opens one generation trace per model call. Configuration, call order
and tracer requirements are documented under "Custom tracers" in
``docs/source/concepts/rl-insight-integration.md``.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from uni_agent.rl_insight.adapter import agent_loop_session, start_generation_span
from verl.utils.misc.import_utils import load_class_from_fqn

if TYPE_CHECKING:
    from types import TracebackType

    from uni_agent.gateway.session.types import InternalGenerationRequest, Trajectory
    from uni_agent.tasks import TaskResult

logger = logging.getLogger(__name__)

__all__ = [
    "EpisodeTrace",
    "EpisodeTracer",
    "GenerationTrace",
    "GenerationTracer",
    "load_tracer",
    "rl_insight_episode_tracer",
    "rl_insight_generation_tracer",
    "start_episode_trace",
    "start_generation_trace",
]


class EpisodeTrace(Protocol):
    """One agent episode, from before session creation until after scoring."""

    @property
    def identity(self) -> dict[str, Any]:
        """Trace carrier propagated to the runner and the Gateway session."""
        ...

    def finish(
        self,
        *,
        runner_name: str,
        status: str,
        trajectories: list[Trajectory],
        reward_source: str | None = None,
        finished: bool | None = None,
        task_result: TaskResult | None = None,
        finalized_trajectory_count: int | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Close the episode.

        ``trajectories`` are the scored trajectories the framework retained for
        training; ``finalized_trajectory_count`` is how many the Gateway
        session produced before selection and postprocessing.
        """
        ...


class EpisodeTracer(Protocol):
    def __call__(
        self,
        *,
        sample: int,
        session: int,
        uid: str,
        global_steps: int | None,
        session_id: str,
        runner_name: str,
    ) -> EpisodeTrace: ...


class GenerationTrace(Protocol):
    """One Gateway model call. ``report`` is always called last."""

    def capacity_exhausted(self, *, prompt_tokens: int, chain_id: int | None) -> None: ...

    def success(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        chain_id: int | None,
        turn: int,
        assistant_msg: dict[str, Any],
        finish_reason: str | None,
        coalesced: bool = False,
    ) -> None: ...

    def failure(self, exc: BaseException) -> None: ...

    def report(self) -> None: ...


GenerationTracer = Callable[[dict[str, Any], "InternalGenerationRequest"], GenerationTrace]


def rl_insight_episode_tracer(
    *,
    sample: int,
    session: int,
    uid: str,
    global_steps: int | None,
    session_id: str,
    runner_name: str,
) -> EpisodeTrace:
    """Default episode tracer: the rl-insight agent-loop session."""
    return _RLInsightEpisodeTrace(
        agent_loop_session(
            sample=sample,
            session=session,
            uid=uid,
            global_steps=global_steps,
            session_id=session_id,
        )
    )


class _RLInsightEpisodeTrace:
    """Forward only the fields rl-insight's agent-loop session accepts."""

    def __init__(self, session: Any) -> None:
        self._session = session

    @property
    def identity(self) -> dict[str, Any]:
        return self._session.identity

    def finish(
        self,
        *,
        runner_name: str,
        status: str,
        trajectories: list[Trajectory],
        reward_source: str | None = None,
        finished: bool | None = None,
        **_: Any,
    ) -> None:
        extra = {"reward_source": reward_source, "finished": finished} if status == "success" else {}
        self._session.finish(runner_name=runner_name, status=status, trajectories=trajectories, **extra)


def rl_insight_generation_tracer(identity: dict[str, Any], request: InternalGenerationRequest) -> GenerationTrace:
    """Default generation tracer: the rl-insight Gateway generation span."""
    return _RLInsightGenerationTrace(start_generation_span(identity))


class _RLInsightGenerationTrace:
    """Forward only the fields rl-insight's generation span accepts."""

    def __init__(self, span: Any) -> None:
        self._span = span

    def capacity_exhausted(self, *, prompt_tokens: int, chain_id: int | None) -> None:
        self._span.capacity_exhausted(prompt_tokens=prompt_tokens, chain_id=chain_id)

    def success(self, *, coalesced: bool = False, **kwargs: Any) -> None:
        self._span.success(**kwargs)

    def failure(self, exc: BaseException) -> None:
        self._span.failure(exc)

    def report(self) -> None:
        self._span.report()


def load_tracer(fqn: object, *, default: Callable[..., Any], description: str) -> Callable[..., Any]:
    """Resolve a configured tracer FQN, or return ``default`` when unset.

    A configured tracer that cannot be loaded fails start-up rather than
    silently falling back to the default.
    """
    if fqn is None:
        return default
    if not isinstance(fqn, str) or not fqn.strip():
        raise ValueError(f"{description} must be a non-empty fully qualified name")
    tracer = load_class_from_fqn(fqn.strip(), description=description)
    if not (inspect.isfunction(tracer) or inspect.isclass(tracer)):
        raise TypeError(f"{description} {fqn!r} must resolve to a module-level function or class")
    return tracer


# Tracer callbacks are synchronous, so a CancelledError raised inside one comes
# from the tracer itself rather than from cancellation of the surrounding task.
_TRACER_ERRORS = (Exception, asyncio.CancelledError)


class _GuardedEpisodeTrace:
    """Isolate the framework from tracer failures and finish exactly once.

    ``trace`` is None when the tracer failed to start. Used as ``async with``,
    an episode that raises before a finish call is finished as ``cancelled`` or
    ``failure``.
    """

    def __init__(self, trace: EpisodeTrace | None, session_id: str, runner_name: str) -> None:
        self._trace = trace
        self._session_id = session_id
        self._runner_name = runner_name
        self._finished = False
        self.identity: dict[str, Any] = {}
        if trace is not None:
            try:
                self.identity = dict(trace.identity or {})
            except _TRACER_ERRORS:
                logger.exception("session %s: episode tracer identity failed; continuing untraced", session_id)

    def finish(self, **kwargs: Any) -> None:
        if self._trace is None or self._finished:
            return
        self._finished = True
        try:
            self._trace.finish(**kwargs)
        except _TRACER_ERRORS:
            logger.exception("session %s: episode tracer finish failed", self._session_id)

    async def __aenter__(self) -> _GuardedEpisodeTrace:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc is not None:
            status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failure"
            self.finish(runner_name=self._runner_name, status=status, trajectories=[], error=exc)


def start_episode_trace(
    tracer: EpisodeTracer, *, session_id: str, runner_name: str, **kwargs: Any
) -> _GuardedEpisodeTrace:
    """Open an episode trace; a failing tracer leaves the episode untraced."""
    trace: EpisodeTrace | None = None
    try:
        trace = tracer(session_id=session_id, runner_name=runner_name, **kwargs)
    except _TRACER_ERRORS:
        logger.exception("session %s: episode tracer failed to start; continuing untraced", session_id)
    return _GuardedEpisodeTrace(trace, session_id, runner_name)


class _GuardedGenerationTrace:
    """Never let a generation tracer fail or alter a generation.

    ``trace`` is None when the tracer failed to start.
    """

    def __init__(self, trace: GenerationTrace | None) -> None:
        self._trace = trace

    def _call(self, method: str, *args: Any, **kwargs: Any) -> None:
        if self._trace is None:
            return
        try:
            getattr(self._trace, method)(*args, **kwargs)
        except _TRACER_ERRORS:
            logger.exception("generation tracer %s failed", method)

    def capacity_exhausted(self, **kwargs: Any) -> None:
        self._call("capacity_exhausted", **kwargs)

    def success(self, **kwargs: Any) -> None:
        self._call("success", **kwargs)

    def failure(self, exc: BaseException) -> None:
        self._call("failure", exc)

    def report(self) -> None:
        self._call("report")


def start_generation_trace(
    tracer: GenerationTracer, identity: dict[str, Any], request: InternalGenerationRequest
) -> _GuardedGenerationTrace:
    """Open a generation trace; a failing tracer leaves the call untraced."""
    trace: GenerationTrace | None = None
    try:
        trace = tracer(dict(identity), request)
    except _TRACER_ERRORS:
        logger.exception("generation tracer failed to start; continuing untraced")
    return _GuardedGenerationTrace(trace)
