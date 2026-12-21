"""Core contracts for running one agent episode.

EpisodeExecutor.run_episode(request, ...) -> EpisodeResult
├── gateway_manager.create_session(...)     -> session
├── runner(*, session, agent_input)         -> TaskResult or None
├── gateway_manager.finalize_session(...)   -> list[Trajectory]
└── Select, postprocess, and mask trajectories
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from uni_agent.gateway.session import SessionHandle, Trajectory
    from uni_agent.tasks import TaskResult


class EpisodeRunner(Protocol):
    """Callable that executes one agent episode against a Gateway session."""

    async def __call__(
        self,
        *,
        session: SessionHandle,
        agent_input: dict[str, Any],
    ) -> TaskResult | None: ...


@dataclass(frozen=True, kw_only=True)
class EpisodeRequest:
    """One agent invocation. The configured runner defines the contents of agent_input.

    ``apply_chat_template_kwargs`` and ``mm_processor_kwargs`` are reserved for
    future session-level merge overrides on top of Gateway Actor defaults.
    Currently only ``None`` (or an empty mapping) is supported; non-empty values
    raise ``NotImplementedError`` in ``EpisodeExecutor``.
    """

    agent_input: dict[str, Any]
    sampling_params: dict[str, Any]
    apply_chat_template_kwargs: dict[str, Any] | None = None
    mm_processor_kwargs: dict[str, Any] | None = None


@dataclass(frozen=True, kw_only=True)
class EpisodeResult:
    """Outcome of one episode: retained/dropped chains plus the raw runner result."""

    session_id: str
    trajectories: list[Trajectory]
    task_result: TaskResult
    dropped: list[Trajectory] = field(default_factory=list)
    log_dir: Path | None = None
