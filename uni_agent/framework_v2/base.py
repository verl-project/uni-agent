"""Core request and result contracts for running one agent episode.

    EpisodeExecutor.run_episode(request, ...) -> EpisodeResult
    ├── gateway_manager.create_session(...)     -> session
    ├── runner(*, session, agent_input)         -> TaskResult or None
    ├── gateway_manager.finalize_session(...)   -> list[Trajectory]
    └── Select, postprocess, and mask trajectories
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from uni_agent.gateway.session import Trajectory
    from uni_agent.tasks import TaskResult


@dataclass(frozen=True, kw_only=True)
class EpisodeRequest:
    """One agent invocation. The configured runner defines the contents of agent_input.

    Optional ``apply_chat_template_kwargs`` and ``mm_processor_kwargs`` act as
    session-level merge overrides on top of the Gateway Actor defaults (``None``
    inherits the Actor defaults unchanged).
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
