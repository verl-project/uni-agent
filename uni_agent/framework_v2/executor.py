"""Backend-independent execution of one agent episode and its trajectory chains."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import inspect
import logging
import math
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from uni_agent.logging import sample_logging
from uni_agent.tasks import TaskResult

from .base import EpisodeRequest, EpisodeResult

if TYPE_CHECKING:
    from uni_agent.gateway.session import Trajectory

logger = logging.getLogger(__name__)

DEFAULT_RUNNER_FQN = "uni_agent.framework_v2.task_runner.run_task"


def _load_callable(fqn: str) -> Callable:
    module, _, name = fqn.rpartition(".")
    if not module or not name:
        raise ValueError(f"Expected a fully qualified callable name, got {fqn!r}")
    obj = getattr(importlib.import_module(module), name)
    if not callable(obj):
        raise TypeError(f"{fqn!r} must be callable")
    return obj


def _load_selection(value: Any) -> str | Callable:
    if not isinstance(value, Mapping):
        return value
    custom = value.get("custom_select_function") or {}
    path, name = custom.get("path"), custom.get("name")
    if not path or not name:
        raise ValueError("custom_select_function requires path and name")
    if path.startswith("pkg://"):
        return _load_callable(f"{path.removeprefix('pkg://').replace('/', '.')}.{name}")
    file = Path(path.removeprefix("file://")).resolve()
    spec = importlib.util.spec_from_file_location(f"selector_{hash(file)}", file)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import selector from {file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


async def _call_gateway(method, session_id: str, **kwargs):
    """Call a local async GatewayManager or a shared Ray ActorHandle."""
    if not inspect.iscoroutinefunction(method):
        method = getattr(method, "remote", method)
    return await method(session_id, **kwargs)


class EpisodeExecutor:
    """Manage one Gateway session and its trajectories per episode."""

    def __init__(
        self,
        gateway_manager,
        runner: Callable,
        *,
        session_timeout_seconds: float | None = None,
        trajectory_selection: str | Callable = "all",
        postprocessor: Callable | None = None,
        mask_unfinished_episode: bool = False,
        log_dir: str | None = None,
        runner_name: str | None = None,
    ):
        if not callable(trajectory_selection) and trajectory_selection not in ("all", "longest"):
            raise ValueError("trajectory_selection must be 'all', 'longest' or a callable")
        self.gateway_manager = gateway_manager
        self.runner = runner
        self.session_timeout_seconds = session_timeout_seconds
        self.trajectory_selection = trajectory_selection
        self.postprocessor = postprocessor
        self.mask_unfinished_episode = mask_unfinished_episode
        self.log_dir = Path(log_dir) if log_dir else None
        target = runner.func if isinstance(runner, partial) else runner
        self.runner_name = runner_name or getattr(target, "__name__", type(target).__name__)

    @classmethod
    def from_config(cls, *, config: Mapping, gateway_manager) -> EpisodeExecutor:
        """Build an executor from flat agent_framework settings."""
        fqn = config.get("runner_fqn") or DEFAULT_RUNNER_FQN
        runner_obj = _load_callable(fqn)
        runner_kwargs = dict(config.get("runner_kwargs") or {})
        runner = (
            runner_obj(**runner_kwargs)
            if isinstance(runner_obj, type)
            else (partial(runner_obj, **runner_kwargs) if runner_kwargs else runner_obj)
        )
        timeout = config.get("session_timeout_seconds")
        post_path = config.get("trajectory_postprocessor_fqn")
        post_kwargs = config.get("trajectory_postprocessor_kwargs") or {}
        return cls(
            gateway_manager,
            runner,
            session_timeout_seconds=float(timeout) if timeout is not None else None,
            trajectory_selection=_load_selection(config.get("trajectory_selection", "all")),
            postprocessor=partial(_load_callable(post_path), **post_kwargs) if post_path else None,
            mask_unfinished_episode=bool(config.get("mask_unfinished_episode", False)),
            log_dir=config.get("log_dir"),
            runner_name=fqn,
        )

    async def run_episode(
        self,
        request: EpisodeRequest,
        *,
        session_id: str | None = None,
        log_subdir: str | None = None,
        session_metadata: Mapping[str, Any] | None = None,
        dump_artifacts: bool = True,
    ) -> EpisodeResult:
        """Run one independent attempt and return retained/dropped chains with the runner result."""
        session_id = session_id or f"session-{uuid4().hex}"
        directory = self.log_dir
        if directory is not None:
            if log_subdir:
                directory /= log_subdir
            directory /= session_id

        scope = sample_logging(session_id, directory / "task.log") if directory else nullcontext()
        async with scope:
            task_result, chains = await self._collect(request, session_id, directory, session_metadata)
            trajectories, dropped = await self._finalize(session_id, chains, task_result)
            if not trajectories:
                raise RuntimeError(f"empty trajectories for {session_id}")
            if directory and dump_artifacts:
                from .artifacts import dump_trajectories

                await asyncio.to_thread(dump_trajectories, directory, session_id, trajectories, dropped)
            return EpisodeResult(
                session_id=session_id,
                trajectories=trajectories,
                dropped=dropped,
                task_result=task_result,
                log_dir=directory,
            )

    async def _collect(
        self,
        request: EpisodeRequest,
        session_id: str,
        directory: Path | None,
        session_metadata: Mapping[str, Any] | None,
    ) -> tuple[TaskResult, list[Trajectory]]:
        create_kwargs: dict[str, Any] = {
            "metadata": {**(session_metadata or {}), "_log_dir": str(directory) if directory else None},
            "sampling_params": dict(request.sampling_params),
            "pass_through_message_history": callable(self.trajectory_selection),
        }
        if request.apply_chat_template_kwargs or request.mm_processor_kwargs:
            raise NotImplementedError(
                "Per-session apply_chat_template_kwargs/mm_processor_kwargs overrides are not supported yet"
            )

        opening = asyncio.create_task(_call_gateway(self.gateway_manager.create_session, session_id, **create_kwargs))
        try:
            # Cancelling a local await cannot undo a remote session creation.
            session = await asyncio.shield(opening)
            result = await asyncio.wait_for(
                self.runner(session=session, agent_input=dict(request.agent_input)),
                timeout=self.session_timeout_seconds,
            )
            return result or TaskResult(), await _call_gateway(self.gateway_manager.finalize_session, session_id)
        except BaseException:
            # Wait for in-flight creation to settle; only a created session needs aborting.
            if not opening.done():
                await asyncio.wait({opening})
            if opening.cancelled() or opening.exception() is not None:
                raise
            try:
                await asyncio.shield(_call_gateway(self.gateway_manager.abort_session, session_id))
            except Exception:
                logger.exception("Gateway abort failed for %s", session_id)
            raise

    async def _finalize(
        self, session_id: str, chains: list[Trajectory], result: TaskResult
    ) -> tuple[list[Trajectory], list[Trajectory]]:
        selection = self.trajectory_selection
        if callable(selection):
            selected = selection(session_id, list(chains))
            selected = list(await selected if inspect.isawaitable(selected) else selected)
            for t in [*chains, *selected]:
                t.extra_fields.pop("message_history", None)
        elif selection == "longest" and chains:
            # Prefer the latest chain when trainable length, total length and turn count tie.
            selected = [max(reversed(chains), key=lambda t: (sum(t.response_mask), len(t.response_ids), t.num_turns))]
        else:
            selected = list(chains)

        metrics = {} if result.accuracy is None else {"acc": result.accuracy}
        trajectories = [
            replace(t, finished=result.finished, reward_score=result.reward, reward_metrics=dict(metrics))
            for t in selected
        ]
        orig_id_map = {id(r): id(s) for s, r in zip(selected, trajectories, strict=True)}
        if self.postprocessor is not None:
            processed = self.postprocessor(tuple(trajectories), task_result=deepcopy(result))
            trajectories = list(await processed if inspect.isawaitable(processed) else processed)

        for t in trajectories:
            if t.reward_score is not None and not math.isfinite(t.reward_score):
                raise ValueError("episode reward must be finite")
            if self.mask_unfinished_episode and t.finished is False:
                t.response_mask = [0] * len(t.response_ids)

        kept_chain_ids = {t.chain_id for t in trajectories if t.chain_id is not None}
        kept_orig_ids = {orig_id_map.get(id(t), id(t)) for t in trajectories}
        dropped = [t for t in chains if t.chain_id not in kept_chain_ids and id(t) not in kept_orig_ids]
        return trajectories, dropped
