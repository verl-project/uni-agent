"""Worker-side verl protocol. One TensorDict batch expands into independent episodes."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from typing import Any
from uuid import uuid4

import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData, NonTensorStack

from uni_agent.rl_insight.adapter import (
    _reset_trace_identity,
    _set_trace_identity,
    agent_loop_session,
    init_rollout_trace_config,
)
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.misc.transferqueue_utils import tq
from verl.utils.tensor import tensordict_utils as tu

from ..artifacts import dump_trajectories
from ..base import EpisodeRequest
from ..executor import EpisodeExecutor
from .records import TQEncoder
from .reward import RewardClient

logger = logging.getLogger(__name__)


@cache
def _session_tq_schema():
    """Return verl's TransferQueue key/tag protocol if it supports per-session status markers."""
    try:
        from verl.trainer.ppo.v1 import tq_schema
    except ImportError:
        return None
    return tq_schema


@dataclass(kw_only=True)
class VerlSession:
    uid: str
    sample_fields: dict[str, Any]
    session_index: int
    global_steps: int | None
    partition_id: str
    sampling_params: dict[str, object]


class VerlRolloutWorker:
    """Run episodes via EpisodeExecutor and publish trajectories to TransferQueue."""

    def __init__(
        self,
        *,
        config,
        gateway_manager,
        reward_loop_worker_handles=None,
        max_concurrent_sessions: int = 0,
        max_failed_session_ratio: float = 0.0,
    ):
        tq.init()
        init_rollout_trace_config(config)
        self.rollout = config.actor_rollout_ref.rollout
        raw_settings = config.get("agent_framework") or {}
        settings = (
            OmegaConf.to_container(raw_settings, resolve=True)
            if OmegaConf.is_config(raw_settings)
            else dict(raw_settings)
        )
        self._max_concurrent_sessions = int(max_concurrent_sessions or 0)
        self._max_failed_session_ratio = max_failed_session_ratio
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        if "log_dir" not in settings and os.getenv("UNI_AGENT_LOG_DIR"):
            settings["log_dir"] = os.getenv("UNI_AGENT_LOG_DIR")
        tool_path = settings.pop("tool_config_path", None)
        if tool_path:
            from verl.experimental.agent_loop.tools.tool_registry import initialize_tools_from_config

            tools = initialize_tools_from_config(str(tool_path))
            if not tools:
                raise ValueError(f"No tools loaded from {tool_path}")
            runner_kwargs = dict(settings.get("runner_kwargs") or {})
            runner_kwargs["tool_config"] = tools
            settings["runner_kwargs"] = runner_kwargs

        custom_reward = OmegaConf.select(config, "reward.custom_reward_function.path") is not None
        processor = omega_conf_to_dataclass(config.actor_rollout_ref.model).processor
        self.episode_runner = EpisodeExecutor.from_config(config=settings, gateway_manager=gateway_manager)
        self.reward_client = RewardClient(reward_loop_worker_handles or [], custom_reward=custom_reward)
        self.tq_encoder = TQEncoder(processor)
        self.background_tasks: set[asyncio.Task[Any]] = set()

    def _session_semaphore(self) -> asyncio.Semaphore | None:
        if self._max_concurrent_sessions <= 0:
            return None
        loop = asyncio.get_running_loop()
        if self._semaphore_loop is not loop:
            self._semaphore_loop = loop
            self._semaphore = asyncio.Semaphore(self._max_concurrent_sessions)
        return self._semaphore

    def _build_sampling_params(self, validation: bool, do_sample: bool) -> dict[str, object]:
        cfg = self.rollout.val_kwargs if validation else self.rollout
        params: dict[str, object] = {
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "repetition_penalty": 1.0,
            "logprobs": self.rollout.calculate_log_probs,
        }
        if not validation and not do_sample:
            params.update(temperature=0, top_p=1.0, top_k=-1)
        elif not validation and self.rollout.get("topk_log_probs"):
            params["topk_log_probs"] = int(self.rollout.topk_log_probs)
        return params

    def _on_background_task_done(self, task: asyncio.Task[Any]) -> None:
        self.background_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error("Background rollout task failed", exc_info=exc)

    async def generate_sequences(self, prompts: TensorDict) -> None:
        """Spawn per-prompt rollout tasks without waiting, matching AgentLoopWorkerTQ."""
        validation = bool(tu.get(prompts, "validate", False))
        step = tu.get(prompts, "global_steps", 0)
        for i in range(len(prompts)):
            row: dict[str, Any] = {}
            for key, value in prompts.items():
                if isinstance(value, torch.Tensor):
                    row[key] = value[i] if value.ndim else value
                elif isinstance(value, NonTensorStack):
                    row[key] = value[i].data
                elif isinstance(value, NonTensorData):
                    row[key] = value.data
                else:
                    raise TypeError(f"Unsupported TensorDict column {key!r}: {type(value).__name__}")
            task = asyncio.create_task(self._run_prompt(row, step, validation))
            self.background_tasks.add(task)
            task.add_done_callback(self._on_background_task_done)

    async def _run_prompt(self, row: dict[str, Any], step: int | None, validation: bool) -> None:
        uid, partition = str(row["uid"]), "val" if validation else "train"
        await tq.async_kv_put(key=uid, partition_id=partition, tag={"status": "running"})
        try:
            n = int(row.pop("__rollout_n__", self.rollout.val_kwargs.n if validation else self.rollout.n))
            row.pop("__dispatch_index__", None)
            params = self._build_sampling_params(validation, bool(row.pop("__do_sample__", True)))
            tasks = [
                self._run_session(
                    VerlSession(
                        uid=uid,
                        sample_fields=row,
                        session_index=i,
                        global_steps=step,
                        partition_id=partition,
                        sampling_params=dict(params),
                    )
                )
                for i in range(n)
            ]
            # Publish terminal status only after every sibling settles, matching AgentLoopWorkerTQ.
            errors = [r for r in await asyncio.gather(*tasks, return_exceptions=True) if isinstance(r, BaseException)]
            for err in errors:
                logger.error("Rollout failed for uid=%s", uid, exc_info=err)
            # If every session failed there is nothing to train on, whatever the ratio allows.
            drop = errors and (len(errors) == n or len(errors) / n > self._max_failed_session_ratio)
            status = "failure" if drop else "finished"
        except Exception:
            logger.exception("Failed to run prompt %s", uid)
            status = "failure"
        await tq.async_kv_put(key=uid, partition_id=partition, tag={"status": status})

    def _build_request(self, source: VerlSession) -> EpisodeRequest:
        row = source.sample_fields
        agent_input = row.get("agent_input")
        if agent_input is None:
            agent_input = {**(row.get("tools_kwargs") or {}), "raw_prompt": row["raw_prompt"]}
        return EpisodeRequest(
            agent_input=dict(agent_input),
            sampling_params=dict(source.sampling_params),
            apply_chat_template_kwargs=row.get("apply_chat_template_kwargs"),
            mm_processor_kwargs=row.get("mm_processor_kwargs"),
        )

    async def _run_session(self, source: VerlSession) -> None:
        session_id = f"{source.uid}_{source.session_index}_{uuid4().hex[:8]}"
        request = self._build_request(source)
        runner_name = self.episode_runner.runner_name
        schema = _session_tq_schema()
        session_key = schema.session_key(source.uid, source.session_index) if schema is not None else None
        if schema is not None:
            await tq.async_kv_put(
                key=session_key,
                partition_id=source.partition_id,
                tag=schema.session_tag(schema.SESSION_RUNNING, source.session_index),
            )
        sem = self._session_semaphore()
        try:
            async with sem if sem is not None else nullcontext():
                trace = agent_loop_session(
                    sample=source.uid,
                    session=source.session_index,
                    uid=source.uid,
                    global_steps=source.global_steps,
                    session_id=session_id,
                )
                token = _set_trace_identity(trace.identity)
                try:
                    episode = await self.episode_runner.run_episode(
                        request,
                        session_id=session_id,
                        log_subdir=f"step_{source.global_steps}" if source.global_steps is not None else None,
                        session_metadata={"_trace_identity": trace.identity},
                        dump_artifacts=False,
                    )
                    reward_source = await self.reward_client.score(source, request, episode)
                    record = await asyncio.to_thread(self.tq_encoder.encode, source, episode.trajectories)
                    await tq.async_kv_batch_put(**record)
                    if episode.log_dir is not None:
                        await asyncio.to_thread(
                            dump_trajectories,
                            episode.log_dir,
                            episode.session_id,
                            episode.trajectories,
                            episode.dropped,
                        )
                except BaseException:
                    trace.finish(runner_name=runner_name, status="failure", trajectories=[])
                    raise
                finally:
                    _reset_trace_identity(token)

                trace.finish(
                    runner_name=runner_name,
                    status="success",
                    trajectories=episode.trajectories,
                    reward_source=reward_source,
                    finished=episode.task_result.finished,
                )
        except Exception:
            if schema is not None:
                await tq.async_kv_put(
                    key=session_key,
                    partition_id=source.partition_id,
                    tag=schema.session_tag(schema.SESSION_FAILURE, source.session_index),
                )
            raise
        if schema is not None:
            await tq.async_kv_put(
                key=session_key,
                partition_id=source.partition_id,
                tag=schema.session_tag(schema.SESSION_FINISHED, source.session_index),
            )
