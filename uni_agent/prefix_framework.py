"""Opt-in Uni-Agent framework for fixed-budget, single-chain SWE replay."""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from dataclasses import dataclass

from omegaconf import OmegaConf

from uni_agent.framework import framework as fw
from uni_agent.prefix_sampling import Plan, PrefixSampler, is_swe_task

logger = logging.getLogger(__name__)


@dataclass
class _Capture:
    plan: Plan | None
    trace: list | None = None


# A Ray framework actor can have many batches and harnesses in flight.
_capture: ContextVar[_Capture | None] = ContextVar("prefix_capture", default=None)


class _Gateway:
    """Keep replay metadata out of runner arguments, reward payloads, logs and TQ."""

    def __init__(self, manager):
        self.manager = manager

    async def create_session(self, session_id, **kwargs):
        capture = _capture.get()
        if capture is not None:
            kwargs["metadata"] = dict(kwargs.get("metadata") or {}, prefix_sampling={"plan": capture.plan})
        return await self.manager.create_session(session_id, **kwargs)

    async def finalize_session(self, session_id):
        trajectories = await self.manager.finalize_session(session_id)
        capture = _capture.get()
        if capture is not None:
            for trajectory in trajectories:
                capture.trace = trajectory.extra_fields.pop("_ps_trace", None)
        return trajectories

    async def abort_session(self, session_id):
        return await self.manager.abort_session(session_id)


class PrefixFramework(fw.GatewayAgentFramework):
    """Select with custom.agent_framework.framework_class_fqn. Validation uses upstream code."""

    @classmethod
    def _parse_framework_config(cls, config):
        kwargs = super()._parse_framework_config(config)

        def get(key):
            return OmegaConf.select(config, key)

        af = get("actor_rollout_ref.rollout.custom.agent_framework")
        mode = get("trainer.v1.trainer_mode")
        if mode not in ("sync", "colocate_async", "separate_async"):
            raise ValueError(f"Unsupported trainer mode {mode!r}")
        if af.get("use_tree_trajectory_manager", False):
            raise ValueError("Prefix replay requires linear GatewaySession trajectories")
        if get("algorithm.filter_groups.enable") or get("trainer.v1.sampler.sync_refill_failed_groups"):
            raise ValueError("Disable group filtering/refill in the trainer. PrefixFramework filters before TQ.")
        if mode == "separate_async":
            updates = get("trainer.v1.separate_async.parameter_sync_step")
            if get("data.train_batch_size") != updates * get("actor_rollout_ref.actor.ppo_mini_batch_size"):
                raise ValueError("separate_async requires train_batch_size = parameter_sync_step * ppo_mini_batch_size")
        sampler_name = "BudgetSyncBuffer" if mode == "sync" else "BudgetAsyncBuffer"
        if (
            get("trainer.v1.sampler.custom_sampler.path") != "pkg://uni_agent.prefix_buffer"
            or get("trainer.v1.sampler.custom_sampler.name") != sampler_name
        ):
            raise ValueError(f"Configure uni_agent.prefix_buffer.{sampler_name} for {mode}")
        kwargs.update(
            prefix_sampling=af.get("prefix_sampling", True),
            rollout_dispatch_size=af.get("rollout_dispatch_size", 0),
            trainer_mode=mode,
        )
        return kwargs

    def __init__(
        self, gateway_manager, *, prefix_sampling=True, rollout_dispatch_size=0, trainer_mode="sync", **kwargs
    ):
        super().__init__(_Gateway(gateway_manager), **kwargs)
        if type(prefix_sampling) is not bool or int(self._rollout_config.get("n", 0)) != 8:
            raise ValueError("Expected boolean prefix_sampling and rollout.n=8")
        if type(rollout_dispatch_size) is not int or rollout_dispatch_size < 0:
            raise ValueError("rollout_dispatch_size must be a nonnegative integer")
        self._prefix_sampler = PrefixSampler() if prefix_sampling else None
        self._dispatch_size = rollout_dispatch_size
        self._trainer_mode = trainer_mode

    async def generate_sequences(self, prompts):
        if fw.tu.get(prompts, "validate", False):
            return await super().generate_sequences(prompts)
        step = fw.tu.get(prompts, "global_steps")
        stats = await self._run_batch_rollouts(prompts, global_steps=step, partition_id="train", num_sessions=8)
        # An async update can combine terminal groups from multiple submissions.
        # Only its trainer-side sampler knows which rows were actually selected.
        if self._trainer_mode == "sync" and not stats["num_success_outputs"]:
            raise RuntimeError(f"No valid groups at step {step}. Rollout budget exhausted, no refill.")

    async def _run_batch_rollouts(self, prompts, *, global_steps, partition_id, num_sessions=1):
        if partition_id != "train":
            return await super()._run_batch_rollouts(
                prompts, global_steps=global_steps, partition_id=partition_id, num_sessions=num_sessions
            )
        samples = [self._extract_sample_fields(prompts=prompts, sample_index=i) for i in range(len(prompts))]
        if (
            not samples
            or global_steps is None
            or len({str(row["uid"]) for row in samples}) != len(samples)
            or any(row.pop("__rollout_n__", num_sessions) != 8 for row in samples)
        ):
            for row in samples:
                await fw.tq.async_kv_put(key=str(row["uid"]), partition_id="train", tag={"status": "failure"})
            raise ValueError("Expected a training step and eight sessions per distinct UID")

        sampler = self._prefix_sampler
        width = self._dispatch_size or len(samples)
        replays = 0
        results = []
        for start in range(0, len(samples), width):
            incoming = samples[start : start + width]
            # All deque operations happen before the first await. A concurrent
            # dispatch can only take prefixes from already graded groups.
            jobs = sampler.assemble(incoming) if sampler else [(row, None) for row in incoming]
            replays += sum(plan is not None for _, plan in jobs)
            results.extend(
                await asyncio.gather(
                    *(self._run_group(fields, plan, start + i, global_steps) for i, (fields, plan) in enumerate(jobs))
                )
            )

        valid = sum(accepted for accepted, _ in results)
        errors = sum(failed for _, failed in results)
        logger.info(
            "prefix_sampling submission_step=%s fresh_groups=%d rerollout_groups=%d requested_sessions=%d "
            "filtered_groups=%d training_rows=%d pending_replays=%d deferred_tasks=%d",
            global_steps,
            len(samples) - replays,
            replays,
            len(samples) * 8,
            len(samples) - valid,
            valid * 8,
            len(sampler.replays) if sampler else 0,
            len(sampler.deferred) if sampler else 0,
        )
        return {
            "num_fresh_groups": len(samples) - replays,
            "num_rerollout_groups": replays,
            "requested_sessions": len(samples) * 8,
            "num_filtered_groups": len(samples) - valid,
            "num_success_sessions": len(samples) * 8 - errors,
            "num_failed_sessions": errors,
            "num_success_outputs": valid * 8,
        }

    async def _episode(self, fields, plan, index, session, step, params):
        capture = _Capture(plan) if self._prefix_sampler and is_swe_task(fields) else None
        token = _capture.set(capture)
        try:
            trajectories, output = await self._run_agent_episode_with_concurrency_limit(
                sample_fields=fields,
                sample_index=index,
                session_index=session,
                global_steps=step,
                sampling_params=params,
            )
            return trajectories, output, capture.trace if capture else None
        finally:
            _capture.reset(token)

    async def _run_group(self, fields, plan, index, step):
        uid = str(fields["uid"])
        try:
            await fw.tq.async_kv_put(key=uid, partition_id="train", tag={"status": "running"})
            params = self._build_session_sampling_params(partition_id="train", sample_fields=fields)
            outcomes = await asyncio.gather(
                *(self._episode(fields, plan, index, j, step, params) for j in range(8)), return_exceptions=True
            )
            for result in outcomes:
                if isinstance(result, BaseException) and not isinstance(result, Exception):
                    raise result
            k = PrefixSampler.pass_count(outcomes)
            sampler = self._prefix_sampler

            accepted = k not in (None, 0, 8)
            errors = [result for result in outcomes if isinstance(result, Exception)]
            if accepted:
                for j, (trajectories, output, _) in enumerate(outcomes):
                    await self._write_session_trajectories_to_tq(
                        uid=uid,
                        session_index=j,
                        trajectories=trajectories,
                        sample_fields=output,
                        global_steps=step,
                        partition_id="train",
                    )
            else:
                logger.info(
                    "prefix_sampling discard uid=%s replay=%s k=%s errors=%s",
                    uid,
                    plan is not None,
                    k,
                    [fw._short_failure_reason(e) for e in errors[:1]],
                )
            selected = sampler.select(outcomes, k) if sampler and plan is None else None
            # Filtered groups close a reserved slot without publishing training rows.
            await fw.tq.async_kv_put(key=uid, partition_id="train", tag={"status": "finished"})
        except BaseException:
            # The upstream adapter submits without waiting. Surface partial writes
            # and framework errors to the driver through the budget sampler.
            await fw.tq.async_kv_put(key=uid, partition_id="train", tag={"status": "failure"})
            raise

        # Commit queue/controller changes only after the entire group was published.
        if selected is not None:
            sampler.replays.append((fields, selected))
        elif plan is not None and k is not None:
            sampler.observe_child(plan, k)
        return accepted, len(errors)
