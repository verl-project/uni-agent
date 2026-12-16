"""Budgeted prefix sampling for sandboxed SWE rollouts."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


def is_swe_task(fields: dict) -> bool:
    """Only replay identified SWE tasks with their own sandbox."""
    extra = fields.get("extra_info")
    tools = fields.get("tools_kwargs") or (extra.get("tools_kwargs") if isinstance(extra, dict) else None)
    task = tools.get("task") if isinstance(tools, dict) else None
    if not isinstance(task, dict) or task.get("name") not in ("swe_bench", "swe_rebench"):
        return False
    return bool((task.get("metadata") or {}).get("instance_id") and (task.get("sandbox") or {}).get("image"))


@dataclass(frozen=True)
class Plan:
    bucket: int
    # Request fingerprint and normalized GenerationOutcome. Never store historical rewards or logprobs.
    turns: tuple[tuple[str, Any], ...]
    boundary: str


@dataclass
class Controller:
    ratio: float = 0.5
    average: float = 0.5
    cooldown: int = 0

    def observe(self, rate: float, hard: bool):
        self.average = 0.95 * self.average + 0.05 * rate
        if self.cooldown:
            self.cooldown -= 1
        elif abs(self.average - 0.5) > 0.03:
            increase = (self.average < 0.5) == hard
            self.ratio = round(max(0.05, min(0.95, self.ratio + (0.05 if increase else -0.05))), 2)
            self.cooldown = 5


class PrefixSampler:
    """Spend one reserved prompt slot per group, with FIFO priority for replay."""

    def __init__(self):
        self.controllers = {k: Controller() for k in (1, 2, 6, 7)}
        self.replays: deque[tuple[dict, Plan]] = deque()
        self.deferred: deque[dict] = deque()

    def assemble(self, incoming: list[dict]):
        # Dataloader batches are already materialized by verl. Preserve displaced
        # tasks in order, but always bind to the current step's reserved TQ UID.
        self.deferred.extend(incoming)
        jobs = []
        for slot in incoming:
            if self.replays:
                source, plan = self.replays.popleft()
                logger.info(
                    "prefix_sampling start parent=%s child=%s bucket=%d", source["uid"], slot["uid"], plan.bucket
                )
            else:
                source, plan = self.deferred.popleft(), None
            fields = dict(source, uid=slot["uid"])
            for key in ("global_steps", "validate"):
                fields.pop(key, None)
                if key in slot:
                    fields[key] = slot[key]
            jobs.append((fields, plan))
        return jobs

    @staticmethod
    def pass_count(outcomes) -> int | None:
        if len(outcomes) != 8 or any(isinstance(o, BaseException) or len(o[0]) != 1 for o in outcomes):
            return
        group = [o[0][0] for o in outcomes]
        if any(
            t.reward_score not in (0, 1)
            or t.finished is False
            or t.extra_fields.get("runner_reward_info", {}).get("reward_context", {}).get("gradable") is False
            or not any(t.response_mask)
            for t in group
        ):
            return
        return int(sum(t.reward_score for t in group))

    def observe_child(self, plan: Plan, k: int):
        # Include valid all-fail/all-pass children in the EMA before filtering for training.
        controller = self.controllers[plan.bucket]
        controller.observe(k / 8, plan.bucket < 4)
        logger.info(
            "prefix_sampling replay bucket=%d turns=%d k=%d ratio=%.2f cached_tokens_per_session=%d",
            plan.bucket,
            len(plan.turns),
            k,
            controller.ratio,
            sum(action.completion_tokens for _, action in plan.turns),
        )

    def select(self, outcomes, k: int | None) -> Plan | None:
        if k not in self.controllers:
            return None
        for (traj,), _, trace in outcomes:
            if traj.reward_score != int(k < 4) or not trace:
                continue
            count = min(int(len(trace) * self.controllers[k].ratio), len(trace) - 1)
            if count < 1:
                continue
            return Plan(k, tuple(trace[:count]), trace[count][0])
        return None
