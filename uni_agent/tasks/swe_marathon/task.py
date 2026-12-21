"""SWE-Marathon task: one long-horizon coding problem, solved by Claude Code."""

from __future__ import annotations

import logging

from pydantic import Field

from ..base import Task, TaskConfig, TaskResult
from ..registry import register_task

logger = logging.getLogger(__name__)


class SWEMarathonTaskConfig(TaskConfig):
    name: str = "swe_marathon"
    eval_timeout: float = Field(
        default=1200.0,
        description="Per-sample reward-eval timeout (s) inside the sandbox.",
    )


@register_task("swe_marathon")
class SWEMarathonTask(Task):
    name = "swe_marathon"
    config_model = SWEMarathonTaskConfig

    async def run(self) -> TaskResult:
        cfg: SWEMarathonTaskConfig = self.config  # type: ignore[assignment]
        sample = cfg.metadata

        task_id = sample.get("task_id", sample.get("instance_id", "?")) if isinstance(sample, dict) else "?"
        logger.info("starting swe_marathon task (task_id=%s)", task_id)
        async with self.build_sandbox() as sandbox:
            agent = self.build_agent()
            messages = cfg.prompt
            workdir = sample.get("workdir", "/app") if isinstance(sample, dict) else "/app"
            agent_result = await agent.run(sandbox=sandbox, messages=messages, workdir=workdir)
            finished = agent_result.finished
            agent_error = agent_result.info.get("error")

            from .reward import compute_reward

            if isinstance(sample, dict):
                eval_timeout = sample.get("verifier_timeout_sec") or cfg.eval_timeout
            else:
                eval_timeout = cfg.eval_timeout
            result = await compute_reward(sample, sandbox, eval_timeout=int(eval_timeout))
            if isinstance(agent_error, str) and agent_error.strip():
                result = {**result, "agent_error": agent_error}

            logger.info("task done: resolved=%s", result.get("resolved"))
            return TaskResult(
                reward=float(result.get("resolved", False)),
                accuracy=float(result.get("resolved", False)),
                finished=finished,
                extra_info=result,
            )
