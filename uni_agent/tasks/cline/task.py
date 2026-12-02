"""Prepare a repository, run a GUI agent, and score partial/full CI in one sandbox."""

from typing import Literal

from pydantic import BaseModel, Field

from uni_agent.agents.cline.driver import run_driver
from uni_agent.tasks.base import Task, TaskConfig, TaskResult
from uni_agent.tasks.registry import register_task


class ClineTaskConfig(TaskConfig):
    name: str = "cline"
    prepare_argv: list[str] = Field(min_length=1)
    eval_argv: list[str] = Field(min_length=1)
    workdir: str = "/testbed"
    setup_timeout: float = Field(default=1800, gt=0)
    eval_timeout: float = Field(default=900, gt=0)


class Check(BaseModel):
    status: Literal["pass", "fail", "timeout", "error", "skipped", "unresolved"]

    def score(self, weight: float) -> float:
        multiplier = {"pass": 1, "fail": -1, "timeout": -0.7, "error": -0.7}
        return weight * multiplier.get(self.status, 0)


class CIResult(BaseModel):
    partial: Check
    full: Check


@register_task("cline")
class ClineTask(Task):
    config_model = ClineTaskConfig
    config: ClineTaskConfig

    async def run(self) -> TaskResult:
        cfg = self.config
        sample = cfg.metadata
        setup = {key: sample[key] for key in ("instance_id", "repo", "base_commit", "env", "dataset")}
        setup["test_patch"] = sample.get("test_patch", "")
        async with self.build_sandbox() as sandbox:
            await run_driver(sandbox, cfg.prepare_argv, setup, workdir=None, timeout=cfg.setup_timeout)
            agent = await self.build_agent().run(sandbox=sandbox, messages=cfg.prompt, workdir=cfg.workdir)
            info = {"instance_id": setup["instance_id"], "agent": agent.info}
            if agent.finished is False:
                return TaskResult(finished=False, extra_info=info)
            evaluation = {**setup, "FAIL_TO_PASS": sample["FAIL_TO_PASS"], "PASS_TO_PASS": sample["PASS_TO_PASS"]}
            result = await run_driver(sandbox, cfg.eval_argv, evaluation, workdir=cfg.workdir, timeout=cfg.eval_timeout)
            ci = CIResult.model_validate(result)
            return TaskResult(
                reward=max(-1.0, ci.partial.score(1.0) + ci.full.score(0.5)),
                finished=agent.finished,
                extra_info={**info, "ci_result": result},
            )
