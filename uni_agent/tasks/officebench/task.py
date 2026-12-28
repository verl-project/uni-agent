"""OfficeBench task for Jiuwenswarm."""
import os
import re
from pathlib import Path

from uni_agent.agents.jiuwenswarm.agent import JiuwenswarmConfig
from uni_agent.sandbox import ExecResult
from uni_agent.sandbox.agent_dx import AgentDxSandbox

from ..base import Task, TaskConfig, TaskResult
from ..registry import register_task
from .reward import evaluate


class OfficeBenchTaskConfig(TaskConfig):
    name: str = "officebench"
    officebench_root: str
    agent: JiuwenswarmConfig


class OfficeBenchSandbox(AgentDxSandbox):
    def _result(self, result, command_id=None):
        status = getattr(result, "status", None)
        # A confirmed timeout can also carry truncated output.
        if getattr(status, "value", status) == "TIMED_OUT":
            return ExecResult(-1, "", "Agent DX command execution timed out")
        return super()._result(result, command_id)


@register_task("officebench")
class OfficeBenchTask(Task):
    config_model = OfficeBenchTaskConfig

    def build_sandbox(self):
        if self.config.sandbox.provider == "agent_dx":
            config = self.config.sandbox
            registry = os.getenv("ADX_REGISTRY", "127.0.0.1:15000").rstrip("/")
            image = config.image
            if image and "/" not in image:
                image = f"{registry}/{image}"
            mounts = [
                mount if "/" in mount.image
                else mount.model_copy(update={"image": f"{registry}/{mount.image}"})
                for mount in config.image_mounts
            ]
            return OfficeBenchSandbox.from_config(
                config.model_copy(update={"image": image, "image_mounts": mounts}),
            )
        return super().build_sandbox()

    async def run(self) -> TaskResult:
        cfg = self.config
        bench_root = Path(cfg.officebench_root).resolve()
        task_id = str(cfg.metadata["task_id"])
        subtask_id = str(cfg.metadata["subtask_id"])
        if not re.fullmatch(r"[123]-[0-9]+", task_id) or not subtask_id.isdecimal():
            raise ValueError("Invalid OfficeBench case identifier")

        case = bench_root / "tasks" / task_id / "subtasks" / f"{subtask_id}.json"
        testbed = bench_root / "tasks" / task_id / "testbed"
        if not case.is_file():
            raise FileNotFoundError(case)

        async with self.build_sandbox() as sandbox:
            await sandbox.upload(bench_root / "apps", "/apps")

            if testbed.is_dir():
                await sandbox.upload(testbed, "/testbed")
            result = await sandbox.exec([
                "mkdir", "-p", "/testbed/data",
                "/testbed/emails", "/testbed/calendar",
            ])
            if result.exit_code:
                raise RuntimeError(f"Preparing OfficeBench testbed failed: {result.stderr}")

            app_dir = "/apps/jiuwenswarm"
            await sandbox.upload(Path(__file__).with_name("apps"), app_dir)

            agent_result = await self.build_agent().run(
                sandbox=sandbox, messages=cfg.prompt, workdir="/testbed",
            )
            reward = await evaluate(sandbox, bench_root, case)

        return TaskResult(
            reward=reward,
            accuracy=reward,
            finished=agent_result.finished,
            extra_info={"instance_id": cfg.metadata["instance_id"], "agent_info": agent_result.info},
        )
