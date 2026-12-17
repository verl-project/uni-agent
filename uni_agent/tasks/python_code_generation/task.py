"""GitChameleon task for version-conditioned code completion."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from pydantic import Field

from ..base import Task, TaskConfig, TaskResult
from ..registry import register_task

if TYPE_CHECKING:
    from uni_agent.agents import Agent
    from uni_agent.sandbox import Sandbox

logger = logging.getLogger(__name__)


class GitChameleonTaskConfig(TaskConfig):
    name: str = "gitchameleon"
    run_oracle_solution: bool = Field(
        default=False,
        description="Oracle mode: skip the agent and score the dataset's reference solution directly.",
    )
    eval_timeout: float = Field(
        default=240.0,
        description="Per-instance pytest timeout (s) inside the sandbox.",
    )
    use_dataset_venv: bool = Field(
        default=True,
        description="Point the agent's python/pip/pytest at the sample's version-locked "
        "venv (<sandbox_venv_root>/gcham_venv_<venv_key>) instead of the image's own "
        "interpreter. The image ships no numpy/scipy/torch: without this the agent hits "
        "ModuleNotFoundError and then burns tool timeouts retrying `pip install`.",
    )
    sandbox_venv_root: str = Field(
        default="/app/.dataset_venvs",
        description="In-sandbox directory the venvs live in (reward reads it from here).",
    )
    sample_dir: str = Field(
        default="/app",
        description="In-sandbox folder holding sample_<id>.py (the agent's workdir).",
    )
    reward_alpha: float = Field(
        default=0.5,
        description="Shaped reward mix: alpha * stub-normalised test ratio + (1-alpha) * 1[all tests pass].",
    )
    solutions_rel_dir: str = Field(
        default="output",
        description="Relative subfolder under sample_dir where the agent must save the "
        "completed sample_<id>.py (prompt_template: 'a separate subfolder called output').",
    )


@register_task("gitchameleon")
class GitChameleonTask(Task):
    name = "gitchameleon"
    config_model = GitChameleonTaskConfig

    async def run(self) -> TaskResult:
        cfg: GitChameleonTaskConfig = self.config  # type: ignore[assignment]
        sample = cfg.metadata
        example_id = str(sample.get("example_id", "?"))

        async with self.build_sandbox() as sandbox:
            solutions_dir = f"{cfg.sample_dir}/{cfg.solutions_rel_dir}"
            sample_file = sample.get("sample_file_content")
            has_sample_file = isinstance(sample_file, str) and bool(sample_file.strip())
            if has_sample_file:
                await sandbox.exec_shell(f"mkdir -p {solutions_dir}", timeout=120)
                await sandbox.write_file(f"{cfg.sample_dir}/sample_{example_id}.py", sample_file)

            agent_result = None
            agent_error = None
            if cfg.run_oracle_solution:
                reference = sample.get("reference_answer") or sample.get("solution", "")
                sample = {**sample, "answer": reference}
                finished = True
            else:
                agent = self.build_agent()
                await self._prepare_agent_python_env(agent, sandbox, sample, cfg)
                agent_result = await agent.run(
                    sandbox=sandbox,
                    messages=cfg.prompt,
                    workdir=cfg.sample_dir,
                )
                finished = bool(agent_result.finished)
                agent_error = agent_result.info.get("error")

                submission = ""
                if has_sample_file:
                    solution_path = f"{solutions_dir}/sample_{example_id}.py"
                    submission = (await sandbox.read_file(solution_path)).decode("utf-8", errors="replace")
                sample = {
                    **sample,
                    "answer": submission,
                    "answer_source": "file" if submission.strip() else "none",
                }

            from .reward import compute_reward

            result = await compute_reward(
                sample,
                sandbox,
                eval_timeout=cfg.eval_timeout,
                prompt=cfg.prompt,
            )

            result = {
                **result,
                "agent_error": agent_error
            }

            shaped = result.get("shaped_reward")
            train_reward = float(shaped) if shaped is not None else float(result["resolved"])
            return TaskResult(
                reward=float(result["resolved"]),
                accuracy=float(result["resolved"]),
                finished=finished,
                extra_info=result,
            )
