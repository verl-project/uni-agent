"""Run the Cline editor extension in the task's sandbox."""

import json
from typing import Any
from uuid import uuid4

from pydantic import Field

from uni_agent.agents.base import Agent, AgentConfig, AgentResult
from uni_agent.agents.registry import register_agent
from uni_agent.sandbox import Sandbox


class ClineConfig(AgentConfig):
    name: str = "cline"
    gui_driver: str = "/opt/cline/run-gui"
    run_timeout: int = Field(default=1800, gt=0)


@register_agent("cline")
class ClineAgent(Agent):
    config_model = ClineConfig
    config: ClineConfig

    async def run(self, *, sandbox: Sandbox, messages: list[dict[str, Any]], workdir: str | None = None) -> AgentResult:
        model = self.config.model
        if not model.base_url or not model.model_name or not model.api_key:
            raise ValueError("Cline requires a model endpoint, model name and API key")
        if len(messages) != 1 or messages[0].get("role") != "user":
            raise ValueError("Cline expects a single SWE task user message")
        prompt = messages[0].get("content")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Cline requires a non-empty text prompt")
        path = f"/tmp/cline-prompt-{uuid4().hex}"
        try:
            await sandbox.write_file(path, prompt)
            result = await sandbox.exec(
                [self.config.gui_driver, path],
                workdir=workdir,
                env={
                    "OPENAI_BASE_URL": model.base_url,
                    "OPENAI_API_KEY": model.api_key,
                    "OPENAI_MODEL": model.model_name,
                    "CLINE_TIMEOUT": str(self.config.run_timeout),
                },
                timeout=self.config.run_timeout + 30,
            )
        finally:
            await sandbox.exec(["rm", "-f", path], timeout=30)
        # Sandbox.exec reports -1 for its outer deadline, GNU timeout returns 124.
        if result.exit_code in (-1, 124):
            return AgentResult(finished=False, info={"end_reason": "timeout"})
        if result.exit_code:
            raise RuntimeError(f"Cline driver exited {result.exit_code}: {result.stderr[-2000:]}")
        outcome = json.loads(result.stdout)
        task_id = outcome["task_id"]
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Cline driver returned an empty task ID")
        info = {"cline_task_id": task_id}
        if "end_reason" in outcome:
            return AgentResult(finished=False, info={**info, "end_reason": outcome["end_reason"]})
        return AgentResult(finished=True, info=info)
