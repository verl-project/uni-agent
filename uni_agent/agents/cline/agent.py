"""Cline GUI session adapter."""

from typing import Any

from pydantic import BaseModel, Field, StrictBool

from uni_agent.agents.base import Agent, AgentConfig, AgentResult
from uni_agent.agents.registry import register_agent
from uni_agent.sandbox import Sandbox
from uni_agent.sandbox._json_driver import run_driver


class ClineConfig(AgentConfig):
    name: str = "cline"
    gui_argv: list[str] = Field(min_length=1)
    run_timeout: float = Field(default=1800, gt=0)


class GuiResult(BaseModel):
    finished: StrictBool
    session_id: str = Field(min_length=1)
    end_reason: str = Field(min_length=1)


@register_agent("cline")
class ClineAgent(Agent):
    config_model = ClineConfig
    config: ClineConfig

    async def run(self, *, sandbox: Sandbox, messages: list[dict[str, Any]], workdir: str | None = None) -> AgentResult:
        model = self.config.model
        if not model.base_url:
            raise ValueError("Cline requires the current session's model.base_url")
        response = await run_driver(
            sandbox,
            self.config.gui_argv,
            {"messages": messages},
            env={
                "OPENAI_BASE_URL": model.base_url,
                "OPENAI_API_KEY": model.api_key,
                "OPENAI_MODEL": model.model_name or "",
            },
            workdir=workdir,
            timeout=self.config.run_timeout,
        )
        gui = GuiResult.model_validate(response)
        return AgentResult(
            finished=gui.finished, info={"plugin_session_id": gui.session_id, "end_reason": gui.end_reason}
        )
