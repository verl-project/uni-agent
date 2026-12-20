"""Run AutomationBench API tasks against the upstream simulator with ReAct."""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import nullcontext
from copy import deepcopy
from typing import Any, Literal

from pydantic import Field, model_validator

from uni_agent.agents import build_agent
from uni_agent.agents.react.agent import ReActConfig
from uni_agent.sandbox import SandboxConfig

from ..base import Task, TaskConfig, TaskResult
from ..registry import register_task

RewardMode = Literal["partial_credit", "binary"]

AUTOMATION_BENCH_TOOLS = [
    {"name": "automation_bench_api_search"},
    {"name": "automation_bench_api_fetch"},
    {"name": "automation_bench_base64_encode"},
    {"name": "automation_bench_get_current_time"},
]


class AutomationBenchTaskConfig(TaskConfig):
    name: str = "automation_bench"
    sandbox: SandboxConfig | None = None
    agent: ReActConfig = Field(default_factory=ReActConfig)
    reward_mode: RewardMode = "partial_credit"

    @model_validator(mode="after")
    def _set_tools(self) -> AutomationBenchTaskConfig:
        self.agent = self.agent.model_copy(update={"tools": [dict(spec) for spec in AUTOMATION_BENCH_TOOLS]})
        return self


def _strip_nulls(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_strip_nulls(item) for item in value if item is not None]
    return value


def _setup_state(metadata: dict[str, Any]) -> dict[str, Any]:
    """Mirror AutomationBenchEnv.setup_state without importing the verifiers runner."""
    from automationbench.schema.world import WorldState
    from automationbench.tools.api.impl.google_sheets import initialize_protected_rows

    raw_info = metadata["info"]
    info = json.loads(raw_info) if isinstance(raw_info, str) else deepcopy(raw_info)
    if info.get("task_name") != metadata["instance_id"] or not info.get("assertions"):
        raise ValueError("Mismatched AutomationBench task name or missing assertions")

    initial_state = _strip_nulls(info.get("initial_state") or {})
    info["assertions"] = _strip_nulls(info["assertions"])
    world = WorldState(**initial_state)
    initialize_protected_rows(world, info["assertions"])

    # A task may grant an empty service via a tool or an assertion alone.
    services = sorted(WorldState.model_fields.keys() - {"meta"}, key=len, reverse=True)
    allowed = set(services).intersection(initial_state)
    for name in [*(info.get("zapier_tools") or ()), *(a["type"] for a in info["assertions"])]:
        for service in services:
            if name == service or name.startswith(service + "_"):
                allowed.add(service)
                break
    # With a live key the upstream ChatGPT simulator can make real, billable requests.
    if os.getenv("OPENAI_API_KEY"):
        allowed.discard("chatgpt")
    world.meta.allowed_services = sorted(allowed)
    # Keep the baseline immutable even if a service mutates a nested JSON field.
    return {"world": world, "initial_state": deepcopy(initial_state), "info": info}


def _score_state(state: dict[str, Any]) -> tuple[float, float]:
    """Score the live WorldState under the task's scenario clock."""
    from automationbench.rubric import partial_credit, task_completed_correctly
    from automationbench.schema.clock import scenario_clock

    with scenario_clock(state["world"].meta.current_time):
        # partial_credit also caches the score used by task_completed_correctly.
        pc = float(partial_credit(state))
        accuracy = float(task_completed_correctly(state))
    return pc, accuracy


@register_task("automation_bench")
class AutomationBenchTask(Task):
    config_model = AutomationBenchTaskConfig

    async def run(self) -> TaskResult:
        from . import tools as _  # noqa: F401 - register automation_bench_* tools

        cfg: AutomationBenchTaskConfig = self.config  # type: ignore[assignment]
        started = time.perf_counter()
        state = await asyncio.to_thread(_setup_state, cfg.metadata)
        # Attach this rollout's live world onto a copy of the fixed tool specs.
        bound_tools = [{**spec, "world": state["world"]} for spec in cfg.agent.tools]
        agent = build_agent(cfg.agent.model_copy(update={"tools": bound_tools}))
        sandbox_context = self.build_sandbox() if cfg.sandbox is not None else nullcontext()
        async with sandbox_context as sandbox:
            result = await agent.run(sandbox=sandbox, messages=cfg.prompt)
        if error := result.info.get("error"):
            raise RuntimeError(f"AutomationBench agent failed: {error}")

        partial_credit_score, accuracy = await asyncio.to_thread(_score_state, state)
        reward = partial_credit_score if cfg.reward_mode == "partial_credit" else accuracy
        return TaskResult(
            reward=reward,
            accuracy=accuracy,
            finished=result.finished,
            extra_info={
                "resolved": bool(accuracy),
                "eval_completed": True,
                "eval_execution_time": time.perf_counter() - started,
                "eval_report": {
                    "task_name": cfg.metadata["instance_id"],
                    "partial_credit": partial_credit_score,
                    "task_completed_correctly": accuracy,
                    "assertion_results": state.get("_assertion_results", []),
                    "steps": result.info.get("steps"),
                    "num_tool_calls": result.info.get("num_tool_calls"),
                },
            },
        )
