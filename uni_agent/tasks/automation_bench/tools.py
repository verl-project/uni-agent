"""Bind AutomationBench's API toolset to a single rollout's world."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from inspect import getdoc
from typing import Any, ClassVar

from automationbench.schema.clock import scenario_clock
from automationbench.schema.world import WorldState
from automationbench.tools.api import api_fetch, api_search, base64_encode, get_current_time
from automationbench.tools.api.fetch import fetch_tool_parameters
from pydantic import BaseModel, Field, field_validator

from uni_agent.sandbox import SandboxBackend
from uni_agent.tools import Tool, ToolError, ToolResult
from uni_agent.tools.base import register_tool


class _SearchArgs(BaseModel):
    query: str = Field(
        description='Space-separated keywords (e.g. "inbox messages", "trash", "send label"). '
        'Uses API-native terms: "messages" not "emails", "trash" not "delete".',
    )
    top_k: int = Field(default=5, gt=0, description="Maximum number of results to return (default 5).")


class _FetchArgs(BaseModel):
    method: str = Field(description="HTTP method (GET, POST, PUT, PATCH, DELETE).")
    url: str = Field(
        description='Full API URL from api_search results (e.g., "https://api.hubapi.com/crm/v3/objects/contacts").',
    )
    # The upstream schema below describes nullable objects and array request bodies.
    params: Any = Field(
        default=None,
        description='Query parameters as a JSON object (e.g., {"labelIds": "INBOX"}), '
        "matching the endpoint's request.query_params schema from api_search.",
    )
    body: Any = Field(
        default=None,
        description='Request body as a JSON object (e.g., {"subject": "Hi", "body": "Hello"}), '
        "matching the endpoint's request.body schema from api_search (a JSON array where that schema is an array).",
    )

    @field_validator("params", "body", mode="before")
    @classmethod
    def _coerce_json_string(cls, v: Any) -> Any:
        # Some models and XML tool parsers emit JSON-encoded strings (or "null") for anyOf fields.
        if not isinstance(v, str):
            return v
        text = v.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return v


class _EncodeArgs(BaseModel):
    text: str = Field(description="Plaintext to encode (an email body, or a full RFC 2822 message).")


class _ClockArgs(BaseModel):
    pass


class _APITool(Tool):
    function: ClassVar[Callable[..., str]]

    def __init__(self, sandbox: SandboxBackend | None, *, world: WorldState | None = None):
        super().__init__(sandbox)
        self.world = world
        # Keep only the overview from the upstream docstring; Args are on args_model fields.
        doc = getdoc(self.function) or ""
        self.description = doc.split("\n\nArgs:", 1)[0].split("\n\nReturns:", 1)[0].strip()

    def _invoke(self, args: dict[str, Any]) -> str:
        if self.world is None:
            raise ToolError("This tool requires an AutomationBench world")
        with scenario_clock(self.world.meta.current_time):
            if self.function is api_search:
                return api_search(**args)
            # The official runner treats {} as an omitted optional parameter.
            cleaned = {k: v for k, v in args.items() if not (isinstance(v, dict) and not v)}
            return self.function(self.world, **cleaned)

    async def run(self, args: dict[str, Any], *, timeout: float | None = None) -> ToolResult:
        try:
            # Keep synchronous search and API simulation off the actor's event loop.
            output = await asyncio.wait_for(asyncio.to_thread(self._invoke, args), timeout=timeout)
        except asyncio.TimeoutError as exc:
            # A running thread cannot be cancelled. Abandon this world instead of
            # continuing the episode or scoring it while a write can still finish.
            raise TimeoutError(f"{self.name} exceeded its {timeout}s time limit") from exc
        except (TypeError, ValueError, KeyError) as exc:
            raise ToolError(str(exc)) from exc
        return ToolResult.from_text(output)


@register_tool("ab_api_search")
class _SearchTool(_APITool):
    name = "api_search"
    function = staticmethod(api_search)
    args_model = _SearchArgs


@register_tool("ab_api_fetch")
class _FetchTool(_APITool):
    name = "api_fetch"
    function = staticmethod(api_fetch)
    args_model = _FetchArgs

    def schema(self) -> dict:
        schema = super().schema()
        function = schema["function"]
        function["parameters"] = fetch_tool_parameters(function["parameters"])
        function["strict"] = False
        return schema


@register_tool("ab_base64_encode")
class _EncodeTool(_APITool):
    name = "base64_encode"
    function = staticmethod(base64_encode)
    args_model = _EncodeArgs


@register_tool("ab_get_current_time")
class _ClockTool(_APITool):
    name = "get_current_time"
    function = staticmethod(get_current_time)
    args_model = _ClockArgs
