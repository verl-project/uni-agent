"""CPU coverage for the AutomationBench task integration."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from datasets import Dataset

from uni_agent.agents.react.agent import ReActConfig
from uni_agent.agents.react.model import OpenAICompatibleChatModel
from uni_agent.sandbox import LocalSandbox
from uni_agent.sandbox.registry import SANDBOX_REGISTRY
from uni_agent.tasks import TaskConfigResolver, get_task
from uni_agent.tasks.automation_bench.task import AUTOMATION_BENCH_TOOLS, _setup_state
from uni_agent.tools import Toolbox
from uni_agent.tools.base import TOOL_REGISTRY

pytestmark = [pytest.mark.cpu, pytest.mark.level0]

_SYNTHETIC_FILES: dict[str, str] = {
    "automationbench/__init__.py": "",
    "automationbench/schema/__init__.py": "",
    "automationbench/schema/clock.py": """
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

_bound: ContextVar[datetime | None] = ContextVar("scenario_now", default=None)

def as_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)

def scenario_now() -> datetime:
    return _bound.get() or datetime.now(timezone.utc)

@contextmanager
def scenario_clock(moment: datetime) -> Iterator[None]:
    token = _bound.set(as_utc(moment))
    try:
        yield
    finally:
        _bound.reset(token)
""",
    "automationbench/schema/world.py": """
from __future__ import annotations
from datetime import datetime, timezone
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

class WorldMeta(BaseModel):
    model_config = ConfigDict(validate_assignment=True, extra="forbid")
    schema_version: str = "0.1.0"
    current_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    allowed_services: list[str] | None = None
    _encoded: list[str] = PrivateAttr(default_factory=list)

    @property
    def encoded(self) -> list[str]:
        return self._encoded

class GmailState(BaseModel):
    messages: dict[str, dict[str, Any]] = Field(default_factory=dict)

class SalesforceState(BaseModel):
    contacts: dict[str, dict[str, Any]] = Field(default_factory=dict)

class WorldState(BaseModel):
    model_config = ConfigDict(validate_assignment=True, extra="forbid")
    meta: WorldMeta = Field(default_factory=WorldMeta)
    gmail: GmailState = Field(default_factory=GmailState)
    salesforce: SalesforceState = Field(default_factory=SalesforceState)
    google_drive: dict[str, Any] = Field(default_factory=dict)
    chatgpt: dict[str, Any] = Field(default_factory=dict)
""",
    "automationbench/tools/__init__.py": "",
    "automationbench/tools/api/__init__.py": """
from automationbench.tools.api.clock import get_current_time
from automationbench.tools.api.encode import base64_encode
from automationbench.tools.api.fetch import api_fetch
from automationbench.tools.api.search import api_search
""",
    "automationbench/tools/api/impl/__init__.py": "",
    "automationbench/tools/api/impl/google_sheets.py": """
def initialize_protected_rows(world, assertions):
    return None
""",
    "automationbench/tools/api/clock.py": """
import json
from automationbench.schema.clock import as_utc
from automationbench.schema.world import WorldState

def get_current_time(world: WorldState) -> str:
    \"\"\"Get the workspace scenario timestamp.\"\"\"
    return json.dumps({"now": as_utc(world.meta.current_time).isoformat().replace("+00:00", "Z")})
""",
    "automationbench/tools/api/encode.py": """
import base64
from automationbench.schema.world import WorldState

def base64_encode(world: WorldState, text: str) -> str:
    \"\"\"Encode plaintext to base64url.\"\"\"
    world.meta.encoded.append(text)
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")
""",
    "automationbench/tools/api/search.py": """
import json

def api_search(query: str, top_k: int = 5) -> str:
    \"\"\"Search available API endpoints by keyword.\"\"\"
    endpoints = [
        {"id": "gmail.get", "method": "GET", "url": "https://gmail.googleapis.com/gmail/v1/users/{userId}/messages/{id}"},
        {"id": "sf.patch", "method": "PATCH", "url": "https://yourinstance.salesforce.com/services/data/v61.0/sobjects/Contact/{id}"},
    ]
    hits = [ep for ep in endpoints if any(tok in ep["url"].lower() for tok in query.lower().split())][:top_k]
    return json.dumps({"results": hits or endpoints[:top_k], "count": len(hits or endpoints[:top_k])})
""",
    "automationbench/tools/api/fetch.py": """
import copy
import json
from typing import Any
from automationbench.schema.clock import scenario_now
from automationbench.schema.world import WorldState

def fetch_tool_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    schema = copy.deepcopy(parameters)
    schema["properties"]["params"] = {"anyOf": [{"type": "object"}, {"type": "null"}], **schema["properties"]["params"]}
    schema["properties"]["body"] = {
        "anyOf": [{"type": "object"}, {"type": "array"}, {"type": "null"}],
        **schema["properties"]["body"],
    }
    return schema

def api_fetch(world: WorldState, method: str, url: str, params: object = None, body: object = None) -> str:
    \"\"\"Call an API endpoint by full URL.\"\"\"
    if "gmail.googleapis.com" in url:
        msg_id = url.rstrip("/").split("/")[-1]
        return json.dumps(world.gmail.messages.get(msg_id, {}))
    if "salesforce.com" in url:
        cid = url.rstrip("/").split("/")[-1]
        contact = world.salesforce.contacts[cid]
        for key, value in (body or {}).items():
            contact[key.lower()] = value
        contact["updated_at"] = scenario_now().isoformat()
        return json.dumps({"ok": True, "contact": contact})
    return json.dumps({"error": {"code": 404}})
""",
    "automationbench/rubric/__init__.py": """
from automationbench.schema.world import WorldState

def _check(world: WorldState, assertion: dict) -> bool:
    contact = world.salesforce.contacts.get(assertion["record_id"], {})
    return contact.get(assertion["field"]) == assertion["value"]

def partial_credit(state: dict, **kwargs) -> float:
    world = state["world"]
    assertions = state["info"]["assertions"]
    initial = WorldState(**state["initial_state"])
    passed = total = 0
    results = []
    for a in assertions:
        ok = _check(world, a)
        init_ok = _check(initial, a)
        if init_ok and ok:
            results.append({"type": a["type"], "passed": True, "excluded": True})
            continue
        total += 1
        passed += int(ok)
        results.append({"type": a["type"], "passed": bool(ok), "excluded": False})
    score = passed / total if total else 0.0
    state["partial_credit"] = score
    state["_assertion_results"] = results
    return score

def task_completed_correctly(state: dict, **kwargs) -> float:
    return float(state.get("partial_credit", 0.0) == 1.0)
""",
    "automationbench/domains/__init__.py": """
import json
from datasets import Dataset, concatenate_datasets

PUBLIC_DOMAINS = ["sales", "finance"]

def _row(example_id: int, task_name: str, initial_state: dict, assertions: list[dict], tools: list[str]) -> dict:
    return {
        "example_id": example_id,
        "prompt": [
            {"role": "system", "content": "You are a workflow automation agent."},
            {"role": "user", "content": f"Complete {task_name}."},
        ],
        "info": json.dumps({
            "task_name": task_name,
            "initial_state": initial_state,
            "assertions": assertions,
            "zapier_tools": tools,
        }),
    }

_DATA = {
    "sales": [
        _row(
            1,
            "sales.update_phone",
            {"salesforce": {"contacts": {"003001": {"phone": "+1-555-0000"}}}},
            [{"type": "salesforce_field_equals", "record_id": "003001", "field": "phone", "value": "+1-555-0101"}],
            ["salesforce_contact_update"],
        )
    ],
    "finance": [
        _row(
            2,
            "finance.update_phone",
            {"salesforce": {"contacts": {"003002": {"phone": "+1-555-0000"}}}},
            [{"type": "salesforce_field_equals", "record_id": "003002", "field": "phone", "value": "+1-555-0202"}],
            ["salesforce_contact_update"],
        )
    ],
    "simple": [
        _row(
            10,
            "simple.email_sf_contact_phone_update",
            {
                "gmail": {"messages": {"msg_3001": {"body": "My new phone is +1-555-0101"}}},
                "salesforce": {"contacts": {"003001": {"phone": "+1-555-0000"}}},
            },
            [{"type": "salesforce_field_equals", "record_id": "003001", "field": "phone", "value": "+1-555-0101"}],
            ["gmail_find_email", "salesforce_contact_update"],
        ),
        _row(
            11,
            "simple.email_sf_contact_assistant_update",
            {"salesforce": {"contacts": {"003010": {"assistantname": "", "assistantemail": ""}}}},
            [
                {
                    "type": "salesforce_field_equals",
                    "record_id": "003010",
                    "field": "assistantname",
                    "value": "Kevin Torres",
                },
                {
                    "type": "salesforce_field_equals",
                    "record_id": "003010",
                    "field": "assistantemail",
                    "value": "kevin.torres@ironclad.example.com",
                },
            ],
            ["salesforce_contact_update"],
        ),
    ],
}

def get_combined_dataset(domains: list[str]) -> Dataset:
    parts = [Dataset.from_list(_DATA[d]) for d in domains]
    return parts[0] if len(parts) == 1 else concatenate_datasets(parts)
""",
}


@pytest.fixture(scope="module")
def simple_rows(tmp_path_factory: pytest.TempPathFactory):
    """Use the real installed AutomationBench if present, else a minimal offline stub."""
    using_stub = importlib.util.find_spec("automationbench") is None
    stub_root: str | None = None
    if using_stub:
        root = tmp_path_factory.mktemp("synthetic_automationbench")
        for rel_path, content in _SYNTHETIC_FILES.items():
            target = root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content.lstrip("\n"), encoding="utf-8")
        stub_root = str(root)
        sys.path.append(stub_root)

    try:
        from uni_agent.tasks.automation_bench.preprocess import build_dataset

        yield {
            row["extra_info"]["tools_kwargs"]["task"]["metadata"]["instance_id"]: row
            for row in build_dataset(["simple"])
        }
    finally:
        if using_stub and stub_root is not None:
            if stub_root in sys.path:
                sys.path.remove(stub_root)
            for name in [m for m in sys.modules if m == "automationbench" or m.startswith("automationbench.")]:
                sys.modules.pop(name, None)
            sys.modules.pop("uni_agent.tasks.automation_bench.tools", None)
            for key in [k for k in TOOL_REGISTRY if k.startswith("ab_")]:
                TOOL_REGISTRY.pop(key, None)


def test_config_enforces_react_agent_and_optional_sandbox():
    expected_tools = [dict(spec) for spec in AUTOMATION_BENCH_TOOLS]
    default_task = get_task({"name": "automation_bench"})
    assert default_task.config.sandbox is None
    assert isinstance(default_task.config.agent, ReActConfig)
    assert default_task.config.agent.name == "react"
    assert default_task.config.agent.tools == expected_tools

    # ReAct options (e.g. max_steps) are preserved while tools are always the four AutomationBench API tools.
    custom_react = get_task({"name": "automation_bench", "agent": {"name": "react", "max_steps": 30}})
    assert isinstance(custom_react.config.agent, ReActConfig)
    assert custom_react.config.agent.max_steps == 30
    assert custom_react.config.agent.tools == expected_tools
    assert get_task(custom_react.config.model_dump()).config == custom_react.config

    # Direct ReActConfig is not mutated in place and non-ReAct agents are rejected.
    shared_react = ReActConfig(max_steps=15)
    original_tools = list(shared_react.tools)
    direct = get_task({"name": "automation_bench", "agent": shared_react})
    assert direct.config.agent.tools == expected_tools
    assert shared_react.tools == original_tools

    with pytest.raises(ValueError):
        get_task({"name": "automation_bench", "agent": {"name": "claude_code"}})

    for provider in ("local", "docker"):
        configured = get_task({"name": "automation_bench", "sandbox": {"provider": provider}})
        assert configured.config.sandbox.provider == provider


def test_public_and_simple_preprocess_roundtrip(simple_rows, tmp_path):
    from uni_agent.tasks.automation_bench.preprocess import build_dataset

    public = build_dataset()
    assert len(public) >= 2
    assert len(simple_rows) >= 2

    path = tmp_path / "tasks.parquet"
    public.to_parquet(str(path))
    restored = Dataset.from_parquet(str(path))
    assert restored[0] == public[0]
    for row in restored:
        task = row["extra_info"]["tools_kwargs"]["task"]
        assert task["name"] == "automation_bench"
        assert [message["role"] for message in row["prompt"]] == ["system", "user"]
        assert _setup_state(task["metadata"])["info"]["assertions"]


@pytest.mark.asyncio
async def test_api_toolbox(simple_rows, monkeypatch):
    from uni_agent.tasks.automation_bench import tools as _  # noqa: F401 - register tools

    row = simple_rows["simple.email_sf_contact_phone_update"]
    metadata = row["extra_info"]["tools_kwargs"]["task"]["metadata"]
    info = json.loads(metadata["info"])
    info["initial_state"]["meta"] = {"current_time": "2026-02-20T09:00:00Z"}
    info["zapier_tools"].extend(["google_drive_find_multiple_files", "chatgpt_send_prompt"])
    monkeypatch.setenv("OPENAI_API_KEY", "should-never-be-used")
    world = _setup_state({**metadata, "info": json.dumps(info)})["world"]
    assert "google_drive" in world.meta.allowed_services
    assert "chatgpt" not in world.meta.allowed_services

    box = Toolbox.from_specs([{**spec, "world": world} for spec in AUTOMATION_BENCH_TOOLS], sandbox=None)
    assert box.names() == ["api_search", "api_fetch", "base64_encode", "get_current_time"]
    assert json.loads((await box.call("get_current_time")).text)["now"] == "2026-02-20T09:00:00Z"
    assert (await box.call("base64_encode", {"text": "hi"})).text == "aGk="
    assert world.meta.encoded == ["hi"]
    search = await box.call("api_search", {"query": "gmail get message", "top_k": 1})
    url = json.loads(search.text)["results"][0]["url"].format(userId="me", id="msg_3001")
    args = {"method": "GET", "url": url, "body": None, "params": {}}
    assert "+1-555-0101" in (await box.call("api_fetch", args)).text
    assert "+1-555-0101" in (await box.call("api_fetch", {**args, "params": "{}", "body": "null"})).text
    assert (await box.call("api_fetch", {**args, "body": "{bad"})).status == "format_error"
    assert (await box.call("api_fetch", {**args, "world": {}})).status == "format_error"
    assert (await box.call("shell")).status == "format_error"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_sandbox", [False, True])
async def test_optional_sandbox_lifecycle(simple_rows, monkeypatch, with_sandbox):
    events = []

    class TestSandbox(LocalSandbox):
        async def start(self):
            events.append("start")

        async def stop(self):
            events.append("stop")

    async def fake_completion(self, body):
        events.append("query")
        return {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    monkeypatch.setitem(SANDBOX_REGISTRY, "test_sandbox", TestSandbox)
    monkeypatch.setattr(OpenAICompatibleChatModel, "_post_chat_completion", fake_completion)
    row = simple_rows["simple.email_sf_contact_phone_update"]
    sample = {
        **row["extra_info"]["tools_kwargs"]["task"],
        "prompt": row["prompt"],
        "agent": {"name": "react", "model": {"base_url": "http://test/v1", "model_name": "mock"}},
    }
    if with_sandbox:
        sample["sandbox"] = {"provider": "test_sandbox"}
    result = await get_task(sample).run()
    assert result.finished is True
    assert events == (["start", "query", "stop"] if with_sandbox else ["query"])


@pytest.mark.asyncio
async def test_parallel_rollouts_partial_credit_and_binary_mode(simple_rows, monkeypatch):
    row = simple_rows["simple.email_sf_contact_assistant_update"]
    config = Path(__file__).resolve().parents[3] / "examples/automation_bench/task_config.yaml"
    resolver = TaskConfigResolver.from_file(str(config))
    sample = {**row["extra_info"]["tools_kwargs"]["task"], "prompt": row["prompt"]}
    from_specs = Toolbox.from_specs

    def check_sandbox(specs, *, sandbox):
        assert sandbox is None
        return from_specs(specs, sandbox=sandbox)

    monkeypatch.setattr(Toolbox, "from_specs", check_sandbox)

    async def fake_completion(self, body):
        messages = body["messages"]
        assert messages[:2] == row["prompt"]
        assert {tool["function"]["name"] for tool in body["tools"]} == {
            "api_search",
            "api_fetch",
            "base64_encode",
            "get_current_time",
        }
        assert all("world" not in tool["function"]["parameters"]["properties"] for tool in body["tools"])
        if body["model"] == "broken":
            raise RuntimeError("endpoint failed")
        response = {"role": "assistant", "content": "Done"}
        if len(messages) == 2 and body["model"] != "noop":
            update = {"AssistantName": "Kevin Torres"}
            if body["model"] == "complete":
                update["AssistantEmail"] = "kevin.torres@ironclad.example.com"
            args = {
                "method": "PATCH",
                "url": "https://yourinstance.salesforce.com/services/data/v61.0/sobjects/Contact/003010",
                "body": update,
            }
            response["tool_calls"] = [
                {"id": "patch", "type": "function", "function": {"name": "api_fetch", "arguments": json.dumps(args)}}
            ]
        elif body["model"] != "noop":
            assert messages[-1]["role"] == "tool" and messages[-1]["tool_call_id"] == "patch"
        return {"choices": [{"message": response}]}

    monkeypatch.setattr(OpenAICompatibleChatModel, "_post_chat_completion", fake_completion)

    async def run(model: str, **extra):
        endpoint = {"base_url": "http://test/v1", "model_name": model}
        resolved = resolver.resolve({**sample, **extra}, runtime_model=endpoint)
        task = get_task(resolved)
        original_agent = task.config.agent.model_dump()
        monkeypatch.setattr(task, "build_sandbox", lambda: pytest.fail("unexpected sandbox creation"))
        result = await task.run()
        assert task.config.agent.model_dump() == original_agent
        return result

    full, partial, empty, partial_binary = await asyncio.gather(
        run("complete"),
        run("partial"),
        run("noop"),
        run("partial", reward_mode="binary"),
    )
    assert [r.reward for r in (full, partial, empty, partial_binary)] == [1.0, 0.5, 0.0, 0.0]
    assert [r.accuracy for r in (full, partial, empty, partial_binary)] == [1.0, 0.0, 0.0, 0.0]
    assert full.extra_info["resolved"] and not partial.extra_info["resolved"]
    assert partial.finished and partial.extra_info["eval_completed"]
    assert len(partial.extra_info["eval_report"]["assertion_results"]) == 2
    assert partial_binary.extra_info["eval_report"]["partial_credit"] == 0.5
    with pytest.raises(RuntimeError, match="endpoint failed"):
        await run("broken")
