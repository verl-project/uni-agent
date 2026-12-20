"""CPU tests for the AutomationBench task integration."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from datasets import Dataset

from uni_agent.agents.react.agent import ReActConfig
from uni_agent.agents.react.model import OpenAICompatibleChatModel
from uni_agent.tasks import TaskConfigResolver, get_task
from uni_agent.tasks.automation_bench.task import AUTOMATION_BENCH_TOOLS, _setup_state

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def test_config_contract():
    expected_tools = [dict(spec) for spec in AUTOMATION_BENCH_TOOLS]
    task = get_task({"name": "automation_bench"})
    assert task.config.sandbox is None
    assert isinstance(task.config.agent, ReActConfig)
    assert task.config.agent.tools == expected_tools

    # ReAct options survive while caller's ReActConfig is not mutated in place; non-ReAct agents are rejected.
    shared_react = ReActConfig(max_steps=30)
    original_tools = list(shared_react.tools)
    custom = get_task({"name": "automation_bench", "agent": shared_react})
    assert custom.config.agent.max_steps == 30
    assert custom.config.agent.tools == expected_tools
    assert shared_react.tools == original_tools
    assert get_task(custom.config.model_dump()).config == custom.config

    with pytest.raises(ValueError):
        get_task({"name": "automation_bench", "agent": {"name": "claude_code"}})


@pytest.mark.asyncio
async def test_end_to_end_parallel_rollouts(tmp_path, monkeypatch):
    pytest.importorskip("automationbench")
    from uni_agent.tasks.automation_bench.preprocess import build_dataset

    # 1. Preprocess -> Parquet roundtrip -> TaskConfigResolver with the shipped YAML.
    parquet_path = tmp_path / "simple.parquet"
    build_dataset(["simple"]).to_parquet(str(parquet_path))
    rows = {
        row["extra_info"]["tools_kwargs"]["task"]["metadata"]["instance_id"]: row
        for row in Dataset.from_parquet(str(parquet_path))
    }
    row = rows["simple.email_sf_contact_assistant_update"]
    sample = {**row["extra_info"]["tools_kwargs"]["task"], "prompt": row["prompt"]}
    resolver = TaskConfigResolver.from_file(
        str(Path(__file__).resolve().parents[3] / "examples/automation_bench/task_config.yaml")
    )

    # 2. Guardrail: OPENAI_API_KEY disables the live-billable simulated ChatGPT service.
    monkeypatch.setenv("OPENAI_API_KEY", "should-never-be-used")
    info_with_chatgpt = json.loads(sample["metadata"]["info"])
    info_with_chatgpt["zapier_tools"].append("chatgpt_send_prompt")
    guarded = _setup_state({**sample["metadata"], "info": json.dumps(info_with_chatgpt)})
    assert "chatgpt" not in guarded["world"].meta.allowed_services

    # 3. Parallel ReAct rollouts exercising all 4 tools, JSON-string params/body passthrough, and real rubric scoring.
    async def fake_completion(self, body):
        messages = body["messages"]
        assert messages[:2] == row["prompt"]
        assert {t["function"]["name"] for t in body["tools"]} == {
            "api_search",
            "api_fetch",
            "base64_encode",
            "get_current_time",
        }
        assert all("world" not in t["function"]["parameters"]["properties"] for t in body["tools"])
        if body["model"] == "broken":
            raise RuntimeError("endpoint failed")
        if len(messages) == 2 and body["model"] != "noop":
            update = {"AssistantName": "Kevin Torres"}
            if body["model"] == "complete":
                update["AssistantEmail"] = "kevin.torres@ironclad.example.com"
            fetch_args = {
                "method": "PATCH",
                "url": "https://yourinstance.salesforce.com/services/data/v61.0/sobjects/Contact/003010",
                "params": "{}",
                "body": json.dumps(update),
            }
            calls = [
                {"id": "t1", "type": "function", "function": {"name": "get_current_time", "arguments": "{}"}},
                {"id": "t2", "type": "function", "function": {"name": "base64_encode", "arguments": '{"text": "ok"}'}},
                {
                    "id": "t3",
                    "type": "function",
                    "function": {"name": "api_search", "arguments": '{"query": "salesforce contact", "top_k": 1}'},
                },
                {
                    "id": "t4",
                    "type": "function",
                    "function": {"name": "api_fetch", "arguments": json.dumps(fetch_args)},
                },
            ]
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": calls}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "Done"}}]}

    monkeypatch.setattr(OpenAICompatibleChatModel, "_post_chat_completion", fake_completion)

    async def run(model: str, **extra):
        endpoint = {"base_url": "http://test/v1", "model_name": model}
        task = get_task(resolver.resolve({**sample, **extra}, runtime_model=endpoint))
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
