from __future__ import annotations

import asyncio
import json

import pytest

from uni_agent.logging import debug_inference

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _spans(text: str) -> list[dict]:
    lines = [line for line in text.splitlines() if line.startswith(debug_inference.MARKER)]
    assert all(" " not in line for line in lines)  # one token: Ray's log deduplication never folds it
    return [json.loads(line[len(debug_inference.MARKER) :]) for line in lines]


@pytest.mark.parametrize("value", [None, "", "0", "false", "off"])
def test_off_by_default(monkeypatch, capsys, value):
    monkeypatch.delenv("VERL_TPU_TIMELINE", raising=False)
    monkeypatch.delenv("DEBUG_INFERENCE_LOGS", raising=False)
    if value is not None:
        monkeypatch.setenv("VERL_TPU_TIMELINE", value)
        monkeypatch.setenv("DEBUG_INFERENCE_LOGS", value)
    debug_inference.emit("tool", 1.0, tool="shell")
    with debug_inference.span("setup") as details:
        details["x"] = 1
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("env_var", ["VERL_TPU_TIMELINE", "DEBUG_INFERENCE_LOGS"])
def test_spans_carry_the_bound_rid_and_args(monkeypatch, capsys, env_var):
    monkeypatch.delenv("VERL_TPU_TIMELINE", raising=False)
    monkeypatch.delenv("DEBUG_INFERENCE_LOGS", raising=False)
    monkeypatch.setenv(env_var, "1")
    debug_inference.emit("tool", 10.0, tool="stateful shell", skipped=None)
    with debug_inference.bind_rid("rid-1"), debug_inference.span("setup", image="img") as details:
        details["ok"] = True
    tool, setup = _spans(capsys.readouterr().out)
    assert (tool["name"], tool["group"], tool["lane"], tool["ts"]) == ("tool", "agent", "unknown", 10.0)
    assert tool["args"] == {"tool": "stateful shell"}  # None values are dropped
    assert (setup["lane"], setup["args"]) == ("rid-1", {"image": "img", "ok": True})
    assert setup["dur"] >= 0.0


def test_span_marks_errors_and_rid_follows_spawned_tasks(monkeypatch, capsys):
    monkeypatch.setenv("DEBUG_INFERENCE_LOGS", "1")

    async def child():
        debug_inference.emit("tool", 1.0)

    async def scenario():
        with debug_inference.bind_rid("rid-1"):
            await asyncio.create_task(child())
            with pytest.raises(ValueError), debug_inference.span("reward"):
                raise ValueError("boom")

    asyncio.run(scenario())
    tool, reward = _spans(capsys.readouterr().out)
    assert tool["lane"] == "rid-1"
    assert reward["args"] == {"status": "error", "error": "ValueError"}
