from __future__ import annotations

import asyncio
import json

import pytest

from uni_agent.logging import debug_inference

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _spans(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if line.startswith(debug_inference.MARKER):
            assert " " not in line  # one token: Ray's log deduplication never folds it
            out.append(json.loads(line[len(debug_inference.MARKER) :]))
    return out


@pytest.fixture
def debug_on(monkeypatch):
    for name in debug_inference.ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEBUG_INFERENCE_LOGS", "1")


@pytest.mark.parametrize("value", [None, "", "0", "false", "off"])
def test_off_by_default(monkeypatch, capsys, value):
    for name in debug_inference.ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    if value is not None:
        monkeypatch.setenv("DEBUG_INFERENCE_LOGS", value)
    assert not debug_inference.enabled()
    debug_inference.emit("tool", 1.0, 2.0, tool="shell")
    with debug_inference.span("turn") as details:
        details["x"] = 1
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("name", debug_inference.ENV_VARS)
def test_either_env_var_enables(monkeypatch, name):
    for other in debug_inference.ENV_VARS:
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(name, "true")
    assert debug_inference.enabled()


def test_spans_carry_the_bound_rid_and_details(debug_on, capsys, caplog):
    caplog.set_level("INFO", logger="uni_agent")
    debug_inference.emit("tool", 10.0, 1.5, tool="stateful shell", status="ok", skipped=None)
    with debug_inference.bind_rid("session-sample-1-rollout-2-abc"):
        with debug_inference.span("turn", turn=3) as details:
            details["tool_s"] = 0.25
        assert debug_inference.current_rid() == "session-sample-1-rollout-2-abc"
    assert debug_inference.current_rid() is None
    first, second = _spans(capsys.readouterr().out)
    assert first == {
        "name": "tool",
        "group": "agent",
        "lane": "unknown",
        "ts": 10.0,
        "dur": 1.5,
        "args": {"tool": "stateful shell", "status": "ok"},  # None values are dropped
    }
    assert (second["name"], second["lane"], second["args"]) == (
        "turn",
        "session-sample-1-rollout-2-abc",
        {"turn": 3, "tool_s": 0.25},
    )
    expected = "[DEBUG_INFERENCE] tool rid=unknown dur=1.500s tool=stateful shell status=ok"
    assert any(expected in message for message in caplog.messages)


def test_span_marks_errors_and_rid_follows_spawned_tasks(debug_on, capsys):
    async def child():
        debug_inference.emit("tool", 1.0, 0.0)

    async def scenario():
        with debug_inference.bind_rid("rid-1"):
            await asyncio.create_task(child())
            with pytest.raises(ValueError), debug_inference.span("reward"):
                raise ValueError("boom")

    asyncio.run(scenario())
    tool, reward = _spans(capsys.readouterr().out)
    assert tool["lane"] == "rid-1"
    assert reward["args"] == {"status": "error", "error": "ValueError"}
