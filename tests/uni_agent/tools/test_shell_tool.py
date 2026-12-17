"""Tests for :class:`ShellTool` itself (session lifecycle, init_command).

The channel-level behaviors live in test_shell_channel.py; here the shell is
stubbed out entirely so the tool's own logic is exercised.
"""

import logging
import time
from typing import Any

import pytest

from uni_agent.tools import shell as shell_module
from uni_agent.tools.shell import CommandResult, ShellTool


class StubShell:
    """Records commands in order; first run() returns a configurable exit code."""

    def __init__(self, first_exit_code: int = 0) -> None:
        self.commands: list[str] = []
        self.first_exit_code = first_exit_code
        self.closed = False

    async def start(self) -> None:
        return None

    async def run(self, command: str, *, timeout: float = 120.0) -> CommandResult:
        self.commands.append(command)
        exit_code = self.first_exit_code if len(self.commands) == 1 else 0
        now = time.monotonic()
        return CommandResult(
            command_id=len(self.commands),
            command=command,
            exit_code=exit_code,
            stdout="",
            stderr="init exploded" if exit_code else "",
            start_time=now,
            end_time=now,
        )

    async def close(self) -> None:
        self.closed = True


def _make_tool(monkeypatch: pytest.MonkeyPatch, stubs: list[StubShell], **kwargs: Any) -> ShellTool:
    """Stub out session creation: hand out ``stubs`` in order (last one repeats)."""
    created = 0

    async def fake_open_shell_session(*args: Any, **kw: Any) -> StubShell:
        nonlocal created
        stub = stubs[min(created, len(stubs) - 1)]
        created += 1
        return stub

    monkeypatch.setattr(shell_module, "open_shell_session", fake_open_shell_session)
    return ShellTool(object(), **kwargs)  # type: ignore[arg-type]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_init_command_runs_at_start_before_any_agent_command(
    monkeypatch: pytest.MonkeyPatch,
):
    stub = StubShell()
    tool = _make_tool(monkeypatch, [stub], init_command="conda activate testbed")

    await tool.start()
    assert stub.commands == ["conda activate testbed"]

    result = await tool.run({"command": "python reproduce.py"})
    assert result.status == "ok"
    assert stub.commands == ["conda activate testbed", "python reproduce.py"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_init_command_runs_on_lazy_shell_creation(monkeypatch: pytest.MonkeyPatch):
    # run() without start(): the init command must still precede the agent's.
    stub = StubShell()
    tool = _make_tool(monkeypatch, [stub], init_command="conda activate testbed")

    await tool.run({"command": "echo hi"})
    assert stub.commands == ["conda activate testbed", "echo hi"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_no_init_command_by_default(monkeypatch: pytest.MonkeyPatch):
    stub = StubShell()
    tool = _make_tool(monkeypatch, [stub])

    await tool.start()
    assert stub.commands == []


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_init_command_failure_is_non_fatal(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    stub = StubShell(first_exit_code=1)
    tool = _make_tool(monkeypatch, [stub], init_command="false")

    with caplog.at_level(logging.WARNING, logger="uni_agent.tools.shell"):
        await tool.start()  # must not raise

    assert "init_command exited 1" in caplog.text
    assert "init exploded" in caplog.text

    # The shell still works afterwards.
    result = await tool.run({"command": "echo hi"})
    assert result.status == "ok"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_init_command_runs_once_per_session(monkeypatch: pytest.MonkeyPatch):
    stub = StubShell()
    tool = _make_tool(monkeypatch, [stub], init_command="conda activate testbed")

    await tool.start()
    await tool.start()  # shell cached: no re-run
    assert stub.commands == ["conda activate testbed"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_init_command_reruns_on_a_recreated_session(monkeypatch: pytest.MonkeyPatch):
    first, second = StubShell(), StubShell()
    tool = _make_tool(monkeypatch, [first, second], init_command="conda activate testbed")

    await tool.start()
    await tool.close()
    assert first.closed

    await tool.start()  # a fresh session starts in the image's env again
    assert second.commands == ["conda activate testbed"]
