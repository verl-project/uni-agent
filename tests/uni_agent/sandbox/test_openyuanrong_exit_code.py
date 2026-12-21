"""OpenYuanRong command results with an absent exit_code must not crash."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from uni_agent.sandbox.openyuanrong import OpenyuanrongSandbox


class _Commands:
    def __init__(self, result) -> None:
        self.result = result

    def run(self, command: str, **kwargs):
        return self.result


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    "status,expected_exit_code",
    [
        ("SUCCEEDED", 0),
        ("CommandStatus.SUCCEEDED", 0),
        ("FAILED", -1),
        ("", -1),
    ],
)
def test_exec_tolerates_missing_exit_code(status, expected_exit_code):
    result = SimpleNamespace(exit_code=None, status=status, stdout="ok", stderr="")
    sandbox = OpenyuanrongSandbox(image="example:latest")
    sandbox._sandbox = SimpleNamespace(commands=_Commands(result))

    exec_result = asyncio.run(sandbox._exec(["true"]))

    assert exec_result.exit_code == expected_exit_code
    assert exec_result.stdout == "ok"


@pytest.mark.cpu
@pytest.mark.level0
def test_exec_prefers_explicit_exit_code():
    result = SimpleNamespace(exit_code="7", status="FAILED", stdout="", stderr="boom")
    sandbox = OpenyuanrongSandbox(image="example:latest")
    sandbox._sandbox = SimpleNamespace(commands=_Commands(result))

    exec_result = asyncio.run(sandbox._exec(["false"]))

    assert exec_result.exit_code == 7
    assert exec_result.stderr == "boom"
