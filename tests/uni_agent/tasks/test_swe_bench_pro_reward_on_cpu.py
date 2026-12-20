import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from uni_agent.sandbox.base import ExecResult
from uni_agent.tasks.swe_bench_pro.reward import compute_reward


@pytest.fixture
def metadata():
    return {
        "instance_id": "sample",
        "selected_test_files_to_run": ["test_example.py"],
        "test_patch": "",
        "run_script": "",
        "parser": "",
        "fail_to_pass": ["test_fix"],
        "pass_to_pass": [],
    }


def _sandbox(exit_code, read_file):
    return SimpleNamespace(
        write_file=AsyncMock(),
        exec_shell=AsyncMock(return_value=ExecResult(exit_code=exit_code, stdout="", stderr="")),
        read_file=read_file,
    )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_successful_parser_output_read_failure_propagates(metadata):
    error = TimeoutError("result transfer timed out")
    sandbox = _sandbox(0, AsyncMock(side_effect=error))

    with pytest.raises(TimeoutError) as exc:
        await compute_reward(metadata, sandbox)

    assert exc.value is error
    sandbox.read_file.assert_awaited_once()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code,status,resolved", [(0, "PASSED", True), (0, "FAILED", False), (1, "PASSED", True)])
async def test_readable_test_result_is_graded(metadata, exit_code, status, resolved):
    output = json.dumps({"tests": [{"name": "test_fix", "status": status}]}).encode()
    result = await compute_reward(metadata, _sandbox(exit_code, AsyncMock(return_value=output)))

    assert result["eval_completed"] is True
    assert result["resolved"] is resolved


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code,output", [(1, FileNotFoundError("no output")), (0, b"invalid")])
async def test_failed_evaluation_keeps_diagnostics(metadata, exit_code, output):
    sandbox = _sandbox(exit_code, AsyncMock(side_effect=[output, b"parser error", b""]))

    result = await compute_reward(metadata, sandbox)

    assert result["eval_completed"] is False
    assert result["resolved"] is False
    assert result["eval_report"]["error"] == "parser error"
