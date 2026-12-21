"""CPU tests for SWE-Marathon task config, preprocessing, and reward."""

from __future__ import annotations

import asyncio
import base64
from unittest.mock import AsyncMock

import pytest

from uni_agent.sandbox.base import ExecResult
from uni_agent.tasks import TaskConfigResolver
from uni_agent.tasks.swe_marathon.preprocess import build_row
from uni_agent.tasks.swe_marathon.reward import compute_reward
from uni_agent.tasks.swe_marathon.task import SWEMarathonTaskConfig


@pytest.mark.cpu
@pytest.mark.level0
def test_swe_marathon_recipe_builds_config():
    resolved = TaskConfigResolver.from_file(
        "examples/claude_code_swe_task/task_config_swe_marathon_openyuanrong.yaml"
    ).resolve(
        {
            "name": "swe_marathon",
            "sandbox": {"image": "openyuanrong/swe-marathon/test:latest"},
            "metadata": {
                "instruction": "Fix the bug.",
                "workdir": "/app",
            },
        }
    )

    config = SWEMarathonTaskConfig(**resolved)

    assert config.sandbox.provider == "openyuanrong"
    assert config.sandbox.image_mounts[0].mount_path == "/opt/claude-code"
    assert config.sandbox.executable_paths["claude"] == "/opt/claude-code/bin/claude"
    assert config.agent.name == "claude_code"
    assert config.prompt[0]["role"] == "user"
    assert "The project for this task is located at /app." in config.prompt[0]["content"]


@pytest.mark.cpu
@pytest.mark.level0
def test_preprocess_build_row_records_verifier_and_task_config(tmp_path):
    task_dir = tmp_path / "tasks" / "marathon-1"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    task = {
        "task_id": "marathon-1",
        "task_dir": "tasks/marathon-1",
        "instruction": "Implement the function.",
        "verifier_timeout_sec": 900,
    }

    row = build_row(task, tmp_path, "registry/swe-marathon")

    metadata = row["extra_info"]["tools_kwargs"]["task"]["metadata"]
    assert row["data_source"] == "swe_marathon"
    assert row["prompt"][1]["content"] == "Implement the function."
    assert row["extra_info"]["tools_kwargs"]["task"]["sandbox"]["image"] == (
        "registry/swe-marathon/marathon-1:latest"
    )
    assert metadata["verifier_timeout_sec"] == 900
    assert base64.b64decode(metadata["test_script_b64"]).decode() == "#!/bin/bash\nexit 0\n"


def _reward_env(verifier_exit_code: int | None, reward_text: str):
    async def fake_exec_shell(command: str, **kwargs):
        if command.startswith("cat /logs/verifier/reward.txt"):
            return ExecResult(exit_code=0, stdout=reward_text, stderr="")
        if command.startswith("cat /logs/verifier/metrics.json"):
            return ExecResult(exit_code=0, stdout='{"passed": 3}', stderr="")
        if "bash /opt/verifier/test.sh" in command:
            return ExecResult(exit_code=verifier_exit_code, stdout="", stderr="")
        return ExecResult(exit_code=0, stdout="", stderr="")

    return AsyncMock(write_file=AsyncMock(), exec_shell=AsyncMock(side_effect=fake_exec_shell))


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    "verifier_exit_code,reward_text,resolved,expected_exit_code",
    [
        pytest.param(0, "1\n", True, 0, id="success"),
        pytest.param(0, "0\n", False, 0, id="unresolved"),
        pytest.param(1, "1\n", False, 1, id="verifier-failed"),
        pytest.param(None, "1\n", False, -1, id="missing-exit-code"),
    ],
)
def test_compute_reward_reads_verifier_outputs(verifier_exit_code, reward_text, resolved, expected_exit_code):
    script = "#!/bin/bash\nexit 0\n"
    metadata = {
        "task_id": "marathon-1",
        "workdir": "/app",
        "verifier_path": "/opt/verifier/test.sh",
        "reward_file": "/logs/verifier/reward.txt",
        "metrics_file": "/logs/verifier/metrics.json",
        "test_script_b64": base64.b64encode(script.encode()).decode(),
    }
    env = _reward_env(verifier_exit_code, reward_text)

    result = asyncio.run(compute_reward(metadata, env, eval_timeout=900))

    assert result["resolved"] is resolved
    assert result["eval_completed"] is (verifier_exit_code == 0)
    assert result["verifier_exit_code"] == expected_exit_code
    assert result["metrics"] == {"passed": 3}
    env.write_file.assert_awaited_once_with("/opt/verifier/test.sh", script)


@pytest.mark.cpu
@pytest.mark.level0
def test_compute_reward_rejects_invalid_script_encoding():
    env = _reward_env(0, "1")
    invalid_utf8 = base64.b64encode(b"\xff\xfe").decode("ascii")

    result = asyncio.run(compute_reward({"task_id": "bad", "test_script_b64": invalid_utf8}, env))

    assert result["resolved"] is False
    assert result["eval_completed"] is False
    env.exec_shell.assert_not_awaited()
