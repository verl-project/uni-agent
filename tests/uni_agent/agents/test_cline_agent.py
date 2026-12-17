"""Cline adapter contract across the real config resolver and LocalSandbox."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from uni_agent.agents.cline import ClineAgent, ClineConfig
from uni_agent.sandbox import ExecResult, Sandbox, SandboxConfig, build_sandbox
from uni_agent.tasks import TaskConfigResolver, get_task

RECIPE = Path(__file__).resolve().parents[3] / "examples/blackbox_recipes/cline_swe_task/task_config_cline.yaml"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("task_name", ["swe_rebench", "swe_bench"])
@pytest.mark.parametrize(
    ("driver_exit", "reason"),
    [(0, None), (0, "command_exit_unknown"), (124, "timeout"), (1, "error"), (137, "error")],
)
async def test_cline_recipe(tmp_path, task_name, driver_exit, reason):
    outcome = {"task_id": "current-task"}
    if not driver_exit and reason:
        outcome["end_reason"] = reason
    driver = tmp_path / "run-gui"
    driver.write_text(
        "#!/bin/sh\nset -eu\n"
        'test "$(cat "$1")" = "fix this repository"\n'
        'test "$OPENAI_BASE_URL" = "http://gateway/sessions/one/v1"\n'
        'test "$OPENAI_MODEL" = "policy"\n'
        'printf "%s" "$1" >prompt-location\n'
        f"echo '{json.dumps(outcome)}'\n"
        f"exit {driver_exit}\n"
    )
    driver.chmod(0o755)
    config = TaskConfigResolver.from_file(str(RECIPE)).resolve(
        {"name": task_name, "sandbox": {"image": f"{task_name}-image"}, "agent": {"gui_driver": str(driver)}},
        runtime_model={"base_url": "http://gateway/sessions/one/v1", "model_name": "policy"},
    )
    assert config["name"] == task_name
    assert config["agent"]["name"] == "cline"
    assert config["sandbox"]["provider"] == "docker"
    assert config["sandbox"]["image"] == f"{task_name}-image"
    assert config["sandbox"]["image_mounts"][0]["mount_path"] == "/opt/cline"
    async with build_sandbox(SandboxConfig(provider="local")) as sandbox:
        agent = get_task(config).build_agent()
        run = agent.run(
            sandbox=sandbox, messages=[{"role": "user", "content": "fix this repository"}], workdir=str(tmp_path)
        )
        if reason == "error":
            with pytest.raises(RuntimeError, match=f"driver exited {driver_exit}:"):
                await run
        else:
            result = await run
            assert result.finished is (reason is None)
            assert result.info.get("end_reason") == reason
            if not driver_exit:
                assert result.info["cline_task_id"] == "current-task"
    assert not Path((tmp_path / "prompt-location").read_text()).exists()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "messages", "error"),
    [
        ({"base_url": None}, None, "model endpoint"),
        ({"model_name": None}, None, "model endpoint"),
        ({"api_key": ""}, None, "model endpoint"),
        ({}, [], "single SWE task"),
        ({}, [{"role": "user", "content": "fix"}] * 2, "single SWE task"),
        ({}, [{"role": "assistant", "content": "fix"}], "single SWE task"),
        ({}, [{"role": "user", "content": "  "}], "non-empty text"),
        ({}, [{"role": "user", "content": ""}], "non-empty text"),
        ({}, [{"role": "user", "content": []}], "non-empty text"),
    ],
)
async def test_invalid_input_before_sandbox(overrides, messages, error):
    model = {"base_url": "http://gateway/v1", "model_name": "policy", **overrides}
    agent = ClineAgent(ClineConfig.model_validate({"model": model}))
    sandbox = Mock(spec=Sandbox)
    if messages is None:
        messages = [{"role": "user", "content": "fix"}]
    with pytest.raises(ValueError, match=error):
        await agent.run(sandbox=sandbox, messages=messages)
    assert not sandbox.mock_calls


@pytest.mark.cpu
@pytest.mark.level0
def test_cline_gui_driver():
    suite = Path(__file__).with_name("cline_gui.test.cjs")
    subprocess.run(["node", "--test", str(suite)], check=True, timeout=30)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_cline_outer_sandbox_timeout():
    model = {"base_url": "http://gateway/v1", "model_name": "policy"}
    agent = ClineAgent(ClineConfig.model_validate({"model": model}))
    async with build_sandbox(SandboxConfig(provider="local")) as sandbox:
        # Let Sandbox.exec convert the backend exception into its timeout result.
        with (
            patch.object(sandbox, "write_file") as write,
            patch.object(
                sandbox, "_exec", side_effect=[TimeoutError(), ExecResult(exit_code=0, stdout="", stderr="")]
            ) as execute,
        ):
            result = await agent.run(sandbox=sandbox, messages=[{"role": "user", "content": "fix"}])
        assert result.finished is False
        assert result.info == {"end_reason": "timeout"}
        assert execute.await_args.args[0] == ["rm", "-f", write.await_args.args[0]]
