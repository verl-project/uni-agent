"""Cline adapter contract across the real config resolver and LocalSandbox."""

from pathlib import Path

import pytest

from uni_agent.sandbox import SandboxConfig, build_sandbox
from uni_agent.tasks import TaskConfigResolver, get_task

RECIPE = Path(__file__).resolve().parents[3] / "examples/blackbox_recipes/cline_swe_task/task_config_cline.yaml"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(("driver_exit", "finished"), [(0, True), (124, False), (1, None)])
async def test_cline_recipe(tmp_path, driver_exit, finished):
    driver = tmp_path / "run-gui"
    driver.write_text(
        "#!/bin/sh\nset -eu\n"
        'test "$(cat "$1")" = "fix this repository"\n'
        'test "$OPENAI_BASE_URL" = "http://gateway/sessions/one/v1"\n'
        'test "$OPENAI_MODEL" = "policy"\n'
        'printf "%s" "$1" >prompt-location\n'
        'echo \'{"task_id":"current-task"}\'\n'
        f"exit {driver_exit}\n"
    )
    driver.chmod(0o755)
    config = TaskConfigResolver.from_file(str(RECIPE)).resolve(
        {"name": "swe_rebench", "sandbox": {"image": "sample-image"}, "agent": {"gui_driver": str(driver)}},
        runtime_model={"base_url": "http://gateway/sessions/one/v1", "model_name": "policy"},
    )
    assert config["sandbox"]["provider"] == "docker"
    assert config["sandbox"]["image"] == "sample-image"
    assert config["sandbox"]["image_mounts"][0]["mount_path"] == "/opt/cline"
    async with build_sandbox(SandboxConfig(provider="local")) as sandbox:
        agent = get_task(config).build_agent()
        run = agent.run(
            sandbox=sandbox, messages=[{"role": "user", "content": "fix this repository"}], workdir=str(tmp_path)
        )
        if finished is None:
            with pytest.raises(RuntimeError, match="driver exited 1"):
                await run
        else:
            result = await run
            assert result.finished is finished
            if finished:
                assert result.info["cline_task_id"] == "current-task"
    assert not Path((tmp_path / "prompt-location").read_text()).exists()
