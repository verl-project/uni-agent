"""Exercise the recipe through the registry, config resolver and real local subprocesses."""

import os
import sys
from pathlib import Path

import pytest

from uni_agent.tasks import TaskConfigResolver, get_task
from uni_agent.tasks.cline.preprocess import convert
from uni_agent.tasks.cline.reward import Check

RECIPE = Path(__file__).resolve().parents[3] / "examples/blackbox_recipes/cline_gui/task_config.yaml"

# A tiny deterministic stand-in for the separate GUI image. All three stages use
# real sandbox exec/file APIs; no browser, policy server or private SDK is needed.
DRIVER = """
import json, os, sys
from pathlib import Path
stage, root, input_file = sys.argv[1:]
request = json.loads(Path(input_file).read_text())
marker = Path(root) / "source.txt"
if stage == "prepare":
    assert request["base_commit"] == "rev" and "patch" not in request
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("original")
    result = {}
elif stage in ("gui", "interrupted"):
    assert marker.read_text() == "original"
    assert request == {"messages": [{"role": "user", "content": "fix"}]}
    assert os.environ["OPENAI_BASE_URL"].endswith("/sessions/abc/v1")
    finished = stage == "gui"
    marker.write_text("edited" if finished else "incomplete")
    result = {"finished": finished, "session_id": "plugin-id", "end_reason": "finish" if finished else "interrupted"}
else:
    assert marker.read_text() == "edited" and request["FAIL_TO_PASS"] == ["target"]
    result = {"partial": {"status": "pass"}, "full": {"status": "fail"}}
print(json.dumps(result))
"""


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("gui_stage", ["gui", "interrupted"])
async def test_episode(tmp_path, gui_stage):
    row = convert(
        {
            "instance_id": "sample",
            "repo": "repo",
            "base_commit": "rev",
            "dataset": "sample",
            "messages": [{"role": "user", "content": "fix"}],
            "extra_info": {"env": "py", "FAIL_TO_PASS": ["target"], "PASS_TO_PASS": [], "patch": "gold"},
        }
    )
    sample = row["extra_info"]["tools_kwargs"]["task"]
    assert "patch" not in sample["metadata"]
    cfg = TaskConfigResolver.from_file(str(RECIPE)).resolve(
        {**sample, "prompt": row["prompt"]}, runtime_model={"base_url": "http://gateway/sessions/abc/v1"}
    )
    image = os.environ.get("CLINE_TEST_DOCKER_IMAGE")
    cfg["sandbox"] = {"provider": "docker", "image": image} if image else {"provider": "local"}
    root = "/tmp/testbed" if image else str(tmp_path / "testbed")
    python = "python3" if image else sys.executable
    cfg["workdir"] = root
    cfg["prepare_argv"] = [python, "-c", DRIVER, "prepare", root]
    cfg["agent"]["gui_argv"] = [python, "-c", DRIVER, gui_stage, root]
    cfg["eval_argv"] = [python, "-c", DRIVER, "evaluate", root]
    result = await get_task(cfg).run()
    if gui_stage == "gui":
        assert result.finished is True and result.reward == 0.5
    else:
        assert result.finished is False and result.reward is None
        assert "ci_result" not in result.extra_info
    assert result.extra_info["agent"]["plugin_session_id"] == "plugin-id"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(("status", "score"), [("timeout", -0.7), ("error", -0.7), ("skipped", 0), ("unresolved", 0)])
def test_ci_status(status, score):
    assert Check(status=status).score(1.0) == score
