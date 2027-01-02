"""Cline recipe launch and verifier-to-reward contracts."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from examples.cline_swe_task.custom_reward import compute_score

pytestmark = [pytest.mark.cpu, pytest.mark.level0]
ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("fix", "regression", "expected"),
    [
        ("success", "success", 1.5),
        ("success", "failure", 0.5),
        ("failure", "success", -0.5),
        ("failure", "failure", -1.0),
        ("success", None, 1.0),
        (None, "success", 0.5),
        (None, None, 0.0),
    ],
)
def test_cline_group_scores(fix, regression, expected):
    def group(status):
        return {"success": ["test_a"] if status else [], "failure": ["test_b"] if status == "failure" else []}

    tests = {"FAIL_TO_PASS": group(fix), "PASS_TO_PASS": group(regression)}
    report = {"found_eval_status": True, "test_status": tests}
    runner = {"metrics": {"acc": 0.0}, "reward_context": {"eval_report": report}}
    result = compute_score(data_source="nebius/SWE-rebench", extra_info={"runner_reward_info": runner})
    assert result == {"score": expected, "acc": 0.0}


def test_cline_unparseable_output():
    report = {"found_eval_status": False, "test_status": None}
    runner = {"metrics": {"acc": 0.0}, "reward_context": {"eval_report": report}}
    result = compute_score(data_source="nebius/SWE-rebench", extra_info={"runner_reward_info": runner})
    assert result == {"score": -1.0, "acc": 0.0}


@pytest.mark.skip(
    reason="examples/cline_swe_task/run_train.sh targets verl <= release/v0.10.0 (uses removed num_warmup_batches)"
)
@pytest.mark.asyncio
async def test_cline_launcher_reward_route(tmp_path):
    from omegaconf import OmegaConf

    from tests.uni_agent.support import FakeTokenizer
    from uni_agent.framework.framework import _trajectory_to_reward_dataproto
    from uni_agent.gateway.session import Trajectory
    from uni_agent.tasks import TaskResult
    from uni_agent.tasks.swe_rebench.reward import END_TEST_OUTPUT, START_TEST_OUTPUT, _get_eval_report
    from verl.trainer.ppo.reward import load_reward_manager
    from verl.trainer.utils.config import validate_config

    # Compose the launcher's real Hydra configuration without starting Ray or loading a model.
    launch = subprocess.run(
        ["bash", str(ROOT / "examples/cline_swe_task/run_train.sh"), "--cfg", "job"],
        env=dict(
            os.environ,
            RAY_SUBMIT_MODE="local",
            PYTHON=sys.executable,
            MODEL_PATH=str(tmp_path / "model"),
            MAX_CONCURRENT_SESSIONS="3",
        ),
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    config = OmegaConf.create(launch.stdout)
    runner = config.actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task
    assert runner.max_concurrent_sessions == 3
    assert (ROOT / runner.runner_kwargs.task_config_path).is_file()
    assert config.trainer.v1.trainer_mode == "separate_async"
    validate_config(config, use_reference_policy=False, use_critic=False)
    manager = load_reward_manager(config, FakeTokenizer())
    metadata = {
        "instance_id": "example__repo-1",
        "repo": "example/repo",
        "log_parser": "parse_log_pytest",
        "FAIL_TO_PASS": ["test_fix"],
        "PASS_TO_PASS": ["test_existing"],
    }
    output = f"{START_TEST_OUTPUT}\nPASSED test_fix\nPASSED test_existing\n{END_TEST_OUTPUT}"
    report = _get_eval_report(metadata, output)
    assert report["resolved"]
    trajectory = Trajectory(prompt_ids=[1], response_ids=[2], response_mask=[1])
    for source, binary, expected in [
        ("nebius/SWE-rebench", 1.0, 1.5),
        ("princeton-nlp/SWE-bench_Verified", 1.0, 1.0),
        ("princeton-nlp/SWE-bench_Verified", 0.0, 0.0),
    ]:
        task = TaskResult(reward=binary, accuracy=binary, extra_info={"eval_report": report})
        data = _trajectory_to_reward_dataproto(trajectory, {"data_source": source}, task)
        result = await manager.run_single(data)
        assert result["reward_score"] == expected
        assert result["reward_extra_info"]["acc"] == binary


def test_cline_ray_job_arguments(tmp_path):
    # Capture the submitted command only. The cluster must never be contacted by CPU tests.
    ray = tmp_path / "ray"
    ray.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    ray.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "examples/cline_swe_task/run_train.sh"), "--cfg", "job"],
        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", RAY_SUBMIT_MODE="job"),
        check=True,
        capture_output=True,
        text=True,
    )
    args = result.stdout.splitlines()
    assert args[:2] == ["job", "submit"]
    remote = args[args.index("--") + 1 :]
    assert remote[:4] == ["env", "RAY_OVERRIDE_JOB_RUNTIME_ENV=1", "uv", "run"]
    assert "--locked" in remote
    assert "reward.custom_reward_function.path=pkg://examples.cline_swe_task.custom_reward" in remote
    assert remote[-2:] == ["--cfg", "job"]
