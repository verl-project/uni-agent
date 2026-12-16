import math

import pytest

from uni_agent.framework.framework import _RunnerConfig, _session_timeout_for_sample


@pytest.mark.cpu
@pytest.mark.level0
def test_runner_config_and_dataset_timeout_resolution():
    config = _RunnerConfig.from_config(
        "runner",
        {
            "runner_fqn": "runner",
            "dispatch_mode": "ray_task",
            "max_concurrent_sessions": 1,
            "session_timeout_seconds": 3600,
            "agent_request_idle_timeout_seconds": 720,
            "trajectory_timeout_by_dataset": {
                "swebench": 3600,
                "swebench-pro": 5400,
                "disabled": 0,
                "null-disabled": None,
            },
        },
    )
    assert config.session_timeout_seconds == 3600.0
    assert config.agent_request_idle_timeout_seconds == 720.0
    assert config.trajectory_timeout_by_dataset == {
        "swebench": 3600.0,
        "swebench-pro": 5400.0,
        "disabled": None,
        "null-disabled": None,
    }
    assert _session_timeout_for_sample(config, {"extra_info": {"dataset_type": "swebench-pro"}}) == 5400
    assert _session_timeout_for_sample(config, {"extra_info": {"dataset_type": "deepswe"}}) == 3600
    assert _session_timeout_for_sample(config, {"tools_kwargs": {"dataset_type": "swebench"}}) == 3600
    assert _session_timeout_for_sample(config, {"tools_kwargs": {"dataset_type": "disabled"}}) is None
    assert _session_timeout_for_sample(config, {"extra_info": {"dataset_type": "disabled"}}) is None
    assert _session_timeout_for_sample(config, {}) == 3600

    default = _RunnerConfig(
        runner_fqn="runner",
        runner_kwargs={},
        dispatch_mode="ray_task",
        max_concurrent_sessions=1,
        session_timeout_seconds=1800,
    )
    assert _session_timeout_for_sample(default, {"extra_info": {"dataset_type": "swebench"}}) == 1800


@pytest.mark.cpu
@pytest.mark.level0
def test_runner_config_rejects_invalid_timeouts_including_from_config():
    with pytest.raises(ValueError, match="agent_request_idle_timeout_seconds must be positive"):
        _RunnerConfig(
            runner_fqn="runner",
            runner_kwargs={},
            dispatch_mode="ray_task",
            max_concurrent_sessions=1,
            agent_request_idle_timeout_seconds=0,
        )
    for bad in (-1, math.nan, math.inf):
        with pytest.raises(ValueError, match="trajectory_timeout_by_dataset"):
            _RunnerConfig(
                runner_fqn="runner",
                runner_kwargs={},
                dispatch_mode="ray_task",
                max_concurrent_sessions=1,
                trajectory_timeout_by_dataset={"swebench": bad},
            )
        with pytest.raises(ValueError, match="agent_runners.runner: .*trajectory_timeout_by_dataset"):
            _RunnerConfig.from_config(
                "runner",
                {
                    "runner_fqn": "runner",
                    "dispatch_mode": "ray_task",
                    "trajectory_timeout_by_dataset": {"swebench": bad},
                },
            )
    with pytest.raises(ValueError, match="session_timeout_seconds must be positive"):
        _RunnerConfig(
            runner_fqn="runner",
            runner_kwargs={},
            dispatch_mode="ray_task",
            max_concurrent_sessions=1,
            session_timeout_seconds=math.nan,
        )
