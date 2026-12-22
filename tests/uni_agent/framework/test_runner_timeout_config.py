import math

import pytest

from uni_agent.framework.framework import _RunnerConfig


@pytest.mark.cpu
@pytest.mark.level0
def test_runner_config_parses_global_timeouts():
    config = _RunnerConfig.from_config(
        "runner",
        {
            "runner_fqn": "runner",
            "dispatch_mode": "ray_task",
            "max_concurrent_sessions": 1,
            "session_timeout_seconds": 3600,
            "agent_request_idle_timeout_seconds": 720,
        },
    )
    assert config.session_timeout_seconds == 3600.0
    assert config.agent_request_idle_timeout_seconds == 720.0

    default = _RunnerConfig(
        runner_fqn="runner",
        runner_kwargs={},
        dispatch_mode="ray_task",
        max_concurrent_sessions=1,
    )
    assert default.session_timeout_seconds is None
    assert default.agent_request_idle_timeout_seconds is None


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
    with pytest.raises(ValueError, match="session_timeout_seconds must be positive"):
        _RunnerConfig(
            runner_fqn="runner",
            runner_kwargs={},
            dispatch_mode="ray_task",
            max_concurrent_sessions=1,
            session_timeout_seconds=math.nan,
        )

    for bad in (-1, math.nan, math.inf):
        with pytest.raises(ValueError, match="session_timeout_seconds must be positive"):
            _RunnerConfig(
                runner_fqn="runner",
                runner_kwargs={},
                dispatch_mode="ray_task",
                max_concurrent_sessions=1,
                session_timeout_seconds=bad,
            )
        with pytest.raises(ValueError, match="agent_runners.runner: session_timeout_seconds must be positive"):
            _RunnerConfig.from_config(
                "runner",
                {
                    "runner_fqn": "runner",
                    "dispatch_mode": "ray_task",
                    "session_timeout_seconds": bad,
                },
            )
        with pytest.raises(ValueError, match="agent_request_idle_timeout_seconds must be positive"):
            _RunnerConfig(
                runner_fqn="runner",
                runner_kwargs={},
                dispatch_mode="ray_task",
                max_concurrent_sessions=1,
                agent_request_idle_timeout_seconds=bad,
            )
        with pytest.raises(ValueError, match="agent_runners.runner: agent_request_idle_timeout_seconds must be positive"):
            _RunnerConfig.from_config(
                "runner",
                {
                    "runner_fqn": "runner",
                    "dispatch_mode": "ray_task",
                    "agent_request_idle_timeout_seconds": bad,
                },
            )
