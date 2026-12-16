import pytest

from uni_agent.framework.framework import _RunnerConfig, _session_timeout_for_sample


@pytest.mark.cpu
@pytest.mark.level0
def test_runner_config_parses_request_idle_and_dataset_timeouts():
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


@pytest.mark.cpu
@pytest.mark.level0
def test_dataset_timeout_overrides_global_session_timeout():
    config = _RunnerConfig(
        runner_fqn="runner",
        runner_kwargs={},
        dispatch_mode="ray_task",
        max_concurrent_sessions=1,
        session_timeout_seconds=3600,
        trajectory_timeout_by_dataset={"swebench": 3600, "swebench-pro": 5400},
    )

    assert _session_timeout_for_sample(config, {"extra_info": {"dataset_type": "swebench"}}) == 3600
    assert _session_timeout_for_sample(config, {"extra_info": {"dataset_type": "swebench-pro"}}) == 5400
    assert _session_timeout_for_sample(config, {"extra_info": {"dataset_type": "deepswe"}}) == 3600
    assert _session_timeout_for_sample(config, {}) == 3600


@pytest.mark.cpu
@pytest.mark.level0
def test_dataset_timeout_reads_tools_kwargs_dataset_type_and_respects_disabled():
    config = _RunnerConfig(
        runner_fqn="runner",
        runner_kwargs={},
        dispatch_mode="ray_task",
        max_concurrent_sessions=1,
        session_timeout_seconds=3600,
        trajectory_timeout_by_dataset={"swebench": 5400, "disabled": None},
    )

    assert _session_timeout_for_sample(config, {"tools_kwargs": {"dataset_type": "swebench"}}) == 5400
    assert _session_timeout_for_sample(config, {"tools_kwargs": {"dataset_type": "disabled"}}) is None
    assert _session_timeout_for_sample(config, {"extra_info": {"dataset_type": "disabled"}}) is None


@pytest.mark.cpu
@pytest.mark.level0
def test_runner_config_without_dataset_timeouts_keeps_global_timeout():
    config = _RunnerConfig(
        runner_fqn="runner",
        runner_kwargs={},
        dispatch_mode="ray_task",
        max_concurrent_sessions=1,
        session_timeout_seconds=1800,
    )

    assert _session_timeout_for_sample(config, {"extra_info": {"dataset_type": "swebench"}}) == 1800


@pytest.mark.cpu
@pytest.mark.level0
def test_runner_config_rejects_non_positive_timeouts():
    with pytest.raises(ValueError, match="agent_request_idle_timeout_seconds must be positive"):
        _RunnerConfig(
            runner_fqn="runner",
            runner_kwargs={},
            dispatch_mode="ray_task",
            max_concurrent_sessions=1,
            agent_request_idle_timeout_seconds=0,
        )

    with pytest.raises(ValueError, match="trajectory_timeout_by_dataset"):
        _RunnerConfig(
            runner_fqn="runner",
            runner_kwargs={},
            dispatch_mode="ray_task",
            max_concurrent_sessions=1,
            trajectory_timeout_by_dataset={"swebench": -1},
        )
