import asyncio
import time

import pytest

from uni_agent.framework.framework import AgentRequestTimeout, GatewayAgentFramework


class _StateManager:
    def __init__(self, state: dict[str, object]):
        self.state = state
        self.calls = 0

    async def get_session_state(self, session_id: str) -> dict[str, object]:
        self.calls += 1
        return dict(self.state)


class _BlockedStateManager(_StateManager):
    async def get_session_state(self, session_id: str) -> dict[str, object]:
        self.calls += 1
        await asyncio.Event().wait()


class _NoSessionStateManager:
    supports_session_state = False

    def __init__(self):
        self.calls = 0

    async def get_session_state(self, session_id: str) -> dict[str, object]:
        self.calls += 1
        raise AssertionError("idle watchdog must not poll a manager without live session state")


def _framework(state: dict[str, object]) -> GatewayAgentFramework:
    framework = object.__new__(GatewayAgentFramework)
    framework.gateway_manager = _StateManager(state)
    framework._RUNNER_ACTIVITY_POLL_SECONDS = 0.001
    return framework


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_request_idle_watchdog_raises_distinct_timeout():
    framework = _framework(
        {
            "in_flight_requests": 0,
            "awaiting_external_followup": True,
            "awaiting_external_followup_seconds": 12.0,
            "pending_tool_call_ids": ["call-1"],
        }
    )
    runner = asyncio.get_running_loop().create_future()

    with pytest.raises(AgentRequestTimeout) as exc_info:
        await framework._wait_for_runner_task(
            runner,
            session_id="session-1",
            session_timeout_seconds=1.0,
            request_idle_timeout_seconds=10.0,
        )

    timeout = exc_info.value
    assert isinstance(timeout, asyncio.TimeoutError)
    assert timeout.idle_seconds == 12.0 and timeout.pending_tool_call_ids == ["call-1"]
    assert "call-1" in str(timeout) and not runner.cancelled()
    runner.cancel()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_in_flight_and_agent_finished_suppress_idle_timeout():
    base = {"awaiting_external_followup": True, "pending_tool_call_ids": ["call-1"]}
    for state in (
        {**base, "in_flight_requests": 1, "awaiting_external_followup_seconds": 60.0},
        {**base, "in_flight_requests": 0, "awaiting_external_followup_seconds": 3600.0, "agent_finished": True},
    ):
        framework = _framework(state)
        runner = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_later(0.02, runner.set_result, "done")
        assert (
            await framework._wait_for_runner_task(
                runner,
                session_id="session-1",
                session_timeout_seconds=1.0,
                request_idle_timeout_seconds=0.005,
            )
            == "done"
        )
        assert framework.gateway_manager.calls > 0


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_wall_timeout_bounds_missing_linear_state_and_hung_state_rpc():
    framework = _framework({})
    runner = asyncio.get_running_loop().create_future()
    with pytest.raises(asyncio.TimeoutError, match="wall timeout"):
        await framework._wait_for_runner_task(
            runner,
            session_id="session-1",
            session_timeout_seconds=0.01,
            request_idle_timeout_seconds=0.005,
        )
    assert not runner.cancelled() and framework.gateway_manager.calls == 1
    runner.cancel()

    hung = object.__new__(GatewayAgentFramework)
    hung.gateway_manager = _BlockedStateManager({})
    hung._RUNNER_ACTIVITY_POLL_SECONDS = 0.001
    runner = asyncio.get_running_loop().create_future()
    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError, match="wall timeout"):
        await asyncio.wait_for(
            hung._wait_for_runner_task(
                runner,
                session_id="session-1",
                session_timeout_seconds=0.02,
                request_idle_timeout_seconds=10.0,
            ),
            timeout=1.0,
        )
    assert time.monotonic() - started < 0.5 and hung.gateway_manager.calls >= 1
    runner.cancel()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_idle_watchdog_skips_managers_without_live_state_support():
    for manager in (object(), _NoSessionStateManager()):
        framework = object.__new__(GatewayAgentFramework)
        framework.gateway_manager = manager
        framework._RUNNER_ACTIVITY_POLL_SECONDS = 0.001
        runner = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_later(0.02, runner.set_result, "task-result")
        result = await framework._wait_for_runner_task(
            runner,
            session_id="session-1",
            session_timeout_seconds=1.0,
            request_idle_timeout_seconds=0.005,
        )
        assert result == "task-result"
        if isinstance(manager, _NoSessionStateManager):
            assert manager.calls == 0


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_abort_failure_does_not_replace_original_failure():
    class _FailingAbortManager:
        async def abort_session(self, session_id: str) -> None:
            raise RuntimeError("gateway actor unavailable")

    framework = object.__new__(GatewayAgentFramework)
    framework.gateway_manager = _FailingAbortManager()
    # Cleanup is best-effort; the caller's `raise` keeps the original timeout/error.
    await framework._abort_session_best_effort("session-1")
