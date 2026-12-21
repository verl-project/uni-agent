import asyncio
import logging
import time
import types

import pytest

from tests.uni_agent.framework.support import _FakeGatewayManager, _build_framework_with_agent_runners
from uni_agent.framework import framework as framework_module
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


class _SignalingHungStateManager(_StateManager):
    def __init__(self):
        super().__init__({})
        self.started = asyncio.Event()
        self.cancelled = False

    async def get_session_state(self, session_id: str) -> dict[str, object]:
        self.calls += 1
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class _RaisingStateManager(_StateManager):
    async def get_session_state(self, session_id: str) -> dict[str, object]:
        self.calls += 1
        raise RuntimeError("state RPC unavailable")


class _StaleReplyStateManager(_StateManager):
    """State RPC that ignores cancellation once and later returns a stale snapshot."""

    async def get_session_state(self, session_id: str) -> dict[str, object]:
        self.calls += 1
        try:
            await asyncio.sleep(0.18)
        except asyncio.CancelledError:
            await asyncio.sleep(0.13)
        return {"in_flight_requests": 0, "awaiting_external_followup": False}


class _NoSessionStateManager:
    supports_session_state = False

    def __init__(self):
        self.calls = 0

    async def get_session_state(self, session_id: str) -> dict[str, object]:
        self.calls += 1
        raise AssertionError("idle watchdog must not poll a manager without live session state")


def _framework(state: dict[str, object], *, poll_seconds: float = 0.001) -> GatewayAgentFramework:
    framework = object.__new__(GatewayAgentFramework)
    framework.gateway_manager = _StateManager(state)
    framework._RUNNER_ACTIVITY_POLL_SECONDS = poll_seconds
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
    # Poll interval far larger than the wall budget: the wait must be clamped
    # by the wall deadline (~0.02s), not by the poll interval, and the deadline
    # check may skip the state RPC entirely.
    framework = _framework({}, poll_seconds=1.0)
    runner = asyncio.get_running_loop().create_future()
    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError, match="wall timeout"):
        await asyncio.wait_for(
            framework._wait_for_runner_task(
                runner,
                session_id="session-1",
                session_timeout_seconds=0.02,
                request_idle_timeout_seconds=10.0,
            ),
            timeout=0.5,
        )
    elapsed = time.monotonic() - started
    assert elapsed < 0.25, f"wall budget should win over the {framework._RUNNER_ACTIVITY_POLL_SECONDS}s poll interval"
    # The deadline check is allowed to skip the state RPC altogether.
    assert framework.gateway_manager.calls <= 1
    assert not runner.cancelled()
    runner.cancel()

    # With a poll interval below the wall budget, the missing-state snapshot
    # disables idle polling and the configured wall timeout still fires.
    framework = _framework({}, poll_seconds=0.005)
    runner = asyncio.get_running_loop().create_future()
    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError, match="wall timeout"):
        await asyncio.wait_for(
            framework._wait_for_runner_task(
                runner,
                session_id="session-1",
                session_timeout_seconds=0.06,
                request_idle_timeout_seconds=0.02,
            ),
            timeout=0.5,
        )
    elapsed = time.monotonic() - started
    assert elapsed < 0.35
    assert framework.gateway_manager.calls >= 1
    assert not runner.cancelled()
    runner.cancel()

    # Hung state RPC: the RPC timeout is clamped to the remaining wall budget
    # (0.2s), not the 0.8s poll interval, so the wall timeout fires near 1.0s
    # rather than near 1.6s.
    hung = object.__new__(GatewayAgentFramework)
    hung.gateway_manager = _BlockedStateManager({})
    hung._RUNNER_ACTIVITY_POLL_SECONDS = 0.8
    runner = asyncio.get_running_loop().create_future()
    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError, match="wall timeout"):
        await asyncio.wait_for(
            hung._wait_for_runner_task(
                runner,
                session_id="session-1",
                session_timeout_seconds=1.0,
                request_idle_timeout_seconds=10.0,
            ),
            timeout=2.0,
        )
    elapsed = time.monotonic() - started
    assert 0.7 <= elapsed < 1.4, f"expected wall-budget timeout near 1.0s, got {elapsed:.3f}s"
    assert hung.gateway_manager.calls >= 1
    assert not runner.cancelled()
    runner.cancel()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_runner_finishing_before_wall_wins_over_hanging_state_rpc():
    framework = object.__new__(GatewayAgentFramework)
    manager = _SignalingHungStateManager()
    framework.gateway_manager = manager
    framework._RUNNER_ACTIVITY_POLL_SECONDS = 0.5
    runner = asyncio.get_running_loop().create_future()
    started = time.monotonic()
    wait_task = asyncio.create_task(
        framework._wait_for_runner_task(
            runner,
            session_id="session-1",
            session_timeout_seconds=5.0,
            request_idle_timeout_seconds=10.0,
        )
    )
    await asyncio.wait_for(manager.started.wait(), timeout=1.0)
    runner.set_result("task-result")
    result = await asyncio.wait_for(wait_task, timeout=2.0)
    elapsed = time.monotonic() - started

    assert result == "task-result"
    # A sequential poll would wait for the 0.5s state-RPC timeout and return at
    # ~1.0s; racing the runner against the poll accepts it at ~0.5s.
    assert elapsed < 0.9, f"runner completion was not raced against the state RPC ({elapsed:.3f}s)"
    assert manager.cancelled, "pending state RPC must be cancelled when the runner settles"
    assert manager.calls == 1
    assert not runner.cancelled()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_hung_state_rpc_does_not_delay_wall_timeout():
    framework = object.__new__(GatewayAgentFramework)
    manager = _BlockedStateManager({})
    framework.gateway_manager = manager
    framework._RUNNER_ACTIVITY_POLL_SECONDS = 0.8
    runner = asyncio.get_running_loop().create_future()
    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError, match="wall timeout"):
        await asyncio.wait_for(
            framework._wait_for_runner_task(
                runner,
                session_id="session-1",
                session_timeout_seconds=1.0,
                request_idle_timeout_seconds=10.0,
            ),
            timeout=2.0,
        )
    elapsed = time.monotonic() - started

    # Wall 1.0s, poll 0.8s: the RPC timeout must be clamped to the remaining
    # 0.2s wall budget. Unclamped, the poll alone would end near 1.6s.
    assert 0.7 <= elapsed < 1.4, f"expected wall-budget timeout near 1.0s, got {elapsed:.3f}s"
    assert manager.calls >= 1
    assert not runner.cancelled()
    runner.cancel()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_state_rpc_errors_still_respect_wall_and_runner_completion():
    framework = object.__new__(GatewayAgentFramework)
    framework.gateway_manager = _RaisingStateManager({})
    framework._RUNNER_ACTIVITY_POLL_SECONDS = 0.05
    runner = asyncio.get_running_loop().create_future()
    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError, match="wall timeout"):
        await asyncio.wait_for(
            framework._wait_for_runner_task(
                runner,
                session_id="session-1",
                session_timeout_seconds=0.25,
                request_idle_timeout_seconds=10.0,
            ),
            timeout=1.0,
        )
    elapsed = time.monotonic() - started
    assert 0.2 <= elapsed < 0.6, f"expected wall timeout near 0.25s, got {elapsed:.3f}s"
    assert framework.gateway_manager.calls >= 1
    assert not runner.cancelled()
    runner.cancel()

    # State-RPC errors must not prevent a runner that completes inside the
    # wall budget from being accepted.
    framework = object.__new__(GatewayAgentFramework)
    framework.gateway_manager = _RaisingStateManager({})
    framework._RUNNER_ACTIVITY_POLL_SECONDS = 0.02
    runner = asyncio.get_running_loop().create_future()
    asyncio.get_running_loop().call_later(0.12, runner.set_result, "done")
    started = time.monotonic()
    result = await asyncio.wait_for(
        framework._wait_for_runner_task(
            runner,
            session_id="session-1",
            session_timeout_seconds=2.0,
            request_idle_timeout_seconds=10.0,
        ),
        timeout=1.0,
    )
    elapsed = time.monotonic() - started
    assert result == "done"
    assert elapsed < 0.6
    assert framework.gateway_manager.calls >= 1


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_late_runner_completion_is_not_accepted_after_stale_state_reply():
    framework = object.__new__(GatewayAgentFramework)
    framework.gateway_manager = _StaleReplyStateManager({})
    framework._RUNNER_ACTIVITY_POLL_SECONDS = 0.05
    loop = asyncio.get_running_loop()
    runner = loop.create_future()
    # The runner lands at 0.20s, after the 0.15s wall budget; the stale state
    # reply is only delivered at ~0.23s.
    loop.call_later(0.2, runner.set_result, "late-result")
    started = time.monotonic()
    with pytest.raises(asyncio.TimeoutError, match="wall timeout"):
        await asyncio.wait_for(
            framework._wait_for_runner_task(
                runner,
                session_id="session-1",
                session_timeout_seconds=0.15,
                request_idle_timeout_seconds=10.0,
            ),
            timeout=1.0,
        )
    elapsed = time.monotonic() - started

    assert elapsed < 0.6
    assert framework.gateway_manager.calls == 1
    assert runner.done() and not runner.cancelled()
    assert runner.result() == "late-result"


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
async def test_abort_failure_does_not_replace_original_failure(caplog):
    class _FailingAbortManager:
        async def abort_session(self, session_id: str) -> None:
            raise RuntimeError("gateway actor unavailable")

    framework = object.__new__(GatewayAgentFramework)
    framework.gateway_manager = _FailingAbortManager()
    # Cleanup is best-effort; the caller's `raise` keeps the original timeout/error.
    with caplog.at_level(logging.WARNING):
        await framework._abort_session_best_effort("session-1")
    assert "Gateway abort failed after failure" in caplog.text
    assert "gateway actor unavailable" in caplog.text


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_abort_timeout_is_bounded_and_logged(monkeypatch, caplog):
    class _HangingAbortManager:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.completed = False

        async def abort_session(self, session_id: str) -> None:
            self.started.set()
            await self.release.wait()
            self.completed = True

    framework = object.__new__(GatewayAgentFramework)
    manager = _HangingAbortManager()
    framework.gateway_manager = manager
    monkeypatch.setattr(framework, "_GATEWAY_ABORT_TIMEOUT_SECONDS", 0.03)
    started = time.monotonic()
    with caplog.at_level(logging.WARNING):
        await framework._abort_session_best_effort("session-1")
    elapsed = time.monotonic() - started

    assert elapsed < 0.3, f"cleanup must return within the abort bound, took {elapsed:.3f}s"
    assert manager.started.is_set() and not manager.completed
    assert "Gateway abort timed out" in caplog.text
    assert "session-1" in caplog.text

    # Release the shielded background abort so it finishes cleanly.
    manager.release.set()
    await asyncio.sleep(0.02)
    assert manager.completed


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_abandoned_abort_failure_is_logged_after_timeout(monkeypatch, caplog):
    class _LateFailingAbortManager:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def abort_session(self, session_id: str) -> None:
            self.started.set()
            await self.release.wait()
            raise RuntimeError("late abort failure")

    framework = object.__new__(GatewayAgentFramework)
    manager = _LateFailingAbortManager()
    framework.gateway_manager = manager
    monkeypatch.setattr(framework, "_GATEWAY_ABORT_TIMEOUT_SECONDS", 0.02)
    with caplog.at_level(logging.WARNING):
        await framework._abort_session_best_effort("session-1")
        manager.release.set()
        await asyncio.sleep(0.02)

    assert "Gateway abort timed out" in caplog.text
    assert "Gateway abort failed after cleanup stopped waiting" in caplog.text
    assert "late abort failure" in caplog.text


class _TaskCancelledError(Exception):
    pass


class _PendingObjectRef:
    """Awaitable standing in for a Ray ObjectRef whose task ignores grace."""

    def __init__(self):
        self.started = asyncio.Event()
        self.cancelled = False

    def __await__(self):
        self.started.set()
        fut = asyncio.get_running_loop().create_future()
        if self.cancelled:
            fut.set_exception(_TaskCancelledError("runner task cancelled"))
        return fut.__await__()


class _HangingAbortGatewayManager(_FakeGatewayManager):
    def __init__(self, state: dict[str, object] | None = None):
        super().__init__({})
        self.state = state
        self.abort_started = asyncio.Event()
        self.abort_release = asyncio.Event()
        self.abort_completed = False

    async def get_session_state(self, session_id: str) -> dict[str, object]:
        if self.state is None:
            raise AssertionError("request-idle state must not be polled in this test")
        return dict(self.state)

    async def abort_session(self, session_id: str) -> None:
        self.aborted_sessions.append(session_id)
        self.abort_started.set()
        await self.abort_release.wait()
        self.abort_completed = True


async def _build_ray_episode_framework(monkeypatch, runtime):
    pending_ref = _PendingObjectRef()
    cancel_calls: list[dict[str, object]] = []

    def fake_cancel(ref, *, force=False):
        cancel_calls.append({"ref": ref, "force": force})
        ref.cancelled = True

    monkeypatch.setattr(framework_module._run_agent_runner_ray_task, "remote", lambda *args, **kwargs: pending_ref)
    monkeypatch.setattr(framework_module, "ray", types.SimpleNamespace(cancel=fake_cancel))
    framework = await _build_framework_with_agent_runners(
        agent_runners={
            "runner": {
                "runner_fqn": "tests.uni_agent.support.logging_runner",
                "dispatch_mode": "ray_task",
                "session_timeout_seconds": 5.0,
                "agent_request_idle_timeout_seconds": 10.0,
            }
        },
        gateway_manager=runtime,
    )
    framework._RUNNER_ACTIVITY_POLL_SECONDS = 0.005
    framework._RUNNER_CANCEL_GRACE_SECONDS = 0.5
    framework._GATEWAY_ABORT_TIMEOUT_SECONDS = 0.05
    return framework, pending_ref, cancel_calls


async def _run_episode(framework):
    return await framework._run_agent_episode(
        sample_fields={
            "raw_prompt": [{"role": "user", "content": "inspect"}],
            "tools_kwargs": {},
            "uid": "uid-0",
        },
        sample_index=0,
        session_index=0,
        global_steps=None,
        runner_name="runner",
        runner_config=framework.runner_registry["runner"],
        sampling_params={},
    )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_episode_preserves_agent_request_timeout_when_abort_hangs(monkeypatch, caplog):
    runtime = _HangingAbortGatewayManager(
        {
            "in_flight_requests": 0,
            "awaiting_external_followup": True,
            "awaiting_external_followup_seconds": 12.0,
            "pending_tool_call_ids": ["call-1"],
        }
    )
    framework, pending_ref, cancel_calls = await _build_ray_episode_framework(monkeypatch, runtime)
    started = time.monotonic()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(AgentRequestTimeout) as exc_info:
            await asyncio.wait_for(_run_episode(framework), timeout=1.0)
    elapsed = time.monotonic() - started

    timeout = exc_info.value
    assert timeout.idle_seconds == 12.0 and timeout.pending_tool_call_ids == ["call-1"]
    assert elapsed < 0.5, f"episode cleanup must stay bounded when abort hangs, took {elapsed:.3f}s"
    assert runtime.abort_started.is_set() and not runtime.abort_completed
    assert [call["force"] for call in cancel_calls] == [False]
    assert pending_ref.cancelled
    assert "Gateway abort timed out" in caplog.text
    assert "AgentRequestTimeout" in caplog.text

    runtime.abort_release.set()
    await asyncio.sleep(0.02)
    assert runtime.abort_completed


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_parent_cancellation_abort_is_bounded_and_keeps_cancelled_error(monkeypatch, caplog):
    runtime = _HangingAbortGatewayManager()
    framework, pending_ref, cancel_calls = await _build_ray_episode_framework(monkeypatch, runtime)
    task = asyncio.create_task(_run_episode(framework))
    await asyncio.wait_for(pending_ref.started.wait(), timeout=1.0)
    started = time.monotonic()
    task.cancel()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
    elapsed = time.monotonic() - started

    assert task.cancelled()
    assert elapsed < 0.5, f"parent-cancellation cleanup must stay bounded, took {elapsed:.3f}s"
    assert runtime.abort_started.is_set() and not runtime.abort_completed
    assert pending_ref.cancelled
    assert "Gateway abort timed out" in caplog.text
    assert "during parent cancellation" in caplog.text

    runtime.abort_release.set()
    await asyncio.sleep(0.02)
    assert runtime.abort_completed
