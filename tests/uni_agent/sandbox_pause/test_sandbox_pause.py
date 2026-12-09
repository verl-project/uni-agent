import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from uni_agent.sandbox_pause.lifecycle import SandboxLifecycle
from uni_agent.sandbox_pause.sandbox_pause import SandboxPauseCoordinator, wait_registered_command

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]


async def setup_coordinator():
    control = SandboxLifecycle()
    control.resume(1)
    control.create("a")
    processes = {"1": {"key": "1:100", "ppid": 0}, "40": {"key": "40:200", "ppid": 1}}
    client = SimpleNamespace(
        pause=AsyncMock(return_value=True),
        connect=AsyncMock(),
        get_info=AsyncMock(return_value=SimpleNamespace(state="paused")),
    )

    async def census(_):
        return dict(processes)

    coordinator = SandboxPauseCoordinator(control, connect=AsyncMock(return_value=client), census=census, timeout=0.2)
    control.sandboxes = coordinator
    await coordinator.register("a", sandbox_id="same-sandbox", agent_pid=40, baseline=["1:100"])
    control.pause()
    return control, coordinator, client, processes


async def acknowledge(coordinator):
    notice = await coordinator.wait_change("a", 0)
    assert notice["state"] == "PAUSING"
    coordinator.acknowledge("a", notice["sequence"])


async def with_reconnected(coordinator, operation):
    """Model the owner reconnect ack for tests without a real command stream."""
    sequence_before = coordinator.leases["a"].sequence

    async def owner():
        sequence = sequence_before
        while True:
            notice = await coordinator.wait_change("a", sequence)
            sequence = notice["sequence"]
            if notice["state"] == "RECONNECTING":
                coordinator.acknowledge_ready("a", sequence)
                return

    task = asyncio.create_task(owner())
    try:
        return await operation
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_running_tool_is_not_suspended_and_late_model_wait_can_suspend():
    control, coordinator, client, processes = await setup_coordinator()
    await coordinator.pause_idle()
    client.pause.assert_not_awaited()  # No model request: this may be a running tool.
    request = control.begin_request("a")
    request.waiting = True
    processes["50"] = {"key": "50:300", "ppid": 40, "comm": "socat"}
    await coordinator.pause_idle()
    client.pause.assert_not_awaited()
    processes.pop("50")
    ack = asyncio.create_task(acknowledge(coordinator))
    await coordinator.pause_idle()
    await ack
    client.pause.assert_awaited_once_with(mode="full", request_timeout=0.2)
    assert control.status("a")["environment_quiescent"] is True
    await with_reconnected(coordinator, coordinator.unregister("a"))
    control.end_request("a", request)
    control.finish("a")


async def test_restore_precedes_generation_gate_and_preserves_agent_identity():
    control, coordinator, client, _ = await setup_coordinator()
    request = control.begin_request("a")
    request.waiting = True
    ack = asyncio.create_task(acknowledge(coordinator))
    await coordinator.pause_idle()
    await ack

    async def restore(**kwargs):
        assert control.global_paused
        assert kwargs["on_resume"] == "restore"
        assert kwargs["timeout"] == 3600

    client.connect.side_effect = restore
    await with_reconnected(coordinator, coordinator.resume())
    assert control.global_paused
    control.resume(2)
    assert (await control.admitted("a"))[0] == 2
    assert coordinator.status("a")["sandbox_state"] == "RUNNING"
    await with_reconnected(coordinator, coordinator.unregister("a"))
    control.end_request("a", request)
    control.finish("a")


async def test_unknown_pause_confirmation_fails_closed():
    control, coordinator, client, _ = await setup_coordinator()
    request = control.begin_request("a")
    request.waiting = True
    client.get_info.return_value.state = "running"
    ack = asyncio.create_task(acknowledge(coordinator))
    with pytest.raises(RuntimeError, match="confirm"):
        await coordinator.pause_idle()
    await ack
    assert control.status("a")["reason"] == "sandbox_pause_failed"
    assert control.status("a")["environment_quiescent"] is False
    await coordinator.unregister("a")
    control.end_request("a", request)
    control.finish("a")


async def test_reboot_or_pid_reuse_is_not_reported_as_successful_resume():
    control, coordinator, client, processes = await setup_coordinator()
    request = control.begin_request("a")
    request.waiting = True
    ack = asyncio.create_task(acknowledge(coordinator))
    await coordinator.pause_idle()
    await ack
    processes["40"]["key"] = "40:999"
    with pytest.raises(RuntimeError, match="original agent"):
        await with_reconnected(coordinator, coordinator.resume())
    assert control.global_paused
    assert control.status("a")["reason"] == "sandbox_resume_failed"
    processes["40"]["key"] = "40:200"
    await with_reconnected(coordinator, coordinator.unregister("a"))
    control.end_request("a", request)
    control.finish("a")


async def test_inflight_generation_and_unregistered_sandbox_never_claim_quiescence():
    control, coordinator, client, _ = await setup_coordinator()
    request = control.begin_request("a")
    request.waiting = True
    request.waiting = False
    request.active = True
    await coordinator.pause_idle()
    client.pause.assert_not_awaited()
    assert control.status("a")["environment_quiescent"] is False
    request.active = False
    request.waiting = True
    await coordinator.unregister("a")
    assert control.status("a")["sandbox_state"] == "UNREGISTERED"
    control.end_request("a", request)
    control.finish("a")


async def test_original_command_is_reconnected_without_reexecution():
    control, coordinator, client, _ = await setup_coordinator()
    # Allow the production command registration path to register this lease.
    await coordinator.unregister("a")
    waiting_started = asyncio.Event()

    async def wait_old():
        waiting_started.set()
        await asyncio.Future()

    old = SimpleNamespace(pid=40, wait=wait_old, disconnect=AsyncMock(), stdout="before\n", stderr="warning\n")
    result = SimpleNamespace(exit_code=0, stdout="tool executed once\nfinished", stderr="")
    new = SimpleNamespace(wait=AsyncMock(return_value=result), disconnect=AsyncMock())
    client.commands = SimpleNamespace(connect=AsyncMock(return_value=new), run=AsyncMock())

    async def dispatch(operation, *, session_id, **kwargs):
        if operation == "sandbox_register":
            return await coordinator.register(session_id, **kwargs)
        if operation == "sandbox_wait":
            return await coordinator.wait_change(session_id, kwargs["sequence"])
        if operation == "sandbox_stream_quiet":
            return coordinator.acknowledge(session_id, kwargs["sequence"])
        if operation == "sandbox_stream_ready":
            return coordinator.acknowledge_ready(session_id, kwargs["sequence"])
        if operation == "sandbox_unregister":
            return await coordinator.unregister(session_id)
        raise AssertionError(operation)

    owner = SimpleNamespace(lifecycle_control=SimpleNamespace(remote=dispatch))
    session = SimpleNamespace(session_id="a", lifecycle_owner=owner)
    command = asyncio.create_task(
        wait_registered_command(client, old, session, ["1:100"], "same-sandbox", runtime_timeout=7200)
    )
    await waiting_started.wait()
    request = control.begin_request("a")
    request.waiting = True
    await coordinator.pause_idle()
    assert not command.done()
    await coordinator.resume()
    control.resume(2)
    assert await command is result
    assert result.stdout == "before\ntool executed once\nfinished"
    assert result.stderr == "warning\n"
    client.commands.connect.assert_awaited_once_with(40, timeout=0)
    client.connect.assert_awaited_once_with(timeout=7200, on_resume="restore", request_timeout=0.2)
    client.commands.run.assert_not_awaited()
    control.end_request("a", request)
    control.finish("a")


async def test_activity_probe_failure_is_terminal_and_never_claims_quiescence():
    control, coordinator, client, _ = await setup_coordinator()
    request = control.begin_request("a")
    request.waiting = True
    coordinator.census = AsyncMock(side_effect=RuntimeError("probe lost"))
    with pytest.raises(RuntimeError, match="probe lost"):
        await coordinator.pause_idle()
    assert control.status("a")["reason"] == "sandbox_activity_unknown"
    assert not control.status("a")["environment_quiescent"]
    client.pause.assert_not_awaited()
    await coordinator.unregister("a")
    control.end_request("a", request)
    control.finish("a")


async def test_known_envd_forward_does_not_prevent_pausing_an_idle_agent():
    control, coordinator, client, processes = await setup_coordinator()
    request = control.begin_request("a")
    request.waiting = True
    processes["50"] = {"key": "50:300", "ppid": 1, "comm": "socat", "platform_parent": "1:100"}
    ack = asyncio.create_task(acknowledge(coordinator))
    await coordinator.pause_idle()
    await ack
    client.pause.assert_awaited_once()
    assert coordinator.status("a")["environment_quiescent"]
    await coordinator.unregister("a")
    control.end_request("a", request)
    control.finish("a")


async def test_restore_without_owner_reconnection_fails_before_gate_opens():
    control, coordinator, _, _ = await setup_coordinator()
    request = control.begin_request("a")
    request.waiting = True
    ack = asyncio.create_task(acknowledge(coordinator))
    await coordinator.pause_idle()
    await ack
    with pytest.raises(TimeoutError):
        await coordinator.resume()
    assert control.global_paused
    assert control.status("a")["reason"] == "sandbox_resume_failed"
    await coordinator.unregister("a")
    control.end_request("a", request)
    control.finish("a")


async def test_failed_watcher_does_not_skip_other_cleanup():
    control, coordinator, _, _ = await setup_coordinator()
    request = control.begin_request("a")
    request.waiting = True
    ack = asyncio.create_task(acknowledge(coordinator))
    await coordinator.pause_idle()
    await ack

    async def failed():
        raise RuntimeError("watcher failed")

    coordinator.watcher = asyncio.create_task(failed())
    with pytest.raises(RuntimeError, match="watcher failed"):
        await with_reconnected(coordinator, coordinator.close())
    assert not coordinator.leases
    control.end_request("a", request)
    control.finish("a")
