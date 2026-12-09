import asyncio

import pytest

from uni_agent.sandbox_pause.lifecycle import RolloutStopped, SandboxLifecycle

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]


async def test_pause_timeout_wakes_request_and_repeated_pause_does_not_extend_it():
    control = SandboxLifecycle(pause_timeout_s=0.03)
    control.create("a")
    since = control.records["a"].paused_at
    control.pause()
    assert control.records["a"].paused_at == since
    with pytest.raises(RolloutStopped, match="pause_timeout"):
        await asyncio.wait_for(control.admitted("a"), 1)
    control.finish("a")


async def test_individual_pause_survives_global_restore():
    control = SandboxLifecycle()
    control.create("a")
    control.resume(0)
    control.pause("a")
    control.pause()
    control.resume(1)
    waiter = asyncio.create_task(control.admitted("a"))
    await asyncio.sleep(0)
    assert not waiter.done()
    control.resume(1, "a")
    assert (await waiter)[0] == 1
    control.finish("a")
