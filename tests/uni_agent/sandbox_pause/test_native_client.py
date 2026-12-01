import asyncio

import pytest

from tests.uni_agent.sandbox_pause.support import NativeRoutingClient
from uni_agent.sandbox_pause.lifecycle import SandboxLifecycle
from uni_agent.sandbox_pause.native_client import SandboxRolloutClient
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient
from verl.workers.rollout.replica import TokenOutput

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]


async def test_real_native_loop_retains_prefix_budget_logprobs_and_versions(monkeypatch):
    control = SandboxLifecycle()
    control.create("a")
    control.resume(0)
    entered, finish = asyncio.Event(), asyncio.Event()
    native_calls = []
    real_generate = FullyAsyncLLMServerClient.generate

    async def native_generate(self, *args, **kwargs):
        native_calls.append(type(self))
        return await real_generate(self, *args, **kwargs)

    monkeypatch.setattr(FullyAsyncLLMServerClient, "generate", native_generate)

    async def respond(**kwargs):
        if len(routing.calls) == 1:
            entered.set()
            await finish.wait()
            return TokenOutput(
                token_ids=[3, 4],
                log_probs=[-0.3, -0.4],
                stop_reason="aborted",
                extra_fields={"global_steps": 0, "num_cached_tokens": 1},
            )
        return TokenOutput(token_ids=[5], log_probs=[-0.5], stop_reason="stop", extra_fields={"global_steps": 1})

    routing = NativeRoutingClient(respond)
    client = SandboxRolloutClient(routing, control)
    params = {"max_tokens": 5, "logprobs": True}
    task = asyncio.create_task(client.generate("a", prompt_ids=[1, 2], sampling_params=params))
    await entered.wait()
    control.pause()
    finish.set()
    await asyncio.wait_for(control.wait_drained(), 3)
    assert control.waiting("a")
    assert not task.done()
    assert len(routing.calls) == 1
    # Native coroutine owns its output; this layer stores no token checkpoint.
    assert not hasattr(control.records["a"], "checkpoints")
    control.resume(1)
    output = await asyncio.wait_for(task, 3)
    assert native_calls == [SandboxRolloutClient]
    assert output.token_ids == [3, 4, 5]
    assert output.log_probs == [-0.3, -0.4, -0.5]
    assert routing.calls[1]["prompt_ids"] == [1, 2, 3, 4]
    assert routing.calls[1]["sampling_params"]["max_tokens"] == 3
    assert params == {"max_tokens": 5, "logprobs": True}
    assert output.extra_fields["min_global_steps"] == 0
    assert output.extra_fields["max_global_steps"] == 1
    assert output.extra_fields["num_cached_tokens"] == 1
    assert not control.records["a"].requests
    control.finish("a")


async def test_drain_waits_for_native_merge_and_next_acquisition():
    control = SandboxLifecycle(drain_timeout_s=0.02)
    control.create("a")
    control.resume(0)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def respond(**kwargs):
        if len(routing.calls) == 1:
            entered.set()
            await finish.wait()
            return TokenOutput(token_ids=[2], log_probs=[-0.2], stop_reason="aborted", extra_fields={"global_steps": 0})
        return TokenOutput(token_ids=[3], log_probs=[-0.3], stop_reason="stop", extra_fields={"global_steps": 1})

    routing = NativeRoutingClient(respond)
    client = SandboxRolloutClient(routing, control)
    task = asyncio.create_task(client.generate("a", prompt_ids=[1], sampling_params={"max_tokens": 4}))
    try:
        await entered.wait()
        control.pause()
        finish.set()
        # Native VERL sleeps between attempts. RPC release is not a safe-point ack.
        with pytest.raises(TimeoutError):
            await control.wait_drained()
        assert not control.waiting("a")
        control.drain_timeout_s = 3
        await control.wait_drained()
        assert control.waiting("a")
        control.resume(1)
        await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        control.finish("a")


async def test_final_response_is_held_and_no_tool_can_start_while_paused():
    control = SandboxLifecycle()
    control.create("a")
    control.resume(0)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def respond(**kwargs):
        entered.set()
        await finish.wait()
        return TokenOutput(token_ids=[2], log_probs=[-0.2], stop_reason="stop", extra_fields={"global_steps": 0})

    routing = NativeRoutingClient(respond)
    client = SandboxRolloutClient(routing, control)
    task = asyncio.create_task(client.generate("a", prompt_ids=[1], sampling_params={"max_tokens": 4}))
    await entered.wait()
    control.pause()
    finish.set()
    await control.wait_drained()
    assert not task.done()
    assert control.waiting("a")
    control.resume(1)
    assert (await task).token_ids == [2]
    control.finish("a")


async def test_pause_during_load_balancer_rpc_releases_reservation_without_dispatch():
    control = SandboxLifecycle()
    control.create("a")
    control.resume(0)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def acquire():
        entered.set()
        await finish.wait()

    async def respond(**kwargs):
        return TokenOutput(token_ids=[2], log_probs=[-0.2], stop_reason="stop", extra_fields={"global_steps": 1})

    routing = NativeRoutingClient(respond, acquire=acquire)
    client = SandboxRolloutClient(routing, control)
    task = asyncio.create_task(client.generate("a", prompt_ids=[1], sampling_params={"max_tokens": 4}))
    await entered.wait()
    control.pause()
    finish.set()
    await control.wait_drained()
    assert routing.releases == [("server", "a")]
    assert not routing.calls
    control.resume(1)
    await task
    assert len(routing.calls) == 1
    assert len(routing.releases) == 2
    control.finish("a")


async def test_native_error_and_cancellation_release_admission_state():
    for cancel in [False, True]:
        control = SandboxLifecycle()
        control.create("a")
        control.resume(0)
        entered = asyncio.Event()

        async def respond(*, entered=entered, cancel=cancel, **kwargs):
            entered.set()
            if cancel:
                await asyncio.Future()
            raise RuntimeError("native failure")

        routing = NativeRoutingClient(respond)
        client = SandboxRolloutClient(routing, control)
        task = asyncio.create_task(client.generate("a", prompt_ids=[1], sampling_params={"max_tokens": 4}))
        await entered.wait()
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await task
        assert not control.records["a"].requests
        assert len(routing.releases) == 1
        control.finish("a")
