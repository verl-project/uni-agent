import asyncio

import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from uni_agent.sandbox_pause.request_replay import RequestReplay

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]


@pytest.mark.parametrize("stream", [False, True])
async def test_transport_retry_reuses_live_generation_and_exact_serialized_response(stream):
    replay = RequestReplay()
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def handler():
        calls.append(1)
        started.set()
        await release.wait()
        if not stream:
            return JSONResponse({"id": "original-message", "text": "tool exactly once"})

        async def chunks():
            yield b"data: original-message\n\n"
            yield b"data: tool exactly once\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream", headers={"Connection": "keep-alive"})

    first = asyncio.create_task(replay.run("session", "request", {"prompt": 1}, handler))
    await started.wait()
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    second = asyncio.create_task(replay.run("session", "request", {"prompt": 1}, handler))
    release.set()
    result = await second
    again = await replay.run("session", "request", {"prompt": 1}, handler)
    assert calls == [1]
    assert result.body == again.body
    assert result.raw_headers == again.raw_headers
    assert int(result.headers["content-length"]) == len(result.body)
    assert "connection" not in result.headers
    assert "transfer-encoding" not in result.headers
    await replay.discard("session")
    assert not replay.sessions


async def test_reusing_an_id_with_a_different_body_is_rejected():
    replay = RequestReplay()

    async def handler():
        return JSONResponse({"ok": True})

    await replay.run("a", "id", {"prompt": 1}, handler)
    with pytest.raises(HTTPException) as error:
        await replay.run("a", "id", {"prompt": 2}, handler)
    assert error.value.status_code == 409
    await replay.discard("a")


async def test_discard_cancels_only_its_session_and_bounded_history_is_released():
    replay = RequestReplay()
    started = asyncio.Event()

    async def forever():
        started.set()
        await asyncio.Future()

    pending = asyncio.create_task(replay.run("a", "pending", {}, forever))
    await started.wait()

    async def done():
        return JSONResponse({"ok": True})

    for index in range(10):
        await replay.run("b", str(index), {}, done)
    assert len(replay.sessions["b"]) == 1
    await replay.discard("a")
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert "b" in replay.sessions
    await replay.discard("b")
