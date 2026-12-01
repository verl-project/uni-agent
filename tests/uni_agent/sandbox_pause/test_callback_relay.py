import asyncio
import json
import socket
import subprocess
import sys

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from uni_agent.sandbox_pause.request_replay import RequestReplay

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]


@pytest.mark.parametrize("restore", [False, True])
async def test_transport_timeout_and_restore_reuse_one_generation_and_deliver_full_sse(tmp_path, restore):
    app, replay = FastAPI(), RequestReplay()
    started, release = asyncio.Event(), asyncio.Event()
    seen, generated = [], []
    expected = b"data: " + b"x" * 20000 + b"\n\nevent: message_stop\n\n"

    @app.post("/session/v1/messages")
    async def upstream(request: Request):
        payload = await request.json()
        rid = request.headers["X-Uniagent-Request-Id"]
        seen.append((rid, payload))

        async def generate():
            generated.append(rid)
            started.set()
            await release.wait()

            async def stream():
                yield expected

            return StreamingResponse(stream(), media_type="text/event-stream")

        return await replay.run("session", rid, payload, generate)

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    process = None
    try:
        async with asyncio.timeout(5):
            while not server.started:
                await asyncio.sleep(0.01)
        code = (
            "from uni_agent.sandbox_pause.callback_relay import serve; import sys; "
            "serve(sys.argv[1],sys.argv[2],transport_timeout=0.15,retry_budget=5)"
        )
        with (tmp_path / "relay.log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-c", code, f"http://127.0.0.1:{listener.getsockname()[1]}/session", str(tmp_path)],
                stdout=log,
                stderr=log,
            )
        async with asyncio.timeout(5):
            while not (tmp_path / "ready.json").exists():
                assert process.poll() is None, (tmp_path / "relay.log").read_text()
                await asyncio.sleep(0.01)
        port = json.loads((tmp_path / "ready.json").read_text())["port"]
        async with httpx.AsyncClient(timeout=5) as client:
            response = asyncio.create_task(client.post(f"http://127.0.0.1:{port}/v1/messages", json={"prompt": "same"}))
            await asyncio.wait_for(started.wait(), 5)
            if restore:
                (tmp_path / "resume").write_text("restored-once")
            # Keep the original generation pending over several transport timeouts.
            async with asyncio.timeout(5):
                while len(seen) < 3:
                    await asyncio.sleep(0.02)
            release.set()
            result = await response
            assert result.status_code == 200
            assert result.content == expected
            assert int(result.headers["Content-Length"]) == len(expected)
            assert len(generated) == 1
            assert len({rid for rid, _ in seen}) == 1
            assert all(body == {"prompt": "same"} for _, body in seen)
    finally:
        release.set()
        if process is not None:
            process.terminate()
            await asyncio.to_thread(process.wait, 5)
        await replay.discard("session")
        server.should_exit = True
        await asyncio.wait_for(serving, 5)
        listener.close()
