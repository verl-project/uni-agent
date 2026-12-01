import asyncio
import subprocess
import sys
from contextlib import AsyncExitStack
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from uni_agent.sandbox import SandboxConfig, build_sandbox
from uni_agent.sandbox.agentkit import AgentKitExecError, AgentKitSandbox

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest_asyncio.fixture
async def start_server():
    async with AsyncExitStack() as stack:

        async def start(app):
            return await stack.enter_async_context(TestServer(app))

        yield start


@pytest.fixture
def client(monkeypatch):
    sdk = Mock()
    sdk.create_session.return_value = SimpleNamespace(session_id="platform-session")
    sdk.get_session.return_value = SimpleNamespace(status="ready", endpoint="https://example.invalid")
    monkeypatch.setitem(
        sys.modules, "agentkit.sdk.tools.client", SimpleNamespace(AgentkitToolsClient=Mock(return_value=sdk))
    )
    monkeypatch.setitem(
        sys.modules,
        "agentkit.sdk.tools.types",
        SimpleNamespace(
            CreateSessionRequest=SimpleNamespace,
            GetSessionRequest=SimpleNamespace,
            DeleteSessionRequest=SimpleNamespace,
        ),
    )
    return sdk


@pytest.mark.asyncio
async def test_provider_exec_and_binary_transfer(client, start_server, tmp_path):
    files = {}

    async def run(request):
        assert request.query["token"] == "test-token"
        body = await request.json()
        result = await asyncio.to_thread(
            subprocess.run, ["bash", "-c", body["command"]], capture_output=True, text=True, check=True
        )
        output = result.stdout
        limit = body.get("max_output_length", 50_000)
        if limit and len(output) > limit:
            output = output[: limit // 2] + "\n... output truncated ...\n" + output[-(limit // 2) :]
        return web.json_response({"data": {"status": "completed", "output": output}})

    async def upload(request):
        reader = await request.multipart()
        path_field = await reader.next()
        assert path_field is not None
        path = await path_field.text()
        file_field = await reader.next()
        assert file_field is not None
        files[path] = bytes(await file_field.read())
        return web.json_response({"data": {}})

    async def download(request):
        assert request.query["token"] == "test-token"
        return web.Response(body=files[request.query["path"]])

    app = web.Application()
    app.router.add_post("/session/v1/bash/exec", run)
    app.router.add_post("/session/v1/file/upload", upload)
    app.router.add_get("/session/v1/file/download", download)
    server = await start_server(app)
    client.get_session.return_value.endpoint = str(server.make_url("/session?token=test-token"))
    config = SandboxConfig(provider="agentkit", sandbox_kwargs={"tool_id": "t-test"})

    async with build_sandbox(config) as sandbox:
        result = await sandbox.exec_shell(
            'printf "%s" "$VALUE"; printf "error" >&2; exit 7',
            workdir=str(tmp_path),
            env={"VALUE": "with 'quotes' and spaces"},
        )
        assert (result.exit_code, result.stdout, result.stderr) == (7, "with 'quotes' and spaces", "error")
        large = await sandbox.exec_shell("printf '%60000s' x")
        assert large.exit_code == 0
        assert large.stdout == " " * 59_999 + "x"
        await sandbox.write_file("/tmp/file", b"\x00\xff")
        assert await sandbox.read_file("/tmp/file") == b"\x00\xff"
    await sandbox.stop()
    client.delete_session.assert_called_once_with(SimpleNamespace(tool_id="t-test", session_id="platform-session"))


@pytest.mark.asyncio
async def test_failed_start_deletes_platform_session(client):
    client.get_session.return_value = SimpleNamespace(status="starting", endpoint=None)
    sandbox = AgentKitSandbox(tool_id="t-test", startup_timeout=0)
    with pytest.raises(TimeoutError):
        await sandbox.__aenter__(retry=1)
    client.get_session.assert_called_once()
    client.delete_session.assert_called_once_with(SimpleNamespace(tool_id="t-test", session_id="platform-session"))


@pytest.mark.asyncio
async def test_cancel_during_create_cleans_up_after_stop_timeout(client, monkeypatch):
    monkeypatch.setenv("SANDBOX_STOP_TIMEOUT", "0.01")
    started = Event()
    finish = Event()
    deleted = asyncio.Event()
    loop = asyncio.get_running_loop()

    def create(_request):
        started.set()
        assert finish.wait(5)
        return SimpleNamespace(session_id="platform-session")

    client.create_session.side_effect = create
    client.delete_session.side_effect = lambda _: loop.call_soon_threadsafe(deleted.set)
    sandbox = AgentKitSandbox(tool_id="t-test")
    task = asyncio.create_task(sandbox.__aenter__(retry=1))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        client.delete_session.assert_not_called()
    finally:
        finish.set()
    await asyncio.wait_for(deleted.wait(), 5)
    client.delete_session.assert_called_once_with(SimpleNamespace(tool_id="t-test", session_id="platform-session"))


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0.1, 1, 1.9])
@pytest.mark.parametrize("status", ["running", "timed_out"])
async def test_exec_returns_timeout_when_agentkit_reports_running(client, start_server, timeout, status):
    async def run(request):
        body = await request.json()
        if body["timeout"] == 30:  # Startup probe
            result = await asyncio.to_thread(
                subprocess.run, ["bash", "-c", body["command"]], capture_output=True, text=True, check=True
            )
            return web.json_response({"data": {"status": "completed", "output": result.stdout}})
        assert body["timeout"] == body["hard_timeout"] == timeout
        return web.json_response({"data": {"status": status}})

    app = web.Application()
    app.router.add_post("/v1/bash/exec", run)
    server = await start_server(app)
    client.get_session.return_value.endpoint = str(server.make_url("/"))
    async with AgentKitSandbox(tool_id="t-test") as sandbox:
        result = await sandbox.exec_shell("sleep 5", timeout=timeout)
        assert result.exit_code == -1
        assert "timed out" in result.stderr


@pytest.mark.asyncio
async def test_fractional_timeout_does_not_stop_command_early(client, start_server):
    async def run(request):
        body = await request.json()
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", body["command"], stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=body["hard_timeout"])
        except TimeoutError:
            process.kill()
            await process.communicate()
            return web.json_response({"data": {"status": "timed_out"}})
        return web.json_response({"data": {"status": "completed", "output": stdout.decode()}})

    app = web.Application()
    app.router.add_post("/v1/bash/exec", run)
    server = await start_server(app)
    client.get_session.return_value.endpoint = str(server.make_url("/"))
    async with AgentKitSandbox(tool_id="t-test") as sandbox:
        result = await sandbox.exec_shell("sleep 1.2; printf complete", timeout=1.9)
        assert (result.exit_code, result.stdout, result.stderr) == (0, "complete", "")


@pytest.mark.asyncio
async def test_unknown_exec_result_raises_without_exposing_response(client, start_server):
    async def run(_request):
        return web.json_response({"data": {"status": "completed", "output": "sensitive-output"}})

    app = web.Application()
    app.router.add_post("/v1/bash/exec", run)
    server = await start_server(app)
    client.get_session.return_value.endpoint = str(server.make_url("/"))
    sandbox = AgentKitSandbox(tool_id="t-test")
    with pytest.raises(AgentKitExecError, match="invalid command result") as error:
        await sandbox.__aenter__(retry=1)
    assert "sensitive-output" not in str(error.value)
    client.delete_session.assert_called_once()
