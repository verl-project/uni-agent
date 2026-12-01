"""Volcengine AgentKit sandbox provider."""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import os
import secrets
import shlex
import uuid
from contextlib import asynccontextmanager
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

import aiohttp

from .base import ExecResult, Sandbox
from .registry import register_sandbox

if TYPE_CHECKING:
    from agentkit.sdk.tools.client import AgentkitToolsClient
    from agentkit.sdk.tools.types import CreateSessionResponse

    from .base import SandboxConfig

logger = logging.getLogger(__name__)
_pending_cleanup: set[asyncio.Task[None]] = set()


class AgentKitExecError(RuntimeError):
    """The sandbox could not confirm the command's result."""


def _cleanup_finished(task: asyncio.Task[None]) -> None:
    _pending_cleanup.discard(task)
    if not task.cancelled() and task.exception() is not None:
        logger.warning("AgentKit session deletion failed (%s)", type(task.exception()).__name__)


def _wrap_command(argv: list[str], workdir: str | None, env: dict[str, str] | None) -> tuple[str, tuple[str, str, str]]:
    nonce = secrets.token_hex(12)
    markers = (f"__UNI_AGENT_{nonce}_EXIT__", f"__UNI_AGENT_{nonce}_OUT__", f"__UNI_AGENT_{nonce}_ERR__")
    exit_marker, out_marker, err_marker = markers
    command = shlex.join(["env", "--", *(f"{k}={v}" for k, v in env.items()), *argv] if env else argv)
    if workdir:
        command = f"cd {shlex.quote(workdir)} && {command}"
    # AIO returns one combined output. Frame the command's two streams and exit code.
    script = (
        "d=$(mktemp -d) || exit 125\n"
        "trap 'rm -rf -- \"$d\"' EXIT\n"
        f'( {command} ) >"$d/out" 2>"$d/err"\n'
        f"printf '\\n{exit_marker}%s\\n{out_marker}\\n' \"$?\"\n"
        'base64 <"$d/out"\n'
        f"printf '\\n{err_marker}\\n'\n"
        'base64 <"$d/err"\n'
    )
    return script, (exit_marker, out_marker, err_marker)


def _parse_result(output: str, markers: tuple[str, str, str]) -> ExecResult:
    exit_marker, out_marker, err_marker = markers
    try:
        _, tail = output.rsplit(exit_marker, 1)
        exit_code, streams = tail.split(f"\n{out_marker}\n", 1)
        stdout, stderr = streams.split(f"\n{err_marker}\n", 1)
        return ExecResult(
            exit_code=int(exit_code),
            stdout=base64.b64decode("".join(stdout.split()), validate=True).decode(errors="replace"),
            stderr=base64.b64decode("".join(stderr.split()), validate=True).decode(errors="replace"),
        )
    except (ValueError, binascii.Error):
        raise AgentKitExecError("AgentKit returned an incomplete or invalid command result") from None


@register_sandbox("agentkit")
class AgentKitSandbox(Sandbox):
    """Own one AgentKit session created from a compatible sandbox template."""

    def __init__(
        self,
        *,
        tool_id: str | None = None,
        region: str | None = None,
        runtime_timeout: float = 3600,
        startup_timeout: float = 300,
    ) -> None:
        self.tool_id = (tool_id or os.getenv("AGENTKIT_TOOL_ID") or "").strip()
        if not self.tool_id:
            raise ValueError("AgentKit requires sandbox_kwargs.tool_id or AGENTKIT_TOOL_ID")
        self.region = region or os.getenv("AGENTKIT_REGION") or "cn-beijing"
        self.runtime_timeout = runtime_timeout
        self.startup_timeout = startup_timeout
        self._client: AgentkitToolsClient | None = None
        self._creation: asyncio.Task[CreateSessionResponse] | None = None
        self._cleanup: asyncio.Task[None] | None = None
        self._session_id: str | None = None
        self._endpoint: str | None = None

    @classmethod
    def from_config(cls, config: SandboxConfig) -> AgentKitSandbox:
        kwargs = dict(config.sandbox_kwargs)
        expected_image = kwargs.pop("expected_image", None)
        if config.image is not None and config.image != expected_image:
            raise ValueError(
                "AgentKit uses the template image; omit image or set matching sandbox_kwargs.expected_image"
            )
        if config.image_mounts or config.executable_paths:
            raise ValueError("AgentKit does not support image mounts or executable path overrides")
        return cls(runtime_timeout=config.runtime_timeout, **kwargs)

    async def start(self) -> None:
        if self._endpoint is not None:
            return
        if self._creation is not None or self._session_id is not None:
            raise RuntimeError("Stop the previous AgentKit session before starting again")
        try:
            from agentkit.sdk.tools.client import AgentkitToolsClient
            from agentkit.sdk.tools.types import CreateSessionRequest, GetSessionRequest
        except ImportError as exc:
            raise ImportError("Install AgentKit support with `pip install 'agentkit-sdk-python>=0.9.2,<1'`") from exc

        self._client = AgentkitToolsClient(region=self.region)
        create_request = CreateSessionRequest(
            tool_id=self.tool_id,
            ttl=int(min(max(self.runtime_timeout, 60), 86400)),
            ttl_unit="second",
            user_session_id=f"uni-agent-{uuid.uuid4().hex}",
        )
        # Cancelling the await does not stop the SDK thread. Keep the task so
        # stop() can still obtain the platform ID and delete a late session.
        self._creation = asyncio.create_task(asyncio.to_thread(self._client.create_session, create_request))
        response = await asyncio.shield(self._creation)
        self._session_id = response.session_id or None
        self._creation = None
        if not self._session_id:
            raise RuntimeError("AgentKit CreateSession did not return a platform session ID")

        request = GetSessionRequest(tool_id=self.tool_id, session_id=self._session_id)
        deadline = monotonic() + self.startup_timeout
        while True:
            session = await asyncio.to_thread(self._client.get_session, request)
            if (session.status or "").lower() == "ready" and session.endpoint:
                self._endpoint = session.endpoint
                break
            if monotonic() >= deadline:
                raise TimeoutError("AgentKit session did not become ready")
            await asyncio.sleep(min(2, max(0, deadline - monotonic())))

        try:
            if (await self._exec(["true"], timeout=30)).exit_code != 0:
                raise RuntimeError("AgentKit session failed its command probe")
        except BaseException:
            self._endpoint = None
            raise

    async def stop(self) -> None:
        self._endpoint = None
        if self._cleanup is None or self._cleanup.done():
            if self._client is None:
                return
            self._cleanup = asyncio.create_task(self._delete_session())
            _pending_cleanup.add(self._cleanup)
            self._cleanup.add_done_callback(_cleanup_finished)
        # Sandbox bounds how long it waits for stop(). The cleanup task retains
        # ownership if session creation finishes after that limit.
        await asyncio.shield(self._cleanup)

    async def _delete_session(self) -> None:
        if self._creation is not None:
            try:
                response = await asyncio.shield(self._creation)
            except Exception:
                self._creation = None
            else:
                self._session_id = response.session_id or None
                self._creation = None
        if self._client is not None and self._session_id is not None:
            from agentkit.sdk.tools.types import DeleteSessionRequest

            request = DeleteSessionRequest(tool_id=self.tool_id, session_id=self._session_id)
            await asyncio.to_thread(self._client.delete_session, request)
            self._session_id = None
        self._client = None

    async def is_alive(self) -> bool:
        if self._endpoint is None or self._client is None or self._session_id is None:
            return False
        try:
            from agentkit.sdk.tools.types import GetSessionRequest

            request = GetSessionRequest(tool_id=self.tool_id, session_id=self._session_id)
            session = await asyncio.to_thread(self._client.get_session, request)
            return (session.status or "").lower() == "ready"
        except Exception:
            return False

    @asynccontextmanager
    async def _request(self, method: str, route: str, *, timeout: float | None, **kwargs):
        if self._endpoint is None:
            raise AgentKitExecError("AgentKit session is not ready")
        parts = urlsplit(self._endpoint)
        url = urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/") + route, parts.query, ""))
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as client:
                async with client.request(method, url, allow_redirects=False, **kwargs) as response:
                    if not 200 <= response.status < 300:
                        raise AgentKitExecError(f"AgentKit {route} returned HTTP {response.status}")
                    yield response
        except aiohttp.ClientError as exc:
            # The endpoint URL contains session credentials. Do not format the underlying exception.
            raise AgentKitExecError(f"AgentKit {route} request failed ({type(exc).__name__})") from None

    def _is_fatal_exec_error(self, exc: BaseException) -> bool:
        return isinstance(exc, AgentKitExecError)

    async def _exec(
        self,
        argv: list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        script, markers = _wrap_command(argv, workdir, env)
        body: dict[str, str | int] = {"command": script, "max_output_length": 0}
        if timeout is not None:
            seconds = max(1, int(timeout))
            body.update(timeout=seconds, hard_timeout=seconds)
        # With no command timeout, AIO waits for completion. A fixed HTTP
        # deadline here would drop the result while the command keeps running.
        request_timeout = timeout + 60 if timeout is not None else None
        async with self._request("POST", "/v1/bash/exec", timeout=request_timeout, json=body) as response:
            try:
                payload = await response.json()
            except ValueError:
                raise AgentKitExecError("AgentKit returned invalid command JSON") from None
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise AgentKitExecError("AgentKit command response has no data object")
        status = str(data.get("status") or "").lower()
        if "timeout" in status or status == "timed_out" or (status == "running" and timeout is not None):
            raise TimeoutError("AgentKit command timed out")
        if status and status != "completed":
            raise AgentKitExecError("AgentKit did not confirm command completion")
        return _parse_result(str(data.get("output") or ""), markers)

    async def write_file(self, path: str, content: bytes | str) -> None:
        form = aiohttp.FormData()
        form.add_field("path", path)
        form.add_field(
            "file",
            content.encode() if isinstance(content, str) else content,
            filename="upload.bin",
            content_type="application/octet-stream",
        )
        async with self._request("POST", "/v1/file/upload", timeout=300, data=form):
            pass

    async def read_file(self, path: str) -> bytes:
        async with self._request(
            "GET", "/v1/file/download", timeout=300, params={"path": path, "change_policy": "abort"}
        ) as response:
            return await response.read()
