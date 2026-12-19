from __future__ import annotations

import abc
import asyncio
import base64
import dataclasses
import logging
import os
import re
import shlex
import tempfile
import uuid
import weakref
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, Protocol, runtime_checkable
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .utils import (
    extract_dir_from_file,
    pack_dir_to_file,
    remote_pack_command,
    remote_unpack_command,
)

logger = logging.getLogger(__name__)

_EXECUTABLE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")

# Base64 characters per staged write_file chunk. The kernel caps a single argv
# entry (MAX_ARG_STRLEN = 32 * page size, 128 KiB on 4 KiB-page hosts), so keep
# each chunk well below that even after shell quoting overhead.
_WRITE_FILE_B64_CHUNK_SIZE = 48 * 1024


def _to_str(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


@dataclasses.dataclass
class ExecResult:
    """Result of a single one-shot command."""

    exit_code: int
    stdout: str
    stderr: str
    transport_error: bool = False


def _name_tag(ref: str) -> tuple[str, str | None]:
    slash, colon = ref.rfind("/"), ref.rfind(":")
    return (ref[:colon], ref[colon + 1 :]) if colon > slash else (ref, None)


def _capture(pattern: str, value: str) -> str | None:
    """Captured ``**`` (``""`` if the pattern has none). ``None`` if no match."""
    if "**" not in pattern:
        return "" if value == pattern else None
    left, right = pattern.split("**", 1)
    if not value.startswith(left) or (right and not value.endswith(right)):
        return None
    return value[len(left) : len(value) - len(right) if right else None] or None


class ImageMap(BaseModel):
    """Glob ``from`` → ``to`` for ``image``. ``**`` captures; ``:latest`` also matches untagged."""

    from_: str = Field(alias="from", min_length=1)
    to: str = Field(min_length=1)
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @model_validator(mode="after")
    def _check(self) -> ImageMap:
        if self.from_.count("**") > 1 or self.to.count("**") > 1:
            raise ValueError("image_map may contain at most one '**'")
        if "**" in self.to and "**" not in self.from_:
            raise ValueError("image_map to has ** but from has none")
        return self

    def _match(self, image: str, pattern: str) -> str | None:
        src_name, src_tag = _name_tag(image)
        pat_name, pat_tag = _name_tag(pattern)
        mid = _capture(pat_name, src_name)
        if mid is None or (pat_tag and (src_tag or "latest") != pat_tag):
            return None
        return mid

    def try_map(self, image: str) -> str | None:
        mid = self._match(image, self.from_)
        if mid is None:
            return None
        to_name, to_tag = _name_tag(self.to)
        _, src_tag = _name_tag(image)
        name, tag = to_name.replace("**", mid, 1), to_tag or src_tag
        return f"{name}:{tag}" if tag else name


class ImageMount(BaseModel):
    """A container image mounted as a directory inside a sandbox."""

    image: str = Field(
        min_length=1,
        description="Container image whose root filesystem is mounted.",
    )
    mount_path: str = Field(
        min_length=1,
        description="Absolute non-root path where the image root filesystem is mounted.",
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("image")
    @classmethod
    def _validate_image(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("mounted image must be a non-empty string")
        return value.strip()

    @field_validator("mount_path")
    @classmethod
    def _validate_mount_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if not path.is_absolute():
            raise ValueError("image mount_path must be absolute")
        if path == PurePosixPath("/"):
            raise ValueError("image mount_path must not be '/'")
        if ".." in path.parts:
            raise ValueError("image mount_path must not contain '..'")
        return str(path)


class SandboxConfig(BaseModel):
    """Which provider to run, plus its construction kwargs.

    Standard fields feed a provider's :meth:`Sandbox.from_config`; anything
    provider-specific rides along in ``sandbox_kwargs``.
    """

    provider: str = Field(
        description="Registered sandbox provider name (key in SANDBOX_REGISTRY), e.g. 'local' or 'modal'.",
    )
    runtime_timeout: float = Field(
        default=3600.0,
        description="Max sandbox runtime/lifetime in seconds.",
    )
    image: str | None = Field(
        default=None,
        description="Container image for non-local providers",
    )
    image_map: list[ImageMap] = Field(
        default_factory=list,
        description="Optional glob from/to rules applied to image at construction. First match wins.",
    )
    image_mounts: list[ImageMount] = Field(
        default_factory=list,
        description="Container images mounted at provider-independent paths inside the sandbox.",
    )
    executable_paths: dict[str, str] = Field(
        default_factory=dict,
        description="Command names mapped to absolute executable paths exposed at /usr/bin.",
    )
    sandbox_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra provider-specific kwargs forwarded to the sandbox constructor.",
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("image_map", mode="before")
    @classmethod
    def _coerce_image_map(cls, value: object) -> object:
        if value is None:
            return []
        if isinstance(value, dict):
            return [value]
        return value

    @model_validator(mode="after")
    def _validate_image_mount_paths(self) -> SandboxConfig:
        paths = [mount.mount_path for mount in self.image_mounts]
        if len(paths) != len(set(paths)):
            raise ValueError("image_mounts must use unique mount_path values")
        return self

    @field_validator("executable_paths")
    @classmethod
    def _validate_executable_paths(cls, value: dict[str, str]) -> dict[str, str]:
        normalized: dict[str, str] = {}
        for name, raw_path in value.items():
            if not _EXECUTABLE_NAME_RE.fullmatch(name):
                raise ValueError(f"executable name {name!r} must be a simple command name")
            path = PurePosixPath(raw_path)
            if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
                raise ValueError(f"executable path for {name!r} must be a safe absolute path")
            normalized[name] = str(path)
        return normalized

    @model_validator(mode="after")
    def _apply_image_map(self) -> SandboxConfig:
        if not self.image_map:
            return self
        if self.image is None:
            raise ValueError("image_map requires a non-local provider with an image")
        for rule in self.image_map:
            if (mapped := rule.try_map(self.image)) is not None:
                self.image = mapped
                return self
        return self


@runtime_checkable
class SandboxBackend(Protocol):
    """Narrow data-plane surface that tools depend on.

    The subset of :class:`Sandbox` a tool needs -- exec, file transfer and an
    optional port tunnel -- deliberately excluding lifecycle (``start`` /
    ``stop``). Any object structurally providing these methods satisfies it.
    """

    async def exec(
        self,
        argv: list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult: ...

    async def exec_shell(
        self,
        script: str,
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult: ...

    async def read_file(self, path: str) -> bytes: ...

    async def write_file(self, path: str, content: bytes | str) -> None: ...

    async def upload(self, local_path: Path | str, remote_path: str) -> None: ...

    async def download(self, remote_path: str, local_path: Path | str) -> None: ...

    async def expose_port(self, port: int) -> str: ...


_DEFAULT_STARTUP_TIMEOUT = 600.0
_DEFAULT_STARTUP_CONCURRENCY = 64
_DEFAULT_STOP_TIMEOUT = 120.0
# Per-process startup semaphores, created lazily per event loop so
# each binds to the loop that uses it and is *shared* across concurrent start()s.
_startup_semaphores: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _env_number(name: str, default: float) -> float:
    """Read env var ``name`` as a number, falling back to ``default`` if unset/blank/invalid."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("invalid %s=%r; using default %s", name, raw, default)
        return default


@asynccontextmanager
async def _startup_slot() -> AsyncIterator[None]:
    """Hold one shared startup slot for the running loop (a no-op when ``<=0``).

    The semaphore must be *shared* across all concurrent ``start()`` calls to cap
    anything; a fresh ``asyncio.Semaphore`` per call always acquires immediately
    and limits nothing. It is created lazily per loop (and rebuilt if the limit
    changes) so it binds to the running loop rather than an import-time one.
    """
    limit = int(_env_number("SANDBOX_STARTUP_CONCURRENCY", _DEFAULT_STARTUP_CONCURRENCY))
    if limit <= 0:
        yield
        return
    loop = asyncio.get_running_loop()
    entry = _startup_semaphores.get(loop)
    if entry is None or entry[0] != limit:  # (re)build on first use or when the env-driven limit changes
        entry = (limit, asyncio.Semaphore(limit))
        _startup_semaphores[loop] = entry
    async with entry[1]:
        yield


async def _stop_after_failed_start(sandbox: Sandbox) -> None:
    """Best-effort ``stop()`` after a failed or cancelled ``start()``.

    ``async with`` does not call ``__aexit__`` when ``__aenter__`` itself fails,
    so this is the only teardown for a container ``start()`` already created.
    Bounded by ``SANDBOX_STOP_TIMEOUT`` (``<=0`` disables): the caller keeps
    waiting through cancellation, so a hung ``stop()`` would never let it exit.
    """
    timeout = _env_number("SANDBOX_STOP_TIMEOUT", _DEFAULT_STOP_TIMEOUT)
    try:
        await asyncio.wait_for(sandbox.stop(), timeout=timeout if timeout > 0 else None)
    except asyncio.TimeoutError:
        logger.warning("sandbox stop() exceeded SANDBOX_STOP_TIMEOUT=%gs during start() cleanup", timeout)
    except Exception:
        logger.warning("sandbox stop() failed during start() cleanup", exc_info=True)


async def _stop_after_failed_start_shielded(sandbox: Sandbox) -> None:
    """Finish ``stop()`` even when this task is cancelled again during teardown.

    ``asyncio.shield`` keeps the cleanup task alive, but the outer await still
    raises ``CancelledError``. Keep waiting until ``stop()`` finishes, then
    propagate that cancellation.
    """
    stop_task = asyncio.create_task(_stop_after_failed_start(sandbox))
    cancelled = False
    while not stop_task.done():
        try:
            await asyncio.shield(stop_task)
        except asyncio.CancelledError:
            cancelled = True
    if not cancelled:
        await stop_task
        return
    try:
        await stop_task
    except asyncio.CancelledError:
        pass
    raise asyncio.CancelledError()


class Sandbox(abc.ABC):
    """One provider = one class: owns lifecycle and is the data-plane backend.

    Providers implement :meth:`start` and :meth:`stop`, plus either:

    - :meth:`_exec` — the usual path; public :meth:`exec` wraps it with a shared
      error policy, and :meth:`exec_shell` defaults to ``bash -c`` on top; or
    - :meth:`exec` and :meth:`exec_shell` — override both when the backend has
      its own command/shell semantics and should not use the base wrappers.

    Exec-based file transfer builds on :meth:`exec` / :meth:`exec_shell`.
    :meth:`expose_port` is optional (raises until a provider implements it).
    """

    #: Registry key for this provider, stamped by ``@register_sandbox``.
    provider: ClassVar[str] = ""
    #: Whether this sandbox natively supports a long-lived shell session. False by default.
    supports_shell: ClassVar[bool] = False
    #: Whether the provider can route in-sandbox HTTP to the SDK worker's upstream.
    supports_reverse_tunnel: ClassVar[bool] = False

    @classmethod
    def tunnel_upstream(cls, base_url: str) -> str | None:
        """Return the provider's upstream address; default to an explicit host:port."""
        parsed = urlparse(base_url)
        if not parsed.hostname or not parsed.port:
            return None
        return f"{parsed.hostname}:{parsed.port}"

    @classmethod
    def from_config(cls, config: SandboxConfig) -> Sandbox:
        """Build an instance from a :class:`SandboxConfig`.

        Default: construct with no args; providers that consume standard or
        provider-specific config fields override this method.
        """
        return cls()

    # ----- control plane: lifecycle (owner-facing) -----
    @abc.abstractmethod
    async def start(self) -> None:
        """Create the sandbox and ready the data plane."""
        ...

    @abc.abstractmethod
    async def stop(self) -> None:
        """Terminate the sandbox and release resources."""
        ...

    async def open_shell(
        self,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> Any:
        """Open a long-lived native shell handle (cwd/env persist across runs).

        The handle must expose ``async run(command, *, timeout=...) -> ExecResult``
        and ``async close()``. :mod:`uni_agent.tools.shell` wraps it as its
        :class:`~uni_agent.tools.shell.Shell`. Providers set
        ``supports_shell = True`` when implementing this. Default raises.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support native shells")

    async def _setup_executable_paths(self, executable_paths: dict[str, str]) -> None:
        """Force configured executables into ``/usr/bin`` after startup and mounts."""
        for name, source in executable_paths.items():
            target = f"/usr/bin/{name}"
            current = await self.exec_shell(f"command -v {shlex.quote(name)}")
            current_path = current.stdout.strip() if current.exit_code == 0 else ""
            targets = [] if source == target else [target]
            if current_path.startswith("/") and current_path not in {source, target}:
                logger.warning(
                    "overriding sandbox executable %r at %s with %s",
                    name,
                    current_path,
                    source,
                )
                targets.append(current_path)
            for link_path in targets:
                linked = await self.exec(["ln", "-sfn", source, link_path])
                if linked.exit_code != 0:
                    detail = linked.stderr.strip() or linked.stdout.strip()
                    raise RuntimeError(f"failed to link executable {name!r} to {link_path!r}: {detail}")
            resolved = await self.exec_shell(f"command -v {shlex.quote(name)}")
            actual = resolved.stdout.strip()
            if resolved.exit_code != 0 or not actual:
                detail = resolved.stderr.strip() or "command not found"
                raise RuntimeError(f"failed to resolve configured executable {name!r}: {detail}")
            same_file = await self.exec(["test", actual, "-ef", source])
            if same_file.exit_code != 0:
                raise RuntimeError(f"executable {name!r} resolves to {actual!r}, not configured source {source!r}")

    async def _run_start(self) -> None:
        """Run :meth:`start`, bounding it by the ``SANDBOX_STARTUP_TIMEOUT`` env cap (``<=0`` disables)."""
        timeout = _env_number("SANDBOX_STARTUP_TIMEOUT", _DEFAULT_STARTUP_TIMEOUT)
        try:
            await asyncio.wait_for(self.start(), timeout=timeout if timeout > 0 else None)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"sandbox start() exceeded SANDBOX_STARTUP_TIMEOUT={timeout:g}s") from exc

    async def __aenter__(self, retry: int = 3) -> Sandbox:
        """Create the sandbox (retrying transient ``start()`` failures) and return it ready.

        Each attempt holds one startup slot (``SANDBOX_STARTUP_CONCURRENCY``)
        and is bounded by ``SANDBOX_STARTUP_TIMEOUT``; the slot is released before the
        retry backoff and the cleanup ``stop()``. Cancellation is not retried:
        ``CancelledError`` is a ``BaseException`` on Python 3.10+, and a cancelled
        enter must still ``stop()`` or the partial sandbox leaks.
        """
        retry = max(1, retry)
        last_exc: BaseException | None = None
        for attempt in range(1, retry + 1):
            try:
                async with _startup_slot():
                    await self._run_start()
                return self
            except Exception as exc:
                last_exc = exc
                await _stop_after_failed_start_shielded(self)
            except BaseException:
                # Not retried. async with skips __aexit__ when enter itself
                # is cancelled, so stop() here is what releases a container
                # start() already created. Shield it so a second cancel
                # cannot abandon that teardown.
                await _stop_after_failed_start_shielded(self)
                raise
            logger.warning("sandbox failed to start (attempt %d/%d): %r", attempt, retry, last_exc)
            if attempt < retry:
                await asyncio.sleep(2 * attempt)
        assert last_exc is not None
        logger.error("sandbox failed to start after %d attempts: %r", retry, last_exc)
        raise last_exc

    async def __aexit__(self, *exc) -> None:
        await self.stop()

    @asynccontextmanager
    async def entered(self, **start_kwargs: Any) -> AsyncIterator[Sandbox]:
        await self.__aenter__(**start_kwargs)
        try:
            yield self
        finally:
            await self.stop()

    def _is_fatal_exec_error(self, exc: BaseException) -> bool:
        """Whether an infrastructure/configuration error must escape exec's result conversion."""
        return False

    # ----- data plane: providers implement the _exec primitive -----
    @abc.abstractmethod
    async def _exec(
        self,
        argv: list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Run ``argv`` once via the backend and return its captured result."""
        ...

    async def exec(
        self,
        argv: list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Run ``argv`` once and return its captured result (no implicit shell)."""
        try:
            return await self._exec(argv, timeout=timeout, workdir=workdir, env=env)
        except Exception as exc:
            if self._is_fatal_exec_error(exc):
                raise
            if self._is_timeout_error(exc):
                return ExecResult(
                    exit_code=-1,
                    stdout="",
                    stderr=f"exec timed out after {timeout}s: {exc}",
                    transport_error=True,
                )
            if not await self.is_alive():
                raise
            return ExecResult(exit_code=127, stdout="", stderr=str(exc), transport_error=True)

    async def exec_idempotent(
        self,
        argv: list[str],
        *,
        retries: int = 1,
        backoff_s: float = 1.0,
        is_valid: Callable[[ExecResult], bool] | None = None,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Run an idempotent command, retrying transient transport failures.

        Fatal provider errors (per :meth:`_is_fatal_exec_error`) and dead-sandbox
        errors propagate immediately from :meth:`exec` without retrying. Results
        flagged with ``transport_error=True`` (including command timeouts with
        ``exit_code == -1``) or rejected by ``is_valid`` are retried up to
        ``retries`` additional attempts. Because timeouts and dropped replies can
        occur after the remote command already ran, callers passing mutating
        commands must enforce idempotency themselves (for example via a request
        token and lock).
        """
        attempts = max(0, int(retries)) + 1
        last: ExecResult | None = None
        for attempt in range(attempts):
            last = await self.exec(argv, timeout=timeout, workdir=workdir, env=env)
            if not last.transport_error and (is_valid is None or is_valid(last)):
                return last
            if attempt < attempts - 1 and backoff_s > 0:
                await asyncio.sleep(backoff_s * (attempt + 1))
        assert last is not None
        return last

    def _is_timeout_error(self, exc: BaseException) -> bool:
        """Whether ``exc`` from :meth:`_exec` represents a command timeout.

        Base recognises the standard :class:`asyncio.TimeoutError` /
        :class:`TimeoutError`; providers whose SDK raises a bespoke timeout type
        override this and OR-in their own check.
        """
        return isinstance(exc, asyncio.TimeoutError | TimeoutError)

    async def is_alive(self) -> bool:
        """Cheap probe for whether the sandbox is still usable.

        Consulted by :meth:`exec` after a non-timeout failure to decide between
        re-raising (dead sandbox) and downgrading to an error result (live
        sandbox). The base assumes always-alive; remote providers override with a
        real probe and must never raise (return ``False`` on any error).
        """
        return True

    async def exec_shell(
        self,
        script: str,
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Convenience: run ``script`` through a non-login ``bash -c`` shell."""
        return await self.exec(["bash", "-c", script], timeout=timeout, workdir=workdir, env=env)

    async def expose_port(self, port: int) -> str:
        """Return a host-reachable URL/addr for an in-sandbox ``port``.

        Optional capability; providers that cannot tunnel leave it raising.
        """
        raise NotImplementedError

    # ----- files: exec-based floor; override for a native channel -----
    async def read_file(self, path: str) -> bytes:
        """Read and return the bytes of ``path`` (floor: ``base64`` over exec)."""
        # base64 keeps binary content intact across the text-only exec channel.
        res = await self.exec(["base64", path])
        if res.exit_code != 0:
            raise RuntimeError(f"read_file {path!r} failed: {res.stderr.strip()}")
        return base64.b64decode(res.stdout)

    async def write_file(self, path: str, content: bytes | str) -> None:
        """Write ``content`` to ``path`` (floor: ``base64 -d`` over exec).

        Large payloads are staged through a temporary base64 file in chunks:
        inlining the whole payload as one argv entry fails with E2BIG before
        the command ever runs.
        """
        data = content.encode("utf-8") if isinstance(content, str) else content
        b64 = base64.b64encode(data).decode("ascii")
        q = shlex.quote(path)
        if len(b64) <= _WRITE_FILE_B64_CHUNK_SIZE:
            script = f'mkdir -p "$(dirname {q})" && printf %s {shlex.quote(b64)} | base64 -d > {q}'
            res = await self.exec_shell(script)
            if res.exit_code != 0:
                raise RuntimeError(f"write_file {path!r} failed: {res.stderr.strip()}")
            return
        # Stage chunks in /tmp, then decode in one shot; a read-only target
        # directory does not break large writes to a writable file.
        tmp = shlex.quote(f"/tmp/uni-agent-{uuid.uuid4().hex[:8]}.b64")
        try:
            for index, offset in enumerate(range(0, len(b64), _WRITE_FILE_B64_CHUNK_SIZE)):
                chunk = shlex.quote(b64[offset : offset + _WRITE_FILE_B64_CHUNK_SIZE])
                redirect = ">" if index == 0 else ">>"
                prefix = f'mkdir -p "$(dirname {q})" && ' if index == 0 else ""
                res = await self.exec_shell(f"{prefix}printf %s {chunk} {redirect} {tmp}")
                if res.exit_code != 0:
                    raise RuntimeError(f"write_file {path!r} failed: {res.stderr.strip()}")
            res = await self.exec_shell(f"base64 -d {tmp} > {q}")
            if res.exit_code != 0:
                raise RuntimeError(f"write_file {path!r} failed: {res.stderr.strip()}")
        finally:
            try:
                await asyncio.shield(self.exec_shell(f"rm -f {tmp}"))
            except Exception:
                logger.warning("write_file failed to clean temp file for %r", path, exc_info=True)

    async def upload(self, local_path: Path | str, remote_path: str) -> None:
        """Upload a host file or directory tree into the sandbox.

        A file goes through :meth:`upload_file`; a directory ships as one gzipped
        tar and is unpacked into ``remote_path`` (needs ``tar`` and ``gzip``).
        """
        src = Path(local_path)
        if src.is_dir():
            await self._upload_tree(src, str(remote_path))
        else:
            await self.upload_file(src, str(remote_path))

    async def download(self, remote_path: str, local_path: Path | str) -> None:
        """Download a sandbox file or directory tree to the host.

        A file goes through :meth:`download_file`; a directory is archived,
        pulled as one archive, and extracted locally (needs ``tar`` and ``gzip``).
        """
        remote = str(remote_path)
        if (await self.exec_shell(f"test -d {shlex.quote(remote)}")).exit_code == 0:
            await self._download_tree(remote, local_path)
        else:
            await self.download_file(remote, local_path)

    # ----- single-file transfer: floor over read/write; provider override seam -----
    async def upload_file(self, local_file: Path | str, remote_file: str) -> None:
        """Upload one host file into the sandbox (floor: inline via :meth:`write_file`).

        The override seam for a provider-native single-file fast path.
        """
        await self.write_file(remote_file, Path(local_file).read_bytes())

    async def download_file(self, remote_file: str, local_file: Path | str) -> None:
        """Download one sandbox file to the host (floor: via :meth:`read_file`)."""
        data = await self.read_file(remote_file)
        dst = Path(local_file)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)

    # ----- directory transfer: tar one archive over the single-file seam -----
    async def _upload_tree(self, local_dir: Path, remote_dir: str) -> None:
        """Pack a host dir into one tar, ship via :meth:`upload_file`, unpack in the sandbox."""
        remote_archive = f"/tmp/uni-agent-upload-{uuid.uuid4().hex}.tar.gz"
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "upload.tar.gz"
            pack_dir_to_file(local_dir, archive)
            await self.upload_file(archive, remote_archive)
        try:
            res = await self.exec_shell(remote_unpack_command(remote_archive, remote_dir))
            if res.exit_code != 0:
                raise RuntimeError(
                    f"upload into {remote_dir!r} failed (sandbox needs tar and gzip): {res.stderr.strip()}"
                )
        finally:
            await self.exec(["rm", "-f", remote_archive])

    async def _download_tree(self, remote_dir: str, local_dir: Path | str) -> None:
        """Archive a sandbox dir, pull via :meth:`download_file`, extract locally."""
        dst = Path(local_dir)
        dst.mkdir(parents=True, exist_ok=True)
        remote_archive = f"/tmp/uni-agent-download-{uuid.uuid4().hex}.tar.gz"
        try:
            res = await self.exec_shell(remote_pack_command(remote_dir, remote_archive))
            if res.exit_code != 0:
                raise RuntimeError(
                    f"download of {remote_dir!r} failed (sandbox needs tar and gzip): {res.stderr.strip()}"
                )
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "download.tar.gz"
                await self.download_file(remote_archive, archive)
                extract_dir_from_file(archive, dst)
        finally:
            await self.exec(["rm", "-f", remote_archive])
