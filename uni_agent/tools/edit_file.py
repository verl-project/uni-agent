"""``str_replace_editor``: view / create / edit files over the sandbox data plane.

By default, all I/O goes through ``sandbox.read_file`` / ``sandbox.write_file`` on
the host so any sandbox provider works out of the box. When
``enable_remote_execution=True`` is configured via :class:`EditFileToolConfig`,
:meth:`EditFileTool.start` uploads the standalone pure-stdlib helper
``_edit_file_core.py`` once into a dedicated runtime directory inside the sandbox
and subsequent calls execute in a single sandbox ``exec`` round trip, sharing the
exact same editing logic as the host path.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import posixpath
import uuid
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from uni_agent.sandbox.base import ExecResult, Sandbox

from . import _edit_file_core as core
from ._edit_file_core import (
    ALLOWED_COMMANDS,
    DEFAULT_RUNTIME_DIR,
    LINE_ENDING,
    MAX_RESPONSE_LEN,
    SNIPPET_LINES,
    TRUNCATED_MESSAGE,
)
from .base import Tool, ToolError, ToolResult, register_tool

if TYPE_CHECKING:
    from uni_agent.sandbox import SandboxBackend

logger = logging.getLogger(__name__)

# Matches sandbox/base.py's single-exec base64 argv cap (48 KiB) so large payloads
# stay well below kernel MAX_ARG_STRLEN and route through the host path before exec.
_MAX_INLINE_PAYLOAD_BYTES = 48 * 1024
_CORE_SCRIPT_PATH = Path(__file__).with_name("_edit_file_core.py")
_CORE_SCRIPT_BYTES = _CORE_SCRIPT_PATH.read_bytes()

DESCRIPTION = """
Custom editing tool for viewing, creating and editing files
* State is persistent across command calls and discussions with the user
* If `path` is a file, `view` displays the result of applying `cat -n`. If `path` is a directory, `view` lists non-hidden files and directories up to 2 levels deep
* The `create` command cannot be used if the specified `path` already exists as a file
* If a `command` generates a long output, it will be truncated and marked with `<response clipped>`
* The `undo_edit` command will revert the last edit made to the file at `path`

Notes for using the `str_replace` command:
* The `old_str` parameter should match EXACTLY one or more consecutive lines from the original file. Be mindful of whitespaces!
* If the `old_str` parameter is not unique in the file, the replacement will not be performed. Make sure to include enough context in `old_str` to make it unique
* The `new_str` parameter should contain the edited lines that should replace the `old_str`
""".strip()  # noqa: E501

__all__ = [
    "DESCRIPTION",
    "EditFileTool",
    "EditFileToolConfig",
    "LINE_ENDING",
    "MAX_RESPONSE_LEN",
    "SNIPPET_LINES",
    "StrReplaceEditorArguments",
    "TRUNCATED_MESSAGE",
]


class StrReplaceEditorArguments(BaseModel):
    command: str = Field(
        description="The commands to run. Allowed options are: `view`, `create`, `str_replace`, `insert`, `undo_edit`.",  # noqa: E501
        json_schema_extra={"enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
    )
    path: str = Field(description="Absolute path to file or directory, e.g. `/testbed/file.py` or `/testbed`.")
    file_text: str = Field(
        default=None, description="Required parameter of `create` command, with the content of the file to be created."
    )
    old_str: str = Field(
        default=None,
        description="Required parameter of `str_replace` command containing the string in `path` to replace.",
    )
    new_str: str = Field(
        default=None,
        description="Optional parameter of `str_replace` command containing the new string (if not given, no string will be added). Required parameter of `insert` command containing the string to insert.",  # noqa: E501
    )
    insert_line: int = Field(
        default=None,
        description="Required parameter of `insert` command. The `new_str` will be inserted AFTER the line `insert_line` of `path`.",  # noqa: E501
    )
    view_range: list[int] | None = Field(
        default=None,
        description="Optional parameter of `view` command when `path` points to a file. If none is given, the full file is shown. If provided, the file will be shown in the indicated line number range, e.g. [11, 12] will show lines 11 and 12. Indexing at 1 to start. Setting `[start_line, -1]` shows all lines from `start_line` to the end of the file.",  # noqa: E501
    )

    @field_validator("view_range", mode="before")
    @classmethod
    def parse_json_view_range(cls, value: Any) -> Any:
        """Accept a JSON-encoded list emitted by an otherwise valid tool call."""
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value


class EditFileToolConfig(BaseModel):
    """Construction kwargs for ``str_replace_editor``."""

    enable_remote_execution: bool = Field(
        default=False,
        description=(
            "Upload the standalone editor script once during Tool.start() and execute "
            "each edit command in a single sandbox exec round trip."
        ),
    )
    remote_runtime_dir: str = Field(
        default=DEFAULT_RUNTIME_DIR,
        description="Directory inside the sandbox holding the uploaded editor script and replay markers.",
    )
    transport_retries: int = Field(
        default=1,
        ge=0,
        description="Number of idempotent retries on transient sandbox transport failures in remote mode.",
    )
    retry_backoff_s: float = Field(
        default=1.0,
        ge=0.0,
        description="Base backoff in seconds between idempotent retries in remote mode.",
    )

    model_config = ConfigDict(extra="forbid")


def _parse_remote_response(res: ExecResult) -> dict[str, Any] | None:
    if res.exit_code != 0 or not res.stdout:
        return None
    try:
        parsed = json.loads(res.stdout)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or "kind" not in parsed or "text" not in parsed:
        return None
    return parsed


def _is_missing_script_error(res: ExecResult, script_path: str) -> bool:
    """Whether python3 exited with code 2 before running because ``script_path`` was deleted."""
    if res.transport_error or res.exit_code != 2:
        return False
    err = res.stderr or ""
    err_lower = err.lower()
    return script_path in err and ("can't open file" in err_lower or "no such file or directory" in err_lower)


def _is_missing_python3_error(res: ExecResult) -> bool:
    """Whether a startup healthcheck failure means ``python3`` is unavailable rather than a transport drop."""
    if res.exit_code != 127:
        return False
    err = (res.stderr or "").lower()
    return "python3" in err and (
        "no such file or directory" in err or "executable file not found" in err or "not found" in err
    )


@register_tool("str_replace_editor")
class EditFileTool(Tool):
    name = "str_replace_editor"
    description = DESCRIPTION
    args_model = StrReplaceEditorArguments
    config_model = EditFileToolConfig

    config: EditFileToolConfig

    def __init__(self, sandbox: SandboxBackend, **kwargs: Any) -> None:
        super().__init__(sandbox, **kwargs)
        # remote path -> stack of previous contents (newest last); the editor's
        # undo state, kept here in the harness rather than inside the container.
        self._history: dict[str, list[str]] = defaultdict(list)
        self._instance_id: str = uuid.uuid4().hex[:12]
        self._remote_dir: str = posixpath.join(self.config.remote_runtime_dir, self._instance_id)
        self._remote_script_path: str = posixpath.join(self._remote_dir, "edit_file_core.py")
        self._remote_marker_dir: str = posixpath.join(self._remote_dir, "markers")
        self._remote_started: bool = False
        self._remote_available: bool = False
        self._remote_dir_created: bool = False
        self._prev_token: str | None = None

    # ----- lifecycle -----
    async def start(self) -> None:
        if not self.config.enable_remote_execution or self._remote_started:
            return
        self._remote_dir_created = True
        await self.sandbox.write_file(self._remote_script_path, _CORE_SCRIPT_BYTES)
        probe = await self.sandbox.exec(["python3", self._remote_script_path, "--healthcheck"])
        self._remote_started = True
        if probe.exit_code == 0 and not probe.transport_error:
            try:
                ok = isinstance(json.loads(probe.stdout), dict) and json.loads(probe.stdout).get("ok") is True
            except ValueError:
                ok = False
            if ok:
                self._remote_available = True
                return
        if probe.transport_error and not _is_missing_python3_error(probe):
            # Let Toolbox.__aenter__ retry transient startup failures cleanly;
            # keep _remote_dir_created=True so rollback close() cleans up the uploaded script.
            self._remote_started = False
            raise RuntimeError(
                f"str_replace_editor remote start failed (exit={probe.exit_code}): {probe.stderr.strip()}"
            )
        logger.warning(
            "str_replace_editor remote execution disabled for this sandbox: python3 healthcheck failed "
            "(exit=%s, stderr=%r); using host-side file operations.",
            probe.exit_code,
            probe.stderr.strip()[:160],
        )
        self._remote_available = False

    async def close(self) -> None:
        needs_cleanup = self._remote_started or self._remote_dir_created
        self._remote_started = False
        self._remote_available = False
        self._prev_token = None
        if not needs_cleanup:
            return
        try:
            res = await self.sandbox.exec(["rm", "-rf", self._remote_dir], timeout=10.0)
        except Exception:
            logger.debug("str_replace_editor failed to clean remote dir %r", self._remote_dir, exc_info=True)
            return
        if not res.transport_error and res.exit_code == 0:
            self._remote_dir_created = False
        else:
            logger.debug(
                "str_replace_editor failed to clean remote dir %r (exit=%s, transport_error=%s)",
                self._remote_dir,
                res.exit_code,
                res.transport_error,
            )

    # ----- host data-plane helpers -----
    @staticmethod
    async def _exists(sandbox: SandboxBackend, path: str) -> bool:
        return (await sandbox.exec(["test", "-e", path])).exit_code == 0

    @staticmethod
    async def _is_dir(sandbox: SandboxBackend, path: str) -> bool:
        return (await sandbox.exec(["test", "-d", path])).exit_code == 0

    @staticmethod
    async def _read(sandbox: SandboxBackend, path: str) -> str:
        """The text of the file as it is: tabs, line endings and the final newline are kept."""
        data = await sandbox.read_file(path)
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"The file `{path}` is not valid UTF-8 text.") from exc

    def _is_protected_remote_path(self, path: str) -> bool:
        """Fast lexical check blocking direct writes into this instance's remote runtime directory."""
        norm_target = posixpath.normpath(path)
        norm_dir = posixpath.normpath(self._remote_dir)
        return norm_target == norm_dir or norm_target.startswith(norm_dir + "/")

    # ----- dispatch -----
    async def run(self, args: dict[str, Any], *, timeout: float | None = None) -> ToolResult:
        # Edits are cheap (a read + write over the data plane); `timeout` is accepted for interface parity, unused.
        return ToolResult.from_text(await self._apply(args))

    async def _apply(self, args: dict[str, Any]) -> str:
        sandbox = self.sandbox
        try:
            parsed = StrReplaceEditorArguments(**args).model_dump()
        except ValidationError as exc:
            details = "; ".join(f"`{'.'.join(str(p) for p in err['loc'])}`: {err['msg']}" for err in exc.errors())
            return f"Invalid arguments for str_replace_editor: {details}"
        command = parsed.get("command")
        path = parsed.get("path")
        if not command:
            raise ToolError("Parameter `command` is required.")
        if not path:
            raise ToolError("Parameter `path` is required.")

        if self.config.enable_remote_execution:
            if command != "view" and self._is_protected_remote_path(path):
                raise ToolError(f"Refusing to modify protected str_replace_editor runtime path: `{path}`.")
            if not self._remote_started:
                await self.start()
            if self._remote_available:
                return await self._apply_remote(sandbox, command, path, parsed)
        return await self._apply_host(sandbox, command, path, parsed)

    # ----- remote 1-RTT path -----
    async def _exec_remote_once(self, sandbox: SandboxBackend, argv: list[str], *, retries: int) -> ExecResult:
        backoff_s = self.config.retry_backoff_s
        if isinstance(sandbox, Sandbox):
            return await sandbox.exec_idempotent(
                argv,
                retries=retries,
                backoff_s=backoff_s,
                is_valid=lambda res: (
                    _parse_remote_response(res) is not None or _is_missing_script_error(res, self._remote_script_path)
                ),
            )
        # Structural SandboxBackend mocks that do not subclass Sandbox.
        attempts = max(0, int(retries)) + 1
        last: ExecResult | None = None
        for attempt in range(attempts):
            last = await sandbox.exec(argv)
            if not last.transport_error and (
                _parse_remote_response(last) is not None or _is_missing_script_error(last, self._remote_script_path)
            ):
                return last
            if attempt < attempts - 1 and backoff_s > 0:
                await asyncio.sleep(backoff_s * (attempt + 1))
        assert last is not None
        return last

    async def _exec_remote(
        self, sandbox: SandboxBackend, argv: list[str], *, allow_reupload_after_retry: bool = False
    ) -> ExecResult:
        # Execute attempt 1 directly so we know for certain whether the helper vanished BEFORE
        # any ambiguous transport failure could have committed a mutation.
        first = await sandbox.exec(argv)
        if not first.transport_error and _parse_remote_response(first) is not None:
            return first
        if _is_missing_script_error(first, self._remote_script_path):
            # Agent wiped the runtime directory in an earlier turn (e.g. ``rm -rf /tmp/*``);
            # attempt 1 failed before python3 ran our script, so re-uploading once is provably safe.
            logger.warning(
                "str_replace_editor remote helper %r was removed; re-uploading once.",
                self._remote_script_path,
            )
            self._remote_dir_created = True
            await sandbox.write_file(self._remote_script_path, _CORE_SCRIPT_BYTES)
            return await self._exec_remote_once(sandbox, argv, retries=self.config.transport_retries)

        remaining_retries = max(0, int(self.config.transport_retries))
        if remaining_retries == 0:
            return first
        if self.config.retry_backoff_s > 0:
            await asyncio.sleep(self.config.retry_backoff_s)
        res = await self._exec_remote_once(sandbox, argv, retries=remaining_retries - 1)
        if _is_missing_script_error(res, self._remote_script_path):
            if allow_reupload_after_retry:
                logger.warning(
                    "str_replace_editor remote helper %r was removed during read-only retry; re-uploading once.",
                    self._remote_script_path,
                )
                self._remote_dir_created = True
                await sandbox.write_file(self._remote_script_path, _CORE_SCRIPT_BYTES)
                return await self._exec_remote_once(sandbox, argv, retries=self.config.transport_retries)
            raise RuntimeError(
                "str_replace_editor remote helper vanished after an ambiguous mutating attempt; "
                "refusing to resend without replay markers."
            )
        return res

    async def _apply_remote(self, sandbox: SandboxBackend, command: str, path: str, parsed: dict[str, Any]) -> str:
        if command not in ALLOWED_COMMANDS:
            return (
                f"Unrecognized command `{command}`. "
                "The allowed commands for the str_replace_editor are: "
                "`view`, `create`, `str_replace`, `insert`, `undo_edit`"
            )

        payload: dict[str, Any] = {
            "command": command,
            "path": path,
            "marker_dir": self._remote_marker_dir,
            "prev_token": self._prev_token,
            "protected_dir": self._remote_dir,
            "protected_script": self._remote_script_path,
        }
        token: str | None = None
        if command == "view":
            payload["view_range"] = parsed.get("view_range")
        else:
            token = uuid.uuid4().hex
            payload["token"] = token
            if command == "create":
                payload["file_text"] = parsed.get("file_text")
            elif command == "str_replace":
                payload["old_str"] = parsed.get("old_str")
                payload["new_str"] = parsed.get("new_str")
            elif command == "insert":
                payload["insert_line"] = parsed.get("insert_line")
                payload["new_str"] = parsed.get("new_str")
            elif command == "undo_edit":
                payload["undo_text"] = self._history[path][-1] if self._history.get(path) else None

        encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        if len(encoded) > _MAX_INLINE_PAYLOAD_BYTES:
            # Payload exceeds the safe single-exec argv cap; verify symlink/hardlink target before
            # routing cleanly to the host path (provably zero remote side effects).
            if command != "view":
                guard_check = await sandbox.exec(
                    [
                        "python3",
                        "-c",
                        (
                            "import os,sys;"
                            "p,d=sys.argv[1],sys.argv[2];"
                            "rp,rd=os.path.realpath(p),os.path.realpath(d);"
                            "hit=(os.path.commonpath([rp,rd])==rd or "
                            "(os.path.exists(p) and os.path.isdir(rd) and "
                            "any(os.path.isfile(os.path.join(rd,f)) and os.path.samefile(p,os.path.join(rd,f)) "
                            "for f in os.listdir(rd))));"
                            "print('1' if hit else '0')"
                        ),
                        path,
                        self._remote_dir,
                    ]
                )
                if guard_check.exit_code == 0 and guard_check.stdout.strip() == "1":
                    raise ToolError(f"Refusing to modify protected str_replace_editor runtime path: `{path}`.")
            return await self._apply_host(sandbox, command, path, parsed)

        res = await self._exec_remote(
            sandbox,
            ["python3", self._remote_script_path, encoded],
            allow_reupload_after_retry=(command == "view"),
        )
        resp = _parse_remote_response(res)
        if resp is None:
            # Never fall back to _apply_host after an ambiguous remote execution failure:
            # a mutating command may already have committed before the transport dropped.
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"remote str_replace_editor {command} {path!r} failed (exit={res.exit_code}): {detail}")

        kind = resp["kind"]
        text = str(resp["text"])
        if kind == "tool_error":
            raise ToolError(text)
        if kind == "runtime_error":
            raise RuntimeError(text)

        if resp.get("changed"):
            if command in ("create", "str_replace", "insert"):
                old_content = resp.get("old_content")
                self._history[path].append(old_content if isinstance(old_content, str) else "")
            elif command == "undo_edit" and self._history.get(path):
                self._history[path].pop()
            if token is not None:
                self._prev_token = token
        elif self._prev_token is not None:
            # Remote execution already pruned the previously acknowledged token.
            self._prev_token = None
        return text

    # ----- host multi-RTT path (default) -----
    async def _apply_host(self, sandbox: SandboxBackend, command: str, path: str, parsed: dict[str, Any]) -> str:
        invalid = await self._validate_path(command, sandbox, path)
        if invalid is not None:
            return invalid

        if command == "view":
            return await self._view(sandbox, path, parsed.get("view_range"))
        if command == "create":
            return await self._create(sandbox, path, parsed.get("file_text"))
        if command == "str_replace":
            return await self._str_replace(sandbox, path, parsed.get("old_str"), parsed.get("new_str"))
        if command == "insert":
            return await self._insert(sandbox, path, parsed.get("insert_line"), parsed.get("new_str"))
        if command == "undo_edit":
            return await self._undo_edit(sandbox, path)
        return (
            f"Unrecognized command `{command}`. "
            "The allowed commands for the str_replace_editor are: "
            "`view`, `create`, `str_replace`, `insert`, `undo_edit`"
        )

    async def _validate_path(self, command: str, sandbox: SandboxBackend, path: str) -> str | None:
        if command == "create" and path.endswith("/"):
            return f"The path `{path}` ends with `/`. The `create` command requires a file path."
        exists = await self._exists(sandbox, path)
        is_dir = await self._is_dir(sandbox, path) if exists else False
        return core.validate_path_state(command, path, exists=exists, is_dir=is_dir)

    async def _view(self, sandbox: SandboxBackend, path: str, view_range: list[int] | None) -> str:
        if await self._is_dir(sandbox, path):
            if view_range:
                return "The `view_range` parameter is not allowed when `path` points to a directory."
            res = await sandbox.exec(["find", path, "-maxdepth", "2", "-not", "-path", "*/.*"])
            if res.exit_code != 0:
                return f"Failed to list directory `{path}`: {res.stderr.strip()}"
            return (
                f"Here's the files and directories up to 2 levels deep in `{path}`, "
                f"excluding hidden items:\n{res.stdout}\n"
            )
        return core.format_view_file(path, await self._read(sandbox, path), view_range)

    async def _create(self, sandbox: SandboxBackend, path: str, file_text: str | None) -> str:
        if file_text is None:
            return "Parameter `file_text` is required for command: create"
        parent = os.path.dirname(path.rstrip("/")) or "/"
        if not await self._is_dir(sandbox, parent):
            return f"The parent directory {parent} does not exist. Please create it first."
        await sandbox.write_file(path, file_text)
        self._history[path].append("")
        return f"File created successfully at: {path}"

    async def _str_replace(self, sandbox: SandboxBackend, path: str, old_str: str | None, new_str: str | None) -> str:
        if not old_str:
            return "Parameter `old_str` is required for command: str_replace and must be a non-empty string."
        file_content = await self._read(sandbox, path)
        new_file_content, msg = core.compute_str_replace(path, file_content, old_str, new_str)
        if new_file_content is None:
            return msg
        await sandbox.write_file(path, new_file_content)
        self._history[path].append(file_content)
        return msg

    async def _insert(self, sandbox: SandboxBackend, path: str, insert_line: int | None, new_str: str | None) -> str:
        if insert_line is None:
            return "Parameter `insert_line` is required for command: insert"
        if new_str is None:
            return "Parameter `new_str` is required for command: insert"
        file_text = await self._read(sandbox, path)
        new_file, msg = core.compute_insert(path, file_text, insert_line, new_str)
        if new_file is None:
            return msg
        await sandbox.write_file(path, new_file)
        self._history[path].append(file_text)
        return msg

    async def _undo_edit(self, sandbox: SandboxBackend, path: str) -> str:
        if not self._history.get(path):
            return f"No edit history found for {path}."
        old_text = self._history[path][-1]
        await sandbox.write_file(path, old_text)
        self._history[path].pop()
        return core.format_undo_output(path, old_text)
