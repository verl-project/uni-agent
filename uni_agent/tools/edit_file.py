"""Host-side str_replace_editor with optional execution inside the sandbox."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from .base import Tool, ToolError, ToolResult, register_tool
from .runtime import edit_file as runtime
from .runtime.edit_file import MAX_RESPONSE_LEN as MAX_RESPONSE_LEN

if TYPE_CHECKING:
    from uni_agent.sandbox import SandboxBackend

logger = logging.getLogger(__name__)
_REMOTE_RESULT = TypeAdapter(runtime.EditResult)
_MAX_INLINE_BYTES = 48 * 1024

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
    enable_remote_execution: bool = Field(
        default=False, description="Upload the editor once and run it with python3 inside the sandbox."
    )
    model_config = ConfigDict(extra="forbid")


class _SandboxEditor(runtime.Editor):
    """Default host-side implementation using the provider's file API."""

    def __init__(self, sandbox: SandboxBackend) -> None:
        self.sandbox = sandbox

    async def _exists(self, path: str) -> bool:
        return (await self.sandbox.exec(["test", "-e", path])).exit_code == 0

    async def _is_dir(self, path: str) -> bool:
        return (await self.sandbox.exec(["test", "-d", path])).exit_code == 0

    async def _read_bytes(self, path: str) -> bytes:
        return await self.sandbox.read_file(path)

    async def _write(self, path: str, text: str, *, create: bool = False) -> None:
        await self.sandbox.write_file(path, text)

    async def _find(self, argv: list[str]) -> tuple[int, str, str]:
        res = await self.sandbox.exec(argv)
        return res.exit_code, res.stdout, res.stderr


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

        self._host = _SandboxEditor(sandbox)
        self._runtime_dir: str | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        if not self.config.enable_remote_execution:
            return
        async with self._lock:
            await self._ensure_runtime()

    async def _ensure_runtime(self) -> str:
        if self._runtime_dir is None:
            directory = f"/tmp/uni-agent-runtime-{uuid.uuid4().hex}"
            res = await self.sandbox.exec_shell(f"python3 -I -S --version && mkdir -m 700 {directory}")
            if res.exit_code != 0:
                raise RuntimeError(f"Cannot initialize remote editor: {res.stderr.strip()}")
            try:
                await self.sandbox.upload(runtime.__file__, f"{directory}/edit_file.py")
            except BaseException:
                await self._cleanup(directory)
                raise
            self._runtime_dir = directory
        return f"{self._runtime_dir}/edit_file.py"

    async def _cleanup(self, directory: str) -> None:
        try:
            res = await self.sandbox.exec(["rm", "-rf", directory])
            if res.exit_code != 0:
                logger.warning("Cannot remove editor runtime %s: %s", directory, res.stderr.strip())
        except Exception:
            logger.warning("Cannot remove editor runtime %s", directory, exc_info=True)

    async def close(self) -> None:
        async with self._lock:
            if self._runtime_dir is not None:
                await self._cleanup(self._runtime_dir)
                self._runtime_dir = None

    async def run(self, args: dict[str, Any], *, timeout: float | None = None) -> ToolResult:
        try:
            args = StrReplaceEditorArguments(**args).model_dump()
        except ValidationError as exc:
            details = "; ".join(f"`{'.'.join(str(p) for p in err['loc'])}`: {err['msg']}" for err in exc.errors())
            return ToolResult(text=f"Invalid arguments for str_replace_editor: {details}")
        command = args.get("command")
        path = args.get("path")
        if not command:
            raise ToolError("Parameter `command` is required.")
        if not path:
            raise ToolError("Parameter `path` is required.")

        async with self._lock:
            history = self._history.get(path)
            undo_text = history[-1] if command == "undo_edit" and history else None
            try:
                result = await self._execute(args, undo_text, timeout)
            except runtime.InvalidTextError as exc:
                raise ToolError(str(exc)) from exc
            if result.undone:
                self._history[path].pop()
            elif result.previous is not None:
                self._history[path].append(result.previous)
            return ToolResult(text=result.message)

    async def _execute(self, args: dict[str, Any], undo_text: str | None, timeout: float | None) -> runtime.EditResult:
        if not self.config.enable_remote_execution:
            return await self._host.apply(args, undo_text)

        request = json.dumps({"args": args, "undo_text": undo_text}, ensure_ascii=False).encode()
        payload = base64.b64encode(request).decode("ascii")
        # Bound the inline argv entry like Sandbox.write_file. Choose the execution
        # path before dispatch, since a missing reply can follow a successful write.
        if len(payload) > _MAX_INLINE_BYTES:
            return await self._host.apply(args, undo_text)

        script = await self._ensure_runtime()
        res = await self.sandbox.exec(["python3", "-I", "-S", script, payload], timeout=timeout)
        if res.exit_code != 0:
            raise RuntimeError(f"Remote editor failed (exit {res.exit_code}): {res.stderr.strip()}")
        try:
            reply = json.loads(res.stdout)
            if isinstance(reply, dict) and isinstance(reply.get("error"), str):
                raise ToolError(reply["error"])
            result = _REMOTE_RESULT.validate_python(reply)
        except ValueError as exc:
            raise RuntimeError("Invalid response from remote editor") from exc
        if result.undone and undo_text is None:
            raise RuntimeError("Unexpected undo response from remote editor")
        return result
