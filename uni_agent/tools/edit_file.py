"""``str_replace_editor``: view / create / edit files over the sandbox data plane.

A host-side file editor (view / create / str_replace / insert / undo_edit) with a
native 1-RTT execution path (``UNI_AGENT_EDIT_FILE_SINGLE_RTT=auto`` by default) that
automatically enables 1-RTT when the sandbox uses ``Sandbox``'s exec-based
``read_file`` / ``write_file`` floor (e.g., ``GKEAgentSandbox``), while leaving
providers with native file APIs (``Modal``, ``AgentDX``, ``LocalSandbox``, etc.) on
their native channels unless explicitly forced with ``UNI_AGENT_EDIT_FILE_SINGLE_RTT=1``.

On the 1-RTT path, 3-4 serial sandbox ``exec`` calls collapse to 1 round trip with
output, error, file-byte, and ``self._history`` parity. Mutating 1-RTT operations
(``str_replace``, ``insert``, ``create``) carry a per-call idempotency token, write to
a sibling temp file, record a completion marker under ``/tmp/.uni_agent_edit/``, and
commit via atomic rename (replacing the inode; hard-linked files fall back to in-place
write) under a per-token ``flock``. On transient transport-class failures (timeout,
dropped WebSocket, HTTP 5xx, or empty/truncated stdout), the same token is retried once
(``UNI_AGENT_EDIT_FILE_TRANSPORT_RETRIES``, ``UNI_AGENT_EDIT_FILE_RETRY_BACKOFF_S``) so
a committed edit is replayed rather than applied twice. Dead-sandbox errors
(``Handshake status 404``, ``container not found``) fail fast. Payloads exceeding
48 KiB or images without ``python3`` fall back cleanly to the multi-RTT path.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import re
import shlex
import uuid
import zlib
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from .base import Tool, ToolError, ToolResult, register_tool

if TYPE_CHECKING:
    from uni_agent.sandbox import SandboxBackend

logger = logging.getLogger(__name__)

SNIPPET_LINES = 4
LINE_ENDING = re.compile(r"\r\n|\r|\n")
MAX_RESPONSE_LEN = 16000
TRUNCATED_MESSAGE = (
    "<response clipped><NOTE>To save on context only part of this file has been shown to you. "
    "You should retry this tool after you have searched inside the file "
    "with `grep -n` in order to find the line numbers of what you are looking for.</NOTE>"
)

# Match sandbox/base.py's 48 KiB base64 chunk limit so inline argv entries stay
# well below Linux MAX_ARG_STRLEN (128 KiB). Larger payloads fall back to the
# multi-RTT path, which uses Sandbox.write_file's chunked staging.
_MAX_INLINE_B64_BYTES = 48 * 1024
_REMOTE_MARKER_DIR = "/tmp/.uni_agent_edit"

# Markers indicating the sandbox pod/container itself is gone: retrying cannot
# recover (subsequent steps and reward write-back fail the same way), so fail fast.
_DEAD_SANDBOX_MARKERS = ("handshake status 404", "container not found")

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

# Self-contained in-sandbox Python helper for 1-RTT str_replace and insert.
# Formatting and splice logic mirrors _as_lf / _file_lines / _splice / _make_output below.
_REMOTE_EDIT_PY = r"""
import base64, json, os, re, sys, zlib

SNIPPET_LINES = 4
LINE_ENDING = re.compile(r"\r\n|\r|\n")
MAX_RESPONSE_LEN = 16000
TRUNCATED_MESSAGE = (
    "<response clipped><NOTE>To save on context only part of this file has been shown to you. "
    "You should retry this tool after you have searched inside the file "
    "with `grep -n` in order to find the line numbers of what you are looking for.</NOTE>"
)

def _as_lf(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")

def _file_lines(text):
    lines = LINE_ENDING.split(text)
    if lines[-1] == "":
        lines.pop()
    return lines

def _splice(raw, start, start_line, old, new):
    if "\r" not in raw:
        return raw[:start] + new + raw[start + len(old) :]
    endings = LINE_ENDING.findall(raw)
    matched = endings[start_line : start_line + old.count("\n")]
    raw_start = start + endings[:start_line].count("\r\n")
    raw_end = raw_start + len(old) + matched.count("\r\n")
    local_ending = matched[-1] if matched else endings[max(0, start_line - 1)]
    first, *remaining = new.split("\n")
    parts = [raw[:raw_start], first]
    for index, line in enumerate(remaining):
        ending = matched[index] if index < len(matched) else local_ending
        parts.extend((ending, line))
    parts.append(raw[raw_end:])
    chunks = []
    for part in filter(None, parts):
        if chunks and chunks[-1].endswith("\r") and part.startswith("\n"):
            chunks.append("\n")
        chunks.append(part)
    return "".join(chunks)

def _make_output(lines, file_descriptor, init_line=1):
    content = "\n".join(lines)
    if len(content) > MAX_RESPONSE_LEN:
        lines = (content[:MAX_RESPONSE_LEN] + TRUNCATED_MESSAGE).split("\n")
    numbered = "".join(f"{i:6}\t{line}\n" for i, line in enumerate(lines, init_line))
    return f"Here's the result of running `cat -n` on {file_descriptor}:\n{numbered}"

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=True))
    sys.exit(0)

req = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
cmd = req["cmd"]
path = req["path"]

# Per-token idempotency guard: a retry with the same token after a transport failure
# serializes on a per-token flock (released by the kernel if the earlier process died)
# and replays the recorded result instead of applying the edit twice. The marker stays
# after emit() in case the response is lost on the wire before reaching the client,
# and is pruned on the next edit via prev_token once the client has received the reply.
tok = req.get("token")
prev_tok = req.get("prev_token")
marker = None
if prev_tok:
    for _ext in (".json", ".lock", ".create"):
        try:
            os.unlink(os.path.join("/tmp/.uni_agent_edit", prev_tok + _ext))
        except OSError:
            pass
if tok:
    import fcntl, hashlib, stat
    _marker_dir = "/tmp/.uni_agent_edit"
    os.makedirs(_marker_dir, exist_ok=True)
    _lock_fd = os.open(os.path.join(_marker_dir, tok + ".lock"), os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(_lock_fd, fcntl.LOCK_EX)
    marker = os.path.join(_marker_dir, tok + ".json")

    def _sha(b):
        return hashlib.sha256(b).hexdigest()

    if os.path.exists(marker):
        with open(marker) as f:
            rec = json.load(f)
        try:
            with open(rec["real"], "rb") as f:
                cur = _sha(f.read())
        except OSError:
            cur = None
        if cur == rec["new_sha"]:
            out = dict(rec["result"])
            out["replayed"] = True
            emit(out)
        if cur != rec["old_sha"]:
            emit({"runtime_error": f"write_file {path!r} failed: edit replay found unexpected file state"})
        os.unlink(marker)  # earlier attempt died between marker and rename: file untouched, redo below

def _commit(new_bytes, raw_bytes, result):
    if not tok:
        with open(path, "wb") as f:
            f.write(new_bytes)
        return
    real = os.path.realpath(path)
    tmp = os.path.join(os.path.dirname(real), "." + os.path.basename(real) + ".ua-edit-" + tok + ".tmp")
    atomic = False
    try:
        st = os.stat(real)
        if st.st_nlink == 1:
            with open(tmp, "wb") as f:
                f.write(new_bytes)
            os.chmod(tmp, stat.S_IMODE(st.st_mode))
            try:
                os.chown(tmp, st.st_uid, st.st_gid)
            except OSError:
                pass
            atomic = True
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    rec = {"real": real, "old_sha": _sha(raw_bytes), "new_sha": _sha(new_bytes), "result": result}
    with open(marker + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(marker + ".tmp", marker)
    try:
        if atomic:
            os.replace(tmp, real)
        else:
            with open(path, "wb") as f:
                f.write(new_bytes)
    except Exception:
        for p_clean in (marker, tmp if atomic else None):
            if p_clean:
                try:
                    os.unlink(p_clean)
                except OSError:
                    pass
        raise

if not os.path.exists(path):
    emit({"msg": f"The path `{path}` does not exist. Please provide a valid path.", "edited": False})
if os.path.isdir(path):
    emit({
        "msg": f"The path `{path}` is a directory and only the `view` command can be used on directories",
        "edited": False,
    })

if cmd == "str_replace":
    old_str = req.get("old_str")
    new_str = req.get("new_str")
    if not old_str:
        emit({
            "msg": "Parameter `old_str` is required for command: str_replace and must be a non-empty string.",
            "edited": False,
        })
    try:
        with open(path, "rb") as f:
            raw_bytes = f.read()
    except Exception as exc:
        emit({"runtime_error": f"read_file {path!r} failed: {exc}"})
    try:
        file_content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        emit({"tool_error": f"The file `{path}` is not valid UTF-8 text."})
    displayed = _as_lf(file_content)
    target = _as_lf(old_str)
    replacement = _as_lf(new_str or "")
    start = displayed.find(target)
    if start == -1:
        message = f"No replacement was performed, old_str `{old_str}` did not appear verbatim in {path}."
        if target.expandtabs() in displayed.expandtabs():
            message += (
                " It does match when tabs are expanded to spaces, so the tabs and spaces in old_str "
                "differ from those in the file. Use the same whitespace as in the file."
            )
        emit({"msg": message, "edited": False})
    replacement_line = displayed.count("\n", 0, start)
    second = displayed.find(target, start + 1)
    if second != -1:
        second_line = replacement_line + displayed.count("\n", start, second)
        emit({
            "msg": (
                f"No replacement was performed. Multiple occurrences of old_str `{old_str}` "
                f"(first two start on lines {replacement_line + 1} and {second_line + 1}). Please ensure it is unique"
            ),
            "edited": False,
        })
    if replacement == target:
        emit({
            "msg": f"No replacement was performed, old_str `{old_str}` is the same as new_str `{new_str}`.",
            "edited": False,
        })
    new_file_content = _splice(file_content, start, replacement_line, target, replacement)
    start_line = max(1, replacement_line + 1 - SNIPPET_LINES)
    end_line = replacement_line + 1 + SNIPPET_LINES + replacement.count("\n")
    snippet = _file_lines(new_file_content)[start_line - 1 : end_line]
    success_msg = f"The file {path} has been edited. "
    success_msg += _make_output(snippet, f"a snippet of {path}", start_line)
    success_msg += "Review the changes and make sure they are as expected. Edit the file again if necessary."
    old_gz_b64 = base64.b64encode(zlib.compress(raw_bytes, level=1)).decode("ascii")
    result = {"msg": success_msg, "edited": True, "old_gz_b64": old_gz_b64}
    try:
        _commit(new_file_content.encode("utf-8"), raw_bytes, result)
    except Exception as exc:
        emit({"runtime_error": f"write_file {path!r} failed: {exc}"})
    emit(result)

elif cmd == "insert":
    insert_line = req.get("insert_line")
    new_str = req.get("new_str")
    if insert_line is None:
        emit({"msg": "Parameter `insert_line` is required for command: insert", "edited": False})
    if new_str is None:
        emit({"msg": "Parameter `new_str` is required for command: insert", "edited": False})
    try:
        with open(path, "rb") as f:
            raw_bytes = f.read()
    except Exception as exc:
        emit({"runtime_error": f"read_file {path!r} failed: {exc}"})
    try:
        file_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        emit({"tool_error": f"The file `{path}` is not valid UTF-8 text."})
    file_lines = _file_lines(file_text)
    n_lines = len(file_lines)
    if insert_line < 0 or insert_line > n_lines:
        emit({
            "msg": (
                f"Invalid `insert_line` parameter: {insert_line}. "
                f"It should be within the range of lines of the file: {[0, n_lines]}"
            ),
            "edited": False,
        })
    inserted = _as_lf(new_str)
    addition = inserted + "\n"
    preceding_breaks = insert_line
    if insert_line == n_lines and file_text and not file_text.endswith(("\r", "\n")):
        preceding_breaks -= 1
        addition = "\n" + addition
    start = sum(map(len, file_lines[:insert_line])) + preceding_breaks
    new_file = _splice(file_text, start, preceding_breaks, "", addition)
    snippet_start = max(0, insert_line - SNIPPET_LINES)
    snippet = (
        file_lines[snippet_start:insert_line]
        + inserted.split("\n")
        + file_lines[insert_line : insert_line + SNIPPET_LINES]
    )
    success_msg = f"The file {path} has been edited. "
    success_msg += _make_output(snippet, "a snippet of the edited file", snippet_start + 1)
    success_msg += (
        "Review the changes and make sure they are as expected (correct indentation, no duplicate lines, etc). "
        "Edit the file again if necessary."
    )
    old_gz_b64 = base64.b64encode(zlib.compress(raw_bytes, level=1)).decode("ascii")
    result = {"msg": success_msg, "edited": True, "old_gz_b64": old_gz_b64}
    try:
        _commit(new_file.encode("utf-8"), raw_bytes, result)
    except Exception as exc:
        emit({"runtime_error": f"write_file {path!r} failed: {exc}"})
    emit(result)
""".strip()


def _uses_exec_file_floor(sandbox: SandboxBackend) -> bool:
    """True when ``sandbox`` inherits ``Sandbox``'s exec-based ``read_file`` and ``write_file`` floor."""
    from uni_agent.sandbox.base import Sandbox

    return (
        isinstance(sandbox, Sandbox)
        and type(sandbox).read_file is Sandbox.read_file
        and type(sandbox).write_file is Sandbox.write_file
    )


def _single_rtt_enabled(sandbox: SandboxBackend) -> bool:
    raw = os.environ.get("UNI_AGENT_EDIT_FILE_SINGLE_RTT")
    if raw is None or not raw.strip() or raw.strip().lower() == "auto":
        return _uses_exec_file_floor(sandbox)
    return raw.strip().lower() not in ("0", "false", "no")


def _transport_retries() -> int:
    try:
        return max(0, int(os.environ.get("UNI_AGENT_EDIT_FILE_TRANSPORT_RETRIES", "1")))
    except ValueError:
        return 1


def _retry_backoff_s() -> float:
    try:
        return max(0.0, float(os.environ.get("UNI_AGENT_EDIT_FILE_RETRY_BACKOFF_S", "1.0")))
    except ValueError:
        return 1.0


def _binary_failed_to_start(res: Any, binary: str) -> bool:
    """True only when remote ``binary`` never launched (exit 126/127 and stderr mentions it)."""
    return res.exit_code in (126, 127) and binary in (res.stderr or "").lower()


def _python3_failed_to_start(res: Any) -> bool:
    """True only when remote ``python3`` never launched (exit 126/127 and stderr mentions python3)."""
    return _binary_failed_to_start(res, "python3")


def _is_transport_failure(res: Any) -> bool:
    """True for exec results that ``Sandbox.exec`` maps from transport/timeout failures.

    ``Sandbox.exec`` maps timeouts to ``exit_code == -1`` and non-fatal provider exceptions
    (dropped WebSockets, HTTP 5xx handshakes, kubelet exec-start errors) to ``exit_code == 127``.
    """
    if res.exit_code == -1:
        return True
    return res.exit_code == 127 and not _python3_failed_to_start(res)


def _sandbox_looks_dead(res: Any) -> bool:
    err = (res.stderr or "").lower()
    return any(marker in err for marker in _DEAD_SANDBOX_MARKERS)


def _should_retry_transport(res: Any, attempt: int) -> bool:
    return attempt < _transport_retries() and _is_transport_failure(res) and not _sandbox_looks_dead(res)


async def _retry_pause(op: str, path: str, res: Any, attempt: int) -> None:
    logger.warning(
        "str_replace_editor: %s(%r) transport failure exit_code=%s stderr=%r; retry %d/%d",
        op,
        path,
        res.exit_code,
        (res.stderr or "")[:200],
        attempt + 1,
        _transport_retries(),
    )
    backoff = _retry_backoff_s()
    if backoff > 0:
        await asyncio.sleep(backoff)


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


def _as_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _file_lines(text: str) -> list[str]:
    """A terminator ends its line. Consecutive terminators preserve real blank lines."""
    lines = LINE_ENDING.split(text)
    if lines[-1] == "":
        lines.pop()
    return lines


def _splice(raw: str, start: int, start_line: int, old: str, new: str) -> str:
    """Apply an edit located in the LF view to the original text. All offsets are zero-based."""
    if "\r" not in raw:
        return raw[:start] + new + raw[start + len(old) :]

    # Each CRLF occupies one more character on disk than in the view.
    endings = LINE_ENDING.findall(raw)
    matched = endings[start_line : start_line + old.count("\n")]
    raw_start = start + endings[:start_line].count("\r\n")
    raw_end = raw_start + len(old) + matched.count("\r\n")

    # Reuse each matched separator in order. Extra breaks repeat the last one,
    # or inherit the preceding line's ending (the first ending at start of file).
    local_ending = matched[-1] if matched else endings[max(0, start_line - 1)]
    first, *remaining = new.split("\n")
    parts = [raw[:raw_start], first]
    for index, line in enumerate(remaining):
        ending = matched[index] if index < len(matched) else local_ending
        parts.extend((ending, line))
    parts.append(raw[raw_end:])

    chunks: list[str] = []
    for part in filter(None, parts):
        # A bare CR and an LF brought together by the edit must still mean two breaks.
        if chunks and chunks[-1].endswith("\r") and part.startswith("\n"):
            chunks.append("\n")
        chunks.append(part)
    return "".join(chunks)


def _make_output(lines: list[str], file_descriptor: str, init_line: int = 1) -> str:
    """``cat -n`` style numbering (1-based ``init_line``), truncated if huge.

    Show LF, CRLF and CR as logical line breaks, preserving tabs and spaces for matching.
    """
    content = "\n".join(lines)
    if len(content) > MAX_RESPONSE_LEN:
        lines = (content[:MAX_RESPONSE_LEN] + TRUNCATED_MESSAGE).split("\n")
    numbered = "".join(f"{i:6}\t{line}\n" for i, line in enumerate(lines, init_line))
    return f"Here's the result of running `cat -n` on {file_descriptor}:\n{numbered}"


def _format_view_output(path: str, text: str, view_range: list[int] | None) -> str:
    file_lines = _file_lines(text)
    init_line = 1
    if view_range:
        if len(view_range) != 2 or not all(isinstance(i, int) for i in view_range):
            return "Invalid `view_range`. It should be a list of two integers."
        n_lines = len(file_lines)
        if not n_lines:
            return f"Invalid `view_range`: {view_range}. The file is empty."
        init_line, final_line = view_range
        if init_line < 1 or init_line > n_lines:
            return (
                f"Invalid `view_range`: {view_range}. Its first element `{init_line}` should be "
                f"within the range of lines of the file: {[1, n_lines]}"
            )
        if final_line > n_lines:
            return (
                f"Invalid `view_range`: {view_range}. Its second element `{final_line}` should be "
                f"smaller than the number of lines in the file: `{n_lines}`"
            )
        if final_line != -1 and final_line < init_line:
            return (
                f"Invalid `view_range`: {view_range}. Its second element `{final_line}` should be "
                f"larger or equal than its first `{init_line}`"
            )
        final_line = n_lines if final_line == -1 else final_line
        file_lines = file_lines[init_line - 1 : final_line]

    return _make_output(file_lines, str(path), init_line=init_line)


@register_tool("str_replace_editor")
class EditFileTool(Tool):
    name = "str_replace_editor"
    description = DESCRIPTION
    args_model = StrReplaceEditorArguments

    def __init__(self, sandbox: SandboxBackend, **kwargs: Any) -> None:
        super().__init__(sandbox, **kwargs)
        # remote path -> stack of previous contents (newest last); the editor's
        # undo state, kept here in the harness rather than inside the container.
        self._history: dict[str, list[str]] = defaultdict(list)
        self._last_edit_token: str | None = None

    # ----- data-plane helpers -----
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

    # ----- dispatch -----
    async def run(self, args: dict[str, Any], *, timeout: float | None = None) -> ToolResult:
        # Edits are cheap (a read + write over the data plane); `timeout` is accepted for interface parity, unused.
        return ToolResult(text=await self._apply(args))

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

        if _single_rtt_enabled(sandbox):
            return await self._apply_single_rtt(sandbox, command, path, parsed)
        return await self._apply_multi_rtt(sandbox, command, path, parsed)

    async def _apply_multi_rtt(self, sandbox: SandboxBackend, command: str, path: str, parsed: dict[str, Any]) -> str:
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

    # ----- 1-RTT fast paths -----
    async def _apply_single_rtt(self, sandbox: SandboxBackend, command: str, path: str, parsed: dict[str, Any]) -> str:
        if command == "view":
            return await self._view_single_rtt(sandbox, path, parsed)
        if command == "create":
            return await self._create_single_rtt(sandbox, path, parsed)
        if command in ("str_replace", "insert"):
            return await self._edit_single_rtt(sandbox, command, path, parsed)
        if command == "undo_edit":
            return await self._undo_edit_single_rtt(sandbox, path, parsed)
        return await self._apply_multi_rtt(sandbox, command, path, parsed)

    async def _view_single_rtt(self, sandbox: SandboxBackend, path: str, parsed: dict[str, Any]) -> str:
        view_range = parsed.get("view_range")
        q = shlex.quote(path)
        has_range = "1" if view_range else "0"
        script = (
            f"p={q}; "
            'if [ ! -e "$p" ]; then exit 40; fi; '
            'if [ -d "$p" ]; then '
            f"if [ {has_range} = 1 ]; then exit 41; fi; "
            "find \"$p\" -maxdepth 2 -not -path '*/.*'; rc=$?; "
            'if [ "$rc" -ne 0 ]; then exit 42; fi; exit 43; '
            "fi; "
            'base64 "$p"'
        )
        res = await sandbox.exec_shell(script)
        if res.exit_code == 40:
            return f"The path `{path}` does not exist. Please provide a valid path."
        if res.exit_code == 41:
            return "The `view_range` parameter is not allowed when `path` points to a directory."
        if res.exit_code == 42:
            return f"Failed to list directory `{path}`: {res.stderr.strip()}"
        if res.exit_code == 43:
            return (
                f"Here's the files and directories up to 2 levels deep in `{path}`, "
                f"excluding hidden items:\n{res.stdout}\n"
            )
        if res.exit_code != 0:
            if _sandbox_looks_dead(res):
                raise RuntimeError(f"read_file {path!r} failed: {(res.stderr or '').strip()}")
            logger.warning(
                "str_replace_editor: view(%r) unexpected exit_code=%s stderr=%r; retrying via multi-RTT",
                path,
                res.exit_code,
                (res.stderr or "")[:160],
            )
            return await self._apply_multi_rtt(sandbox, "view", path, parsed)
        try:
            raw_bytes = base64.b64decode(res.stdout)
        except (binascii.Error, ValueError) as exc:
            logger.warning(
                "str_replace_editor: view(%r) malformed base64 (%r); retrying via multi-RTT",
                path,
                exc,
            )
            return await self._apply_multi_rtt(sandbox, "view", path, parsed)
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"The file `{path}` is not valid UTF-8 text.") from exc
        return _format_view_output(path, text, view_range)

    async def _create_single_rtt(self, sandbox: SandboxBackend, path: str, parsed: dict[str, Any]) -> str:
        if path.endswith("/"):
            return f"The path `{path}` ends with `/`. The `create` command requires a file path."
        file_text = parsed.get("file_text")
        q = shlex.quote(path)
        if file_text is None:
            res = await sandbox.exec_shell(f"if [ -e {q} ]; then exit 40; fi; exit 0")
            if res.exit_code == 40:
                return f"File already exists at: `{path}`. Cannot overwrite files using command `create`."
            if res.exit_code == 0:
                return "Parameter `file_text` is required for command: create"
            if _sandbox_looks_dead(res):
                raise RuntimeError(f"create {path!r} failed: {(res.stderr or '').strip()}")
            return await self._apply_multi_rtt(sandbox, "create", path, parsed)

        parent = os.path.dirname(path.rstrip("/")) or "/"
        tmp_dir = os.path.dirname(path.rstrip("/")) or "."
        b64 = base64.b64encode(file_text.encode("utf-8")).decode("ascii")
        if len(b64) > _MAX_INLINE_B64_BYTES:
            return await self._apply_multi_rtt(sandbox, "create", path, parsed)

        # Token-guarded create: decode into a hidden sibling temp file, drop a per-token marker, then rename.
        # A same-token retry exits 44 ("already created by us") iff marker AND file exist, so a transport
        # failure after the rename replays success instead of reporting "File already exists".
        tok = uuid.uuid4().hex
        m = shlex.quote(f"{_REMOTE_MARKER_DIR}/{tok}.create")
        qp = shlex.quote(parent)
        qtd = shlex.quote(tmp_dir)
        prev_clean = ""
        if self._last_edit_token:
            prev_base = shlex.quote(f"{_REMOTE_MARKER_DIR}/{self._last_edit_token}")
            prev_clean = f"rm -f {prev_base}.json {prev_base}.lock {prev_base}.create; "
        script = (
            f'{prev_clean}p={q}; par={qp}; td={qtd}; m={m}; t="$td/.ua-edit-{tok}.tmp"; '
            'if [ -e "$m" ] && [ -e "$p" ]; then rm -f "$t"; exit 44; fi; '
            'rm -f "$m"; '
            'if [ -e "$p" ]; then exit 40; fi; '
            'if [ ! -d "$par" ]; then exit 41; fi; '
            f"mkdir -p {shlex.quote(_REMOTE_MARKER_DIR)} && "
            f'{{ printf %s {shlex.quote(b64)} | base64 -d > "$t" && : > "$m" && mv -f "$t" "$p"; }} || '
            '{ rc=$?; rm -f "$t" "$m"; exit "$rc"; }'
        )
        attempt = 0
        while True:
            res = await sandbox.exec_shell(script)
            if _binary_failed_to_start(res, "base64") or not _should_retry_transport(res, attempt):
                break
            await _retry_pause("create", path, res, attempt)
            attempt += 1

        if res.exit_code == 40:
            return f"File already exists at: `{path}`. Cannot overwrite files using command `create`."
        if res.exit_code == 41:
            return f"The parent directory {parent} does not exist. Please create it first."
        if res.exit_code == 44:
            logger.warning("str_replace_editor: create(%r) replayed after transport retry", path)
        elif res.exit_code != 0:
            if attempt == 0 and not _sandbox_looks_dead(res):
                probe = await sandbox.exec(["test", "-e", path])
                if probe.exit_code == 1:
                    logger.warning(
                        "str_replace_editor: create(%r) unexpected exit_code=%s and file confirmed absent; "
                        "retrying via multi-RTT",
                        path,
                        res.exit_code,
                    )
                    return await self._apply_multi_rtt(sandbox, "create", path, parsed)
            raise RuntimeError(f"write_file {path!r} failed: {(res.stderr or '').strip()}")
        self._last_edit_token = tok
        self._history[path].append("")
        return f"File created successfully at: {path}"

    async def _edit_single_rtt(self, sandbox: SandboxBackend, command: str, path: str, parsed: dict[str, Any]) -> str:
        tok = uuid.uuid4().hex
        payload = {
            "cmd": command,
            "path": path,
            "old_str": parsed.get("old_str"),
            "new_str": parsed.get("new_str"),
            "insert_line": parsed.get("insert_line"),
            "token": tok,
            "prev_token": self._last_edit_token,
        }
        payload_b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        if len(payload_b64) > _MAX_INLINE_B64_BYTES:
            return await self._apply_multi_rtt(sandbox, command, path, parsed)

        attempt = 0
        while True:
            res = await sandbox.exec(["python3", "-c", _REMOTE_EDIT_PY, payload_b64])
            out: dict[str, Any] | None = None
            malformed: str | None = None
            if res.exit_code == 0 and res.stdout:
                try:
                    decoded = json.loads(res.stdout)
                except json.JSONDecodeError as exc:
                    malformed = f"returned malformed JSON: {exc}"
                else:
                    if isinstance(decoded, dict):
                        out = decoded
                    else:
                        malformed = "returned non-dict payload"
            elif res.exit_code == 0:
                malformed = "returned malformed JSON: empty stdout"
            if out is not None:
                break
            if _python3_failed_to_start(res):
                # python3 never started in any attempt, so nothing was applied and multi-RTT is safe.
                logger.warning(
                    "str_replace_editor: %s(%r) remote python3 unavailable (exit=%s stderr=%r); "
                    "falling back to multi-RTT",
                    command,
                    path,
                    res.exit_code,
                    (res.stderr or "")[:160],
                )
                return await self._apply_multi_rtt(sandbox, command, path, parsed)
            # exit 0 with empty/truncated stdout means output was lost on the wire: same-token replay is safe.
            retryable = _should_retry_transport(res, attempt) or (
                malformed is not None and attempt < _transport_retries()
            )
            if not retryable:
                if malformed is not None:
                    raise RuntimeError(f"write_file {path!r} failed: single-RTT {command} {malformed}")
                raise RuntimeError(
                    f"write_file {path!r} failed (single-RTT {command} exit_code={res.exit_code}): "
                    f"{(res.stderr or '').strip()}"
                )
            await _retry_pause(command, path, res, attempt)
            attempt += 1

        if "tool_error" in out:
            raise ToolError(out["tool_error"])
        if "runtime_error" in out:
            raise RuntimeError(out["runtime_error"])
        self._last_edit_token = tok
        if out.get("replayed"):
            logger.warning("str_replace_editor: %s(%r) replayed recorded result after transport retry", command, path)
        if out.get("edited"):
            old_text = zlib.decompress(base64.b64decode(out["old_gz_b64"])).decode("utf-8")
            self._history[path].append(old_text)
        return str(out["msg"])

    async def _undo_edit_single_rtt(self, sandbox: SandboxBackend, path: str, parsed: dict[str, Any]) -> str:
        q = shlex.quote(path)
        hist = self._history.get(path)
        if not hist:
            res = await sandbox.exec_shell(
                f'p={q}; if [ ! -e "$p" ]; then exit 40; fi; if [ -d "$p" ]; then exit 41; fi; exit 0'
            )
            if res.exit_code == 40:
                return f"The path `{path}` does not exist. Please provide a valid path."
            if res.exit_code == 41:
                return f"The path `{path}` is a directory and only the `view` command can be used on directories"
            if res.exit_code == 0:
                return f"No edit history found for {path}."
            if _sandbox_looks_dead(res):
                raise RuntimeError(f"undo_edit {path!r} failed: {(res.stderr or '').strip()}")
            logger.warning(
                "str_replace_editor: undo_edit(%r, empty history) unexpected exit_code=%s; retrying via multi-RTT",
                path,
                res.exit_code,
            )
            return await self._apply_multi_rtt(sandbox, "undo_edit", path, parsed)

        old_text = hist[-1]
        b64 = base64.b64encode(old_text.encode("utf-8")).decode("ascii")
        if len(b64) > _MAX_INLINE_B64_BYTES:
            return await self._apply_multi_rtt(sandbox, "undo_edit", path, parsed)

        script = (
            f"p={q}; "
            'if [ ! -e "$p" ]; then exit 40; fi; '
            'if [ -d "$p" ]; then exit 41; fi; '
            f'printf %s {shlex.quote(b64)} | base64 -d > "$p"'
        )
        res = await sandbox.exec_shell(script)
        if res.exit_code == 40:
            return f"The path `{path}` does not exist. Please provide a valid path."
        if res.exit_code == 41:
            return f"The path `{path}` is a directory and only the `view` command can be used on directories"
        if res.exit_code != 0:
            if _sandbox_looks_dead(res):
                raise RuntimeError(f"undo_edit {path!r} failed: {(res.stderr or '').strip()}")
            logger.warning(
                "str_replace_editor: undo_edit(%r) unexpected exit_code=%s stderr=%r; retrying via multi-RTT",
                path,
                res.exit_code,
                (res.stderr or "")[:160],
            )
            return await self._apply_multi_rtt(sandbox, "undo_edit", path, parsed)
        self._history[path].pop()
        return f"Last edit to {path} undone successfully. {_make_output(_file_lines(old_text), str(path))}"

    async def _validate_path(self, command: str, sandbox: SandboxBackend, path: str) -> str | None:
        if command == "create" and path.endswith("/"):
            return f"The path `{path}` ends with `/`. The `create` command requires a file path."
        exists = await self._exists(sandbox, path)
        is_dir = await self._is_dir(sandbox, path) if exists else False
        if not exists and command != "create":
            return f"The path `{path}` does not exist. Please provide a valid path."
        if exists and command == "create":
            return f"File already exists at: `{path}`. Cannot overwrite files using command `create`."
        if is_dir and command != "view":
            return f"The path `{path}` is a directory and only the `view` command can be used on directories"
        return None

    # ----- multi-RTT commands (fallback / UNI_AGENT_EDIT_FILE_SINGLE_RTT=0) -----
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

        return _format_view_output(path, await self._read(sandbox, path), view_range)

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
        displayed = _as_lf(file_content)
        target = _as_lf(old_str)
        replacement = _as_lf(new_str or "")
        start = displayed.find(target)
        if start == -1:
            message = f"No replacement was performed, old_str `{old_str}` did not appear verbatim in {path}."
            if target.expandtabs() in displayed.expandtabs():
                message += (
                    " It does match when tabs are expanded to spaces, so the tabs and spaces in old_str "
                    "differ from those in the file. Use the same whitespace as in the file."
                )
            return message
        replacement_line = displayed.count("\n", 0, start)
        second = displayed.find(target, start + 1)
        if second != -1:
            second_line = replacement_line + displayed.count("\n", start, second)
            return (
                f"No replacement was performed. Multiple occurrences of old_str `{old_str}` "
                f"(first two start on lines {replacement_line + 1} and {second_line + 1}). Please ensure it is unique"
            )
        if replacement == target:
            return f"No replacement was performed, old_str `{old_str}` is the same as new_str `{new_str}`."

        new_file_content = _splice(file_content, start, replacement_line, target, replacement)
        await sandbox.write_file(path, new_file_content)
        self._history[path].append(file_content)

        start_line = max(1, replacement_line + 1 - SNIPPET_LINES)
        end_line = replacement_line + 1 + SNIPPET_LINES + replacement.count("\n")
        snippet = _file_lines(new_file_content)[start_line - 1 : end_line]

        success_msg = f"The file {path} has been edited. "
        success_msg += _make_output(snippet, f"a snippet of {path}", start_line)
        success_msg += "Review the changes and make sure they are as expected. Edit the file again if necessary."
        return success_msg

    async def _insert(self, sandbox: SandboxBackend, path: str, insert_line: int | None, new_str: str | None) -> str:
        if insert_line is None:
            return "Parameter `insert_line` is required for command: insert"
        if new_str is None:
            return "Parameter `new_str` is required for command: insert"

        file_text = await self._read(sandbox, path)
        file_lines = _file_lines(file_text)
        n_lines = len(file_lines)

        if insert_line < 0 or insert_line > n_lines:
            return (
                f"Invalid `insert_line` parameter: {insert_line}. "
                f"It should be within the range of lines of the file: {[0, n_lines]}"
            )

        inserted = _as_lf(new_str)
        addition = inserted + "\n"
        preceding_breaks = insert_line
        if insert_line == n_lines and file_text and not file_text.endswith(("\r", "\n")):
            # The original last line needs a terminator before the first inserted line.
            preceding_breaks -= 1
            addition = "\n" + addition
        start = sum(map(len, file_lines[:insert_line])) + preceding_breaks
        new_file = _splice(file_text, start, preceding_breaks, "", addition)
        await sandbox.write_file(path, new_file)
        self._history[path].append(file_text)

        snippet_start = max(0, insert_line - SNIPPET_LINES)
        snippet = (
            file_lines[snippet_start:insert_line]
            + inserted.split("\n")
            + file_lines[insert_line : insert_line + SNIPPET_LINES]
        )
        success_msg = f"The file {path} has been edited. "
        success_msg += _make_output(
            snippet,
            "a snippet of the edited file",
            snippet_start + 1,
        )
        success_msg += (
            "Review the changes and make sure they are as expected (correct indentation, no duplicate lines, etc). "
            "Edit the file again if necessary."
        )
        return success_msg

    async def _undo_edit(self, sandbox: SandboxBackend, path: str) -> str:
        if not self._history.get(path):
            return f"No edit history found for {path}."
        old_text = self._history[path][-1]
        await sandbox.write_file(path, old_text)
        self._history[path].pop()
        return f"Last edit to {path} undone successfully. {_make_output(_file_lines(old_text), str(path))}"
