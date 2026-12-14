"""Shared editor and standalone sandbox entry point. Keep this module stdlib-only."""

from __future__ import annotations

import abc
import asyncio
import base64
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SNIPPET_LINES = 4
LINE_ENDING = re.compile(r"\r\n|\r|\n")
MAX_RESPONSE_LEN = 16000
TRUNCATED_MESSAGE = (
    "<response clipped><NOTE>To save on context only part of this file has been shown to you. "
    "You should retry this tool after you have searched inside the file "
    "with `grep -n` in order to find the line numbers of what you are looking for.</NOTE>"
)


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


class InvalidTextError(Exception):
    """The editor only handles UTF-8 text."""


@dataclass
class EditResult:
    message: str
    previous: str | None = None
    undone: bool = False


class Editor(abc.ABC):
    """Run one validated command. Only the host commits the resulting history change."""

    @abc.abstractmethod
    async def _exists(self, path: str) -> bool: ...

    @abc.abstractmethod
    async def _is_dir(self, path: str) -> bool: ...

    @abc.abstractmethod
    async def _read_bytes(self, path: str) -> bytes: ...

    @abc.abstractmethod
    async def _write(self, path: str, text: str, *, create: bool = False) -> None: ...

    @abc.abstractmethod
    async def _find(self, argv: list[str]) -> tuple[int, str, str]: ...

    async def _read(self, path: str) -> str:
        try:
            return (await self._read_bytes(path)).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidTextError(f"The file `{path}` is not valid UTF-8 text.") from exc

    async def apply(self, args: dict[str, Any], undo_text: str | None) -> EditResult:
        command, path = args["command"], args["path"]
        invalid = await self._validate_path(command, path)
        if invalid is not None:
            return EditResult(invalid)
        if command == "view":
            return EditResult(await self._view(path, args.get("view_range")))
        if command == "create":
            return await self._create(path, args.get("file_text"))
        if command == "str_replace":
            return await self._str_replace(path, args.get("old_str"), args.get("new_str"))
        if command == "insert":
            return await self._insert(path, args.get("insert_line"), args.get("new_str"))
        if command == "undo_edit":
            if undo_text is None:
                return EditResult(f"No edit history found for {path}.")
            await self._write(path, undo_text)
            message = f"Last edit to {path} undone successfully. {_make_output(_file_lines(undo_text), path)}"
            return EditResult(message, undone=True)
        return EditResult(
            f"Unrecognized command `{command}`. "
            "The allowed commands for the str_replace_editor are: "
            "`view`, `create`, `str_replace`, `insert`, `undo_edit`"
        )

    async def _validate_path(self, command: str, path: str) -> str | None:
        if command == "create" and path.endswith("/"):
            return f"The path `{path}` ends with `/`. The `create` command requires a file path."
        exists = await self._exists(path)
        is_dir = await self._is_dir(path) if exists else False
        if not exists and command != "create":
            return f"The path `{path}` does not exist. Please provide a valid path."
        if exists and command == "create":
            return f"File already exists at: `{path}`. Cannot overwrite files using command `create`."
        if is_dir and command != "view":
            return f"The path `{path}` is a directory and only the `view` command can be used on directories"
        return None

    # ----- commands -----
    async def _view(self, path: str, view_range: list[int] | None) -> str:
        if await self._is_dir(path):
            if view_range:
                return "The `view_range` parameter is not allowed when `path` points to a directory."
            code, stdout, stderr = await self._find(["find", path, "-maxdepth", "2", "-not", "-path", "*/.*"])
            if code != 0:
                return f"Failed to list directory `{path}`: {stderr.strip()}"
            return (
                f"Here's the files and directories up to 2 levels deep in `{path}`, excluding hidden items:\n{stdout}\n"
            )

        file_lines = _file_lines(await self._read(path))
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

    async def _create(self, path: str, file_text: str | None) -> EditResult:
        if file_text is None:
            return EditResult("Parameter `file_text` is required for command: create")
        parent = os.path.dirname(path.rstrip("/")) or "/"
        if not await self._is_dir(parent):
            return EditResult(f"The parent directory {parent} does not exist. Please create it first.")
        try:
            await self._write(path, file_text, create=True)
        except FileExistsError:
            return EditResult(f"File already exists at: `{path}`. Cannot overwrite files using command `create`.")
        return EditResult(f"File created successfully at: {path}", previous="")

    async def _str_replace(self, path: str, old_str: str | None, new_str: str | None) -> EditResult:
        if not old_str:
            return EditResult(
                "Parameter `old_str` is required for command: str_replace and must be a non-empty string."
            )
        file_content = await self._read(path)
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
            return EditResult(message)
        replacement_line = displayed.count("\n", 0, start)
        second = displayed.find(target, start + 1)
        if second != -1:
            second_line = replacement_line + displayed.count("\n", start, second)
            return EditResult(
                f"No replacement was performed. Multiple occurrences of old_str `{old_str}` "
                f"(first two start on lines {replacement_line + 1} and {second_line + 1}). Please ensure it is unique"
            )
        if replacement == target:
            return EditResult(f"No replacement was performed, old_str `{old_str}` is the same as new_str `{new_str}`.")

        new_file_content = _splice(file_content, start, replacement_line, target, replacement)
        await self._write(path, new_file_content)

        start_line = max(1, replacement_line + 1 - SNIPPET_LINES)
        end_line = replacement_line + 1 + SNIPPET_LINES + replacement.count("\n")
        snippet = _file_lines(new_file_content)[start_line - 1 : end_line]

        success_msg = f"The file {path} has been edited. "
        success_msg += _make_output(snippet, f"a snippet of {path}", start_line)
        success_msg += "Review the changes and make sure they are as expected. Edit the file again if necessary."
        return EditResult(success_msg, previous=file_content)

    async def _insert(self, path: str, insert_line: int | None, new_str: str | None) -> EditResult:
        if insert_line is None:
            return EditResult("Parameter `insert_line` is required for command: insert")
        if new_str is None:
            return EditResult("Parameter `new_str` is required for command: insert")

        file_text = await self._read(path)
        file_lines = _file_lines(file_text)
        n_lines = len(file_lines)

        if insert_line < 0 or insert_line > n_lines:
            return EditResult(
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
        await self._write(path, new_file)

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
        return EditResult(success_msg, previous=file_text)


class _LocalEditor(Editor):
    """One short-lived process per command, with direct access to the sandbox filesystem."""

    async def _exists(self, path: str) -> bool:
        return os.path.exists(path)

    async def _is_dir(self, path: str) -> bool:
        return os.path.isdir(path)

    async def _read_bytes(self, path: str) -> bytes:
        return Path(path).read_bytes()

    async def _write(self, path: str, text: str, *, create: bool = False) -> None:
        # Follow dangling links on create, but never overwrite a competing writer.
        # In-place edits preserve file permissions, ownership and hard links.
        target = os.path.realpath(path) if create else path
        data = text.encode("utf-8")
        with open(target, "xb" if create else "wb") as stream:
            stream.write(data)

    async def _find(self, argv: list[str]) -> tuple[int, str, str]:
        proc = subprocess.run(argv, capture_output=True)
        return proc.returncode, proc.stdout.decode(errors="replace"), proc.stderr.decode(errors="replace")


if __name__ == "__main__":
    request = json.loads(base64.b64decode(sys.argv[1]))
    try:
        result = asyncio.run(_LocalEditor().apply(request["args"], request["undo_text"]))
    except InvalidTextError as exc:
        print(json.dumps({"error": str(exc)}))
    else:
        print(json.dumps(asdict(result)))
