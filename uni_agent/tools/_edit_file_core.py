"""Pure-stdlib core for ``str_replace_editor``.

Shared by host-side :class:`uni_agent.tools.edit_file.EditFileTool` and uploaded
once into the sandbox during ``EditFileTool.start()`` when remote 1-RTT execution
is enabled. Must remain pure Python stdlib with zero third-party or ``uni_agent``
imports so it runs standalone inside any sandbox container with ``python3``.
"""

from __future__ import annotations

import base64
import errno
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any

SNIPPET_LINES = 4
LINE_ENDING = re.compile(r"\r\n|\r|\n")
MAX_RESPONSE_LEN = 16000
TRUNCATED_MESSAGE = (
    "<response clipped><NOTE>To save on context only part of this file has been shown to you. "
    "You should retry this tool after you have searched inside the file "
    "with `grep -n` in order to find the line numbers of what you are looking for.</NOTE>"
)
DEFAULT_RUNTIME_DIR = "/tmp/uni-agent-edit"
ALLOWED_COMMANDS = ("view", "create", "str_replace", "insert", "undo_edit")


# ===================== shared pure text & validation logic =====================


def as_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def file_lines(text: str) -> list[str]:
    """A terminator ends its line. Consecutive terminators preserve real blank lines."""
    lines = LINE_ENDING.split(text)
    if lines[-1] == "":
        lines.pop()
    return lines


def splice(raw: str, start: int, start_line: int, old: str, new: str) -> str:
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


def make_output(lines: list[str], file_descriptor: str, init_line: int = 1) -> str:
    """``cat -n`` style numbering (1-based ``init_line``), truncated if huge.

    Show LF, CRLF and CR as logical line breaks, preserving tabs and spaces for matching.
    """
    content = "\n".join(lines)
    if len(content) > MAX_RESPONSE_LEN:
        lines = (content[:MAX_RESPONSE_LEN] + TRUNCATED_MESSAGE).split("\n")
    numbered = "".join(f"{i:6}\t{line}\n" for i, line in enumerate(lines, init_line))
    return f"Here's the result of running `cat -n` on {file_descriptor}:\n{numbered}"


def validate_path_state(command: str, path: str, *, exists: bool, is_dir: bool) -> str | None:
    if command == "create" and path.endswith("/"):
        return f"The path `{path}` ends with `/`. The `create` command requires a file path."
    if not exists and command != "create":
        return f"The path `{path}` does not exist. Please provide a valid path."
    if exists and command == "create":
        return f"File already exists at: `{path}`. Cannot overwrite files using command `create`."
    if is_dir and command != "view":
        return f"The path `{path}` is a directory and only the `view` command can be used on directories"
    return None


def format_view_file(path: str, file_content: str, view_range: list[int] | None) -> str:
    lines = file_lines(file_content)
    init_line = 1
    if view_range:
        if len(view_range) != 2 or not all(isinstance(i, int) for i in view_range):
            return "Invalid `view_range`. It should be a list of two integers."
        n_lines = len(lines)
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
        lines = lines[init_line - 1 : final_line]
    return make_output(lines, str(path), init_line=init_line)


def compute_str_replace(
    path: str, file_content: str, old_str: str | None, new_str: str | None
) -> tuple[str | None, str]:
    """Compute replacement text and model observation; ``new_content`` is ``None`` if no edit applies."""
    if not old_str:
        return None, "Parameter `old_str` is required for command: str_replace and must be a non-empty string."
    displayed = as_lf(file_content)
    target = as_lf(old_str)
    replacement = as_lf(new_str or "")
    start = displayed.find(target)
    if start == -1:
        message = f"No replacement was performed, old_str `{old_str}` did not appear verbatim in {path}."
        if target.expandtabs() in displayed.expandtabs():
            message += (
                " It does match when tabs are expanded to spaces, so the tabs and spaces in old_str "
                "differ from those in the file. Use the same whitespace as in the file."
            )
        return None, message
    replacement_line = displayed.count("\n", 0, start)
    second = displayed.find(target, start + 1)
    if second != -1:
        second_line = replacement_line + displayed.count("\n", start, second)
        return None, (
            f"No replacement was performed. Multiple occurrences of old_str `{old_str}` "
            f"(first two start on lines {replacement_line + 1} and {second_line + 1}). Please ensure it is unique"
        )
    if replacement == target:
        return None, f"No replacement was performed, old_str `{old_str}` is the same as new_str `{new_str}`."

    new_file_content = splice(file_content, start, replacement_line, target, replacement)
    start_line = max(1, replacement_line + 1 - SNIPPET_LINES)
    end_line = replacement_line + 1 + SNIPPET_LINES + replacement.count("\n")
    snippet = file_lines(new_file_content)[start_line - 1 : end_line]
    success_msg = f"The file {path} has been edited. "
    success_msg += make_output(snippet, f"a snippet of {path}", start_line)
    success_msg += "Review the changes and make sure they are as expected. Edit the file again if necessary."
    return new_file_content, success_msg


def compute_insert(
    path: str, file_content: str, insert_line: int | None, new_str: str | None
) -> tuple[str | None, str]:
    """Compute inserted text and model observation; ``new_content`` is ``None`` if no edit applies."""
    if insert_line is None:
        return None, "Parameter `insert_line` is required for command: insert"
    if new_str is None:
        return None, "Parameter `new_str` is required for command: insert"

    lines = file_lines(file_content)
    n_lines = len(lines)
    if insert_line < 0 or insert_line > n_lines:
        return None, (
            f"Invalid `insert_line` parameter: {insert_line}. "
            f"It should be within the range of lines of the file: {[0, n_lines]}"
        )

    inserted = as_lf(new_str)
    addition = inserted + "\n"
    preceding_breaks = insert_line
    if insert_line == n_lines and file_content and not file_content.endswith(("\r", "\n")):
        # The original last line needs a terminator before the first inserted line.
        preceding_breaks -= 1
        addition = "\n" + addition
    start = sum(map(len, lines[:insert_line])) + preceding_breaks
    new_file = splice(file_content, start, preceding_breaks, "", addition)

    snippet_start = max(0, insert_line - SNIPPET_LINES)
    snippet = lines[snippet_start:insert_line] + inserted.split("\n") + lines[insert_line : insert_line + SNIPPET_LINES]
    success_msg = f"The file {path} has been edited. "
    success_msg += make_output(snippet, "a snippet of the edited file", snippet_start + 1)
    success_msg += (
        "Review the changes and make sure they are as expected (correct indentation, no duplicate lines, etc). "
        "Edit the file again if necessary."
    )
    return new_file, success_msg


def format_undo_output(path: str, restored_content: str) -> str:
    return f"Last edit to {path} undone successfully. {make_output(file_lines(restored_content), str(path))}"


# ===================== remote 1-RTT execution & idempotency =====================


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_unlink(path: str | None) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _valid_token(token: str | None) -> bool:
    return bool(token) and all(c.isalnum() or c in ("-", "_") for c in token)


def _prune_token_files(marker_dir: str, token: str | None) -> None:
    if not _valid_token(token):
        return
    for ext in (".json", ".staging", ".lock"):
        _safe_unlink(os.path.join(marker_dir, f"{token}{ext}"))


def _write_json_atomic(target: str, payload: dict[str, Any]) -> None:
    parent = os.path.dirname(target) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".ua-meta-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
            fh.flush()
        os.replace(tmp_path, target)
    except BaseException:
        _safe_unlink(tmp_path)
        raise


def _read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _default_file_mode() -> int:
    # Read process umask safely without permanently changing it.
    mask = os.umask(0o022)
    os.umask(mask)
    return 0o666 & ~mask


def _stage_file(parent: str, token: str, data: bytes, *, mode: int, uid: int = -1, gid: int = -1) -> tuple[str, int]:
    """Write ``data`` into a unique per-attempt sibling temp file and return ``(tmp_path, st_ino)``."""
    fd, tmp_path = tempfile.mkstemp(prefix=f".ua-edit-{token[:8]}-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        os.chmod(tmp_path, mode)
        staged_st = os.stat(tmp_path)
        if (uid >= 0 and staged_st.st_uid != uid) or (gid >= 0 and staged_st.st_gid != gid):
            try:
                os.chown(tmp_path, uid, gid)
            except PermissionError:
                # Caller lacks permission to preserve ownership on a new inode; let
                # _atomic_replace_existing fall back to in-place replacement instead.
                raise
            except OSError:
                pass
        return tmp_path, staged_st.st_ino
    except BaseException:
        _safe_unlink(tmp_path)
        raise


def _check_existing_replay(marker_path: str, staging_path: str, target_path: str) -> dict[str, Any] | None:
    """Return a replayed success response if this token already committed ``target_path``."""
    marker = _read_json(marker_path)
    if marker is not None:
        marker_text = marker.get("text")
        if isinstance(marker_text, str):
            return {
                "ok": True,
                "kind": "result",
                "text": marker_text,
                "changed": True,
                "old_content": marker.get("old_content"),
                "replayed": True,
            }
        # Corrupt or incomplete marker file; drop it rather than raising KeyError.
        _safe_unlink(marker_path)

    staging = _read_json(staging_path)
    if staging is None:
        return None

    # Crash-recovery window: previous attempt may have died after publishing the file
    # and before writing the completion marker. Require BOTH matching inode and SHA-256
    # so another process creating/modifying the path can never trigger a false replay.
    staging_text = staging.get("text")
    expected_ino = staging.get("ino")
    expected_sha = staging.get("new_sha")
    if isinstance(staging_text, str) and isinstance(expected_ino, int) and isinstance(expected_sha, str):
        try:
            st = os.stat(target_path)
            if st.st_ino == expected_ino:
                with open(target_path, "rb") as fh:
                    current_sha = _sha256_bytes(fh.read())
                if current_sha == expected_sha:
                    marker_payload = {
                        "text": staging_text,
                        "old_content": staging.get("old_content"),
                        "new_sha": expected_sha,
                    }
                    try:
                        _write_json_atomic(marker_path, marker_payload)
                    except OSError:
                        pass
                    else:
                        _safe_unlink(staging_path)
                    return {
                        "ok": True,
                        "kind": "result",
                        "text": staging_text,
                        "changed": True,
                        "old_content": staging.get("old_content"),
                        "replayed": True,
                    }
                expected_old_sha = staging.get("old_sha")
                if (
                    staging.get("in_place") is True
                    and isinstance(expected_old_sha, str)
                    and current_sha != expected_old_sha
                ):
                    # A prior in-place write truncated or partially overwrote the target; refuse
                    # to re-apply the edit onto partial bytes.
                    return {
                        "ok": False,
                        "kind": "runtime_error",
                        "text": (
                            f"write_file {target_path!r} failed: previous in-place write left "
                            "indeterminate partial bytes; refusing to reapply edit on retry"
                        ),
                        "changed": False,
                        "old_content": None,
                        "replayed": False,
                    }
        except OSError:
            pass
    # The previous attempt never published the staged inode; clean its stale temp/staging files.
    _safe_unlink(staging.get("tmp_path"))
    _safe_unlink(staging_path)
    return None


def _run_view(path: str, view_range: list[int] | None) -> dict[str, Any]:
    exists = os.path.exists(path)
    is_dir = os.path.isdir(path) if exists else False
    invalid = validate_path_state("view", path, exists=exists, is_dir=is_dir)
    if invalid is not None:
        return {"ok": True, "kind": "result", "text": invalid, "changed": False, "old_content": None, "replayed": False}

    if is_dir:
        if view_range:
            return {
                "ok": True,
                "kind": "result",
                "text": "The `view_range` parameter is not allowed when `path` points to a directory.",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }
        proc = subprocess.run(
            ["find", path, "-maxdepth", "2", "-not", "-path", "*/.*"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            return {
                "ok": True,
                "kind": "result",
                "text": f"Failed to list directory `{path}`: {proc.stderr.strip()}",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }
        return {
            "ok": True,
            "kind": "result",
            "text": (
                f"Here's the files and directories up to 2 levels deep in `{path}`, "
                f"excluding hidden items:\n{proc.stdout}\n"
            ),
            "changed": False,
            "old_content": None,
            "replayed": False,
        }

    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        return {
            "ok": False,
            "kind": "runtime_error",
            "text": f"read_file {path!r} failed: {exc}",
            "changed": False,
            "old_content": None,
            "replayed": False,
        }
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {
            "ok": False,
            "kind": "tool_error",
            "text": f"The file `{path}` is not valid UTF-8 text.",
            "changed": False,
            "old_content": None,
            "replayed": False,
        }
    return {
        "ok": True,
        "kind": "result",
        "text": format_view_file(path, text, view_range),
        "changed": False,
        "old_content": None,
        "replayed": False,
    }


def _atomic_create_file(target: str, parent: str, token: str, data: bytes, staging_path: str, msg: str) -> None:
    """Atomically create ``target`` only if absent, recording staging proof before commit."""
    mode = _default_file_mode()
    tmp_path, tmp_ino = _stage_file(parent, token, data, mode=mode)
    new_sha = _sha256_bytes(data)
    staging_payload = {
        "text": msg,
        "old_content": "",
        "new_sha": new_sha,
        "ino": tmp_ino,
        "tmp_path": tmp_path,
    }
    try:
        _write_json_atomic(staging_path, staging_payload)
        try:
            os.link(tmp_path, target)
            _safe_unlink(tmp_path)
        except OSError as link_exc:
            if link_exc.errno == errno.EEXIST:
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), target) from link_exc
            if link_exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.ENOSYS):
                raise
            # Fallback for filesystems without hard links: O_CREAT | O_EXCL is also atomic no-overwrite.
            _safe_unlink(tmp_path)
            _safe_unlink(staging_path)
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                    fh.flush()
            except BaseException:
                _safe_unlink(target)
                raise
    except BaseException:
        _safe_unlink(tmp_path)
        _safe_unlink(staging_path)
        raise


def _run_create(path: str, file_text: str | None, marker_dir: str, token: str) -> dict[str, Any]:
    os.makedirs(marker_dir, exist_ok=True)
    lock_path = os.path.join(marker_dir, f"{token}.lock")
    marker_path = os.path.join(marker_dir, f"{token}.json")
    staging_path = os.path.join(marker_dir, f"{token}.staging")
    retire_lock = False

    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        is_dangling_link = os.path.islink(path) and not os.path.exists(path)
        target_for_stat = os.path.realpath(path) if os.path.islink(path) else path

        replayed = _check_existing_replay(marker_path, staging_path, target_for_stat)
        if replayed is not None:
            return replayed

        exists = os.path.exists(path)
        is_dir = os.path.isdir(path) if exists else False
        invalid = validate_path_state("create", path, exists=exists, is_dir=is_dir)
        if invalid is not None:
            retire_lock = True
            return {
                "ok": True,
                "kind": "result",
                "text": invalid,
                "changed": False,
                "old_content": None,
                "replayed": False,
            }
        if file_text is None:
            retire_lock = True
            return {
                "ok": True,
                "kind": "result",
                "text": "Parameter `file_text` is required for command: create",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        parent = os.path.dirname(path.rstrip("/")) or "/"
        if not os.path.isdir(parent):
            retire_lock = True
            return {
                "ok": True,
                "kind": "result",
                "text": f"The parent directory {parent} does not exist. Please create it first.",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        dest = target_for_stat if is_dangling_link else path
        dest_parent = os.path.dirname(dest.rstrip("/")) or "/"
        if is_dangling_link and not os.path.isdir(dest_parent):
            retire_lock = True
            return {
                "ok": False,
                "kind": "runtime_error",
                "text": f"write_file {path!r} failed: No such file or directory: {dest_parent!r}",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        data = file_text.encode("utf-8")
        msg = f"File created successfully at: {path}"
        try:
            _atomic_create_file(dest, dest_parent, token, data, staging_path, msg)
        except FileExistsError:
            retire_lock = True
            return {
                "ok": True,
                "kind": "result",
                "text": f"File already exists at: `{path}`. Cannot overwrite files using command `create`.",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }
        except OSError as exc:
            retire_lock = True
            return {
                "ok": False,
                "kind": "runtime_error",
                "text": f"write_file {path!r} failed: {exc}",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        # Commit succeeded: publish completion marker and remove staging file only on success.
        try:
            _write_json_atomic(
                marker_path,
                {"text": msg, "old_content": "", "new_sha": _sha256_bytes(data)},
            )
        except OSError:
            pass
        else:
            _safe_unlink(staging_path)
        return {
            "ok": True,
            "kind": "result",
            "text": msg,
            "changed": True,
            "old_content": "",
            "replayed": False,
        }
    finally:
        if retire_lock:
            _safe_unlink(lock_path)
            _safe_unlink(staging_path)
        os.close(lock_fd)


def _atomic_replace_existing(
    real_path: str,
    token: str,
    new_bytes: bytes,
    *,
    st: os.stat_result,
    staging_path: str,
    marker_path: str,
    msg: str,
    old_content: str,
    old_bytes: bytes | None = None,
) -> None:
    """Replace an existing file preserving permissions/ownership and hard-link semantics."""
    new_sha = _sha256_bytes(new_bytes)
    use_in_place = st.st_nlink > 1
    if not use_in_place:
        parent = os.path.dirname(real_path) or "."
        try:
            tmp_path, tmp_ino = _stage_file(
                parent, token, new_bytes, mode=st.st_mode & 0o7777, uid=st.st_uid, gid=st.st_gid
            )
        except PermissionError:
            # Non-root owner editing a writable file (e.g. 0644) in a non-writable directory
            # (e.g. 0555): fall back to in-place write before touching the target.
            use_in_place = True
        else:
            staging_payload = {
                "text": msg,
                "old_content": old_content,
                "new_sha": new_sha,
                "ino": tmp_ino,
                "tmp_path": tmp_path,
            }
            try:
                _write_json_atomic(staging_path, staging_payload)
                os.replace(tmp_path, real_path)
            except BaseException:
                _safe_unlink(tmp_path)
                _safe_unlink(staging_path)
                raise

    if use_in_place:
        # Preserve hard links (or non-writable parent directories) by writing in place,
        # recording staging proof (inode + old/new SHA-256) beforehand so a crash before
        # marker publication replays safely and detects torn partial writes.
        if old_bytes is None:
            with open(real_path, "rb") as fh:
                old_bytes = fh.read()
        staging_payload = {
            "text": msg,
            "old_content": old_content,
            "old_sha": _sha256_bytes(old_bytes),
            "new_sha": new_sha,
            "ino": st.st_ino,
            "tmp_path": None,
            "in_place": True,
        }
        try:
            _write_json_atomic(staging_path, staging_payload)
        except BaseException:
            _safe_unlink(staging_path)
            raise
        with open(real_path, "wb") as fh:
            fh.write(new_bytes)
            fh.flush()

    try:
        _write_json_atomic(
            marker_path,
            {"text": msg, "old_content": old_content, "new_sha": new_sha},
        )
    except OSError:
        pass
    else:
        _safe_unlink(staging_path)


def _run_edit(
    command: str,
    path: str,
    payload: dict[str, Any],
    marker_dir: str,
    token: str,
) -> dict[str, Any]:
    os.makedirs(marker_dir, exist_ok=True)
    lock_path = os.path.join(marker_dir, f"{token}.lock")
    marker_path = os.path.join(marker_dir, f"{token}.json")
    staging_path = os.path.join(marker_dir, f"{token}.staging")
    retire_lock = False

    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        real_path = os.path.realpath(path)

        replayed = _check_existing_replay(marker_path, staging_path, real_path)
        if replayed is not None:
            return replayed

        exists = os.path.exists(path)
        is_dir = os.path.isdir(path) if exists else False
        invalid = validate_path_state(command, path, exists=exists, is_dir=is_dir)
        if invalid is not None:
            retire_lock = True
            return {
                "ok": True,
                "kind": "result",
                "text": invalid,
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        # Validate required arguments before reading the file, matching host-side order.
        if command == "str_replace" and not payload.get("old_str"):
            retire_lock = True
            return {
                "ok": True,
                "kind": "result",
                "text": "Parameter `old_str` is required for command: str_replace and must be a non-empty string.",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }
        if command == "insert":
            if payload.get("insert_line") is None:
                retire_lock = True
                return {
                    "ok": True,
                    "kind": "result",
                    "text": "Parameter `insert_line` is required for command: insert",
                    "changed": False,
                    "old_content": None,
                    "replayed": False,
                }
            if payload.get("new_str") is None:
                retire_lock = True
                return {
                    "ok": True,
                    "kind": "result",
                    "text": "Parameter `new_str` is required for command: insert",
                    "changed": False,
                    "old_content": None,
                    "replayed": False,
                }

        if command == "undo_edit" and not isinstance(payload.get("undo_text"), str):
            retire_lock = True
            return {
                "ok": True,
                "kind": "result",
                "text": f"No edit history found for {path}.",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        try:
            st = os.stat(real_path)
            if command == "undo_edit":
                raw = b""
            else:
                with open(real_path, "rb") as fh:
                    raw = fh.read()
        except OSError as exc:
            retire_lock = True
            return {
                "ok": False,
                "kind": "runtime_error",
                "text": f"read_file {path!r} failed: {exc}",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        if command == "undo_edit":
            undo_text = payload["undo_text"]
            assert isinstance(undo_text, str)
            new_content: str | None = undo_text
            msg = format_undo_output(path, undo_text)
            old_content = ""
        else:
            try:
                file_content = raw.decode("utf-8")
            except UnicodeDecodeError:
                retire_lock = True
                return {
                    "ok": False,
                    "kind": "tool_error",
                    "text": f"The file `{path}` is not valid UTF-8 text.",
                    "changed": False,
                    "old_content": None,
                    "replayed": False,
                }
            if command == "str_replace":
                new_content, msg = compute_str_replace(
                    path, file_content, payload.get("old_str"), payload.get("new_str")
                )
            else:
                new_content, msg = compute_insert(
                    path, file_content, payload.get("insert_line"), payload.get("new_str")
                )
            old_content = file_content

        if new_content is None:
            retire_lock = True
            return {
                "ok": True,
                "kind": "result",
                "text": msg,
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        # Preserve legacy write_file permission checks for non-root users: atomic rename
        # only checks parent directory permissions, which would otherwise overwrite a 0444 file.
        if not os.access(real_path, os.W_OK):
            retire_lock = True
            return {
                "ok": False,
                "kind": "runtime_error",
                "text": f"write_file {path!r} failed: Permission denied: {path!r}",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        try:
            _atomic_replace_existing(
                real_path,
                token,
                new_content.encode("utf-8"),
                st=st,
                staging_path=staging_path,
                marker_path=marker_path,
                msg=msg,
                old_content=old_content,
                old_bytes=None if command == "undo_edit" else raw,
            )
        except OSError as exc:
            if not os.path.exists(staging_path):
                retire_lock = True
            return {
                "ok": False,
                "kind": "runtime_error",
                "text": f"write_file {path!r} failed: {exc}",
                "changed": False,
                "old_content": None,
                "replayed": False,
            }

        return {
            "ok": True,
            "kind": "result",
            "text": msg,
            "changed": True,
            "old_content": old_content,
            "replayed": False,
        }
    finally:
        if retire_lock:
            _safe_unlink(lock_path)
            _safe_unlink(staging_path)
        os.close(lock_fd)


def _is_path_within(candidate: str, root: str) -> bool:
    """Return True if ``candidate`` equals ``root`` or lies inside ``root``."""
    try:
        return os.path.commonpath([candidate, root]) == root
    except ValueError:
        return False


def _is_protected_runtime_path(
    path: str,
    *,
    protected_dir: str | None = None,
    protected_script: str | None = None,
) -> bool:
    """Return True if ``path`` targets the protected remote runtime directory or helper script.

    Checks normalized paths, symlink-resolved ``realpath`` (covering symlinks and ``..`` traversal),
    and ``os.path.samefile`` against the helper script (covering hard links).
    """
    candidates = {os.path.abspath(path), os.path.realpath(path)}
    if protected_dir:
        roots = {os.path.abspath(protected_dir), os.path.realpath(protected_dir)}
        for cand in candidates:
            for root in roots:
                if _is_path_within(cand, root):
                    return True
    if protected_script:
        script_paths = {os.path.abspath(protected_script), os.path.realpath(protected_script)}
        if candidates & script_paths:
            return True
        try:
            if os.path.exists(path) and os.path.exists(protected_script) and os.path.samefile(path, protected_script):
                return True
        except OSError:
            pass
    return False


def execute_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one serialized ``str_replace_editor`` request on the local filesystem."""
    command = payload["command"]
    path = payload["path"]
    marker_dir = str(payload.get("marker_dir") or os.path.join(DEFAULT_RUNTIME_DIR, "markers"))
    _prune_token_files(marker_dir, payload.get("prev_token"))

    if command == "view":
        return _run_view(path, payload.get("view_range"))

    protected_dir = payload.get("protected_dir")
    protected_script = payload.get("protected_script")
    if _is_protected_runtime_path(
        path,
        protected_dir=str(protected_dir) if protected_dir else None,
        protected_script=str(protected_script) if protected_script else None,
    ):
        return {
            "ok": False,
            "kind": "tool_error",
            "text": f"Refusing to modify protected str_replace_editor runtime path: `{path}`.",
            "changed": False,
            "old_content": None,
            "replayed": False,
        }

    token = payload.get("token")
    if not _valid_token(token):
        return {
            "ok": False,
            "kind": "runtime_error",
            "text": "Missing or invalid idempotency token.",
            "changed": False,
            "old_content": None,
            "replayed": False,
        }
    assert isinstance(token, str)

    if command == "create":
        return _run_create(path, payload.get("file_text"), marker_dir, token)
    if command in ("str_replace", "insert", "undo_edit"):
        return _run_edit(command, path, payload, marker_dir, token)
    return {
        "ok": True,
        "kind": "result",
        "text": (
            f"Unrecognized command `{command}`. "
            "The allowed commands for the str_replace_editor are: "
            "`view`, `create`, `str_replace`, `insert`, `undo_edit`"
        ),
        "changed": False,
        "old_content": None,
        "replayed": False,
    }


def _main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[1] == "--healthcheck":
        sys.stdout.write(json.dumps({"ok": True}))
        return 0
    if len(argv) != 2:
        sys.stderr.write("usage: _edit_file_core.py <base64-json-payload>\n")
        return 2
    payload = json.loads(base64.b64decode(argv[1]).decode("utf-8"))
    payload.setdefault("protected_script", os.path.realpath(__file__))
    result = execute_request(payload)
    sys.stdout.write(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
