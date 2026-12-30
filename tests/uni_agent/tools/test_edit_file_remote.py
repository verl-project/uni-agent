"""Unit tests for opt-in remote 1-RTT execution of ``str_replace_editor``."""

from __future__ import annotations

import asyncio
import base64
import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from uni_agent.sandbox import LocalSandbox
from uni_agent.sandbox.base import ExecResult
from uni_agent.tools import Toolbox
from uni_agent.tools import _edit_file_core as core
from uni_agent.tools.base import ToolError
from uni_agent.tools.edit_file import EditFileTool, EditFileToolConfig


class _CountingLocalSandbox(LocalSandbox):
    """LocalSandbox subclass that counts exec/read/write calls and can inject faults."""

    def __init__(self) -> None:
        super().__init__()
        self.exec_calls: list[list[str]] = []
        self.write_calls: list[str] = []
        self.read_calls: list[str] = []
        self.scripted_exec_results: list[ExecResult | BaseException | str] = []
        self.fail_python3_healthcheck: bool = False

    def reset_counts(self) -> None:
        self.exec_calls.clear()
        self.write_calls.clear()
        self.read_calls.clear()

    async def read_file(self, path: str) -> bytes:
        self.read_calls.append(path)
        return await super().read_file(path)

    async def write_file(self, path: str, content: bytes | str) -> None:
        self.write_calls.append(path)
        await super().write_file(path, content)

    async def _exec(
        self,
        argv: list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self.exec_calls.append(list(argv))
        if self.fail_python3_healthcheck and any("--healthcheck" in arg for arg in argv):
            return ExecResult(exit_code=0, stdout="__NO_PYTHON3__\n", stderr="")
        if self.scripted_exec_results:
            action = self.scripted_exec_results.pop(0)
            if action == "run_then_drop_timeout":
                # Execute the real remote command (so it commits on disk), then simulate a dropped reply.
                await super()._exec(argv, timeout=timeout, workdir=workdir, env=env)
                raise TimeoutError("simulated post-commit transport timeout")
            if action == "run_then_drop_127":
                await super()._exec(argv, timeout=timeout, workdir=workdir, env=env)
                raise RuntimeError("simulated post-commit websocket reset mentioning python3")
            if action == "run_then_truncate":
                real = await super()._exec(argv, timeout=timeout, workdir=workdir, env=env)
                return ExecResult(exit_code=real.exit_code, stdout=real.stdout[:10], stderr=real.stderr)
            if isinstance(action, BaseException):
                raise action
            assert isinstance(action, ExecResult)
            return action
        return await super()._exec(argv, timeout=timeout, workdir=workdir, env=env)


class _FatalGkeLikeSandbox(_CountingLocalSandbox):
    """Sandbox that flags simulated dead-pod errors as fatal (like GKEAgentSandbox)."""

    def _is_fatal_exec_error(self, exc: BaseException) -> bool:
        return "container not found" in str(exc).lower()


# ===================== config & default zero-regression =====================


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_config_defaults_and_extra_forbid(tmp_path: Path) -> None:
    cfg = EditFileToolConfig()
    assert cfg.enable_remote_execution is False
    assert cfg.transport_retries == 1
    assert cfg.retry_backoff_s == 1.0

    with pytest.raises(ValidationError):
        EditFileToolConfig(unknown_flag=True)  # type: ignore[call-arg]

    sb = _CountingLocalSandbox()
    tool = EditFileTool(sb)
    await tool.start()
    assert sb.write_calls == []
    assert sb.exec_calls == []

    target = tmp_path / "default.txt"
    target.write_text("hello\n")
    res = await tool.run({"command": "view", "path": str(target)})
    assert "hello" in (res.text or "")
    # Host path calls read_file rather than uploading/invoking _edit_file_core.py.
    assert sb.read_calls == [str(target)]
    assert sb.write_calls == []
    await tool.close()


# ===================== start() 1-time upload & 1-RTT reuse =====================


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_start_uploads_once_and_runs_in_single_rtt(tmp_path: Path) -> None:
    sb = _CountingLocalSandbox()
    runtime_dir = str(tmp_path / "runtime")
    async with Toolbox.from_specs(
        [
            {
                "name": "str_replace_editor",
                "enable_remote_execution": True,
                "remote_runtime_dir": runtime_dir,
            }
        ],
        sandbox=sb,
    ) as tools:
        # start() uploaded the script once and ran one --healthcheck probe.
        assert len(sb.write_calls) == 1
        assert sb.write_calls[0].endswith("/edit_file_core.py")
        assert len(sb.exec_calls) == 1
        assert any("--healthcheck" in arg for arg in sb.exec_calls[0])
        script_path = Path(sb.write_calls[0])
        assert script_path.exists()

        target = tmp_path / "demo.py"
        for args in (
            {"command": "create", "path": str(target), "file_text": "a = 1\nb = 2\n"},
            {"command": "view", "path": str(target)},
            {"command": "str_replace", "path": str(target), "old_str": "a = 1", "new_str": "a = 10"},
            {"command": "insert", "path": str(target), "insert_line": 1, "new_str": "mid = 5"},
            {"command": "undo_edit", "path": str(target)},
        ):
            sb.reset_counts()
            res = await tools.call("str_replace_editor", args)
            assert res.status == "ok", res.text
            assert len(sb.exec_calls) == 1, f"expected 1 exec for {args['command']}, got {sb.exec_calls}"
            assert sb.write_calls == []
            assert sb.read_calls == []

        assert target.read_text() == "a = 10\nb = 2\n"

    # close() cleaned up the uploaded runtime subdir.
    assert not script_path.parent.exists()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_missing_python3_detected_at_start_falls_back_cleanly(tmp_path: Path) -> None:
    sb = _CountingLocalSandbox()
    sb.fail_python3_healthcheck = True
    tool = EditFileTool(sb, enable_remote_execution=True, remote_runtime_dir=str(tmp_path / "runtime"))
    await tool.start()
    assert tool._remote_available is False

    target = tmp_path / "f.txt"
    target.write_text("one\ntwo\n")
    sb.reset_counts()
    res = await tool.run({"command": "insert", "path": str(target), "insert_line": 1, "new_str": "mid"})
    assert "has been edited" in (res.text or "")
    assert target.read_text() == "one\nmid\ntwo\n"
    # Used host read_file / write_file directly without probing python3 again.
    assert sb.read_calls == [str(target)]
    assert sb.write_calls == [str(target)]
    assert all("edit_file_core.py" not in " ".join(cmd) for cmd in sb.exec_calls)
    await tool.close()


# ===================== host vs remote bit-exact parity =====================


async def _run_op(tool: EditFileTool, args: dict[str, Any]) -> tuple[str, str]:
    try:
        res = await tool.run(args)
        return ("ok", res.text or "")
    except ToolError as exc:
        return ("tool_error", str(exc))
    except RuntimeError as exc:
        return ("runtime_error", str(exc))


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_host_vs_remote_full_parity(tmp_path: Path) -> None:
    host_dir = tmp_path / "host"
    rem_dir = tmp_path / "remote"
    host_dir.mkdir()
    rem_dir.mkdir()

    sb_host = _CountingLocalSandbox()
    sb_rem = _CountingLocalSandbox()
    host_tool = EditFileTool(sb_host, enable_remote_execution=False)
    rem_tool = EditFileTool(sb_rem, enable_remote_execution=True, remote_runtime_dir=str(tmp_path / "rt"))
    await host_tool.start()
    await rem_tool.start()

    try:
        # Prepare identical files in both workspaces (LF, CRLF, CR, binary, subdir).
        for root in (host_dir, rem_dir):
            (root / "sub").mkdir()
            (root / "sub" / "nested.txt").write_text("nested\n")
            (root / "crlf.txt").write_bytes(b"line1\r\n\tindented\r\nline3")
            (root / "cr.txt").write_bytes(b"a\rb\rc\r")
            (root / "bin.dat").write_bytes(b"\x80\x81\xfe\xff")

        def _norm(out: tuple[str, str], root: Path) -> tuple[str, str]:
            return (out[0], out[1].replace(str(root), "<ROOT>"))

        ops: list[dict[str, Any]] = [
            # create & validation branches
            {"command": "create", "path": "{R}/new.txt", "file_text": "alpha\nbeta\n"},
            {"command": "create", "path": "{R}/new.txt", "file_text": "dup"},
            {"command": "create", "path": "{R}/dir_slash/", "file_text": "x"},
            {"command": "create", "path": "{R}/no_parent/f.txt", "file_text": "x"},
            {"command": "create", "path": "{R}/missing_text.txt"},
            # view file, range, dir, missing, binary
            {"command": "view", "path": "{R}/new.txt"},
            {"command": "view", "path": "{R}/new.txt", "view_range": [1, 1]},
            {"command": "view", "path": "{R}/new.txt", "view_range": [2, -1]},
            {"command": "view", "path": "{R}/new.txt", "view_range": [1, 99]},
            {"command": "view", "path": "{R}/sub"},
            {"command": "view", "path": "{R}/sub", "view_range": [1, 2]},
            {"command": "view", "path": "{R}/missing.txt"},
            {"command": "view", "path": "{R}/bin.dat"},
            # str_replace (CRLF preservation, tab hint, duplicate, no-op, missing, binary)
            {"command": "str_replace", "path": "{R}/crlf.txt", "old_str": "  indented", "new_str": "x"},
            {"command": "str_replace", "path": "{R}/crlf.txt", "old_str": "\tindented", "new_str": "\tupdated"},
            {"command": "str_replace", "path": "{R}/crlf.txt", "old_str": "line", "new_str": "L"},
            {"command": "str_replace", "path": "{R}/crlf.txt", "old_str": "line1", "new_str": "line1"},
            {"command": "str_replace", "path": "{R}/bin.dat", "old_str": "a", "new_str": "b"},
            {"command": "str_replace", "path": "{R}/sub", "old_str": "a", "new_str": "b"},
            # insert (mid, end without trailing newline, line 0, out of range)
            {"command": "insert", "path": "{R}/crlf.txt", "insert_line": 3, "new_str": "tail"},
            {"command": "insert", "path": "{R}/cr.txt", "insert_line": 0, "new_str": "head"},
            {"command": "insert", "path": "{R}/cr.txt", "insert_line": 99, "new_str": "bad"},
            # undo_edit (normal, empty history, missing path, dir)
            {"command": "undo_edit", "path": "{R}/crlf.txt"},
            {"command": "undo_edit", "path": "{R}/new.txt"},
            {"command": "undo_edit", "path": "{R}/new.txt"},
            {"command": "undo_edit", "path": "{R}/missing.txt"},
            {"command": "undo_edit", "path": "{R}/sub"},
            # unrecognized command
            {"command": "bogus", "path": "{R}/new.txt"},
        ]

        for template in ops:
            h_args = {k: v.replace("{R}", str(host_dir)) if isinstance(v, str) else v for k, v in template.items()}
            r_args = {k: v.replace("{R}", str(rem_dir)) if isinstance(v, str) else v for k, v in template.items()}
            h_out = _norm(await _run_op(host_tool, h_args), host_dir)
            r_out = _norm(await _run_op(rem_tool, r_args), rem_dir)
            assert r_out == h_out, f"mismatch on {template}:\nREMOTE={r_out}\nHOST={h_out}"

        for rel in ("new.txt", "crlf.txt", "cr.txt", "bin.dat"):
            assert (rem_dir / rel).read_bytes() == (host_dir / rel).read_bytes()

        h_hist = {k.replace(str(host_dir), "<R>"): v for k, v in host_tool._history.items() if v}
        r_hist = {k.replace(str(rem_dir), "<R>"): v for k, v in rem_tool._history.items() if v}
        assert r_hist == h_hist
    finally:
        await host_tool.close()
        await rem_tool.close()


# ===================== large payload pre-exec routing =====================


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_large_payload_routes_to_host_before_remote_exec(tmp_path: Path) -> None:
    sb = _CountingLocalSandbox()
    tool = EditFileTool(sb, enable_remote_execution=True, remote_runtime_dir=str(tmp_path / "rt"))
    await tool.start()
    try:
        sb.reset_counts()
        big_text = "x" * (60 * 1024)
        target = tmp_path / "big.txt"
        res = await tool.run({"command": "create", "path": str(target), "file_text": big_text})
        assert "created successfully" in (res.text or "")
        assert target.read_text() == big_text
        # Never attempted a remote python3 exec with the oversized argv.
        assert all("edit_file_core.py" not in " ".join(cmd) for cmd in sb.exec_calls)
        assert sb.write_calls == [str(target)]
    finally:
        await tool.close()


# ===================== CodeRabbit data-integrity regressions =====================


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_readonly_target_rejected_for_non_root_and_writable_succeeds(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root bypasses 0444 write permission checks")

    sb = _CountingLocalSandbox()
    tool = EditFileTool(sb, enable_remote_execution=True, remote_runtime_dir=str(tmp_path / "rt"))
    await tool.start()
    ro = tmp_path / "readonly.txt"
    rw = tmp_path / "writable.txt"
    ro.write_text("keep me\n")
    rw.write_text("change me\n")
    ro.chmod(0o444)
    rw.chmod(0o644)
    try:
        with pytest.raises(RuntimeError, match="Permission denied"):
            await tool.run({"command": "str_replace", "path": str(ro), "old_str": "keep", "new_str": "break"})
        assert ro.read_text() == "keep me\n"
        assert tool._history[str(ro)] == []

        with pytest.raises(RuntimeError, match="Permission denied"):
            await tool.run({"command": "insert", "path": str(ro), "insert_line": 1, "new_str": "extra"})
        assert ro.read_text() == "keep me\n"

        # Writable file in the same directory succeeds normally and preserves mode.
        res = await tool.run({"command": "str_replace", "path": str(rw), "old_str": "change", "new_str": "updated"})
        assert "has been edited" in (res.text or "")
        assert rw.read_text() == "updated me\n"
        assert (rw.stat().st_mode & 0o777) == 0o644
    finally:
        ro.chmod(0o644)
        await tool.close()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_create_atomic_collision_and_dangling_symlink_and_no_false_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker_dir = tmp_path / "markers"

    # 1. Dangling symlink create parity with legacy write_file.
    dangling_target = tmp_path / "real_target.txt"
    dangling_link = tmp_path / "link.txt"
    dangling_link.symlink_to(dangling_target)
    sb = _CountingLocalSandbox()
    tool = EditFileTool(sb, enable_remote_execution=True, remote_runtime_dir=str(tmp_path / "rt"))
    await tool.start()
    try:
        res = await tool.run({"command": "create", "path": str(dangling_link), "file_text": "via link\n"})
        assert "created successfully" in (res.text or "")
        assert dangling_link.is_symlink()
        assert dangling_target.read_text() == "via link\n"
    finally:
        await tool.close()

    # 2. Race collision with an existing file OR directory right before os.link fails atomically.
    real_link = os.link
    for collision_kind in ("file", "dir"):
        dest = tmp_path / f"race_{collision_kind}"

        def _racy_link(src: str, dst: str, *, _kind: str = collision_kind, _dest: Path = dest) -> None:
            if dst == str(_dest):
                if _kind == "file":
                    _dest.write_text("other process\n")
                else:
                    _dest.mkdir()
            real_link(src, dst)

        monkeypatch.setattr(os, "link", _racy_link)
        resp = core.execute_request(
            {
                "command": "create",
                "path": str(dest),
                "file_text": "mine\n",
                "token": f"tok_race_{collision_kind}",
                "marker_dir": str(marker_dir),
            }
        )
        monkeypatch.setattr(os, "link", real_link)
        assert resp["kind"] == "result"
        assert resp["changed"] is False
        assert "File already exists" in resp["text"]
        if collision_kind == "file":
            assert dest.read_text() == "other process\n"
        else:
            assert dest.is_dir()
            assert list(dest.iterdir()) == []
        # No orphan staging/temp/lock files left behind.
        assert list(tmp_path.glob(".ua-edit-*")) == []
        assert not (marker_dir / f"tok_race_{collision_kind}.json").exists()
        assert not (marker_dir / f"tok_race_{collision_kind}.lock").exists()

    # 3. Uncommitted create must NEVER falsely replay if another process created the destination.
    other_file = tmp_path / "other_created.txt"
    other_file.write_text("from someone else\n")
    marker_dir.mkdir(exist_ok=True)
    # Simulate stale staging metadata from an aborted earlier attempt (different inode & sha).
    (marker_dir / "tok_uncommitted.staging").write_text(
        json.dumps(
            {
                "text": f"File created successfully at: {other_file}",
                "old_content": "",
                "new_sha": core._sha256_bytes(b"my content\n"),
                "ino": other_file.stat().st_ino + 999999,
                "tmp_path": str(tmp_path / ".ua-edit-nonexistent.tmp"),
            }
        )
    )
    resp = core.execute_request(
        {
            "command": "create",
            "path": str(other_file),
            "file_text": "my content\n",
            "token": "tok_uncommitted",
            "marker_dir": str(marker_dir),
        }
    )
    assert resp["changed"] is False
    assert resp["replayed"] is False
    assert "File already exists" in resp["text"]
    assert other_file.read_text() == "from someone else\n"

    # 4. Crash between os.link commit and marker write safely replays when inode AND sha match.
    committed = tmp_path / "committed_before_marker.txt"
    committed.write_bytes(b"committed bytes\n")
    (marker_dir / "tok_crash_window.staging").write_text(
        json.dumps(
            {
                "text": f"File created successfully at: {committed}",
                "old_content": "",
                "new_sha": core._sha256_bytes(b"committed bytes\n"),
                "ino": committed.stat().st_ino,
                "tmp_path": None,
            }
        )
    )
    replay_resp = core.execute_request(
        {
            "command": "create",
            "path": str(committed),
            "file_text": "committed bytes\n",
            "token": "tok_crash_window",
            "marker_dir": str(marker_dir),
        }
    )
    assert replay_resp["changed"] is True
    assert replay_resp["replayed"] is True
    assert (marker_dir / "tok_crash_window.json").exists()
    assert not (marker_dir / "tok_crash_window.staging").exists()


# ===================== idempotent retries, fail-fast & no unsafe fallback =====================


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_post_commit_transport_drop_replays_without_double_apply(tmp_path: Path) -> None:
    sb = _CountingLocalSandbox()
    tool = EditFileTool(
        sb,
        enable_remote_execution=True,
        remote_runtime_dir=str(tmp_path / "rt"),
        transport_retries=1,
        retry_backoff_s=0.0,
    )
    await tool.start()
    try:
        # 1. insert commits remotely, then reply drops with TimeoutError -> retry replays once (no double insert).
        f_ins = tmp_path / "ins.txt"
        f_ins.write_text("a\nb\n")
        sb.reset_counts()
        sb.scripted_exec_results = ["run_then_drop_timeout"]
        res = await tool.run({"command": "insert", "path": str(f_ins), "insert_line": 1, "new_str": "ONCE"})
        assert "has been edited" in (res.text or "")
        assert f_ins.read_text() == "a\nONCE\nb\n"
        assert len(sb.exec_calls) == 2
        assert tool._history[str(f_ins)] == ["a\nb\n"]

        # 2. create commits remotely, then reply is truncated -> retry replays cleanly.
        f_new = tmp_path / "created.txt"
        sb.reset_counts()
        sb.scripted_exec_results = ["run_then_truncate"]
        res2 = await tool.run({"command": "create", "path": str(f_new), "file_text": "fresh\n"})
        assert "created successfully" in (res2.text or "")
        assert f_new.read_text() == "fresh\n"
        assert len(sb.exec_calls) == 2
        assert tool._history[str(f_new)] == [""]

        # 3. Exhausted retries on an ambiguous 127 error mentioning "python3" MUST NOT fall back to host multi-RTT!
        f_no_fb = tmp_path / "no_fallback.txt"
        f_no_fb.write_text("start\nend\n")
        sb.reset_counts()
        sb.scripted_exec_results = [
            "run_then_drop_127",
            RuntimeError("second transport reset mentioning python3"),
        ]
        with pytest.raises(RuntimeError, match="remote str_replace_editor insert"):
            await tool.run({"command": "insert", "path": str(f_no_fb), "insert_line": 1, "new_str": "SINGLE"})
        # File contains SINGLE exactly once (no host fallback double-insert!), and host write_file was never called.
        assert f_no_fb.read_text() == "start\nSINGLE\nend\n"
        assert sb.write_calls == []
    finally:
        await tool.close()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_dead_sandbox_fails_fast_without_retrying(tmp_path: Path) -> None:
    sb = _FatalGkeLikeSandbox()
    tool = EditFileTool(
        sb,
        enable_remote_execution=True,
        remote_runtime_dir=str(tmp_path / "rt"),
        transport_retries=2,
        retry_backoff_s=0.0,
    )
    await tool.start()
    try:
        sb.reset_counts()
        sb.scripted_exec_results = [RuntimeError('Handshake status 500 ... container not found ("agent-runtime")')]
        with pytest.raises(RuntimeError, match="container not found"):
            await tool.run({"command": "view", "path": str(tmp_path / "any.txt")})
        assert len(sb.exec_calls) == 1
    finally:
        await tool.close()


# ===================== artifact cleanup & exception-safe lock test =====================


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_rejected_edits_retire_lock_and_marker_failure_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sb = _CountingLocalSandbox()
    tool = EditFileTool(sb, enable_remote_execution=True, remote_runtime_dir=str(tmp_path / "rt"))
    await tool.start()
    try:
        marker_dir = Path(tool._remote_marker_dir)
        bin_file = tmp_path / "bin.dat"
        bin_file.write_bytes(b"\x80\xff")
        txt_file = tmp_path / "txt.txt"
        txt_file.write_text("hello\n")

        # Non-UTF-8 ToolError retires its lock immediately.
        with pytest.raises(ToolError, match="not valid UTF-8"):
            await tool.run({"command": "str_replace", "path": str(bin_file), "old_str": "a", "new_str": "b"})
        assert list(marker_dir.glob("*")) == []

        # No-match str_replace retires its lock immediately.
        res = await tool.run({"command": "str_replace", "path": str(txt_file), "old_str": "absent", "new_str": "x"})
        assert "No replacement was performed" in (res.text or "")
        assert list(marker_dir.glob("*")) == []

        # Successful edit leaves only 1 token's marker/lock, and the next edit prunes the previous one.
        await tool.run({"command": "str_replace", "path": str(txt_file), "old_str": "hello", "new_str": "world"})
        first_files = sorted(p.name for p in marker_dir.iterdir())
        assert len(first_files) == 2  # <tok1>.json and <tok1>.lock
        await tool.run({"command": "str_replace", "path": str(txt_file), "old_str": "world", "new_str": "done"})
        second_files = sorted(p.name for p in marker_dir.iterdir())
        assert len(second_files) == 2
        assert set(first_files).isdisjoint(set(second_files))

        # Staging metadata write failure before os.replace cleans up sibling temp and keeps original file intact.
        def _boom_write(_target: str, _payload: dict[str, Any]) -> None:
            raise OSError("No space left on device")

        monkeypatch.setattr(core, "_write_json_atomic", _boom_write)
        fail_resp = core.execute_request(
            {
                "command": "str_replace",
                "path": str(txt_file),
                "old_str": "done",
                "new_str": "broken",
                "token": "tok_enospc",
                "marker_dir": str(marker_dir),
            }
        )
        assert fail_resp["kind"] == "runtime_error"
        assert "No space left on device" in fail_resp["text"]
        assert txt_file.read_text() == "done\n"
        assert list(tmp_path.glob(".ua-edit-*")) == []
        assert not (marker_dir / "tok_enospc.staging").exists()
        assert not (marker_dir / "tok_enospc.lock").exists()
    finally:
        await tool.close()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_flock_serializes_concurrent_retries_with_safe_cleanup(tmp_path: Path) -> None:
    marker_dir = tmp_path / "lock_markers"
    marker_dir.mkdir()
    target = tmp_path / "shared.txt"
    target.write_text("before_holder\n")
    token = "tok_flock_contention"
    lock_path = marker_dir / f"{token}.lock"

    payload = base64.b64encode(
        json.dumps(
            {
                "command": "str_replace",
                "path": str(target),
                "old_str": "holder_wrote",
                "new_str": "waiter_replaced",
                "token": token,
                "marker_dir": str(marker_dir),
            }
        ).encode("utf-8")
    ).decode("ascii")

    # Holder acquires LOCK_EX, signals LOCKED, waits on stdin, then writes "holder_wrote\n"
    # to target BEFORE releasing the lock. If waiter did not wait on flock, it would read
    # "before_holder\n" and fail str_replace instead of succeeding cleanly.
    holder_code = (
        "import fcntl, pathlib, sys\n"
        "f = open(sys.argv[1], 'a+')\n"
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
        "sys.stdout.write('LOCKED\\n'); sys.stdout.flush()\n"
        "sys.stdin.readline()\n"
        "pathlib.Path(sys.argv[2]).write_text('holder_wrote\\n')\n"
        "f.close()\n"
    )
    script = str(Path(core.__file__).resolve())
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_path), str(target)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    waiter: subprocess.Popen[str] | None = None
    try:
        assert holder.stdout is not None and holder.stdin is not None
        ready = await asyncio.wait_for(asyncio.to_thread(holder.stdout.readline), timeout=5.0)
        assert ready.strip() == "LOCKED"

        waiter = subprocess.Popen(
            [sys.executable, script, payload],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        await asyncio.sleep(0.05)
        assert waiter.poll() is None

        holder.stdin.write("RELEASE\n")
        holder.stdin.flush()
        holder.stdin.close()

        out, err = await asyncio.to_thread(functools.partial(waiter.communicate, timeout=10.0))
        assert waiter.returncode == 0, err
        resp = json.loads(out)
        assert resp["changed"] is True
        assert target.read_text() == "waiter_replaced\n"
    finally:
        if waiter is not None:
            if waiter.poll() is None:
                waiter.kill()
            waiter.wait(timeout=5)
        if holder.poll() is None:
            holder.kill()
        holder.wait(timeout=5)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_runtime_dir_wiped_mid_episode_recovers_via_single_reupload(tmp_path: Path) -> None:
    sb = _CountingLocalSandbox()
    runtime_dir = tmp_path / "runtime"
    tool = EditFileTool(sb, enable_remote_execution=True, remote_runtime_dir=str(runtime_dir), retry_backoff_s=0.0)
    await tool.start()
    try:
        target = tmp_path / "app.py"
        target.write_text("x = 1\n")
        assert (await tool.run({"command": "view", "path": str(target)})).text

        # Simulate an agent wiping /tmp/* mid-episode.
        shutil.rmtree(runtime_dir)
        assert not Path(tool._remote_script_path).exists()

        sb.reset_counts()
        view_res = await tool.run({"command": "view", "path": str(target)})
        assert "x = 1" in (view_res.text or "")
        assert sb.write_calls == [tool._remote_script_path]
        assert len(sb.exec_calls) == 2  # failed exit=2 open + single retry after re-upload

        # Subsequent edits stay 1-RTT without re-uploading.
        sb.reset_counts()
        edit_res = await tool.run(
            {"command": "str_replace", "path": str(target), "old_str": "x = 1", "new_str": "x = 2"}
        )
        assert "has been edited" in (edit_res.text or "")
        assert target.read_text() == "x = 2\n"
        assert sb.write_calls == []
        assert len(sb.exec_calls) == 1

        # Wipe again before a mutating edit and verify clean recovery with no double-apply.
        shutil.rmtree(runtime_dir)
        sb.reset_counts()
        ins_res = await tool.run({"command": "insert", "path": str(target), "insert_line": 1, "new_str": "y = 3"})
        assert "has been edited" in (ins_res.text or "")
        assert target.read_text() == "x = 2\ny = 3\n"
        assert sb.write_calls == [tool._remote_script_path]
        assert len(sb.exec_calls) == 2
    finally:
        await tool.close()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_hard_link_in_place_edit_crash_recovery_and_corrupt_marker_guard(tmp_path: Path) -> None:
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()

    # 1. Hard-linked file (st_nlink == 2) preserves link and replays safely after crash before marker write.
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("first\n")
    os.link(a, b)
    assert a.stat().st_nlink == 2

    resp = core.execute_request(
        {
            "command": "insert",
            "path": str(a),
            "insert_line": 1,
            "new_str": "second",
            "token": "tok_hardlink",
            "marker_dir": str(marker_dir),
        }
    )
    assert resp["changed"] is True
    assert a.stat().st_ino == b.stat().st_ino
    assert b.read_text() == "first\nsecond\n"

    # Simulate crash between in-place write and marker publication: remove marker, place staging proof.
    (marker_dir / "tok_hardlink.json").unlink()
    (marker_dir / "tok_hardlink.staging").write_text(
        json.dumps(
            {
                "text": resp["text"],
                "old_content": "first\n",
                "new_sha": core._sha256_bytes(b"first\nsecond\n"),
                "ino": a.stat().st_ino,
                "tmp_path": None,
            }
        )
    )
    replayed = core.execute_request(
        {
            "command": "insert",
            "path": str(a),
            "insert_line": 1,
            "new_str": "second",
            "token": "tok_hardlink",
            "marker_dir": str(marker_dir),
        }
    )
    assert replayed["replayed"] is True
    assert b.read_text() == "first\nsecond\n"  # no double insert

    # 2. Corrupt marker missing "text" does not raise KeyError; falls back cleanly and edits normally.
    c = tmp_path / "corrupt.txt"
    c.write_text("alpha\n")
    (marker_dir / "tok_corrupt.json").write_text(json.dumps({"partial": True}))
    res_corrupt = core.execute_request(
        {
            "command": "str_replace",
            "path": str(c),
            "old_str": "alpha",
            "new_str": "beta",
            "token": "tok_corrupt",
            "marker_dir": str(marker_dir),
        }
    )
    assert res_corrupt["changed"] is True
    assert res_corrupt["replayed"] is False
    assert c.read_text() == "beta\n"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_marker_write_failure_preserves_staging_for_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "marker_fail.txt"
    target.write_text("line1\n")
    marker_dir = tmp_path / "markers"
    token = "tok_marker_fail"
    real_write_json = core._write_json_atomic

    def fail_only_marker_json(path: str, payload: dict[str, Any]) -> None:
        if path.endswith(".json"):
            raise OSError("simulated ENOSPC writing completion marker")
        real_write_json(path, payload)

    monkeypatch.setattr(core, "_write_json_atomic", fail_only_marker_json)
    first = core.execute_request(
        {
            "command": "insert",
            "path": str(target),
            "insert_line": 1,
            "new_str": "line2",
            "token": token,
            "marker_dir": str(marker_dir),
        }
    )
    assert first["changed"] is True
    assert target.read_text() == "line1\nline2\n"
    # Completion marker failed, so staging proof MUST remain on disk for safe replay.
    assert not (marker_dir / f"{token}.json").exists()
    assert (marker_dir / f"{token}.staging").exists()

    # Even if a retry hits another marker write error, staging stays intact and no double insert occurs.
    replay1 = core.execute_request(
        {
            "command": "insert",
            "path": str(target),
            "insert_line": 1,
            "new_str": "line2",
            "token": token,
            "marker_dir": str(marker_dir),
        }
    )
    assert replay1["replayed"] is True
    assert target.read_text() == "line1\nline2\n"
    assert (marker_dir / f"{token}.staging").exists()

    # Once marker writes recover, replay promotes staging -> marker and unlinks staging.
    monkeypatch.setattr(core, "_write_json_atomic", real_write_json)
    replay2 = core.execute_request(
        {
            "command": "insert",
            "path": str(target),
            "insert_line": 1,
            "new_str": "line2",
            "token": token,
            "marker_dir": str(marker_dir),
        }
    )
    assert replay2["replayed"] is True
    assert (marker_dir / f"{token}.json").exists()
    assert not (marker_dir / f"{token}.staging").exists()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_writable_file_in_nonwritable_dir_falls_back_to_in_place(tmp_path: Path) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses 0555 directory permission checks")

    ro_dir = tmp_path / "ro_dir"
    ro_dir.mkdir()
    target = ro_dir / "editable.txt"
    target.write_text("before\n")
    os.chmod(target, 0o644)
    os.chmod(ro_dir, 0o555)
    try:
        sb = _CountingLocalSandbox()
        tool = EditFileTool(sb, enable_remote_execution=True, remote_runtime_dir=str(tmp_path / "rt"))
        await tool.start()
        try:
            res = await tool.run(
                {"command": "str_replace", "path": str(target), "old_str": "before", "new_str": "after"}
            )
            assert res.status == "ok"
            assert target.read_text() == "after\n"
            undo = await tool.run({"command": "undo_edit", "path": str(target)})
            assert undo.status == "ok"
            assert target.read_text() == "before\n"
        finally:
            await tool.close()
    finally:
        os.chmod(ro_dir, 0o755)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_torn_in_place_hard_link_write_refuses_fresh_retry(tmp_path: Path) -> None:
    a = tmp_path / "hl_a.txt"
    b = tmp_path / "hl_b.txt"
    a.write_text("alpha\nbeta\n")
    os.link(a, b)
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    token = "tok_torn"

    # Simulate an in-place write that wrote staging proof, then truncated/partially wrote target before SIGKILL.
    (marker_dir / f"{token}.staging").write_text(
        json.dumps(
            {
                "text": "updated",
                "old_content": "alpha\nbeta\n",
                "old_sha": core._sha256_bytes(b"alpha\nbeta\n"),
                "new_sha": core._sha256_bytes(b"alpha\nINSERTED\nbeta\n"),
                "ino": a.stat().st_ino,
                "tmp_path": None,
                "in_place": True,
            }
        )
    )
    a.write_text("al")  # partial truncated bytes (neither old_sha nor new_sha)

    res = core.execute_request(
        {
            "command": "insert",
            "path": str(a),
            "insert_line": 1,
            "new_str": "INSERTED",
            "token": token,
            "marker_dir": str(marker_dir),
        }
    )
    assert res["ok"] is False
    assert res["kind"] == "runtime_error"
    assert "indeterminate partial" in res["text"]
    assert b.read_text() == "al"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_start_failure_and_failed_close_keep_cleanup_retryable(tmp_path: Path) -> None:
    sb = _CountingLocalSandbox()
    runtime_dir = tmp_path / "rt_cleanup"
    tool = EditFileTool(sb, enable_remote_execution=True, remote_runtime_dir=str(runtime_dir))

    # 1. Healthcheck hits timeout or transport drop after upload: start() raises, rollback close() still removes helper.
    for fail_res in (
        ExecResult(exit_code=-1, stdout="", stderr="timeout"),
        ExecResult(exit_code=127, stdout="", stderr="websocket reset"),
    ):
        sb.scripted_exec_results.append(fail_res)
        with pytest.raises(RuntimeError, match="remote start failed"):
            await tool.start()
        assert Path(tool._remote_script_path).exists()
        await tool.close()
        assert not Path(tool._remote_dir).exists()

    # 2. If rm -rf fails on first close(), a subsequent close() retries and removes the runtime dir.
    await tool.start()
    assert Path(tool._remote_script_path).exists()
    sb.scripted_exec_results.append(ExecResult(exit_code=-1, stdout="", stderr="drop"))
    await tool.close()
    assert Path(tool._remote_dir).exists()
    await tool.close()
    assert not Path(tool._remote_dir).exists()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_missing_helper_after_ambiguous_mutating_attempt_does_not_double_insert(tmp_path: Path) -> None:
    sb = _CountingLocalSandbox()
    runtime_dir = tmp_path / "rt_ambig"
    tool = EditFileTool(
        sb,
        enable_remote_execution=True,
        remote_runtime_dir=str(runtime_dir),
        transport_retries=1,
        retry_backoff_s=0.0,
    )
    await tool.start()
    try:
        target = tmp_path / "doc.txt"
        target.write_text("line1\n")

        # Simulate attempt 1 committing the insert and losing its reply, followed by runtime dir wipe
        # before attempt 2 runs (removing both script and replay markers).
        orig_exec = sb._exec
        call_num = 0

        async def _drop_then_wipe(argv: list[str], **kwargs: Any) -> ExecResult:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                await orig_exec(argv, **kwargs)  # commits insert on disk
                shutil.rmtree(tool._remote_dir)  # wipes helper + markers before retry
                raise TimeoutError("reply dropped after commit")
            return await orig_exec(argv, **kwargs)

        sb._exec = _drop_then_wipe  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="refusing to resend without replay markers"):
            await tool.run({"command": "insert", "path": str(target), "insert_line": 1, "new_str": "ONCE"})
        assert target.read_text() == "line1\nONCE\n"  # inserted exactly once, NOT twice

        # Read-only view CAN safely re-upload even after an ambiguous attempt + wipe.
        call_num = 0
        await sb.write_file(tool._remote_script_path, Path(core.__file__).read_bytes())

        async def _drop_then_wipe_view(argv: list[str], **kwargs: Any) -> ExecResult:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                shutil.rmtree(tool._remote_dir)
                raise TimeoutError("view drop")
            return await orig_exec(argv, **kwargs)

        sb._exec = _drop_then_wipe_view  # type: ignore[method-assign]
        view_res = await tool.run({"command": "view", "path": str(target)})
        assert view_res.status == "ok"
        assert "ONCE" in (view_res.text or "")
    finally:
        sb._exec = LocalSandbox._exec.__get__(sb, _CountingLocalSandbox)  # type: ignore[method-assign]
        await tool.close()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_missing_python3_shell_probe_falls_back_via_toolbox(tmp_path: Path) -> None:
    """When python3 is absent from PATH, the sh healthcheck emits __NO_PYTHON3__ with exit 0
    so Toolbox enters cleanly and falls back to the host path."""
    sh_path = shutil.which("sh")
    assert sh_path is not None
    sh_only_bin = tmp_path / "sh_only_bin"
    sh_only_bin.mkdir()
    (sh_only_bin / "sh").symlink_to(sh_path)

    sb = _CountingLocalSandbox()
    orig_exec = sb._exec

    async def _no_python3_path(argv: list[str], **kwargs: Any) -> ExecResult:
        if argv and argv[0] == "sh" and any("--healthcheck" in arg for arg in argv):
            merged_env = dict(kwargs.get("env") or {})
            merged_env["PATH"] = str(sh_only_bin)
            kwargs["env"] = merged_env
        return await orig_exec(argv, **kwargs)

    sb._exec = _no_python3_path  # type: ignore[method-assign]
    target = tmp_path / "host_fallback.txt"
    target.write_text("before\n")

    toolbox = Toolbox.from_specs(
        [
            {
                "name": "str_replace_editor",
                "enable_remote_execution": True,
                "remote_runtime_dir": str(tmp_path / "rt_no_python3"),
            }
        ],
        sandbox=sb,
    )
    async with toolbox.entered(retry=1, timeout=10):
        res = await toolbox.call(
            "str_replace_editor",
            {"command": "str_replace", "path": str(target), "old_str": "before", "new_str": "after"},
        )
        assert res.status == "ok"
        assert target.read_text() == "after\n"
    assert len(sb.read_calls) >= 1  # confirmed host path ran


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_chown_permission_error_falls_back_to_in_place_preserving_inode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If preserving another user's ownership fails with PermissionError during staging, discard
    the staged file and update the existing inode in place instead of publishing with changed ownership."""
    target = tmp_path / "other_owner.txt"
    target.write_text("old\n")
    orig_st = target.stat()
    fake_st = os.stat_result(
        (
            orig_st.st_mode,
            orig_st.st_ino,
            orig_st.st_dev,
            1,  # st_nlink == 1
            orig_st.st_uid + 1,  # owned by a different user
            orig_st.st_gid,
            orig_st.st_size,
            orig_st.st_atime,
            orig_st.st_mtime,
            orig_st.st_ctime,
        )
    )
    chown_calls: list[tuple[str, int, int]] = []

    def _deny_chown(path: str, uid: int, gid: int) -> None:
        chown_calls.append((path, uid, gid))
        raise PermissionError(1, "Operation not permitted", path)

    monkeypatch.setattr(core.os, "chown", _deny_chown)
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()

    core._atomic_replace_existing(
        str(target),
        "tok_chown",
        b"new\n",
        st=fake_st,
        staging_path=str(marker_dir / "tok_chown.staging"),
        marker_path=str(marker_dir / "tok_chown.json"),
        msg="updated",
        old_content="old\n",
        old_bytes=b"old\n",
    )
    assert len(chown_calls) == 1
    assert target.read_text() == "new\n"
    assert target.stat().st_ino == orig_st.st_ino  # existing inode updated in place
    assert list(tmp_path.glob(".ua-edit-*")) == []  # staged temp cleaned up


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_view_directory_with_non_utf8_filename_uses_replacement(tmp_path: Path) -> None:
    sub = tmp_path / "non_utf8_dir"
    sub.mkdir()
    (sub / "normal.txt").write_text("ok\n")
    bad_name = os.fsencode(str(sub)) + b"/bad_\xff_file.txt"
    try:
        with open(bad_name, "wb") as fh:
            fh.write(b"x")
    except OSError:
        pytest.skip("filesystem rejects non-UTF-8 filenames")

    res = core.execute_request({"command": "view", "path": str(sub)})
    assert res["ok"] is True
    assert res["kind"] == "result"
    assert "normal.txt" in res["text"]
    assert "\ufffd" in res["text"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_remote_editor_blocks_self_overwrite(tmp_path: Path) -> None:
    """EditFileTool must refuse to mutate its own uploaded helper script or runtime directory
    via direct paths, '..' traversal, symlinks, hard links, or large-payload host fallback."""
    sb = _CountingLocalSandbox()
    tool = EditFileTool(sb, enable_remote_execution=True, remote_runtime_dir=str(tmp_path / "rt"))
    await tool.start()
    try:
        helper_path = Path(tool._remote_script_path)
        original_bytes = helper_path.read_bytes()
        exec_count_before = len(sb.exec_calls)

        # 1. Direct edit on helper script (caught lexically on host with 0 sandbox execs).
        with pytest.raises(ToolError, match="protected str_replace_editor runtime path"):
            await tool.run(
                {
                    "command": "str_replace",
                    "path": str(helper_path),
                    "old_str": "SNIPPET_LINES = 4",
                    "new_str": "SNIPPET_LINES = 99",
                }
            )
        assert len(sb.exec_calls) == exec_count_before
        assert helper_path.read_bytes() == original_bytes

        # 2. Direct create inside markers/ and '..' traversal into runtime dir.
        with pytest.raises(ToolError, match="protected str_replace_editor runtime path"):
            await tool.run(
                {
                    "command": "create",
                    "path": str(Path(tool._remote_marker_dir) / "injected.json"),
                    "file_text": "{}",
                }
            )
        traversal = f"{tool._remote_dir}/markers/../edit_file_core.py"
        with pytest.raises(ToolError, match="protected str_replace_editor runtime path"):
            await tool.run(
                {
                    "command": "insert",
                    "path": traversal,
                    "insert_line": 0,
                    "new_str": "# pwned",
                }
            )
        assert helper_path.read_bytes() == original_bytes

        # 3. Symlink outside runtime dir pointing to helper script (caught in sandbox via realpath).
        symlink_path = tmp_path / "link_to_helper.py"
        symlink_path.symlink_to(helper_path)
        with pytest.raises(ToolError, match="protected str_replace_editor runtime path"):
            await tool.run(
                {
                    "command": "str_replace",
                    "path": str(symlink_path),
                    "old_str": "SNIPPET_LINES = 4",
                    "new_str": "SNIPPET_LINES = 99",
                }
            )
        assert helper_path.read_bytes() == original_bytes

        # 4. Dangling symlink pointing to a new file inside runtime dir via create.
        dangling = tmp_path / "dangling_into_rt.py"
        dangling.symlink_to(Path(tool._remote_dir) / "injected.py")
        with pytest.raises(ToolError, match="protected str_replace_editor runtime path"):
            await tool.run(
                {
                    "command": "create",
                    "path": str(dangling),
                    "file_text": "print('nope')\n",
                }
            )
        assert not (Path(tool._remote_dir) / "injected.py").exists()

        # 5. Hard link outside runtime dir pointing to helper script (caught via os.path.samefile).
        hardlink_path = tmp_path / "hardlink_to_helper.py"
        os.link(helper_path, hardlink_path)
        with pytest.raises(ToolError, match="protected str_replace_editor runtime path"):
            await tool.run(
                {
                    "command": "str_replace",
                    "path": str(hardlink_path),
                    "old_str": "SNIPPET_LINES = 4",
                    "new_str": "SNIPPET_LINES = 99",
                }
            )
        assert helper_path.read_bytes() == original_bytes

        # 6. Large payload (>48 KiB host fallback) through symlink to helper script is also blocked.
        big_str = "x" * (60 * 1024)
        with pytest.raises(ToolError, match="protected str_replace_editor runtime path"):
            await tool.run(
                {
                    "command": "insert",
                    "path": str(symlink_path),
                    "insert_line": 0,
                    "new_str": big_str,
                }
            )
        assert helper_path.read_bytes() == original_bytes

        # 7. Read-only view remains allowed and does not mutate the script.
        view_res = await tool.run({"command": "view", "path": str(helper_path), "view_range": [1, 5]})
        assert view_res.status == "ok"
        assert helper_path.read_bytes() == original_bytes
    finally:
        await tool.close()


@pytest.mark.cpu
@pytest.mark.level0
def test_core_cli_protects_own_script_path_even_without_protected_dir(tmp_path: Path) -> None:
    """Running the standalone helper via CLI refuses to overwrite __file__ even if protected_dir is omitted."""
    import subprocess
    import sys

    copied = tmp_path / "edit_file_core.py"
    copied.write_bytes(Path(core.__file__).read_bytes())
    original = copied.read_bytes()
    payload = {
        "command": "str_replace",
        "path": str(copied),
        "old_str": "SNIPPET_LINES = 4",
        "new_str": "SNIPPET_LINES = 99",
        "token": "tok_self",
        "marker_dir": str(tmp_path / "markers"),
    }
    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    proc = subprocess.run([sys.executable, str(copied), encoded], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    resp = json.loads(proc.stdout)
    assert resp["ok"] is False
    assert resp["kind"] == "tool_error"
    assert "protected str_replace_editor runtime path" in resp["text"]
    assert copied.read_bytes() == original


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_local_sandbox_timeout_kills_descendant_holding_pipes() -> None:
    """Timeout cleanup must kill descendant processes holding pipes so LocalSandbox returns promptly."""
    import time

    from uni_agent.sandbox.local import LocalSandbox

    sb = LocalSandbox()
    start = time.monotonic()
    res = await sb.exec(["bash", "-c", "sleep 5 & wait"], timeout=0.05)
    elapsed = time.monotonic() - start
    assert res.exit_code == -1
    assert elapsed < 2.0
