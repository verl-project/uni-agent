"""Parity, fault-injection, and idempotent transport-retry tests for 1-RTT ``str_replace_editor``."""

from __future__ import annotations

import base64
import glob
import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from uni_agent.sandbox.base import ExecResult, Sandbox
from uni_agent.tools import edit_file as ef

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]

_LOST = "(0)\nReason: Connection to remote host was lost."
_INT_PARSE = (
    "invalid literal for int() with base 10: 'Internal error occurred: error executing command in container: "
    'failed to exec in container: failed to start exec "90ac8b7f6fd72d0984c8193cc355d48817613f7a88b6ac4e883ec9a": '
    "OCI runtime exec f'"
)
_HS500 = (
    "(0)\nReason: Handshake status 500 Internal Server Error -+-+- {'content-length': '37'} -+-+- "
    "container gone temporarily"
)
_HS500_CNF = (
    "(0)\nReason: Handshake status 500 Internal Server Error -+-+- {'content-length': '37'} -+-+- "
    'container not found ("agent-runtime")'
)
_HS404 = "(0)\nReason: Handshake status 404 Not Found -+-+- {'audit-id': 'x'} -+-+- pods not found"

_EDIT_CASES = [
    ("insert", {"insert_line": 1, "new_str": "INSERTED_ONCE"}, "a = 1\nINSERTED_ONCE\n"),
    ("str_replace", {"old_str": "a = 1", "new_str": "a = 2"}, "a = 2\n"),
]


class CountingSubprocessSandbox(Sandbox):
    """Local subprocess sandbox counting every exec call for RTT assertions."""

    def __init__(self) -> None:
        self.exec_count = 0

    async def _exec(
        self,
        argv: list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self.exec_count += 1
        proc = subprocess.run(argv, capture_output=True, text=True, cwd=workdir, env=env, timeout=timeout)
        return ExecResult(exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass


class FaultInjectingSandbox(CountingSubprocessSandbox):
    """Wraps real subprocess execution with programmable fault hooks on specific call indices."""

    def __init__(self, fault_fn: Callable[[int, list[str], Callable[[], Any]], ExecResult | None]) -> None:
        super().__init__()
        self.fault_fn = fault_fn
        self.calls: list[list[str]] = []

    async def _exec(
        self,
        argv: list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        call_idx = len(self.calls)
        self.calls.append(list(argv))
        injected = self.fault_fn(
            call_idx,
            argv,
            lambda: subprocess.run(argv, capture_output=True, text=True, cwd=workdir, env=env, timeout=timeout),
        )
        if injected is not None:
            self.exec_count += 1
            return injected
        return await super()._exec(argv, timeout=timeout, workdir=workdir, env=env)


def _fresh_file(directory: Path) -> str:
    path = directory / "f.py"
    path.write_text("a = 1\n", encoding="utf-8")
    return str(path)


def _assert_no_temp_junk(directory: Path) -> None:
    junk = [name for name in os.listdir(directory) if ".ua-edit-" in name]
    assert not junk, f"leftover temp files in edited dir: {junk}"


def _snapshot_dir(root: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for fn in sorted(fns):
            p = Path(dp) / fn
            out[os.path.relpath(p, root)] = p.read_bytes()
    return out


async def _run_parity_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    setup_fn: Callable[[Path], None],
    calls: list[dict[str, Any]],
    expect_fast_max_execs: int = 1,
) -> tuple[int, int]:
    d_orig = tmp_path / "orig"
    d_fast = tmp_path / "fast"
    d_orig.mkdir()
    d_fast.mkdir()
    setup_fn(d_orig)
    setup_fn(d_fast)

    sb_orig = CountingSubprocessSandbox()
    sb_fast = CountingSubprocessSandbox()
    tool_orig = ef.EditFileTool(sb_orig)
    tool_fast = ef.EditFileTool(sb_fast)

    for idx, raw_args in enumerate(calls):
        args_orig = {k: (v.replace("{DIR}", str(d_orig)) if isinstance(v, str) else v) for k, v in raw_args.items()}
        args_fast = {k: (v.replace("{DIR}", str(d_fast)) if isinstance(v, str) else v) for k, v in raw_args.items()}

        c0_f = sb_fast.exec_count
        err_orig = err_fast = None
        res_orig = res_fast = None

        monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "0")
        try:
            res_orig = await tool_orig._apply(args_orig)
        except Exception as exc:
            err_orig = (type(exc), str(exc).replace(str(d_orig), "{DIR}"))

        monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
        try:
            res_fast = await tool_fast._apply(args_fast)
        except Exception as exc:
            err_fast = (type(exc), str(exc).replace(str(d_fast), "{DIR}"))

        n_f = sb_fast.exec_count - c0_f
        assert err_orig == err_fast, f"call #{idx} exception mismatch: orig={err_orig} fast={err_fast}"
        if err_orig is None:
            assert res_orig is not None and res_fast is not None
            assert res_orig.replace(str(d_orig), "{DIR}") == res_fast.replace(str(d_fast), "{DIR}")
        assert n_f <= expect_fast_max_execs, f"call #{idx}: expected <= {expect_fast_max_execs} execs, got {n_f}"

    assert _snapshot_dir(d_orig) == _snapshot_dir(d_fast)
    hist_o = {k.replace(str(d_orig), "{DIR}"): v for k, v in tool_orig._history.items() if v}
    hist_f = {k.replace(str(d_fast), "{DIR}"): v for k, v in tool_fast._history.items() if v}
    assert hist_o == hist_f
    _assert_no_temp_junk(d_fast)
    return sb_orig.exec_count, sb_fast.exec_count


# ----- Suite A: Exhaustive multi-RTT vs 1-RTT parity -----


async def test_parity_nonexistent_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    orig_n, fast_n = await _run_parity_case(
        monkeypatch,
        tmp_path,
        lambda _d: None,
        [
            {"command": "view", "path": "{DIR}/missing.py"},
            {"command": "str_replace", "path": "{DIR}/missing.py", "old_str": "a", "new_str": "b"},
            {"command": "insert", "path": "{DIR}/missing.py", "insert_line": 0, "new_str": "x"},
            {"command": "undo_edit", "path": "{DIR}/missing.py"},
        ],
    )
    assert fast_n <= orig_n


async def test_parity_directory_operations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def setup(d: Path) -> None:
        (d / "sub" / "deep").mkdir(parents=True)
        (d / ".hidden_dir").mkdir()
        (d / "a.py").write_text("hello\n", encoding="utf-8")
        (d / ".secret").write_text("shh\n", encoding="utf-8")
        (d / "sub" / "b.py").write_text("world\n", encoding="utf-8")
        (d / "sub" / "deep" / "c.py").write_text("too deep\n", encoding="utf-8")

    orig_n, fast_n = await _run_parity_case(
        monkeypatch,
        tmp_path,
        setup,
        [
            {"command": "view", "path": "{DIR}"},
            {"command": "view", "path": "{DIR}", "view_range": [1, 2]},
            {"command": "str_replace", "path": "{DIR}", "old_str": "a", "new_str": "b"},
            {"command": "insert", "path": "{DIR}", "insert_line": 0, "new_str": "a"},
            {"command": "create", "path": "{DIR}/", "file_text": "x"},
            {"command": "create", "path": "{DIR}", "file_text": "x"},
            {"command": "undo_edit", "path": "{DIR}"},
        ],
    )
    assert fast_n < orig_n


async def test_parity_view_ranges_empty_trunc_binary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def setup(d: Path) -> None:
        (d / "sample.py").write_text("line1\n\tline2\nline3\nline4\nline5\n", encoding="utf-8")
        (d / "empty.py").write_text("", encoding="utf-8")
        (d / "big.py").write_text(("x" * 100 + "\n") * 200, encoding="utf-8")
        (d / "binary.bin").write_bytes(b"\xff\xfe\x00\x80not utf8")

    orig_n, fast_n = await _run_parity_case(
        monkeypatch,
        tmp_path,
        setup,
        [
            {"command": "view", "path": "{DIR}/sample.py"},
            {"command": "view", "path": "{DIR}/sample.py", "view_range": [2, 4]},
            {"command": "view", "path": "{DIR}/sample.py", "view_range": [3, -1]},
            {"command": "view", "path": "{DIR}/sample.py", "view_range": [0, 2]},
            {"command": "view", "path": "{DIR}/sample.py", "view_range": [2, 99]},
            {"command": "view", "path": "{DIR}/sample.py", "view_range": [4, 2]},
            {"command": "view", "path": "{DIR}/sample.py", "view_range": [1]},
            {"command": "view", "path": "{DIR}/empty.py", "view_range": [1, 1]},
            {"command": "view", "path": "{DIR}/big.py"},
            {"command": "view", "path": "{DIR}/binary.bin"},
        ],
    )
    assert fast_n < orig_n


async def test_parity_str_replace_create_insert_and_special_chars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def setup(d: Path) -> None:
        (d / "code.py").write_text(
            "def foo():\n\treturn 1\n\ndef bar():\n    x = 1\n    y = 1\n    return x + y\n",
            encoding="utf-8",
        )
        (d / "crlf.py").write_bytes(b"a = 1\r\nb = 2\r\nc = 3\r\n")
        (d / "binary.bin").write_bytes(b"\xff\xfe\x80")
        (d / "exists.py").write_text("old\n", encoding="utf-8")
        (d / "ins.py").write_text("a\nb\nc", encoding="utf-8")
        (d / "weird 'file' \"name\" $HOME `id`.py").write_text(
            "s1 = 'single\\'quote'\ns2 = \"double\\\"quote $PATH `uname`\"\ns3 = r'\\n\\t\\\\'\nu = '中文'\n",
            encoding="utf-8",
        )

    orig_n, fast_n = await _run_parity_case(
        monkeypatch,
        tmp_path,
        setup,
        [
            {"command": "str_replace", "path": "{DIR}/code.py", "old_str": "", "new_str": "x"},
            {"command": "str_replace", "path": "{DIR}/code.py", "old_str": "not_there", "new_str": "x"},
            {
                "command": "str_replace",
                "path": "{DIR}/code.py",
                "old_str": "        return 1",
                "new_str": "    return 2",
            },
            {"command": "str_replace", "path": "{DIR}/code.py", "old_str": "1", "new_str": "2"},
            {"command": "str_replace", "path": "{DIR}/code.py", "old_str": "def foo():", "new_str": "def foo():"},
            {"command": "str_replace", "path": "{DIR}/code.py", "old_str": "\treturn 1", "new_str": "\treturn 42"},
            {"command": "str_replace", "path": "{DIR}/code.py", "old_str": "return x + y", "new_str": None},
            {"command": "undo_edit", "path": "{DIR}/code.py"},
            {"command": "undo_edit", "path": "{DIR}/code.py"},
            {"command": "undo_edit", "path": "{DIR}/code.py"},
            {"command": "str_replace", "path": "{DIR}/crlf.py", "old_str": "b = 2", "new_str": "b = 20\nb2 = 21"},
            {"command": "str_replace", "path": "{DIR}/binary.bin", "old_str": "a", "new_str": "b"},
            {"command": "create", "path": "{DIR}/exists.py", "file_text": "new"},
            {"command": "create", "path": "{DIR}/exists.py"},
            {"command": "create", "path": "{DIR}/fresh_none.py"},
            {"command": "create", "path": "{DIR}/no_parent/x.py", "file_text": "abc"},
            {"command": "create", "path": "{DIR}/new_file.py", "file_text": "hello\nworld\n"},
            {"command": "view", "path": "{DIR}/new_file.py"},
            {"command": "undo_edit", "path": "{DIR}/new_file.py"},
            {"command": "insert", "path": "{DIR}/ins.py", "new_str": "x"},
            {"command": "insert", "path": "{DIR}/ins.py", "insert_line": 1},
            {"command": "insert", "path": "{DIR}/ins.py", "insert_line": -1, "new_str": "x"},
            {"command": "insert", "path": "{DIR}/ins.py", "insert_line": 99, "new_str": "x"},
            {"command": "insert", "path": "{DIR}/ins.py", "insert_line": 0, "new_str": "TOP"},
            {"command": "insert", "path": "{DIR}/ins.py", "insert_line": 4, "new_str": "BOTTOM1\nBOTTOM2"},
            {"command": "insert", "path": "{DIR}/ins.py", "insert_line": 2, "new_str": "MID"},
            {"command": "undo_edit", "path": "{DIR}/ins.py"},
            {"command": "view", "path": "{DIR}/weird 'file' \"name\" $HOME `id`.py"},
            {
                "command": "str_replace",
                "path": "{DIR}/weird 'file' \"name\" $HOME `id`.py",
                "old_str": 's2 = "double\\"quote $PATH `uname`"',
                "new_str": "s2 = 'replaced $USER `echo hi` \\\\ \"ok\" 中文'",
            },
            {
                "command": "insert",
                "path": "{DIR}/weird 'file' \"name\" $HOME `id`.py",
                "insert_line": 1,
                "new_str": 'added = "\'\\"\\\\$HOME`ls`"',
            },
            {
                "command": "create",
                "path": "{DIR}/new 'quote' $x.txt",
                "file_text": "line1 ' \" \\ $VAR `cmd` 日本語\n",
            },
            {"command": "view", "path": "{DIR}/new 'quote' $x.txt"},
        ],
    )
    assert fast_n * 2 < orig_n


async def test_large_payload_falls_back_to_multi_rtt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
    sb = CountingSubprocessSandbox()
    tool = ef.EditFileTool(sb)
    big_text = ("0123456789abcdef" * 4096) + "\n"  # > 48 KiB after base64
    path = str(tmp_path / "large.txt")

    msg = await tool._apply({"command": "create", "path": path, "file_text": big_text})
    assert "File created successfully" in msg
    assert Path(path).read_text(encoding="utf-8") == big_text

    msg = await tool._apply({"command": "insert", "path": path, "insert_line": 0, "new_str": big_text})
    assert "has been edited" in msg
    assert Path(path).read_text(encoding="utf-8") == big_text + "\n" + big_text

    msg = await tool._apply({"command": "undo_edit", "path": path})
    assert "undone successfully" in msg
    assert Path(path).read_text(encoding="utf-8") == big_text


# ----- Suite B: Fault-injection with transport retries disabled (retries=0) -----


async def test_idempotent_view_and_undo_fallback_on_unexpected_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_TRANSPORT_RETRIES", "0")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_RETRY_BACKOFF_S", "0")

    for idx, (rc, stdout, stderr) in enumerate(
        [
            (127, "", "OCI runtime exec failed"),
            (-1, "", "command timed out"),
            (126, "", "permission denied"),
            (0, "!!!not-valid-base64!!!", ""),
        ]
    ):
        d = tmp_path / f"v_{idx}"
        d.mkdir()
        p = str(d / "hello.py")
        Path(p).write_text("alpha\nbeta\n", encoding="utf-8")
        sb = FaultInjectingSandbox(
            lambda call_i, _argv, _real, _rc=rc, _o=stdout, _e=stderr: (
                ExecResult(_rc, _o, _e) if call_i == 0 else None
            )
        )
        tool = ef.EditFileTool(sb)
        out = await tool._apply({"command": "view", "path": p})
        assert "1\talpha" in out and "2\tbeta" in out
        assert sb.exec_count > 1

    for rc in (127, -1, 126):
        d = tmp_path / f"u_{rc}"
        d.mkdir()
        p = str(d / "u.py")
        Path(p).write_text("modified\n", encoding="utf-8")
        sb = FaultInjectingSandbox(
            lambda call_i, _argv, _real, _rc=rc: ExecResult(_rc, "", "transient") if call_i == 0 else None
        )
        tool = ef.EditFileTool(sb)
        tool._history[p].append("original\n")
        out = await tool._apply({"command": "undo_edit", "path": p})
        assert "undone successfully" in out
        assert Path(p).read_text(encoding="utf-8") == "original\n"
        assert tool._history[p] == []
        assert sb.exec_count > 1


async def test_create_fallback_only_when_confirmed_absent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_TRANSPORT_RETRIES", "0")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_RETRY_BACKOFF_S", "0")

    for rc in (127, -1, 126):
        d = tmp_path / f"absent_{rc}"
        d.mkdir()
        p = str(d / "new.py")
        sb = FaultInjectingSandbox(
            lambda call_i, _argv, _real, _rc=rc: ExecResult(_rc, "", "transient") if call_i == 0 else None
        )
        tool = ef.EditFileTool(sb)
        out = await tool._apply({"command": "create", "path": p, "file_text": "hello\n"})
        assert "File created successfully" in out
        assert Path(p).read_text(encoding="utf-8") == "hello\n"
        assert tool._history[p] == [""]

    # File appeared on disk before stream disconnect -> must raise, NOT fall back.
    d_part = tmp_path / "partial"
    d_part.mkdir()
    p_part = str(d_part / "partial.py")

    def partial_disconnect(call_i: int, _argv: list[str], _real: Callable[[], Any]) -> ExecResult | None:
        if call_i == 0:
            Path(p_part).write_text("partial", encoding="utf-8")
            return ExecResult(-1, "", "stream disconnected")
        return None

    sb_part = FaultInjectingSandbox(partial_disconnect)
    tool_part = ef.EditFileTool(sb_part)
    with pytest.raises(RuntimeError, match="write_file"):
        await tool_part._apply({"command": "create", "path": p_part, "file_text": "full\n"})
    assert Path(p_part).read_text(encoding="utf-8") == "partial"
    assert tool_part._history[p_part] == []
    assert sb_part.exec_count == 2  # 1 failed exec + 1 test -e probe

    # Probe itself fails -> must raise, NOT fall back.
    d_probe = tmp_path / "probe_fail"
    d_probe.mkdir()
    p_probe = str(d_probe / "unknown.py")
    sb_probe = FaultInjectingSandbox(
        lambda call_i, _argv, _real: ExecResult(127, "", "apiserver down") if call_i in (0, 1) else None
    )
    tool_probe = ef.EditFileTool(sb_probe)
    with pytest.raises(RuntimeError):
        await tool_probe._apply({"command": "create", "path": p_probe, "file_text": "x\n"})
    assert sb_probe.exec_count == 2


async def test_edit_retries_zero_no_double_apply_and_python3_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_TRANSPORT_RETRIES", "0")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_RETRY_BACKOFF_S", "0")

    # python3 missing (126/127 with python3 in stderr) -> safe fallback to multi-RTT
    for cmd, extra, want_disk in _EDIT_CASES:
        for rc, msg in [
            (127, 'exec: "python3": executable file not found in $PATH'),
            (126, "python3: Permission denied"),
        ]:
            d = tmp_path / f"py_miss_{cmd}_{rc}"
            d.mkdir()
            p = _fresh_file(d)
            sb = FaultInjectingSandbox(
                lambda call_i, _argv, _real, _rc=rc, _m=msg: ExecResult(_rc, "", _m) if call_i == 0 else None
            )
            tool = ef.EditFileTool(sb)
            out = await tool._apply({"command": cmd, "path": p, **extra})
            assert "has been edited" in out
            assert Path(p).read_text(encoding="utf-8") == want_disk
            assert len(tool._history[p]) == 1

    # Stream disconnect AFTER remote python3 already committed on disk -> raises RuntimeError, zero double-apply
    for cmd, extra, want_disk in _EDIT_CASES:
        for idx, (rc, out_str, err_str) in enumerate(
            [
                (-1, "", "stream closed after write"),
                (127, "", "spdy connection reset"),
                (0, "", ""),
                (0, '{"msg": "truncated', ""),
            ]
        ):
            d = tmp_path / f"post_write_{cmd}_{idx}"
            d.mkdir()
            p = _fresh_file(d)

            def write_then_drop(
                call_i: int,
                _argv: list[str],
                real: Callable[[], Any],
                _rc: int = rc,
                _o: str = out_str,
                _e: str = err_str,
            ) -> ExecResult | None:
                if call_i == 0:
                    real()
                    return ExecResult(_rc, _o, _e)
                return None

            sb = FaultInjectingSandbox(write_then_drop)
            tool = ef.EditFileTool(sb)
            with pytest.raises(RuntimeError):
                await tool._apply({"command": cmd, "path": p, **extra})
            assert sb.exec_count == 1
            assert Path(p).read_text(encoding="utf-8") == want_disk


# ----- Suite C: Idempotent transport retry (default retries=1) -----


async def test_v2_replay_on_post_commit_transport_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_TRANSPORT_RETRIES", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_RETRY_BACKOFF_S", "0")

    for cmd, extra, expected_disk in _EDIT_CASES:
        d_ref = tmp_path / f"ref_{cmd}"
        d_ref.mkdir()
        p_ref = _fresh_file(d_ref)
        ref_tool = ef.EditFileTool(CountingSubprocessSandbox())
        want = (await ref_tool._apply({"command": cmd, "path": p_ref, **extra})).replace(str(d_ref), "{DIR}")

        for idx, (rc, out_s, err_s) in enumerate(
            [
                (127, "", _LOST),
                (127, "", _INT_PARSE),
                (-1, "", "exec timed out after 120s: "),
                (0, "", ""),
                (0, '{"msg": "trunc', ""),
            ]
        ):
            d = tmp_path / f"c1_{cmd}_{idx}"
            d.mkdir()
            p = _fresh_file(d)

            def fault(
                call_i: int,
                _argv: list[str],
                real: Callable[[], Any],
                _rc: int = rc,
                _o: str = out_s,
                _e: str = err_s,
            ) -> ExecResult | None:
                if call_i == 0:
                    real()
                    return ExecResult(_rc, _o, _e)
                return None

            sb = FaultInjectingSandbox(fault)
            tool = ef.EditFileTool(sb)
            got = await tool._apply({"command": cmd, "path": p, **extra})
            assert got.replace(str(d), "{DIR}") == want
            assert Path(p).read_text(encoding="utf-8") == expected_disk
            assert tool._history[p] == ["a = 1\n"]
            assert sb.exec_count == 2
            _assert_no_temp_junk(d)


async def test_v2_retry_before_commit_exhausted_and_real_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_TRANSPORT_RETRIES", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_RETRY_BACKOFF_S", "0")

    # C2: first exec never ran -> single retry applies once
    for cmd, extra, expected_disk in _EDIT_CASES:
        for idx, (rc, err_s) in enumerate([(127, _HS500), (127, _INT_PARSE), (127, _LOST), (-1, "exec timed out")]):
            d = tmp_path / f"c2_{cmd}_{idx}"
            d.mkdir()
            p = _fresh_file(d)
            sb = FaultInjectingSandbox(
                lambda call_i, _argv, _real, _rc=rc, _e=err_s: ExecResult(_rc, "", _e) if call_i == 0 else None
            )
            tool = ef.EditFileTool(sb)
            got = await tool._apply({"command": cmd, "path": p, **extra})
            assert "has been edited" in got
            assert Path(p).read_text(encoding="utf-8") == expected_disk
            assert tool._history[p] == ["a = 1\n"]
            assert sb.exec_count == 2
            _assert_no_temp_junk(d)

    # C3: retry fails too -> RuntimeError after 2 execs, file untouched
    for cmd, extra, _ in _EDIT_CASES:
        d = tmp_path / f"c3_{cmd}"
        d.mkdir()
        p = _fresh_file(d)
        sb = FaultInjectingSandbox(lambda _i, _argv, _real: ExecResult(127, "", _LOST))
        tool = ef.EditFileTool(sb)
        with pytest.raises(RuntimeError, match="exit_code=127"):
            await tool._apply({"command": cmd, "path": p, **extra})
        assert sb.exec_count == 2
        assert Path(p).read_text(encoding="utf-8") == "a = 1\n"
        assert tool._history[p] == []

    # C4: real errors (exit 1/126/137, tool_error, runtime_error) -> no retry (1 exec)
    for cmd, extra, _ in _EDIT_CASES:
        for rc, err_s in [
            (1, "Traceback (most recent call last): ..."),
            (126, "OCI runtime exec failed: container stopped"),
            (137, "Killed"),
        ]:
            d = tmp_path / f"c4_{cmd}_{rc}"
            d.mkdir()
            p = _fresh_file(d)
            sb = FaultInjectingSandbox(
                lambda call_i, _argv, _real, _rc=rc, _e=err_s: ExecResult(_rc, "", _e) if call_i == 0 else None
            )
            tool = ef.EditFileTool(sb)
            with pytest.raises(RuntimeError):
                await tool._apply({"command": cmd, "path": p, **extra})
            assert sb.exec_count == 1
            assert Path(p).read_text(encoding="utf-8") == "a = 1\n"

    d_rt = tmp_path / "c4_runtime"
    d_rt.mkdir()
    p_rt = _fresh_file(d_rt)
    payload = json.dumps({"runtime_error": f"write_file {p_rt!r} failed: [Errno 28] No space left on device"})
    sb_rt = FaultInjectingSandbox(lambda call_i, _argv, _real: ExecResult(0, payload, "") if call_i == 0 else None)
    tool_rt = ef.EditFileTool(sb_rt)
    with pytest.raises(RuntimeError, match="No space left"):
        await tool_rt._apply({"command": "insert", "path": p_rt, "insert_line": 1, "new_str": "x"})
    assert sb_rt.exec_count == 1


async def test_v2_dead_sandbox_fails_fast(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_TRANSPORT_RETRIES", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_RETRY_BACKOFF_S", "0")

    for idx, err_s in enumerate((_HS404, _HS500_CNF)):
        d = tmp_path / f"dead_{idx}"
        d.mkdir()
        p = _fresh_file(d)

        for cmd_args in [
            {"command": "str_replace", "path": p, "old_str": "a = 1", "new_str": "a = 2"},
            {"command": "insert", "path": p, "insert_line": 1, "new_str": "x"},
            {"command": "create", "path": str(d / "new.py"), "file_text": "x\n"},
            {"command": "view", "path": p},
            {"command": "undo_edit", "path": p},
        ]:
            sb = FaultInjectingSandbox(lambda _i, _argv, _real, _e=err_s: ExecResult(127, "", _e))
            tool = ef.EditFileTool(sb)
            if cmd_args["command"] == "undo_edit":
                tool._history[p].append("old\n")
            with pytest.raises(RuntimeError):
                await tool._apply(cmd_args)
            assert sb.exec_count == 1, f"dead sandbox must fail fast for {cmd_args['command']}"


async def test_v2_create_replay_and_retry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_TRANSPORT_RETRIES", "1")
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_RETRY_BACKOFF_S", "0")

    for commit_first in (True, False):
        for idx, err_s in enumerate((_LOST, _INT_PARSE)):
            d = tmp_path / f"create_{commit_first}_{idx}"
            d.mkdir()
            p = str(d / "new.py")

            def fault(
                call_i: int,
                _argv: list[str],
                real: Callable[[], Any],
                _c: bool = commit_first,
                _e: str = err_s,
            ) -> ExecResult | None:
                if call_i == 0:
                    if _c:
                        real()
                    return ExecResult(127, "", _e)
                return None

            sb = FaultInjectingSandbox(fault)
            tool = ef.EditFileTool(sb)
            got = await tool._apply({"command": "create", "path": p, "file_text": "hello\n"})
            assert got == f"File created successfully at: {p}"
            assert Path(p).read_text(encoding="utf-8") == "hello\n"
            assert tool._history[p] == [""]
            assert sb.exec_count == 2
            _assert_no_temp_junk(d)

    # Pre-existing file still reports "already exists" after retry
    d_ex = tmp_path / "exists"
    d_ex.mkdir()
    p_ex = str(d_ex / "exists.py")
    Path(p_ex).write_text("old\n", encoding="utf-8")
    sb_ex = FaultInjectingSandbox(lambda call_i, _argv, _real: ExecResult(127, "", _HS500) if call_i == 0 else None)
    tool_ex = ef.EditFileTool(sb_ex)
    got_ex = await tool_ex._apply({"command": "create", "path": p_ex, "file_text": "new\n"})
    assert got_ex.startswith("File already exists")
    assert Path(p_ex).read_text(encoding="utf-8") == "old\n"
    assert tool_ex._history[p_ex] == []


async def test_v2_remote_state_machine_flock_and_symlink(tmp_path: Path) -> None:
    def run_remote(payload: dict[str, Any]) -> dict[str, Any]:
        b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        proc = subprocess.run([sys.executable, "-c", ef._REMOTE_EDIT_PY, b64], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    p = _fresh_file(tmp_path)
    tok = uuid.uuid4().hex
    tok2 = uuid.uuid4().hex
    tok_link = uuid.uuid4().hex
    try:
        pl = {"cmd": "insert", "path": p, "insert_line": 1, "new_str": "X", "token": tok}
        first = run_remote(pl)
        assert first["edited"] and Path(p).read_text(encoding="utf-8") == "a = 1\nX\n"

        # Replay when file matches new_sha
        second = run_remote(pl)
        assert second.get("replayed") and second["msg"] == first["msg"]
        assert Path(p).read_text(encoding="utf-8") == "a = 1\nX\n"

        # Crash between marker write and rename (file still matches old_sha) -> re-applies once
        Path(p).write_text("a = 1\n", encoding="utf-8")
        third = run_remote(pl)
        assert third["edited"] and not third.get("replayed")
        assert Path(p).read_text(encoding="utf-8") == "a = 1\nX\n"

        # Foreign modification -> refuses with runtime_error
        Path(p).write_text("something else\n", encoding="utf-8")
        fourth = run_remote(pl)
        assert "runtime_error" in fourth
        assert Path(p).read_text(encoding="utf-8") == "something else\n"

        # Symlink target edited in place while preserving link and file mode
        tgt = tmp_path / "target.py"
        tgt.write_text("a = 1\n", encoding="utf-8")
        os.chmod(tgt, 0o640)
        link = tmp_path / "link.py"
        os.symlink(tgt, link)
        run_remote({"cmd": "str_replace", "path": str(link), "old_str": "a = 1", "new_str": "a = 3", "token": tok_link})
        assert link.is_symlink()
        assert tgt.read_text(encoding="utf-8") == "a = 3\n"
        assert (os.stat(tgt).st_mode & 0o777) == 0o640
        _assert_no_temp_junk(tmp_path)

        # flock: retry blocks while earlier attempt holds lock, then proceeds once holder dies
        os.makedirs(ef._REMOTE_MARKER_DIR, exist_ok=True)
        holder = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import fcntl,os,sys,time;fd=os.open(sys.argv[1],os.O_CREAT|os.O_RDWR,0o600);"
                "fcntl.flock(fd,fcntl.LOCK_EX);print('locked',flush=True);time.sleep(60)",
                f"{ef._REMOTE_MARKER_DIR}/{tok2}.lock",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"
        b64 = base64.b64encode(
            json.dumps({"cmd": "insert", "path": p, "insert_line": 0, "new_str": "TOP", "token": tok2}).encode("utf-8")
        ).decode("ascii")
        before = Path(p).read_text(encoding="utf-8")
        waiter = subprocess.Popen([sys.executable, "-c", ef._REMOTE_EDIT_PY, b64], stdout=subprocess.PIPE, text=True)
        try:
            time.sleep(0.5)
            assert waiter.poll() is None, "retry must block while an earlier same-token attempt holds the lock"
            assert Path(p).read_text(encoding="utf-8") == before
            holder.kill()
            holder.wait()
            out, _ = waiter.communicate(timeout=10)
            res = json.loads(out)
            assert res["edited"] and Path(p).read_text(encoding="utf-8") == "TOP\n" + before
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.wait()
            if waiter.poll() is None:
                waiter.kill()
                waiter.wait()
    finally:
        for t in (tok, tok2, tok_link):
            for f in glob.glob(f"{ef._REMOTE_MARKER_DIR}/{t}*"):
                os.unlink(f)


async def test_single_rtt_auto_respects_native_file_channel(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Default auto mode enables 1-RTT only on exec-floor backends and preserves provider-native file APIs."""
    monkeypatch.delenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", raising=False)

    class NativeChannelSandbox(CountingSubprocessSandbox):
        def __init__(self) -> None:
            super().__init__()
            self.native_reads = 0
            self.native_writes = 0

        async def read_file(self, path: str) -> bytes:
            self.native_reads += 1
            return Path(path).read_bytes()

        async def write_file(self, path: str, content: bytes | str) -> None:
            self.native_writes += 1
            data = content.encode("utf-8") if isinstance(content, str) else content
            Path(path).write_bytes(data)

    # 1. Provider-native file channel stays on legacy path when env is unset or "auto".
    p_native = _fresh_file(tmp_path)
    sb_native = NativeChannelSandbox()
    tool_native = ef.EditFileTool(sb_native)
    got = await tool_native._apply({"command": "str_replace", "path": p_native, "old_str": "a = 1", "new_str": "a = 2"})
    assert "has been edited" in got
    assert sb_native.native_reads == 1 and sb_native.native_writes == 1
    assert Path(p_native).read_text(encoding="utf-8") == "a = 2\n"

    # Explicit UNI_AGENT_EDIT_FILE_SINGLE_RTT=1 overrides auto and forces 1-RTT.
    monkeypatch.setenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", "1")
    before_reads, before_writes, before_execs = sb_native.native_reads, sb_native.native_writes, sb_native.exec_count
    got2 = await tool_native._apply(
        {"command": "str_replace", "path": p_native, "old_str": "a = 2", "new_str": "a = 3"}
    )
    assert "has been edited" in got2
    assert sb_native.native_reads == before_reads and sb_native.native_writes == before_writes
    assert sb_native.exec_count == before_execs + 1

    # 2. Exec-floor backend auto-enables 1-RTT when env is unset, and prunes previous edit's marker on next edit.
    monkeypatch.delenv("UNI_AGENT_EDIT_FILE_SINGLE_RTT", raising=False)
    d_floor = tmp_path / "floor"
    d_floor.mkdir()
    p_floor = _fresh_file(d_floor)
    sb_floor = CountingSubprocessSandbox()
    tool_floor = ef.EditFileTool(sb_floor)
    await tool_floor._apply({"command": "str_replace", "path": p_floor, "old_str": "a = 1", "new_str": "a = 2"})
    assert sb_floor.exec_count == 1
    first_tok = tool_floor._last_edit_token
    assert first_tok is not None
    assert Path(f"{ef._REMOTE_MARKER_DIR}/{first_tok}.json").exists()

    await tool_floor._apply({"command": "str_replace", "path": p_floor, "old_str": "a = 2", "new_str": "a = 3"})
    assert sb_floor.exec_count == 2
    second_tok = tool_floor._last_edit_token
    assert second_tok is not None and second_tok != first_tok
    assert not Path(f"{ef._REMOTE_MARKER_DIR}/{first_tok}.json").exists()
    assert not Path(f"{ef._REMOTE_MARKER_DIR}/{first_tok}.lock").exists()
    for f in glob.glob(f"{ef._REMOTE_MARKER_DIR}/{second_tok}*"):
        os.unlink(f)
