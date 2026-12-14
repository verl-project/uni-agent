"""Exercise the uploaded editor through real subprocesses with observable sandbox calls."""

import asyncio
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from uni_agent.sandbox import ExecResult, LocalSandbox, Sandbox
from uni_agent.tools import Toolbox
from uni_agent.tools.edit_file import EditFileTool

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]
NAME = "str_replace_editor"


class RecordingSandbox(LocalSandbox):
    def __init__(self):
        self.uploads = []
        self.commands = []
        self.writes = []

    async def upload(self, local_path, remote_path):
        self.uploads.append(Path(remote_path))
        await super().upload(local_path, remote_path)

    async def exec(self, argv, **kwargs):
        self.commands.append(argv)
        return await super().exec(argv, **kwargs)

    async def write_file(self, path, content):
        self.writes.append(path)
        await super().write_file(path, content)


class ExecFileSandbox(RecordingSandbox):
    """Use the same exec-based file transfer as GKE, backed by local subprocesses."""

    read_file = Sandbox.read_file
    write_file = Sandbox.write_file


async def test_default_keeps_provider_file_channel(tmp_path):
    sandbox = RecordingSandbox()
    path = str(tmp_path / "new")
    async with Toolbox.from_specs([{"name": NAME}], sandbox=sandbox) as tools:
        assert tools.schemas() == [EditFileTool(sandbox, enable_remote_execution=True).schema()]
        assert not sandbox.commands
        await tools.call(NAME, {"command": "create", "path": path, "file_text": "original"})
    assert sandbox.uploads == []
    assert sandbox.writes == [path]
    with pytest.raises(ValidationError):
        EditFileTool(sandbox, enable_remote_executon=True)


async def test_upload_once_one_exec_per_command_and_cleanup(tmp_path, monkeypatch):
    # The helper must not import modules from the project being edited.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "json.py").write_text("# project module")
    sandbox = ExecFileSandbox()
    path = tmp_path / "a 'quoted' file"
    specs = [{"name": NAME, "enable_remote_execution": True}]
    async with Toolbox.from_specs(specs, sandbox=sandbox) as tools:
        await tools.start()
        (script,) = sandbox.uploads
        assert script.is_file() and script.parent.stat().st_mode & 0o077 == 0
        sandbox.commands.clear()
        for command, args, expected in [
            ("create", {"file_text": "a\r\n"}, b"a\r\n"),
            ("create", {"file_text": "oops"}, b"a\r\n"),
            ("view", {}, b"a\r\n"),
            ("insert", {"insert_line": 1, "new_str": "b"}, b"a\r\nb\r\n"),
            ("str_replace", {"old_str": "a", "new_str": "z"}, b"z\r\nb\r\n"),
            ("undo_edit", {}, b"a\r\nb\r\n"),
            ("undo_edit", {}, b"a\r\n"),
            ("undo_edit", {}, b""),
        ]:
            result = await tools.call(NAME, {"path": str(path), "command": command, **args})
            assert result.status == "ok"
            assert path.read_bytes() == expected
            (argv,) = sandbox.commands
            assert argv[:4] == ["python3", "-I", "-S", str(script)]
            sandbox.commands.clear()
        assert sandbox.uploads == [script]
    assert not script.parent.exists()


async def test_failed_upload_is_cleaned_up_and_start_is_retryable(monkeypatch):
    sandbox = RecordingSandbox()
    editor = EditFileTool(sandbox, enable_remote_execution=True)
    upload = sandbox.upload

    async def fail_after_upload(*args):
        await upload(*args)
        raise RuntimeError("upload failed")

    monkeypatch.setattr(sandbox, "upload", fail_after_upload)
    with pytest.raises(RuntimeError, match="upload failed"):
        await editor.start()
    assert not sandbox.uploads[0].parent.exists()
    monkeypatch.setattr(sandbox, "upload", upload)
    try:
        await asyncio.gather(editor.start(), editor.start())
        assert len(sandbox.uploads) == 2
    finally:
        await editor.close()
    assert not sandbox.uploads[-1].parent.exists()


async def test_large_request_and_undo_share_host_history(tmp_path):
    sandbox = RecordingSandbox()
    path = str(tmp_path / "large")
    original = "x" * 60_000
    specs = [{"name": NAME, "enable_remote_execution": True}]
    async with Toolbox.from_specs(specs, sandbox=sandbox) as tools:
        sandbox.writes.clear()
        await tools.call(NAME, {"command": "create", "path": path, "file_text": original})
        await tools.call(NAME, {"command": "insert", "path": path, "insert_line": 0, "new_str": "top"})
        assert Path(path).read_text() == "top\n" + original
        assert sandbox.writes == [path]
        await tools.call(NAME, {"command": "undo_edit", "path": path})
        assert sandbox.writes == [path, path]
        assert Path(path).read_text() == original
        await tools.call(NAME, {"command": "undo_edit", "path": path})
        assert Path(path).read_bytes() == b""


@pytest.mark.parametrize(
    "reply", [ExecResult(127, "", "python3 disconnected"), ExecResult(0, '{"message":', ""), ExecResult(0, "{}", "")]
)
async def test_lost_reply_does_not_repeat_a_committed_insert(tmp_path, monkeypatch, reply):
    path = tmp_path / "example"
    path.write_text("original\n")
    sandbox = RecordingSandbox()
    editor = EditFileTool(sandbox, enable_remote_execution=True)
    await editor.start()
    execute = sandbox.exec

    async def disconnect(argv, **kwargs):
        result = await execute(argv, **kwargs)
        assert result.exit_code == 0
        return reply

    try:
        with monkeypatch.context() as patch:
            sandbox.commands.clear()
            patch.setattr(sandbox, "exec", disconnect)
            with pytest.raises(RuntimeError):
                await editor.run({"command": "insert", "path": str(path), "insert_line": 1, "new_str": "once"})
            assert len(sandbox.commands) == 1
            assert path.read_text() == "original\nonce\n"
            assert not editor._history
    finally:
        await editor.close()


async def test_remote_directory_binary_and_links(tmp_path):
    target = tmp_path / "target"
    link = tmp_path / "link"
    link.symlink_to(target)
    binary = tmp_path / "binary"
    binary.write_bytes(b"\xff")
    specs = [{"name": NAME, "enable_remote_execution": True}]
    async with Toolbox.from_specs(specs, sandbox=LocalSandbox()) as tools:
        listing = await tools.call(NAME, {"command": "view", "path": str(tmp_path)})
        assert str(link) in listing.text
        error = await tools.call(NAME, {"command": "view", "path": str(binary)})
        assert error.status == "error" and "not valid UTF-8" in error.text
        await tools.call(NAME, {"command": "create", "path": str(link), "file_text": "a"})
        assert link.is_symlink() and target.read_text() == "a"
        other = tmp_path / "hardlink"
        os.link(target, other)
        await tools.call(NAME, {"command": "str_replace", "path": str(link), "old_str": "a", "new_str": "b"})
        assert other.read_text() == "b"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write a read-only file")
async def test_read_only_file_in_writable_directory(tmp_path):
    path = tmp_path / "readonly"
    path.write_text("original")
    path.chmod(0o444)
    specs = [{"name": NAME, "enable_remote_execution": True}]
    async with Toolbox.from_specs(specs, sandbox=LocalSandbox()) as tools:
        with pytest.raises(RuntimeError):
            await tools.call(NAME, {"command": "insert", "path": str(path), "insert_line": 0, "new_str": "x"})
        assert path.read_text() == "original"
