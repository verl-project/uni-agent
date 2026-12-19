"""Unit tests for the shared sandbox ``exec`` error policy and provider wiring.

The refactor split every provider's data plane into a private :meth:`Sandbox._exec`
primitive plus one public :meth:`Sandbox.exec` wrapper that applies a single error
policy for all backends:

* a timeout (per :meth:`Sandbox._is_timeout_error`) -> ``exit_code == -1``;
* any other failure re-raises when the sandbox is no longer alive
  (:meth:`Sandbox.is_alive` -> ``False``), i.e. an infra fault worth surfacing;
* otherwise (sandbox still alive) -> ``exit_code == 127`` carrying the error text
  on ``stderr`` so one bad command can't crash the caller.

These pin that policy with a tiny in-memory fake, then check the real providers
wire their overrides in (``_exec`` primitive, ``is_alive`` liveness probe, and the
``_is_timeout_error`` name-matching). No real SDK / network -- runs fast under
``pytest`` (or ``python`` on this file).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from uni_agent.sandbox.base import ExecResult, Sandbox
from uni_agent.sandbox.registry import get_sandbox_cls


class _FakeSandbox(Sandbox):
    """Drive :meth:`Sandbox.exec` with a preset ``_exec`` result / error / liveness."""

    provider = "fake"

    def __init__(self, *, result: ExecResult | None = None, error: BaseException | None = None, alive: bool = True):
        self._result = result
        self._error = error
        self._alive = alive
        self.calls: list[dict] = []

    async def start(self) -> None:  # pragma: no cover - trivial
        pass

    async def stop(self) -> None:  # pragma: no cover - trivial
        pass

    async def is_alive(self) -> bool:
        return self._alive

    async def _exec(self, argv, *, timeout=None, workdir=None, env=None) -> ExecResult:
        self.calls.append({"argv": list(argv), "timeout": timeout, "workdir": workdir, "env": env})
        if self._error is not None:
            raise self._error
        return self._result if self._result is not None else ExecResult(exit_code=0, stdout="ok", stderr="")


# --------------------------- exec() error policy ---------------------------


@pytest.mark.cpu
@pytest.mark.level0
def test_success_passes_through_and_forwards_args():
    sb = _FakeSandbox(result=ExecResult(exit_code=0, stdout="hi", stderr=""))
    res = asyncio.run(sb.exec(["echo", "hi"], timeout=7, workdir="/w", env={"A": "1"}))
    assert (res.exit_code, res.stdout, res.stderr) == (0, "hi", "")
    assert sb.calls == [{"argv": ["echo", "hi"], "timeout": 7, "workdir": "/w", "env": {"A": "1"}}]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("exc", [asyncio.TimeoutError(), TimeoutError("slow")])
def test_timeout_becomes_exit_code_minus_one(exc):
    sb = _FakeSandbox(error=exc)
    res = asyncio.run(sb.exec(["sleep", "100"], timeout=5))
    assert res.exit_code == -1
    assert res.stdout == ""
    assert "exec timed out after 5" in res.stderr


@pytest.mark.cpu
@pytest.mark.level0
def test_non_timeout_error_downgrades_to_127_when_alive():
    sb = _FakeSandbox(error=RuntimeError("no such file"), alive=True)
    res = asyncio.run(sb.exec(["missing-bin"]))
    assert res.exit_code == 127
    assert res.stdout == ""
    assert res.stderr == "no such file"  # exact backend message, verbatim


@pytest.mark.cpu
@pytest.mark.level0
def test_non_timeout_error_reraises_when_sandbox_dead():
    boom = RuntimeError("backend gone")
    sb = _FakeSandbox(error=boom, alive=False)
    with pytest.raises(RuntimeError) as excinfo:
        asyncio.run(sb.exec(["whoami"]))
    assert excinfo.value is boom  # the original infra fault, re-raised unchanged


@pytest.mark.cpu
@pytest.mark.level0
def test_timeout_wins_over_liveness_even_when_dead():
    # A timeout is classified before the liveness check, so it never re-raises.
    sb = _FakeSandbox(error=TimeoutError(), alive=False)
    res = asyncio.run(sb.exec(["x"], timeout=3))
    assert res.exit_code == -1
    assert res.transport_error is True


@pytest.mark.cpu
@pytest.mark.level0
def test_transport_error_flag_distinguishes_downgraded_errors_from_normal_exits():
    ok_sb = _FakeSandbox(result=ExecResult(exit_code=127, stdout="", stderr="python3: not found"))
    normal_127 = asyncio.run(ok_sb.exec(["python3"]))
    assert normal_127.exit_code == 127
    assert normal_127.transport_error is False

    err_sb = _FakeSandbox(error=RuntimeError("websocket reset"), alive=True)
    downgraded = asyncio.run(err_sb.exec(["python3"]))
    assert downgraded.exit_code == 127
    assert downgraded.transport_error is True


@pytest.mark.cpu
@pytest.mark.level0
def test_exec_idempotent_retries_transient_errors_and_invalid_output():
    class _SequenceSandbox(Sandbox):
        provider = "seq"

        def __init__(self, outcomes: list[ExecResult | BaseException], *, fatal: bool = False):
            self._outcomes = list(outcomes)
            self._fatal = fatal
            self.calls = 0

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def _is_fatal_exec_error(self, exc: BaseException) -> bool:
            return self._fatal

        async def _exec(self, argv, *, timeout=None, workdir=None, env=None) -> ExecResult:
            del argv, timeout, workdir, env
            self.calls += 1
            item = self._outcomes.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

    # Transient timeout -> retry -> valid JSON succeeds.
    sb_timeout = _SequenceSandbox([TimeoutError("drop"), ExecResult(exit_code=0, stdout='{"ok": true}', stderr="")])
    res = asyncio.run(sb_timeout.exec_idempotent(["cmd"], retries=1, backoff_s=0.0))
    assert (res.exit_code, res.stdout, res.transport_error, sb_timeout.calls) == (0, '{"ok": true}', False, 2)

    # Truncated stdout rejected by is_valid -> retry -> valid output succeeds.
    sb_trunc = _SequenceSandbox(
        [
            ExecResult(exit_code=0, stdout='{"ok":', stderr=""),
            ExecResult(exit_code=0, stdout='{"ok": true}', stderr=""),
        ]
    )
    res2 = asyncio.run(
        sb_trunc.exec_idempotent(["cmd"], retries=1, backoff_s=0.0, is_valid=lambda r: r.stdout.endswith("}"))
    )
    assert (res2.stdout, sb_trunc.calls) == ('{"ok": true}', 2)

    # Fatal provider error propagates immediately on attempt 1 with zero retries.
    sb_fatal = _SequenceSandbox([RuntimeError("pod gone"), ExecResult(exit_code=0, stdout="ok", stderr="")], fatal=True)
    with pytest.raises(RuntimeError, match="pod gone"):
        asyncio.run(sb_fatal.exec_idempotent(["cmd"], retries=2, backoff_s=0.0))
    assert sb_fatal.calls == 1


@pytest.mark.cpu
@pytest.mark.level0
def test_gke_fatal_exec_error_classifies_dead_pod_errors():
    from uni_agent.sandbox.gke import GKEAgentSandbox

    sb = GKEAgentSandbox(image="python:3.12")
    status_404 = type("ApiException", (Exception,), {"status": 404})("not found")
    assert sb._is_fatal_exec_error(status_404) is True
    assert (
        sb._is_fatal_exec_error(RuntimeError('Handshake status 500 ... container not found ("agent-runtime")')) is True
    )
    assert sb._is_fatal_exec_error(RuntimeError("Handshake status 404 Not Found")) is True
    assert sb._is_fatal_exec_error(RuntimeError("pod foo-123 not found")) is True
    assert sb._is_fatal_exec_error(RuntimeError("container agent-runtime is not valid for pod foo-123")) is True
    assert sb._is_fatal_exec_error(RuntimeError("502 Bad Gateway temporary disconnect")) is False
    # Command timeouts that happen to capture dead-pod phrases in stdout/stderr must NOT be fatal.
    assert sb._is_fatal_exec_error(TimeoutError('container not found ("agent-runtime")')) is False
    assert sb._is_fatal_exec_error(TimeoutError("pod foo-123 not found")) is False

    async def _timeout_with_dead_pod_text(*_args, **_kwargs) -> ExecResult:
        raise TimeoutError("kubectl: container not found in output")

    sb._exec = _timeout_with_dead_pod_text  # type: ignore[method-assign]
    res = asyncio.run(sb.exec(["kubectl", "logs"], timeout=5))
    assert res.exit_code == -1
    assert res.transport_error is True
    assert "exec timed out after 5" in res.stderr


@pytest.mark.cpu
@pytest.mark.level0
def test_exec_shell_wraps_in_non_login_bash():
    sb = _FakeSandbox(result=ExecResult(exit_code=0, stdout="", stderr=""))
    asyncio.run(sb.exec_shell("echo hi", timeout=3, workdir="/tmp"))
    assert sb.calls[0]["argv"] == ["bash", "-c", "echo hi"]
    assert sb.calls[0]["timeout"] == 3
    assert sb.calls[0]["workdir"] == "/tmp"


# --------------------------- overridable hooks ---------------------------


class _NoIsAlive(Sandbox):
    """Uses the base defaults for ``is_alive`` / ``_is_timeout_error`` (no override)."""

    provider = "noisalive"

    async def start(self) -> None:  # pragma: no cover - trivial
        pass

    async def stop(self) -> None:  # pragma: no cover - trivial
        pass

    async def _exec(self, argv, *, timeout=None, workdir=None, env=None) -> ExecResult:
        raise RuntimeError("kaboom")


@pytest.mark.cpu
@pytest.mark.level0
def test_base_is_alive_defaults_true_so_errors_downgrade():
    sb = _NoIsAlive()
    assert asyncio.run(sb.is_alive()) is True
    res = asyncio.run(sb.exec(["x"]))
    assert res.exit_code == 127 and res.stderr == "kaboom"


class _CustomTimeout(Exception):
    pass


class _CustomTimeoutSandbox(_FakeSandbox):
    def _is_timeout_error(self, exc: BaseException) -> bool:
        return isinstance(exc, _CustomTimeout) or super()._is_timeout_error(exc)


@pytest.mark.cpu
@pytest.mark.level0
def test_is_timeout_error_override_is_honored_by_exec():
    sb = _CustomTimeoutSandbox(error=_CustomTimeout("slow"))
    res = asyncio.run(sb.exec(["x"], timeout=9))
    assert res.exit_code == -1
    assert "exec timed out after 9" in res.stderr


# --------------------------- provider wiring ---------------------------

_PROVIDERS = ["local", "docker", "e2b", "modal", "vefaas", "openyuanrong", "gke_agent_sandbox", "boxd"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("name", _PROVIDERS)
def test_provider_implements_private_exec_and_shares_public_exec(name):
    cls = get_sandbox_cls(name)
    assert "_exec" in cls.__dict__, f"{name} must implement the _exec primitive"
    assert "exec" not in cls.__dict__, f"{name} must not override the shared public exec()"
    assert cls.exec is Sandbox.exec


@pytest.mark.cpu
@pytest.mark.level0
def test_local_file_operations_use_host_filesystem(tmp_path):
    from uni_agent.sandbox.local import LocalSandbox

    sandbox = LocalSandbox()
    sandbox_file = tmp_path / "sandbox" / "data.bin"
    upload_source = tmp_path / "upload.bin"
    uploaded_file = tmp_path / "sandbox" / "uploaded.bin"
    downloaded_file = tmp_path / "download" / "result.bin"
    upload_source.write_bytes(b"\x00upload\xff")

    async def run() -> None:
        await sandbox.write_file(str(sandbox_file), b"\x00sandbox\xff")
        assert await sandbox.read_file(str(sandbox_file)) == b"\x00sandbox\xff"

        await sandbox.upload_file(upload_source, str(uploaded_file))
        assert await sandbox.read_file(str(uploaded_file)) == b"\x00upload\xff"

        await sandbox.download_file(str(uploaded_file), downloaded_file)

    asyncio.run(run())
    assert downloaded_file.read_bytes() == b"\x00upload\xff"


def _named_exc(name: str) -> Exception:
    """An exception whose class name matches a provider's SDK timeout type."""
    return type(name, (Exception,), {})()


@pytest.mark.cpu
@pytest.mark.level0
def test_vefaas_recognizes_its_timeout_by_name(monkeypatch):
    monkeypatch.setenv("VEFAAS_FUNCTION_ID", "fid")
    monkeypatch.setenv("VEFAAS_FUNCTION_ROUTE", "route")
    from uni_agent.sandbox.vefaas import VefaasSandbox

    sb = VefaasSandbox()
    assert sb._is_timeout_error(_named_exc("CommandTimeoutError")) is True
    assert sb._is_timeout_error(TimeoutError()) is True
    assert sb._is_timeout_error(RuntimeError("other")) is False


@pytest.mark.cpu
@pytest.mark.level0
def test_modal_inherits_base_timeout_check():
    from uni_agent.sandbox.modal import ModalSandbox

    assert "_is_timeout_error" not in ModalSandbox.__dict__
    sb = ModalSandbox()
    assert sb._is_timeout_error(TimeoutError()) is True
    assert sb._is_timeout_error(RuntimeError("other")) is False


@pytest.mark.cpu
@pytest.mark.level0
def test_openyuanrong_recognizes_its_timeout():
    from uni_agent.sandbox.openyuanrong import OpenyuanrongSandbox

    sb = OpenyuanrongSandbox(image="python:3.12")
    assert sb._is_timeout_error(RuntimeError("Command timed out after 60 seconds")) is True
    assert sb._is_timeout_error(TimeoutError()) is True
    assert sb._is_timeout_error(RuntimeError("other")) is False


@pytest.mark.cpu
@pytest.mark.level0
def test_openyuanrong_exec_preserves_command_failure():
    from uni_agent.sandbox.openyuanrong import OpenyuanrongSandbox

    sdk_result = SimpleNamespace(exit_code=2, stdout="partial output\n", stderr="request timed out after 5 seconds\n")
    sb = OpenyuanrongSandbox(image="python:3.12")
    sb._sandbox = SimpleNamespace(
        commands=SimpleNamespace(run=lambda *args, **kwargs: sdk_result),
        is_running=lambda: True,
    )

    result = asyncio.run(sb.exec(["example-command"]))

    assert result == ExecResult(exit_code=2, stdout="partial output\n", stderr="request timed out after 5 seconds\n")


# --------------------------- provider is_alive() liveness ---------------------------


@pytest.mark.cpu
@pytest.mark.level0
def test_modal_is_alive_false_before_start():
    from uni_agent.sandbox.modal import ModalSandbox

    assert asyncio.run(ModalSandbox().is_alive()) is False


@pytest.mark.cpu
@pytest.mark.level0
def test_docker_is_alive_false_before_start():
    from uni_agent.sandbox.docker import DockerSandbox

    assert asyncio.run(DockerSandbox().is_alive()) is False


@pytest.mark.cpu
@pytest.mark.level0
def test_vefaas_is_alive_false_before_start(monkeypatch):
    monkeypatch.setenv("VEFAAS_FUNCTION_ID", "fid")
    monkeypatch.setenv("VEFAAS_FUNCTION_ROUTE", "route")
    from uni_agent.sandbox.vefaas import VefaasSandbox

    assert asyncio.run(VefaasSandbox().is_alive()) is False


@pytest.mark.cpu
@pytest.mark.level0
def test_openyuanrong_is_alive_false_before_start():
    from uni_agent.sandbox.openyuanrong import OpenyuanrongSandbox

    assert asyncio.run(OpenyuanrongSandbox(image="python:3.12").is_alive()) is False


def _fake_modal_sandbox(*, poll_returns=None, poll_raises: BaseException | None = None):
    """Stand-in for ``modal.Sandbox`` exposing just ``poll.aio()`` (what is_alive uses)."""

    class _Poll:
        async def aio(self):
            if poll_raises is not None:
                raise poll_raises
            return poll_returns

    class _Sandbox:
        poll = _Poll()

    return _Sandbox()


@pytest.mark.cpu
@pytest.mark.level0
def test_modal_is_alive_true_while_task_running():
    from uni_agent.sandbox.modal import ModalSandbox

    sb = ModalSandbox()
    sb._sandbox = _fake_modal_sandbox(poll_returns=None)  # None -> still running
    assert asyncio.run(sb.is_alive()) is True


@pytest.mark.cpu
@pytest.mark.level0
def test_modal_is_alive_false_when_terminated():
    from uni_agent.sandbox.modal import ModalSandbox

    sb = ModalSandbox()
    sb._sandbox = _fake_modal_sandbox(poll_returns=0)  # exit code -> terminated
    assert asyncio.run(sb.is_alive()) is False


@pytest.mark.cpu
@pytest.mark.level0
def test_modal_is_alive_false_and_swallows_poll_errors():
    from uni_agent.sandbox.modal import ModalSandbox

    sb = ModalSandbox()
    sb._sandbox = _fake_modal_sandbox(poll_raises=RuntimeError("connection lost"))
    assert asyncio.run(sb.is_alive()) is False  # must never raise


# --------------------------- veFaaS multi-function selection ---------------------------


@pytest.mark.cpu
@pytest.mark.level0
def test_vefaas_single_function_pair(monkeypatch):
    monkeypatch.setenv("VEFAAS_FUNCTION_ID", "fid")
    monkeypatch.setenv("VEFAAS_FUNCTION_ROUTE", "route")
    from uni_agent.sandbox.vefaas import VefaasSandbox

    sb = VefaasSandbox()
    assert (sb._function_id, sb._function_route) == ("fid", "route")


@pytest.mark.cpu
@pytest.mark.level0
def test_vefaas_multi_function_pairs_by_index(monkeypatch):
    # Comma-separated ids/routes pair up one-to-one; whitespace is trimmed.
    monkeypatch.setenv("VEFAAS_FUNCTION_ID", "fid1, fid2 ,fid3")
    monkeypatch.setenv("VEFAAS_FUNCTION_ROUTE", "route1,route2,route3")
    from uni_agent.sandbox import vefaas as vefaas_mod

    expected = [("fid1", "route1"), ("fid2", "route2"), ("fid3", "route3")]
    choices = iter(expected)

    def pick(items):
        assert items == expected
        return next(choices)

    monkeypatch.setattr(vefaas_mod.random, "choice", pick)
    seen = []
    for fid, route in expected:
        sb = vefaas_mod.VefaasSandbox()
        assert (sb._function_id, sb._function_route) == (fid, route)
        seen.append((sb._function_id, sb._function_route))
    assert seen == expected


@pytest.mark.cpu
@pytest.mark.level0
def test_vefaas_mismatched_pair_counts_raise(monkeypatch):
    monkeypatch.setenv("VEFAAS_FUNCTION_ID", "fid1,fid2")
    monkeypatch.setenv("VEFAAS_FUNCTION_ROUTE", "route1")
    from uni_agent.sandbox.vefaas import VefaasSandbox

    with pytest.raises(ValueError, match="pair up one-to-one"):
        VefaasSandbox()


@pytest.mark.cpu
@pytest.mark.level0
def test_vefaas_missing_function_env_raises(monkeypatch):
    monkeypatch.delenv("VEFAAS_FUNCTION_ID", raising=False)
    monkeypatch.setenv("VEFAAS_FUNCTION_ROUTE", "route")
    from uni_agent.sandbox.vefaas import VefaasSandbox

    with pytest.raises(ValueError, match="VEFAAS_FUNCTION_ID is not set"):
        VefaasSandbox()


@pytest.mark.cpu
@pytest.mark.level0
def test_vefaas_install_command_downloads_then_execs():
    from uni_agent.sandbox.vefaas import _install_command

    command = _install_command("token123")
    assert command.startswith("curl -fsSL ")
    assert " -o /tmp/swe-rex-install.sh && exec bash /tmp/swe-rex-install.sh token123" in command
    assert "| bash" not in command
    assert "bash -s" not in command


@pytest.mark.cpu
@pytest.mark.level0
def test_local_sandbox_timeout_marks_transport_error_for_exec_idempotent():
    from uni_agent.sandbox.local import LocalSandbox

    sb = LocalSandbox()
    attempts = 0
    orig_exec = sb._exec

    async def _counting_exec(argv, **kwargs):
        nonlocal attempts
        attempts += 1
        return await orig_exec(argv, **kwargs)

    sb._exec = _counting_exec  # type: ignore[method-assign]
    res = asyncio.run(sb.exec_idempotent(["sleep", "1"], timeout=0.05, retries=1, backoff_s=0.0))
    assert res.exit_code == -1
    assert res.transport_error is True
    assert attempts == 2


@pytest.mark.cpu
@pytest.mark.level0
def test_vefaas_timeout_and_sdk_error_mark_transport_error(monkeypatch):
    import sys
    import types

    monkeypatch.setenv("VEFAAS_FUNCTION_ID", "fid")
    monkeypatch.setenv("VEFAAS_FUNCTION_ROUTE", "route")

    class _CommandTimeoutError(Exception):
        pass

    class _SwerexException(Exception):
        pass

    class _Command:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    swerex_mod = types.ModuleType("swerex")
    exc_mod = types.ModuleType("swerex.exceptions")
    exc_mod.CommandTimeoutError = _CommandTimeoutError  # type: ignore[attr-defined]
    exc_mod.SwerexException = _SwerexException  # type: ignore[attr-defined]
    rt_mod = types.ModuleType("swerex.runtime")
    abs_mod = types.ModuleType("swerex.runtime.abstract")
    abs_mod.Command = _Command  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "swerex", swerex_mod)
    monkeypatch.setitem(sys.modules, "swerex.exceptions", exc_mod)
    monkeypatch.setitem(sys.modules, "swerex.runtime", rt_mod)
    monkeypatch.setitem(sys.modules, "swerex.runtime.abstract", abs_mod)

    from uni_agent.sandbox.vefaas import VefaasSandbox

    outcomes: list[object] = [
        _CommandTimeoutError("timed out"),
        _SwerexException("transient sdk error"),
        SimpleNamespace(exit_code=2, stdout="", stderr="normal failure"),
    ]

    class _FakeRuntime:
        async def execute(self, cmd):
            del cmd
            item = outcomes.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

    sb = VefaasSandbox()
    sb._runtime = _FakeRuntime()

    res = asyncio.run(sb.exec_idempotent(["cmd"], retries=2, backoff_s=0.0))
    assert res.exit_code == 2
    assert res.transport_error is False
    assert outcomes == []


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
