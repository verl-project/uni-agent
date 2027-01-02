# Sandbox lifecycle, execution errors, and file access

Checked against `be7acb0039dc4302ceb19c1c04cf3c085641d76a`. Paths are relative to the repository. Use this guide for startup failures, execution timeouts, lost remote environments, file transfers, or runner interpreter paths.

A Sandbox exposes command execution and file access. Its provider decides where commands run and how to create and destroy the environment. The Task usually owns this lifecycle; the Agent gets an already started instance.

| File | Start here |
| --- | --- |
| [base.py](../../../../uni_agent/sandbox/base.py) | `SandboxConfig`, `SandboxBackend`, `Sandbox`, `ExecResult` |
| [registry.py](../../../../uni_agent/sandbox/registry.py) | `register_sandbox`, `build_sandbox` |
| [local.py](../../../../uni_agent/sandbox/local.py) | `LocalSandbox.from_config`, `_exec`, direct file reads and writes |
| [docker.py](../../../../uni_agent/sandbox/docker.py) | `DockerSandbox.write_file` sends data through Docker exec's stdin; it does not use the base implementation's chunked write path. |

## Startup and shutdown

```text
Task.build_sandbox -> build_sandbox(config) -> provider.from_config
  -> async with sandbox -> __aenter__ -> _run_start -> provider.start
  -> Agent or reward code calls exec, read_file, write_file
  -> __aexit__ -> provider.stop
```

`SANDBOX_STARTUP_TIMEOUT` bounds the base startup wrapper. A failed `__aenter__` does not automatically trigger `__aexit__`, so the failure path attempts cleanup itself. That stop has its own `SANDBOX_STOP_TIMEOUT`; a nonpositive value leaves cleanup without a time limit. Cancellation does not take the ordinary retry path.

Failed-start cleanup uses a shield helper. A cleanup timeout or stop exception only produces a warning: cleanup is best effort, not proof the resource was released. Normal `__aexit__` and `entered` await stop directly without the same shield or timeout wrapper. Sandbox has no general abort interface comparable to Gateway's `abort_session`.

## Command and error handling

```text
exec(argv) -> provider._exec -> ExecResult, or classify the exception in the base implementation
exec_shell(script) -> exec(["bash", "-c", script])
```

The base implementation handles fatal errors and timeouts before using `is_alive()` to distinguish other errors from a lost environment. A recognized nonfatal timeout becomes `exit_code=-1`. For another exception, a live environment yields `127`; if the environment is unavailable, the exception is re-raised. A command returning its own nonzero code follows a different path from the execution entry point raising an exception.

The base `is_alive` returns True by default. Whether this signals real remote liveness depends on the provider override. Likewise, the base `_is_timeout_error` recognizes standard timeouts; check the provider for SDK-specific exception types.

## Provider boundaries

- `LocalSandbox` runs a host subprocess and accesses host files directly. It provides no container isolation and rejects `image`, `image_mounts`, and `executable_paths`. A shared configuration field does not imply that every provider supports it.
- `exec` takes an argument vector; `exec_shell` takes a shell string. Identify the entry point before investigating quoting, environment variables, or pipes.
- Tools use the `SandboxBackend` interface. A substitute implementing it need not implement the whole Sandbox lifecycle.
- A running Agent process does not establish that it can reach the Gateway model endpoint. Check endpoint reachability separately from Sandbox liveness.

## Verify a provider

1. Record the actual provider and final `SandboxConfig`. Check that the entry point invoked start.
2. Try a minimal exec, read, and write. Capture exit code, stdout, stderr, and exception type.
3. For startup cleanup consult [test_startup_cleanup.py](../../../../tests/uni_agent/sandbox/test_startup_cleanup.py); for error classification consult [test_exec_error_policy.py](../../../../tests/uni_agent/sandbox/test_exec_error_policy.py).
4. Check `executable_paths` in [test_executable_paths.py](../../../../tests/uni_agent/sandbox/test_executable_paths.py) and in the target provider.
5. LocalSandbox results do not establish behavior for another provider. See [launch-sandbox.md](../../../../docs/source/quickstart/launch-sandbox.md) for startup instructions.
