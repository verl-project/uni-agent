"""Invoke a JSON file-based driver through the public sandbox command and file APIs."""

import json
from uuid import uuid4

from .base import SandboxBackend


async def run_driver(
    sandbox: SandboxBackend,
    argv: list[str],
    payload: dict,
    *,
    workdir: str | None,
    timeout: float,
    env: dict[str, str] | None = None,
) -> dict:
    """Append a JSON input-file argument. Drivers log to stderr and return one JSON object on stdout."""
    path = f"/tmp/driver-{uuid4().hex}.json"
    try:
        await sandbox.write_file(path, json.dumps(payload))
        result = await sandbox.exec([*argv, path], workdir=workdir, env=env, timeout=timeout)
        if result.exit_code:
            raise RuntimeError(f"Sandbox driver {argv[0]} exited {result.exit_code}: {result.stderr[-2000:]}")
        response = json.loads(result.stdout)
        if not isinstance(response, dict):
            raise ValueError("Sandbox driver must return a JSON object")
        return response
    finally:
        await sandbox.exec(["rm", "-f", path], timeout=30)
