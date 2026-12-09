"""Own the sandbox-local callback relay and durable output for one agent."""

import asyncio
import json
import shlex
from contextlib import asynccontextmanager
from pathlib import Path

from uni_agent.sandbox_pause.sandbox_pause import process_census


@asynccontextmanager
async def managed_command(sandbox, command, env):
    client = sandbox._require_sandbox()
    env = dict(env or {})
    upstream = env.get("ANTHROPIC_BASE_URL")
    if not upstream:
        raise ValueError("Sandbox pause requires a Claude callback endpoint")
    setup = await client.commands.run(
        "exec "
        + shlex.join(
            [
                "python3",
                "-c",
                "import os,tempfile; print(tempfile.mkdtemp(prefix='.uni-agent-command-',dir=os.path.expanduser('~')))",
            ]
        ),
        timeout=15,
        user=sandbox.user,
        envs=env,
    )
    directory = setup.stdout.strip()
    if not directory.startswith("/") or "\n" in directory:
        raise RuntimeError("Cannot create sandbox command output directory")
    source = Path(__file__).with_name("callback_relay.py").read_text()
    await sandbox.write_file(directory + "/relay.py", source)
    relay = await client.commands.run(
        "exec "
        + shlex.join(["python3", directory + "/relay.py", upstream, directory])
        + " > "
        + shlex.quote(directory + "/relay.stdout")
        + " 2> "
        + shlex.quote(directory + "/relay.stderr"),
        background=True,
        timeout=0,
        user=sandbox.user,
        envs=env,
    )
    try:
        try:
            async with asyncio.timeout(20):
                while True:
                    try:
                        ready = json.loads(await sandbox.read_file(directory + "/ready.json"))
                        break
                    except Exception as exc:
                        if type(exc).__name__ != "FileNotFoundException":
                            raise
                        await asyncio.sleep(0.1)
        except TimeoutError as exc:
            detail = await sandbox.read_file(directory + "/relay.stderr")
            raise RuntimeError(
                "Sandbox callback relay did not start: " + detail.decode(errors="replace")[-2000:]
            ) from exc
        await relay.disconnect()
        env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{int(ready['port'])}"
        # AgentENV lazily installs a guest socat listener for a newly opened
        # callback port. Initialize that owned infrastructure before capturing
        # the process baseline, rather than ignoring arbitrary future tools.
        health = env["ANTHROPIC_BASE_URL"] + "/__uniagent_ready"
        await client.commands.run(
            "exec "
            + shlex.join(
                [
                    "python3",
                    "-c",
                    "import urllib.request; o=urllib.request.build_opener(urllib.request.ProxyHandler({})); "
                    + "assert o.open("
                    + repr(health)
                    + ",timeout=10).read()==b'ok'",
                ]
            ),
            timeout=15,
            user=sandbox.user,
        )
        baseline = [item["key"] for item in (await process_census(client)).values()]
        command += " > " + shlex.quote(directory + "/stdout") + " 2> " + shlex.quote(directory + "/stderr")
        yield command, env, baseline, directory
    finally:
        await asyncio.shield(relay.kill())
        await relay.disconnect()
