"""Native app tools that execute the original OfficeBench actions."""

import asyncio
import json
from pathlib import Path

from openjiuwen.core.foundation.tool import Tool, ToolCard, ToolExposure


class OfficeBenchCommand(Tool):
    def __init__(self, app: str):
        self.app = app
        catalog = json.loads(Path(__file__).with_name("catalog.json").read_text())
        super().__init__(
            card=ToolCard(
                name=app,
                exposure=ToolExposure.DIRECT,
                parallel_safe=False,
                **catalog[app],
            ),
        )

    async def invoke(self, inputs, **kwargs) -> str:
        # Keep the schema for the model and validate arguments in dispatch.
        request = inputs
        if isinstance(inputs, dict):
            request = {key: value for key, value in inputs.items() if key != "call_goal"}
        process = await asyncio.create_subprocess_exec(
            "/usr/bin/python3", str(Path(__file__).with_name("dispatch.py")), self.app,
            cwd="/testbed",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await process.communicate(json.dumps(request).encode())
        except asyncio.CancelledError:
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        if process.returncode:
            return (stderr or stdout).decode(errors="replace").strip() or f"Action exited with status {process.returncode}"
        return stdout.decode(errors="replace").strip()

    async def stream(self, inputs, **kwargs):
        yield await self.invoke(inputs, **kwargs)
