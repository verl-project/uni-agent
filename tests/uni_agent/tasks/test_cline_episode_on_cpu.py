"""Exercise two GUI model turns and workspace evaluation through the public gateway."""

import sys

import pytest

from tests.uni_agent.support import FakeTokenizer, SequencedBackend
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.gateway import _GatewayActor
from uni_agent.tasks import get_task


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gui_exit_without_polling_triggers_ci(tmp_path, monkeypatch):
    monkeypatch.setenv("UNI_AGENT_GATEWAY_BIND_ADDRESS", "127.0.0.1")
    backend = SequencedBackend(["read the file", "done"])
    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), backend)
    await actor.start()
    try:
        handle = await actor.create_session("no-poll", sampling_params={"logprobs": True})
        gui = """
import json, os, sys
from pathlib import Path
from urllib.request import Request, urlopen
messages = json.loads(Path(sys.argv[1]).read_text())["messages"]
url = os.environ["OPENAI_BASE_URL"] + "/chat/completions"
for expected in ("read the file", "done"):
    req = Request(url, json.dumps({"model": os.environ["OPENAI_MODEL"], "messages": messages, "stream": True}).encode(),
                  {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    with urlopen(req, timeout=10) as response:
        chunks = [line[6:] for line in response.read().decode().splitlines() if line.startswith("data: ")]
    assert chunks.pop() == "[DONE]"
    text = "".join(json.loads(chunk)["choices"][0]["delta"].get("content", "") for chunk in chunks)
    assert text == expected
    messages.extend([{"role":"assistant","content":text},{"role":"user","content":"file contents"}])
Path("edit.txt").write_text("saved")
print(json.dumps({"finished":True,"session_id":"plugin","end_reason":"gui_done"}))
"""
        cfg = {
            "name": "cline",
            "sandbox": {"provider": "local"},
            "workdir": str(tmp_path),
            "metadata": dict(
                instance_id="case",
                repo="repo",
                base_commit="rev",
                env="py",
                dataset="demo",
                FAIL_TO_PASS=["a"],
                PASS_TO_PASS=[],
            ),
            "prompt": [{"role": "user", "content": "inspect"}],
            "prepare_argv": [sys.executable, "-c", "print('{}')"],
            "agent": {
                "name": "cline",
                "model": {"base_url": handle.base_url, "model_name": "test-model"},
                "gui_argv": [sys.executable, "-c", gui],
            },
            "eval_argv": [
                sys.executable,
                "-c",
                "import json,pathlib; assert pathlib.Path('edit.txt').read_text()=='saved'; "
                "print(json.dumps(dict(partial=dict(status='pass'),full=dict(status='pass'))))",
            ],
        }
        result = await get_task(cfg).run()
        assert result.finished and result.reward == 1.5
        (trajectory,) = await actor.finalize_session(handle.session_id)
        trained = "".join(chr(i) for i, m in zip(trajectory.response_ids, trajectory.response_mask, strict=True) if m)
        assert trained == "read the filedone"
        assert 0 in trajectory.response_mask
        assert trajectory.response_logprobs == [-0.1 if m else 0.0 for m in trajectory.response_mask]
    finally:
        await actor.shutdown()
