import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.uni_agent.support import FakeTokenizer, SequencedBackend
from uni_agent.gateway.session import GatewaySession, MessageCodec, SessionHandle
from uni_agent.gateway.session.tree_session import TreeGatewaySession

pytestmark = [pytest.mark.cpu, pytest.mark.level0]
CALL = '{"name":"Edit","arguments":{"file_path":"a.txt","old_string":"x","new_string":"y"}}'
DEFAULTS = {"Edit": {"replace_all": False}}


class Codec(MessageCodec):
    async def _extract_tool_calls(self, response_ids, tools, parser_name):
        text = self._tokenizer.decode(response_ids)
        if text == CALL:
            return "", [SimpleNamespace(**json.loads(text))]
        return text, []


@pytest.mark.parametrize("cls", [GatewaySession, TreeGatewaySession])
@pytest.mark.parametrize(
    "change", ["default", "disabled", "changed", "string", "numeric", "id", "result", "text", "other", "missing"]
)
@pytest.mark.asyncio
async def test_echo_requires_verified_default_and_matching_result(cls, change):
    session = cls(
        SessionHandle("echo"),
        Codec(FakeTokenizer(), tool_parser_name="mock"),
        prompt_length=1024,
        response_length=2048,
        tool_echo_defaults=None if change == "disabled" else DEFAULTS,
    )
    backend = SequencedBackend([CALL, "done", "end"])
    req = {
        "messages": [{"role": "user", "content": "edit"}],
        "sampling_params": {},
        "tools": [{"type": "function", "function": {"name": "Edit", "parameters": {"type": "object"}}}],
    }
    first = await session.run_generation(req, backend)
    echo = deepcopy(first.assistant_msg)
    call = echo["tool_calls"][0]
    result = {"role": "tool", "tool_call_id": call["id"], "content": "ok"}
    args = call["function"]["arguments"]
    args["replace_all"] = {"changed": True, "string": "false", "numeric": 0}.get(change, False)
    if change == "id":
        call["id"] = "other"
    if change == "result":
        result["tool_call_id"] = "other"
    if change == "text":
        echo["content"] = "different"
    if change == "other":
        args["file_path"] = "b.txt"
    if change == "missing":
        result = {"role": "user", "content": "continue"}
    history = [*req["messages"], echo, result]
    snapshot = deepcopy(history)
    second = await session.run_generation({**req, "messages": history}, backend)
    assert history == snapshot
    if change == "default":
        follow = [*history, second.assistant_msg, {"role": "user", "content": "continue"}]
        await session.run_generation({**req, "messages": follow}, backend)
    outputs = await session.finalize()
    assert len(outputs) == 1
    trajectory = outputs[0]
    trained = FakeTokenizer().decode(
        [t for t, m in zip(trajectory.response_ids, trajectory.response_mask, strict=True) if m]
    )
    assert trained == (CALL + "doneend" if change == "default" else "done")


@pytest.mark.parametrize("invalid", [[], {"Edit": {}}, {"Edit": {"replace_all": 0}}])
def test_invalid_defaults(invalid):
    with pytest.raises(ValueError, match="tool_echo_defaults"):
        GatewaySession(SessionHandle("bad"), Codec(FakeTokenizer()), tool_echo_defaults=invalid)


@pytest.mark.asyncio
@pytest.mark.parametrize("tree", [False, True])
async def test_anthropic_echo_keeps_sampled_ids(monkeypatch, tree):
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    monkeypatch.setattr(MessageCodec, "_extract_tool_calls", Codec._extract_tool_calls)
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            tool_parser_name="fixture",
            use_tree_trajectory_manager=tree,
            tool_echo_defaults=DEFAULTS,
        ),
        SequencedBackend([CALL, "ok"]),
    )
    actor._server_base_url = "http://test"
    await actor.create_session("one")
    tools = [{"name": "Edit", "input_schema": {"type": "object"}}]
    user = {"role": "user", "content": "edit"}
    response = await actor._handle_anthropic_messages("one", {"max_tokens": 256, "tools": tools, "messages": [user]})
    block = json.loads(response.body)["content"][0]
    assert block["type"] == "tool_use"
    block["input"]["replace_all"] = False
    receipt = {"type": "tool_result", "tool_use_id": block["id"], "content": "applied"}
    await actor._handle_anthropic_messages(
        "one",
        {
            "max_tokens": 256,
            "tools": tools,
            "messages": [user, {"role": "assistant", "content": [block]}, {"role": "user", "content": [receipt]}],
        },
    )
    (trajectory,) = await actor.finalize_session("one")
    assert trajectory.response_ids[: len(CALL)] == FakeTokenizer().encode(CALL)
    assert trajectory.response_mask[: len(CALL)] == [1] * len(CALL)
    assert sum(trajectory.response_mask) == len(CALL) + 2
