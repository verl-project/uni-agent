"""OpenAI Chat history replay without reasoning_content keeps the chain trainable."""

import pytest

from tests.uni_agent.support import FakeTokenizer, SequencedBackend
from uni_agent.gateway.adapters.openai_chat import openai_to_internal
from uni_agent.gateway.session import GatewaySession, MessageCodec, SessionHandle

_ALLOWED_SAMPLING_KEYS = frozenset({"temperature", "top_p", "top_k", "max_tokens", "stop"})
_THINK_OPEN = "<" + "think>"
_THINK_CLOSE = "</" + "think>"


def _request(messages: list[dict]):
    return openai_to_internal(
        {"model": "model", "messages": messages},
        base_sampling_params={},
        allowed_sampling_keys=_ALLOWED_SAMPLING_KEYS,
    )


@pytest.mark.cpu
@pytest.mark.level0
def test_prefix_canonicalization_ignores_reasoning_content():
    codec = MessageCodec(FakeTokenizer())

    canonical = codec.canonicalize_message_for_prefix_comparison(
        {"role": "assistant", "content": "answer", "reasoning_content": "plan"}
    )

    assert canonical == {"role": "assistant", "content": "answer"}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_openai_chat_replay_without_reasoning_content_keeps_previous_generation_masked():
    session = GatewaySession(
        SessionHandle(session_id="thinking-replay"),
        MessageCodec(FakeTokenizer()),
    )
    first_generation = f"{_THINK_OPEN}plan{_THINK_CLOSE}answer"
    backend = SequencedBackend([first_generation, "B"])

    first = await session.run_generation(_request([{"role": "user", "content": "go"}]), backend)
    assert first.assistant_msg == {"role": "assistant", "content": "answer", "reasoning_content": "plan"}

    # OpenAI Chat clients (ReAct/DeepEyes and most external harnesses) replay
    # only the visible assistant content; they do not echo reasoning_content.
    replayed_assistant = {"role": "assistant", "content": first.assistant_msg["content"]}
    second = await session.run_generation(
        _request(
            [
                {"role": "user", "content": "go"},
                replayed_assistant,
                {"role": "user", "content": "continue"},
            ]
        ),
        backend,
    )
    assert second.assistant_msg["content"] == "B"

    (trajectory,) = await session.finalize()
    assert trajectory.extra_fields.get("rollback_count") is None
    assert sum(trajectory.response_mask) == len(first_generation) + 1
    assert trajectory.response_ids[: len(first_generation)] == [ord(char) for char in first_generation]
    model_spans = [(start, end) for start, end in trajectory.generation_spans if end > start]
    assert len(model_spans) == 2
    assert model_spans[0] == (0, len(first_generation))
