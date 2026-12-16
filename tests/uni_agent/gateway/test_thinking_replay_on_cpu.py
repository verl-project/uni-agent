"""OpenAI Chat replay without reasoning_content keeps the chain trainable."""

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
@pytest.mark.asyncio
async def test_openai_chat_replay_without_reasoning_content_keeps_previous_generation_trainable():
    codec = MessageCodec(FakeTokenizer())
    assert codec.canonicalize_message_for_prefix_comparison(
        {"role": "assistant", "content": "answer", "reasoning_content": "plan"}
    ) == {"role": "assistant", "content": "answer"}

    session = GatewaySession(SessionHandle(session_id="thinking-replay"), codec)
    first_generation = f"{_THINK_OPEN}plan{_THINK_CLOSE}answer"
    backend = SequencedBackend([first_generation, "B"])

    first = await session.run_generation(_request([{"role": "user", "content": "go"}]), backend)
    assert first.assistant_msg == {"role": "assistant", "content": "answer", "reasoning_content": "plan"}

    # OpenAI Chat clients replay only the visible assistant content.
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
    assert trajectory.response_ids[: len(first_generation)] == [ord(char) for char in first_generation]
    assert len(trajectory.response_mask) == len(trajectory.response_ids)
    assert sum(trajectory.response_mask) == len(first_generation) + 1
    assert all(trajectory.response_mask[: len(first_generation)])
    assert trajectory.response_mask[-1] == 1


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_explicit_reasoning_mismatch_does_not_reuse_visible_sibling_chain():
    tokenizer = FakeTokenizer()
    session = GatewaySession(SessionHandle(session_id="reasoning-mismatch"), MessageCodec(tokenizer))
    backend = SequencedBackend([f"{_THINK_OPEN}planB{_THINK_CLOSE}answer", f"{_THINK_OPEN}planA{_THINK_CLOSE}answer", "C"])

    await session.run_generation(_request([{"role": "user", "content": "go"}]), backend)
    await session.run_generation(_request([{"role": "user", "content": "go"}]), backend)
    # Explicitly replay planB: it must continue planB's chain, not the newer visible sibling planA.
    await session.run_generation(
        _request(
            [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "answer", "reasoning_content": "planB"},
                {"role": "user", "content": "continue"},
            ]
        ),
        backend,
    )

    trajectories = await session.finalize()
    decoded = [tokenizer.decode(trajectory.response_ids) for trajectory in trajectories]
    continued = [text for text in decoded if "C" in text]
    assert len(continued) == 1
    assert "planB" in continued[0] and "planA" not in continued[0]
