"""OpenAI Chat replay without reasoning_content keeps the chain trainable."""

import pytest

from tests.uni_agent.support import FakeTokenizer, SequencedBackend
from uni_agent.gateway.adapters.openai_chat import openai_to_internal
from uni_agent.gateway.session import GatewaySession, MessageCodec, SessionHandle
from uni_agent.gateway.session.tree_session import TreeGatewaySession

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


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_earlier_turn_reasoning_conflict_rejects_last_assistant_rollback():
    tokenizer = FakeTokenizer()
    session = GatewaySession(SessionHandle(session_id="rollback-earlier-conflict"), MessageCodec(tokenizer))
    first_generation = f"{_THINK_OPEN}plan1{_THINK_CLOSE}answer1"
    second_generation = f"{_THINK_OPEN}plan2{_THINK_CLOSE}answer2"
    backend = SequencedBackend([first_generation, second_generation, "C"])
    user_one = {"role": "user", "content": "go"}
    user_two = {"role": "user", "content": "continue"}
    assistant_one = {"role": "assistant", "content": "answer1", "reasoning_content": "plan1"}
    await session.run_generation(_request([user_one]), backend)
    await session.run_generation(_request([user_one, assistant_one, user_two]), backend)

    # The earlier assistant conflicts, while the rewritten last assistant keeps
    # the same visible content (so its prefix hash still matches). Rollback
    # would retain the conflicting earlier turn, so no chain may be reused.
    rewritten_assistant = {"role": "assistant", "content": "answer2", "reasoning_content": "rewritten-plan2"}
    third = await session.run_generation(
        _request(
            [
                user_one,
                {"role": "assistant", "content": "answer1", "reasoning_content": "conflicting-plan1"},
                user_two,
                rewritten_assistant,
                {"role": "user", "content": "next"},
            ]
        ),
        backend,
    )
    assert third.assistant_msg["content"] == "C"
    assert session.snapshot_state()["rollback_count"] == 0
    assert len(session.active_chains) == 2

    trajectories = await session.finalize()
    assert len(trajectories) == 2
    decoded = [tokenizer.decode(trajectory.response_ids) for trajectory in trajectories]
    retained = next(text for text in decoded if "C" not in text)
    assert "plan1" in retained and "plan2" in retained
    assert sum("C" in text for text in decoded) == 1
    assert all(trajectory.extra_fields.get("rollback_count") is None for trajectory in trajectories)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_last_assistant_reasoning_conflict_still_allows_rollback_when_retained_prefix_matches():
    tokenizer = FakeTokenizer()
    session = GatewaySession(SessionHandle(session_id="rollback-last-conflict"), MessageCodec(tokenizer))
    first_generation = f"{_THINK_OPEN}plan1{_THINK_CLOSE}answer1"
    second_generation = f"{_THINK_OPEN}plan2{_THINK_CLOSE}answer2"
    backend = SequencedBackend([first_generation, second_generation, "C"])
    user_one = {"role": "user", "content": "go"}
    user_two = {"role": "user", "content": "continue"}
    assistant_one = {"role": "assistant", "content": "answer1", "reasoning_content": "plan1"}
    await session.run_generation(_request([user_one]), backend)
    await session.run_generation(_request([user_one, assistant_one, user_two]), backend)

    third = await session.run_generation(
        _request(
            [
                user_one,
                # Visible-only replay of the retained turn must still backfill
                # its stored reasoning; only the replaced last turn conflicts.
                {"role": "assistant", "content": "answer1"},
                user_two,
                {"role": "assistant", "content": "answer2", "reasoning_content": "rewritten-plan2"},
                {"role": "user", "content": "next"},
            ]
        ),
        backend,
    )
    assert third.assistant_msg["content"] == "C"
    assert session.snapshot_state()["rollback_count"] == 1
    history = session.active_chains[0].message_history
    assert history[1]["reasoning_content"] == "plan1"
    assert history[3]["reasoning_content"] == "rewritten-plan2"

    (trajectory,) = await session.finalize()
    assert trajectory.extra_fields["rollback_count"] == 1
    assert trajectory.extra_fields["rollback_dropped_trainable_tokens_total"] == len(second_generation)
    assert trajectory.response_mask[: len(first_generation)] == [1] * len(first_generation)
    assert sum(trajectory.response_mask) == len(first_generation) + len("C")


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("session_cls", [GatewaySession, TreeGatewaySession])
async def test_visible_only_replay_preserves_reasoning_evidence_for_later_conflict(session_cls):
    tokenizer = FakeTokenizer()
    session = session_cls(
        SessionHandle(session_id=f"reasoning-evidence-{session_cls.__name__}"),
        MessageCodec(tokenizer),
    )
    first_generation = f"{_THINK_OPEN}plan1{_THINK_CLOSE}answer1"
    second_generation = f"{_THINK_OPEN}plan2{_THINK_CLOSE}answer2"
    backend = SequencedBackend([first_generation, second_generation, "C"])
    user_one = {"role": "user", "content": "go"}
    user_two = {"role": "user", "content": "continue"}
    user_three = {"role": "user", "content": "next"}
    assistant_one = {"role": "assistant", "content": "answer1"}
    assistant_two = {"role": "assistant", "content": "answer2"}
    await session.run_generation(_request([user_one]), backend)
    await session.run_generation(_request([user_one, assistant_one, user_two]), backend)

    # The replay omitted reasoning for both assistant turns, but stored history
    # must still hold the decoded evidence.
    history = session.active_chains[0].message_history
    assert history[1]["reasoning_content"] == "plan1"
    assert history[3]["reasoning_content"] == "plan2"

    third = await session.run_generation(
        _request(
            [
                user_one,
                {"role": "assistant", "content": "answer1", "reasoning_content": "other-plan1"},
                user_two,
                assistant_two,
                user_three,
            ]
        ),
        backend,
    )
    assert third.assistant_msg["content"] == "C"
    assert session.snapshot_state()["rollback_count"] == 0
    assert len(session.active_chains) == 2

    trajectories = await session.finalize()
    assert len(trajectories) == 2
    decoded = [tokenizer.decode(trajectory.response_ids) for trajectory in trajectories]
    retained = next(text for text in decoded if "C" not in text)
    assert "plan1" in retained and "plan2" in retained
    assert sum("C" in text for text in decoded) == 1
    assert all(trajectory.extra_fields.get("rollback_count") is None for trajectory in trajectories)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("session_cls", [GatewaySession, TreeGatewaySession])
async def test_visible_only_replays_continue_same_chain_after_reasoning_backfill(session_cls):
    tokenizer = FakeTokenizer()
    session = session_cls(
        SessionHandle(session_id=f"reasoning-backfill-{session_cls.__name__}"),
        MessageCodec(tokenizer),
    )
    generations = [f"{_THINK_OPEN}plan{index}{_THINK_CLOSE}answer{index}" for index in (1, 2, 3)]
    backend = SequencedBackend(generations)
    user_one = {"role": "user", "content": "go"}
    user_two = {"role": "user", "content": "continue"}
    user_three = {"role": "user", "content": "next"}
    assistant_one = {"role": "assistant", "content": "answer1"}
    assistant_two = {"role": "assistant", "content": "answer2"}
    await session.run_generation(_request([user_one]), backend)
    await session.run_generation(_request([user_one, assistant_one, user_two]), backend)
    third = await session.run_generation(
        _request([user_one, assistant_one, user_two, assistant_two, user_three]),
        backend,
    )
    assert third.assistant_msg["content"] == "answer3"

    history = session.active_chains[0].message_history
    assert [history[1]["reasoning_content"], history[3]["reasoning_content"], history[5]["reasoning_content"]] == [
        "plan1",
        "plan2",
        "plan3",
    ]
    (trajectory,) = await session.finalize()
    assert trajectory.extra_fields.get("rollback_count") is None
    assert sum(trajectory.response_mask) == sum(len(generation) for generation in generations)
