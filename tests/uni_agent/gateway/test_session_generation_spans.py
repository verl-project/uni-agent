"""Generation spans stay aligned with model tokens across CT merges and rollbacks."""

import pytest

from tests.uni_agent.support import FakeTokenizer
from uni_agent.gateway.adapters.openai_chat import openai_to_internal
from uni_agent.gateway.session import GatewaySession, MessageCodec, SessionHandle, Trajectory, TrajectoryBuffer
from verl.workers.rollout.replica import TokenOutput

_ALLOWED_SAMPLING_KEYS = frozenset({"temperature", "top_p", "top_k", "max_tokens", "stop"})


class _SequencedBackend:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        text = self.responses.pop(0)
        return TokenOutput(token_ids=[ord(char) for char in text], log_probs=None, stop_reason="completed")


def _session():
    return GatewaySession(SessionHandle(session_id="spans"), MessageCodec(FakeTokenizer()))


def _request(messages: list[dict]):
    return openai_to_internal(
        {"model": "model", "messages": messages},
        base_sampling_params={},
        allowed_sampling_keys=_ALLOWED_SAMPLING_KEYS,
    )


def _assert_spans_are_model_tokens(trajectory):
    spans = trajectory.generation_spans
    response_len = len(trajectory.response_ids)
    model_tokens = sum(trajectory.response_mask)
    assert all(0 <= start <= end <= response_len for start, end in spans)
    assert all(all(trajectory.response_mask[start:end]) for start, end in spans)
    assert sum(end - start for start, end in spans) == model_tokens
    model_spans = [(start, end) for start, end in spans if end > start]
    assert model_spans == sorted(model_spans)
    for (_, previous_end), (next_start, _) in zip(model_spans, model_spans[1:], strict=False):
        assert previous_end <= next_start


@pytest.mark.cpu
@pytest.mark.level0
def test_generation_spans_are_appended_after_legacy_positional_fields():
    # ``generation_spans`` was added last so old positional construction keeps
    # setting finished/reward fields in their historical slots.
    trajectory = Trajectory([1], [2], [1], None, False)
    assert trajectory.response_logprobs is None
    assert trajectory.finished is False
    assert trajectory.reward_score is None
    assert trajectory.extra_fields == {}
    assert trajectory.generation_spans == []

    keyword = Trajectory(
        prompt_ids=[1],
        response_ids=[2, 3],
        response_mask=[1, 1],
        generation_spans=[(0, 2)],
        finished=True,
    )
    assert keyword.generation_spans == [(0, 2)]
    assert keyword.finished is True

    buffer = TrajectoryBuffer([1], [2], [1], [0.0])
    assert buffer.response_logprobs == [0.0]
    assert buffer.generation_versions == []
    assert buffer.generation_spans == []


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generation_spans_exclude_context_tokens_added_between_turns():
    session = _session()
    backend = _SequencedBackend(["A", "B"])

    first = await session.run_generation(_request([{"role": "user", "content": "go"}]), backend)
    second = await session.run_generation(
        _request(
            [
                {"role": "user", "content": "go"},
                first.assistant_msg,
                {"role": "user", "content": "continue"},
            ]
        ),
        backend,
    )
    assert second.assistant_msg["content"] == "B"

    (trajectory,) = await session.finalize()
    _assert_spans_are_model_tokens(trajectory)
    assert sum(trajectory.response_mask) == 2
    assert len([span for span in trajectory.generation_spans if span[1] > span[0]]) == 2
    assert [trajectory.response_ids[start:end] for start, end in trajectory.generation_spans if end > start] == [
        [ord("A")],
        [ord("B")],
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generation_spans_drop_rolled_back_generation_and_keep_tombstone():
    session = _session()
    backend = _SequencedBackend(["FIRST", "SECOND"])

    await session.run_generation(_request([{"role": "user", "content": "go"}]), backend)
    rewritten = await session.run_generation(
        _request(
            [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "WRONG"},
                {"role": "user", "content": "continue"},
            ]
        ),
        backend,
    )
    assert rewritten.assistant_msg["content"] == "SECOND"

    (trajectory,) = await session.finalize()
    _assert_spans_are_model_tokens(trajectory)
    assert sum(trajectory.response_mask) == len("SECOND")
    assert trajectory.extra_fields.get("rollback_count") == 1
    assert any(start == end for start, end in trajectory.generation_spans)
    assert [trajectory.response_ids[start:end] for start, end in trajectory.generation_spans if end > start] == [
        [ord(char) for char in "SECOND"]
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_tree_trajectory_linearization_has_generation_spans():
    from tests.uni_agent.support import SequencedBackend
    from uni_agent.gateway.session.tree_session import TreeGatewaySession

    session = TreeGatewaySession(
        SessionHandle(session_id="tree-spans"),
        MessageCodec(FakeTokenizer()),
    )
    backend = SequencedBackend(["A", "B"])
    first = await session.run_generation(_request([{"role": "user", "content": "go"}]), backend)
    await session.run_generation(
        _request(
            [
                {"role": "user", "content": "go"},
                first.assistant_msg,
                {"role": "user", "content": "continue"},
            ]
        ),
        backend,
    )
    (trajectory,) = await session.finalize()
    _assert_spans_are_model_tokens(trajectory)
    assert [trajectory.response_ids[start:end] for start, end in trajectory.generation_spans if end > start] == [
        [ord("A")],
        [ord("B")],
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_tree_capacity_rollback_keeps_spans_in_bounds():
    from tests.uni_agent.gateway.test_session_trajectory_tree_on_cpu import Backend, FakeContinuousCodec, generate
    from uni_agent.gateway.session.tree_session import TreeGatewaySession
    from verl.utils.tokenizer.continuous_token import MergeResult

    class _GenPromptCodec(FakeContinuousCodec):
        turn_separator = []
        generation_prompt = [250]

        def build_initial_tokens(self, messages, tools=None, image_data=None, video_data=None):
            return [101, len(messages), 250]

        def merge_context_tokens(
            self, previous_messages, updated_messages, runtime_token_ids, response_mask=None, *, tools=None, image_data=None
        ):
            appended = [200 + (len(updated_messages) - len(previous_messages)), 250]
            return MergeResult(
                token_ids=runtime_token_ids + appended,
                appended_token_count=len(appended),
                removed_prefix_token_count=0,
                inserted_token_ids=[],
            )

    session = TreeGatewaySession(SessionHandle(session_id="capacity-spans"), codec=_GenPromptCodec(), enable_last_assistant_rollback=True)
    first = [{"role": "user", "content": "task"}]
    await generate(session, Backend("A"), first)
    history = [*first, {"role": "assistant", "content": "A"}]
    await generate(session, Backend("BC"), [*history, {"role": "user", "content": "second"}])
    await generate(
        session,
        Backend("UNUSED"),
        [*history, {"role": "user", "content": "second"}, {"role": "assistant", "content": "ZZ"}, {"role": "user", "content": "rewrite"}],
        trajectory_capacity=1,
    )

    (trajectory,) = await session.finalize()
    _assert_spans_are_model_tokens(trajectory)
    assert trajectory.extra_fields["materialization_reason"] == "max_trajectory_length"
    assert trajectory.extra_fields["rollback_count"] == 1
