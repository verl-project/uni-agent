"""CPU tests for Gateway sampler top-k head capture and multi-turn alignment."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.uni_agent.support import FakeTokenizer
from uni_agent.gateway.adapters.openai_chat import openai_to_internal
from uni_agent.gateway.session import GatewaySession, MessageCodec, SessionHandle
from uni_agent.gateway.session.tree_session import TreeGatewaySession
from verl.workers.rollout.replica import TokenOutput


def _ids(text: str) -> list[int]:
    return [ord(char) for char in text]


def _make_session(
    session_cls,
    session_id: str,
    *,
    sampling_params: dict | None = None,
    prompt_length: int | None = None,
    response_length: int | None = None,
    enable_last_assistant_rollback: bool = True,
):
    codec = MessageCodec(FakeTokenizer())
    return session_cls(
        SessionHandle(session_id=session_id),
        codec,
        prompt_length=prompt_length,
        response_length=response_length,
        sampling_params=sampling_params,
        enable_last_assistant_rollback=enable_last_assistant_rollback,
    )


async def _run_chat(session, backend, messages: list[dict], *, extra_payload: dict | None = None):
    payload = {"model": "test-model", "messages": messages, **(extra_payload or {})}
    internal = openai_to_internal(
        payload,
        base_sampling_params=dict(session.sampling_params),
        allowed_sampling_keys=frozenset({"max_tokens", "stop", "temperature", "top_p", "top_k"}),
    )
    return await session.run_generation(internal, backend)


class _TopKBackend:
    """Deterministic backend returning distinct per-token top-k heads."""

    def __init__(self, turns: list[dict]):
        self._turns = list(turns)
        self.calls: list[dict] = []

    async def generate(self, *, request_id, prompt_ids, sampling_params, **kwargs):
        self.calls.append(
            {"request_id": request_id, "prompt_ids": list(prompt_ids), "sampling_params": dict(sampling_params)}
        )
        spec = self._turns.pop(0)
        token_ids = _ids(spec["text"])
        log_probs = spec.get("log_probs", [-0.1 * (i + 1) for i in range(len(token_ids))])
        extra_fields = dict(spec.get("extra_fields") or {})
        k = spec.get("k")
        if k is not None:
            topk_ids = np.asarray(
                [[tok, tok + 100, tok + 200][:k] for tok in token_ids],
                dtype=np.int32,
            )
            topk_lps = np.asarray(
                [[lp, lp - 1.0, lp - 2.0][:k] for lp in log_probs],
                dtype=np.float32,
            )
            extra_fields.setdefault("response_topk_ids", topk_ids)
            extra_fields.setdefault("response_topk_log_probs", topk_lps)
        if "support_complete" in spec:
            extra_fields["response_support_complete"] = spec["support_complete"]
        return TokenOutput(
            token_ids=token_ids,
            log_probs=log_probs,
            stop_reason=spec.get("stop_reason", "completed"),
            extra_fields=extra_fields,
        )


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("session_cls", [GatewaySession, TreeGatewaySession])
@pytest.mark.parametrize("with_support_complete", [False, True])
async def test_multi_turn_topk_heads_align_assistant_and_context_tokens(session_cls, with_support_complete):
    k = 3
    session = _make_session(
        session_cls,
        "topk-multi-turn",
        sampling_params={"logprobs": True, "topk_log_probs": k},
    )
    turn1_spec = {"text": "AB", "k": k}
    turn2_spec = {"text": "CD", "k": k}
    if with_support_complete:
        turn1_spec["support_complete"] = np.array([True, False], dtype=np.bool_)
        turn2_spec["support_complete"] = np.array([False, True], dtype=np.bool_)
    backend = _TopKBackend([turn1_spec, turn2_spec])

    messages = [{"role": "user", "content": "q1"}]
    await _run_chat(session, backend, messages)
    await _run_chat(
        session,
        backend,
        [*messages, {"role": "assistant", "content": "AB"}, {"role": "tool", "content": "obs"}],
    )

    [traj] = await session.finalize()
    resp_len = len(traj.response_ids)
    assert traj.response_topk_ids is not None
    assert traj.response_topk_log_probs is not None
    assert traj.response_topk_ids.shape == (resp_len, k)
    assert traj.response_topk_log_probs.shape == (resp_len, k)
    assert traj.response_topk_ids.dtype == np.int32
    assert traj.response_topk_log_probs.dtype == np.float32

    assistant_indices = [idx for idx, mask in enumerate(traj.response_mask) if mask == 1]
    context_indices = [idx for idx, mask in enumerate(traj.response_mask) if mask == 0]
    assert len(assistant_indices) == 4
    assert len(context_indices) > 0

    expected_tokens = _ids("ABCD")
    for pos, tok in zip(assistant_indices, expected_tokens, strict=True):
        assert traj.response_topk_ids[pos].tolist() == [tok, tok + 100, tok + 200]

    for pos in context_indices:
        assert traj.response_topk_ids[pos].tolist() == [0, 1, 2]
        assert traj.response_topk_log_probs[pos].tolist() == pytest.approx([-math.log(k)] * k)

    if with_support_complete:
        assert traj.response_support_complete is not None
        assert traj.response_support_complete.shape == (resp_len,)
        assert traj.response_support_complete.dtype == np.bool_
        assert [bool(traj.response_support_complete[pos]) for pos in assistant_indices] == [True, False, False, True]
        assert all(bool(traj.response_support_complete[pos]) for pos in context_indices)
    else:
        assert traj.response_support_complete is None


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("session_cls", [GatewaySession, TreeGatewaySession])
async def test_unrequested_topk_heads_are_ignored(session_cls):
    session = _make_session(session_cls, "topk-unrequested", sampling_params={"logprobs": True})
    backend = _TopKBackend([{"text": "AB", "k": 3, "support_complete": [True, True]}])

    await _run_chat(session, backend, [{"role": "user", "content": "q1"}])
    [traj] = await session.finalize()

    assert traj.response_logprobs is not None
    assert traj.response_topk_ids is None
    assert traj.response_topk_log_probs is None
    assert traj.response_support_complete is None


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("session_cls", [GatewaySession, TreeGatewaySession])
@pytest.mark.parametrize(
    ("extra_fields", "error_match"),
    [
        ({}, "backend omitted response_topk_ids/response_topk_log_probs"),
        (
            {"response_topk_ids": [[1, 2]], "response_topk_log_probs": [[-0.1, -0.2]]},
            "must have shape",
        ),
        (
            {
                "response_topk_ids": [[1, 2, 3], [4, 5, 6]],
                "response_topk_log_probs": [[-0.1, -0.2, -0.3], [-0.1, -0.2, -0.3]],
                "response_support_complete": [1, 0],
            },
            "response_support_complete must be a bool vector",
        ),
    ],
)
async def test_invalid_backend_topk_rejected_without_corrupting_chain(session_cls, extra_fields, error_match):
    k = 3
    session = _make_session(
        session_cls,
        "topk-invalid",
        sampling_params={"logprobs": True, "topk_log_probs": k},
    )
    first_messages = [{"role": "user", "content": "q1"}]
    await _run_chat(
        session,
        _TopKBackend([{"text": "AB", "k": k, "support_complete": [True, False]}]),
        first_messages,
    )

    continuation = [*first_messages, {"role": "assistant", "content": "AB"}, {"role": "user", "content": "q2"}]
    with pytest.raises(RuntimeError, match=error_match):
        await _run_chat(session, _TopKBackend([{"text": "CD", "extra_fields": extra_fields}]), continuation)

    await _run_chat(
        session,
        _TopKBackend([{"text": "EF", "k": k, "support_complete": [False, True]}]),
        continuation,
    )
    [traj] = await session.finalize()

    assert traj.response_topk_ids is not None
    assert traj.response_topk_ids.shape == (len(traj.response_ids), k)
    assistant_tokens = [tok for tok, mask in zip(traj.response_ids, traj.response_mask, strict=True) if mask == 1]
    assert assistant_tokens == _ids("ABEF")


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("session_cls", [GatewaySession, TreeGatewaySession])
async def test_rollback_rewrites_last_assistant_topk_heads_cleanly(session_cls):
    k = 2
    session = _make_session(
        session_cls,
        "topk-rollback",
        sampling_params={"logprobs": True, "topk_log_probs": k},
        enable_last_assistant_rollback=True,
    )
    backend = _TopKBackend(
        [
            {"text": "FIRST", "k": k, "support_complete": [True] * 5},
            {"text": "STALE", "k": k, "support_complete": [False] * 5},
            {"text": "FRESH", "k": k, "support_complete": [True, False, True, False, True]},
        ]
    )

    m1 = [{"role": "user", "content": "start"}]
    await _run_chat(session, backend, m1)
    m2 = [*m1, {"role": "assistant", "content": "FIRST"}, {"role": "user", "content": "step2"}]
    await _run_chat(session, backend, m2)
    # Rewrite step2's assistant ("STALE") via last-assistant rollback by replacing it with a user retry.
    m2_rewrite = [*m2, {"role": "user", "content": "retry after format error"}]
    await _run_chat(session, backend, m2_rewrite)

    [traj] = await session.finalize()
    assert traj.extra_fields.get("rollback_count") == 1
    assert traj.response_topk_ids is not None
    assert traj.response_topk_ids.shape == (len(traj.response_ids), k)
    assert traj.response_support_complete is not None
    assert traj.response_support_complete.shape == (len(traj.response_ids),)

    assistant_rows = [traj.response_topk_ids[i, 0] for i, mask in enumerate(traj.response_mask) if mask == 1]
    assert assistant_rows == _ids("FIRSTFRESH")


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("session_cls", [GatewaySession, TreeGatewaySession])
async def test_capacity_exhaustion_after_rollback_preserves_aligned_topk(session_cls):
    k = 2
    codec = MessageCodec(FakeTokenizer())
    m1 = [{"role": "user", "content": "start"}]
    m2 = [*m1, {"role": "assistant", "content": "OK"}, {"role": "user", "content": "go"}]
    m2_rewrite = [*m2, {"role": "user", "content": "correction " * 20}]
    p_len = len(codec.build_initial_tokens(m1))
    r_len = len(codec.build_initial_tokens(m2_rewrite)) - p_len - 1
    session = _make_session(
        session_cls,
        "topk-capacity-rollback",
        prompt_length=p_len,
        response_length=r_len,
        sampling_params={"logprobs": True, "topk_log_probs": k},
        enable_last_assistant_rollback=True,
    )
    backend = _TopKBackend(
        [
            {"text": "OK", "k": k, "support_complete": [True, False]},
            {"text": "NO", "k": k, "support_complete": [False, False]},
        ]
    )

    await _run_chat(session, backend, m1)
    await _run_chat(session, backend, m2)
    outcome = await _run_chat(session, backend, m2_rewrite)
    assert outcome.finish_reason == "length"
    assert outcome.completion_tokens == 0

    [traj] = await session.finalize()
    assert traj.extra_fields.get("materialization_reason") == "max_trajectory_length"
    assert traj.response_topk_ids is not None
    assert traj.response_topk_ids.shape == (len(traj.response_ids), k)
    assert traj.response_topk_log_probs.shape == (len(traj.response_ids), k)
    assert traj.response_support_complete is not None
    assert traj.response_support_complete.shape == (len(traj.response_ids),)
    assistant_tokens = [tok for tok, mask in zip(traj.response_ids, traj.response_mask, strict=True) if mask == 1]
    assert assistant_tokens == _ids("OK")


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_tree_session_fork_topk_independent_of_other_chain_history():
    k = 2
    session = _make_session(TreeGatewaySession, "tree-fork-topk")
    first = [{"role": "user", "content": "task"}]
    # Chain 1 runs without topk_log_probs.
    await _run_chat(session, _TopKBackend([{"text": "A"}]), first)
    history = [*first, {"role": "assistant", "content": "A"}]
    await _run_chat(session, _TopKBackend([{"text": "B"}]), [*history, {"role": "user", "content": "orig"}])

    # Forked chain 2 enables topk_log_probs and must retain its own aligned top-k heads.
    session._sampling_params = {"logprobs": True, "topk_log_probs": k}
    fork = [*history, {"role": "user", "content": "fork"}]
    await _run_chat(
        session,
        _TopKBackend([{"text": "C", "k": k, "support_complete": [True]}]),
        fork,
    )
    await _run_chat(
        session,
        _TopKBackend([{"text": "D", "k": k, "support_complete": [False]}]),
        [*fork, {"role": "assistant", "content": "C"}, {"role": "user", "content": "next"}],
    )

    original, forked = await session.finalize()
    assert original.response_topk_ids is None
    assert forked.response_topk_ids is not None
    assert forked.response_topk_ids.shape == (len(forked.response_ids), k)
    assert forked.response_support_complete is not None
    assistant_indices = [idx for idx, mask in enumerate(forked.response_mask) if mask == 1]
    assert [forked.response_topk_ids[idx, 0] for idx in assistant_indices] == _ids("CD")
    assert [bool(forked.response_support_complete[idx]) for idx in assistant_indices] == [True, False]
