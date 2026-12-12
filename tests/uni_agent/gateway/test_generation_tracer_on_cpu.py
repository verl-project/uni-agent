"""Pluggable generation tracer: wiring through the Gateway actor and isolation; CPU-only."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from tests.uni_agent.support import FakeTokenizer, SequencedBackend
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.gateway import SINGLE_POLICY_NAME, _GatewayActor
from uni_agent.gateway.session import GatewaySession, MessageCodec, SessionHandle
from uni_agent.tracing import _RLInsightGenerationTrace, rl_insight_generation_tracer
from verl.workers.rollout.replica import TokenOutput

IDENTITY = {"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01", "session_id": "traced"}
TOOLS = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]


class RecordingTrace:
    def __init__(self, events, fail_on=(), error=RuntimeError):
        self.events = events
        self.fail_on = set(fail_on)
        self.error = error

    def _record(self, name, payload=None):
        self.events.append((name, payload))
        if name in self.fail_on:
            raise self.error(f"tracer {name} boom")

    def capacity_exhausted(self, **kwargs):
        self._record("capacity_exhausted", kwargs)

    def success(self, **kwargs):
        self._record("success", kwargs)

    def failure(self, exc):
        self._record("failure", exc)

    def report(self):
        self._record("report")


def _recording_tracer(events, fail_on=(), error=RuntimeError):
    def tracer(identity, request):
        events.append(("start", {"identity": identity, "messages": request["messages"], "tools": request["tools"]}))
        if "start" in fail_on:
            raise error("tracer start boom")
        return RecordingTrace(events, fail_on, error)

    return tracer


class GatedBackend:
    """Holds every backend call until released, so identical requests coalesce."""

    def __init__(self, text):
        self.text = text
        self.calls = 0
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        self.calls += 1
        self.started.set()
        await self.release.wait()
        token_ids = [ord(char) for char in self.text]
        return TokenOutput(token_ids=token_ids, log_probs=[-0.1] * len(token_ids), stop_reason="completed")


async def _traced_session(tracer, *, use_tree=False, responses=("ANSWER",), backend=None):
    options = {"use_tree_trajectory_manager": True} if use_tree else {}
    actor = _GatewayActor(
        GatewayActorConfig(tokenizer=FakeTokenizer(), generation_tracer=tracer, **options),
        backend or SequencedBackend(list(responses)),
    )
    actor._server_base_url = "http://test"
    await actor.create_session("traced", metadata={"_trace_identity": IDENTITY})
    return actor._sessions["traced"], actor._policy_clients[SINGLE_POLICY_NAME]


def _request():
    return {
        "messages": [{"role": "user", "content": "task"}],
        "tools": TOOLS,
        "sampling_params": {"max_tokens": 32, "logprobs": True},
    }


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("use_tree", [False, True], ids=["linear", "tree"])
async def test_generation_tracer_receives_carrier_request_and_response(use_tree):
    events = []
    session, backend = await _traced_session(_recording_tracer(events), use_tree=use_tree)

    outcome = await session.run_generation(_request(), backend)

    assert [name for name, _ in events] == ["start", "success", "report"]
    assert events[0][1] == {"identity": IDENTITY, "messages": _request()["messages"], "tools": TOOLS}
    success = events[1][1]
    assert success["assistant_msg"] == outcome.assistant_msg
    assert success["chain_id"] == 1
    assert success["turn"] >= 1
    assert (success["prompt_tokens"], success["completion_tokens"]) == (outcome.prompt_tokens, len("ANSWER"))
    assert success["finish_reason"] == outcome.finish_reason


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generation_tracer_sees_failures_without_changing_them():
    events = []
    session, backend = await _traced_session(_recording_tracer(events), responses=[RuntimeError("backend down")])

    with pytest.raises(HTTPException) as error:
        await session.run_generation(_request(), backend)

    assert error.value.status_code == 500
    assert [name for name, _ in events] == ["start", "failure", "report"]
    assert events[1][1] is error.value


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on", [("start",), ("success", "report")], ids=["start", "success-and-report"])
@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError], ids=["error", "cancelled"])
async def test_failing_generation_tracer_never_fails_a_generation(fail_on, error, caplog):
    untraced, untraced_backend = await _traced_session(None)
    expected = await untraced.run_generation(_request(), untraced_backend)
    events = []
    session, backend = await _traced_session(_recording_tracer(events, fail_on, error))

    outcome = await session.run_generation(_request(), backend)

    assert outcome == expected
    assert "generation tracer" in caplog.text


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_failing_generation_tracer_keeps_the_original_error():
    events = []
    session, backend = await _traced_session(
        _recording_tracer(events, fail_on=("failure", "report")), responses=[RuntimeError("backend down")]
    )

    with pytest.raises(HTTPException, match="backend down"):
        await session.run_generation(_request(), backend)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("use_tree", [False, True], ids=["linear", "tree"])
async def test_coalesced_waiter_is_flagged_and_shares_the_owner_call(use_tree):
    events = []
    session, backend = await _traced_session(_recording_tracer(events), use_tree=use_tree, backend=GatedBackend("A"))

    owner = asyncio.create_task(session.run_generation(_request(), backend))
    await backend.started.wait()
    waiter = asyncio.create_task(session.run_generation(_request(), backend))
    for _ in range(5):
        await asyncio.sleep(0)
    backend.release.set()

    assert await owner == await waiter
    assert backend.calls == 1
    successes = [payload for name, payload in events if name == "success"]
    assert sorted(success.get("coalesced", False) for success in successes) == [False, True]
    assert len({(success["chain_id"], success["turn"]) for success in successes}) == 1


class _StrictGenerationSpan:
    """Mirrors rl-insight's ``GenerationSpan`` keyword contract."""

    def __init__(self):
        self.calls = []

    def capacity_exhausted(self, *, prompt_tokens, chain_id):
        self.calls.append(("capacity_exhausted", prompt_tokens, chain_id))

    def success(self, *, prompt_tokens, completion_tokens, chain_id, turn, assistant_msg, finish_reason):
        self.calls.append(("success", prompt_tokens, completion_tokens, chain_id, turn, finish_reason))

    def failure(self, exc):
        self.calls.append(("failure", exc))

    def report(self):
        self.calls.append(("report",))


@pytest.mark.cpu
@pytest.mark.level0
def test_rl_insight_generation_trace_forwards_only_supported_fields():
    span = _StrictGenerationSpan()
    trace = _RLInsightGenerationTrace(span)
    error = RuntimeError("boom")

    trace.success(
        prompt_tokens=3,
        completion_tokens=1,
        chain_id=1,
        turn=2,
        assistant_msg={"role": "assistant", "content": "A"},
        finish_reason="stop",
        coalesced=True,
    )
    trace.capacity_exhausted(prompt_tokens=4, chain_id=None)
    trace.failure(error)
    trace.report()

    assert span.calls == [
        ("success", 3, 1, 1, 2, "stop"),
        ("capacity_exhausted", 4, None),
        ("failure", error),
        ("report",),
    ]


@pytest.mark.cpu
@pytest.mark.level0
def test_rl_insight_is_the_default_generation_tracer():
    assert GatewayActorConfig(tokenizer=FakeTokenizer()).generation_tracer is None
    session = GatewaySession(SessionHandle(session_id="default"), MessageCodec(FakeTokenizer()))
    assert session._generation_tracer is rl_insight_generation_tracer
