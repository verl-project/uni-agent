import asyncio
import json
import logging
import os
import time
from types import SimpleNamespace

os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"

import httpx
import pytest
import ray

from tests.uni_agent.support import (
    FailingBackend,
    FakeProcessor,
    FakeTokenizer,
    InspectingBackend,
    InspectingSequencedBackend,
    QueuedBackend,
    QwenVLTokenizer,
    RecordingConcurrentBackend,
    RejectRequestEnvelopeBackend,
    SequencedBackend,
    SingleUseVisionInfoExtractor,
    fake_vision_info_extractor,
)

ALLOWED_SAMPLING_KEYS = frozenset({"temperature", "top_p", "top_k", "max_tokens", "stop"})


async def fake_tool_call_dispatch(self, response_ids, tools, parser_name):
    text = self._tokenizer.decode(response_ids, skip_special_tokens=False)
    if "<tool_call>" not in text:
        return text, []
    arguments = '{"query":"crop"}' if "crop" in text else '{"query":"weather"}'
    return "", [SimpleNamespace(name="search", arguments=arguments)]


@pytest.fixture(scope="session")
def ray_runtime():
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    yield
    ray.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("response_length", [0, -1])
def test_gateway_actor_config_rejects_non_positive_response_length(response_length):
    from uni_agent.gateway.config import GatewayActorConfig

    with pytest.raises(ValueError, match="response_length must be positive"):
        GatewayActorConfig(tokenizer=FakeTokenizer(), response_length=response_length)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("prompt_length", [0, -1])
def test_gateway_actor_config_rejects_non_positive_prompt_length(prompt_length):
    from uni_agent.gateway.config import GatewayActorConfig

    with pytest.raises(ValueError, match="prompt_length must be positive"):
        GatewayActorConfig(tokenizer=FakeTokenizer(), prompt_length=prompt_length)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    "field",
    ["enable_last_assistant_rollback", "enable_tool_parser_cache", "coalesce_reserved_exact_requests"],
)
@pytest.mark.parametrize("value", ["true", 1, None])
def test_gateway_actor_config_rejects_non_bool_options(field, value):
    from uni_agent.gateway.config import GatewayActorConfig

    with pytest.raises(ValueError, match=rf"{field} must be a bool"):
        GatewayActorConfig(tokenizer=FakeTokenizer(), **{field: value})


@pytest.mark.cpu
@pytest.mark.level0
def test_gateway_actor_config_enables_last_assistant_rollback_by_default():
    from uni_agent.gateway.config import GatewayActorConfig

    assert GatewayActorConfig(tokenizer=FakeTokenizer()).enable_last_assistant_rollback is True


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("options, expected", [({}, True), ({"coalesce_reserved_exact_requests": False}, False)])
async def test_gateway_actor_forwards_singleflight_to_session(options, expected):
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(
        GatewayActorConfig(tokenizer=FakeTokenizer(), **options),
        SequencedBackend(["A"]),
    )
    actor._server_base_url = "http://test"
    await actor.create_session("singleflight-enabled")

    assert actor._sessions["singleflight-enabled"]._coalesce_reserved_exact_requests is expected


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_forwards_last_assistant_rollback_to_session():
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(
        GatewayActorConfig(tokenizer=FakeTokenizer()),
        SequencedBackend(["A1", "A2", "FIXED"]),
    )
    actor._server_base_url = "http://test"
    await actor.create_session("rollback-enabled")
    prompt = [{"role": "user", "content": "run"}]
    continuation = [
        *prompt,
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "continue"},
    ]
    await actor._handle_openai_chat_completions("rollback-enabled", {"messages": prompt})
    await actor._handle_openai_chat_completions("rollback-enabled", {"messages": continuation})
    await actor._handle_openai_chat_completions(
        "rollback-enabled",
        {"messages": [*continuation, {"role": "user", "content": "user_error"}]},
    )

    state = await actor.get_session_state("rollback-enabled")
    assert state["active_chain_ids"] == [1]
    assert state["rollback_count"] == 1


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("limit_name", ["max_tokens", "max_completion_tokens"])
async def test_gateway_actor_max_tokens_clamped_to_remaining_trajectory_capacity(limit_name):
    """Clamp ``max_tokens`` to total capacity minus the selected chain context."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    backend = SequencedBackend(["A" * 60, "B"])
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            prompt_length=2048,
            response_length=100,
            allowed_request_sampling_param_keys={"max_tokens"},
        ),
        backend,
    )
    await actor.start()
    try:
        await actor.create_session("s1", sampling_params={"top_p": 0.8})
        first_messages = [{"role": "user", "content": "hi"}]
        await actor._handle_openai_chat_completions("s1", {"messages": first_messages})
        total_capacity = 2048 + 100
        assert backend.calls[-1]["sampling_params"]["max_tokens"] == total_capacity - len(
            backend.calls[-1]["prompt_ids"]
        )

        await actor._handle_openai_chat_completions(
            "s1",
            {
                "messages": [*first_messages, {"role": "assistant", "content": "A" * 60}],
                limit_name: 5000,
            },
        )

        assert backend.calls[-1]["sampling_params"]["max_tokens"] == total_capacity - len(
            backend.calls[-1]["prompt_ids"]
        )
        assert backend.calls[-1]["sampling_params"]["top_p"] == 0.8
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_exhausted_trajectory_closes_without_backend_call():
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    first_messages = [{"role": "user", "content": "hi"}]
    prompt_length = len(FakeTokenizer().apply_chat_template(first_messages))
    backend = SequencedBackend(["A" * 60, "B"])
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            prompt_length=prompt_length,
            response_length=60,
        ),
        backend,
    )
    await actor.start()
    try:
        await actor.create_session("s1")
        await actor._handle_openai_chat_completions("s1", {"messages": first_messages})

        response = await actor._handle_openai_chat_completions(
            "s1",
            {
                "messages": [*first_messages, {"role": "assistant", "content": "A" * 60}],
                "max_tokens": 200,
            },
        )

        body = json.loads(response.body)
        assert body["choices"][0]["finish_reason"] == "length"
        assert len(backend.calls) == 1
        assert backend.steps == ["B"]
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_rejects_invalid_session_max_tokens_before_backend_call():
    from fastapi import HTTPException

    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    backend = InspectingBackend()
    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), backend)
    await actor.start()
    try:
        await actor.create_session("invalid-session-max-tokens", sampling_params={"max_tokens": 0})
        with pytest.raises(HTTPException, match="max_tokens must be a positive integer") as exc_info:
            await actor._handle_openai_chat_completions(
                "invalid-session-max-tokens",
                {"messages": [{"role": "user", "content": "hello"}]},
            )

        assert exc_info.value.status_code == 400
        assert backend.calls == []
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_continuation_budget_exhausted_materializes_length_stop():
    """When a continuation request exceeds the selected chain trajectory capacity,
    the gateway skips the backend call, closes that chain with
    ``materialization_reason="max_trajectory_length"``, and returns an empty
    assistant message with ``finish_reason="length"``."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    first_messages = [{"role": "user", "content": "search"}]
    prompt_length = len(FakeTokenizer().apply_chat_template(first_messages))
    backend = SequencedBackend(["A" * 45, "SHOULD_NOT_RUN"])
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            prompt_length=prompt_length,
            response_length=50,
        ),
        backend,
    )
    await actor.start()
    try:
        await actor.create_session("s1")
        await actor._handle_openai_chat_completions("s1", {"messages": first_messages})
        backend.calls.clear()
        payload = {
            "messages": first_messages
            + [
                {"role": "assistant", "content": "A" * 45},
                {"role": "user", "content": "continue"},
            ]
        }

        response = await actor._handle_openai_chat_completions("s1", payload)

        body = json.loads(response.body)
        assert body["choices"][0]["finish_reason"] == "length"
        assert body["choices"][0]["message"] == {"role": "assistant", "content": ""}
        assert body["usage"]["completion_tokens"] == 0
        assert backend.calls == []
        state = await actor.get_session_state("s1")
        assert state["active_chain_ids"] == []
        trajectories = await actor.finalize_session("s1")
        assert len(trajectories) == 1
        trajectory = trajectories[0]
        assert trajectory.extra_fields["materialization_reason"] == "max_trajectory_length"
        assert "length_truncated" not in trajectory.extra_fields
        assert "traj_exit_reason" not in trajectory.extra_fields
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_backend_value_error_raises_400():
    """Backend ``ValueError`` (e.g. prompt-too-long litellm vLLM errors)
    is forwarded as an HTTP 400 with the original error detail, not a
    generic 500."""
    from fastapi import HTTPException

    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    backend = InspectingBackend()
    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), backend)
    await actor.start()
    try:
        await actor.create_session("s1")
        backend.next_error = ValueError("Prompt length (123456) exceeds the model's maximum context length (8192).")
        with pytest.raises(HTTPException) as exc_info:
            await actor._handle_openai_chat_completions("s1", {"messages": [{"role": "user", "content": "hi"}]})

        assert exc_info.value.status_code == 400
        assert "exceeds the model's maximum context length" in str(exc_info.value.detail)
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_unknown_session_raises_404():
    """A chat request targeting a session_id that was never created is rejected
    with HTTP 404 (Not Found)."""
    from fastapi import HTTPException

    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), InspectingBackend())
    await actor.start()
    try:
        with pytest.raises(HTTPException) as exc_info:
            await actor._handle_openai_chat_completions(
                "does-not-exist", {"messages": [{"role": "user", "content": "hi"}]}
            )

        assert exc_info.value.status_code == 404
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
def test_prefix_canonicalization_ignores_provider_ids_without_mutating_message():
    """Drop provider IDs without mutating the canonical internal message."""
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(FakeTokenizer())
    message = {
        "role": "assistant",
        "content": "",
        "tool_call_id": "call_result",
        "metadata": {"keep": True},
        "tool_calls": [
            {
                "id": "call_AAA",
                "type": "function",
                "function": {"name": "f", "arguments": {"x": 1}},
            }
        ],
    }
    canonical = codec.canonicalize_message_for_prefix_comparison(message)

    assert canonical == {
        "role": "assistant",
        "content": "",
        "metadata": {"keep": True},
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "f", "arguments": {"x": 1}},
            }
        ],
    }
    assert message["tool_call_id"] == "call_result"
    assert message["tool_calls"][0]["id"] == "call_AAA"
    assert message["tool_calls"][0]["function"]["arguments"] == {"x": 1}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_config_chat_template_kwargs_forwarded():
    """Codec-level chat-template kwargs are copied and forwarded."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import SINGLE_POLICY_NAME, _GatewayActor

    template_kwargs = {"enable_thinking": False, "default_only": "kept"}
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            apply_chat_template_kwargs=template_kwargs,
        ),
        InspectingBackend(),
    )
    template_kwargs["enable_thinking"] = True
    await actor.start()
    try:
        await actor.create_session("s1")
        await actor._handle_openai_chat_completions(
            "s1",
            {
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

        assert actor._policy_codecs[SINGLE_POLICY_NAME]._continuous_token_builder.chat_template_kwargs == {
            "enable_thinking": False,
            "default_only": "kept",
        }
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_get_session_state_reports_default_chain_tips():
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(
        GatewayActorConfig(tokenizer=FakeTokenizer()),
        SequencedBackend(["ONE", "TWO"]),
    )
    actor._server_base_url = "http://gateway.local"
    session_id = "session-actor-state-multiple-chains"

    await actor.create_session(session_id)
    await actor._handle_openai_chat_completions(
        session_id,
        {"model": "dummy-model", "messages": [{"role": "user", "content": "first branch"}]},
    )
    state_after_first = await actor.get_session_state(session_id)
    first_tip_hash = state_after_first["active_chain_tip_hashes"][1]

    await actor._handle_openai_chat_completions(
        session_id,
        {"model": "dummy-model", "messages": [{"role": "user", "content": "second branch"}]},
    )
    state_after_second = await actor.get_session_state(session_id)
    trajectories = await actor.finalize_session(session_id)

    assert state_after_first["session_id"] == session_id
    assert state_after_first["num_active_chains"] == 1
    assert state_after_first["active_chain_ids"] == [1]
    assert set(state_after_first["active_chain_tip_hashes"]) == {1}
    assert isinstance(first_tip_hash, str)
    assert len(first_tip_hash) == 64
    assert state_after_second["num_active_chains"] == 2
    assert state_after_second["active_chain_ids"] == [1, 2]
    assert set(state_after_second["active_chain_tip_hashes"]) == {1, 2}
    assert state_after_second["active_chain_tip_hashes"][1] == first_tip_hash
    assert all(
        isinstance(tip_hash, str) and len(tip_hash) == 64
        for tip_hash in state_after_second["active_chain_tip_hashes"].values()
    )
    assert len(trajectories) == 2


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_unsupported_capabilities_rejected_with_400():
    """OpenAI capabilities that the gateway does not support (``n > 1``,
    ``response_format``, ``tool_choice="required"``, and per-function
    ``tool_choice``) are rejected with HTTP 400 before reaching the session
    or backend."""
    from fastapi import HTTPException

    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), InspectingBackend())
    await actor.start()
    try:
        await actor.create_session("s1")
        cases = [
            ({"n": 2}, "n=2 is not supported"),
            ({"response_format": {"type": "json_object"}}, "response_format is not supported"),
            ({"tool_choice": "required"}, 'tool_choice="required"'),
            ({"tool_choice": {"type": "function", "function": {"name": "foo"}}}, "tool_choice"),
        ]
        for payload_extra, expected_message_substr in cases:
            with pytest.raises(HTTPException) as exc_info:
                await actor._handle_openai_chat_completions(
                    "s1", {"messages": [{"role": "user", "content": "hi"}], **payload_extra}
                )
            assert exc_info.value.status_code == 400
            assert expected_message_substr in str(exc_info.value.detail)
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_provider_stream_true_returns_sse():
    """OpenAI and Anthropic requests with stream=true return provider-shaped
    StreamingResponse bodies."""
    from fastapi.responses import StreamingResponse

    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), InspectingBackend())
    await actor.start()
    try:
        await actor.create_session("s-oa-stream")
        openai_resp = await actor._handle_openai_chat_completions(
            "s-oa-stream", {"messages": [{"role": "user", "content": "hi"}], "stream": True}
        )
        assert isinstance(openai_resp, StreamingResponse)
        openai_text = (b"".join([chunk async for chunk in openai_resp.body_iterator])).decode()
        assert "chat.completion.chunk" in openai_text
        assert "data: [DONE]" in openai_text

        await actor.create_session("s-an-stream")
        anthropic_resp = await actor._handle_anthropic_messages(
            "s-an-stream",
            {"max_tokens": 8, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert isinstance(anthropic_resp, StreamingResponse)
        anthropic_text = (b"".join([c async for c in anthropic_resp.body_iterator])).decode()
        assert "event: message_start" in anthropic_text
        assert "event: message_stop" in anthropic_text
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_openai_chat_completion_response_uses_request_model_or_unknown():
    """The route passes the request model into the OpenAI response envelope and
    falls back to ``unknown`` when the request omits it."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), InspectingBackend())
    await actor.start()
    try:
        await actor.create_session("s-model")
        before = int(time.time())
        response = await actor._handle_openai_chat_completions(
            "s-model",
            {"model": "dummy-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        after = int(time.time())

        body = json.loads(response.body)
        assert before <= body["created"] <= after
        assert body["model"] == "dummy-model"

        await actor.create_session("s-fallback")
        fallback_response = await actor._handle_openai_chat_completions(
            "s-fallback",
            {"messages": [{"role": "user", "content": "hi"}]},
        )
        fallback_body = json.loads(fallback_response.body)
        assert isinstance(fallback_body["created"], int)
        assert fallback_body["model"] == "unknown"
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_tool_choice_none_skips_tool_injection_and_parser(monkeypatch):
    """When ``tool_choice="none"``, tools are cleared before encoding so the
    chat template does not inject tool-call tokens, and the tool parser is
    not used during decode — the response comes back as plain text."""
    import uni_agent.gateway.session.codec as codec_mod
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            tool_parser_name="hermes",
        ),
        QueuedBackend(['<tool_call>\n{"name": "foo", "arguments": {}}\n</tool_call>']),
    )
    captured_tools = {}
    original_build_initial_tokens = codec_mod.MessageCodec.build_initial_tokens

    def _spy(self, messages, tools=None, image_data=None, video_data=None):
        captured_tools["tools"] = tools
        return original_build_initial_tokens(
            self,
            messages,
            tools=tools,
            image_data=image_data,
            video_data=video_data,
        )

    monkeypatch.setattr(codec_mod.MessageCodec, "build_initial_tokens", _spy)
    await actor.start()
    try:
        await actor.create_session("s1")
        response = await actor._handle_openai_chat_completions(
            "s1",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "foo", "parameters": {}}}],
                "tool_choice": "none",
            },
        )

        assert response.status_code == 200
        assert captured_tools["tools"] is None
        body = json.loads(response.body)
        assert "tool_calls" not in body["choices"][0]["message"]
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_forwards_image_data_on_initial_multimodal_request(ray_runtime):
    """On the first turn of a multimodal session, ``image_data`` extracted
    from the request is forwarded to the backend and recorded in the
    resulting ``Trajectory.multi_modal_data``."""
    from uni_agent.gateway.adapters.openai_chat import openai_to_internal
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    processor = FakeProcessor()
    actor = GatewayActor.remote(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            processor=processor,
            vision_info_extractor=fake_vision_info_extractor,
            allowed_request_sampling_param_keys={"temperature"},
        ),
        InspectingBackend(),
    )
    ray.get(actor.start.remote())

    session = ray.get(actor.create_session.remote("session-mm-initial"))
    payload = {
        "model": "dummy-model",
        "temperature": 0.25,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "image://a.png"}},
                    {"type": "text", "text": "describe this image"},
                ],
            }
        ],
    }

    normalized = openai_to_internal(
        payload,
        base_sampling_params={},
        allowed_sampling_keys=ALLOWED_SAMPLING_KEYS,
    )
    raw_prompt = processor.apply_chat_template(
        normalized["messages"],
        tokenize=False,
        add_generation_prompt=True,
        tools=normalized["tools"],
    )
    expected_prompt_ids = processor(
        text=[raw_prompt],
        images=["image://a.png"],
        videos=None,
        return_tensors="pt",
        do_sample_frames=False,
    )["input_ids"][0].tolist()

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        response = await client.post(
            f"{session.base_url}/chat/completions",
            json=payload,
        )

    trajectories = ray.get(actor.finalize_session.remote("session-mm-initial"))
    ray.get(actor.shutdown.remote())

    assert response.status_code == 200
    backend_request = json.loads(response.json()["choices"][0]["message"]["content"])
    assert backend_request["image_data"] == ["image://a.png"]
    assert backend_request["video_data"] is None
    assert backend_request["prompt_ids"] == expected_prompt_ids
    assert backend_request["sampling_params"] == {"temperature": 0.25}
    assert len(trajectories) == 1
    assert trajectories[0].multi_modal_data == {"images": ["image://a.png"]}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_finalizes_unannotated_trajectories(ray_runtime):
    """Gateway owns token trajectories, not runner reward annotations."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    actor = GatewayActor.remote(GatewayActorConfig(tokenizer=FakeTokenizer()), QueuedBackend(["ANSWER: A"]))
    ray.get(actor.start.remote())

    session = ray.get(actor.create_session.remote("session-0"))
    assert not hasattr(session, "reward_info_url")

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        response = await client.post(
            f"{session.base_url}/chat/completions",
            json={
                "model": "dummy-model",
                "messages": [{"role": "user", "content": "Pick label A"}],
            },
        )
        assert response.status_code == 200

    trajectories = ray.get(actor.finalize_session.remote("session-0"))
    ray.get(actor.shutdown.remote())

    assert len(trajectories) == 1
    assert trajectories[0].finished is None
    assert trajectories[0].reward_score is None
    assert trajectories[0].reward_metrics == {}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_continuation_reuses_accumulated_media_context(ray_runtime):
    """On a prefix-continuation turn, the accumulated media from the initial
    request is reused so the backend sees the full media context without
    the gateway re-extracting it from the full message history."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    actor = GatewayActor.remote(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            processor=FakeProcessor(),
            vision_info_extractor=SingleUseVisionInfoExtractor(),
        ),
        InspectingBackend(),
    )
    ray.get(actor.start.remote())
    session = ray.get(actor.create_session.remote("session-mm-continuation"))

    initial_message = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "image://a.png"}},
            {"type": "text", "text": "describe this image"},
        ],
    }

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        first = await client.post(
            f"{session.base_url}/chat/completions",
            json={
                "model": "dummy-model",
                "messages": [initial_message],
            },
        )
        assert first.status_code == 200
        assistant_message = first.json()["choices"][0]["message"]

        second = await client.post(
            f"{session.base_url}/chat/completions",
            json={
                "model": "dummy-model",
                "messages": [
                    initial_message,
                    assistant_message,
                    {"role": "user", "content": "follow up"},
                ],
            },
        )

    trajectories = ray.get(actor.finalize_session.remote("session-mm-continuation"))
    ray.get(actor.shutdown.remote())

    assert second.status_code == 200
    first_call = json.loads(first.json()["choices"][0]["message"]["content"])
    second_call = json.loads(second.json()["choices"][0]["message"]["content"])
    assert first_call["image_data"] == ["image://a.png"]
    assert second_call["image_data"] == ["image://a.png"]
    assert len(trajectories) == 1
    assert trajectories[0].multi_modal_data == {"images": ["image://a.png"]}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_multimodal_reference_change_splits_trajectory(ray_runtime):
    """When a follow-up request changes the image reference (different URL),
    the prefix no longer matches and the gateway splits the trajectory
    — the old active trajectory is materialized and a new one begins."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    actor = GatewayActor.remote(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            processor=FakeProcessor(),
            vision_info_extractor=fake_vision_info_extractor,
        ),
        InspectingBackend(),
    )
    ray.get(actor.start.remote())
    session = ray.get(actor.create_session.remote("session-mm-split"))

    first_payload = {
        "model": "dummy-model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "image://a.png"}},
                    {"type": "text", "text": "describe image a"},
                ],
            }
        ],
    }
    second_payload = {
        "model": "dummy-model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "image://b.png"}},
                    {"type": "text", "text": "describe image b"},
                ],
            }
        ],
    }

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        first = await client.post(f"{session.base_url}/chat/completions", json=first_payload)
        second = await client.post(f"{session.base_url}/chat/completions", json=second_payload)

    trajectories = ray.get(actor.finalize_session.remote("session-mm-split"))
    ray.get(actor.shutdown.remote())

    assert first.status_code == 200
    assert second.status_code == 200
    first_call = json.loads(first.json()["choices"][0]["message"]["content"])
    second_call = json.loads(second.json()["choices"][0]["message"]["content"])
    assert first_call["image_data"] == ["image://a.png"]
    assert second_call["image_data"] == ["image://b.png"]
    assert len(trajectories) == 2


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("endpoint", ["chat/completions", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_gateway_actor_continues_with_tool_returned_image(monkeypatch, endpoint, stream):
    """Both HTTP protocols carry tool images through CT on the same chain."""
    import uni_agent.gateway.session.codec as codec_mod
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    monkeypatch.setattr(codec_mod.MessageCodec, "_extract_tool_calls", fake_tool_call_dispatch)
    tool_call_text = '<tool_call>\n{"name": "search", "arguments": {"query": "crop"}}\n</tool_call>'
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=QwenVLTokenizer(),
            processor=FakeProcessor(),
            tool_parser_name="hermes",
            vision_info_extractor=fake_vision_info_extractor,
            hf_model_type="qwen2_5_vl",
        ),
        InspectingSequencedBackend([tool_call_text, "__inspect__"]),
    )
    await actor.start()
    try:
        await actor.create_session("session-mm-tool-image")
        if endpoint == "responses":
            initial_message = {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "image://a.png"},
                    {"type": "input_text", "text": "find a crop"},
                ],
            }
            tools = [{"type": "function", "name": "search", "parameters": {"type": "object"}}]
            first_payload = {"input": [initial_message], "tools": tools}
        else:
            initial_message = {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "image://a.png"}},
                    {"type": "text", "text": "find a crop"},
                ],
            }
            tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
            first_payload = {"messages": [initial_message], "tools": tools}
        saved_first_payload = json.loads(json.dumps(first_payload))
        transport = httpx.ASGITransport(app=actor._app, raise_app_exceptions=False)
        path = f"/sessions/session-mm-tool-image/v1/{endpoint}"
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            first = await client.post(path, json=first_payload)
            assert first.status_code == 200
            if endpoint == "responses":
                output = first.json()["output"]
                call_id = next(item["call_id"] for item in output if item["type"] == "function_call")
                tool_message = {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": [
                        {"type": "input_image", "image_url": "image://tool-b.png"},
                        {"type": "input_text", "text": "zoomed crop"},
                    ],
                }
                second_payload = {"input": [initial_message, *output, tool_message], "tools": tools, "stream": stream}
            else:
                assistant_message = first.json()["choices"][0]["message"]
                call_id = assistant_message["tool_calls"][0]["id"]
                tool_message = {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": [
                        {"type": "image_url", "image_url": {"url": "image://tool-b.png"}},
                        {"type": "text", "text": "zoomed crop"},
                    ],
                }
                second_payload = {
                    "messages": [initial_message, assistant_message, tool_message],
                    "tools": tools,
                    "stream": stream,
                }
            saved_second_payload = json.loads(json.dumps(second_payload))
            second = await client.post(path, json=second_payload)
        assert second.status_code == 200
        if stream:
            events = [
                json.loads(line[6:])
                for line in second.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            if endpoint == "responses":
                final_response = next(event["response"] for event in events if event["type"] == "response.completed")
                content = final_response["output"][0]["content"][0]["text"]
            else:
                content = "".join(event["choices"][0]["delta"].get("content", "") for event in events)
        elif endpoint == "responses":
            content = second.json()["output"][0]["content"][0]["text"]
        else:
            content = second.json()["choices"][0]["message"]["content"]
        assert json.loads(content)["image_data"] == ["image://a.png", "image://tool-b.png"]
        assert first_payload == saved_first_payload
        assert second_payload == saved_second_payload
        history = actor._sessions["session-mm-tool-image"].active_chains[0].message_history
        assert history[-2]["role"] == "tool"
        assert history[-2]["tool_call_id"] == call_id
        assert history[-2]["content"][0] == {"type": "image_url", "image_url": {"url": "image://tool-b.png"}}
        trajectories = await actor.finalize_session("session-mm-tool-image")
        assert len(trajectories) == 1
        assert trajectories[0].multi_modal_data == {"images": ["image://a.png", "image://tool-b.png"]}
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session_id", "first_payload", "second_payload"),
    [
        # Prefix mismatch: second request has a completely different context.
        (
            "session-prefix-mismatch",
            {
                "model": "dummy-model",
                "messages": [{"role": "user", "content": "first turn"}],
            },
            {
                "model": "dummy-model",
                "messages": [{"role": "user", "content": "replacement context"}],
            },
        ),
        # Tool context change: tool set changes between turns.
        (
            "session-tool-context-change",
            {
                "model": "dummy-model",
                "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "first turn"}],
            },
            {
                "model": "dummy-model",
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
                "messages": [
                    {"role": "user", "content": "first turn"},
                    {"role": "assistant", "content": "FIRST"},
                    {"role": "user", "content": "follow up"},
                ],
            },
        ),
    ],
)
async def test_gateway_actor_context_change_splits_trajectory(ray_runtime, session_id, first_payload, second_payload):
    """When the incoming messages do not continue any active chain, the gateway
    preserves the old chain and starts a new one. Two parametrized cases:
    prefix mismatch and tool-context change."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    actor = GatewayActor.remote(GatewayActorConfig(tokenizer=FakeTokenizer()), QueuedBackend(["FIRST", "SECOND"]))
    ray.get(actor.start.remote())
    session = ray.get(actor.create_session.remote(session_id))

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        first = await client.post(f"{session.base_url}/chat/completions", json=first_payload)
        assert first.status_code == 200
        second = await client.post(f"{session.base_url}/chat/completions", json=second_payload)
        assert second.status_code == 200

    trajectories = ray.get(actor.finalize_session.remote(session_id))
    ray.get(actor.shutdown.remote())

    assert len(trajectories) == 2


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend_kwargs", "session_id", "request_extra"),
    [
        # Whitelisted keys (temperature, max_tokens) are forwarded; non-whitelisted
        # keys (presence_penalty) and envelope fields (model, tools, messages) are stripped.
        (
            {
                "backend": RejectRequestEnvelopeBackend(
                    "SAFE",
                    expected_sampling_params={"temperature": 0.25, "top_p": 0.8, "max_tokens": 128},
                ),
                "session_sampling_params": {"temperature": 0.1, "top_p": 0.8, "max_tokens": 64},
                "allowed_request_sampling_param_keys": {"temperature", "max_tokens"},
            },
            "session-envelope-boundary",
            {
                "temperature": 0.25,
                "max_tokens": 128,
                "presence_penalty": 1.5,
                "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
            },
        ),
        # Non-whitelisted key (top_p) in request is ignored; session sampling params are used as-is.
        (
            {
                "backend": RejectRequestEnvelopeBackend(
                    "SAFE",
                    expected_sampling_params={"temperature": 0.1, "top_p": 0.9},
                ),
                "session_sampling_params": {"temperature": 0.1, "top_p": 0.9},
                "allowed_request_sampling_param_keys": {"temperature"},
            },
            "session-non-whitelist",
            {"presence_penalty": 1.5},
        ),
    ],
)
async def test_gateway_actor_allowlist_filters_sampling_params(ray_runtime, backend_kwargs, session_id, request_extra):
    """The sampling-param allowlist filters request keys: non-whitelisted keys
    (e.g. ``presence_penalty``) are stripped, and envelope fields (model,
    tools, messages) never leak into sampling params. Session sampling params
    supply defaults when the request omits a key."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    backend = backend_kwargs["backend"]
    session_sampling_params = backend_kwargs["session_sampling_params"]
    config_kwargs = {
        key: value for key, value in backend_kwargs.items() if key not in {"backend", "session_sampling_params"}
    }
    actor = GatewayActor.remote(GatewayActorConfig(tokenizer=FakeTokenizer(), **config_kwargs), backend)
    ray.get(actor.start.remote())
    session = ray.get(actor.create_session.remote(session_id, sampling_params=session_sampling_params))

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        response = await client.post(
            f"{session.base_url}/chat/completions",
            json={
                "model": "dummy-model",
                "messages": [{"role": "user", "content": "first turn"}],
                **request_extra,
            },
        )

    ray.get(actor.shutdown.remote())

    assert response.status_code == 200


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_gateway_actor_warns_once_per_disallowed_request_sampling_key(provider, caplog):
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), SequencedBackend(["FIRST", "SECOND"]))
    await actor.start()
    session_sampling_params = {"temperature": 0.1, "top_p": 0.9}
    await actor.create_session("warning-1", sampling_params=session_sampling_params)
    await actor.create_session("warning-2", sampling_params=session_sampling_params)
    handler = actor._handle_openai_chat_completions if provider == "openai" else actor._handle_anthropic_messages

    caplog.set_level(logging.WARNING, logger="uni_agent.gateway.gateway")
    try:
        for session_id in ("warning-1", "warning-2"):
            await handler(
                session_id,
                {
                    "messages": [{"role": "user", "content": session_id}],
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "max_tokens": 32,
                },
            )
    finally:
        await actor.abort_session("warning-1")
        await actor.abort_session("warning-2")
        await actor.shutdown()

    warnings = [record.getMessage() for record in caplog.records if "request sampling" in record.getMessage()]
    assert len(warnings) == 1
    assert "temperature" in warnings[0]
    assert "top_p" in warnings[0]
    assert "max_tokens" not in warnings[0]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "allowed_keys",
    [None, {"temperature", "top_p", "top_k", "max_tokens", "stop"}, set()],
    ids=["default", "explicit-overrides", "no-overrides"],
)
async def test_gateway_actor_session_sampling_defaults_are_isolated_and_request_overridable(provider, allowed_keys):
    """Both provider handlers apply session defaults, then request sampling params."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    backend = SequencedBackend(["TRAIN", "VAL"])
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            allowed_request_sampling_param_keys=allowed_keys,
        ),
        backend,
    )
    await actor.start()
    train_sampling_params = {
        "temperature": 0.4,
        "top_p": 0.5,
        "top_k": 1,
        "presence_penalty": 0.3,
        "logprobs": True,
    }
    handler = actor._handle_openai_chat_completions if provider == "openai" else actor._handle_anthropic_messages
    try:
        await actor.create_session("train-session", sampling_params=train_sampling_params)
        train_sampling_params["temperature"] = 9.0
        await actor.create_session(
            "val-session",
            sampling_params={
                "temperature": 0,
                "top_p": 0.9,
                "top_k": -1,
                "presence_penalty": 0.3,
                "logprobs": False,
            },
        )

        await handler(
            "train-session",
            {
                "messages": [{"role": "user", "content": "train"}],
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 5,
                ("stop" if provider == "openai" else "stop_sequences"): ["END"],
                "max_tokens": 128,
            },
        )
        await handler(
            "val-session",
            {
                "messages": [{"role": "user", "content": "validate"}],
                "max_tokens": 64,
            },
        )
    finally:
        await actor.shutdown()

    expected = [
        {
            "temperature": 0.4,
            "top_p": 0.5,
            "top_k": 1,
            "presence_penalty": 0.3,
            "logprobs": True,
        },
        {
            "temperature": 0,
            "top_p": 0.9,
            "top_k": -1,
            "presence_penalty": 0.3,
            "logprobs": False,
        },
    ]

    expected[0].update(max_tokens=128, stop=["END"])
    expected[1]["max_tokens"] = 64
    if allowed_keys and "temperature" in allowed_keys:
        expected[0].update(temperature=0.7, top_p=0.8, top_k=5)
    assert [call["sampling_params"] for call in backend.calls] == expected


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_continuation_preserves_prompt_and_generation_masks(ray_runtime):
    """Token-truth: on a continuation turn, the incremental interstitial tokens
    (tool results, chat-template glue) get ``response_mask=0``, while the
    newly generated assistant tokens get ``response_mask=1``."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    actor = GatewayActor.remote(GatewayActorConfig(tokenizer=FakeTokenizer()), QueuedBackend(["FIRST", "SECOND"]))
    ray.get(actor.start.remote())
    session = ray.get(actor.create_session.remote("session-continuation-mask"))

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        first = await client.post(
            f"{session.base_url}/chat/completions",
            json={
                "model": "dummy-model",
                "messages": [
                    {
                        "role": "user",
                        "content": "first turn",
                    }
                ],
            },
        )
        assert first.status_code == 200

        second = await client.post(
            f"{session.base_url}/chat/completions",
            json={
                "model": "dummy-model",
                "messages": [
                    {"role": "user", "content": "first turn"},
                    {"role": "assistant", "content": "FIRST"},
                    {"role": "user", "content": "follow up"},
                ],
            },
        )
        assert second.status_code == 200

    trajectories = ray.get(actor.finalize_session.remote("session-continuation-mask"))
    ray.get(actor.shutdown.remote())

    assert len(trajectories) == 1
    assert 0 in trajectories[0].response_mask
    assert trajectories[0].response_mask[-len("SECOND") :] == [1] * len("SECOND")


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("coalesce", [True, False])
async def test_gateway_actor_parallel_same_session_requests(coalesce):
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    backend = RecordingConcurrentBackend(["FIRST", "SECOND"], delay=0.05)
    actor = _GatewayActor(
        GatewayActorConfig(tokenizer=FakeTokenizer(), coalesce_reserved_exact_requests=coalesce), backend
    )
    actor._server_base_url = "http://gateway.local"
    await actor.create_session("session-parallel")

    async def send_request():
        return await actor._handle_openai_chat_completions(
            "session-parallel",
            {"model": "dummy-model", "messages": [{"role": "user", "content": "same session prompt"}]},
        )

    first, second = await asyncio.gather(send_request(), send_request())
    trajectories = await actor.finalize_session("session-parallel")

    assert json.loads(first.body)["choices"][0]["finish_reason"] == "stop"
    assert json.loads(second.body)["choices"][0]["finish_reason"] == "stop"
    request_ids = [window[0] for window in backend.call_windows]
    assert request_ids == ["session-parallel"] * (1 if coalesce else 2)
    assert max(start for _, start, _ in backend.call_windows) < min(finish for _, _, finish in backend.call_windows)
    assert sorted(FakeTokenizer().decode(trajectory.response_ids) for trajectory in trajectories) == (
        ["FIRST"] if coalesce else ["FIRST", "SECOND"]
    )
    if coalesce:
        assert json.loads(first.body)["choices"] == json.loads(second.body)["choices"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_rejects_malformed_requests_with_bad_request(ray_runtime):
    """Malformed request payloads (empty messages, bad types, invalid
    tool_calls/tools structure) are rejected with HTTP 400 and an
    OpenAI-style error envelope."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    actor = GatewayActor.remote(GatewayActorConfig(tokenizer=FakeTokenizer()), QueuedBackend(["DONE"]))
    ray.get(actor.start.remote())
    session = ray.get(actor.create_session.remote("session-validation"))

    cases = [
        ({"model": "dummy-model", "messages": []}, "messages must be non-empty"),
        (
            {"model": "dummy-model", "messages": [{"role": "user", "name": 123, "content": "hello"}]},
            "message.name must be a string",
        ),
        (
            {"model": "dummy-model", "messages": [{"role": "user", "content": 123}]},
            "Unsupported content type",
        ),
        (
            {
                "model": "dummy-model",
                "messages": [{"role": "assistant", "content": "", "tool_calls": {"id": "call-1"}}],
            },
            "tool_calls must be a list",
        ),
        (
            {
                "model": "dummy-model",
                "tools": {"type": "function"},
                "messages": [{"role": "user", "content": "hello"}],
            },
            "tools must be a list",
        ),
        (
            {
                "model": "dummy-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 0,
            },
            "max_tokens must be a positive integer",
        ),
    ]
    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        responses = []
        for payload, detail_fragment in cases:
            response = await client.post(
                f"{session.base_url}/chat/completions",
                json=payload,
            )
            responses.append((response, detail_fragment))

    ray.get(actor.shutdown.remote())

    for response, detail_fragment in responses:
        assert response.status_code == 400
        body = response.json()
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["code"] is None
        assert body["error"]["param"] is None
        assert detail_fragment in body["error"]["message"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_backend_failure_does_not_commit_partial_state(ray_runtime):
    """Commit-on-success isolation: when the backend raises an error, the
    chain state is not mutated. The session reports zero materialized
    trajectories and no active chains after the failed first request."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    actor = GatewayActor.remote(GatewayActorConfig(tokenizer=FakeTokenizer()), FailingBackend("boom"))
    ray.get(actor.start.remote())
    session = ray.get(actor.create_session.remote("session-backend-failure"))

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        response = await client.post(
            f"{session.base_url}/chat/completions",
            json={"model": "dummy-model", "messages": [{"role": "user", "content": "first turn"}]},
        )

    state = ray.get(actor.get_session_state.remote("session-backend-failure"))
    ray.get(actor.shutdown.remote())

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "internal_server_error"
    assert state["num_trajectories"] == 0
    assert state["has_active_trajectory"] is False


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_backend_failure_after_tool_mismatch_does_not_split(ray_runtime):
    """When the first turn succeeds but the second turn causes a backend
    failure, the first turn's trajectory is still preserved at finalization
    (materialized correctly), and the pre-failure session state shows zero
    trajectories (because the active one was not yet committed)."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import GatewayActor

    actor = GatewayActor.remote(
        GatewayActorConfig(tokenizer=FakeTokenizer()),
        SequencedBackend(["FIRST", RuntimeError("boom")]),
    )
    ray.get(actor.start.remote())
    session = ray.get(actor.create_session.remote("session-failure-mismatch"))

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        first = await client.post(
            f"{session.base_url}/chat/completions",
            json={
                "model": "dummy-model",
                "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "first turn"}],
            },
        )
        assert first.status_code == 200

    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        second = await client.post(
            f"{session.base_url}/chat/completions",
            json={
                "model": "dummy-model",
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
                "messages": [
                    {"role": "user", "content": "first turn"},
                    {"role": "assistant", "content": "FIRST"},
                    {"role": "user", "content": "follow up"},
                ],
            },
        )
        assert second.status_code == 500

    state = ray.get(actor.get_session_state.remote("session-failure-mismatch"))
    trajectories = ray.get(actor.finalize_session.remote("session-failure-mismatch"))
    ray.get(actor.shutdown.remote())

    assert state["num_trajectories"] == 0
    assert len(trajectories) == 1
    assert trajectories[0].response_ids == [ord(char) for char in "FIRST"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_gateway_actor_tool_call_decode_returns_openai_format(monkeypatch):
    """When tool_parser_name is set and model outputs tool call tokens,
    the HTTP response should contain tool_calls in OpenAI format."""
    import uni_agent.gateway.session.codec as codec_mod
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    def fake_vllm_parser(self, text, tools, parser_name):
        assert tools
        assert parser_name == "hermes"
        if "<tool_call>" not in text:
            return text, []
        return "", [SimpleNamespace(name="search", arguments='{"query":"weather"}')]

    def fail_sync_parser(*args, **kwargs):
        raise AssertionError("rollout backend should select the vLLM parser")

    async def fail_async_parser(*args, **kwargs):
        raise AssertionError("rollout backend should select the vLLM parser")

    monkeypatch.setattr(codec_mod.MessageCodec, "_process_tool_calls_sglang", fail_sync_parser)
    monkeypatch.setattr(codec_mod.MessageCodec, "_process_tool_calls_vllm", fake_vllm_parser)
    monkeypatch.setattr(codec_mod.MessageCodec, "_process_tool_calls_verl", fail_async_parser)
    tool_call_text = '<tool_call>\n{"name": "search", "arguments": {"query": "weather"}}\n</tool_call>'
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            tool_parser_name="hermes",
            rollout_backend="vllm",
        ),
        QueuedBackend([tool_call_text, "sunny today"]),
    )
    await actor.start()
    await actor.create_session("session-tool-call")
    try:
        # First request: model returns a tool call
        first = await actor._handle_openai_chat_completions(
            "session-tool-call",
            {
                "model": "dummy-model",
                "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": "what is the weather?"}],
            },
        )
        assert first.status_code == 200
        first_data = json.loads(first.body)
        assert first_data["choices"][0]["finish_reason"] == "tool_calls"
        tool_calls = first_data["choices"][0]["message"].get("tool_calls")
        assert tool_calls is not None
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "search"
        assert tool_calls[0]["type"] == "function"
        assert "id" in tool_calls[0]
        # HTTP response arguments should be a JSON string (OpenAI compatible)
        assert isinstance(tool_calls[0]["function"]["arguments"], str)
        [active_chain] = actor._sessions["session-tool-call"].active_chains
        internal_arguments = active_chain.message_history[-1]["tool_calls"][0]["function"]["arguments"]
        assert internal_arguments == {"query": "weather"}

        # Second request: agent sends back tool result as continuation
        second = await actor._handle_openai_chat_completions(
            "session-tool-call",
            {
                "model": "dummy-model",
                "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
                "messages": [
                    {"role": "user", "content": "what is the weather?"},
                    {"role": "assistant", "content": None, "tool_calls": tool_calls},
                    {"role": "tool", "tool_call_id": tool_calls[0]["id"], "content": "sunny and warm"},
                ],
            },
        )
        assert second.status_code == 200
        assert json.loads(second.body)["choices"][0]["message"]["content"] == "sunny today"

        trajectories = await actor.finalize_session("session-tool-call")
    finally:
        await actor.shutdown()

    assert len(trajectories) == 1
    # Should have both mask=0 (incremental) and mask=1 (model output) tokens
    assert 0 in trajectories[0].response_mask
    assert 1 in trajectories[0].response_mask


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_anthropic_messages_end_to_end():
    """The Anthropic Messages route lowers a simple request, runs one
    generation, and serializes an Anthropic message response."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), InspectingBackend())
    await actor.start()
    try:
        await actor.create_session("s-anth")
        resp = await actor._handle_anthropic_messages(
            "s-anth",
            {"model": "claude-x", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        body = json.loads(resp.body)
        assert body["type"] == "message"
        assert body["content"][0]["type"] == "text"
        assert "input_tokens" in body["usage"]
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_anthropic_and_openai_produce_identical_trajectory():
    """An Anthropic request and its equivalent OpenAI request yield identical
    token-truth (prompt_ids/response_ids/response_mask/response_logprobs)."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), QueuedBackend(["same", "same"]))
    await actor.start()
    try:
        await actor.create_session("s-oa")
        await actor._handle_openai_chat_completions(
            "s-oa",
            {
                "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
                "max_tokens": 16,
            },
        )
        oa = (await actor.finalize_session("s-oa"))[0]

        await actor.create_session("s-an")
        await actor._handle_anthropic_messages(
            "s-an", {"system": "Be brief.", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
        )
        an = (await actor.finalize_session("s-an"))[0]

        assert oa.prompt_ids == an.prompt_ids
        assert oa.response_ids == an.response_ids
        assert oa.response_mask == an.response_mask
        assert oa.response_logprobs == an.response_logprobs
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_anthropic_tool_turn_round_trip_extends_not_reencodes(monkeypatch):
    """A real Anthropic tool_result round trip extends the existing trajectory."""
    import uni_agent.gateway.session.codec as codec_mod
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    monkeypatch.setattr(codec_mod.MessageCodec, "_extract_tool_calls", fake_tool_call_dispatch)
    tool_call_text = '<tool_call>\n{"name": "search", "arguments": {"query": "weather"}}\n</tool_call>'
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            tool_parser_name="hermes",
        ),
        QueuedBackend([tool_call_text, "sunny today"]),
    )
    await actor.start()
    try:
        await actor.create_session("s-rt")
        first = await actor._handle_anthropic_messages(
            "s-rt",
            {
                "max_tokens": 16,
                "tools": [{"name": "search", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "go"}],
            },
        )
        first_body = json.loads(first.body)
        tool_use = first_body["content"][0]
        assert tool_use["type"] == "tool_use"
        await actor._handle_anthropic_messages(
            "s-rt",
            {
                "max_tokens": 16,
                "tools": [{"name": "search", "input_schema": {"type": "object"}}],
                "messages": [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": first_body["content"]},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use["id"],
                                "content": "sunny and warm",
                            }
                        ],
                    },
                ],
            },
        )
        trajectories = await actor.finalize_session("s-rt")
        assert len(trajectories) == 1
        assert 0 in trajectories[0].response_mask
        assert 1 in trajectories[0].response_mask
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_anthropic_error_envelope_shape():
    """Malformed Anthropic requests return Anthropic-shaped error bodies rather
    than OpenAI or FastAPI default error envelopes."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), InspectingBackend())
    await actor.start()
    try:
        await actor.create_session("s-err")
        transport = httpx.ASGITransport(app=actor._app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            r = await client.post(
                "/sessions/s-err/v1/messages",
                json={"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}], "tool_choice": {"type": "any"}},
            )
        assert r.status_code == 400
        body = r.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"
        assert "message" in body["error"]
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_provider_malformed_json_uses_error_envelope():
    """Invalid JSON is reported through the matching provider error envelope."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), InspectingBackend())
    await actor.start()
    try:
        await actor.create_session("s-json-anth")
        await actor.create_session("s-json-openai")
        transport = httpx.ASGITransport(app=actor._app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            anthropic = await client.post(
                "/sessions/s-json-anth/v1/messages",
                content="{bad",
                headers={"content-type": "application/json"},
            )
            openai = await client.post(
                "/sessions/s-json-openai/v1/chat/completions",
                content="{bad",
                headers={"content-type": "application/json"},
            )
        assert anthropic.status_code == 400
        anthropic_body = anthropic.json()
        assert anthropic_body["type"] == "error"
        assert anthropic_body["error"]["type"] == "invalid_request_error"
        assert "message" in anthropic_body["error"]

        assert openai.status_code == 400
        openai_body = openai.json()
        assert openai_body["error"]["type"] == "invalid_request_error"
        assert "message" in openai_body["error"]
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_unhandled_exception_uses_provider_error_envelope(monkeypatch):
    """Unhandled route exceptions still produce provider-shaped error bodies,
    not FastAPI's default {"detail": ...} envelope."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    def _explode(*args, **kwargs):
        raise KeyError("simulated programmer bug")

    cases = [
        (
            "uni_agent.gateway.gateway.anthropic_to_internal",
            "s-unhandled-anth",
            "/sessions/s-unhandled-anth/v1/messages",
            {"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]},
            "api_error",
            True,
        ),
        (
            "uni_agent.gateway.gateway.openai_to_internal",
            "s-unhandled-oa",
            "/sessions/s-unhandled-oa/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            "internal_server_error",
            False,
        ),
    ]
    for patch_target, session_id, path, payload, expected_error_type, has_top_level_type in cases:
        with monkeypatch.context() as m:
            m.setattr(patch_target, _explode)
            actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), InspectingBackend())
            await actor.start()
            try:
                await actor.create_session(session_id)
                transport = httpx.ASGITransport(app=actor._app, raise_app_exceptions=False)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
                    r = await client.post(path, json=payload)
                assert r.status_code == 500
                body = r.json()
                if has_top_level_type:
                    assert body["type"] == "error"
                assert body["error"]["type"] == expected_error_type
                assert body["error"]["message"] == "Internal server error"
            finally:
                await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("endpoint", ["chat/completions", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("image_role", ["user", "tool"])
@pytest.mark.asyncio
async def test_text_only_image_is_http_400_before_generation(endpoint, stream, image_role):
    """Reject unsupported media through real ASGI routes before JSON or SSE starts."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    backend = SequencedBackend(["SHOULD_NOT_RUN"])
    actor = _GatewayActor(GatewayActorConfig(tokenizer=FakeTokenizer()), backend)
    await actor.start()
    try:
        await actor.create_session("media-error")
        if endpoint == "responses":
            image = {"type": "input_image", "image_url": "image://unsupported.png"}
            item = (
                {"type": "function_call_output", "call_id": "crop", "output": [image]}
                if image_role == "tool"
                else {"role": "user", "content": [image]}
            )
            payload = {"input": [{"role": "user", "content": "start"}, item], "stream": stream}
        else:
            image = {"type": "image_url", "image_url": {"url": "image://unsupported.png"}}
            payload = {
                "messages": [
                    {"role": "user", "content": "start"},
                    {"role": image_role, "tool_call_id": "crop", "content": [image]},
                ],
                "stream": stream,
            }
        transport = httpx.ASGITransport(app=actor._app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            response = await client.post(f"/sessions/media-error/v1/{endpoint}", json=payload)
        assert response.status_code == 400
        assert response.headers["content-type"].startswith("application/json")
        assert response.json()["error"]["type"] == "invalid_request_error"
        assert "multimodal processor" in response.json()["error"]["message"]
        assert backend.calls == []
        assert await actor.finalize_session("media-error") == []
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_incremental_video_is_http_400_without_changing_chain(stream):
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    backend = SequencedBackend(["FIRST", "SHOULD_NOT_RUN"])
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(), processor=FakeProcessor(), vision_info_extractor=fake_vision_info_extractor
        ),
        backend,
    )
    await actor.start()
    try:
        await actor.create_session("video-error")
        transport = httpx.ASGITransport(app=actor._app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            first_message = {"role": "user", "content": "start"}
            first = await client.post("/sessions/video-error/v1/chat/completions", json={"messages": [first_message]})
            assert first.status_code == 200
            response = await client.post(
                "/sessions/video-error/v1/chat/completions",
                json={
                    "messages": [
                        first_message,
                        first.json()["choices"][0]["message"],
                        {
                            "role": "tool",
                            "tool_call_id": "video",
                            "content": [{"type": "video_url", "video_url": {"url": "video://unsupported.mp4"}}],
                        },
                    ],
                    "stream": stream,
                },
            )
        assert response.status_code == 400
        assert response.json()["error"]["type"] == "invalid_request_error"
        assert "incremental video" in response.json()["error"]["message"]
        assert len(backend.calls) == 1
        trajectories = await actor.finalize_session("video-error")
        assert len(trajectories) == 1
        assert trajectories[0].multi_modal_data is None
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("endpoint", ["chat/completions", "responses"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_media_extractor_value_error_remains_http_500(endpoint, stream):
    """Unexpected processor failures must not be reclassified as unsupported media."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    async def failing_extractor(*args, **kwargs):
        raise ValueError("unexpected decoder failure")

    backend = SequencedBackend(["SHOULD_NOT_RUN"])
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(), processor=FakeProcessor(), vision_info_extractor=failing_extractor
        ),
        backend,
    )
    await actor.start()
    try:
        await actor.create_session("decoder-error")
        if endpoint == "responses":
            payload = {
                "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "image://error.png"}]}],
                "stream": stream,
            }
        else:
            payload = {
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "image://error.png"}}]}
                ],
                "stream": stream,
            }
        transport = httpx.ASGITransport(app=actor._app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            response = await client.post(f"/sessions/decoder-error/v1/{endpoint}", json=payload)
        assert response.status_code == 500
        assert response.json()["error"] == {
            "type": "internal_server_error",
            "message": "Internal server error",
            "code": None,
            "param": None,
        }
        assert backend.calls == []
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("use_tree_trajectory_manager", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_gateway_actor_anthropic_continuation_capacity_exhausted_returns_http_400(
    use_tree_trajectory_manager,
    stream,
):
    """Anthropic /v1/messages returns a non-retryable prompt-too-long 400 when
    continuation context exceeds trajectory capacity."""
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    first_messages = [{"role": "user", "content": "search"}]
    prompt_length = len(FakeTokenizer().apply_chat_template(first_messages))
    backend = SequencedBackend(["A" * 45, "SHOULD_NOT_RUN"])
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            prompt_length=prompt_length,
            response_length=50,
            use_tree_trajectory_manager=use_tree_trajectory_manager,
        ),
        backend,
    )
    await actor.start()
    try:
        sid = f"anthropic-cap-b-{use_tree_trajectory_manager}-{stream}"
        await actor.create_session(sid)
        transport = httpx.ASGITransport(app=actor._app, raise_app_exceptions=False)
        path = f"/sessions/{sid}/v1/messages"
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            first = await client.post(
                path,
                json={"model": "m", "max_tokens": 64, "messages": first_messages},
            )
            assert first.status_code == 200
            backend.calls.clear()

            second = await client.post(
                path,
                json={
                    "model": "m",
                    "max_tokens": 64,
                    "stream": stream,
                    "messages": [
                        *first_messages,
                        {"role": "assistant", "content": "A" * 45},
                        {"role": "user", "content": "continue"},
                    ],
                },
            )
        assert second.status_code == 400
        body = second.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["message"].startswith("prompt is too long:")
        assert f"> {prompt_length + 50} maximum" in body["error"]["message"]
        assert backend.calls == []

        trajectories = await actor.finalize_session(sid)
        assert len(trajectories) == 1
        assert trajectories[0].extra_fields["materialization_reason"] == "max_trajectory_length"
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("use_tree_trajectory_manager", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_gateway_actor_anthropic_generation_hitting_capacity_returns_http_400_and_keeps_tokens(
    use_tree_trajectory_manager,
    stream,
):
    """When generation stops with length right at trajectory capacity, Anthropic
    /v1/messages returns HTTP 400 while preserving the committed trajectory."""
    from unittest.mock import AsyncMock

    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor
    from verl.workers.rollout.replica import TokenOutput

    messages = [{"role": "user", "content": "hello"}]
    prompt_length = len(FakeTokenizer().apply_chat_template(messages))
    backend = SimpleNamespace(
        generate=AsyncMock(return_value=TokenOutput(token_ids=[ord(c) for c in "FULL"], stop_reason="length"))
    )
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            prompt_length=prompt_length,
            response_length=4,
            use_tree_trajectory_manager=use_tree_trajectory_manager,
        ),
        backend,
    )
    await actor.start()
    try:
        sid = f"anthropic-cap-a-{use_tree_trajectory_manager}-{stream}"
        await actor.create_session(sid)
        transport = httpx.ASGITransport(app=actor._app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            response = await client.post(
                f"/sessions/{sid}/v1/messages",
                json={"model": "m", "max_tokens": 32, "stream": stream, "messages": messages},
            )
        assert response.status_code == 400
        body = response.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"
        expected_message = f"prompt is too long: {prompt_length + 4} tokens > {prompt_length + 4} maximum"
        assert body["error"]["message"] == expected_message

        trajectories = await actor.finalize_session(sid)
        assert len(trajectories) == 1
        assert "".join(chr(t) for t in trajectories[0].response_ids) == "FULL"
        assert trajectories[0].response_mask == [1, 1, 1, 1]
        assert trajectories[0].extra_fields["materialization_reason"] == "max_trajectory_length"
    finally:
        await actor.shutdown()


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("use_tree_trajectory_manager", [False, True])
@pytest.mark.asyncio
async def test_gateway_actor_anthropic_per_turn_max_tokens_below_capacity_stays_http_200(
    use_tree_trajectory_manager,
):
    """A normal per-turn max_tokens stop below trajectory capacity must still
    return HTTP 200 with stop_reason='max_tokens'."""
    from unittest.mock import AsyncMock

    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor
    from verl.workers.rollout.replica import TokenOutput

    messages = [{"role": "user", "content": "hello"}]
    prompt_length = len(FakeTokenizer().apply_chat_template(messages))
    backend = SimpleNamespace(
        generate=AsyncMock(return_value=TokenOutput(token_ids=[ord(c) for c in "PART"], stop_reason="length"))
    )
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            prompt_length=prompt_length,
            response_length=32,
            use_tree_trajectory_manager=use_tree_trajectory_manager,
        ),
        backend,
    )
    await actor.start()
    try:
        sid = f"anthropic-turn-cap-{use_tree_trajectory_manager}"
        await actor.create_session(sid)
        transport = httpx.ASGITransport(app=actor._app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            response = await client.post(
                f"/sessions/{sid}/v1/messages",
                json={"model": "m", "max_tokens": 4, "messages": messages},
            )
        assert response.status_code == 200
        assert response.json()["stop_reason"] == "max_tokens"

        trajectories = await actor.finalize_session(sid)
        assert len(trajectories) == 1
        assert "materialization_reason" not in trajectories[0].extra_fields
    finally:
        await actor.shutdown()
