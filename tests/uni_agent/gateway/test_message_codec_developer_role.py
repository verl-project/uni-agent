import pytest

from tests.uni_agent.support import FakeTokenizer


class _NoDeveloperTokenizer(FakeTokenizer):
    """Template that rejects the Responses-native ``developer`` role."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        if any(message.get("role") == "developer" for message in messages):
            raise ValueError("Unexpected role 'developer'")
        return super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            **kwargs,
        )


class _DeveloperTokenizer(FakeTokenizer):
    """ChatML-style template that renders the ``developer`` role natively."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        parts = []
        for message in messages:
            parts.append(f"<|im_start|>{message['role']}\n{self._normalize_content(message.get('content', ''))}\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        text = "".join(parts)
        return [ord(char) for char in text] if tokenize else text


class _HarmonyDeveloperTokenizer(FakeTokenizer):
    """Harmony-style (GPT-OSS) template: supports ``developer`` via ``<|start|>`` markers.

    Renders neither ``<|im_start|>developer`` nor ``developer:`` yet still treats
    ``developer`` as a distinct role, which a substring probe would miss.
    """

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        parts = []
        for message in messages:
            parts.append(
                f"<|start|>{message['role']}<|message|>{self._normalize_content(message.get('content', ''))}<|end|>"
            )
        if add_generation_prompt:
            parts.append("<|start|>assistant<|message|>")
        text = "".join(parts)
        return [ord(char) for char in text] if tokenize else text


class _SilentDropDeveloperTokenizer(FakeTokenizer):
    """Template that silently drops unknown roles instead of raising."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        kept = [message for message in messages if message.get("role") in {"system", "user", "assistant"}]
        return super().apply_chat_template(
            kept,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            **kwargs,
        )


class _UppercasingDeveloperTokenizer(_DeveloperTokenizer):
    """ChatML template that supports ``developer`` but upper-cases content.

    Exercises the body-presence check: the probe body is rewritten, yet the role
    must still be recognized as supported (regression guard).
    """

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        normalized = [
            {**message, "content": self._normalize_content(message.get("content", "")).upper()} for message in messages
        ]
        return super().apply_chat_template(
            normalized,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            **kwargs,
        )


@pytest.mark.cpu
@pytest.mark.level0
def test_developer_probe_recognizes_harmony_style_template():
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_HarmonyDeveloperTokenizer())
    assert codec._supports_developer is True
    # Supported developer must not be rewritten into a system message.
    messages = [
        {"role": "system", "content": "base"},
        {"role": "developer", "content": "tool rules"},
        {"role": "user", "content": "hi"},
    ]
    assert codec.model_messages_for(messages) == messages


@pytest.mark.cpu
@pytest.mark.level0
def test_developer_probe_recognizes_content_normalizing_template():
    from uni_agent.gateway.session.codec import MessageCodec

    # A template that rewrites content (upper-casing) still supports developer;
    # the normalized body check must not mistake it for a silent-drop template.
    codec = MessageCodec(_UppercasingDeveloperTokenizer())
    assert codec._supports_developer is True
    messages = [
        {"role": "system", "content": "base"},
        {"role": "developer", "content": "tool rules"},
        {"role": "user", "content": "hi"},
    ]
    assert codec.model_messages_for(messages) == messages


@pytest.mark.cpu
@pytest.mark.level0
def test_developer_probe_rejects_silent_drop_template():
    from uni_agent.gateway.session.codec import MessageCodec

    # The body is dropped rather than rendered differently, so the role must be
    # treated as unsupported and folded (preserving content) instead of lost.
    assert MessageCodec(_SilentDropDeveloperTokenizer())._supports_developer is False


@pytest.mark.cpu
@pytest.mark.level0
def test_developer_probe_keeps_roles_for_template_less_encoders():
    from uni_agent.gateway.session.codec import MessageCodec

    class _NoTemplateTokenizer(FakeTokenizer):
        chat_template = None

    assert MessageCodec(_NoTemplateTokenizer())._supports_developer is True


@pytest.mark.cpu
@pytest.mark.level0
def test_developer_probe_skipped_for_deepseek_v4_native_encoder():
    from uni_agent.gateway.session.codec import MessageCodec

    # DeepSeek-V4 renders through ``encode_messages`` (not the Jinja template) and
    # handles ``developer`` itself. Even if a placeholder template is present that
    # would reject ``developer``, the probe must be skipped so roles are preserved.
    class _DeepSeekV4PlaceholderTokenizer(FakeTokenizer):
        chat_template = "{{ messages }}"

        def convert_tokens_to_ids(self, token):
            # The real DeepSeek-V4 builder resolves its EOS token at construction;
            # provide a stable id so the builder can be built with this fake.
            return 1 if token == "<｜end▁of▁sentence｜>" else None

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
            if any(message.get("role") == "developer" for message in messages):
                raise ValueError("Unexpected role 'developer'")
            return super().apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                tools=tools,
                **kwargs,
            )

    codec = MessageCodec(_DeepSeekV4PlaceholderTokenizer(), hf_model_type="deepseek_v4")
    assert codec._supports_developer is True
    messages = [
        {"role": "system", "content": "base"},
        {"role": "developer", "content": "tool rules"},
        {"role": "user", "content": "hi"},
    ]
    assert codec.model_messages_for(messages) == messages


@pytest.mark.cpu
@pytest.mark.level0
def test_unsupported_developer_merges_system_and_developer_into_one_system():
    from uni_agent.gateway.session.codec import MessageCodec

    tokenizer = _NoDeveloperTokenizer()
    codec = MessageCodec(tokenizer)
    messages = [
        {"role": "system", "content": "base instructions"},
        {"role": "developer", "content": "tool instructions"},
        {"role": "user", "content": "inspect"},
    ]

    view = codec.model_messages_for(messages)

    assert view == [
        {"role": "system", "content": "base instructions\n\ntool instructions"},
        {"role": "user", "content": "inspect"},
    ]
    # The session-owned history is never mutated.
    assert messages[1] == {"role": "developer", "content": "tool instructions"}


@pytest.mark.cpu
@pytest.mark.level0
def test_unsupported_developer_folds_leading_block_into_one_system():
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_NoDeveloperTokenizer())
    messages = [
        {"role": "system", "content": "base instructions"},
        {"role": "developer", "content": "tool instructions"},
        {"role": "developer", "content": "style instructions"},
        {"role": "user", "content": "inspect"},
    ]

    view = codec.model_messages_for(messages)

    assert view == [
        {"role": "system", "content": "base instructions\n\ntool instructions\n\nstyle instructions"},
        {"role": "user", "content": "inspect"},
    ]


@pytest.mark.cpu
@pytest.mark.level0
def test_unsupported_developer_preserves_interleaved_block_order_when_folding():
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_NoDeveloperTokenizer())
    header = {
        "role": "developer",
        "content": [
            {"type": "text", "text": "Image A:"},
            {"type": "image", "image": "A"},
            {"type": "text", "text": "Image B:"},
            {"type": "image", "image": "B"},
        ],
    }
    messages = [header, {"role": "user", "content": "describe"}]

    view = codec.model_messages_for(messages)

    # Folding developer -> system must keep every block in place so each label
    # stays next to the media it describes.
    assert view == [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "Image A:"},
                {"type": "image", "image": "A"},
                {"type": "text", "text": "Image B:"},
                {"type": "image", "image": "B"},
            ],
        },
        {"role": "user", "content": "describe"},
    ]


@pytest.mark.cpu
@pytest.mark.level0
def test_unsupported_developer_leaves_lone_multimodal_system_untouched():
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_NoDeveloperTokenizer())
    header = {
        "role": "system",
        "content": [
            {"type": "text", "text": "Image A:"},
            {"type": "image", "image": "A"},
            {"type": "text", "text": "Image B:"},
            {"type": "image", "image": "B"},
        ],
    }
    messages = [header, {"role": "user", "content": "describe"}]

    # No developer to merge: a lone system header must pass through unchanged,
    # even when the template rejects developer.
    assert codec.model_messages_for(messages) == messages


@pytest.mark.cpu
@pytest.mark.level0
def test_unsupported_developer_multimodal_header_fold_keeps_order_across_messages():
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_NoDeveloperTokenizer())
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "S"}]},
        {
            "role": "developer",
            "content": [
                {"type": "image", "image": "A"},
                {"type": "text", "text": "A label"},
            ],
        },
        {"role": "user", "content": "hi"},
    ]

    view = codec.model_messages_for(messages)

    # Concatenation across header messages stays in order; a media block breaks
    # text adjacency, so each surrounding label remains its own text block.
    assert view == [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "S"},
                {"type": "image", "image": "A"},
                {"type": "text", "text": "A label"},
            ],
        },
        {"role": "user", "content": "hi"},
    ]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    "header",
    [
        {"role": "developer", "content": ""},
        {"role": "system", "content": ""},
        {"role": "developer", "content": None},
        {"role": "developer", "content": []},
    ],
)
def test_unsupported_developer_retains_one_empty_system_for_empty_header(header):
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_NoDeveloperTokenizer())
    messages = [header, {"role": "user", "content": "hi"}]

    assert codec.model_messages_for(messages) == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "hi"},
    ]


@pytest.mark.cpu
@pytest.mark.level0
def test_unsupported_developer_keeps_mid_conversation_developer_in_place():
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_NoDeveloperTokenizer())
    messages = [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "a0"},
        {"role": "developer", "content": "new instruction"},
        {"role": "user", "content": "u1"},
    ]

    view = codec.model_messages_for(messages)

    # Header stays a single system; the mid-conversation developer becomes a
    # system at its own position (never folded forward to the leading system).
    assert view == [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "a0"},
        {"role": "system", "content": "new instruction"},
        {"role": "user", "content": "u1"},
    ]


@pytest.mark.cpu
@pytest.mark.level0
def test_unsupported_developer_merge_projection_is_append_stable():
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_NoDeveloperTokenizer())
    header = [{"role": "system", "content": "base"}]
    history = header + [
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "a0"},
    ]

    # A fresh rebuild of the full history must match the projection the merge
    # builds from (projected history) + (projected appended slice, unfolded).
    appended = [
        {"role": "developer", "content": "mid instruction"},
        {"role": "user", "content": "u1"},
    ]
    full_view = codec.model_messages_for(history + appended)
    composed_view = codec.model_messages_for(history) + codec.model_messages_for(appended, fold_header=False)
    assert full_view == composed_view


@pytest.mark.cpu
@pytest.mark.level0
def test_unsupported_developer_folds_header_when_previously_empty():
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_NoDeveloperTokenizer())
    appended = [
        {"role": "system", "content": "A"},
        {"role": "developer", "content": "B"},
        {"role": "user", "content": "u"},
    ]

    full_view = codec.model_messages_for(appended)
    composed_view = [] + codec.model_messages_for(appended, fold_header=True)
    assert full_view == composed_view
    assert full_view[0] == {"role": "system", "content": "A\n\nB"}


@pytest.mark.cpu
@pytest.mark.level0
def test_supported_developer_keeps_roles_unchanged():
    from uni_agent.gateway.session.codec import MessageCodec

    codec = MessageCodec(_DeveloperTokenizer())
    messages = [
        {"role": "system", "content": "base instructions"},
        {"role": "developer", "content": "tool instructions"},
        {"role": "user", "content": "inspect"},
    ]

    assert codec.model_messages_for(messages) == messages


@pytest.mark.cpu
@pytest.mark.level0
def test_build_initial_tokens_degrades_developer_for_unsupported_template():
    from uni_agent.gateway.session.codec import MessageCodec

    tokenizer = _NoDeveloperTokenizer()
    codec = MessageCodec(tokenizer)
    messages = [
        {"role": "system", "content": "base"},
        {"role": "developer", "content": "extra"},
        {"role": "user", "content": "hi"},
    ]

    prompt_ids = codec.build_initial_tokens(messages)
    rendered = tokenizer.decode(prompt_ids)

    assert "developer:" not in rendered
    # Merged system text appears before the user turn.
    assert rendered.index("base") < rendered.index("extra") < rendered.index("user:hi")


@pytest.mark.cpu
@pytest.mark.level0
def test_build_initial_tokens_keeps_developer_for_supported_template():
    from uni_agent.gateway.session.codec import MessageCodec

    tokenizer = _DeveloperTokenizer()
    codec = MessageCodec(tokenizer)
    messages = [
        {"role": "developer", "content": "extra"},
        {"role": "user", "content": "hi"},
    ]

    rendered = tokenizer.decode(codec.build_initial_tokens(messages))

    assert "<|im_start|>developer" in rendered


@pytest.mark.cpu
@pytest.mark.level0
def test_merge_context_tokens_degrades_appended_developer_without_shifting_prefix():
    from uni_agent.gateway.session.codec import MessageCodec

    tokenizer = _NoDeveloperTokenizer()
    codec = MessageCodec(tokenizer)
    previous_messages = [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "start"},
    ]
    runtime_ids = codec.build_initial_tokens(previous_messages)
    assistant_ids = tokenizer.encode("working")
    runtime_ids = runtime_ids + assistant_ids
    previous_messages = previous_messages + [{"role": "assistant", "content": "working"}]

    updated_messages = previous_messages + [
        {"role": "developer", "content": "new instruction"},
        {"role": "user", "content": "continue"},
    ]

    merged_ids = codec.merge_context_tokens(previous_messages, updated_messages, runtime_ids).token_ids

    merged_text = tokenizer.decode(merged_ids)
    assert "developer:" not in merged_text
    assert "system:new instruction" in merged_text
    # The stored prefix (prompt + assistant turn) is preserved byte-for-byte.
    assert merged_ids[: len(runtime_ids)] == runtime_ids
