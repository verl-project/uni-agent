from types import SimpleNamespace

import pytest

from tests.uni_agent.support import FakeTokenizer
from uni_agent.gateway.session.codec import MessageCodec, _split_generation_thinking

_THINK_OPEN = "<" + "think>"
_THINK_CLOSE = "</" + "think>"


class _PromptThinkingTokenizer(FakeTokenizer):
    """Fake template that owns the opening ``<think>`` in its generation prompt."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        text = super().apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            **kwargs,
        )
        if add_generation_prompt:
            text += "<think>"
        return [ord(char) for char in text] if tokenize else text


class _EosTokenizer(FakeTokenizer):
    eos_token = "<|im_end|>"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    "text, prompt_opens_thinking, expected",
    [
        (f"plan{_THINK_CLOSE}answer", False, (None, f"plan{_THINK_CLOSE}answer")),
        (f"plan{_THINK_CLOSE}answer", True, ("plan", "answer")),
        (f"{_THINK_OPEN}plan{_THINK_CLOSE}answer", False, ("plan", "answer")),
        (f"{_THINK_OPEN}plan{_THINK_CLOSE}answer", True, ("plan", "answer")),
        ("plain answer", False, (None, "plain answer")),
        ("plain answer", True, (None, "plain answer")),
        (f"{_THINK_OPEN}unterminated", False, (None, f"{_THINK_OPEN}unterminated")),
        ("unterminated", True, (None, "unterminated")),
        ("", False, (None, "")),
        ("", True, (None, "")),
    ],
)
def test_split_generation_thinking(text, prompt_opens_thinking, expected):
    assert _split_generation_thinking(text, prompt_opens_thinking=prompt_opens_thinking) == expected


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_decode_response_splits_inline_think_tags_for_text():
    tokenizer = FakeTokenizer()
    codec = MessageCodec(tokenizer)

    message, finish_reason = await codec.decode_response(tokenizer.encode(f"{_THINK_OPEN}plan{_THINK_CLOSE}answer"))

    assert message == {"role": "assistant", "content": "answer", "reasoning_content": "plan"}
    assert finish_reason == "stop"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_decode_response_splits_template_owned_think_prefix():
    tokenizer = _PromptThinkingTokenizer()
    codec = MessageCodec(tokenizer)

    assert codec._generation_prompt_opens_thinking is True
    message, _ = await codec.decode_response(tokenizer.encode(f"plan{_THINK_CLOSE}answer"))

    assert message == {"role": "assistant", "content": "answer", "reasoning_content": "plan"}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_decode_response_plain_text_is_unchanged_without_think_tags():
    tokenizer = FakeTokenizer()
    codec = MessageCodec(tokenizer)

    message, _ = await codec.decode_response(tokenizer.encode("plain answer"))

    assert message == {"role": "assistant", "content": "plain answer"}
    assert "reasoning_content" not in message


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_decode_tool_branch_strips_trailing_eos_and_splits_thinking(monkeypatch):
    tokenizer = _EosTokenizer()
    codec = MessageCodec(tokenizer, tool_parser_name="qwen3_xml")

    async def fake_extract(response_ids, tools, parser_name):
        assert parser_name == "qwen3_xml"
        return f"{_THINK_OPEN}plan{_THINK_CLOSE}visible<|im_end|>", [SimpleNamespace(name="f", arguments='{"a": 1}')]

    monkeypatch.setattr(codec, "_extract_tool_calls", fake_extract)

    message, finish_reason = await codec.decode_response(
        [1],
        tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
    )

    assert finish_reason == "tool_calls"
    assert message["content"] == "visible"
    assert message["reasoning_content"] == "plan"
    assert message["tool_calls"] == [
        {
            "id": message["tool_calls"][0]["id"],
            "type": "function",
            "function": {"name": "f", "arguments": {"a": 1}},
        }
    ]


@pytest.mark.cpu
@pytest.mark.level0
def test_strip_trailing_stop_token_drops_repeated_eos_text_only():
    tokenizer = _EosTokenizer()
    codec = MessageCodec(tokenizer)

    assert codec._strip_trailing_stop_token("done<|im_end|>") == "done"
    assert codec._strip_trailing_stop_token("done<|im_end|>  <|im_end|>") == "done"
    assert codec._strip_trailing_stop_token("done <|im_end|>") == "done"
    assert codec._strip_trailing_stop_token("done without eos") == "done without eos"


@pytest.mark.cpu
@pytest.mark.level0
def test_strip_trailing_stop_token_without_eos_text_is_noop():
    codec = MessageCodec(FakeTokenizer())

    assert codec._strip_trailing_stop_token("done<|im_end|>") == "done<|im_end|>"
