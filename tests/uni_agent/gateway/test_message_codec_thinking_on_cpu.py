from types import SimpleNamespace

import pytest

from tests.uni_agent.support import FakeTokenizer, TokenOutput
from uni_agent.gateway.adapters.openai_chat import openai_to_internal
from uni_agent.gateway.session import GatewaySession, SessionHandle
from uni_agent.gateway.session.codec import MessageCodec, _split_generation_thinking

_THINK_OPEN = "<" + "think>"
_THINK_CLOSE = "</" + "think>"


class _SpecialThinkTokenizer(FakeTokenizer):
    """Template-owned opening tag with think/EOS markers encoded as special tokens."""

    eos_token = "<|im_end|>"
    eos_token_id = 151645
    _SPECIAL_TOKENS = {_THINK_OPEN: 151648, _THINK_CLOSE: 151649, eos_token: eos_token_id}
    _SPECIAL_IDS = {token_id: token for token, token_id in _SPECIAL_TOKENS.items()}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        text = super().apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            **kwargs,
        )
        if add_generation_prompt:
            text += _THINK_OPEN
        return self.encode(text) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        special = sorted(self._SPECIAL_TOKENS, key=len, reverse=True)
        token_ids = []
        cursor = 0
        while cursor < len(text):
            token = next((candidate for candidate in special if text.startswith(candidate, cursor)), None)
            if token is None:
                token_ids.append(1000 + ord(text[cursor]))
                cursor += 1
            else:
                token_ids.append(self._SPECIAL_TOKENS[token])
                cursor += len(token)
        return token_ids

    def decode(self, token_ids, skip_special_tokens=False):
        decoded = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id in self._SPECIAL_IDS:
                if not skip_special_tokens:
                    decoded.append(self._SPECIAL_IDS[token_id])
            else:
                decoded.append(chr(token_id - 1000))
        return "".join(decoded)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    "text, prompt_opens_thinking, expected",
    [
        (f"{_THINK_OPEN}plan{_THINK_CLOSE}answer", False, ("plan", "answer")),
        (f"plan{_THINK_CLOSE}answer", True, ("plan", "answer")),
        ("plain answer", False, (None, "plain answer")),
        (f"{_THINK_OPEN}unterminated", False, (None, f"{_THINK_OPEN}unterminated")),
    ],
)
def test_split_generation_thinking(text, prompt_opens_thinking, expected):
    assert _split_generation_thinking(text, prompt_opens_thinking=prompt_opens_thinking) == expected


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_decode_responses_split_thinking_and_strip_eos(monkeypatch):
    tokenizer = FakeTokenizer()
    codec = MessageCodec(tokenizer)
    message, finish_reason = await codec.decode_response(tokenizer.encode(f"{_THINK_OPEN}plan{_THINK_CLOSE}answer"))
    assert message == {"role": "assistant", "content": "answer", "reasoning_content": "plan"}
    assert finish_reason == "stop"

    # Plain text without think markers stays unchanged.
    message, _ = await codec.decode_response(tokenizer.encode("plain answer"))
    assert message == {"role": "assistant", "content": "plain answer"}

    # Special think/EOS tokens survive raw decoding: no-tool output still splits.
    special = _SpecialThinkTokenizer()
    special_codec = MessageCodec(special)
    assert special_codec._generation_prompt_opens_thinking is True
    message, _ = await special_codec.decode_response(special.encode(f"plan{_THINK_CLOSE}answer<|im_end|>"))
    assert message == {"role": "assistant", "content": "answer", "reasoning_content": "plan"}

    # Tool parsers strip reasoning before returning content; recover it from raw tokens.
    tool_codec = MessageCodec(_SpecialThinkTokenizer(), tool_parser_name="qwen3_xml")

    async def parser_stripped_reasoning(response_ids, tools, parser_name):
        return f"answer{special.eos_token}", [SimpleNamespace(name="f", arguments='{"a": 1}')]

    monkeypatch.setattr(tool_codec, "_extract_tool_calls", parser_stripped_reasoning)
    message, finish_reason = await tool_codec.decode_response(
        special.encode(f"plan{_THINK_CLOSE}answer<|im_end|>"),
        tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
    )
    assert finish_reason == "tool_calls"
    assert message["content"] == "answer"
    assert message["reasoning_content"] == "plan"
    assert message["tool_calls"][0]["function"] == {"name": "f", "arguments": {"a": 1}}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_decode_unclosed_template_thinking_keeps_text_visible_with_trace_metadata():
    special = _SpecialThinkTokenizer()
    codec = MessageCodec(special)
    # The generation prompt opened thinking and the completion never closed it:
    # text stays visible, with metadata telling observers it is reasoning.
    message, _ = await codec.decode_response(special.encode("unfinished reasoning"))
    assert message == {
        "role": "assistant",
        "content": "unfinished reasoning",
        "_reasoning_unclosed": True,
    }
    assert codec.canonicalize_message_for_prefix_comparison(message) == {
        "role": "assistant",
        "content": "unfinished reasoning",
    }
    # A closed block with empty reasoning is a plain visible answer, not unclosed thinking.
    message, _ = await codec.decode_response(special.encode(f"{_THINK_CLOSE}answer"))
    assert message == {"role": "assistant", "content": "answer"}


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_unclosed_template_thinking_marker_reaches_tracer_but_not_stored_history():
    special = _SpecialThinkTokenizer()

    class Backend:
        async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
            return TokenOutput(
                token_ids=special.encode("unfinished reasoning"),
                log_probs=None,
                stop_reason="length",
            )

    class Trace:
        success_kwargs = None

        def capacity_exhausted(self, **kwargs):
            pass

        def success(self, **kwargs):
            self.success_kwargs = kwargs

        def failure(self, exc):
            pass

        def report(self):
            pass

    trace = Trace()
    session = GatewaySession(
        SessionHandle(session_id="unclosed-thinking-trace"),
        MessageCodec(special),
        generation_tracer=lambda identity, request: trace,
    )
    request = openai_to_internal(
        {"model": "model", "messages": [{"role": "user", "content": "go"}]},
        base_sampling_params={},
        allowed_sampling_keys=frozenset(),
    )
    outcome = await session.run_generation(request, Backend())
    assert outcome.assistant_msg == {
        "role": "assistant",
        "content": "unfinished reasoning",
        "_reasoning_unclosed": True,
    }
    assert trace.success_kwargs["assistant_msg"]["_reasoning_unclosed"] is True
    assert session.active_chains[0].message_history[-1] == {
        "role": "assistant",
        "content": "unfinished reasoning",
    }
