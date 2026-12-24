"""Model-scoped codec for tokenizer, processor, tool-parser, and decode paths.

This layer stays within the model boundary: it applies chat templates, handles
processor-backed multimodal inputs, parses tools, and decodes backend outputs.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from uni_agent.gateway.session.types import UnsupportedMediaError
from uni_agent.gateway.utils import normalize_tool_arguments
from verl.utils.tokenizer import normalize_token_ids
from verl.utils.tokenizer.chat_template import apply_chat_template as _apply_chat_template
from verl.utils.tokenizer.chat_template import initialize_turn_separator
from verl.utils.tokenizer.continuous_token import MergeResult, VLContinuousTokenMixin
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

# Map backend stop_reason values into the gateway's internal finish_reason vocabulary.
_FINISH_REASON_MAP = {
    "completed": "stop",
    "stop": "stop",
    "matched_stop": "stop",
    "eos": "stop",
    "length": "length",
    "max_tokens": "length",
    "aborted": "stop",
    "abort": "stop",
}

_SGLANG_TOOL_PARSER_ALIASES = {
    "qwen3_xml": "qwen3_coder",
}

_VLLM_TOOL_PARSER_ALIASES = {
    "qwen": "qwen3_xml",
    "qwen25": "qwen3_xml",
    "qwen3": "qwen3_xml",
}

# Model types whose Continuous Token builder renders roles with its own encoder
# instead of the checkpoint's Jinja ``chat_template``. Such encoders own role
# handling (e.g. DeepSeek-V4 ``encode_messages`` already understands
# ``developer``), so the Jinja-based developer probe does not describe them and
# must be skipped, leaving ``developer`` messages untouched.
#
# MAINTENANCE: when adding a model whose builder does not render through
# ``apply_chat_template`` (for example the DeepSeek-VL2 processor, which also
# has no usable chat template), register its normalized ``model_type`` here so
# the probe is not applied to it. The source of truth is the builder selected in
# ``verl.utils.tokenizer.continuous_token_wiring`` (``_MODEL_TYPE_TO_FAMILY``);
# keep this set aligned with the families whose builders bypass Jinja.
_NATIVE_ROLE_ENCODER_MODEL_TYPES = frozenset({"deepseek_v4"})

# Bodies used to probe whether the active Jinja template understands the
# Responses-native ``developer`` role instead of rejecting it.
_DEVELOPER_PROBE_BODY = "__uni_agent_developer_probe__"
_USER_PROBE_BODY = "__uni_agent_probe_user__"


def _supports_developer_role(processing_class) -> bool:
    """Probe whether the active Jinja template treats ``developer`` as a real role.

    A template supports ``developer`` when it renders the role without raising,
    keeps the message body, and renders it differently from an equivalent
    ``system`` message. The body-presence check rejects templates that silently
    drop unknown roles; the ``developer != system`` comparison recognizes any
    real rendering (ChatML, Harmony, XML, JSON, ...) instead of matching specific
    substrings. Identical ``developer`` / ``system`` output means the role is
    aliased away, so the fallback (which folds it into ``system``) is harmless.

    Body presence is compared after case-folding and whitespace removal so a
    template that normalizes content (e.g. ``.upper()`` / ``.lower()``) is not
    mistaken for one that drops the role; a genuinely dropped body still fails
    the check.
    """
    developer_messages = [
        {"role": "developer", "content": _DEVELOPER_PROBE_BODY},
        {"role": "user", "content": _USER_PROBE_BODY},
    ]
    system_messages = [
        {"role": "system", "content": _DEVELOPER_PROBE_BODY},
        {"role": "user", "content": _USER_PROBE_BODY},
    ]
    try:
        rendered_developer = processing_class.apply_chat_template(
            developer_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        rendered_system = processing_class.apply_chat_template(
            system_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        return False
    # The body must survive rendering (rejects silent role drops) and the role
    # must not collapse into ``system`` (rejects alias/ignore templates). Body
    # presence is normalized so content-rewriting templates (case/whitespace)
    # are still recognized as supporting ``developer``.
    body_present = _normalized_probe_text(_DEVELOPER_PROBE_BODY) in _normalized_probe_text(rendered_developer)
    return body_present and rendered_developer != rendered_system


def _normalized_probe_text(text: str) -> str:
    """Case-fold and drop whitespace so content-normalizing templates still match."""
    return "".join(text.casefold().split())


def _leading_system_blocks(message: dict[str, Any]) -> list[Any]:
    """Return a header message's content as an ordered list of content blocks.

    Order is preserved so interleaved text/media (e.g. ``[text, image, text,
    image]``) keeps each label next to the media it describes.
    """
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, list):
        blocks: list[Any] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text = block.get("text")
                    if isinstance(text, str) and text:
                        blocks.append({"type": "text", "text": text})
                elif block:
                    blocks.append(block)
            elif block:
                blocks.append(block)
        return blocks
    if content is not None and content != "":
        return [{"type": "text", "text": str(content)}]
    return []


def _is_text_block(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") == "text"


def _merge_system_messages(
    messages: list[dict[str, Any]],
    *,
    fold_header: bool = True,
) -> list[dict[str, Any]]:
    """Project ``developer`` messages for a template that rejects the role.

    The leading contiguous ``system`` / ``developer`` block is optionally folded
    into one ``system`` message (``fold_header``), joining text parts with a
    blank line so multiple instructions keep their separation. Any
    ``developer`` message that appears later in the conversation is renamed to
    ``system`` in place rather than folded forward, so the projection stays
    append-stable: projecting an appended slice produces exactly the tokens the
    full projection would place at that position, and re-projecting an
    already-written history yields the same stream. Returns the input unchanged
    when there is no ``system`` / ``developer`` message to touch.

    ``fold_header=False`` disables the leading fold and only renames roles;
    callers use it for the appended slice of a continuous-token merge so the
    slice aligns with the stored prefix.
    """
    header_messages: list[dict[str, Any]] = []
    body: list[dict[str, Any]] = []
    in_header = True
    for message in messages:
        role = message.get("role")
        if in_header and role in {"system", "developer"}:
            header_messages.append(message)
            continue
        in_header = False
        if role == "developer":
            body.append({**message, "role": "system"})
        else:
            body.append(message)
    header_count = len(header_messages)
    if header_count == 0:
        return body if body is not messages else messages
    if not fold_header:
        # Keep the header messages as-is (roles already valid: system/developer
        # collapsed only in the folded branch below). Rename any developer header
        # entries to system so the template accepts them without moving tokens.
        rebuilt_header: list[dict[str, Any]] = []
        for message in header_messages:
            rebuilt_header.append({**message, "role": "system"} if message.get("role") == "developer" else message)
        return [*rebuilt_header, *body]
    # A lone ``system`` header needs no folding: without a ``developer`` entry
    # there is nothing to merge, so return it untouched to avoid reordering
    # interleaved text/media blocks.
    if header_count == 1 and header_messages[0].get("role") == "system":
        return [header_messages[0], *body]
    merged_content: list[Any] = []
    text_run: list[str] = []

    def flush_text_run() -> None:
        # Join a whole run of adjacent text fragments once, so folding is linear
        # instead of copying the accumulated prefix on every fragment (quadratic
        # for long headers, and repeated whenever continuation reprojects the
        # history).
        if text_run:
            merged_content.append({"type": "text", "text": "\n\n".join(text_run)})
            text_run.clear()

    for header in header_messages:
        for block in _leading_system_blocks(header):
            # Keep every block in its original position so media stays next to
            # the label that describes it; adjacent text across header messages
            # is joined only when the run ends (at EOF or the next media block).
            if _is_text_block(block):
                text_run.append(block["text"])
            else:
                flush_text_run()
                merged_content.append(block)
    flush_text_run()
    if not merged_content:
        # A header exists but carries no text or blocks (e.g. an empty developer
        # message). Retain a single empty ``system`` so the message count and
        # role stay stable instead of dropping the header entirely.
        leading: dict[str, Any] = {"role": "system", "content": ""}
    elif all(_is_text_block(block) for block in merged_content):
        # Text-only headers keep the compact string form (matching prior
        # behavior); adjacency across header messages is already joined.
        leading = {"role": "system", "content": "\n\n".join(block["text"] for block in merged_content)}
    else:
        leading = {"role": "system", "content": merged_content}
    return [leading, *body]


def _normalize_url_value(value: Any, *, field: str) -> str:
    """Normalize a URL field to a non-empty string."""
    if isinstance(value, dict):
        if "url" not in value:
            raise ValueError(f"{field} must contain a url field")
        value = value["url"]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field}.url must be a non-empty string")
    return value


def _normalize_messages_for_qwen_vision_info(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI URL fields only on the view passed to Qwen extraction."""
    normalized_messages = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            normalized_messages.append(message)
            continue
        normalized_content = []
        for block in content:
            if isinstance(block, dict) and ("image_url" in block or "video_url" in block):
                block = dict(block)
                if "image_url" in block:
                    block["image_url"] = _normalize_url_value(block["image_url"], field="image_url")
                if "video_url" in block:
                    block["video"] = _normalize_url_value(block.pop("video_url"), field="video_url")
            normalized_content.append(block)
        normalized_messages.append({**message, "content": normalized_content})
    return normalized_messages


def _canonical_tools_hash(tools: list[dict[str, Any]]) -> str:
    """Return a stable hash for a tool schema independent of dict key order."""
    canonical = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def initialize_generation_prompt(processing_class, **apply_chat_template_kwargs) -> list[int]:
    """Initialize the token suffix inserted by ``add_generation_prompt=True``."""
    without_generation_prompt = normalize_token_ids(
        _apply_chat_template(
            processing_class,
            [{"role": "user", "content": ""}],
            add_generation_prompt=False,
            **apply_chat_template_kwargs,
        )
    )
    with_generation_prompt = normalize_token_ids(
        _apply_chat_template(
            processing_class,
            [{"role": "user", "content": ""}],
            add_generation_prompt=True,
            **apply_chat_template_kwargs,
        )
    )
    if with_generation_prompt[: len(without_generation_prompt)] != without_generation_prompt:
        raise ValueError("Generation prompt is not a stable token suffix")
    return with_generation_prompt[len(without_generation_prompt) :]


def _normalize_messages_for_continuous_tokens(
    messages: list[dict[str, Any]], *, force_system_anchor: bool = False
) -> list[dict[str, Any]]:
    """Keep a leading system message before the Qwen synthetic user anchor.

    ``verl`` can add a dummy user when a chat template requires one.  That
    fallback must come after an existing system message (Qwen3.5 rejects a
    system message that follows a user message).  Return copies so the session
    history owned by the framework is never mutated.
    """

    # TODO: Remove this workaround once our pinned verl revision includes the upstream fix
    # and Qwen3.5 system-only initialization and continuation are verified to preserve
    # system ordering and the immutable Continuous Token prefix without this wrapper.
    normalized = []
    for message in messages:
        copied = dict(message)
        if isinstance(message.get("tool_calls"), list):
            copied["tool_calls"] = list(message["tool_calls"])
        normalized.append(copied)
    if not force_system_anchor and any(message.get("role") == "user" for message in normalized):
        return normalized
    first_non_system = next(
        (index for index, message in enumerate(normalized) if message.get("role") != "system"),
        len(normalized),
    )
    if first_non_system == 0:
        return normalized
    return [
        *normalized[:first_non_system],
        {"role": "user", "content": [{"type": "text", "text": ""}]},
        *normalized[first_non_system:],
    ]


class MessageCodec:
    """Model-scoped request codec used by gateway sessions.

    ``_GatewayActor`` owns one codec per actor and injects it into
    ``GatewaySession`` instances. The codec renders chat templates, handles
    multimodal processor inputs, and decodes backend token outputs without
    reading session state.
    """

    # Default to preserving ``developer`` roles; ``__init__`` overrides this with
    # a template probe. A class-level default keeps partially constructed codecs
    # (e.g. tests using ``MessageCodec.__new__``) working, and only downgrades
    # when the probe explicitly reports the template rejects ``developer``.
    _supports_developer: bool = True

    def __init__(
        self,
        tokenizer,
        *,
        processor=None,
        vision_info_extractor=None,
        vision_info_extractor_kwargs: dict[str, Any] | None = None,
        tool_parser_name: str | None = None,
        rollout_backend: str | None = None,
        enable_tool_parser_cache: bool = True,
        hf_model_type: str | None = None,
        apply_chat_template_kwargs: dict[str, Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
    ):
        self._tokenizer = tokenizer
        self._apply_chat_template_kwargs = dict(apply_chat_template_kwargs or {})
        normalized_model_type = (hf_model_type or "").strip().lower()
        reasoning_effort = self._apply_chat_template_kwargs.get("reasoning_effort")
        deepseek_v4_thinking = (
            normalized_model_type == "deepseek_v4"
            and bool(
                self._apply_chat_template_kwargs.get("enable_thinking")
                or self._apply_chat_template_kwargs.get("thinking")
            )
            and reasoning_effort != "none"
        )
        self._mm_processor_kwargs = dict(mm_processor_kwargs or {})
        ct_hf_model_type = hf_model_type
        if normalized_model_type in {"qwen4_exp", "qwen4_exp_text"}:
            from verl.utils.tokenizer.continuous_token_wiring import _MODEL_TYPE_TO_FAMILY

            if normalized_model_type not in _MODEL_TYPE_TO_FAMILY:
                ct_hf_model_type = "qwen3_5"
        self._continuous_token_builder = create_continuous_token_builder(
            tokenizer,
            hf_model_type=ct_hf_model_type,
            chat_template_kwargs=self._apply_chat_template_kwargs,
            mm_processor_kwargs=self._mm_processor_kwargs,
            processor=processor,
        )
        self._processor = processor
        self._vision_info_extractor = vision_info_extractor or self._default_vision_info_extractor
        self._vision_info_extractor_kwargs = dict(vision_info_extractor_kwargs or {})
        processing_class = processor if processor is not None else tokenizer
        template_available = not (hasattr(processing_class, "chat_template") and processing_class.chat_template is None)
        # Model-specific encoders render roles without asking the Jinja template
        # (DeepSeek-V4 uses ``encode_messages`` and handles ``developer`` itself),
        # so their ``developer`` messages must be left untouched instead of being
        # downgraded by a Jinja probe that does not describe how they render.
        uses_native_role_encoder = normalized_model_type in _NATIVE_ROLE_ENCODER_MODEL_TYPES
        self._supports_developer = (
            True if (uses_native_role_encoder or not template_available) else _supports_developer_role(processing_class)
        )
        if normalized_model_type == "deepseek_v4":
            generation_prompt = "<｜Assistant｜>" + ("<think>" if deepseek_v4_thinking else "</think>")
            self._generation_prompt = normalize_token_ids(tokenizer.encode(generation_prompt, add_special_tokens=False))
            self._turn_separator = []
        elif hasattr(processing_class, "chat_template") and processing_class.chat_template is None:
            self._generation_prompt = []
            self._turn_separator = []
        else:
            self._generation_prompt = initialize_generation_prompt(
                processing_class,
                **self._apply_chat_template_kwargs,
            )
            self._turn_separator = initialize_turn_separator(
                processing_class,
                **self._apply_chat_template_kwargs,
            )
        self._tool_parser_name = tool_parser_name
        self._rollout_backend = rollout_backend
        self._enable_tool_parser_cache = enable_tool_parser_cache
        # Backend parser construction performs expensive setup, so reuse parsers
        # within this actor-scoped codec. SGLang/vLLM bind tool schemas at
        # construction, while verl receives schemas per extraction call; this is
        # why their cache keys differ. Keep the cache codec-scoped because parser
        # instances may retain mutable request state and dynamic schemas can grow
        # the mapping over the codec lifetime. Callers can disable this
        # optimization for parser implementations that require request-scoped
        # instances.
        self._tool_parser_cache: dict[tuple[str, ...], Any] = {}

    @property
    def mm_processor_kwargs(self) -> dict[str, Any]:
        """Return processor kwargs shared by CT rendering and inference."""
        return dict(self._mm_processor_kwargs)

    @property
    def generation_prompt(self) -> list[int]:
        """Return the configured chat template's generation-prompt token suffix."""
        return list(self._generation_prompt)

    @property
    def turn_separator(self) -> list[int]:
        """Return the configured chat template's inter-turn separator tokens."""
        return list(self._turn_separator)

    async def _default_vision_info_extractor(
        self,
        messages: list[dict[str, Any]],
        *,
        image_patch_size: int,
        **_extra: Any,
    ) -> tuple[list[Any] | None, list[Any] | None]:
        """Resolve Qwen media using a temporary URL-normalized message view."""
        # Keep image dependencies out of text-only requests.
        from qwen_vl_utils import process_vision_info

        return process_vision_info(
            _normalize_messages_for_qwen_vision_info(messages),
            image_patch_size=image_patch_size,
            return_video_metadata=True,
        )

    async def extract_multi_modal_data(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[Any] | None, list[Any] | None]:
        """Return (images, videos) in message/block order, one object per block.

        Custom extractors accept image_patch_size; explicit kwargs override the
        processor value. Videos may include metadata as (video, metadata) tuples.
        """
        has_media = any(
            isinstance(block, dict) and block.get("type") in {"image", "image_url", "video", "video_url"}
            for message in messages
            if isinstance(message.get("content"), list)
            for block in message["content"]
        )
        if not has_media:
            return None, None
        if not self._continuous_token_builder.supports_multimodal():
            raise UnsupportedMediaError("image or video content requires a multimodal processor")

        extractor_kwargs = dict(self._vision_info_extractor_kwargs)
        if "image_patch_size" not in extractor_kwargs:
            extractor_kwargs["image_patch_size"] = self._processor.image_processor.patch_size
        return await self._vision_info_extractor(messages, **extractor_kwargs)

    def build_initial_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        image_data: list[Any] | None = None,
        video_data: list[Any] | None = None,
    ) -> list[int]:
        """Build the initial runtime token stream."""
        return self._continuous_token_builder.build_initial_tokens(
            _normalize_messages_for_continuous_tokens(self.model_messages_for(messages)),
            tools=tools,
            images=image_data,
            videos=video_data,
        )

    def model_messages_for(
        self,
        messages: list[dict[str, Any]],
        *,
        fold_header: bool = True,
    ) -> list[dict[str, Any]]:
        """Return the template view used to render ``messages``.

        Session history keeps semantic roles. When the active Jinja template
        rejects the Responses ``developer`` role, this folds the leading
        ``system`` / ``developer`` block into a single ``system`` and renames any
        later ``developer`` message to ``system`` in place. Templates that
        understand ``developer`` (and model-specific encoders without a Jinja
        template) keep their roles.

        ``fold_header=False`` keeps the leading block unfolded and only renames
        roles; continuous-token merge uses it for the appended slice so the
        projection aligns with the already-stored prefix.
        """
        if self._supports_developer:
            return messages
        return _merge_system_messages(messages, fold_header=fold_header)

    def align_response_metadata(
        self,
        merge_result: MergeResult,
        response_mask: list[int],
        response_logprobs: list[float] | None = None,
        *,
        assistant_logprobs: list[float] | None = None,
    ) -> tuple[list[int], list[float] | None]:
        """Align response masks and logprobs for an already-computed ``MergeResult``."""
        if assistant_logprobs is None and merge_result.kind != "assistant":
            return self._continuous_token_builder.align_response_metadata(
                merge_result,
                response_mask,
                response_logprobs,
            )
        return self._continuous_token_builder.align_response_metadata(
            merge_result,
            response_mask,
            response_logprobs,
            assistant_logprobs=assistant_logprobs,
        )

    def merge_assistant_tokens(
        self,
        runtime_token_ids: list[int],
        assistant_token_ids: list[int],
        response_mask: list[int] | None = None,
        response_logprobs: list[float] | None = None,
        *,
        assistant_logprobs: list[float] | None = None,
    ) -> tuple[list[int], list[int], list[float] | None] | MergeResult:
        """Merge model-generated tokens and align response metadata."""
        merge_result = self._continuous_token_builder.merge_assistant_tokens(
            runtime_token_ids,
            assistant_token_ids,
        )
        if response_mask is None:
            return merge_result
        response_mask, response_logprobs = self.align_response_metadata(
            merge_result,
            response_mask,
            response_logprobs,
            assistant_logprobs=assistant_logprobs,
        )
        return merge_result.token_ids, response_mask, response_logprobs

    def validate_incremental_media(self, messages: list[dict[str, Any]]) -> None:
        """Reject appended media unsupported by the Gateway or selected builder."""
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                media_type = block.get("type")
                if media_type in {"video", "video_url", "audio", "audio_url", "input_audio", "output_audio"}:
                    raise UnsupportedMediaError(
                        "Gateway Continuous Token does not support incremental video or audio data"
                    )
                if media_type in {"image", "image_url"} and not isinstance(
                    self._continuous_token_builder, VLContinuousTokenMixin
                ):
                    raise UnsupportedMediaError(
                        "Gateway incremental image inputs require a VL Continuous Token builder"
                    )

    def merge_context_tokens(
        self,
        previous_messages: list[dict[str, Any]],
        updated_messages: list[dict[str, Any]],
        runtime_token_ids: list[int],
        response_mask: list[int] | None = None,
        response_logprobs: list[float] | None = None,
        *,
        tools: list[dict[str, Any]] | None = None,
        image_data: list[Any] | None = None,
        video_data: list[Any] | None = None,
    ) -> tuple[list[int], list[int], list[float] | None] | MergeResult:
        """Merge prepared context and align response metadata.

        image_data covers all updated_messages, including history, in block order.
        Image-bearing VL contexts treat None as [] to disable raw-reference fallback.
        The session validates appended media first; non-empty video_data is unsupported.
        """
        if video_data:
            raise UnsupportedMediaError(
                "Continuous Token context merging does not currently support incremental video data"
            )
        # Project history with the full header fold so the leading ``system``
        # matches the already-stored immutable prefix, but project the appended
        # slice without folding: an appended ``developer`` / ``system`` becomes
        # an in-place ``system`` at its own position instead of trying to rewrite
        # the frozen leading system, which keeps the merge append-only.
        appended_messages = updated_messages[len(previous_messages) :]
        previous_messages = self.model_messages_for(previous_messages)
        # Fold the appended header only when nothing precedes it (the appended
        # slice starts the conversation); otherwise the header already lives in
        # the stored prefix and the slice must be projected in place.
        appended_view = self.model_messages_for(appended_messages, fold_header=not previous_messages)
        updated_messages = previous_messages + appended_view
        force_system_anchor = any(message.get("role") == "system" for message in previous_messages) and not any(
            message.get("role") == "user" for message in previous_messages
        )
        previous_messages = _normalize_messages_for_continuous_tokens(
            previous_messages, force_system_anchor=force_system_anchor
        )
        updated_messages = _normalize_messages_for_continuous_tokens(
            updated_messages, force_system_anchor=force_system_anchor
        )
        builder = self._continuous_token_builder
        has_images = bool(image_data) or any(
            isinstance(block, dict) and block.get("type") in {"image", "image_url"}
            for message in updated_messages
            if isinstance(message.get("content"), list)
            for block in message["content"]
        )
        if isinstance(builder, VLContinuousTokenMixin) and has_images:
            merge_result = builder.merge_context_tokens(
                previous_messages,
                updated_messages,
                runtime_token_ids,
                tools=tools,
                images=image_data if image_data is not None else [],
            )
        else:
            # Keep text-only contexts compatible with the legacy CT API.
            merge_result = builder.merge_context_tokens(
                previous_messages,
                updated_messages,
                runtime_token_ids,
                tools=tools,
            )
        if response_mask is None:
            return merge_result
        response_mask, response_logprobs = self.align_response_metadata(
            merge_result,
            response_mask,
            response_logprobs,
        )
        return merge_result.token_ids, response_mask, response_logprobs

    def _process_tool_calls_sglang(
        self,
        text: str,
        tools: list[dict[str, Any]],
        parser_name: str,
    ) -> tuple[str, list[Any]]:
        cache_key = ("sglang", parser_name, _canonical_tools_hash(tools))
        parser = self._tool_parser_cache.get(cache_key) if self._enable_tool_parser_cache else None
        if parser is None:
            from sglang.srt.entrypoints.openai.protocol import Function as SglFunction
            from sglang.srt.entrypoints.openai.protocol import Tool as SglTool
            from sglang.srt.function_call.function_call_parser import FunctionCallParser

            sglang_tools = [SglTool(type=tool["type"], function=SglFunction(**tool["function"])) for tool in tools]
            parser = FunctionCallParser(sglang_tools, parser_name)
            if self._enable_tool_parser_cache:
                self._tool_parser_cache[cache_key] = parser

        if not parser.has_tool_call(text):
            return text, []
        content, calls = parser.parse_non_stream(text)
        return content, [SimpleNamespace(name=call.name, arguments=call.parameters) for call in calls]

    def _process_tool_calls_vllm(
        self,
        text: str,
        tools: list[dict[str, Any]],
        parser_name: str,
    ) -> tuple[str, list[Any]]:
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam

        cache_key = ("vllm", parser_name, _canonical_tools_hash(tools))
        parser = self._tool_parser_cache.get(cache_key) if self._enable_tool_parser_cache else None
        vllm_tools = [ChatCompletionToolsParam(**tool) if isinstance(tool, dict) else tool for tool in tools]
        if parser is None:
            from vllm.tool_parsers import ToolParserManager

            parser_cls = ToolParserManager.get_tool_parser(parser_name)
            parser_parameters = inspect.signature(parser_cls).parameters
            if "tools" in parser_parameters:
                parser = parser_cls(self._tokenizer, tools=vllm_tools)
            else:
                parser = parser_cls(self._tokenizer)
            if self._enable_tool_parser_cache:
                self._tool_parser_cache[cache_key] = parser

        request = SimpleNamespace(tools=vllm_tools, tool_choice="auto", skip_special_tokens=True)

        # Complete responses do not need streaming argument deltas. Repeated partial
        # conversions can become quadratic for long tool arguments; disabling them
        # preserves final conversion. Detect engine capabilities rather than parser
        # names so aliases and other compatible parsers benefit, while older parsers
        # keep the standard path. Restore the flag below for cached parser reuse.
        engine = getattr(parser, "_parser_engine", None)
        should_disable_deltas = (
            engine is not None
            and hasattr(engine, "_arg_converter")
            and getattr(engine, "_arg_converter", None) is not None
            and hasattr(engine, "_stream_arg_deltas")
        )

        if should_disable_deltas:
            saved_stream_arg_deltas = engine._stream_arg_deltas
            engine._stream_arg_deltas = False
            try:
                parsed = parser.extract_tool_calls(text, request)
            finally:
                engine._stream_arg_deltas = saved_stream_arg_deltas
        else:
            parsed = parser.extract_tool_calls(text, request)
        if not parsed.tools_called:
            return text, []
        return parsed.content or "", [tool_call.function for tool_call in parsed.tool_calls]

    async def _process_tool_calls_verl(
        self,
        response_ids: list[int],
        tools: list[dict[str, Any]],
        parser_name: str,
    ) -> tuple[str, list[Any]]:
        """Parse tool calls with verl's built-in tool-parser registry."""
        from verl.experimental.agent_loop.tool_parser import ToolParser
        from verl.tools.schemas import OpenAIFunctionToolSchema

        cache_key = ("verl", parser_name)
        parser = self._tool_parser_cache.get(cache_key) if self._enable_tool_parser_cache else None
        if parser is None:
            parser = ToolParser.get_tool_parser(parser_name, self._tokenizer)
            if self._enable_tool_parser_cache:
                self._tool_parser_cache[cache_key] = parser

        tool_schemas = [OpenAIFunctionToolSchema.model_validate(tool) for tool in tools]
        content, calls = await parser.extract_tool_calls(response_ids, tool_schemas)
        return content, [SimpleNamespace(name=call.name, arguments=call.arguments) for call in calls]

    async def _extract_tool_calls(
        self,
        response_ids: list[int],
        tools: list[dict[str, Any]],
        parser_name: str,
    ) -> tuple[str, list[Any]]:
        text = self._tokenizer.decode(response_ids, skip_special_tokens=False)
        parser_backend = self._rollout_backend if self._rollout_backend in {"sglang", "vllm"} else "verl"

        try:
            if parser_backend == "sglang":
                sglang_name = _SGLANG_TOOL_PARSER_ALIASES.get(parser_name, parser_name)
                return self._process_tool_calls_sglang(text, tools, sglang_name)
            if parser_backend == "vllm":
                vllm_name = _VLLM_TOOL_PARSER_ALIASES.get(parser_name, parser_name)
                return self._process_tool_calls_vllm(text, tools, vllm_name)
            return await self._process_tool_calls_verl(response_ids, tools, parser_name)
        except Exception as exc:
            raise RuntimeError(f"{parser_backend} tool parser {parser_name!r} failed") from exc

    async def decode_response(
        self,
        response_ids: list[int],
        *,
        tools: list[dict[str, Any]] | None = None,
        stop_reason: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Decode model output tokens into an assistant message and finish reason."""
        if self._tool_parser_name and tools:
            content, function_calls = await self._extract_tool_calls(
                response_ids,
                tools,
                self._tool_parser_name,
            )
            if function_calls:
                tool_calls = [
                    {
                        "id": f"call_{uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": fc.name,
                            "arguments": normalize_tool_arguments(fc.arguments),
                        },
                    }
                    for fc in function_calls
                ]
                message = {
                    "role": "assistant",
                    "content": content or "",
                    "tool_calls": tool_calls,
                }
                return message, "tool_calls"
        response_text = self._tokenizer.decode(response_ids, skip_special_tokens=True)
        finish_reason = _FINISH_REASON_MAP.get(stop_reason, stop_reason) if stop_reason else "stop"
        return {"role": "assistant", "content": response_text}, finish_reason

    def canonicalize_message_for_prefix_comparison(self, message: dict[str, Any]) -> dict[str, Any]:
        """Canonicalize one message before session prefix comparison."""
        normalized = dict(message)
        normalized.pop("tool_call_id", None)
        tool_calls = normalized.get("tool_calls")
        if not isinstance(tool_calls, list):
            return normalized

        normalized_tool_calls: list[dict[str, Any]] = []
        for tool_call in tool_calls:
            normalized_tool_call = dict(tool_call)
            normalized_tool_call.pop("id", None)
            normalized_tool_calls.append(normalized_tool_call)
        normalized["tool_calls"] = normalized_tool_calls
        return normalized
