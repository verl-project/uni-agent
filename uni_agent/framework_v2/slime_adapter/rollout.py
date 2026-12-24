"""slime custom generate callback for fully-async rollout (and eval)."""

from __future__ import annotations

import asyncio
import threading
from argparse import Namespace
from functools import partial
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.manager import GatewayManager

from ..executor import EpisodeExecutor
from .adapter import SlimeRolloutAdapter
from .client import SlimeSGLangClient

if TYPE_CHECKING:
    from slime.utils.types import Sample

_INIT_LOCK = threading.Lock()
_LOOP_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()
_FULLY_ASYNC_ROLLOUT_PATH = "slime.rollout.fully_async_rollout.generate_rollout_fully_async"


def _resolve_image_token_id(processor: Any, tokenizer: Any = None) -> int | None:
    """Resolve the image placeholder token id from a Hugging Face processor."""
    if processor is None:
        return None
    token_id = getattr(processor, "image_token_id", None)
    if token_id is not None:
        return int(token_id)
    token = getattr(processor, "image_token", None)
    tok = getattr(processor, "tokenizer", None) or tokenizer
    if isinstance(token, str) and tok is not None:
        converted = tok.convert_tokens_to_ids(token)
        unk_token_id = getattr(tok, "unk_token_id", None)
        if converted is not None and (unk_token_id is None or int(converted) != unk_token_id):
            return int(converted)
    return None


def build_adapter(args: Namespace, *, tokenizer, processor=None) -> SlimeRolloutAdapter:
    """Bind slime's model and router to a shared executor before scheduling samples."""
    if getattr(args, "group_rm", False):
        raise NotImplementedError("slime adapter does not support group_rm")
    if getattr(args, "reward_key", None) or getattr(args, "eval_reward_key", None):
        raise NotImplementedError("slime adapter emits scalar rewards only")
    if getattr(args, "mask_offpolicy_in_partial_rollout", False):
        raise NotImplementedError("slime adapter does not support --mask-offpolicy-in-partial-rollout")
    if (
        getattr(args, "num_rollout", None) != 0
        and getattr(args, "rollout_function_path", None) != _FULLY_ASYNC_ROLLOUT_PATH
    ):
        raise NotImplementedError(
            f"slime adapter only supports --rollout-function-path {_FULLY_ASYNC_ROLLOUT_PATH} for training, "
            f"got {getattr(args, 'rollout_function_path', None)!r}"
        )

    use_score_centering = bool(getattr(args, "use_score_centering", False))
    score_centering_top_k = int(args.score_centering_top_k) if use_score_centering else 0

    use_r3 = bool(getattr(args, "use_rollout_routing_replay", False))
    routed_experts_shape = None
    if use_r3:
        num_layers = getattr(args, "num_layers", None)
        moe_router_topk = getattr(args, "moe_router_topk", None)
        if num_layers is None or moe_router_topk is None:
            raise ValueError("use_rollout_routing_replay requires num_layers and moe_router_topk on args")
        routed_experts_shape = (int(num_layers), int(moe_router_topk))

    settings = getattr(args, "agent_framework", None) or {}
    if settings.get("max_concurrent_sessions") is not None:
        raise ValueError(
            "agent_framework.max_concurrent_sessions is not supported by slime_adapter; "
            "configure Slime's native --sglang-server-concurrency instead"
        )
    host = args.sglang_router_ip
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    image_token_id = _resolve_image_token_id(processor, tokenizer)

    client = SlimeSGLangClient(
        router_url=f"http://{host}:{args.sglang_router_port}",
        consistent_hashing=getattr(args, "router_policy", None) == "consistent_hashing",
        partial_rollout=bool(getattr(args, "partial_rollout", False)),
        routed_experts_shape=routed_experts_shape,
        image_token_id=image_token_id,
    )

    model_type = settings.get("hf_model_type")
    if model_type is None:
        from transformers import PretrainedConfig

        model_type = PretrainedConfig.get_config_dict(args.hf_checkpoint)[0].get("model_type")

    prompt_length = args.rollout_max_prompt_len
    response_length = args.rollout_max_response_len
    if args.rollout_max_context_len is not None:
        prompt_length = prompt_length or args.rollout_max_context_len - 1
        response_length = args.rollout_max_context_len - prompt_length

    allowed_sampling_keys = settings.get("allowed_request_sampling_param_keys")
    if allowed_sampling_keys is not None:
        if not isinstance(allowed_sampling_keys, list | tuple | set | frozenset) or any(
            not isinstance(key, str) for key in allowed_sampling_keys
        ):
            raise ValueError("allowed_request_sampling_param_keys must be a list of strings or null")
        allowed_sampling_keys = set(allowed_sampling_keys)

    config = GatewayActorConfig(
        tokenizer=tokenizer,
        processor=processor,
        hf_model_type=model_type,
        rollout_backend="sglang",
        tool_parser_name=settings.get("tool_parser_name"),
        enable_tool_parser_cache=settings.get("enable_tool_parser_cache", True),
        apply_chat_template_kwargs=args.apply_chat_template_kwargs,
        mm_processor_kwargs=settings.get("mm_processor_kwargs"),
        prompt_length=prompt_length,
        response_length=response_length,
        enable_last_assistant_rollback=settings.get("enable_last_assistant_rollback", True),
        allowed_request_sampling_param_keys=allowed_sampling_keys,
        coalesce_reserved_exact_requests=settings.get("coalesce_reserved_exact_requests", True),
        use_tree_trajectory_manager=settings.get("use_tree_trajectory_manager", False),
    )
    gateway = GatewayManager(
        llm_client=client,
        gateway_count=settings.get("gateway_count", 1),
        gateway_actor_config=config,
    )
    return SlimeRolloutAdapter(
        episode_runner=EpisodeExecutor.from_config(config=settings, gateway_manager=gateway),
        decode=partial(tokenizer.decode, skip_special_tokens=args.rollout_skip_special_tokens),
        processor=processor,
        score_centering_top_k=score_centering_top_k,
        use_rollout_routing_replay=use_r3,
    )


def _ensure_adapter(state: Any) -> SlimeRolloutAdapter:
    adapter = getattr(state, "uni_agent_adapter", None)
    if adapter is not None:
        return adapter
    with _INIT_LOCK:
        adapter = getattr(state, "uni_agent_adapter", None)
        if adapter is None:
            adapter = build_adapter(state.args, tokenizer=state.tokenizer, processor=state.processor)
            state.uni_agent_adapter = adapter
    return adapter


async def generate(
    args: Namespace, sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False
) -> list[Sample]:
    """Run one episode for an expanded slime sample (fully_async_rollout training or eval)."""
    if not evaluation and getattr(args, "rollout_function_path", None) != _FULLY_ASYNC_ROLLOUT_PATH:
        raise NotImplementedError(
            f"slime adapter only supports --rollout-function-path {_FULLY_ASYNC_ROLLOUT_PATH} for training, "
            f"got {getattr(args, 'rollout_function_path', None)!r}"
        )
    from slime.rollout.sglang_rollout import GenerateState

    state = GenerateState(args)
    adapter = getattr(state, "uni_agent_adapter", None)
    if adapter is None:
        loop = asyncio.get_running_loop()
        lock = _LOOP_LOCKS.setdefault(loop, asyncio.Lock())
        async with lock:
            adapter = getattr(state, "uni_agent_adapter", None)
            if adapter is None:
                adapter = await asyncio.to_thread(_ensure_adapter, state)
    return await adapter.generate(sample, sampling_params, evaluation=evaluation)
