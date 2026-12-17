"""Token-level SGLang Router client used inside each Gateway actor."""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field
from functools import cached_property
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class _TokenOutput:
    token_ids: list[int]
    log_probs: list[float]
    stop_reason: str
    routed_experts: np.ndarray | None = None
    extra_fields: dict[str, Any] = field(default_factory=dict)


def _encode_image(image: Any) -> Any:
    if isinstance(image, (str, dict)):
        return image
    from slime.utils.processing_utils import encode_image_for_rollout_engine

    return encode_image_for_rollout_engine(image)


def _collapse_token_runs(token_ids: list[int], token_id: int) -> list[int]:
    collapsed: list[int] = []
    for tid in token_ids:
        if tid == token_id and collapsed and collapsed[-1] == token_id:
            continue
        collapsed.append(tid)
    return collapsed


def _normalize_community_topk(meta: dict[str, Any], *, count: int, k: int) -> None:
    """Adapt community SGLang JSON ``output_top_logprobs`` for slime's ``extract_sampler_topk``."""
    if "score_centering_topk" in meta or ("output_topk_token_ids" in meta and "output_topk_log_probs" in meta):
        return
    rows = meta.get("output_top_logprobs")
    if rows is None or len(rows) != count:
        return
    ids = np.array([[entry[1] for entry in row[:k]] for row in rows], dtype=np.int32)
    logps = np.array([[float(entry[0]) for entry in row[:k]] for row in rows], dtype=np.float32)
    meta["score_centering_topk"] = (ids, logps)


@dataclass
class SlimeSGLangClient:
    router_url: str
    consistent_hashing: bool = False
    partial_rollout: bool = False
    routed_experts_shape: tuple[int, int] | None = None
    image_token_id: int | None = None
    max_http_retries: int = 10

    @cached_property
    def _http(self) -> httpx.AsyncClient:
        # Ray serializes the client before the actor starts; open the pool on the actor's loop.
        return httpx.AsyncClient(
            limits=httpx.Limits(max_connections=None),
            timeout=httpx.Timeout(None, connect=30.0),
            trust_env=False,
        )

    async def _post_generate(self, payload: dict[str, Any], headers: dict[str, str] | None) -> dict[str, Any]:
        from slime.agent.adapters.common import _abort_sglang_request

        router_url = self.router_url.rstrip("/")
        generate_url = f"{router_url}/generate"
        for attempt in range(1, self.max_http_retries + 1):
            rid = uuid4().hex
            try:
                response = await self._http.post(generate_url, json={**payload, "rid": rid}, headers=headers)
                response.raise_for_status()
                return response.json()
            except asyncio.CancelledError:
                try:
                    await asyncio.shield(_abort_sglang_request(router_url, rid, logger))
                except BaseException:
                    pass
                raise
            except httpx.HTTPError as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    body = exc.response.text
                    if 400 <= status < 500 and status not in (408, 429):
                        logger.warning("SGLang upstream %d (rid=%s): %.400s", status, rid, body)
                        raise RuntimeError(f"SGLang upstream {status}: {body[:400]}") from exc
                try:
                    await asyncio.shield(_abort_sglang_request(router_url, rid, logger))
                except BaseException:
                    pass
                if attempt >= self.max_http_retries:
                    raise
                logger.warning("SGLang POST failed (%d/%d, rid=%s): %r", attempt, self.max_http_retries, rid, exc)
                await asyncio.sleep(1.0)
        raise RuntimeError("SGLang POST retry loop exited unexpectedly")

    async def generate(
        self, *, request_id, prompt_ids, sampling_params, image_data=None, video_data=None, **_
    ) -> _TokenOutput:
        if video_data:
            raise NotImplementedError("slime SGLang HTTP client does not support video_data")

        from slime.utils.types import Sample

        encoded_images = (
            await asyncio.to_thread(lambda: [_encode_image(img) for img in image_data])
            if image_data
            else None
        )

        params = dict(sampling_params)
        params.pop("logprobs", None)
        requested_topk = int(params.pop("topk_log_probs", 0) or 0)
        if "max_tokens" in params:
            params["max_new_tokens"] = params.pop("max_tokens")
        max_new_tokens = int(params["max_new_tokens"]) if params.get("max_new_tokens") is not None else None
        headers = {"X-SMG-Routing-Key": request_id} if self.consistent_hashing else None

        num_layers, moe_router_topk = self.routed_experts_shape or (None, None)
        decode_args = SimpleNamespace(
            use_score_centering=requested_topk > 0,
            score_centering_top_k=requested_topk,
            num_layers=num_layers,
            moe_router_topk=moe_router_topk,
        )
        request_options: dict[str, Any] = {}
        if requested_topk > 0:
            request_options["top_logprobs_num"] = requested_topk
        if self.routed_experts_shape is not None:
            request_options["return_routed_experts"] = True

        captured = Sample(tokens=list(prompt_ids))
        wire_prompt_ids = (
            _collapse_token_runs(captured.tokens, self.image_token_id)
            if encoded_images and self.image_token_id is not None
            else list(prompt_ids)
        )
        stop_reason = "length"

        while max_new_tokens is None or captured.response_length < max_new_tokens:
            cur_params = dict(params)
            if max_new_tokens is not None:
                cur_params["max_new_tokens"] = max_new_tokens - captured.response_length

            payload: dict[str, Any] = {
                "input_ids": wire_prompt_ids + captured.tokens[len(prompt_ids) :],
                "sampling_params": cur_params,
                "return_logprob": True,
                **request_options,
            }
            if encoded_images:
                payload["image_data"] = encoded_images
            if self.routed_experts_shape is not None and captured.response_length:
                start = captured.get_rollout_routed_experts_length()
                if start != len(captured.tokens) - 1:
                    raise ValueError(f"R3 continuation expected {len(captured.tokens) - 1} routing rows, got {start}")
                payload["routed_experts_start_len"] = start

            data = await self._post_generate(payload, headers)
            meta = data.get("meta_info") or {}
            if "output_token_logprobs" not in meta:
                raise ValueError("SGLang must return output_token_logprobs for token-exact training")
            records = meta.get("output_token_logprobs") or []
            chunk_ids = [record[1] for record in records]
            chunk_logps = [float(record[0]) for record in records]
            for count_key in ("completion_tokens", "output_token_logprobs_length"):
                if count_key in meta and int(meta[count_key]) != len(chunk_ids):
                    raise ValueError(f"SGLang {count_key} does not match the captured output token count")
            if data.get("output_ids") is not None and data["output_ids"] != chunk_ids:
                raise ValueError("SGLang output_ids do not match the token IDs paired with logprobs")
            if any(not isinstance(token, int) or token < 0 for token in chunk_ids) or not all(
                math.isfinite(lp) for lp in chunk_logps
            ):
                raise ValueError("SGLang returned invalid output token IDs or non-finite logprobs")
            if max_new_tokens is not None and len(chunk_ids) > cur_params["max_new_tokens"]:
                raise ValueError("SGLang output exceeds the remaining turn budget")
            if "routed_experts_start_len" in payload:
                start = payload["routed_experts_start_len"]
                if meta.setdefault("routed_experts_start_len", start) != start:
                    raise ValueError("SGLang routed_experts_start_len differs from continuation request")

            stop_reason = (meta.get("finish_reason") or {}).get("type", "stop") or "stop"
            if chunk_ids:
                if self.routed_experts_shape is not None and meta.get("routed_experts") is None:
                    raise RuntimeError("SGLang omitted routed_experts when return_routed_experts was requested")
                if requested_topk > 0:
                    _normalize_community_topk(meta, count=len(chunk_ids), k=requested_topk)
                captured.append_response_tokens(decode_args, tokens=chunk_ids, log_probs=chunk_logps, meta_info=meta)

            if stop_reason in ("stop", "length"):
                break
            if stop_reason == "abort" and self.partial_rollout:
                if max_new_tokens is not None and captured.response_length >= max_new_tokens:
                    stop_reason = "length"
                    break
                logger.info("sid=%s continuing interrupted turn after %d tokens", request_id, captured.response_length)
                if not chunk_ids:
                    await asyncio.sleep(0.1)
                continue
            raise RuntimeError(f"SGLang generation failed: {meta.get('finish_reason')}")

        routed_experts = None
        if captured.rollout_routed_experts is not None:
            routed_experts = captured.materialize_rollout_routed_experts(replace=True).numpy()

        extra_fields: dict[str, Any] = {}
        if requested_topk > 0:
            if captured.rollout_topk_token_ids is not None:
                extra_fields["response_topk_ids"] = np.asarray(captured.rollout_topk_token_ids, dtype=np.int32)
                extra_fields["response_topk_log_probs"] = np.asarray(captured.rollout_topk_log_probs, dtype=np.float32)
            else:
                extra_fields["response_topk_ids"] = np.empty((0, requested_topk), dtype=np.int32)
                extra_fields["response_topk_log_probs"] = np.empty((0, requested_topk), dtype=np.float32)
        int_versions = [int(v) for v in captured.weight_versions if str(v).isdigit()]
        if int_versions:
            extra_fields["min_global_steps"] = min(int_versions)
            extra_fields["max_global_steps"] = max(int_versions)

        return _TokenOutput(
            token_ids=captured.tokens[len(prompt_ids) :],
            log_probs=list(captured.rollout_log_probs or []),
            stop_reason=stop_reason,
            routed_experts=routed_experts,
            extra_fields=extra_fields,
        )
