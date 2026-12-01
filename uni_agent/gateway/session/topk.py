"""Sampler top-k head extraction and alignment for score centering."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from verl.utils.tokenizer.continuous_token import MergeResult


def requested_topk_log_probs(sampling_params: Mapping[str, Any]) -> int:
    """Return the positive top-k head width requested by ``sampling_params``, or ``0``."""
    if not sampling_params.get("logprobs", False):
        return 0
    raw = sampling_params.get("topk_log_probs", 0)
    if raw is None or isinstance(raw, bool):
        if isinstance(raw, bool):
            raise ValueError("topk_log_probs must be a non-negative integer, not bool")
        return 0
    topk = int(raw)
    if topk < 0:
        raise ValueError(f"topk_log_probs must be non-negative, got {topk}")
    return topk


def dummy_response_topk(num_rows: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Build uniform placeholder top-k heads for masked non-assistant positions.

    Matches ``verl.trainer.ppo.score_centering.dummy_rollout_topk`` (token IDs
    ``0..k-1`` and uniform ``-log(k)`` log-probabilities).
    """
    if k <= 0:
        raise ValueError(f"top-k width must be positive, got {k}")
    if num_rows < 0:
        raise ValueError(f"num_rows must be non-negative, got {num_rows}")
    ids = np.broadcast_to(np.arange(k, dtype=np.int32), (num_rows, k)).copy()
    log_probs = np.full((num_rows, k), -math.log(k), dtype=np.float32)
    return ids, log_probs


def extract_assistant_topk(
    output: Any,
    *,
    response_token_count: int,
    requested_topk: int,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Extract and validate per-token sampler top-k heads from backend ``TokenOutput``."""
    if requested_topk <= 0:
        return None, None, None

    extra_fields = getattr(output, "extra_fields", None) or {}
    raw_ids = extra_fields.get("response_topk_ids")
    raw_log_probs = extra_fields.get("response_topk_log_probs")
    if raw_ids is None or raw_log_probs is None:
        raise RuntimeError(
            "backend omitted response_topk_ids/response_topk_log_probs when topk_log_probs was requested"
        )

    ids = np.asarray(raw_ids, dtype=np.int32)
    log_probs = np.asarray(raw_log_probs, dtype=np.float32)
    if response_token_count == 0 and ids.size == 0 and log_probs.size == 0:
        ids = ids.reshape(0, requested_topk)
        log_probs = log_probs.reshape(0, requested_topk)
    expected_shape = (response_token_count, requested_topk)
    if ids.shape != expected_shape or log_probs.shape != expected_shape:
        raise RuntimeError(
            "backend response_topk_ids/response_topk_log_probs must have shape "
            f"{expected_shape}: got {ids.shape} and {log_probs.shape}"
        )

    raw_complete = extra_fields.get("response_support_complete")
    support_complete: np.ndarray | None = None
    if raw_complete is not None:
        raw_complete_arr = (
            raw_complete.detach().cpu().numpy() if hasattr(raw_complete, "detach") else np.asarray(raw_complete)
        )
        if response_token_count == 0 and raw_complete_arr.size == 0:
            support_complete = np.empty((0,), dtype=np.bool_)
        else:
            if raw_complete_arr.dtype != np.bool_ or raw_complete_arr.shape != (response_token_count,):
                raise RuntimeError(
                    "backend response_support_complete must be a bool vector of shape "
                    f"({response_token_count},): got dtype={raw_complete_arr.dtype}, shape={raw_complete_arr.shape}"
                )
            support_complete = raw_complete_arr.copy()

    return ids.copy(), log_probs.copy(), support_complete


def slice_response_topk(
    topk_ids: np.ndarray | None,
    topk_log_probs: np.ndarray | None,
    support_complete: np.ndarray | None,
    stop: int,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Return a non-mutating ``[:stop]`` view over aligned response top-k arrays."""
    if topk_ids is None or topk_log_probs is None:
        return None, None, None
    return (
        topk_ids[:stop],
        topk_log_probs[:stop],
        None if support_complete is None else support_complete[:stop],
    )


def align_response_topk(
    merge_result: MergeResult,
    response_mask_before: Sequence[int],
    topk_ids: np.ndarray | None,
    topk_log_probs: np.ndarray | None,
    support_complete: np.ndarray | None,
    *,
    requested_topk: int,
    assistant_topk_ids: np.ndarray | None = None,
    assistant_topk_log_probs: np.ndarray | None = None,
    assistant_support_complete: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Align response-side sampler top-k heads across a Continuous Token merge."""
    if requested_topk <= 0:
        return None, None, None

    surviving_prefix = len(response_mask_before) - merge_result.removed_prefix_token_count
    if surviving_prefix < 0:
        raise ValueError("Continuous Token merge removed more prefix tokens than response_mask contains")

    if topk_ids is None or topk_log_probs is None or topk_ids.shape[1] != requested_topk:
        if surviving_prefix > 0:
            # Earlier surviving response tokens lack compatible top-k heads; drop chain-wide top-k.
            return None, None, None
        base_ids = np.empty((0, requested_topk), dtype=np.int32)
        base_log_probs = np.empty((0, requested_topk), dtype=np.float32)
        base_complete: np.ndarray | None = (
            np.empty((0,), dtype=np.bool_) if assistant_support_complete is not None else None
        )
    else:
        base_ids = topk_ids[:surviving_prefix]
        base_log_probs = topk_log_probs[:surviving_prefix]
        if support_complete is not None:
            base_complete = support_complete[:surviving_prefix]
        elif assistant_support_complete is not None:
            # Non-assistant context tokens are complete dummy heads; prior assistant tokens without
            # provider coverage remain unknown (False).
            base_complete = ~np.asarray(response_mask_before[:surviving_prefix], dtype=np.bool_)
        else:
            base_complete = None

    inserted_count = len(merge_result.inserted_token_ids)
    id_parts: list[np.ndarray] = [base_ids]
    lp_parts: list[np.ndarray] = [base_log_probs]
    complete_parts: list[np.ndarray] | None = [base_complete] if base_complete is not None else None

    if merge_result.kind == "context":
        dummy_count = inserted_count + merge_result.appended_token_count
        if dummy_count:
            dummy_ids, dummy_lps = dummy_response_topk(dummy_count, requested_topk)
            id_parts.append(dummy_ids)
            lp_parts.append(dummy_lps)
            if complete_parts is not None:
                complete_parts.append(np.ones(dummy_count, dtype=np.bool_))
    elif merge_result.kind == "assistant":
        if inserted_count:
            dummy_ids, dummy_lps = dummy_response_topk(inserted_count, requested_topk)
            id_parts.append(dummy_ids)
            lp_parts.append(dummy_lps)
            if complete_parts is not None:
                complete_parts.append(np.ones(inserted_count, dtype=np.bool_))
        appended_count = merge_result.appended_token_count
        if assistant_topk_ids is None or assistant_topk_log_probs is None:
            if appended_count:
                raise ValueError("assistant_topk_ids and assistant_topk_log_probs are required for assistant alignment")
            assistant_topk_ids, assistant_topk_log_probs = dummy_response_topk(0, requested_topk)
        expected_shape = (appended_count, requested_topk)
        if assistant_topk_ids.shape != expected_shape or assistant_topk_log_probs.shape != expected_shape:
            raise ValueError(
                "assistant top-k heads length/width must match appended assistant token count "
                f"{expected_shape}, got {assistant_topk_ids.shape} and {assistant_topk_log_probs.shape}"
            )
        id_parts.append(assistant_topk_ids)
        lp_parts.append(assistant_topk_log_probs)
        if complete_parts is not None:
            if assistant_support_complete is not None:
                if assistant_support_complete.shape != (appended_count,):
                    raise ValueError(
                        "assistant_support_complete length must match appended assistant token count, "
                        f"got {assistant_support_complete.shape} and ({appended_count},)"
                    )
                complete_parts.append(assistant_support_complete)
            else:
                complete_parts.append(np.zeros(appended_count, dtype=np.bool_))
    else:
        raise ValueError(f"Unknown Continuous Token merge kind: {merge_result.kind!r}")

    return (
        np.concatenate(id_parts, axis=0),
        np.concatenate(lp_parts, axis=0),
        np.concatenate(complete_parts, axis=0) if complete_parts is not None else None,
    )


def _trim_tail_chunks(chunks: list[tuple[np.ndarray | None, int]], count: int) -> None:
    remaining = count
    while remaining > 0 and chunks:
        arr, length = chunks[-1]
        if length <= remaining:
            chunks.pop()
            remaining -= length
        else:
            keep = length - remaining
            chunks[-1] = (None if arr is None else arr[:keep], keep)
            remaining = 0


def linearize_tree_topk(
    path: Sequence[Any],
    *,
    chain_start: int,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Linearize response top-k heads along a ``TreeGatewaySession`` root-to-leaf path."""
    leaf = path[-1]
    if leaf.response_topk_ids is None or leaf.response_topk_log_probs is None:
        return None, None, None

    k = int(leaf.response_topk_ids.shape[1])
    has_support_complete = any(node.response_support_complete is not None for node in path[chain_start:])

    id_chunks: list[tuple[np.ndarray | None, int]] = []
    lp_chunks: list[tuple[np.ndarray | None, int]] = []
    complete_chunks: list[tuple[np.ndarray | None, int]] | None = [] if has_support_complete else None

    for index in range(chain_start, len(path)):
        node = path[index]
        if index > chain_start:
            if node.removed_prefix_token_count:
                _trim_tail_chunks(id_chunks, node.removed_prefix_token_count)
                _trim_tail_chunks(lp_chunks, node.removed_prefix_token_count)
                if complete_chunks is not None:
                    _trim_tail_chunks(complete_chunks, node.removed_prefix_token_count)
            prompt_len = len(node.prompt_ids)
            if prompt_len:
                dummy_ids, dummy_lps = dummy_response_topk(prompt_len, k)
                id_chunks.append((dummy_ids, prompt_len))
                lp_chunks.append((dummy_lps, prompt_len))
                if complete_chunks is not None:
                    complete_chunks.append((np.ones(prompt_len, dtype=np.bool_), prompt_len))

        resp_len = len(node.response_ids)
        if not resp_len:
            continue
        if (
            node.response_topk_ids is not None
            and node.response_topk_log_probs is not None
            and node.response_topk_ids.shape == (resp_len, k)
            and node.response_topk_log_probs.shape == (resp_len, k)
        ):
            id_chunks.append((node.response_topk_ids, resp_len))
            lp_chunks.append((node.response_topk_log_probs, resp_len))
            if complete_chunks is not None:
                node_complete = (
                    node.response_support_complete
                    if node.response_support_complete is not None
                    and node.response_support_complete.shape == (resp_len,)
                    else np.zeros(resp_len, dtype=np.bool_)
                )
                complete_chunks.append((node_complete, resp_len))
        else:
            id_chunks.append((None, resp_len))
            lp_chunks.append((None, resp_len))
            if complete_chunks is not None:
                complete_chunks.append((None, resp_len))

    non_empty_ids = [arr for arr, length in id_chunks if length > 0]
    non_empty_lps = [arr for arr, length in lp_chunks if length > 0]
    if not non_empty_ids or any(arr is None for arr in non_empty_ids) or any(arr is None for arr in non_empty_lps):
        return None, None, None

    aligned_ids = np.concatenate([arr for arr in non_empty_ids if arr is not None], axis=0)
    aligned_lps = np.concatenate([arr for arr in non_empty_lps if arr is not None], axis=0)
    aligned_complete: np.ndarray | None = None
    if complete_chunks is not None:
        non_empty_complete = [arr for arr, length in complete_chunks if length > 0]
        if non_empty_complete and all(arr is not None for arr in non_empty_complete):
            aligned_complete = np.concatenate([arr for arr in non_empty_complete if arr is not None], axis=0)

    return aligned_ids, aligned_lps, aligned_complete
