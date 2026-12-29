"""Pure trajectory postprocessor for DeepSeek Harness: optional repetition filter.

The processor only inspects finalized trajectories and returns a possibly
smaller list; it never mutates trajectories or the TaskResult copy. Model-token
spans are derived from the existing ``response_mask`` (contiguous runs of 1),
so no Gateway or Framework changes are required.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from uni_agent.gateway.session import Trajectory
    from uni_agent.tasks import TaskResult

logger = logging.getLogger(__name__)

_REPETITION_DETECT_DEFAULTS: dict[str, object] = {
    "enable": False,
    "ngram_size": 300,
    "window_size": 8300,
    "min_content_length": 16384,
    "min_repeat": 15,
}

_REPETITION_HASH_BASE = np.uint64(1099511628211)  # FNV-1a 64-bit prime, odd so invertible mod 2**64
_REPETITION_HASH_BASE_INV = np.uint64(pow(int(_REPETITION_HASH_BASE), -1, 1 << 64))


def process_trajectories(
    trajectories: tuple[Trajectory, ...],
    *,
    task_result: TaskResult,
    repetition_detect: Mapping[str, Any] | None = None,
) -> list[Trajectory]:
    """Return the trajectories that survive the optional repetition filter.

    ``task_result`` is accepted for the Framework postprocessor contract and is
    intentionally left untouched. With ``repetition_detect.enable`` false (the
    default), the processor is an identity and returns every trajectory
    unchanged. When enabled, a trajectory is dropped if any of its contiguous
    model-token spans (``response_mask == 1`` runs) trips the n-gram rule.
    Returning an empty list follows the Framework's existing empty-session
    path; it does not rewrite the finalized scalar reward.
    """
    del task_result
    cfg = _normalize_repetition_detect_config(repetition_detect)
    if not trajectories:
        return []
    if not cfg["enable"]:
        return list(trajectories)

    kept: list[Trajectory] = []
    for trajectory in trajectories:
        hit_spans = _repetition_hit_segments(trajectory, cfg)
        if hit_spans:
            logger.warning(
                "deepseek_harness: dropping repetitive trajectory "
                "chain_id=%s hit_model_spans=%s ngram=%d window=%d min_content_length=%d min_repeat=%d",
                getattr(trajectory, "chain_id", None),
                hit_spans,
                int(cfg["ngram_size"]),
                int(cfg["window_size"]),
                int(cfg["min_content_length"]),
                int(cfg["min_repeat"]),
            )
            continue
        kept.append(trajectory)
    if not kept:
        logger.warning(
            "deepseek_harness: repetition filter dropped all %d candidate trajectory(ies); "
            "the session follows the Framework empty-session path",
            len(trajectories),
        )
    return kept


def repetition_first_hit(
    token_ids: Sequence[int],
    *,
    ngram_size: int = 300,
    window_size: int = 8300,
    min_content_length: int = 16384,
    min_repeat: int = 15,
) -> int:
    """Return the exclusive end offset of the first repeated n-gram, or -1.

    Same predicate as the reference detector: at position ``i`` the window
    holds the n-grams starting in ``[i + ngram_size - window_size, i]``; a hit
    is the first ``i`` whose n-gram occurs at least ``min_repeat`` times in
    that window. N-grams are compared through 64-bit polynomial hashes
    (vectorized in NumPy so long DeepSeek Harness spans stay linear-memory);
    a theoretical hash collision would count as a repeat, matching the
    reference implementation's tradeoff.
    """
    seq_len = len(token_ids)
    if seq_len < min_content_length or seq_len < ngram_size:
        return -1
    if min_repeat <= 1:
        return ngram_size

    hashes = _rolling_ngram_hashes(token_ids, ngram_size)
    order = np.argsort(hashes, kind="stable")  # groups equal hashes, positions ascending within a group
    sorted_hashes = hashes[order]
    positions = order.astype(np.int64)
    lag = min_repeat - 1
    if positions.shape[0] <= lag:
        return -1
    same = sorted_hashes[lag:] == sorted_hashes[:-lag]
    within = (positions[lag:] - positions[:-lag]) <= (window_size - ngram_size)
    candidates = positions[lag:][same & within]
    if candidates.size == 0:
        return -1
    return int(candidates.min()) + ngram_size


def _rolling_ngram_hashes(token_ids: Sequence[int], ngram_size: int) -> np.ndarray:
    """64-bit polynomial hash of every ``ngram_size``-token window, wrapping mod 2**64.

    H[i] = sum_{j<n} (t[i+j]+1) * B**(n-1-j). Computed as
    B**(i+n-1) * (S[i+n] - S[i]) with S the prefix sum of (t[j]+1) * B**(-j); B is odd so
    its inverse modulo 2**64 exists and every product wraps consistently in uint64.
    """
    n = int(ngram_size)
    tokens = np.asarray(token_ids, dtype=np.uint64) + np.uint64(1)
    count = tokens.shape[0] - n + 1
    if count <= 0:
        return np.empty(0, dtype=np.uint64)
    with np.errstate(over="ignore"):
        inv_powers = np.cumprod(np.full(tokens.shape[0], _REPETITION_HASH_BASE_INV, dtype=np.uint64))
        inv_powers = np.concatenate([np.ones(1, dtype=np.uint64), inv_powers[:-1]])  # B**(-j)
        prefix = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(tokens * inv_powers, dtype=np.uint64)])
        powers = np.cumprod(np.full(tokens.shape[0], _REPETITION_HASH_BASE, dtype=np.uint64))  # B**(i+1)
        if n >= 2:
            scale = powers[n - 2 : n - 2 + count]
        else:
            # n == 1: H[i] = (t[i] + 1); prefix[i+1] - prefix[i] carries B**-i,
            # so multiply by B**i (1 for i=0, then powers[0], powers[1], ...).
            scale = np.concatenate([np.ones(1, dtype=np.uint64), powers[: count - 1]])
        return (prefix[n : n + count] - prefix[:count]) * scale


def _normalize_repetition_detect_config(raw: Mapping[str, Any] | None) -> dict[str, object]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError("deepseek_harness repetition_detect must be a mapping")
    unknown = set(raw) - set(_REPETITION_DETECT_DEFAULTS)
    if unknown:
        raise ValueError(f"deepseek_harness repetition_detect has unknown keys: {sorted(unknown)}")
    cfg = dict(_REPETITION_DETECT_DEFAULTS)
    cfg.update(raw)
    if type(cfg["enable"]) is not bool:
        raise ValueError("deepseek_harness repetition_detect.enable must be a bool")
    for key in ("ngram_size", "window_size", "min_repeat"):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"deepseek_harness repetition_detect.{key} must be a positive int")
    gate = cfg["min_content_length"]
    if isinstance(gate, bool) or not isinstance(gate, int) or gate < 0:
        raise ValueError("deepseek_harness repetition_detect.min_content_length must be a non-negative int")
    if int(cfg["window_size"]) < int(cfg["ngram_size"]):
        raise ValueError("deepseek_harness repetition_detect.window_size must be >= ngram_size")
    return cfg


def _model_token_spans(trajectory: Trajectory) -> list[tuple[int, int]]:
    """Return half-open runs of model-generated response tokens (mask == 1)."""
    response_ids = trajectory.response_ids
    response_mask = trajectory.response_mask
    if len(response_ids) != len(response_mask):
        raise ValueError(f"response_ids/response_mask misaligned: {len(response_ids)} != {len(response_mask)}")
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(response_mask):
        active = bool(int(value))
        if active and start is None:
            start = index
        elif not active and start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(response_mask)))
    return spans


def _repetition_hit_segments(trajectory: Trajectory, cfg: Mapping[str, object]) -> list[int]:
    """Indices of model-token spans whose tokens trip the repetition predicate."""
    hits: list[int] = []
    response_ids = trajectory.response_ids
    for index, (start, end) in enumerate(_model_token_spans(trajectory)):
        offset = repetition_first_hit(
            response_ids[start:end],
            ngram_size=int(cfg["ngram_size"]),
            window_size=int(cfg["window_size"]),
            min_content_length=int(cfg["min_content_length"]),
            min_repeat=int(cfg["min_repeat"]),
        )
        if offset >= 0:
            hits.append(index)
    return hits
