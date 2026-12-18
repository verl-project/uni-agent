from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import json
import logging
import math
import os
import random
import time
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path
from uuid import uuid4

import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData, NonTensorStack

from uni_agent.gateway.session import Trajectory
from uni_agent.logging import LogContext, sample_logging
from uni_agent.tasks import TaskResult
from uni_agent.tracing import EpisodeTracer, load_tracer, rl_insight_episode_tracer, start_episode_trace
from verl.tools.tool_registry import initialize_tools_from_config
from verl.utils import tensordict_utils as tu
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.model import compute_position_id_with_mask
from verl.utils.transferqueue_utils import tq

from .base import AgentFramework
from .multi_modal_postprocess import compute_multi_modal_inputs, compute_position_ids
from .trajectory_selection import (
    TrajectorySelectFunction,
    _CustomSelectFunction,
    _load_select_function,
    _parse_trajectory_selection,
    _select_session_trajectories,
)

logger = logging.getLogger(__name__)


TrajectoryPostprocessor = Callable[..., list[Trajectory] | Awaitable[list[Trajectory]]]


@dataclass
class _RunnerConfig:
    runner_fqn: str
    runner_kwargs: dict[str, object]
    dispatch_mode: str
    max_concurrent_sessions: int
    trajectory_selection: str = "all"
    custom_select_function: _CustomSelectFunction | None = None
    session_timeout_seconds: float | None = None
    agent_request_idle_timeout_seconds: float | None = None
    trajectory_timeout_by_dataset: dict[str, float | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.runner_fqn:
            raise ValueError("runner_fqn is required")
        if self.dispatch_mode not in {"inline_async", "ray_task"}:
            raise ValueError(f"Unknown dispatch mode: {self.dispatch_mode}")
        if self.max_concurrent_sessions < 0:
            raise ValueError(f"max_concurrent_sessions must be non-negative, got {self.max_concurrent_sessions}")
        if self.trajectory_selection not in {"all", "longest"}:
            raise ValueError(f"Unknown trajectory selection: {self.trajectory_selection}. Expected 'all' or 'longest'")
        if self.custom_select_function is not None and not (
            self.custom_select_function.path and self.custom_select_function.name
        ):
            raise ValueError("custom_select_function requires non-empty 'path' and 'name'")
        if self.session_timeout_seconds is not None and self.session_timeout_seconds <= 0:
            raise ValueError(f"session_timeout_seconds must be positive, got {self.session_timeout_seconds}")
        if self.agent_request_idle_timeout_seconds is not None and self.agent_request_idle_timeout_seconds <= 0:
            raise ValueError(
                f"agent_request_idle_timeout_seconds must be positive, got {self.agent_request_idle_timeout_seconds}"
            )
        for dataset_type, timeout in self.trajectory_timeout_by_dataset.items():
            if not isinstance(dataset_type, str) or not dataset_type:
                raise ValueError(f"trajectory_timeout_by_dataset keys must be non-empty strings, got {dataset_type!r}")
            if timeout is not None and timeout <= 0:
                raise ValueError(
                    f"trajectory_timeout_by_dataset[{dataset_type!r}] must be positive or null, got {timeout}"
                )

    @classmethod
    def from_config(cls, runner_name: object, runner_cfg) -> _RunnerConfig:
        runner_fqn = runner_cfg.get("runner_fqn")
        runner_kwargs = dict(
            OmegaConf.to_container(OmegaConf.create(runner_cfg.get("runner_kwargs", {})), resolve=True) or {}
        )
        tool_config_path = runner_cfg.get("tool_config_path")
        if tool_config_path:
            tool_config = initialize_tools_from_config(str(tool_config_path))
            if not tool_config:
                raise ValueError(
                    f"agent_runners.{runner_name}.tool_config_path did not initialize any tools: {tool_config_path}"
                )
            runner_kwargs["tool_config"] = tool_config
        dispatch_mode = str(runner_cfg.get("dispatch_mode", "inline_async"))
        max_concurrent_sessions = int(runner_cfg.get("max_concurrent_sessions", 0) or 0)
        trajectory_selection, custom_select_function = _parse_trajectory_selection(runner_name, runner_cfg)
        raw_timeout = runner_cfg.get("session_timeout_seconds")
        session_timeout_seconds = None if raw_timeout is None else float(raw_timeout)
        raw_idle_timeout = runner_cfg.get("agent_request_idle_timeout_seconds")
        agent_request_idle_timeout_seconds = None if raw_idle_timeout is None else float(raw_idle_timeout)
        raw_dataset_timeouts = runner_cfg.get("trajectory_timeout_by_dataset") or {}
        trajectory_timeout_by_dataset: dict[str, float | None] = {}
        for dataset_type, timeout in dict(raw_dataset_timeouts).items():
            parsed_timeout = None if timeout is None else float(timeout)
            trajectory_timeout_by_dataset[str(dataset_type)] = (
                parsed_timeout if parsed_timeout is not None and parsed_timeout > 0 else None
            )
        try:
            return cls(
                runner_fqn="" if runner_fqn is None else str(runner_fqn),
                runner_kwargs=runner_kwargs,
                dispatch_mode=dispatch_mode,
                max_concurrent_sessions=max_concurrent_sessions,
                trajectory_selection=trajectory_selection,
                custom_select_function=custom_select_function,
                session_timeout_seconds=session_timeout_seconds,
                agent_request_idle_timeout_seconds=agent_request_idle_timeout_seconds,
                trajectory_timeout_by_dataset=trajectory_timeout_by_dataset,
            )
        except ValueError as exc:
            raise ValueError(f"agent_runners.{runner_name}: {exc}") from exc


def _materialize_runner(runner_fqn: str, runner_kwargs: dict[str, object]):
    runner = load_class_from_fqn(runner_fqn, description="agent runner")
    if isinstance(runner, type):
        return runner(**runner_kwargs)
    if runner_kwargs:
        return partial(runner, **runner_kwargs)
    return runner


def _constructor_accepts_keyword(cls: type, keyword: str) -> bool:
    """Return whether ``cls.__init__`` accepts a keyword argument."""
    try:
        parameters = inspect.signature(cls.__init__).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(parameter.name == keyword or parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters)


def _session_timeout_for_sample(
    runner_config: _RunnerConfig,
    sample_fields: dict[str, object],
) -> float | None:
    """Select the runner wall timeout, allowing mixed validation datasets."""
    if not runner_config.trajectory_timeout_by_dataset:
        return runner_config.session_timeout_seconds

    extra_info = sample_fields.get("extra_info")
    dataset_type = extra_info.get("dataset_type") if isinstance(extra_info, dict) else None
    if dataset_type is None:
        tools_kwargs = sample_fields.get("tools_kwargs")
        if isinstance(tools_kwargs, dict):
            dataset_type = tools_kwargs.get("dataset_type")
    return runner_config.trajectory_timeout_by_dataset.get(
        str(dataset_type),
        runner_config.session_timeout_seconds,
    )


_REPETITION_HASH_BASE = np.uint64(1099511628211)  # FNV-1a 64-bit prime, odd so invertible mod 2**64
_REPETITION_HASH_BASE_INV = np.uint64(pow(int(_REPETITION_HASH_BASE), -1, 1 << 64))
_REPETITION_DETECT_DEFAULTS: dict[str, object] = {
    "enable": False,
    "ngram_size": 300,
    "window_size": 8300,
    "min_content_length": 16384,
    "min_repeat": 15,
    "zero_reward": False,
}


def _normalize_repetition_detect_config(raw: object) -> dict[str, object]:
    """Validate ``agent_framework.repetition_detect`` and fill the reference defaults."""
    if raw is None:
        raw = {}
    if OmegaConf.is_config(raw):
        raw = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError("actor_rollout_ref.rollout.custom.agent_framework.repetition_detect must be a mapping")
    unknown = set(raw) - set(_REPETITION_DETECT_DEFAULTS)
    if unknown:
        raise ValueError(f"repetition_detect has unknown keys: {sorted(unknown)}")
    cfg = dict(_REPETITION_DETECT_DEFAULTS)
    cfg.update(raw)
    for key in ("enable", "zero_reward"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"repetition_detect.{key} must be a bool")
    for key in ("ngram_size", "window_size", "min_repeat"):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"repetition_detect.{key} must be a positive int")
    gate = cfg["min_content_length"]
    if isinstance(gate, bool) or not isinstance(gate, int) or gate < 0:
        raise ValueError("repetition_detect.min_content_length must be a non-negative int")
    if cfg["window_size"] < cfg["ngram_size"]:
        raise ValueError("repetition_detect.window_size must be >= ngram_size")
    return cfg


def _rolling_ngram_hashes(token_ids: np.ndarray, ngram_size: int) -> np.ndarray:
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


def repetition_first_hit(
    token_ids,
    *,
    ngram_size: int = 300,
    window_size: int = 8300,
    min_content_length: int = 16384,
    min_repeat: int = 15,
) -> int:
    """Token offset (exclusive end of the repeated n-gram) of the first repetition hit, or -1.

    Same predicate as the reference ``_check_repetition_tokens``: at position ``i`` the window
    holds the n-grams starting in ``[i + ngram_size - window_size, i]``; a hit is the first
    ``i`` whose n-gram occurs at least ``min_repeat`` times in that window.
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


def _repetition_hit_segments(trajectory: Trajectory, cfg: dict[str, object]) -> list[int]:
    """Indices of generation spans whose tokens trip ``repetition_first_hit``."""
    hits: list[int] = []
    response_ids = np.asarray(trajectory.response_ids, dtype=np.int64)
    for index, span in enumerate(trajectory.generation_spans):
        if not isinstance(span, list | tuple) or len(span) != 2:
            continue
        start, end = int(span[0]), int(span[1])
        if start < 0 or end <= start or end > response_ids.shape[0]:
            continue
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


def _repetition_mask(trajectory: Trajectory) -> tuple[torch.Tensor, str, int]:
    """Expand repetition hit spans onto response-token offsets.

    The framework decides hits at scoring time (``_annotate_repetition``); here
    they are projected through ``generation_spans``. Fail closed on any
    inconsistency so a bad span cannot mask unrelated tokens.
    """
    mask = torch.zeros(len(trajectory.response_ids), dtype=torch.float32)
    extra_fields = trajectory.extra_fields if isinstance(trajectory.extra_fields, dict) else {}
    hits = extra_fields.get("repetition_hit_segments")
    if hits is None:
        return mask, "not_detected", 0
    if not isinstance(hits, list | tuple):
        return mask, "invalid_hits", 0
    spans = trajectory.generation_spans
    marked = 0
    for index in hits:
        if not isinstance(index, int) or isinstance(index, bool) or index < 0 or index >= len(spans):
            return torch.zeros_like(mask), "invalid_hit_index", 0
        span = spans[index]
        if not isinstance(span, list | tuple) or len(span) != 2:
            return torch.zeros_like(mask), "invalid_span", 0
        try:
            start, end = int(span[0]), int(span[1])
        except (TypeError, ValueError, OverflowError):
            return torch.zeros_like(mask), "invalid_span", 0
        if start < 0 or end < start or end > len(mask):
            return torch.zeros_like(mask), "invalid_span", 0
        mask[start:end] = 1.0
        marked += 1
    return mask, "ok", marked


def _eos_stop_token_ids(tokenizer) -> list[int]:
    """Return the tokenizer's EOS token ids as a sorted, deduplicated list."""
    if tokenizer is None:
        return []
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_token_id, list | tuple | set):
        return sorted({int(token_id) for token_id in eos_token_id})
    if eos_token_id is None:
        return []
    return [int(eos_token_id)]


def _log_scope(log_context: LogContext | None):
    if log_context is None:
        return contextlib.nullcontext()
    return sample_logging.from_context(log_context)


@ray.remote
def _run_agent_runner_ray_task(
    *,
    runner_fqn: str,
    runner_kwargs: dict[str, object],
    raw_prompt,
    session: object,
    sample_index: int,
    tools_kwargs: object | None,
    log_context: LogContext | None,
) -> TaskResult | None:
    """Run only the user runner in Ray; parent owns session lifecycle outputs."""
    runner = _materialize_runner(runner_fqn, runner_kwargs)
    with _log_scope(log_context):
        return asyncio.run(
            runner(
                raw_prompt=raw_prompt,
                session=session,
                sample_index=sample_index,
                **({"tools_kwargs": tools_kwargs} if tools_kwargs is not None else {}),
            )
        )


def _short_failure_reason(error: BaseException) -> str:
    message = str(error)
    if not message:
        message = error.__class__.__name__
    return f"{error.__class__.__name__}:{message}"[:512]


class AgentRequestTimeout(asyncio.TimeoutError):
    """The external agent stopped sending requests after a model tool call."""

    def __init__(self, *, idle_seconds: float, pending_tool_call_ids: list[str]):
        self.idle_seconds = idle_seconds
        self.pending_tool_call_ids = list(pending_tool_call_ids)
        super().__init__(
            f"agent sent no follow-up request for {idle_seconds:.1f}s after tool calls {self.pending_tool_call_ids}"
        )


@cache
def _session_tq_schema():
    """Return VERL's TransferQueue key/tag protocol if it supports per-session status markers."""
    try:
        from verl.trainer.ppo.v1 import tq_schema
    except ImportError:
        # Replay buffers that predate tq_schema treat every non-prompt key as a trajectory,
        # so session markers must not be written for them.
        return None
    return tq_schema


_TQ_NESTED_SEQUENCE_FIELDS = {
    "prompts",
    "responses",
    "response_mask",
    "loss_mask",
    "input_ids",
    "attention_mask",
    "position_ids",
    "rollout_log_probs",
    "rollout_topk_ids",
    "rollout_topk_log_probs",
    "rollout_support_complete",
    "routed_experts",
    "rm_scores",
    "repetition_mask",
    "teacher_logprobs",
    "teacher_ids",
}

_TQ_SEQUENCE_FIRST_MULTI_DIM_FIELDS = {
    "routed_experts",
    "rollout_topk_ids",
    "rollout_topk_log_probs",
    "teacher_logprobs",
    "teacher_ids",
}


def _json_default(obj: object) -> object:
    """Best-effort JSON coercion for reward/extra fields (numpy scalars, tensors, sets)."""
    if isinstance(obj, set | frozenset):
        return list(obj)
    for attr in ("item", "tolist"):  # numpy scalar / 0-d tensor, then ndarray / tensor
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    return str(obj)


def _align_routed_experts(source: object, seq_len: int) -> torch.Tensor | None:
    """Return R3 routing as ``[seq_len, layers, topk]`` aligned to input_ids."""
    experts = torch.as_tensor(source, device="cpu")
    if experts.dim() != 3:
        return None
    out = torch.zeros((seq_len, experts.shape[1], experts.shape[2]), dtype=experts.dtype)
    covered = min(experts.shape[0], seq_len)
    if covered > 0:
        out[:covered] = experts[:covered]
    return out


def _align_rollout_topk(
    trajectory: Trajectory,
    *,
    prompt_len: int,
    response_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Lay response-aligned sampler top-k heads over ``prompt_ids + response_ids``.

    Response token ``r`` is predicted by logits row ``prompt_len - 1 + r``; prompt and
    trailing rows carry the uniform dummy head expected by VERL's score centering loss.
    """
    raw_ids = trajectory.response_topk_ids
    raw_log_probs = trajectory.response_topk_log_probs
    raw_complete = trajectory.response_support_complete
    if (raw_ids is None) != (raw_log_probs is None):
        raise ValueError("Trajectory response_topk_ids and response_topk_log_probs must both be set or both be None")
    if raw_ids is None:
        if raw_complete is not None:
            raise ValueError("Trajectory response_support_complete requires response_topk_ids")
        return None
    if prompt_len <= 0:
        raise ValueError(f"rollout top-k alignment requires non-empty prompt_ids, got prompt_len={prompt_len}")

    ids = torch.as_tensor(raw_ids, dtype=torch.int32, device="cpu")
    log_probs = torch.as_tensor(raw_log_probs, dtype=torch.float32, device="cpu")
    if (
        ids.dim() != 2
        or log_probs.dim() != 2
        or ids.shape != log_probs.shape
        or ids.size(0) != response_len
        or ids.size(1) <= 0
    ):
        raise ValueError(
            "Trajectory response_topk_ids and response_topk_log_probs must have matching "
            f"2D shape ({response_len}, k>0), got {tuple(ids.shape)} and {tuple(log_probs.shape)}"
        )

    k = ids.size(1)
    total_len = prompt_len + response_len
    full_ids = torch.arange(k, dtype=torch.int32).expand(total_len, k).clone()
    full_log_probs = torch.full((total_len, k), -math.log(k), dtype=torch.float32)
    start = prompt_len - 1
    full_ids[start : start + response_len] = ids
    full_log_probs[start : start + response_len] = log_probs

    full_complete: torch.Tensor | None = None
    if raw_complete is not None:
        response_complete = torch.as_tensor(raw_complete, device="cpu")
        if response_complete.dtype != torch.bool or response_complete.shape != (response_len,):
            raise ValueError(
                "Trajectory response_support_complete must be a bool vector of shape "
                f"({response_len},), got dtype={response_complete.dtype}, shape={tuple(response_complete.shape)}"
            )
        full_complete = torch.ones(total_len, dtype=torch.bool)
        full_complete[start : start + response_len] = response_complete

    return full_ids, full_log_probs, full_complete


def _list_of_tq_fields_to_tensordict(fields: list[dict[str, object]]) -> TensorDict:
    # Optional per-sample fields (e.g. routed_experts) can be missing on degenerate
    # trajectories; drop any column not present on every sample so the stacker never
    # KeyErrors on a partially-present key (list_of_dict_to_tensordict keys off row 0).
    if fields:
        shared_keys = set(fields[0]).intersection(*(set(f) for f in fields[1:]))
        for f in fields:
            for key in list(f):
                if key not in shared_keys:
                    f.pop(key, None)
    td = tu.list_of_dict_to_tensordict(fields)
    for key in _TQ_NESTED_SEQUENCE_FIELDS:
        if key not in fields[0]:
            continue
        values = [field[key] for field in fields]
        if not all(isinstance(value, torch.Tensor) for value in values):
            continue
        if key in _TQ_SEQUENCE_FIRST_MULTI_DIM_FIELDS:
            ragged_idx = 1  # [seq, ...]: ragged on the sequence dim
        elif key == "position_ids" and values[0].dim() == 2:
            ragged_idx = 2
        else:
            ragged_idx = None
        td[key] = tu.nested_tensor_from_tensor_list(values, ragged_idx=ragged_idx)
    return td


def _attach_runner_reward_info(trajectories: list[Trajectory], task_result: TaskResult) -> list[Trajectory]:
    """Preserve runner scoring context separately from final reward metrics."""
    task_metrics = {} if task_result.accuracy is None else {"acc": task_result.accuracy}
    return [
        replace(
            traj,
            extra_fields={
                **traj.extra_fields,
                "runner_reward_info": {
                    "reward": task_result.reward,
                    "metrics": dict(task_metrics),
                    "reward_context": dict(task_result.extra_info),
                },
            },
        )
        for traj in trajectories
    ]


def _trajectory_to_reward_dataproto(trajectory, sample_fields, task_result: TaskResult):
    """Build a single-sample DataProto for RewardLoopWorker.compute_score.

    Field shape matches AgentLoopWorker._compute_score
    (verl/experimental/agent_loop/agent_loop.py:753-772). Only fields actually
    consumed by NaiveRewardManager.run_single / RewardLoopWorker dispatch are
    populated; ``__num_turns__`` rides in non_tensor_batch for parity.
    """
    from verl.protocol import DataProto

    prompt_ids = torch.tensor(trajectory.prompt_ids, dtype=torch.long).unsqueeze(0)
    response_ids = torch.tensor(trajectory.response_ids, dtype=torch.long).unsqueeze(0)
    input_ids = torch.cat([prompt_ids, response_ids], dim=1)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    batch = TensorDict(
        {
            "prompts": prompt_ids,
            "responses": response_ids,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        },
        batch_size=1,
    )

    non_tensor_batch: dict[str, object] = {}
    for key in ("raw_prompt", "data_source", "tools_kwargs", "agent_name"):
        if key in sample_fields:
            non_tensor_batch[key] = np.array([sample_fields[key]], dtype=object)
    non_tensor_batch["reward_model"] = np.array(
        [sample_fields.get("reward_model", {"ground_truth": None})],
        dtype=object,
    )
    non_tensor_batch["extra_info"] = np.array(
        [
            {
                **dict(sample_fields.get("extra_info") or {}),
                "runner_reward_info": {
                    "reward": task_result.reward,
                    "metrics": {} if task_result.accuracy is None else {"acc": task_result.accuracy},
                    "reward_context": dict(task_result.extra_info),
                },
            }
        ],
        dtype=object,
    )
    non_tensor_batch["__num_turns__"] = np.array([trajectory.num_turns])

    return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)


class GatewayAgentFramework(AgentFramework):
    """Reference AgentFramework implementation for Gateway-backed agent loops.

    Each sample in the batch is run as an independent Gateway session: the agent
    communicates through the Gateway's provider adapter (OpenAI Chat Completions
    or Anthropic Messages), and the Gateway collects token-level trajectories. After
    finalization, a configured custom scorer receives the managed runner's reward
    information and owns the final score. Without a custom scorer, a non-None
    runner reward is retained; a RewardLoopWorker is used when the runner omits it.
    The framework then writes them to the TransferQueue schema consumed by sync training.
    """

    #: Grace period for a timed-out runner Ray task to observe a graceful
    #: ray.cancel (letting its sandbox context manager tear down) before the
    #: framework escalates to a force-kill.
    _RUNNER_CANCEL_GRACE_SECONDS = 30.0
    #: How often the request-idle watchdog samples a live session's activity state.
    _RUNNER_ACTIVITY_POLL_SECONDS = 5.0

    def __init__(
        self,
        gateway_manager,  # GatewayManager: framework calls create_session/finalize_session/abort_session
        *,
        runner_registry: dict[str, _RunnerConfig],
        reward_loop_worker_handles=None,
        custom_reward_function_configured: bool = False,
        processor=None,
        tokenizer=None,
        rollout_config=None,
        log_dir: str | None = None,
        mask_unfinished_episode: bool = False,
        repetition_detect: dict[str, object] | None = None,
        trajectory_postprocessor: TrajectoryPostprocessor | None = None,
        trajectory_postprocessor_kwargs: dict[str, object] | None = None,
        episode_tracer: EpisodeTracer | None = None,
    ):
        self.gateway_manager = gateway_manager
        self.runner_registry = runner_registry
        # Materialize inline runners at construction since they run in-process and may maintain state;
        # Ray-dispatched runners are materialized per-run since they run remotely.
        self._inline_runners = {
            runner_name: _materialize_runner(runner_config.runner_fqn, runner_config.runner_kwargs)
            for runner_name, runner_config in runner_registry.items()
            if runner_config.dispatch_mode == "inline_async"
        }
        self.reward_loop_worker_handles = list(reward_loop_worker_handles) if reward_loop_worker_handles else None
        self._custom_reward_function_configured = custom_reward_function_configured
        if self.reward_loop_worker_handles is None:
            logger.info("No streaming reward worker handles; using the non-streaming reward path")
        self._processor = processor
        self._tokenizer = tokenizer
        self._rollout_config = rollout_config
        self._runner_semaphores: dict[str, asyncio.Semaphore] = {}
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._log_dir = log_dir
        self._mask_unfinished_episode = mask_unfinished_episode
        self._repetition_detect = _normalize_repetition_detect_config(repetition_detect)
        self._trajectory_postprocessor = trajectory_postprocessor
        self._trajectory_postprocessor_kwargs = trajectory_postprocessor_kwargs or {}
        self._episode_tracer = episode_tracer or rl_insight_episode_tracer
        # Preloaded so a bad reference fails at start-up, and kept per runner so a
        # multi-agent deployment can mix select functions.
        self._select_functions: dict[str, TrajectorySelectFunction] = {}
        for runner_name, runner_config in runner_registry.items():
            if runner_config.custom_select_function is None:
                continue
            try:
                self._select_functions[runner_name] = _load_select_function(runner_config.custom_select_function)
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"agent_runners.{runner_name}: {exc}") from exc

    @classmethod
    def from_config(
        cls,
        *,
        config,
        gateway_manager,
        processor=None,
        tokenizer=None,
        reward_loop_worker_handles=None,
    ) -> GatewayAgentFramework:
        framework_kwargs = cls._parse_framework_config(config)
        if tokenizer is not None:
            if _constructor_accepts_keyword(cls, "tokenizer"):
                framework_kwargs["tokenizer"] = tokenizer
            else:
                logger.warning(
                    "Framework %s does not accept tokenizer; EOS stop_token_ids disabled for this rollout",
                    cls.__name__,
                )
        return cls(
            gateway_manager=gateway_manager,
            processor=processor,
            reward_loop_worker_handles=reward_loop_worker_handles,
            **framework_kwargs,
        )

    @classmethod
    def _parse_framework_config(cls, config) -> dict[str, object]:
        """Parse constructor settings shared by framework factories."""
        # TODO(phase-b): switch this to actor_rollout_ref.rollout.agent_framework.*
        af_cfg = OmegaConf.select(config, "actor_rollout_ref.rollout.custom.agent_framework", default={}) or {}
        reward_model_enabled = OmegaConf.select(config, "reward.reward_model.enable", default=False)
        reward_model_uses_separate_resources = OmegaConf.select(
            config, "reward.reward_model.enable_resource_pool", default=True
        )
        custom_reward_function_path = OmegaConf.select(config, "reward.custom_reward_function.path", default=None)
        if (
            reward_model_enabled is True
            and reward_model_uses_separate_resources is False
            and custom_reward_function_path is not None
        ):
            logger.warning(
                "Detected a custom reward function with a colocated reward model. The colocated reward path "
                "does not receive AgentRunner TaskResult/runner_reward_info and replaces Runner-provided "
                "rm_scores, so hybrid scoring such as model score plus task reward is not supported. Use "
                "separate reward-model resources or a future VERL TransferQueue contract extension."
            )
        runner_registry: dict[str, _RunnerConfig] = {}
        agent_runners_cfg = af_cfg.get("agent_runners")
        if not agent_runners_cfg:
            raise ValueError("actor_rollout_ref.rollout.custom.agent_framework.agent_runners is required")

        for runner_name, runner_cfg in agent_runners_cfg.items():
            runner_registry[str(runner_name)] = _RunnerConfig.from_config(runner_name, runner_cfg)

        if "log_dir" in af_cfg:
            configured_log_dir = af_cfg.get("log_dir")
            log_dir = str(configured_log_dir) if configured_log_dir else None
        else:
            log_dir = os.environ.get("UNI_AGENT_LOG_DIR") or "/tmp/uni_agent_logs"

        mask_unfinished_episode = af_cfg.get("mask_unfinished_episode", False)
        if type(mask_unfinished_episode) is not bool:
            raise ValueError("actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode must be a bool")
        postprocessor_fqn = af_cfg.get("trajectory_postprocessor_fqn")
        postprocessor_kwargs = af_cfg.get("trajectory_postprocessor_kwargs")
        if postprocessor_kwargs is None:
            postprocessor_kwargs = {}
        elif OmegaConf.is_config(postprocessor_kwargs):
            postprocessor_kwargs = OmegaConf.to_container(postprocessor_kwargs, resolve=True)

        trajectory_postprocessor = None
        trajectory_postprocessor_kwargs = {}
        if postprocessor_fqn is None:
            if postprocessor_kwargs:
                raise ValueError("trajectory_postprocessor_kwargs requires trajectory_postprocessor_fqn")
        else:
            if not isinstance(postprocessor_fqn, str) or not postprocessor_fqn.strip():
                raise ValueError("trajectory_postprocessor_fqn must be a non-empty string")
            if not isinstance(postprocessor_kwargs, dict):
                raise TypeError("trajectory_postprocessor_kwargs must be a mapping")
            postprocessor_fqn = postprocessor_fqn.strip()
            trajectory_postprocessor = load_class_from_fqn(
                postprocessor_fqn,
                description="trajectory postprocessor",
            )
            if not callable(trajectory_postprocessor):
                raise TypeError(f"Trajectory postprocessor {postprocessor_fqn!r} must resolve to a callable")
            trajectory_postprocessor_kwargs = dict(postprocessor_kwargs)

        framework_kwargs: dict[str, object] = {
            "runner_registry": runner_registry,
            "custom_reward_function_configured": custom_reward_function_path is not None,
            "rollout_config": config.actor_rollout_ref.rollout,
            "log_dir": log_dir,
            "mask_unfinished_episode": mask_unfinished_episode,
            "trajectory_postprocessor": trajectory_postprocessor,
            "trajectory_postprocessor_kwargs": trajectory_postprocessor_kwargs,
        }
        # Passed only when configured, so subclasses whose __init__ predates
        # the repetition guard keep working until a deployment opts in.
        if "repetition_detect" in af_cfg and af_cfg.get("repetition_detect") is not None:
            framework_kwargs["repetition_detect"] = _normalize_repetition_detect_config(af_cfg.get("repetition_detect"))
        # Passed only when configured, so subclasses whose __init__ predates the
        # option keep working until a deployment opts in.
        episode_tracer_fqn = (af_cfg.get("tracing") or {}).get("episode_tracer")
        if episode_tracer_fqn is not None:
            framework_kwargs["episode_tracer"] = load_tracer(
                episode_tracer_fqn,
                default=rl_insight_episode_tracer,
                description="episode tracer",
            )
        return framework_kwargs

    async def _apply_trajectory_postprocessor(
        self,
        trajectories: list[Trajectory],
        task_result: TaskResult,
    ) -> list[Trajectory]:
        """Apply the optional sync/async postprocessor and validate its result."""
        expected_reward_fields = (
            (
                trajectories[-1].finished,
                trajectories[-1].reward_score,
                deepcopy(trajectories[-1].reward_metrics),
            )
            if trajectories
            else (None, None, {})
        )
        result = self._trajectory_postprocessor(
            tuple(trajectories), task_result=deepcopy(task_result), **self._trajectory_postprocessor_kwargs
        )
        if inspect.isawaitable(result):
            result = await result

        if not isinstance(result, list):
            raise TypeError(f"trajectory postprocessor must return list[Trajectory], got {type(result).__name__}")
        if any(not isinstance(trajectory, Trajectory) for trajectory in result):
            raise TypeError("trajectory postprocessor returned a non-Trajectory item")
        if any(
            (trajectory.finished, trajectory.reward_score, trajectory.reward_metrics) != expected_reward_fields
            for trajectory in result
        ):
            raise ValueError("trajectory postprocessor must preserve finalized reward fields")
        return result

    @staticmethod
    def _build_sampling_params_from_config(
        *,
        config,
        partition_id: str,
        sample_fields: dict[str, object],
        tokenizer=None,
    ) -> dict[str, object]:
        """Build sampling parameters from one composed rollout config."""
        sampling_params: dict[str, object] = {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "repetition_penalty": 1.0,
            "logprobs": config.calculate_log_probs,
        }
        stop_token_ids = _eos_stop_token_ids(tokenizer)
        if stop_token_ids:
            sampling_params["stop_token_ids"] = stop_token_ids
        topk_log_probs = int(getattr(config, "topk_log_probs", 0) or 0)
        if topk_log_probs and partition_id != "val":
            sampling_params["topk_log_probs"] = topk_log_probs
        if partition_id == "val":
            sampling_params.update(
                temperature=config.val_kwargs.temperature,
                top_p=config.val_kwargs.top_p,
                top_k=config.val_kwargs.top_k,
            )
        # An explicit greedy flag overrides the partition sampling defaults.
        if "__do_sample__" in sample_fields and not bool(sample_fields["__do_sample__"]):
            sampling_params.pop("topk_log_probs", None)
            sampling_params.update(temperature=0, top_p=1.0, top_k=-1)
        return sampling_params

    def _build_session_sampling_params(
        self,
        *,
        partition_id: str,
        sample_fields: dict[str, object],
    ) -> dict[str, object]:
        """Build trusted per-session sampling defaults using VERL rollout semantics."""
        return self._build_sampling_params_from_config(
            config=self._rollout_config,
            partition_id=partition_id,
            sample_fields=sample_fields,
            tokenizer=self._tokenizer,
        )

    async def _create_session(
        self,
        session_id: str,
        *,
        metadata: dict[str, object] | None = None,
        sampling_params: object = None,
        pass_through_message_history: bool = False,
    ) -> object:
        """Create the session for one runner execution and return its handle.

        The reference path creates one Gateway session; subclasses may create a
        session group whose roles each own a Gateway session instead. Subclasses
        that return a different shape from ``_build_session_sampling_params``
        override this hook to consume it.

        ``pass_through_message_history`` is set only for runners that configured a
        select function; it asks the gateway to copy each chain's chat text onto
        the materialized trajectory so the selector can read it.
        """
        return await self.gateway_manager.create_session(
            session_id,
            metadata=metadata,
            sampling_params=sampling_params,
            pass_through_message_history=pass_through_message_history,
        )

    async def generate_sequences(self, prompts: TensorDict) -> None:
        """Run rollout-manager generation and write outputs into TransferQueue."""
        if self._rollout_config is None:
            raise RuntimeError("GatewayAgentFramework requires rollout_config for generate_sequences")

        is_validate = bool(tu.get(prompts, "validate", False))
        partition_id = "val" if is_validate else "train"
        global_steps = tu.get(prompts, "global_steps")
        if global_steps is None and not is_validate:
            raise ValueError("GatewayAgentFramework requires prompts['global_steps'] for training")

        if partition_id == "val":
            val_kwargs = self._rollout_config.get("val_kwargs", {})
            num_sessions = int(val_kwargs.get("n"))
        else:
            num_sessions = int(self._rollout_config.get("n"))

        uids = tu.get(prompts, "uid")
        if uids is None:
            raise ValueError("GatewayAgentFramework requires prompts['uid'] for TransferQueue output")

        stats = await self._run_batch_rollouts(
            prompts,
            global_steps=global_steps,
            partition_id=partition_id,
            num_sessions=num_sessions,
        )
        logger.info(
            "generate_sequences summary: num_input_prompts=%s num_success_sessions=%s "
            "num_failed_sessions=%s num_success_outputs=%s num_unfinished_episodes=%s "
            "num_failed_uids=%s failure_reasons=%s",
            stats["num_input_prompts"],
            stats["num_success_sessions"],
            stats["num_failed_sessions"],
            stats["num_success_outputs"],
            stats["num_unfinished_episodes"],
            stats["num_failed_uids"],
            stats["failure_reasons"][:3],
        )
        if stats["num_success_outputs"] == 0:
            raise RuntimeError(
                f"All rollouts failed at global_steps={global_steps}. "
                f"failures={stats['num_failed_uids']}/{stats['num_input_prompts']}"
            )
        return None

    async def _run_batch_rollouts(
        self,
        prompts: TensorDict,
        *,
        global_steps: int | None,
        partition_id: str,
        num_sessions: int = 1,
    ) -> dict:
        """Run all prompts in a batch and aggregate prompt/session stats."""
        assert len(prompts) > 0, "generate_sequences requires a non-empty batch"
        if num_sessions <= 0:
            raise ValueError(f"num_sessions must be positive, got {num_sessions}")

        # Consume the standard per-prompt repeat override before passing fields to runners/TQ.
        samples = [self._extract_sample_fields(prompts=prompts, sample_index=i) for i in range(len(prompts))]
        session_counts = [sample.pop("__rollout_n__", num_sessions) for sample in samples]

        # Batch layer: each sample/prompt owns its own group of sessions (rollout.n by default).
        # Prompt tasks are isolated so one prompt failure does not drop the whole batch.
        tasks = []
        for sample_index in range(len(prompts)):
            tasks.append(
                self._run_prompt_rollouts(
                    sample_fields=samples[sample_index],
                    sample_index=sample_index,
                    global_steps=global_steps,
                    partition_id=partition_id,
                    num_sessions=session_counts[sample_index],
                )
            )
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        failure_reasons: list[str] = []
        stats = {
            "num_input_prompts": len(prompts),
            "num_success_sessions": 0,
            "num_failed_sessions": 0,
            "num_success_outputs": 0,
            "num_unfinished_episodes": 0,
            "num_failed_uids": 0,
            "failure_reasons": failure_reasons,
        }
        for count, outcome in zip(session_counts, outcomes, strict=True):
            if isinstance(outcome, Exception):
                stats["num_failed_sessions"] += count
                stats["num_failed_uids"] += 1
                failure_reasons.append(_short_failure_reason(outcome))
                continue
            # Propagate control-flow exceptions such as CancelledError/SystemExit;
            # only ordinary Exceptions are treated as isolated rollout failures.
            if isinstance(outcome, BaseException):
                raise outcome
            stats["num_success_sessions"] += outcome["num_success_sessions"]
            stats["num_failed_sessions"] += outcome["num_failed_sessions"]
            stats["num_success_outputs"] += outcome["num_success_outputs"]
            stats["num_unfinished_episodes"] += outcome["num_unfinished_episodes"]
            stats["num_failed_uids"] += outcome["num_failed_uids"]
            failure_reasons.extend(outcome["failure_reasons"])
        return stats

    async def _run_prompt_rollouts(
        self,
        *,
        sample_fields: dict[str, object],
        sample_index: int,
        global_steps: int | None,
        partition_id: str,
        num_sessions: int,
    ) -> dict:
        """Run the requested number of independent sessions for one prompt and persist their outputs."""
        uid = sample_fields.get("uid")
        if uid is None:
            raise ValueError("GatewayAgentFramework requires prompts['uid'] for TransferQueue output")
        uid = str(uid)
        sampling_params = self._build_session_sampling_params(
            partition_id=partition_id,
            sample_fields=sample_fields,
        )

        # Prompt layer: the requested sessions race independently for the same uid.
        # Successful sessions are written to TQ; failed sessions only affect this uid's stats.
        await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "running"})
        tasks = [
            self._run_session_rollout(
                uid=uid,
                sample_fields=sample_fields,
                sample_index=sample_index,
                session_index=session_index,
                global_steps=global_steps,
                partition_id=partition_id,
                sampling_params=sampling_params,
            )
            for session_index in range(num_sessions)
        ]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        success_sessions = 0
        failed_sessions = 0
        success_outputs = 0
        unfinished_episodes = 0
        failure_reasons: list[str] = []
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                failed_sessions += 1
                failure_reasons.append(_short_failure_reason(outcome))
                continue
            # Propagate control-flow exceptions such as CancelledError/SystemExit;
            # only ordinary Exceptions are treated as isolated rollout failures.
            if isinstance(outcome, BaseException):
                raise outcome

            success_sessions += 1
            success_outputs += len(outcome)
            # One session is one episode; its trajectories all carry the same
            # session-level completion flag, so this counts episodes, not tokens.
            if any(traj.finished is False for traj in outcome):
                unfinished_episodes += 1

        if success_sessions > 0:
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "finished"})
            failed_uids = 0
        else:
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "failure"})
            failed_uids = 1

        return {
            "num_success_sessions": success_sessions,
            "num_failed_sessions": failed_sessions,
            "num_success_outputs": success_outputs,
            "num_unfinished_episodes": unfinished_episodes,
            "num_failed_uids": failed_uids,
            "failure_reasons": failure_reasons,
        }

    async def _run_session_rollout(
        self,
        *,
        uid: str,
        sample_fields: dict[str, object],
        sample_index: int,
        session_index: int,
        global_steps: int | None,
        partition_id: str,
        sampling_params: dict[str, object],
    ) -> list[Trajectory]:
        """Run one session, write its trajectories to TQ, then publish its terminal session status."""
        schema = _session_tq_schema()
        if schema is not None:
            session_key = schema.session_key(uid, session_index)
            await tq.async_kv_put(
                key=session_key,
                partition_id=partition_id,
                tag=schema.session_tag(schema.SESSION_RUNNING, session_index),
            )
        try:
            trajectories, session_sample_fields = await self._run_agent_episode_with_concurrency_limit(
                sample_fields=sample_fields,
                sample_index=sample_index,
                session_index=session_index,
                global_steps=global_steps,
                sampling_params=sampling_params,
            )
            if not trajectories:
                raise RuntimeError(f"empty trajectories for uid={uid} session_index={session_index}")
            await self._write_session_trajectories_to_tq(
                uid=uid,
                session_index=session_index,
                trajectories=trajectories,
                sample_fields=session_sample_fields,
                global_steps=global_steps,
                partition_id=partition_id,
            )
        except Exception:
            if schema is not None:
                await tq.async_kv_put(
                    key=session_key,
                    partition_id=partition_id,
                    tag=schema.session_tag(schema.SESSION_FAILURE, session_index),
                )
            raise

        # Publish session completion only after all of its trajectory writes have finished.
        if schema is not None:
            await tq.async_kv_put(
                key=session_key,
                partition_id=partition_id,
                tag=schema.session_tag(schema.SESSION_FINISHED, session_index),
            )
        return trajectories

    async def _run_agent_episode_with_concurrency_limit(
        self,
        *,
        sample_fields: dict[str, object],
        sample_index: int,
        session_index: int,
        global_steps: int | None,
        sampling_params: dict[str, object],
    ) -> tuple[list[Trajectory], dict[str, object]]:
        # Lazy-init semaphores on first use and rebind if the running loop
        # changed: asyncio.Semaphore binds to the loop at construction, but
        # Ray actors may run sessions on a different loop than __init__.
        loop = asyncio.get_running_loop()
        if self._semaphore_loop is not loop:
            self._runner_semaphores = {}
            self._semaphore_loop = loop

        if len(self.runner_registry) == 1:
            runner_name, runner_config = next(iter(self.runner_registry.items()))
        else:
            agent_name = sample_fields.get("agent_name")
            if agent_name is None:
                raise ValueError("agent_name is required when multiple agent_runners are configured")
            if not isinstance(agent_name, str):
                raise ValueError(f"agent_name must be a string, got {type(agent_name).__name__}")
            try:
                runner_name = agent_name
                runner_config = self.runner_registry[runner_name]
            except KeyError as exc:
                raise ValueError(f"Unknown agent runner: {agent_name}") from exc

        runner_cap = runner_config.max_concurrent_sessions
        if runner_cap <= 0:
            return await self._run_agent_episode(
                sample_fields=sample_fields,
                sample_index=sample_index,
                session_index=session_index,
                global_steps=global_steps,
                runner_name=runner_name,
                runner_config=runner_config,
                sampling_params=sampling_params,
            )

        runner_semaphore = self._runner_semaphores.get(runner_name)
        if runner_semaphore is None:
            runner_semaphore = asyncio.Semaphore(runner_cap)
            self._runner_semaphores[runner_name] = runner_semaphore

        async with runner_semaphore:
            return await self._run_agent_episode(
                sample_fields=sample_fields,
                sample_index=sample_index,
                session_index=session_index,
                global_steps=global_steps,
                runner_name=runner_name,
                runner_config=runner_config,
                sampling_params=sampling_params,
            )

    async def _run_agent_episode(
        self,
        *,
        sample_fields: dict[str, object],
        sample_index: int,
        session_index: int,
        global_steps: int | None,
        runner_name: str,
        runner_config: _RunnerConfig,
        sampling_params: dict[str, object],
    ) -> tuple[list[Trajectory], dict[str, object]]:
        """Run one AgentRunner episode inside a Framework-created Gateway session."""
        session_id = f"session-sample-{sample_index}-rollout-{session_index}-{uuid4().hex}"
        if self._log_dir:
            log_root = Path(self._log_dir)
            run_dir = (log_root if global_steps is None else log_root / f"step_{int(global_steps)}") / session_id
            framework_log = LogContext(session_id, str(run_dir / "framework.log"))
            task_log = LogContext(session_id, str(run_dir / "task.log"))
            parent_log = framework_log if runner_config.dispatch_mode == "ray_task" else task_log
        else:
            run_dir = None
            framework_log = None
            task_log = None
            parent_log = None

        raw_prompt = sample_fields["raw_prompt"]
        tools_kwargs = sample_fields.get("tools_kwargs")
        tools_kwargs = dict(tools_kwargs or {})
        # Runners without a function never load one and pay no message copy.
        select_fn = self._select_functions.get(runner_name)
        session_trace = start_episode_trace(
            self._episode_tracer,
            sample=sample_index,
            session=session_index,
            uid=str(sample_fields.get("uid", "")),
            global_steps=global_steps,
            session_id=session_id,
            runner_name=runner_name,
        )
        trace_identity = session_trace.identity
        tools_kwargs["_trace_identity"] = trace_identity
        # Leaving session_trace on an exception finishes the episode as failure or cancelled.
        async with _log_scope(parent_log), session_trace:
            session = await self._create_session(
                session_id,
                metadata={"_trace_identity": trace_identity, "_log_dir": str(run_dir) if run_dir is not None else None},
                sampling_params=dict(sampling_params),
                pass_through_message_history=select_fn is not None,
            )
            logger.info(
                "session %s start: runner=%s sample_index=%s session_index=%s global_steps=%s",
                session_id,
                runner_name,
                sample_index,
                session_index,
                global_steps,
            )
            try:
                if runner_config.dispatch_mode == "ray_task":
                    # Ray workers run only the runner. Gateway token truth,
                    # finalization, reward scoring, and TQ writes stay in parent.
                    object_ref = _run_agent_runner_ray_task.remote(
                        runner_fqn=runner_config.runner_fqn,
                        runner_kwargs=runner_config.runner_kwargs,
                        raw_prompt=raw_prompt,
                        session=session,
                        sample_index=sample_index,
                        tools_kwargs=tools_kwargs,
                        log_context=task_log,
                    )
                    # Guard against runners that hang without raising (e.g. a
                    # remote sandbox that OOM-killed the kernel and never returns).
                    # Without this cap a single stuck session would hold its
                    # concurrency slot forever and stall the whole training batch.
                    # wait_for only bounds the parent's await; the Ray task must
                    # be cancelled explicitly or it (and its sandbox) would keep
                    # running. Graceful cancel first so the runner's asyncio.run
                    # unwinds and its sandbox context manager tears down cleanly;
                    # force-kill only if it ignores the cancel.
                    try:
                        session_timeout = _session_timeout_for_sample(runner_config, sample_fields)
                        task_result = await self._wait_for_runner_task(
                            object_ref,
                            session_id=session_id,
                            session_timeout_seconds=session_timeout,
                            request_idle_timeout_seconds=runner_config.agent_request_idle_timeout_seconds,
                        )
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        await self._cancel_runner_task(object_ref, session_id)
                        raise
                else:
                    runner = self._inline_runners[runner_name]
                    task_result = await runner(
                        raw_prompt=raw_prompt,
                        session=session,
                        sample_index=sample_index,
                        **({"tools_kwargs": tools_kwargs} if tools_kwargs is not None else {}),
                    )
                if task_result is None:
                    task_result = TaskResult()
                elif not isinstance(task_result, TaskResult):
                    raise TypeError(
                        f"Agent runner {runner_name!r} must return TaskResult or None, got {type(task_result).__name__}"
                    )
                session_trajectories = await self.gateway_manager.finalize_session(session_id)
                finalized_trajectory_count = len(session_trajectories)
                # Audit only: the full list the policy chose from, so the dump can
                # report what it discarded. Skipped entirely when logging is off.
                audit_candidates = list(session_trajectories) if run_dir is not None else []
                session_trajectories = await _select_session_trajectories(
                    session_id,
                    session_trajectories,
                    runner_config.trajectory_selection,
                    select_fn=select_fn,
                )
                dropped_trajectories: list[Trajectory] = []
                if audit_candidates:
                    # Matched on chain_id, not id(): a select function may return copies.
                    kept_chain_ids = {trajectory.chain_id for trajectory in session_trajectories}
                    dropped_trajectories = [
                        trajectory for trajectory in audit_candidates if trajectory.chain_id not in kept_chain_ids
                    ]
            except asyncio.CancelledError:
                # Parent shutdown/cancellation must not leave the Gateway route
                # and actor-owned session live after the runner task is gone.
                try:
                    await asyncio.shield(self.gateway_manager.abort_session(session_id))
                except Exception:
                    logger.exception("session %s: Gateway abort failed during parent cancellation", session_id)
                raise
            except Exception:
                logger.exception("session %s failed (runner=%s); aborting session", session_id, runner_name)
                await self.gateway_manager.abort_session(session_id)
                raise

            # Make the Runner's canonical result visible to postprocessors before
            # they filter or reorder trajectories.  These fields are the
            # Framework-owned trajectory representation of the session result;
            # scorer metadata remains a separate Worker output channel.
            task_metrics = {} if task_result.accuracy is None else {"acc": task_result.accuracy}
            if session_trajectories:
                session_trajectories = [
                    replace(
                        trajectory,
                        finished=task_result.finished,
                        reward_score=task_result.reward,
                        reward_metrics=dict(task_metrics),
                    )
                    for trajectory in session_trajectories
                ]

            if self._trajectory_postprocessor is not None:
                session_trajectories = await self._apply_trajectory_postprocessor(session_trajectories, task_result)

            if not session_trajectories:
                # A selector that dropped everything still leaves an audit trail.
                if dropped_trajectories:
                    await asyncio.to_thread(self._dump_trajectories, run_dir, session_id, [], dropped_trajectories)
                session_trace.finish(
                    runner_name=runner_name,
                    status="empty",
                    trajectories=[],
                    task_result=task_result,
                    finalized_trajectory_count=finalized_trajectory_count,
                )
                return session_trajectories, sample_fields

            annotations, reward_source = await self._select_reward_source(
                session_trajectories,
                sample_fields,
                task_result,
            )

            if annotations is None:
                logger.info("session %s: Framework produced no reward; rm_scores remain zero", session_id)
                result_trajectories = session_trajectories
            else:
                logger.info("session %s: scored via %s", session_id, reward_source)
                result_trajectories = [
                    replace(
                        traj,
                        finished=task_result.finished,
                        reward_score=score,
                        reward_metrics=extra if reward_source == "reward_loop_worker" else dict(task_metrics),
                    )
                    for traj, (score, extra) in zip(session_trajectories, annotations, strict=True)
                ]

            result_trajectories = _attach_runner_reward_info(result_trajectories, task_result)
            result_trajectories = self._annotate_repetition(session_id, result_trajectories)

            self._log_trajectory_summary(session_id, result_trajectories)
            if run_dir is not None:
                await asyncio.to_thread(
                    self._dump_trajectories,
                    run_dir,
                    session_id,
                    result_trajectories,
                    dropped_trajectories,
                )
            session_trace.finish(
                runner_name=runner_name,
                status="success",
                trajectories=result_trajectories,
                reward_source=reward_source,
                finished=result_trajectories[0].finished if result_trajectories else None,
                task_result=task_result,
                finalized_trajectory_count=finalized_trajectory_count,
            )
            return result_trajectories, sample_fields

    async def _wait_for_runner_task(
        self,
        object_ref,
        *,
        session_id: str,
        session_timeout_seconds: float | None,
        request_idle_timeout_seconds: float | None,
    ) -> object:
        """Wait for a Ray runner with separate wall and external-request idle budgets."""
        if session_timeout_seconds is None and request_idle_timeout_seconds is None:
            return await object_ref

        runner_wait_task = asyncio.ensure_future(asyncio.shield(object_ref))
        started_at = time.monotonic()
        try:
            while not runner_wait_task.done():
                remaining_wall = (
                    session_timeout_seconds - (time.monotonic() - started_at)
                    if session_timeout_seconds is not None
                    else None
                )
                if remaining_wall is not None and remaining_wall <= 0:
                    raise asyncio.TimeoutError(f"session exceeded wall timeout of {session_timeout_seconds:.1f}s")

                wait_seconds = self._RUNNER_ACTIVITY_POLL_SECONDS
                if remaining_wall is not None:
                    wait_seconds = min(wait_seconds, remaining_wall)
                if request_idle_timeout_seconds is not None:
                    wait_seconds = min(wait_seconds, request_idle_timeout_seconds)
                done, _ = await asyncio.wait({runner_wait_task}, timeout=wait_seconds)
                if done:
                    break

                if request_idle_timeout_seconds is None:
                    continue
                get_session_state = getattr(self.gateway_manager, "get_session_state", None)
                if get_session_state is None or getattr(self.gateway_manager, "supports_session_state", True) is False:
                    # Managers without live-session routing (for example
                    # multi-policy or test doubles) still keep the wall timeout.
                    continue
                try:
                    state = await get_session_state(session_id)
                except Exception:
                    logger.warning("session %s: failed to inspect request-idle state", session_id, exc_info=True)
                    continue
                if "in_flight_requests" not in state:
                    # Tree/non-linear sessions do not publish activity state;
                    # stop polling and let the wall timeout bound the wait.
                    request_idle_timeout_seconds = None
                    continue
                if runner_wait_task.done() or int(state.get("in_flight_requests", 0)) > 0:
                    continue
                if state.get("agent_finished"):
                    continue
                idle_seconds = state.get("awaiting_external_followup_seconds")
                if not state.get("awaiting_external_followup") or idle_seconds is None:
                    continue
                idle_seconds = float(idle_seconds)
                if idle_seconds >= request_idle_timeout_seconds:
                    raise AgentRequestTimeout(
                        idle_seconds=idle_seconds,
                        pending_tool_call_ids=[str(value) for value in state.get("pending_tool_call_ids", [])],
                    )

            return await runner_wait_task
        finally:
            if not runner_wait_task.done():
                runner_wait_task.cancel()

    async def _cancel_runner_task(self, object_ref, session_id: str) -> None:
        """Cancel a dispatched runner Ray task after its session timed out.

        Graceful cancel (``force=False``) lets the worker's ``asyncio.run`` raise
        ``CancelledError`` and unwind, so runner-side cleanup (e.g. the task's
        sandbox context manager) runs. If the task is still pending after a short
        grace period, force-kill it: correctness of the batch (freeing the worker
        and its resources) beats the risk of skipping graceful teardown.
        """
        try:
            ray.cancel(object_ref)
        except Exception:
            logger.exception("session %s: ray.cancel failed for runner task", session_id)
            return
        try:
            await asyncio.wait_for(object_ref, timeout=self._RUNNER_CANCEL_GRACE_SECONDS)
        except asyncio.TimeoutError:
            logger.warning(
                "session %s: runner task ignored graceful cancel after %ss; force-killing",
                session_id,
                self._RUNNER_CANCEL_GRACE_SECONDS,
            )
            try:
                ray.cancel(object_ref, force=True)
            except Exception:
                logger.exception("session %s: force ray.cancel failed", session_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            # Task terminated while being cancelled (e.g. TaskCancelledError);
            # that is the expected outcome.
            pass

    async def _select_reward_source(
        self,
        session_trajectories: list[Trajectory],
        sample_fields: dict[str, object],
        task_result: TaskResult,
    ) -> tuple[list[tuple[float, dict[str, object]]] | None, str | None]:
        """Select the final reward source for a finalized session.

        Custom reward workers take precedence, followed by a non-None runner
        reward and then RewardLoopWorker scoring. Returns ``(annotations,
        source)``; both are ``None`` when no reward source is available.
        """
        if self.reward_loop_worker_handles and self._custom_reward_function_configured:
            annotations = await self._score_trajectories(
                session_trajectories,
                sample_fields,
                task_result,
            )
            reward_source = "reward_loop_worker"
        elif task_result.reward is not None:
            annotations = [(float(task_result.reward), {}) for _ in session_trajectories]
            reward_source = "agent_runner"
        elif self.reward_loop_worker_handles:
            annotations = await self._score_trajectories(session_trajectories, sample_fields, task_result)
            reward_source = "reward_loop_worker"
        else:
            annotations = None
            reward_source = None
        return annotations, reward_source

    def _annotate_repetition(self, session_id: str, trajectories: list[Trajectory]) -> list[Trajectory]:
        """Stamp repetition hits on every trajectory of a session.

        Runs after scoring so the verdict sits next to the reward it may
        override: ``extra_fields["repetition_hit_segments"]`` lists the
        generation spans that trip the n-gram rule (projected to
        ``repetition_mask`` at TQ write time), and with ``zero_reward`` any hit
        forces ``reward_score`` to 0. Detection is per trajectory, but the
        reward override is session-wide because the runner posted one reward
        for the whole session. Disabled config leaves trajectories untouched.
        """
        cfg = self._repetition_detect
        if not cfg["enable"]:
            return trajectories
        hits_by_index = [_repetition_hit_segments(traj, cfg) for traj in trajectories]
        session_hit = any(hits_by_index)
        annotated: list[Trajectory] = []
        for traj, hits in zip(trajectories, hits_by_index, strict=True):
            extra_fields = dict(traj.extra_fields or {})
            extra_fields["repetition_hit_segments"] = list(hits)
            extra_fields["repetition_hit"] = bool(hits)
            reward_score = traj.reward_score
            if session_hit and cfg["zero_reward"]:
                extra_fields["repetition_original_reward"] = reward_score
                extra_fields["repetition_zeroed_reward"] = True
                reward_score = 0.0
            annotated.append(replace(traj, reward_score=reward_score, extra_fields=extra_fields))
        if session_hit:
            logger.warning(
                "session %s: repetition detected in generation spans %s (ngram=%d window=%d min_repeat=%d); %s",
                session_id,
                hits_by_index,
                int(cfg["ngram_size"]),
                int(cfg["window_size"]),
                int(cfg["min_repeat"]),
                "reward forced to 0" if cfg["zero_reward"] else "reward kept",
            )
        return annotated

    def _log_trajectory_summary(self, session_id: str, trajectories: list[Trajectory]) -> None:
        """Log a per-session trajectory summary -- the info the task layer can't emit,
        since trajectories exist only after the session finalizes."""
        lines = [f"session {session_id}: {len(trajectories)} trajectory(ies)"]
        for i, traj in enumerate(trajectories):
            model_tokens = sum(traj.response_mask) if traj.response_mask else 0
            finished = traj.finished
            extra = traj.extra_fields or {}
            reason = extra.get("materialization_reason")
            lines.append(
                f"  [{i}] turns={traj.num_turns} prompt_tokens={len(traj.prompt_ids)} "
                f"response_tokens={len(traj.response_ids)} model_tokens={model_tokens} "
                f"finished={finished} "
                f"logprobs={'yes' if traj.response_logprobs else 'no'} "
                f"experts={'yes' if traj.routed_experts is not None else 'no'} "
                f"reward_score={traj.reward_score} reward_metrics={traj.reward_metrics}"
                + (f" materialization_reason={reason}" if reason else "")
            )
            if extra.get("num_coalesced_requests") or extra.get("rollback_count"):
                lines[-1] += (
                    f" coalesced_waiters={extra.get('num_coalesced_requests', 0)}"
                    f" rollback_count={extra.get('rollback_count', 0)}"
                    f" rollback_dropped_trainable_tokens={extra.get('rollback_dropped_trainable_tokens_total', 0)}"
                )
        logger.info("\n".join(lines))

    def _dump_trajectories(
        self,
        run_dir: Path,
        session_id: str,
        trajectories: list[Trajectory],
        dropped_trajectories: list[Trajectory] | None = None,
    ) -> None:
        """Persist finalized trajectories next to ``task.log``.

        Split by cost: a small human-readable summary (reward, turns, lengths) is written
        to ``trajectory.json``; the bulky per-token arrays (ids / mask / logprobs) go to a
        compressed ``trajectory.npz``. The arrays serialize at C speed and compress well
        (token ids repeat, the mask is runs of 0/1), so this is far smaller and faster than
        the old indented-JSON dump -- which matters most on a network / HDFS log_dir.

        Discarded trajectories go to ``dropped_trajectory.*`` in the same shape, so a
        chain the policy dropped stays inspectable.

        Runs off the event loop (caller wraps this in ``asyncio.to_thread``) and is
        best-effort: an IO / serialization error is logged but never aborts the rollout.
        """
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            if trajectories:
                self._write_trajectory_group(run_dir, session_id, "trajectory", trajectories)
            if dropped_trajectories:
                self._write_trajectory_group(run_dir, session_id, "dropped_trajectory", dropped_trajectories)
        except Exception:
            logger.exception("session %s: failed to write trajectory dump under %s", session_id, run_dir)

    def _write_trajectory_group(
        self,
        run_dir: Path,
        session_id: str,
        stem: str,
        trajectories: list[Trajectory],
    ) -> None:
        """Write one ``<stem>.json`` summary plus its ``<stem>.npz`` token arrays."""
        meta = {
            "session_id": session_id,
            "num_trajectories": len(trajectories),
            "trajectories": [self._trajectory_meta(traj) for traj in trajectories],
        }
        (run_dir / f"{stem}.json").write_text(
            json.dumps(meta, ensure_ascii=False, separators=(",", ":"), default=_json_default),
            encoding="utf-8",
        )
        arrays: dict[str, np.ndarray] = {}
        for i, traj in enumerate(trajectories):
            arrays[f"traj{i}_prompt_ids"] = np.asarray(traj.prompt_ids, dtype=np.int32)
            arrays[f"traj{i}_response_ids"] = np.asarray(traj.response_ids, dtype=np.int32)
            arrays[f"traj{i}_response_mask"] = np.asarray(traj.response_mask, dtype=np.int8)
            arrays[f"traj{i}_generation_spans"] = np.asarray(
                traj.generation_spans,
                dtype=np.int64,
            ).reshape((len(traj.generation_spans), 2))
            if traj.response_logprobs is not None:
                arrays[f"traj{i}_response_logprobs"] = np.asarray(traj.response_logprobs, dtype=np.float32)

        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        (run_dir / f"{stem}.npz").write_bytes(buf.getvalue())

    def _trajectory_meta(self, traj: Trajectory) -> dict[str, object]:
        """Small, human-readable per-trajectory summary; the token arrays live in the npz."""
        extra = traj.extra_fields or {}
        return {
            "num_turns": traj.num_turns,
            "finished": traj.finished,
            "reward_score": traj.reward_score,
            "reward_metrics": dict(traj.reward_metrics),
            "num_coalesced_requests": extra.get("num_coalesced_requests"),
            "rollback_count": extra.get("rollback_count"),
            "rollback_dropped_trainable_tokens_total": extra.get("rollback_dropped_trainable_tokens_total"),
            "materialization_reason": extra.get("materialization_reason"),
            "prompt_len": len(traj.prompt_ids),
            "response_len": len(traj.response_ids),
            "model_token_count": sum(traj.response_mask) if traj.response_mask else 0,
            "generation_spans": [list(span) for span in traj.generation_spans],
            "has_routed_experts": traj.routed_experts is not None,
            "has_logprobs": traj.response_logprobs is not None,
            "has_topk_logprobs": traj.response_topk_ids is not None,
        }

    async def _score_trajectories(
        self,
        session_trajectories: list[Trajectory],
        sample_fields: dict[str, object],
        task_result: TaskResult,
    ) -> list[tuple[float, dict[str, object]]]:
        """Score the session's final trajectory and broadcast (score, extra_info) to all.

        Mirrors AgentLoopWorkerTQ._agent_loop_postprocess
        (verl/trainer/main_ppo_sync.py:353-396): only the final trajectory (the
        session's last interaction segment) is dispatched to RewardLoopWorker.
        The runner payload is available under ``extra_info.runner_reward_info``;
        the Worker's score + reward_extra_info are then broadcast to every
        trajectory in the session. Subclasses can override this method to
        implement custom session-to-trajectory scoring policies.
        """
        assert self.reward_loop_worker_handles is not None
        assert session_trajectories, "expected non-empty session_trajectories"

        final_trajectory = session_trajectories[-1]
        data = _trajectory_to_reward_dataproto(final_trajectory, sample_fields, task_result)
        worker = random.choice(self.reward_loop_worker_handles)
        result = await worker.compute_score.remote(data)

        if not isinstance(result, dict) or "reward_score" not in result:
            raise ValueError(
                f"RewardLoopWorker result missing 'reward_score' key or invalid for uid={sample_fields.get('uid')}"
            )
        score = float(result["reward_score"])
        if not np.isfinite(score):
            raise ValueError("RewardLoopWorker reward_score must be finite")
        extra = result.get("reward_extra_info")
        if extra is None:
            extra = {}
        if not isinstance(extra, dict):
            raise ValueError("RewardLoopWorker reward_extra_info must be a dict")
        for key in extra:
            if not isinstance(key, str):
                raise ValueError("RewardLoopWorker reward_extra_info keys must be strings")
            if key == "reward":
                raise ValueError("RewardLoopWorker reward_extra_info key 'reward' is reserved")
        # Each trajectory needs its own dict: downstream code merges into it.
        return [(score, dict(extra)) for _ in session_trajectories]

    def _extract_sample_fields(self, *, prompts: TensorDict, sample_index: int) -> dict[str, object]:
        sample_fields = {}
        for key, value in prompts.items():
            if isinstance(value, torch.Tensor):
                sample_fields[key] = value if value.ndim == 0 else value[sample_index]
            elif isinstance(value, NonTensorStack):
                sample_fields[key] = tu.get(prompts, key)[sample_index]
            else:
                assert isinstance(value, NonTensorData)
                sample_fields[key] = value.data
        return sample_fields

    async def _write_session_trajectories_to_tq(
        self,
        *,
        uid: str,
        session_index: int,
        trajectories: list[Trajectory],
        sample_fields: dict[str, object],
        global_steps: int | None,
        partition_id: str,
    ) -> None:
        keys = []
        fields = []
        tags = []
        for index, trajectory in enumerate(trajectories):
            field, tag = self._trajectory_to_tq_field_and_tag(
                trajectory=trajectory,
                sample_fields=sample_fields,
                session_index=session_index,
                global_steps=global_steps,
                uid=uid,
            )
            keys.append(f"{uid}_{session_index}_{index}")
            fields.append(field)
            tags.append(tag)

        await tq.async_kv_batch_put(
            keys=keys,
            fields=_list_of_tq_fields_to_tensordict(fields),
            tags=tags,
            partition_id=partition_id,
        )

    def _trajectory_to_tq_field_and_tag(
        self,
        *,
        trajectory: Trajectory,
        sample_fields: dict[str, object],
        session_index: int,
        global_steps: int | None,
        uid: str,
    ) -> tuple[dict[str, object], dict[str, object]]:
        prompts = torch.tensor(trajectory.prompt_ids, dtype=torch.long)
        responses = torch.tensor(trajectory.response_ids, dtype=torch.long)
        source_response_mask = torch.tensor(trajectory.response_mask, dtype=torch.long)
        finished = trajectory.finished
        if finished is not None and type(finished) is not bool:
            raise ValueError("Trajectory.finished must be a bool or None")
        response_mask = (
            torch.zeros_like(source_response_mask)
            if self._mask_unfinished_episode and finished is False
            else source_response_mask
        )
        input_ids = torch.cat([prompts, responses], dim=0)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        mm_processor_kwargs = trajectory.extra_fields.get("mm_processor_kwargs")
        if mm_processor_kwargs is not None and not isinstance(mm_processor_kwargs, dict):
            raise ValueError("trajectory extra_fields.mm_processor_kwargs must be a dict or null")
        processor = self._resolve_processor(trajectory)
        multi_modal_inputs = compute_multi_modal_inputs(
            processor,
            input_ids.unsqueeze(0),
            trajectory.multi_modal_data,
            mm_processor_kwargs,
        )
        if processor is None:
            position_ids = compute_position_id_with_mask(attention_mask.unsqueeze(0)).squeeze(0)
        else:
            position_ids = compute_position_ids(
                processor,
                input_ids.unsqueeze(0),
                attention_mask.unsqueeze(0),
                multi_modal_inputs,
            ).squeeze(0)

        field: dict[str, object] = {
            "prompts": prompts,
            "responses": responses,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "multi_modal_inputs": multi_modal_inputs,
        }
        prompt_len = prompts.size(0)
        response_len = responses.size(0)

        if trajectory.response_logprobs is not None:
            field["rollout_log_probs"] = torch.tensor(trajectory.response_logprobs, dtype=torch.float32)
        aligned_topk = _align_rollout_topk(
            trajectory,
            prompt_len=prompt_len,
            response_len=response_len,
        )
        if aligned_topk is not None:
            rollout_topk_ids, rollout_topk_log_probs, rollout_support_complete = aligned_topk
            field["rollout_topk_ids"] = rollout_topk_ids
            field["rollout_topk_log_probs"] = rollout_topk_log_probs
            if rollout_support_complete is not None:
                field["rollout_support_complete"] = rollout_support_complete
        if trajectory.routed_experts is not None:
            aligned_experts = _align_routed_experts(trajectory.routed_experts, input_ids.size(0))
            if aligned_experts is not None:
                field["routed_experts"] = aligned_experts
        rm_scores = torch.zeros_like(responses, dtype=torch.float32)
        if trajectory.reward_score is not None and responses.numel() > 0:
            rm_scores[-1] = float(trajectory.reward_score)
        field["rm_scores"] = rm_scores

        field["extra_fields"] = {
            **trajectory.extra_fields,
            "reward_extra_info": dict(trajectory.reward_metrics),
        }
        # Framework-owned masks must win over same-named Gateway extra fields.
        field["response_mask"] = response_mask
        field["loss_mask"] = response_mask
        field.pop("multi_modal_data", None)
        for key in (
            "uid",
            "raw_prompt",
            "data_source",
            "reward_model",
            "extra_info",
            "tools_kwargs",
            "agent_name",
        ):
            if key in sample_fields:
                field[key] = sample_fields[key]
        field["session_id"] = session_index
        field["global_steps"] = global_steps
        field["num_turns"] = torch.tensor(int(trajectory.num_turns), dtype=torch.long)

        # The gateway reports the weight versions a trajectory spanned. Fall back to
        # the dataloader step only when absent (backends that report no version):
        # the trainer casts these tags with dtype=int, so None must not reach it.
        min_global_steps = trajectory.extra_fields.get("min_global_steps", global_steps)
        max_global_steps = trajectory.extra_fields.get("max_global_steps", global_steps)
        tag = {
            "global_steps": global_steps,
            "min_global_steps": global_steps if min_global_steps is None else min_global_steps,
            "max_global_steps": global_steps if max_global_steps is None else max_global_steps,
            "status": "success",
            "prompt_len": prompt_len,
            "response_len": response_len,
            "seq_len": prompt_len + response_len,
            "uid": uid,
        }
        materialization_reason = trajectory.extra_fields.get("materialization_reason")
        if materialization_reason is not None:
            tag["materialization_reason"] = materialization_reason
        repetition_cfg = getattr(self, "_repetition_detect", None)
        if repetition_cfg is not None and repetition_cfg.get("enable"):
            repetition_mask, repetition_alignment, repetition_segments = _repetition_mask(trajectory)
            repetition_extra = trajectory.extra_fields if isinstance(trajectory.extra_fields, dict) else {}
            field["repetition_mask"] = repetition_mask
            tag["repetition_alignment"] = repetition_alignment
            tag["repetition_segment_count"] = repetition_segments
            tag["repetition_hit"] = int(bool(repetition_extra.get("repetition_hit")))
            tag["repetition_zeroed_reward"] = int(bool(repetition_extra.get("repetition_zeroed_reward")))
        # Subclass tags may add routing metadata but never replace the
        # framework-owned fields above.
        for key, value in self._extra_tags(trajectory).items():
            tag.setdefault(key, value)
        return field, tag

    def _resolve_processor(self, trajectory: Trajectory):
        """Return the multimodal processor for a trajectory.

        The single-agent reference path has one processor. Subclasses that serve
        several policies may resolve it from trajectory metadata instead.
        """
        return self._processor

    def _extra_tags(self, trajectory: Trajectory) -> dict[str, object]:
        """Return additional TransferQueue tags for a trajectory.

        Defaults to none. Subclasses may add routing metadata (for example the
        policy that generated the trajectory); keys already present in the tag
        are not overwritten.
        """
        return {}
