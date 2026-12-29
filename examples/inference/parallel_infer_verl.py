"""Parallel agent inference over a verl-launched engine and agent framework.

Same job as ``parallel_infer_api.py`` (run each row's task, report a score), but verl
brings the engine up and rollouts flow through the agent framework adapter and
TransferQueue (TQ):

    verl LLMServerManager (vLLM / SGLang)
    ->  AgentFrameworkRolloutAdapter.generate_sequences   (fire-and-forget -> TQ)
          ->  Gateway sessions (per-session OpenAI-compatible endpoints)
          ->  uni_agent.framework.task_runner.run_task  ->  uni_agent task
    ->  per-trajectory records written to TransferQueue

The per-sample score is the trainer's own ``rm_scores`` read back from TQ: ``run_task``
returns a typed task result, and the framework writes its reward as ``reward_score`` --
no external reward model. Fan-out is ``rollout.n`` (``--n``),
with no resolved/wrong-answer/timeout bucketing (just mean ``rm_scores``).

Example (single node, 4-way tensor parallel)::

    python examples/inference/parallel_infer_verl.py \
        --data-path ~/data/swe_agent/swe_bench_verified.parquet \
        --model-path ~/models/Qwen3-Coder-30B-A3B-Instruct \
        --tool-parser qwen3_coder --tensor-parallel-size 4 \
        --task-config examples/quickstart/inference/task_config_react.yaml --limit 8

``--task-config`` is required (same YAML shape as ``parallel_infer_api.py``); the policy
endpoint is the gateway session, bound by the runner, not a flag.
"""

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import ray
from datasets import load_dataset
from omegaconf import OmegaConf

import verl

try:
    import transfer_queue as tq
except ImportError:  # fall back to verl's shim (mock raises a clear error if TQ is missing)
    from verl.utils.transferqueue_utils import tq

from uni_agent.framework.entry import AgentFrameworkRolloutAdapter
from uni_agent.tasks import TaskConfigResolver
from verl.utils import tensordict_utils as tu
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.rollout.replica import get_rollout_replica_class

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


GLOBAL_CONCURRENCY = int(os.getenv("GLOBAL_CONCURRENCY", 128))
PARTITION_ID = "val"

DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.9
DEFAULT_RESPONSE_LENGTH = 65536
DEFAULT_PROMPT_LENGTH = 4096

_SERVE_CFG_FILENAME = "verl_serve_config.json"

_SERVE_DTYPE_MAP: dict[str, str] = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "fp32": "float32",
    "float32": "float32",
}

_ALLOWED_SIDECAR_ENV_KEYS: frozenset[str] = frozenset(
    {
        "VLLM_USE_DEEP_GEMM_E8M0",
        "SGLANG_FP8_IGNORED_LAYERS",
    }
)

_ALLOWED_VLLM_WORKER_EXTENSION_CLS: frozenset[str] = frozenset(
    {
        "verl.workers.rollout.vllm_rollout.vllm_async_server.vLLMColocateWorkerExtension",
        "verl.workers.rollout.vllm.vllm_async_server.vLLMColocateWorkerExtension",
        "verl.workers.rollout.vllm_rollout.utils.vLLMColocateWorkerExtension",
        "verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension",
    }
)

_ALLOWED_SGLANG_CUSTOM_WEIGHT_LOADERS: frozenset[str] = frozenset(
    {
        "verl.workers.rollout.sglang_rollout.delta_loader.apply_delta",
        "verl.workers.rollout.sglang.utils.delta_loader.apply_delta",
        "verl.workers.rollout.sglang.patch.quant_refit_patch.load_and_reprocess",
        "verl.workers.rollout.sglang_rollout.patch.quant_refit_patch.load_and_reprocess",
    }
)

_DEEP_GEMM_BACKEND_KEYS: frozenset[str] = frozenset(
    {
        "linear_backend",
        "moe_backend",
        "fp8_gemm_runner_backend",
        "moe_runner_backend",
    }
)


@dataclass(frozen=True)
class _VerlServeConfig:
    engine_kwargs: dict[str, object]
    recommended_env: dict[str, str]
    recommended_env_by_arch: dict[str, dict[str, str]] = field(default_factory=dict)
    non_quant_dtype: str | None = None

    @property
    def has_env_recommendations(self) -> bool:
        return bool(self.recommended_env or self.recommended_env_by_arch)


@dataclass(frozen=True)
class _RolloutWorkerProbe:
    arch_by_node: dict[str, str | None] = field(default_factory=dict)
    worker_env: dict[str, str | None] = field(default_factory=dict)
    is_rocm: bool = False
    probed_worker: bool = False


@dataclass(frozen=True)
class _ResolvedServeRuntime:
    rollout_env: dict[str, str] = field(default_factory=dict)
    rollout_env_by_node: dict[str, dict[str, str]] = field(default_factory=dict)
    is_rocm: bool = False


def _rule(text: str = "", width: int = 50, ch: str = "-") -> str:
    """A centered-title horizontal rule."""
    if not text:
        return ch * width
    pad = max(0, width - len(text) - 2)
    return f"{ch * (pad // 2)} {text} {ch * (pad - pad // 2)}"


def _parse_json_object(value: str, *, error_message: str | None = None) -> dict[str, object]:
    """Parse one CLI JSON object."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(error_message or f"invalid JSON object: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError(error_message or "expected a JSON object")
    return parsed


def _resolve_parallelism(args: argparse.Namespace) -> tuple[int, int, int]:
    """Resolve and validate ``(tensor_parallel_size, data_parallel_size, expert_parallel_size)``."""
    engine = str(getattr(args, "engine", "vllm"))
    nnodes = int(getattr(args, "nnodes", 1))
    n_gpus_per_node = int(getattr(args, "n_gpus_per_node", 8))
    tp_size = int(getattr(args, "tensor_parallel_size", 1))
    ep_size = int(getattr(args, "expert_parallel_size", 1))
    raw_dp = getattr(args, "data_parallel_size", None)

    if nnodes < 1:
        raise ValueError(f"--nnodes must be >= 1, got {nnodes}")
    if n_gpus_per_node < 1:
        raise ValueError(f"--n-gpus-per-node must be >= 1, got {n_gpus_per_node}")
    if tp_size < 1:
        raise ValueError(f"--tensor-parallel-size must be >= 1, got {tp_size}")
    if ep_size < 1:
        raise ValueError(f"--expert-parallel-size must be >= 1, got {ep_size}")

    if raw_dp is None:
        if ep_size > 1:
            if ep_size % tp_size != 0:
                raise ValueError(
                    f"--expert-parallel-size ({ep_size}) must be divisible by --tensor-parallel-size ({tp_size})"
                )
            dp_size = ep_size // tp_size
        else:
            dp_size = 1
    else:
        dp_size = int(raw_dp)
        if dp_size < 1:
            raise ValueError(f"--data-parallel-size must be >= 1, got {dp_size}")
        if ep_size > 1 and ep_size != tp_size * dp_size:
            raise ValueError(
                f"--expert-parallel-size ({ep_size}) must equal "
                f"--tensor-parallel-size ({tp_size}) * --data-parallel-size ({dp_size})"
            )

    total_gpus = nnodes * n_gpus_per_node
    replica_gpus = tp_size * dp_size
    if replica_gpus > total_gpus:
        raise ValueError(
            f"Replica world size tp * dp ({tp_size} * {dp_size} = {replica_gpus}) exceeds total GPUs "
            f"nnodes * n_gpus_per_node ({nnodes} * {n_gpus_per_node} = {total_gpus})"
        )
    if total_gpus % replica_gpus != 0:
        raise ValueError(
            f"Total GPUs nnodes * n_gpus_per_node ({nnodes} * {n_gpus_per_node} = {total_gpus}) must be divisible "
            f"by replica world size tp * dp ({tp_size} * {dp_size} = {replica_gpus})"
        )
    if replica_gpus <= n_gpus_per_node and n_gpus_per_node % replica_gpus != 0:
        raise ValueError(
            f"--n-gpus-per-node ({n_gpus_per_node}) must be divisible by single-node replica world size "
            f"tp * dp ({tp_size} * {dp_size} = {replica_gpus}) so all replicas pack onto nodes"
        )
    if replica_gpus > n_gpus_per_node and replica_gpus % n_gpus_per_node != 0:
        raise ValueError(
            f"Multi-node replica world size tp * dp ({replica_gpus}) must be a multiple of "
            f"--n-gpus-per-node ({n_gpus_per_node})"
        )
    if engine == "vllm":
        if dp_size > 1 and replica_gpus > n_gpus_per_node:
            raise ValueError(
                f"Multi-node vLLM data/expert parallelism (tp * dp = {tp_size} * {dp_size} = {replica_gpus} > "
                f"--n-gpus-per-node={n_gpus_per_node}) is not supported because verl's vLLMHttpServer "
                "node-0 launch conflicts with remote headless DP peers; use single-node vLLM DP/EP, "
                "multi-node vLLM TP (--dp 1), or --engine sglang for multi-node DP/EP"
            )
        if (n_gpus_per_node >= tp_size or dp_size > 1) and min(n_gpus_per_node, replica_gpus) % tp_size != 0:
            raise ValueError(
                f"Per-node replica GPUs ({min(n_gpus_per_node, replica_gpus)}) must be divisible by "
                f"--tensor-parallel-size ({tp_size})"
            )
        if tp_size > n_gpus_per_node and tp_size % n_gpus_per_node != 0:
            raise ValueError(
                f"Multi-node --tensor-parallel-size ({tp_size}) must be a multiple of "
                f"--n-gpus-per-node ({n_gpus_per_node})"
            )
    return tp_size, dp_size, ep_size


def _validate_sglang_dp_attention_kwargs(
    engine: str,
    dp_size: int,
    *kwargs_layers: Mapping[str, object] | None,
) -> None:
    """Reject ``enable_dp_attention=False`` when SGLang folds ``dp_size > 1`` into ``infer_tp = tp * dp``."""
    if engine != "sglang" or dp_size <= 1:
        return
    effective: object = True
    for layer in kwargs_layers:
        if layer and "enable_dp_attention" in layer:
            effective = layer["enable_dp_attention"]
    if not isinstance(effective, bool) or not effective:
        raise ValueError(
            "SGLang with data_parallel_size > 1 requires enable_dp_attention=True because verl launches "
            "SGLang with folded tp_size = tp * dp"
        )


def _is_rocm_runtime() -> bool:
    """Return True when the local PyTorch runtime targets ROCm/HIP."""
    try:
        import torch
    except ImportError:
        return False
    return getattr(getattr(torch, "version", None), "hip", None) is not None


def _has_deep_gemm_backend(engine_kwargs: Mapping[str, object]) -> bool:
    return any(key in _DEEP_GEMM_BACKEND_KEYS and val == "deep_gemm" for key, val in engine_kwargs.items())


def _strip_deep_gemm_for_rocm(engine_kwargs: Mapping[str, object], *, is_rocm: bool) -> dict[str, object]:
    """Skip auto-applying sidecar ``deep_gemm`` backend defaults on ROCm."""
    if not is_rocm:
        return dict(engine_kwargs)
    return {
        key: val for key, val in engine_kwargs.items() if not (key in _DEEP_GEMM_BACKEND_KEYS and val == "deep_gemm")
    }


def _reject_hydra_or_interpolation(value: object, *, source: str) -> None:
    """Recursively reject Hydra instantiation keys (``_*``) and OmegaConf ``${...}`` interpolations."""
    if isinstance(value, Mapping):
        for key, subval in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Expected string keys in {source}")
            if key.startswith("_") or "${" in key:
                raise ValueError(
                    f"Disallowed Hydra/private key {key!r} in {source}; pass custom options via --engine-kwargs"
                )
            _reject_hydra_or_interpolation(subval, source=source)
    elif isinstance(value, list):
        for item in value:
            _reject_hydra_or_interpolation(item, source=source)
    elif isinstance(value, str):
        if "${" in value:
            raise ValueError(f"Disallowed OmegaConf interpolation in {source}; pass custom options via --engine-kwargs")


def _validate_sidecar_engine_kwargs(
    raw_kwargs: Mapping[str, object],
    *,
    engine: str,
    source: str,
) -> dict[str, object]:
    """Validate sidecar ``engine_kwargs`` against a strict schema allowlist before Hydra instantiation."""
    _reject_hydra_or_interpolation(raw_kwargs, source=source)
    sanitized: dict[str, object] = {}

    if engine == "vllm":
        for key, val in raw_kwargs.items():
            if key in ("linear_backend", "moe_backend"):
                if not isinstance(val, str) or not val:
                    raise ValueError(f"Expected non-empty string for sidecar engine_kwargs[{key!r}] in {source}")
                sanitized[key] = val
            elif key == "compilation_config":
                if not isinstance(val, dict):
                    raise ValueError(f"Expected object for sidecar engine_kwargs['compilation_config'] in {source}")
                extra_keys = set(val.keys()) - {"cudagraph_mode"}
                if extra_keys:
                    raise ValueError(
                        f"Unsupported sidecar compilation_config key(s) {sorted(extra_keys)!r} in {source}; "
                        "pass custom compilation_config via --engine-kwargs"
                    )
                comp_cfg: dict[str, str] = {}
                if "cudagraph_mode" in val:
                    cg_mode = val["cudagraph_mode"]
                    if not isinstance(cg_mode, str) or not cg_mode:
                        raise ValueError(
                            f"Expected non-empty string for sidecar compilation_config['cudagraph_mode'] in {source}"
                        )
                    comp_cfg["cudagraph_mode"] = cg_mode
                sanitized[key] = comp_cfg
            elif key == "worker_extension_cls":
                if not isinstance(val, str) or val not in _ALLOWED_VLLM_WORKER_EXTENSION_CLS:
                    raise ValueError(f"Unsupported sidecar worker_extension_cls {val!r} in {source}")
                sanitized[key] = val
            else:
                raise ValueError(
                    f"Unsupported sidecar engine_kwargs key {key!r} for engine='vllm' in {source}; "
                    "pass custom options via --engine-kwargs"
                )
        return sanitized

    if engine == "sglang":
        for key, val in raw_kwargs.items():
            if key in ("fp8_gemm_runner_backend", "moe_runner_backend"):
                if not isinstance(val, str) or not val:
                    raise ValueError(f"Expected non-empty string for sidecar engine_kwargs[{key!r}] in {source}")
                sanitized[key] = val
            elif key == "enable_dp_attention":
                if not isinstance(val, bool):
                    raise ValueError(f"Expected boolean for sidecar engine_kwargs['enable_dp_attention'] in {source}")
                sanitized[key] = val
            elif key == "custom_weight_loader":
                if not isinstance(val, list) or any(
                    not isinstance(item, str) or item not in _ALLOWED_SGLANG_CUSTOM_WEIGHT_LOADERS for item in val
                ):
                    raise ValueError(f"Unsupported sidecar custom_weight_loader {val!r} in {source}")
                sanitized[key] = list(val)
            else:
                raise ValueError(
                    f"Unsupported sidecar engine_kwargs key {key!r} for engine='sglang' in {source}; "
                    "pass custom options via --engine-kwargs"
                )
        return sanitized

    if raw_kwargs:
        raise ValueError(f"Unsupported engine {engine!r} for sidecar engine_kwargs in {source}")
    return sanitized


def _validate_sidecar_env_map(raw_map: object, *, field_name: str, source: str) -> dict[str, str]:
    """Validate that sidecar environment maps contain only exporter-allowlisted serving keys."""
    if not isinstance(raw_map, dict):
        raise ValueError(f"Expected '{field_name}' object in {source}")
    validated: dict[str, str] = {}
    for key, val in raw_map.items():
        if not isinstance(key, str) or key not in _ALLOWED_SIDECAR_ENV_KEYS:
            raise ValueError(
                f"Unsupported environment variable key {key!r} in '{field_name}' of {source}; "
                f"allowed keys: {sorted(_ALLOWED_SIDECAR_ENV_KEYS)}"
            )
        if not isinstance(val, str):
            raise ValueError(f"Expected string value for {field_name}[{key!r}] in {source}")
        validated[key] = val
    return validated


def _looks_like_hf_repo_id(path_str: str) -> bool:
    """Return True when ``path_str`` looks like a Hugging Face Hub ``repo_id`` rather than a filesystem/URI path."""
    if not path_str or "://" in path_str:
        return False
    if path_str.startswith(("/", "./", "../", "~")) or path_str in (".", ".."):
        return False
    if os.path.isabs(path_str) or "\\" in path_str:
        return False
    parts = path_str.strip("/").split("/")
    return 1 <= len(parts) <= 2 and all(bool(part) and part not in (".", "..") for part in parts)


def _resolve_verl_serve_config_file(model_path: str) -> tuple[Path | None, str]:
    """Resolve ``verl_serve_config.json`` from a local directory, ``hdfs://`` path, or Hugging Face Hub ``repo_id``."""
    expanded = os.path.expanduser(model_path)

    if expanded.startswith("hdfs://"):
        remote_cfg = f"{expanded.rstrip('/')}/{_SERVE_CFG_FILENAME}"
        from verl.utils import fs as verl_fs

        if not verl_fs.exists(remote_cfg):
            return None, remote_cfg
        local_copy = Path(verl_fs.copy_to_local(remote_cfg))
        if local_copy.is_file():
            return local_copy, remote_cfg
        return None, remote_cfg

    local_candidate = Path(expanded)
    if local_candidate.exists():
        serve_cfg_path = local_candidate / _SERVE_CFG_FILENAME
        if serve_cfg_path.is_file():
            return serve_cfg_path, str(serve_cfg_path)
        return None, str(serve_cfg_path)

    if _looks_like_hf_repo_id(expanded):
        repo_id = expanded.strip("/")
        display_source = f"{repo_id}/{_SERVE_CFG_FILENAME}"
        try:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import (
                EntryNotFoundError,
                HfHubHTTPError,
                HFValidationError,
                RepositoryNotFoundError,
                RevisionNotFoundError,
            )
        except ImportError:
            return None, display_source

        try:
            downloaded = hf_hub_download(repo_id=repo_id, filename=_SERVE_CFG_FILENAME)
        except (
            EntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
            HFValidationError,
            HfHubHTTPError,
            OSError,
        ):
            return None, display_source
        downloaded_path = Path(downloaded)
        if downloaded_path.is_file():
            return downloaded_path, display_source
        return None, display_source

    serve_cfg_path = local_candidate / _SERVE_CFG_FILENAME
    return None, str(serve_cfg_path)


def _load_verl_serve_config(model_path: str, engine: str) -> _VerlServeConfig:
    """Load optional ``verl_serve_config.json`` emitted by verl offline quantized export."""
    serve_cfg_path, source_label = _resolve_verl_serve_config_file(model_path)
    if serve_cfg_path is None:
        return _VerlServeConfig(
            engine_kwargs={},
            recommended_env={},
            recommended_env_by_arch={},
            non_quant_dtype=None,
        )

    try:
        payload = json.loads(serve_cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {source_label}: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {source_label}")

    target_engine = payload.get("target_engine")
    if target_engine is not None and target_engine != engine:
        raise ValueError(f"{source_label} targets engine {target_engine!r}, which mismatches --engine={engine!r}")

    raw_kwargs = payload.get("engine_kwargs")
    if raw_kwargs is None:
        raw_kwargs = {}
    if not isinstance(raw_kwargs, dict):
        raise ValueError(f"Expected 'engine_kwargs' object in {source_label}")
    validated_kwargs = _validate_sidecar_engine_kwargs(
        raw_kwargs,
        engine=engine,
        source=source_label,
    )
    validated_kwargs = _strip_deep_gemm_for_rocm(validated_kwargs, is_rocm=_is_rocm_runtime())

    raw_env = payload.get("recommended_env")
    if raw_env is None:
        raw_env = {}
    validated_env = _validate_sidecar_env_map(raw_env, field_name="recommended_env", source=source_label)

    raw_env_by_arch = payload.get("recommended_env_by_arch")
    if raw_env_by_arch is None:
        raw_env_by_arch = {}
    if not isinstance(raw_env_by_arch, dict) or any(
        not isinstance(arch, str) or not isinstance(arch_env, dict) for arch, arch_env in raw_env_by_arch.items()
    ):
        raise ValueError(f"Expected 'recommended_env_by_arch' mapping of objects in {source_label}")
    validated_env_by_arch = {
        arch.strip().lower(): _validate_sidecar_env_map(
            arch_env,
            field_name=f"recommended_env_by_arch[{arch!r}]",
            source=source_label,
        )
        for arch, arch_env in raw_env_by_arch.items()
    }

    raw_dtype = payload.get("non_quant_dtype")
    non_quant_dtype: str | None = None
    if raw_dtype is not None:
        if not isinstance(raw_dtype, str) or raw_dtype.strip().lower() not in _SERVE_DTYPE_MAP:
            raise ValueError(f"Unsupported 'non_quant_dtype' {raw_dtype!r} in {source_label}")
        non_quant_dtype = _SERVE_DTYPE_MAP[raw_dtype.strip().lower()]

    return _VerlServeConfig(
        engine_kwargs=validated_kwargs,
        recommended_env=validated_env,
        recommended_env_by_arch=validated_env_by_arch,
        non_quant_dtype=non_quant_dtype,
    )


def _read_ray_job_submission_env(allowed_keys: frozenset[str] = _ALLOWED_SIDECAR_ENV_KEYS) -> dict[str, str]:
    """Read allowlisted ``runtime_env.env_vars`` supplied through ``ray job submit``."""
    raw_job_cfg = os.environ.get("RAY_JOB_CONFIG_JSON_ENV_VAR")
    if not raw_job_cfg:
        return {}
    try:
        parsed = json.loads(raw_job_cfg)
    except (TypeError, ValueError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    runtime_env = parsed.get("runtime_env")
    if not isinstance(runtime_env, dict):
        return {}
    env_vars = runtime_env.get("env_vars")
    if not isinstance(env_vars, dict):
        return {}
    return {str(k): str(v) for k, v in env_vars.items() if k in allowed_keys and v is not None}


def _read_active_ray_runtime_env(allowed_keys: frozenset[str] = _ALLOWED_SIDECAR_ENV_KEYS) -> dict[str, str]:
    """Read allowlisted ``runtime_env.env_vars`` from the active Ray runtime context if available."""
    if not ray.is_initialized():
        return {}
    try:
        runtime_ctx = ray.get_runtime_context()
        runtime_env = getattr(runtime_ctx, "runtime_env", None) or {}
    except Exception:
        return {}
    if not isinstance(runtime_env, Mapping):
        return {}
    env_vars = runtime_env.get("env_vars") or {}
    if not isinstance(env_vars, Mapping):
        return {}
    return {str(k): str(v) for k, v in env_vars.items() if k in allowed_keys and v is not None}


def _gpu_worker_probe_task(allowed_keys: tuple[str, ...]) -> dict[str, object]:
    """Inspect CUDA/ROCm capability and allowlisted env vars directly on a Ray GPU worker."""
    arch_tag: str | None = None
    is_rocm = False
    try:
        import torch

        is_rocm = getattr(getattr(torch, "version", None), "hip", None) is not None
        if not is_rocm and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            arch_tag = f"sm{major}{minor}"
    except ImportError:
        pass
    return {
        "node_id": ray.get_runtime_context().get_node_id(),
        "arch_tag": arch_tag,
        "is_rocm": is_rocm,
        "env": {key: os.environ.get(key) for key in allowed_keys},
    }


def _probe_rollout_gpu_workers(
    allowed_keys: frozenset[str] = _ALLOWED_SIDECAR_ENV_KEYS,
) -> _RolloutWorkerProbe:
    """Probe actual Ray GPU worker nodes for compute capability, ROCm runtime, and existing worker env."""
    if not ray.is_initialized():
        return _RolloutWorkerProbe(is_rocm=_is_rocm_runtime(), probed_worker=False)
    try:
        cluster_gpus = float((ray.cluster_resources() or {}).get("GPU", 0.0))
    except Exception:
        cluster_gpus = 0.0
    if cluster_gpus < 1.0:
        return _RolloutWorkerProbe(is_rocm=_is_rocm_runtime(), probed_worker=False)

    gpu_node_ids: list[str] = []
    try:
        for node in ray.nodes() or []:
            if node.get("Alive") and float((node.get("Resources") or {}).get("GPU", 0.0)) > 0.0:
                node_id = node.get("NodeID")
                if isinstance(node_id, str) and node_id:
                    gpu_node_ids.append(node_id)
    except Exception:
        gpu_node_ids = []

    keys_tuple = tuple(sorted(allowed_keys))
    if gpu_node_ids:
        remote_probe = ray.remote(num_cpus=0, num_gpus=0.01)(_gpu_worker_probe_task)
        refs = [
            remote_probe.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_id,
                    soft=False,
                )
            ).remote(keys_tuple)
            for node_id in gpu_node_ids
        ]
        results = ray.get(refs)
    else:
        results = [ray.get(ray.remote(num_cpus=0, num_gpus=1)(_gpu_worker_probe_task).remote(keys_tuple))]

    arch_by_node: dict[str, str | None] = {}
    merged_worker_env: dict[str, str | None] = {key: None for key in keys_tuple}
    any_rocm = False
    for item in results:
        node_id = str(item.get("node_id") or "")
        raw_arch = item.get("arch_tag")
        arch_tag = str(raw_arch).lower() if isinstance(raw_arch, str) and raw_arch else None
        arch_by_node[node_id] = arch_tag
        any_rocm = any_rocm or bool(item.get("is_rocm"))
        item_env = item.get("env")
        if isinstance(item_env, Mapping):
            for key in keys_tuple:
                val = item_env.get(key)
                if isinstance(val, str) and merged_worker_env.get(key) is None:
                    merged_worker_env[key] = val

    return _RolloutWorkerProbe(
        arch_by_node=arch_by_node,
        worker_env=merged_worker_env,
        is_rocm=any_rocm,
        probed_worker=True,
    )


def _init_ray_and_resolve_serve_env(serve_cfg: _VerlServeConfig) -> _ResolvedServeRuntime:
    """Initialize Ray (avoiding job ``runtime_env`` collisions), probe GPU workers, and resolve rollout server env."""
    ray_was_preinitialized = ray.is_initialized()
    job_submit_env = _read_ray_job_submission_env()
    if not ray_was_preinitialized:
        ray.init()

    needs_probe = serve_cfg.has_env_recommendations or _has_deep_gemm_backend(serve_cfg.engine_kwargs)
    if not needs_probe:
        return _ResolvedServeRuntime(is_rocm=_is_rocm_runtime())

    active_job_env = _read_active_ray_runtime_env()
    probe = _probe_rollout_gpu_workers()
    driver_env = {key: os.environ[key] for key in _ALLOWED_SIDECAR_ENV_KEYS if key in os.environ}

    def _resolve_for_arch(arch_tag: str | None) -> tuple[dict[str, str], list[str]]:
        recommended = dict(serve_cfg.recommended_env)
        if arch_tag is not None and arch_tag in serve_cfg.recommended_env_by_arch:
            recommended.update(serve_cfg.recommended_env_by_arch[arch_tag])

        resolved: dict[str, str] = {}
        conflicts: list[str] = []
        for key, sidecar_val in recommended.items():
            if ray_was_preinitialized:
                desired_val = driver_env.get(key, sidecar_val)
                existing_val = active_job_env.get(key)
                if existing_val is None:
                    existing_val = probe.worker_env.get(key)
                if existing_val is not None and existing_val != desired_val:
                    conflicts.append(key)
                resolved[key] = desired_val
            else:
                if key in job_submit_env and key in driver_env and job_submit_env[key] != driver_env[key]:
                    conflicts.append(key)
                if key in job_submit_env:
                    resolved[key] = job_submit_env[key]
                elif key in active_job_env:
                    resolved[key] = active_job_env[key]
                elif key in driver_env:
                    resolved[key] = driver_env[key]
                elif probe.worker_env.get(key) is not None:
                    resolved[key] = str(probe.worker_env[key])
                else:
                    resolved[key] = sidecar_val
        return resolved, conflicts

    unique_archs = [arch for arch in dict.fromkeys(probe.arch_by_node.values()) if arch is not None]
    default_arch = unique_archs[0] if len(unique_archs) == 1 else None
    default_env, all_conflicts = _resolve_for_arch(default_arch)

    env_by_node: dict[str, dict[str, str]] = {}
    for node_id, arch_tag in probe.arch_by_node.items():
        if not node_id:
            continue
        node_env, node_conflicts = _resolve_for_arch(arch_tag)
        env_by_node[node_id] = node_env
        all_conflicts.extend(node_conflicts)

    if all_conflicts:
        conflict_keys = ", ".join(sorted(set(all_conflicts)))
        raise ValueError(f"Conflicting {_SERVE_CFG_FILENAME} environment variable(s): {conflict_keys}")

    logged_keys = set(default_env.keys())
    for node_env in env_by_node.values():
        logged_keys.update(node_env.keys())
    if logged_keys:
        logger.info("Applying %s rollout environment keys: %s", _SERVE_CFG_FILENAME, ", ".join(sorted(logged_keys)))

    return _ResolvedServeRuntime(
        rollout_env=default_env,
        rollout_env_by_node=env_by_node,
        is_rocm=probe.is_rocm or _is_rocm_runtime(),
    )


class _ServerActorClassWithEnv:
    """Wrap a rollout HTTP server Ray ActorClass so ``.options(...)`` injects resolved sidecar env vars."""

    def __init__(
        self,
        actor_cls: Any,
        *,
        default_env: Mapping[str, str],
        env_by_node: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        self._actor_cls = actor_cls
        self._default_env = dict(default_env)
        self._env_by_node = {node_id: dict(node_env) for node_id, node_env in (env_by_node or {}).items()}

    def options(self, **actor_options: Any) -> Any:
        sched = actor_options.get("scheduling_strategy")
        node_id = getattr(sched, "node_id", None)
        extra_env = self._env_by_node.get(node_id, self._default_env)
        if extra_env:
            runtime_env = dict(actor_options.get("runtime_env") or {})
            merged_env_vars = dict(runtime_env.get("env_vars") or {})
            merged_env_vars.update(extra_env)
            runtime_env["env_vars"] = merged_env_vars
            actor_options["runtime_env"] = runtime_env
        return self._actor_cls.options(**actor_options)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._actor_cls, name)


def _create_llm_server_manager(
    config: Any,
    *,
    rollout_env: Mapping[str, str] | None = None,
    rollout_env_by_node: Mapping[str, Mapping[str, str]] | None = None,
) -> Any:
    """Create ``LLMServerManager``, injecting sidecar env vars onto rollout server actors when needed."""
    has_node_env = any(bool(node_env) for node_env in (rollout_env_by_node or {}).values())
    if not rollout_env and not has_node_env:
        return LLMServerManager.create(config=config)

    base_replica_cls = get_rollout_replica_class(
        config.actor_rollout_ref.rollout.name,
        disaggregation_enabled=config.actor_rollout_ref.rollout.disaggregation.enabled,
    )

    class _EnvInjectedReplica(base_replica_cls):  # type: ignore[valid-type,misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.server_class = _ServerActorClassWithEnv(
                self.server_class,
                default_env=rollout_env or {},
                env_by_node=rollout_env_by_node,
            )

    class _EnvInjectedLLMServerManager(LLMServerManager):
        rollout_replica_class = _EnvInjectedReplica

    return _EnvInjectedLLMServerManager.create(config=config)


def init_config(
    args: argparse.Namespace,
    *,
    served_model_name: str,
    serve_config: _VerlServeConfig | None = None,
    is_rocm: bool = False,
):
    """Compose verl's ``ppo_trainer`` config and override the engine + framework knobs."""
    from hydra import compose, initialize_config_dir

    prompt_length = getattr(args, "prompt_length", DEFAULT_PROMPT_LENGTH)

    config_dir = str(Path(verl.__file__).resolve().parent / "trainer" / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(config_name="ppo_trainer")

    rollout = config.actor_rollout_ref.rollout

    rollout.temperature = args.temperature
    rollout.top_p = args.top_p
    rollout.top_k = args.top_k
    rollout.val_kwargs.temperature = args.temperature
    rollout.val_kwargs.top_p = args.top_p
    rollout.val_kwargs.top_k = args.top_k
    # Use the configured sampling values in the validation partition used by inference.
    rollout.val_kwargs.do_sample = True

    # Length capacity is configured independently of Agent request sampling.
    response_length = args.response_length

    # Fan-out: the framework runs rollout.n gateway sessions per prompt.
    rollout.n = max(1, args.n)
    rollout.val_kwargs.n = rollout.n

    # Hardware.
    rollout.nnodes = args.nnodes
    rollout.n_gpus_per_node = args.n_gpus_per_node
    config.trainer.nnodes = args.nnodes
    config.trainer.n_gpus_per_node = args.n_gpus_per_node

    # Model + engine.
    config.actor_rollout_ref.model.path = os.path.expanduser(args.model_path)
    rollout.name = args.engine
    rollout.mode = "async"
    rollout.enforce_eager = bool(getattr(args, "enforce_eager", False))
    # Standalone inference has no trainer to broadcast weights.
    rollout.load_format = "auto"
    rollout.prompt_length = prompt_length
    rollout.response_length = response_length
    rollout.max_model_len = rollout.prompt_length + rollout.response_length
    tp_size, dp_size, ep_size = _resolve_parallelism(args)
    rollout.tensor_model_parallel_size = tp_size
    rollout.data_parallel_size = dp_size
    rollout.expert_parallel_size = ep_size
    rollout.gpu_memory_utilization = args.gpu_memory_utilization
    rollout.calculate_log_probs = True
    rollout.enable_rollout_routing_replay = args.enable_rollout_routing_replay
    rollout.disable_log_stats = False
    rollout.free_cache_engine = False
    OmegaConf.update(config, "actor_rollout_ref.rollout.enable_sleep_mode", False, force_add=True)
    if args.engine == "sglang":
        from verl.plugin.platform import get_platform

        rollout.skip_tokenizer_init = False
        sglang_kwargs: dict[str, object] = {"random_seed": rollout.seed}
        if dp_size > 1:
            sglang_kwargs["enable_dp_attention"] = True
        if get_platform().device_name == "npu":
            sglang_kwargs.update(device="npu", attention_backend="ascend", enable_memory_saver=False)
        OmegaConf.update(
            config, "actor_rollout_ref.rollout.engine_kwargs.sglang", sglang_kwargs, merge=True, force_add=True
        )
    elif args.engine == "vllm":
        OmegaConf.update(
            config,
            "actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype",
            getattr(args, "kv_cache_dtype", "auto"),
            force_add=True,
        )
    if getattr(args, "language_model_only", False):
        if args.engine == "sglang":
            OmegaConf.update(
                config,
                "actor_rollout_ref.rollout.engine_kwargs.sglang.json_model_override_args",
                json.dumps({"language_model_only": True}),
                force_add=True,
            )
        elif args.engine == "vllm":
            OmegaConf.update(
                config, "actor_rollout_ref.rollout.engine_kwargs.vllm.language_model_only", True, force_add=True
            )
        else:
            raise ValueError("--language-model-only is supported only with --engine vllm or sglang")
    if (apply_chat_template_kwargs := getattr(args, "apply_chat_template_kwargs", None)) is not None:
        OmegaConf.update(
            config,
            "data.apply_chat_template_kwargs",
            dict(apply_chat_template_kwargs),
            force_add=True,
        )
    if getattr(args, "disable_thinking", False):
        OmegaConf.update(config, "data.apply_chat_template_kwargs.enable_thinking", False, force_add=True)

    if serve_config is None:
        serve_config = _load_verl_serve_config(args.model_path, args.engine)
    if serve_config.non_quant_dtype is not None:
        OmegaConf.update(
            config,
            "actor_rollout_ref.rollout.dtype",
            serve_config.non_quant_dtype,
            force_add=True,
        )
    sidecar_engine_kwargs = _strip_deep_gemm_for_rocm(
        serve_config.engine_kwargs,
        is_rocm=is_rocm or _is_rocm_runtime(),
    )
    if sidecar_engine_kwargs:
        OmegaConf.update(
            config,
            f"actor_rollout_ref.rollout.engine_kwargs.{args.engine}",
            sidecar_engine_kwargs,
            merge=True,
            force_add=True,
        )

    engine_kwargs = getattr(args, "engine_kwargs", None)
    _validate_sglang_dp_attention_kwargs(args.engine, dp_size, sidecar_engine_kwargs, engine_kwargs)
    if engine_kwargs:
        OmegaConf.update(
            config,
            f"actor_rollout_ref.rollout.engine_kwargs.{args.engine}",
            engine_kwargs,
            merge=True,
            force_add=True,
        )

    # Gateway tool-call parser: the gateway decodes tool calls from raw tokens, so
    # this must match the model's chat template (the analog of vLLM's
    # --tool-call-parser, e.g. qwen3_coder for Qwen3-Coder, hermes for Qwen3).
    OmegaConf.update(config, "actor_rollout_ref.rollout.multi_turn.format", args.tool_parser, force_add=True)

    agent_framework_cfg = {
        "gateway_count": args.gateway_count,
        "allowed_request_sampling_param_keys": args.allowed_request_sampling_param_keys,
        "agent_runners": {
            "task": {
                "runner_fqn": "uni_agent.framework.task_runner.run_task",
                "dispatch_mode": "ray_task",
                "max_concurrent_sessions": max(0, args.concurrency),
                "runner_kwargs": {
                    "task_config_path": args.task_config,
                    "model_name": served_model_name,
                },
            }
        },
    }
    agent_framework_cfg["log_dir"] = args.log_dir
    OmegaConf.update(config, "actor_rollout_ref.rollout.custom.agent_framework", agent_framework_cfg, force_add=True)

    # TransferQueue carries the rollout trajectories (and their rm_scores).
    OmegaConf.update(config, "transfer_queue.enable", True, force_add=True)

    # Data.
    config.data.return_raw_chat = True
    config.data.max_prompt_length = prompt_length
    config.data.max_response_length = response_length

    return config


def _build_prompts(samples: list, uids: list):
    """Assemble the TensorDict batch the framework's ``generate_sequences`` expects."""
    return tu.get_tensordict(
        tensor_dict={
            "raw_prompt": [sample.get("prompt") for sample in samples],
            "uid": list(uids),
            "tools_kwargs": [sample["extra_info"]["tools_kwargs"] for sample in samples],
        },
        non_tensor_dict={"global_steps": None, "validate": True},
    )


def _read_rm_scores(uids: list, *, partition_id: str = PARTITION_ID) -> dict:
    """Read each session's final trajectory back from TQ and score it."""
    input_uids = set(uids)
    listing = tq.kv_list() or {}
    partition = listing.get(partition_id, {}) or {}

    # (uid, session) -> (max_index, key); also collect every key we touch for cleanup.
    final: dict[tuple[str, str], tuple[int, str]] = {}
    traj_keys: list[str] = []
    uid_status: dict[str, str] = {}
    for key, tag in partition.items():
        tag = tag or {}
        parts = key.rsplit("_", 2)
        if len(parts) != 3:
            # uid-level status marker (uid has no underscores: it is a uuid4 hex-with-dashes).
            if key in input_uids:
                uid_status[key] = tag.get("status")
            continue
        uid, session, index_str = parts
        if uid not in input_uids or tag.get("status") != "success":
            continue
        try:
            index = int(index_str)
        except ValueError:
            continue
        traj_keys.append(key)
        session_key = (uid, session)
        if session_key not in final or final[session_key][0] < index:
            final[session_key] = (index, key)

    # Deterministic order so scores align with the (uid, session) they came from.
    final_items = sorted(final.items())
    final_keys = [key for _, (_, key) in final_items]
    final_sessions = [session_key for session_key, _ in final_items]

    per_uid: dict[str, list[float]] = defaultdict(list)
    scores: list[float] = []
    if final_keys:
        data = tq.kv_batch_get(keys=final_keys, partition_id=partition_id, select_fields=["rm_scores"])
        scores = [float(s) for s in data["rm_scores"].sum(dim=-1).tolist()]
        for (uid, _session), score in zip(final_sessions, scores, strict=True):
            per_uid[uid].append(score)

    uid_keys = [uid for uid in input_uids if uid in uid_status]
    return {
        "scores": scores,
        "per_uid": dict(per_uid),
        "uid_status": uid_status,
        "final_keys": final_keys,
        "traj_keys": traj_keys,
        "uid_keys": uid_keys,
    }


def _report(
    read: dict, *, wall: float, num_prompts: int, n: int, args: argparse.Namespace, served_model_name: str
) -> None:
    """Print the mean-rm_scores summary and optionally persist a JSON result file."""
    scores = read["scores"]
    per_uid = read["per_uid"]
    uid_status = read["uid_status"]

    expected = num_prompts * n
    num_scored = len(scores)
    mean_score = float(np.mean(scores)) if scores else 0.0
    # Per-prompt score = mean over that prompt's sessions; then averaged over prompts.
    prompt_means = [float(np.mean(v)) for v in per_uid.values() if v]
    mean_over_prompts = float(np.mean(prompt_means)) if prompt_means else 0.0
    failed_uids = sum(1 for status in uid_status.values() if status != "finished")

    summary = "\n".join(
        [
            "",
            _rule("inference summary"),
            f"  mean rm_score      {mean_score:>8.4f}   (over {num_scored} sessions)",
            f"  mean over prompts  {mean_over_prompts:>8.4f}   (over {len(prompt_means)} prompts)",
            f"  scored sessions    {num_scored:>4} / {expected:<4} ({num_prompts} prompts x n={n})",
            f"  failed prompts     {failed_uids:>4}",
            _rule(f"wall {wall:.1f}s"),
            "",
        ]
    )
    print(summary)

    if args.result_path:
        result_path = os.path.expanduser(args.result_path)
        os.makedirs(os.path.dirname(result_path) or ".", exist_ok=True)
        payload = {
            "model_path": os.path.expanduser(args.model_path),
            "served_model_name": served_model_name,
            "data_path": os.path.expanduser(args.data_path),
            "task_config": args.task_config,
            "n": n,
            "num_prompts": num_prompts,
            "num_scored_sessions": num_scored,
            "mean_rm_score": mean_score,
            "mean_rm_score_over_prompts": mean_over_prompts,
            "scores": scores,
            "scores_by_uid": per_uid,
        }
        with open(result_path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"wrote result file to: {result_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel agent inference over a verl-launched engine (framework + TQ)."
    )

    # Input / output.
    parser.add_argument(
        "--data-path",
        default=os.getenv("DATA_PATH", os.path.expanduser("~/data/swe_agent/swe_bench_verified.parquet")),
        help="Path to the input dataset (Parquet format).",
    )
    parser.add_argument(
        "--model-path",
        "--model",
        dest="model_path",
        default=os.path.expanduser("~/models/Qwen3-Coder-30B-A3B-Instruct"),
        help="Local model checkpoint the engine loads.",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="Model name sent on chat-completions requests (default: basename of --model-path).",
    )
    parser.add_argument(
        "--task-config",
        required=True,
        help="Path to a YAML task config: one ``- name: ...`` entry or a list of them (required). "
        "run_task routes each row by task name. White-box agents use agent.sampling_params_override; "
        "allow extra request keys with --allowed-request-sampling-param-keys. "
        "The endpoint is bound to the gateway session.",
    )
    parser.add_argument(
        "--result-path",
        default=None,
        help="Optional path to write a JSON result file (mean rm_score and per-session scores).",
    )
    parser.add_argument(
        "--prompt-length",
        type=int,
        default=os.getenv("PROMPT_LENGTH", str(DEFAULT_PROMPT_LENGTH)),
        help="Prompt-token budget passed to the verl rollout and data config.",
    )
    parser.add_argument(
        "--limit",
        "--max-samples",
        dest="limit",
        type=int,
        default=None,
        help="Only run the first N samples (smoke testing); omit for the full dataset.",
    )

    parser.add_argument(
        "--n", type=int, default=1, help="Rollout sessions per instance (rollout.n; scores average over all)."
    )

    # Shared rollout defaults; white-box agents may override request sampling.
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Default sampling temperature.")
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P, help="Default nucleus sampling probability.")
    parser.add_argument("--top-k", type=int, default=-1, help="Default top-k sampling (-1 disables).")
    parser.add_argument(
        "--apply-chat-template-kwargs",
        type=_parse_json_object,
        default=None,
        metavar="JSON",
        help="JSON object assigned to data.apply_chat_template_kwargs for model-specific prompt rendering.",
    )
    parser.add_argument(
        "--allowed-request-sampling-param-keys",
        nargs="+",
        default=[],
        help="Extra request sampling keys allowed in addition to max_tokens and stop.",
    )

    parser.add_argument(
        "--response-length",
        type=int,
        default=DEFAULT_RESPONSE_LENGTH,
        help="VERL rollout response_length capacity (tokens); not a per-request output cap.",
    )

    # Engine / hardware.
    parser.add_argument(
        "--engine",
        default="vllm",
        choices=["vllm", "sglang"],
        help="Inference engine backend.",
    )
    parser.add_argument(
        "--enable-rollout-routing-replay",
        action="store_true",
        help="Enable R3 routed-expert capture in the rollout engine for routing-replay diagnostics.",
    )
    parser.add_argument("--nnodes", type=int, default=1, help="Number of nodes to run the engine on.")
    parser.add_argument("--n-gpus-per-node", type=int, default=8, help="Number of GPUs per node.")
    parser.add_argument(
        "--tensor-parallel-size", "--tp", dest="tensor_parallel_size", type=int, default=4, help="Tensor parallel size."
    )
    parser.add_argument(
        "--data-parallel-size",
        "--dp",
        dest="data_parallel_size",
        type=int,
        default=None,
        help="Per-replica rollout data parallel size (defaults to ep // tp when --expert-parallel-size > 1, else 1).",
    )
    parser.add_argument(
        "--expert-parallel-size",
        "--ep",
        dest="expert_parallel_size",
        type=int,
        default=1,
        help="MoE expert parallel size (rollout.expert_parallel_size; must equal tp * dp when > 1).",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="Engine GPU memory fraction.")
    parser.add_argument(
        "--kv-cache-dtype",
        default="auto",
        help="vLLM KV-cache dtype, for example 'auto' or 'fp8'.",
    )
    parser.add_argument(
        "--language-model-only",
        action="store_true",
        help="Load only the language-model component (SGLang uses an HF model-config override).",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graph capture in the selected engine.",
    )
    parser.add_argument(
        "--engine-kwargs",
        type=partial(_parse_json_object, error_message="--engine-kwargs must be a JSON object"),
        default=None,
        help="JSON object of native options for the selected engine, merged after backend-specific defaults.",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable thinking in the model chat template.",
    )
    parser.add_argument(
        "--gateway-count",
        type=int,
        default=4,
        help="Number of gateway actors fronting the engine (each serves many concurrent sessions).",
    )
    parser.add_argument(
        "--tool-parser",
        default=os.getenv("TOOL_PARSER", "qwen3_coder"),
        help="Gateway tool-call parser; MUST match the model's chat template (e.g. qwen3_coder, hermes).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=GLOBAL_CONCURRENCY,
        help="Max in-flight gateway sessions for the runner (runner.max_concurrent_sessions; env GLOBAL_CONCURRENCY).",
    )
    parser.add_argument(
        "--log-dir",
        default=os.getenv("UNI_AGENT_LOG_DIR", "/tmp/uni_agent_logs"),
        help="Root directory for per-session logs and trajectories; use an empty value to disable.",
    )

    args = parser.parse_args()
    if args.prompt_length < 1:
        parser.error("--prompt-length must be >= 1")
    try:
        _, dp_size, _ = _resolve_parallelism(args)
        serve_cfg = _load_verl_serve_config(args.model_path, args.engine)
        _validate_sglang_dp_attention_kwargs(
            args.engine,
            dp_size,
            serve_cfg.engine_kwargs,
            args.engine_kwargs,
        )
    except ValueError as exc:
        parser.error(str(exc))

    serve_runtime = _init_ray_and_resolve_serve_env(serve_cfg)

    TaskConfigResolver.from_file(args.task_config)
    served_model_name = args.served_model_name or os.path.basename(os.path.expanduser(args.model_path).rstrip("/"))

    dataset = load_dataset("parquet", data_files=args.data_path, split="train")
    samples = dataset.to_list()
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        logger.warning("no samples selected; exiting")
        return
    n = max(1, args.n)

    logger.info(f"loaded {len(samples)} prompts (x n={n} sessions each) from {args.data_path}")

    # 1. TransferQueue + verl inference engine (Ray auto-inits via the actors below).
    logger.info("initializing configuration, TransferQueue, and LLMServerManager...")
    config = init_config(
        args,
        served_model_name=served_model_name,
        serve_config=serve_cfg,
        is_rocm=serve_runtime.is_rocm,
    )
    tq.init(config.transfer_queue)
    llm_server_manager = _create_llm_server_manager(
        config,
        rollout_env=serve_runtime.rollout_env,
        rollout_env_by_node=serve_runtime.rollout_env_by_node,
    )

    # 2. Framework rollout adapter over the engine.
    adapter = AgentFrameworkRolloutAdapter.create(
        config=config,
        llm_client=llm_server_manager.get_client(),
    )

    # 3. Submit the batch and wait for every trajectory to land in TQ.
    uids = [str(uuid4()) for _ in samples]
    prompts = _build_prompts(samples, uids)
    logger.info("starting inference...")
    begin_time = time.time()
    adapter.generate_sequences_and_wait(prompts)
    wall = time.time() - begin_time

    # 4. Read rm_scores back from TQ and report.
    read = _read_rm_scores(uids, partition_id=PARTITION_ID)
    _report(read, wall=wall, num_prompts=len(samples), n=n, args=args, served_model_name=served_model_name)


if __name__ == "__main__":
    main()
