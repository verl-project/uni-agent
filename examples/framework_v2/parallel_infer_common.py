"""CLI and model server settings shared by the framework_v2 inference examples."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from omegaconf import OmegaConf


def _parse_json_object(value: str) -> dict[str, object]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return parsed


def init_config(args: argparse.Namespace):
    """Compose verl's ppo_trainer config with engine and framework_v2 settings."""
    from hydra import compose, initialize_config_dir

    import verl

    config_dir = str(Path(verl.__file__).resolve().parent / "trainer" / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(config_name="ppo_trainer")

    model_path = os.path.expanduser(args.model_path)
    config.actor_rollout_ref.model.path = model_path
    config.trainer.nnodes = args.nnodes
    config.trainer.n_gpus_per_node = args.n_gpus_per_node

    rollout = config.actor_rollout_ref.rollout
    rollout.temperature = rollout.val_kwargs.temperature = args.temperature
    rollout.top_p = rollout.val_kwargs.top_p = args.top_p
    rollout.top_k = rollout.val_kwargs.top_k = args.top_k
    rollout.n = rollout.val_kwargs.n = max(1, args.n)
    rollout.val_kwargs.do_sample = True
    rollout.agent.num_workers = args.num_workers
    rollout.nnodes = args.nnodes
    rollout.n_gpus_per_node = args.n_gpus_per_node
    rollout.name = args.engine
    rollout.mode = "async"
    rollout.load_format = "auto"
    rollout.prompt_length = args.prompt_length
    rollout.response_length = args.response_length
    rollout.max_model_len = args.prompt_length + args.response_length
    rollout.tensor_model_parallel_size = args.tensor_parallel_size
    rollout.gpu_memory_utilization = args.gpu_memory_utilization
    rollout.calculate_log_probs = True
    rollout.disable_log_stats = False
    rollout.free_cache_engine = False
    OmegaConf.update(config, "actor_rollout_ref.rollout.enable_sleep_mode", False, force_add=True)
    OmegaConf.update(config, "actor_rollout_ref.rollout.multi_turn.format", args.tool_parser, force_add=True)

    engine_kwargs: dict[str, object] = {}
    if args.engine == "sglang":
        from verl.plugin.platform import get_platform

        rollout.skip_tokenizer_init = False
        engine_kwargs["random_seed"] = rollout.seed
        if get_platform().device_name == "npu":
            engine_kwargs.update(device="npu", attention_backend="ascend", enable_memory_saver=False)
        if args.language_model_only:
            engine_kwargs["json_model_override_args"] = json.dumps({"language_model_only": True})
    else:
        engine_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
        if args.language_model_only:
            engine_kwargs["language_model_only"] = True
    if args.engine_kwargs:
        engine_kwargs.update(args.engine_kwargs)
    OmegaConf.update(
        config, f"actor_rollout_ref.rollout.engine_kwargs.{args.engine}", engine_kwargs, merge=True, force_add=True
    )

    agent_framework_cfg: dict[str, object] = {
        "gateway_count": args.gateway_count,
        "runner_kwargs": {
            "task_config_path": args.task_config,
            "model_name": os.path.basename(model_path.rstrip("/")),
        },
    }
    if args.runner_fqn:
        agent_framework_cfg["runner_fqn"] = args.runner_fqn
    if args.session_timeout_seconds is not None:
        agent_framework_cfg["session_timeout_seconds"] = args.session_timeout_seconds
    if args.log_dir:
        agent_framework_cfg["log_dir"] = args.log_dir
    OmegaConf.update(config, "agent_framework", agent_framework_cfg, force_add=True)
    return config


def build_parser(*, description: str, worker_help: str, include_verl_args: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-path", required=True, help="Input dataset parquet path.")
    parser.add_argument("--model-path", "--model", dest="model_path", required=True, help="Local model checkpoint.")
    parser.add_argument("--task-config", required=True, help="YAML task config path.")
    parser.add_argument("--runner-fqn", default=None, help="Optional custom runner FQN (default: built-in run_task).")
    parser.add_argument("--session-timeout-seconds", type=float, default=None)
    parser.add_argument("--result-path", default=None, help="Optional JSON output path.")
    parser.add_argument("--limit", "--max-samples", dest="limit", type=int, default=None)
    parser.add_argument("--n", type=int, default=1, help="Rollout sessions per prompt.")
    parser.add_argument("--prompt-length", type=int, default=4096)
    parser.add_argument("--response-length", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=-1)
    if include_verl_args:
        parser.add_argument("--engine", default="vllm", choices=["vllm", "sglang"])
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--n-gpus-per-node", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", "--tp", dest="tensor_parallel_size", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    if include_verl_args:
        parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--engine-kwargs", type=_parse_json_object, default=None, metavar="JSON")
    parser.add_argument("--tool-parser", default=os.getenv("TOOL_PARSER", "qwen3_coder"))
    parser.add_argument("--gateway-count", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8, help=worker_help)
    parser.add_argument("--log-dir", default=os.getenv("UNI_AGENT_LOG_DIR", ""))
    if include_verl_args:
        parser.add_argument("--poll-interval", type=float, default=30.0)
    return parser
