"""End-to-end parallel agent inference over verl's engine and framework_v2.

Flow:
    verl LLMServerManager (vLLM / SGLang)
    -> VerlRolloutAdapter.generate_sequences  (async dispatch -> TransferQueue)
         -> Gateway sessions (per-session OpenAI-compatible endpoints)
         -> uni_agent.framework_v2.task_runner.run_task (or custom --runner-fqn)
    -> poll TransferQueue until all prompts settle -> read rm_scores & report

Example::

    python examples/framework_v2/parallel_infer_verl.py \
        --data-path ~/data/swe_agent/swe_bench_verified.parquet \
        --model-path ~/models/Qwen3.5-4B \
        --tool-parser qwen3_coder --tp 1 --n-gpus-per-node 1 \
        --task-config examples/quickstart/training/task_config_react.yaml \
        --limit 4 --n 2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from uuid import uuid4

import ray
from datasets import load_dataset
from omegaconf import OmegaConf

import verl
from uni_agent.framework_v2.verl_adapter import VerlRolloutAdapter
from uni_agent.tasks import TaskConfigResolver
from verl.utils import tensordict_utils as tu
from verl.utils.transferqueue_utils import tq
from verl.workers.rollout.llm_server import LLMServerManager

logger = logging.getLogger(__name__)

PARTITION_ID = "val"


def _parse_json_object(value: str) -> dict[str, object]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="End-to-end inference over verl engine + framework_v2.")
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
    parser.add_argument("--engine", default="vllm", choices=["vllm", "sglang"])
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--n-gpus-per-node", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", "--tp", dest="tensor_parallel_size", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--engine-kwargs", type=_parse_json_object, default=None, metavar="JSON")
    parser.add_argument("--tool-parser", default=os.getenv("TOOL_PARSER", "qwen3_coder"))
    parser.add_argument("--gateway-count", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8, help="Number of VerlRolloutWorker actors.")
    parser.add_argument("--log-dir", default=os.getenv("UNI_AGENT_LOG_DIR", ""))
    parser.add_argument("--poll-interval", type=float, default=30.0)
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    if min(args.n, args.num_workers, args.gateway_count, args.tensor_parallel_size) <= 0:
        parser.error("--n, --num-workers, --gateway-count and --tp must be positive")
    gpus = args.nnodes * args.n_gpus_per_node
    if gpus <= 0 or gpus % args.tensor_parallel_size:
        parser.error("GPU count must be a positive multiple of --tp")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    args.model_path = str(Path(args.model_path).expanduser())
    args.data_path = str(Path(args.data_path).expanduser())
    return args


def init_config(args: argparse.Namespace):
    """Compose verl's ppo_trainer config with engine and framework_v2 settings."""
    from hydra import compose, initialize_config_dir

    config_dir = str(Path(verl.__file__).resolve().parent / "trainer" / "config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(config_name="ppo_trainer")

    config.actor_rollout_ref.model.path = args.model_path
    config.trainer.nnodes = args.nnodes
    config.trainer.n_gpus_per_node = args.n_gpus_per_node

    rollout = config.actor_rollout_ref.rollout
    rollout.temperature = rollout.val_kwargs.temperature = args.temperature
    rollout.top_p = rollout.val_kwargs.top_p = args.top_p
    rollout.top_k = rollout.val_kwargs.top_k = args.top_k
    rollout.n = rollout.val_kwargs.n = args.n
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
            "model_name": Path(args.model_path.rstrip("/")).name,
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


def _wait_for_prompts(uids: list[str], *, poll_interval: float = 30.0) -> tuple[dict[str, str], dict]:
    """Poll TransferQueue until every submitted prompt reaches finished or failure."""
    uid_set = set(uids)
    last_done = -1
    while True:
        partition = (tq.kv_list() or {}).get(PARTITION_ID, {}) or {}
        statuses = {uid: (partition.get(uid) or {}).get("status", "pending") for uid in uid_set}
        done = sum(status in ("finished", "failure") for status in statuses.values())
        if done != last_done:
            logger.info("progress: %d / %d prompts settled", done, len(uids))
            last_done = done
        if done == len(uids):
            return statuses, partition
        time.sleep(poll_interval)


def _read_rm_scores(uids: list[str], partition: dict) -> tuple[list[float], dict[str, list[float]]]:
    """Read each session's final trajectory score back from TransferQueue."""
    input_uids = set(uids)
    final: dict[tuple[str, str], tuple[int, str]] = {}
    for key, tag in partition.items():
        parts = key.rsplit("_", 2)
        if len(parts) != 3 or parts[0] not in input_uids or (tag or {}).get("status") != "success":
            continue
        if not parts[2].isdigit():
            continue
        index = int(parts[2])
        session_key = (parts[0], parts[1])
        if session_key not in final or final[session_key][0] < index:
            final[session_key] = (index, key)

    final_items = sorted(final.items())
    final_keys = [key for _, (_, key) in final_items]
    per_uid: dict[str, list[float]] = defaultdict(list)
    scores: list[float] = []
    if final_keys:
        data = tq.kv_batch_get(keys=final_keys, partition_id=PARTITION_ID, select_fields=["rm_scores"])
        scores = [float(s) for s in data["rm_scores"].sum(dim=-1).tolist()]
        for (uid, _session), score in zip((sk for sk, _ in final_items), scores, strict=True):
            per_uid[uid].append(score)

    return scores, dict(per_uid)


def _report(
    args: argparse.Namespace,
    *,
    scores: list[float],
    scores_by_uid: dict[str, list[float]],
    uid_status: dict[str, str],
    num_prompts: int,
    wall: float,
) -> None:
    mean_score = fmean(scores) if scores else 0.0
    prompt_means = [fmean(v) for v in scores_by_uid.values() if v]
    mean_over_prompts = fmean(prompt_means) if prompt_means else 0.0
    failed = sum(status != "finished" for status in uid_status.values())

    print(
        f"\n---------------- verl inference summary ----------------\n"
        f"  mean rm_score      {mean_score:>8.4f}   (over {len(scores)} sessions)\n"
        f"  mean over prompts  {mean_over_prompts:>8.4f}   (over {len(prompt_means)} prompts)\n"
        f"  scored sessions    {len(scores):>4} / {num_prompts * args.n:<4} ({num_prompts} prompts x n={args.n})\n"
        f"  failed prompts     {failed:>4}\n"
        f"------------------ wall {wall:.1f}s ------------------\n"
    )

    if args.result_path:
        path = Path(args.result_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_path": args.model_path,
            "data_path": args.data_path,
            "task_config": args.task_config,
            "n": args.n,
            "num_prompts": num_prompts,
            "num_scored_sessions": len(scores),
            "mean_rm_score": mean_score if scores else None,
            "mean_rm_score_over_prompts": mean_over_prompts if prompt_means else None,
            "scores": scores,
            "scores_by_uid": scores_by_uid,
            "uid_status": uid_status,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(path)
        logger.info("wrote result file to: %s", path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", force=True)
    parser = _build_parser()
    args = _validate_args(parser, parser.parse_args())

    TaskConfigResolver.from_file(args.task_config)

    samples = load_dataset("parquet", data_files=args.data_path, split="train").to_list()
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        logger.warning("no samples selected; exiting")
        return
    logger.info("loaded %d prompts (x n=%d sessions each) from %s", len(samples), args.n, args.data_path)

    ray.init(ignore_reinit_error=True)
    config = init_config(args)
    OmegaConf.update(config, "transfer_queue.enable", True, force_add=True)
    tq.init(config.transfer_queue)
    try:
        llm_server_manager = LLMServerManager.create(config=config)
        adapter = VerlRolloutAdapter.create(config=config, llm_client=llm_server_manager.get_client())

        uids = [str(uuid4()) for _ in samples]
        tq.kv_batch_put(
            keys=uids,
            partition_id=PARTITION_ID,
            tags=[{"is_prompt": True, "status": "pending", "global_steps": 0} for _ in uids],
        )
        prompts = tu.get_tensordict(
            tensor_dict={
                "raw_prompt": [s.get("prompt") for s in samples],
                "uid": uids,
                "tools_kwargs": [
                    s.get("tools_kwargs") or (s.get("extra_info") or {}).get("tools_kwargs") for s in samples
                ],
            },
            non_tensor_dict={"global_steps": 0, "validate": True},
        )

        logger.info("starting inference...")
        t0 = time.monotonic()
        adapter.generate_sequences(prompts)
        uid_status, partition = _wait_for_prompts(uids, poll_interval=args.poll_interval)
        wall = time.monotonic() - t0

        scores, scores_by_uid = _read_rm_scores(uids, partition)
        _report(
            args,
            scores=scores,
            scores_by_uid=scores_by_uid,
            uid_status=uid_status,
            num_prompts=len(samples),
            wall=wall,
        )
    finally:
        tq.close()
        ray.shutdown()


if __name__ == "__main__":
    main()
