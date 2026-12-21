"""Run native Slime evaluation on framework_v2 tasks.

Mirrors parallel_infer_verl.py using Slime's own RolloutManager:
    Slime create_rollout_manager (sglang_router + SGLangEngine actors)
    -> RolloutManager.eval(rollout_id=0)
         -> slime.rollout.sglang_rollout.eval_rollout
         -> uni_agent.framework_v2.slime_adapter.generate
              -> build_adapter -> SlimeSGLangClient -> GatewayManager
              -> EpisodeExecutor -> run_task -> Sandbox
    -> read saved eval samples -> print summary & write result.json

Example::

    python examples/framework_v2/parallel_infer_slime.py \
        --data-path ~/data/swe_agent/swe_bench_verified.parquet \
        --model-path ~/models/Qwen3.5-4B \
        --task-config examples/quickstart/training/task_config_react.yaml \
        --tool-parser qwen3_coder --tp 1 --n-gpus-per-node 1 \
        --prompt-length 8192 --response-length 32768 \
        --temperature 1.0 --top-p 0.95 \
        --limit 4 --n 1 --num-workers 4 --gateway-count 2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import ray
import torch
from slime.backends.sglang_utils.arguments import sglang_parse_args
from slime.backends.sglang_utils.arguments import validate_args as sglang_validate_args
from slime.ray.placement_group import create_rollout_manager
from slime.utils.arguments import get_slime_extra_args_provider, slime_validate_args

from uni_agent.tasks import TaskConfigResolver

if __package__:
    from .parallel_infer_common import build_parser
else:
    from parallel_infer_common import build_parser

logger = logging.getLogger(__name__)


def _agent_framework_config(args: argparse.Namespace) -> dict[str, object]:
    cfg: dict[str, object] = {
        "gateway_count": args.gateway_count,
        "tool_parser_name": args.tool_parser,
        "runner_kwargs": {
            "task_config_path": args.task_config,
            "model_name": os.path.basename(args.model_path.rstrip("/")),
        },
    }
    if args.runner_fqn:
        cfg["runner_fqn"] = args.runner_fqn
    if args.session_timeout_seconds is not None:
        cfg["session_timeout_seconds"] = args.session_timeout_seconds
    if args.log_dir:
        cfg["log_dir"] = args.log_dir
    return cfg


def _prepare_eval_parquet(data_path: str, *, limit: int | None, tmp_dir: Path) -> tuple[str, str, int]:
    """Return (parquet_path, metadata_key, num_prompts) readable by slime's native Dataset."""
    dataset = ds.dataset(data_path, format="parquet")
    table = dataset.head(limit) if limit is not None else dataset.to_table()
    num_prompts = len(table)
    if num_prompts == 0:
        raise ValueError(f"no samples selected from {data_path}")

    columns = set(table.column_names)
    if (
        limit is None
        and "prompt" in columns
        and "extra_info" in columns
        and "tools_kwargs" not in columns
        and "agent_input" not in columns
    ):
        return data_path, "extra_info", num_prompts

    rows = table.to_pylist()
    normalized = [
        {
            "prompt": row.get("prompt"),
            "metadata": {
                "tools_kwargs": row.get("tools_kwargs") or (row.get("extra_info") or {}).get("tools_kwargs") or {},
                **({"agent_input": row["agent_input"]} if row.get("agent_input") is not None else {}),
            },
        }
        for row in rows
    ]
    out_path = tmp_dir / "eval_subset.parquet"
    pq.write_table(pa.Table.from_pylist(normalized), out_path)
    return str(out_path), "metadata", num_prompts


def _build_slime_args(
    args: argparse.Namespace,
    *,
    eval_data_path: str,
    metadata_key: str,
    dump_template: str,
) -> argparse.Namespace:
    argv = [
        sys.argv[0],
        "--debug-rollout-only",
        "--hf-checkpoint",
        args.model_path,
        "--eval-prompt-data",
        "eval",
        eval_data_path,
        "--eval-input-key",
        "prompt",
        "--metadata-key",
        metadata_key,
        "--eval-temperature",
        str(args.temperature),
        "--eval-top-p",
        str(args.top_p),
        "--eval-top-k",
        str(args.top_k),
        "--eval-max-response-len",
        str(args.response_length),
        "--n-samples-per-eval-prompt",
        str(args.n),
        "--rollout-batch-size",
        "1",
        "--rollout-max-prompt-len",
        str(args.prompt_length),
        "--rollout-max-response-len",
        str(args.response_length),
        "--rollout-num-gpus",
        str(args.nnodes * args.n_gpus_per_node),
        "--rollout-num-gpus-per-engine",
        str(args.tensor_parallel_size),
        "--sglang-server-concurrency",
        str(args.num_workers),
        "--sglang-mem-fraction-static",
        str(args.gpu_memory_utilization),
        "--sglang-context-length",
        str(args.prompt_length + args.response_length),
        "--custom-generate-function-path",
        "uni_agent.framework_v2.slime_adapter.generate",
        "--rollout-data-transport",
        "object-store",
        "--save-debug-rollout-data",
        dump_template,
        "--num-rollout",
        "0",
        "--eval-interval",
        "1",
    ]
    if args.language_model_only:
        argv += ["--sglang-json-model-override-args", json.dumps({"language_model_only": True})]
    if args.external_engine_addrs:
        argv += ["--rollout-external-engine-addrs", *args.external_engine_addrs]
    for key, value in (args.engine_kwargs or {}).items():
        flag = f"--sglang-{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        else:
            argv += [flag, json.dumps(value) if isinstance(value, dict | list) else str(value)]

    saved_argv = sys.argv
    try:
        sys.argv = argv
        sglang_ns = sglang_parse_args()
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument("--train-backend", default="megatron")
        parser.add_argument("--debug-rollout-only", action="store_true", default=False)
        parser.add_argument("--debug-train-only", action="store_true", default=False)
        parser.add_argument("--load-debug-rollout-data", default=None)
        parser.add_argument("--seed", type=int, default=1234)
        parser.add_argument("--fp16", action="store_true", default=False)
        parser.add_argument("--global-batch-size", type=int, default=None)
        get_slime_extra_args_provider()(parser)
        slime_args, _ = parser.parse_known_args()
        for k, v in vars(sglang_ns).items():
            setattr(slime_args, k, v)
        slime_args, _ = slime_validate_args(slime_args)
        sglang_validate_args(slime_args)
    finally:
        sys.argv = saved_argv

    slime_args.agent_framework = _agent_framework_config(args)
    return slime_args


def _report(args: argparse.Namespace, samples: list[dict], *, count: int, wall: float) -> dict:
    per_uid = {str(i): [] for i in range(count)}
    statuses = {uid: "pending" for uid in per_uid}
    sessions = []

    for sample in sorted(samples, key=lambda s: int(s.get("index") or 0)):
        idx = int(sample.get("index") or 0)
        uid = str(idx // args.n)
        meta = sample.get("metadata") or {}
        uni = meta.get("uni_agent") or {}
        task = (meta.get("agent_input") or meta.get("tools_kwargs") or {}).get("task") or {}
        instance_id = (task.get("metadata") or {}).get("instance_id")
        status = sample.get("status")
        entry: dict[str, object] = {"index": idx, "uid": uid, "instance_id": instance_id}
        if status in ("failed", "aborted"):
            entry.update(status="failure", error=uni.get("error") or status)
            statuses[uid] = "failure"
        elif sample.get("reward") is None:
            entry.update(status="failure", error="missing reward")
            statuses[uid] = "failure"
        else:
            score = float(sample["reward"])
            entry.update(
                score=score,
                status=status,
                response_length=int(sample.get("response_length") or 0),
                num_turns=int(uni.get("num_turns") or 0),
            )
            per_uid[uid].append(score)
            if statuses[uid] != "failure" and len(per_uid[uid]) == args.n:
                statuses[uid] = "finished"
        sessions.append(entry)

    scores = [score for group in per_uid.values() for score in group]
    mean_score = fmean(scores) if scores else 0.0
    prompt_means = [fmean(v) for v in per_uid.values() if v]
    mean_prompt = fmean(prompt_means) if prompt_means else 0.0
    failed = sum(s != "finished" for s in statuses.values())

    print(
        f"\n---------------- slime inference summary ----------------\n"
        f"  mean rm_score      {mean_score:>8.4f}   (over {len(scores)} sessions)\n"
        f"  mean over prompts  {mean_prompt:>8.4f}   (over {len(prompt_means)} prompts)\n"
        f"  scored sessions    {len(scores):>4} / {count * args.n:<4} ({count} prompts x n={args.n})\n"
        f"  failed prompts     {failed:>4}\n"
        f"-------------------- wall {wall:.1f}s --------------------\n"
    )

    payload = {
        "model_path": args.model_path,
        "data_path": args.data_path,
        "task_config": args.task_config,
        "n": args.n,
        "num_prompts": count,
        "num_scored_sessions": len(scores),
        "mean_rm_score": mean_score if scores else None,
        "mean_rm_score_over_prompts": mean_prompt if prompt_means else None,
        "scores": scores,
        "scores_by_uid": per_uid,
        "uid_status": statuses,
        "sessions": sessions,
    }
    if args.result_path:
        path = Path(args.result_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(path)
        logger.info("wrote result file to: %s", path)
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", force=True)
    parser = build_parser(
        description=__doc__,
        worker_help="Concurrent Slime sessions per SGLang engine (--sglang-server-concurrency).",
        include_verl_args=False,
    )
    parser.add_argument(
        "--external-engine-addrs",
        nargs="+",
        default=None,
        help="Optional pre-launched SGLang engine addresses (host:port) passed to --rollout-external-engine-addrs.",
    )
    args = parser.parse_args()
    if min(args.n, args.num_workers, args.gateway_count, args.tensor_parallel_size) <= 0:
        parser.error("--n, --num-workers, --gateway-count and --tp must be positive")
    if not args.external_engine_addrs:
        gpus = args.nnodes * args.n_gpus_per_node
        if gpus <= 0 or gpus % args.tensor_parallel_size:
            parser.error("GPU count must be a positive multiple of --tp")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    args.model_path = str(Path(args.model_path).expanduser())
    args.data_path = str(Path(args.data_path).expanduser())
    TaskConfigResolver.from_file(args.task_config)

    with tempfile.TemporaryDirectory(prefix="slime_eval_") as tmp:
        tmp_dir = Path(tmp)
        eval_data_path, metadata_key, num_prompts = _prepare_eval_parquet(
            args.data_path, limit=args.limit, tmp_dir=tmp_dir
        )
        dump_template = str(tmp_dir / "eval_{rollout_id}.pt")
        slime_args = _build_slime_args(
            args, eval_data_path=eval_data_path, metadata_key=metadata_key, dump_template=dump_template
        )
        logger.info("loaded %d prompts (x n=%d sessions each) from %s", num_prompts, args.n, args.data_path)

        ray.init(ignore_reinit_error=True)
        startup = None
        failed = True
        try:
            startup = create_rollout_manager(slime_args)
            t0 = time.monotonic()
            ray.get(startup.manager.eval.remote(rollout_id=0))
            wall = time.monotonic() - t0
            dumped = torch.load(tmp_dir / "eval_eval_0.pt", weights_only=False)
            report = _report(args, dumped["samples"], count=num_prompts, wall=wall)
            if not report["scores"]:
                raise RuntimeError("no sessions scored")
            failed = False
        finally:
            if startup is not None:
                startup.close(failed=failed)
            ray.shutdown()


if __name__ == "__main__":
    main()
