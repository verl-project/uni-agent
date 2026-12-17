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
from uuid import uuid4

import numpy as np
import ray
from datasets import load_dataset
from omegaconf import OmegaConf

from uni_agent.framework_v2.verl_adapter import VerlRolloutAdapter
from uni_agent.tasks import TaskConfigResolver
from verl.utils import tensordict_utils as tu
from verl.utils.transferqueue_utils import tq
from verl.workers.rollout.llm_server import LLMServerManager

if __package__:
    from .parallel_infer_common import build_parser, init_config
else:
    from parallel_infer_common import build_parser, init_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", force=True)
logger = logging.getLogger(__name__)

PARTITION_ID = "val"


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


def _read_rm_scores(uids: list[str], uid_status: dict[str, str], partition: dict) -> dict:
    """Read each session's final trajectory back from TransferQueue."""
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

    return {"scores": scores, "per_uid": dict(per_uid), "uid_status": uid_status}


def _report(read: dict, *, wall: float, num_prompts: int, n: int, args: argparse.Namespace):
    scores = read["scores"]
    per_uid = read["per_uid"]
    uid_status = read["uid_status"]
    mean_score = float(np.mean(scores)) if scores else 0.0
    prompt_means = [float(np.mean(v)) for v in per_uid.values() if v]
    mean_over_prompts = float(np.mean(prompt_means)) if prompt_means else 0.0
    failed = sum(status != "finished" for status in uid_status.values())

    print(
        f"\n---------------- inference summary ----------------\n"
        f"  mean rm_score      {mean_score:>8.4f}   (over {len(scores)} sessions)\n"
        f"  mean over prompts  {mean_over_prompts:>8.4f}   (over {len(prompt_means)} prompts)\n"
        f"  scored sessions    {len(scores):>4} / {num_prompts * n:<4} ({num_prompts} prompts x n={n})\n"
        f"  failed prompts     {failed:>4}\n"
        f"------------------ wall {wall:.1f}s ------------------\n"
    )

    if args.result_path:
        result_path = os.path.expanduser(args.result_path)
        os.makedirs(os.path.dirname(result_path) or ".", exist_ok=True)
        payload = {
            "model_path": os.path.expanduser(args.model_path),
            "data_path": os.path.expanduser(args.data_path),
            "task_config": args.task_config,
            "n": n,
            "num_prompts": num_prompts,
            "num_scored_sessions": len(scores),
            "mean_rm_score": mean_score,
            "mean_rm_score_over_prompts": mean_over_prompts,
            "scores": scores,
            "scores_by_uid": per_uid,
            "uid_status": uid_status,
        }
        with open(result_path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info("wrote result file to: %s", result_path)


def main() -> None:
    parser = build_parser(
        description="End-to-end inference over verl engine + framework_v2.",
        worker_help="Number of VerlRolloutWorker actors.",
    )
    args = parser.parse_args()

    TaskConfigResolver.from_file(args.task_config)

    samples = load_dataset("parquet", data_files=args.data_path, split="train").to_list()
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        logger.warning("no samples selected; exiting")
        return
    n = max(1, args.n)
    logger.info("loaded %d prompts (x n=%d sessions each) from %s", len(samples), n, args.data_path)

    ray.init()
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
        begin_time = time.time()
        adapter.generate_sequences(prompts)
        uid_status, partition = _wait_for_prompts(uids, poll_interval=args.poll_interval)
        wall = time.time() - begin_time

        read = _read_rm_scores(uids, uid_status, partition)
        _report(read, wall=wall, num_prompts=len(samples), n=n, args=args)
    finally:
        tq.close()


if __name__ == "__main__":
    main()
