"""Best-effort per-episode artifact export, called off the event loop."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from uni_agent.gateway.session import Trajectory

logger = logging.getLogger(__name__)


def _json_default(obj: object) -> object:
    if isinstance(obj, set | frozenset):
        return list(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def dump_trajectories(
    run_dir: Path,
    session_id: str,
    trajectories: list[Trajectory],
    dropped_trajectories: list[Trajectory] | None = None,
) -> None:
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        for stem, group in (("trajectory", trajectories), ("dropped_trajectory", dropped_trajectories)):
            if not group:
                continue
            meta = {
                "session_id": session_id,
                "num_trajectories": len(group),
                "trajectories": [
                    {
                        "num_turns": t.num_turns,
                        "finished": t.finished,
                        "reward_score": t.reward_score,
                        "reward_metrics": dict(t.reward_metrics),
                        "num_coalesced_requests": t.extra_fields.get("num_coalesced_requests"),
                        "rollback_count": t.extra_fields.get("rollback_count"),
                        "rollback_dropped_trainable_tokens_total": t.extra_fields.get(
                            "rollback_dropped_trainable_tokens_total"
                        ),
                        "materialization_reason": t.extra_fields.get("materialization_reason"),
                        "prompt_len": len(t.prompt_ids),
                        "response_len": len(t.response_ids),
                        "model_token_count": sum(t.response_mask),
                        "has_routed_experts": t.routed_experts is not None,
                        "has_logprobs": t.response_logprobs is not None,
                        "has_topk_logprobs": t.response_topk_ids is not None,
                    }
                    for t in group
                ],
            }
            (run_dir / f"{stem}.json").write_text(
                json.dumps(meta, ensure_ascii=False, separators=(",", ":"), default=_json_default),
                encoding="utf-8",
            )
            arrays: dict[str, np.ndarray] = {}
            for i, t in enumerate(group):
                arrays[f"traj{i}_prompt_ids"] = np.asarray(t.prompt_ids, dtype=np.int32)
                arrays[f"traj{i}_response_ids"] = np.asarray(t.response_ids, dtype=np.int32)
                arrays[f"traj{i}_response_mask"] = np.asarray(t.response_mask, dtype=np.int8)
                if t.response_logprobs is not None:
                    arrays[f"traj{i}_response_logprobs"] = np.asarray(t.response_logprobs, dtype=np.float32)
            np.savez_compressed(run_dir / f"{stem}.npz", **arrays)
    except Exception:
        logger.exception("session %s: failed to write trajectory dump under %s", session_id, run_dir)
