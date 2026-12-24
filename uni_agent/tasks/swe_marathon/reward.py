"""SWE-Marathon verifier reward.

Each marathon task ships a ``tests/test.sh`` verifier script (Harbor format).
The script is copied into the sandbox, executed, and writes
``/logs/verifier/reward.txt`` (``0`` or ``1``) plus ``metrics.json``. The
reward file provides the score, while the verifier exit code must still be 0
so a crashed verifier cannot be mistaken for a passing solution.
"""

from __future__ import annotations

import base64
import json
import logging

logger = logging.getLogger(__name__)

DEFAULT_VERIFIER_PATH = "/opt/verifier/test.sh"
DEFAULT_REWARD_FILE = "/logs/verifier/reward.txt"
DEFAULT_METRICS_FILE = "/logs/verifier/metrics.json"
DEFAULT_WORKDIR = "/app"


def _metadata_get(metadata: dict, key: str, default):
    value = metadata.get(key)
    return default if value is None else value


async def compute_reward(spec_metadata: dict, env, eval_timeout: int = 1200) -> dict:
    """Run the task verifier inside the sandbox and read the binary reward.

    Args:
        spec_metadata: the ``reward.metadata`` dict embedded in the dataset row.
        env: async sandbox env with ``exec_shell`` / ``write_file`` / ``communicate``.
        eval_timeout: overall verifier timeout in seconds.

    Returns a dict with ``resolved`` / ``score`` / ``reward`` / ``eval_completed``
    and any parsed ``metrics``.
    """
    task_id = _metadata_get(spec_metadata, "task_id", _metadata_get(spec_metadata, "instance_id", "?"))
    verifier_path = _metadata_get(spec_metadata, "verifier_path", DEFAULT_VERIFIER_PATH)
    reward_file = _metadata_get(spec_metadata, "reward_file", DEFAULT_REWARD_FILE)
    metrics_file = _metadata_get(spec_metadata, "metrics_file", DEFAULT_METRICS_FILE)
    workdir = _metadata_get(spec_metadata, "workdir", DEFAULT_WORKDIR)
    test_script = _metadata_get(spec_metadata, "test_script_b64", "")

    try:
        script = base64.b64decode(test_script.encode("ascii")).decode("utf-8")
    except Exception as exc:  # noqa: BLE001
        return {
            "resolved": False,
            "score": 0.0,
            "reward": 0,
            "eval_completed": False,
            "error": f"test_script_b64 decode failed: {exc}",
            "task_id": task_id,
        }

    logger.info("running marathon verifier for %s (timeout=%ss)", task_id, eval_timeout)
    try:
        await env.exec_shell(f"mkdir -p $(dirname {verifier_path}) /logs/verifier", timeout=30)
        await env.write_file(verifier_path, script)
        await env.exec_shell(f"chmod +x {verifier_path}", timeout=30)
        result = await env.exec_shell(
            f"cd {workdir} && bash {verifier_path}",
            workdir=workdir,
            timeout=int(eval_timeout),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("marathon verifier %s crashed: %s", task_id, exc)
        return {
            "resolved": False,
            "score": 0.0,
            "reward": 0,
            "eval_completed": False,
            "error": str(exc)[:500],
            "task_id": task_id,
        }

    raw_exit_code = getattr(result, "exit_code", None)
    try:
        verifier_exit_code = int(raw_exit_code) if raw_exit_code is not None else -1
    except (TypeError, ValueError):
        verifier_exit_code = -1
    eval_completed = verifier_exit_code == 0

    reward = 0
    try:
        reward_out = await env.exec_shell(f"cat {reward_file}", timeout=30)
        reward = int((reward_out.stdout or "0").strip() or 0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("marathon verifier %s: could not read %s: %s", task_id, reward_file, exc)

    metrics = None
    try:
        metrics_out = await env.exec_shell(f"cat {metrics_file}", timeout=30)
        metrics = json.loads(metrics_out.stdout or "{}")
    except Exception as exc:  # noqa: BLE001
        logger.warning("marathon verifier %s: could not read metrics: %s", task_id, exc)

    resolved = bool(eval_completed and reward >= 1)
    logger.info("marathon reward for %s: resolved=%s reward=%s", task_id, resolved, reward)
    return {
        "resolved": resolved,
        "score": 1.0 if resolved else 0.0,
        "reward": reward,
        "eval_completed": eval_completed,
        "task_id": task_id,
        "metrics": metrics,
        "verifier_exit_code": verifier_exit_code,
    }
