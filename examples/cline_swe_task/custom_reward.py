"""Grade the two test groups from a single SWE-reBench verifier run."""

from typing import Any


def _group_score(group: dict[str, list[str]]) -> float:
    """A single failure fails the group. Empty groups carry no weight."""
    if group["failure"]:
        return -1.0
    return 1.0 if group["success"] else 0.0


def compute_score(*, data_source: str, extra_info: dict[str, Any], **_kwargs: Any) -> dict[str, float]:
    """Shape SWE-reBench training rewards while keeping the verifier's binary accuracy."""
    runner = extra_info["runner_reward_info"]
    metrics = runner["metrics"]
    if data_source != "nebius/SWE-rebench":
        # Validation uses the original SWE-bench Verified resolution decision.
        return {**metrics, "score": float(runner["reward"])}

    report = runner["reward_context"]["eval_report"]
    if not report["found_eval_status"]:
        # A missing test log invalidates both groups. Never award a silent pass.
        return {**metrics, "score": -1.0}

    tests = report["test_status"]
    fix = _group_score(tests["FAIL_TO_PASS"])
    regression = _group_score(tests["PASS_TO_PASS"])
    return {**metrics, "score": max(-1.0, fix + 0.5 * regression)}
