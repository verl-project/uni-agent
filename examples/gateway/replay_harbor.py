"""Convert one saved Harbor TrialResult to a gateway debug record without a live rollout."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from examples.gateway.debug_launcher import trajectory_to_record
from uni_agent.gateway.session import Trajectory
from uni_agent.tasks.harbor.reward import _primary_reward


def _tokens(value: Any) -> list[int]:
    if not isinstance(value, list) or not value or not all(type(x) is int and x >= 0 for x in value):
        raise ValueError("Expected a non-empty list of token IDs")
    return value


def replay(trial: dict[str, Any], *, num_turns: int) -> Trajectory:
    """Rebuild one linear text trajectory. Do not guess boundaries after a prefix rewrite."""
    if type(num_turns) is not int or num_turns < 1:
        raise ValueError("Provide the original chat turn count")
    if trial.get("schema_version", 1) != 1 or trial.get("step_results") or trial.get("exception_info") is not None:
        raise ValueError("Expected a successful single-step Harbor v1 trial")
    agent = trial.get("agent_result")
    verifier = trial.get("verifier_result")
    if not isinstance(agent, dict) or not isinstance(verifier, dict):
        raise ValueError("Missing agent or verifier result")
    score, error = _primary_reward(verifier.get("rewards"))
    if error or score is None or not math.isfinite(score):
        raise ValueError(error or "Expected a finite verifier reward")
    details = agent.get("rollout_details")
    if not isinstance(details, list) or len(details) != 1 or not isinstance(details[0], dict):
        raise ValueError("Expected one linear Harbor rollout")
    detail = details[0]
    prompts = detail.get("prompt_token_ids")
    replies = detail.get("completion_token_ids")
    logs = detail.get("logprobs")
    if not isinstance(prompts, list) or not isinstance(replies, list) or not prompts or len(prompts) != len(replies):
        raise ValueError("Expected paired prompt and completion sequences")
    if logs is not None and (not isinstance(logs, list) or len(logs) != len(replies)):
        raise ValueError("Expected one logprob array per generation")

    initial = _tokens(prompts[0])
    previous = initial
    response: list[int] = []
    mask: list[int] = []
    logprobs: list[float] | None = [] if logs is not None else None
    for i, (raw_prompt, raw_reply) in enumerate(zip(prompts, replies, strict=True)):
        prompt, reply = _tokens(raw_prompt), _tokens(raw_reply)
        if prompt[: len(previous)] != previous:
            raise ValueError(f"Generation {i + 1} rewrites earlier tokens")
        context = prompt[len(previous) :]
        response.extend(context + reply)
        mask.extend([0] * len(context) + [1] * len(reply))
        if logprobs is not None:
            row = logs[i]
            if (
                not isinstance(row, list)
                or len(row) != len(reply)
                or not all(type(v) in (int, float) and math.isfinite(v) and v <= 0 for v in row)
            ):
                raise ValueError(f"Invalid logprobs at generation {i + 1}")
            logprobs.extend([0.0] * len(context) + row)
        previous = prompt + reply

    count = agent.get("n_output_tokens")
    if count is not None and (type(count) is not int or count != sum(mask)):
        raise ValueError("Output usage does not match the captured generations")
    return Trajectory(
        prompt_ids=initial,
        response_ids=response,
        response_mask=mask,
        response_logprobs=logprobs,
        num_turns=num_turns,
        reward_score=score,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument(
        "--num-turns", type=int, required=True, help="Original chat turn count, including user messages"
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file containing token IDs")
    args = parser.parse_args()
    try:
        data = json.loads(args.trial.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not data["id"].strip():
            raise ValueError("Missing Harbor trial ID")
        trajectory = replay(data, num_turns=args.num_turns)
        record = trajectory_to_record(
            session_id=data["id"], trajectory_index=0, trajectory=trajectory, metadata={"source": "harbor-replay"}
        )
        line = json.dumps(record, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(line + "\n")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
