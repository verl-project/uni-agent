import json
import sys
from datetime import datetime, timedelta

import pytest

from examples.gateway.replay_harbor import main, replay

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.fixture
def trial():
    return {
        "id": "offline",
        "agent_result": {
            "n_output_tokens": 3,
            "rollout_details": [
                {
                    "prompt_token_ids": [[10], [10, 20, 21, 30, 31]],
                    "completion_token_ids": [[20, 21], [40]],
                    "logprobs": [[-0.2, -0.3], [-0.5]],
                }
            ],
        },
        "verifier_result": {"rewards": {"reward": 0}},
    }


def test_record(trial, tmp_path, monkeypatch):
    src = tmp_path / "result.json"
    dst = tmp_path / "trajectory.jsonl"
    src.write_text(json.dumps(trial))
    monkeypatch.setattr(sys, "argv", ["replay", str(src), "--num-turns", "4", "--output", str(dst)])
    main()
    assert dst.read_bytes().endswith(b"\n")
    record = json.loads(dst.read_text())
    trajectory = record["trajectory"]
    assert record["session_id"] == "offline"
    created_at = record["created_at"]
    assert created_at.endswith("Z")
    # Python 3.10's fromisoformat requires the numeric UTC offset.
    assert datetime.fromisoformat(created_at[:-1] + "+00:00").utcoffset() == timedelta(0)
    assert trajectory["reward_score"] == 0
    assert trajectory["finished"] is None
    assert trajectory["prompt_ids"] == [10]
    assert trajectory["response_ids"] == [20, 21, 30, 31, 40]
    assert trajectory["response_mask"] == [1, 1, 0, 0, 1]
    assert trajectory["response_logprobs"] == [-0.2, -0.3, 0, 0, -0.5]
    assert trajectory["num_turns"] == 4
    with pytest.raises(SystemExit):
        main()
    assert json.loads(dst.read_text()) == record


def test_optional_logprobs(trial):
    del trial["agent_result"]["rollout_details"][0]["logprobs"]
    assert replay(trial, num_turns=4).response_logprobs is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("prompt_token_ids", [[10], [10, 22, 21, 30]]),
        ("completion_token_ids", [[20, 21], []]),
        ("prompt_token_ids", [[10]]),
        ("logprobs", [[0], [0]]),
        ("logprobs", [[0, 0], [float("nan")]]),
        ("completion_token_ids", [[20, 21], [True]]),
    ],
)
def test_invalid_segments(trial, field, value):
    trial["agent_result"]["rollout_details"][0][field] = value
    with pytest.raises(ValueError):
        replay(trial, num_turns=4)


def test_reject_partial_usage(trial):
    trial["agent_result"]["n_output_tokens"] = 4
    with pytest.raises(ValueError, match="usage"):
        replay(trial, num_turns=4)


def test_reject_branches(trial):
    trial["agent_result"]["rollout_details"] *= 2
    with pytest.raises(ValueError, match="linear"):
        replay(trial, num_turns=4)


@pytest.mark.parametrize("field", ["exception_info", "step_results", "verifier_result"])
def test_invalid_trial(trial, field):
    trial[field] = [{"error": "incomplete"}]
    with pytest.raises(ValueError):
        replay(trial, num_turns=4)
