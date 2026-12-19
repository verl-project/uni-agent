"""Result files must associate each score with its input row and rollout slot."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("ray")

from examples.inference import parallel_infer_verl as infer


def _export(monkeypatch, tmp_path, uids, n, rewards):
    # Keys have the form uid_session_trajectory. Read them in the order requested by the runner.
    queue = Mock()
    queue.kv_list.return_value = {"val": {key: {"status": "success"} for key in rewards}}
    queue.kv_batch_get.side_effect = lambda *, keys, **kw: {
        "rm_scores": torch.tensor([[0.0, rewards[key]] for key in keys])
    }
    monkeypatch.setattr(infer, "tq", queue)
    args = SimpleNamespace(
        result_path=str(tmp_path / "out.json"), model_path="model", data_path="data", task_config="t"
    )
    read = infer._read_rm_scores(uids)
    infer._report(read, wall=1.0, num_prompts=len(uids), n=n, args=args, served_model_name="model")
    return json.loads((tmp_path / "out.json").read_text())


@pytest.mark.cpu
@pytest.mark.level0
def test_export_preserves_unscored_slots_and_input_order(monkeypatch, tmp_path):
    # The first prompt has only its second session. The middle prompt has no scores.
    payload = _export(monkeypatch, tmp_path, ["z", "b", "a"], 2, {"z_1_0": 0.5, "a_0_0": 0.0, "z_1_1": 1.0})
    assert payload["prompt_results"] == [
        {"uid": "z", "scores": [None, 1.0]},
        {"uid": "b", "scores": [None, None]},
        {"uid": "a", "scores": [0.0, None]},
    ]
    assert payload["scores"] == [0.0, 1.0]
    assert payload["scores_by_uid"] == {"a": [0.0], "z": [1.0]}
    assert payload["num_scored_sessions"] == 2
    assert payload["mean_rm_score"] == payload["mean_rm_score_over_prompts"] == 0.5


@pytest.mark.cpu
@pytest.mark.level0
def test_export_keeps_numeric_session_positions(monkeypatch, tmp_path):
    payload = _export(monkeypatch, tmp_path, ["x"], 11, {"x_10_0": 0.25, "x_2_0": 0.5})
    scores = payload["prompt_results"][0]["scores"]
    assert len(scores) == 11
    assert scores[2] == 0.5
    assert scores[10] == 0.25
