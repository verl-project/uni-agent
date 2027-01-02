"""Validation counts complete multi-agent rollouts, once per requested session."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import examples.multi_policy.trainer.multi_policy_trainer as trainer_module
from examples.multi_policy.trainer.multi_policy_trainer import MultiPolicyTrainer


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(("override", "has_acc"), [(None, True), (2, True), (None, False)])
def test_validation_uses_requested_sessions_for_accuracy_only(monkeypatch, override, has_acc):
    # Only the first prompt returns a rollout. Both roles share its score.
    trainer = MultiPolicyTrainer.__new__(MultiPolicyTrainer)
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1}}}})
    trainer.global_steps = 5
    batch = {"raw_prompt": np.array(["a", "b"], dtype=object), "data_source": np.array(["mas", "mas"], dtype=object)}
    if override is not None:
        batch["__rollout_n__"] = np.array([override, override])
    trainer.val_dataloader = [batch]
    trainer.agent_loop_manager = Mock()
    trainer.replay_buffer = Mock()
    queue = Mock()
    monkeypatch.setattr(trainer_module, "tq", queue)

    def sample(**kwargs):
        uid = queue.kv_batch_put.call_args.kwargs["keys"][0]
        keys = [f"{uid}_0_0", f"{uid}_0_1"]
        queue.kv_batch_get.return_value = {
            "uid": [uid],
            "data_source": ["mas"],
            "num_turns": [1],
            "rm_scores": torch.tensor([[1.0]]),
            "extra_fields": [{"reward_extra_info": {"acc": 1.0} if has_acc else {}}],
        }
        return SimpleNamespace(keys=keys, tags=[{"uid": uid}, {"uid": uid}]), {}

    trainer.replay_buffer.sample.side_effect = sample
    metrics = trainer._validate()
    if has_acc:
        n = override or 1
        assert metrics[f"val-core/mas/acc/mean@{n}"] == pytest.approx(1 / (2 * n))
        assert metrics["val-aux/mas/acc_success_only/mean@1"] == 1.0
        assert metrics["val-aux/mas/reward/mean@1"] == 1.0
    else:
        assert not any("/acc" in key for key in metrics)
        assert metrics["val-core/mas/reward/mean@1"] == 1.0
    assert len(queue.kv_batch_get.call_args.kwargs["keys"]) == 1
    assert len(queue.kv_clear.call_args.kwargs["keys"]) == 2
