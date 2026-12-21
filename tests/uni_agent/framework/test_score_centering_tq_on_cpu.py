"""CPU tests for Framework score centering sampling params and TransferQueue delivery."""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from examples.claude_code_kernel_task.trajectory_processor import crop_to_assistant_prefix, process_trajectories
from examples.multi_policy.framework.multi_agent_framework import MultiAgentGatewayFramework
from tests.uni_agent.framework.support import (
    _async_noop_runner,
    _build_framework_with_agent_runners,
    _build_prompts,
    _FakeGatewayManager,
    _inline_runner_config,
)
from uni_agent.framework.framework import GatewayAgentFramework, _RunnerConfig
from uni_agent.gateway.session import Trajectory
from uni_agent.tasks import TaskResult
from verl.utils import tensordict_utils as tu


def _rollout_cfg(*, topk_log_probs: int = 4, calculate_log_probs: bool = True):
    return OmegaConf.create(
        {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "calculate_log_probs": calculate_log_probs,
            "topk_log_probs": topk_log_probs,
            "n": 1,
            "val_kwargs": {
                "temperature": 0.6,
                "top_p": 0.7,
                "top_k": -1,
                "n": 1,
            },
        }
    )


@pytest.mark.cpu
@pytest.mark.level0
def test_build_sampling_params_wires_topk_log_probs_for_stochastic_train_only():
    cfg = _rollout_cfg(topk_log_probs=128)

    train_params = GatewayAgentFramework._build_sampling_params_from_config(
        config=cfg,
        partition_id="train",
        sample_fields={},
    )
    assert train_params["topk_log_probs"] == 128
    assert train_params["logprobs"] is True

    val_params = GatewayAgentFramework._build_sampling_params_from_config(
        config=cfg,
        partition_id="val",
        sample_fields={},
    )
    assert "topk_log_probs" not in val_params
    assert val_params["top_p"] == pytest.approx(0.7)

    greedy_params = GatewayAgentFramework._build_sampling_params_from_config(
        config=cfg,
        partition_id="train",
        sample_fields={"__do_sample__": False},
    )
    assert "topk_log_probs" not in greedy_params
    assert greedy_params["temperature"] == 0
    assert greedy_params["top_p"] == 1.0
    assert greedy_params["top_k"] == -1


@pytest.mark.cpu
@pytest.mark.level0
def test_multi_agent_framework_wires_per_policy_topk_log_probs():
    runner_cfg = _RunnerConfig.from_config("runner", _inline_runner_config(_async_noop_runner))
    framework = MultiAgentGatewayFramework(
        gateway_manager=object(),
        runner_registry={"runner": runner_cfg},
        role_policy_mapping={"coder": "sc_policy", "reviewer": "plain_policy"},
        policy_processors={"sc_policy": None, "plain_policy": None},
        policy_rollout_configs={
            "sc_policy": _rollout_cfg(topk_log_probs=64),
            "plain_policy": _rollout_cfg(topk_log_probs=0),
        },
        rollout_config=_rollout_cfg(topk_log_probs=0),
    )

    params = framework._build_session_sampling_params(partition_id="train", sample_fields={})
    assert params["sc_policy"]["topk_log_probs"] == 64
    assert "topk_log_probs" not in params["plain_policy"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_generate_sequences_writes_nested_rollout_topk_and_respects_unfinished_masking(fake_tq):
    k = 3
    traj_finished = Trajectory(
        prompt_ids=[101, 102, 103],
        response_ids=[11, 99, 12],
        response_mask=[1, 0, 1],
        response_logprobs=[-0.1, 0.0, -0.2],
        num_turns=4,
        response_topk_ids=np.array([[11, 21, 31], [0, 1, 2], [12, 22, 32]], dtype=np.int32),
        response_topk_log_probs=np.array(
            [[-0.1, -1.2, -2.3], [-math.log(k)] * k, [-0.2, -1.4, -2.5]],
            dtype=np.float32,
        ),
        response_support_complete=np.array([True, True, False], dtype=np.bool_),
    )
    traj_unfinished = Trajectory(
        prompt_ids=[201, 202],
        response_ids=[15, 16],
        response_mask=[1, 1],
        response_logprobs=[-0.3, -0.4],
        num_turns=2,
        response_topk_ids=np.array([[15, 25, 35], [16, 26, 36]], dtype=np.int32),
        response_topk_log_probs=np.array([[-0.3, -1.1, -2.2], [-0.4, -1.3, -2.4]], dtype=np.float32),
        response_support_complete=np.array([False, True], dtype=np.bool_),
    )

    async def _session_runner(*, session, **kwargs):
        if "-rollout-0-" in session.session_id:
            return TaskResult(reward=1.0, finished=True)
        return TaskResult(reward=0.0, finished=False)

    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [traj_finished],
            "session-sample-0-rollout-1": [traj_unfinished],
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_session_runner)},
        gateway_manager=runtime,
        n=2,
        topk_log_probs=k,
        mask_unfinished_episode=True,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=5))

    assert len(fake_tq.batch_puts) == 2
    finished_fields = fake_tq.batch_puts[0]["fields"]
    unfinished_fields = fake_tq.batch_puts[1]["fields"]
    if finished_fields["input_ids"][0].numel() == 4:
        finished_fields, unfinished_fields = unfinished_fields, finished_fields

    topk_ids_0 = finished_fields["rollout_topk_ids"]
    topk_lps_0 = finished_fields["rollout_topk_log_probs"]
    complete_0 = finished_fields["rollout_support_complete"]
    assert topk_ids_0.is_nested and topk_ids_0.dtype == torch.int32
    assert topk_lps_0.is_nested and topk_lps_0.dtype == torch.float32
    assert complete_0.is_nested and complete_0.dtype == torch.bool
    assert getattr(topk_ids_0, "_ragged_idx", None) == 1
    assert getattr(topk_lps_0, "_ragged_idx", None) == 1

    # Trajectory 0: prompt_len=3, response_len=3 -> total=6; response starts at row P-1=2.
    assert finished_fields["response_mask"][0].tolist() == [1, 0, 1]
    assert topk_ids_0[0].shape == (6, k)
    assert topk_ids_0[0][0].tolist() == [0, 1, 2]
    assert topk_ids_0[0][1].tolist() == [0, 1, 2]
    assert topk_ids_0[0][2].tolist() == [11, 21, 31]
    assert topk_ids_0[0][3].tolist() == [0, 1, 2]
    assert topk_ids_0[0][4].tolist() == [12, 22, 32]
    assert topk_ids_0[0][5].tolist() == [0, 1, 2]
    assert complete_0[0].tolist() == [True, True, True, True, False, True]

    # Trajectory 1 (unfinished): response_mask zeroed, but nested rollout_topk_* schema stays intact.
    topk_ids_1 = unfinished_fields["rollout_topk_ids"]
    complete_1 = unfinished_fields["rollout_support_complete"]
    assert unfinished_fields["response_mask"][0].tolist() == [0, 0]
    assert unfinished_fields["loss_mask"][0].tolist() == [0, 0]
    assert topk_ids_1.is_nested and topk_ids_1[0].shape == (4, k)
    assert topk_ids_1[0][1].tolist() == [15, 25, 35]
    assert topk_ids_1[0][2].tolist() == [16, 26, 36]
    assert complete_1[0].tolist() == [True, False, True, True]

    for extra in (*finished_fields["extra_fields"], *unfinished_fields["extra_fields"]):
        assert "response_topk_ids" not in extra
        assert "response_topk_log_probs" not in extra
        assert "response_support_complete" not in extra


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_tq_output_integrates_with_verl_score_centering_and_padding_template(fake_tq):
    from verl.trainer.ppo.padding_utils import construct_minimal_padding_template
    from verl.trainer.ppo.score_centering import (
        pad_rollout_topk,
        score_centering_logits_processor,
        score_centering_ppo_loss,
    )
    from verl.workers.config import ActorConfig, PolicyLossConfig

    k = 3
    vocab_size = 16
    resp_topk_ids = np.array([[4, 5, 6], [0, 1, 2], [7, 8, 9]], dtype=np.int32)
    resp_topk_lps = np.array(
        [[-0.3, -1.2, -2.1], [-math.log(k)] * k, [-0.4, -1.1, -2.3]],
        dtype=np.float32,
    )
    has_support_complete_support = "rollout_support_complete" in inspect.getsource(construct_minimal_padding_template)
    traj = Trajectory(
        prompt_ids=[2, 3],
        response_ids=[4, 10, 7],
        response_mask=[1, 0, 1],
        response_logprobs=[-0.3, 0.0, -0.4],
        finished=True,
        reward_score=1.0,
        num_turns=4,
        response_topk_ids=resp_topk_ids,
        response_topk_log_probs=resp_topk_lps,
        response_support_complete=(
            np.array([True, True, False], dtype=np.bool_) if has_support_complete_support else None
        ),
    )

    runtime = _FakeGatewayManager({"session-sample-0-rollout-0": [traj]})
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        topk_log_probs=k,
    )
    await framework.generate_sequences(_build_prompts(count=1, global_steps=1))

    batch_put = fake_tq.batch_puts[0]
    fields = batch_put["fields"]
    ref_ids, ref_lps = pad_rollout_topk(resp_topk_ids, resp_topk_lps, prompt_length=2)
    torch.testing.assert_close(fields["rollout_topk_ids"][0], ref_ids)
    torch.testing.assert_close(fields["rollout_topk_log_probs"][0], ref_lps)

    # Verify synthetic padding template construction works on the materialized record.
    single_record = {key: fields[key][0] for key in fields.keys() if isinstance(fields[key], torch.Tensor)}
    single_record["uid"] = "u0"
    template_sample, _ = construct_minimal_padding_template(single_record, dict(batch_put["tags"][0]), eos_token_id=1)
    assert template_sample["rollout_topk_ids"].shape == (len(template_sample["input_ids"]), k)
    if has_support_complete_support:
        assert template_sample["rollout_support_complete"].shape == (len(template_sample["input_ids"]),)

    # Verify VERL's score_centering_logits_processor + score_centering_ppo_loss run end-to-end
    # with gradients flowing only through trainable (response_mask=1) token predictions.
    total_nnz = fields["input_ids"].values().numel()
    student_logits = torch.randn(1, total_nnz, vocab_size, requires_grad=True)
    actor_cfg = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_mini_batch_size=1,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode="seq-mean-token-mean",
        policy_loss=PolicyLossConfig(
            loss_mode="bypass_mode",
            rollout_correction={
                "bypass_mode": True,
                "loss_type": "reinforce",
                "rollout_is": "token",
                "rollout_is_threshold": 2.0,
                "score_centering": True,
            },
        ),
    )
    sc_out = score_centering_logits_processor(student_logits, fields, actor_cfg)
    assert sc_out["sc_correction"].shape == (1, total_nnz)
    assert torch.isfinite(sc_out["sc_correction"]).all()

    # Row P-1+1 = 2 predicts interstitial tool token response_ids[1] (response_mask=0):
    # after masking by response_mask, logits row 2 must receive zero gradient.
    seq_offsets = torch.tensor([0, total_nnz], dtype=torch.long)
    model_output = {
        "log_probs": torch.nested.nested_tensor_from_jagged(
            torch.log_softmax(student_logits.squeeze(0), dim=-1)
            .gather(-1, torch.roll(fields["input_ids"].values(), shifts=-1, dims=0).unsqueeze(-1))
            .squeeze(-1),
            seq_offsets,
        ),
        **{name: torch.nested.nested_tensor_from_jagged(val.squeeze(0), seq_offsets) for name, val in sc_out.items()},
    }
    loss_data = fields.clone()
    loss_data["response_mask"] = torch.tensor([[1, 0, 1]], dtype=torch.long)
    loss_data["loss_mask"] = torch.tensor([[1, 0, 1]], dtype=torch.long)
    loss_data["rollout_log_probs"] = torch.tensor([[-0.3, 0.0, -0.4]], dtype=torch.float32)
    loss_data["old_log_probs"] = loss_data["rollout_log_probs"].clone()
    loss_data["advantages"] = torch.tensor([[1.5, 1.5, 1.5]], dtype=torch.float32)
    tu.assign_non_tensor(loss_data, dp_size=1, batch_num_tokens=2, global_batch_size=1, micro_batch_size=1)

    loss, metrics = score_centering_ppo_loss(actor_cfg, model_output=model_output, data=loss_data)
    loss.backward()
    assert torch.isfinite(loss)
    assert "actor/sc_correction" in metrics
    assert torch.all(student_logits.grad[0, 2] == 0)
    assert torch.any(student_logits.grad[0, 1] != 0)
    assert torch.any(student_logits.grad[0, 3] != 0)


@pytest.mark.cpu
@pytest.mark.level0
def test_kernel_bench_trajectory_processor_crops_and_validates_topk():
    k = 2
    traj = Trajectory(
        prompt_ids=[1, 2],
        response_ids=[10, 11, 90, 12, 13],
        response_mask=[1, 1, 0, 1, 1],
        response_logprobs=[-0.1, -0.2, 0.0, -0.3, -0.4],
        finished=True,
        reward_score=0.5,
        num_turns=5,
        response_topk_ids=np.arange(10, dtype=np.int32).reshape(5, k),
        response_topk_log_probs=np.full((5, k), -0.5, dtype=np.float32),
        response_support_complete=np.array([True, False, True, False, True], dtype=np.bool_),
    )

    cropped = crop_to_assistant_prefix(traj, 2, reason="best_assistant")
    assert cropped.response_ids == [10, 11]
    assert cropped.response_topk_ids.shape == (2, k)
    assert cropped.response_topk_log_probs.shape == (2, k)
    assert cropped.response_support_complete.tolist() == [True, False]

    misaligned = Trajectory(
        prompt_ids=[1],
        response_ids=[10, 11],
        response_mask=[1, 1],
        response_topk_ids=np.zeros((1, k), dtype=np.int32),
        response_topk_log_probs=np.zeros((1, k), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="response_topk_ids misaligned"):
        process_trajectories((misaligned,), task_result=TaskResult())


@pytest.mark.cpu
@pytest.mark.level0
def test_kernel_bench_trajectory_processor_trims_generation_spans_on_crop():
    traj = Trajectory(
        prompt_ids=[1, 2],
        response_ids=[10, 11, 90, 12, 13],
        response_mask=[1, 1, 0, 1, 1],
        generation_spans=[(0, 2), (3, 5)],
        finished=True,
        reward_score=0.5,
    )
    cropped = crop_to_assistant_prefix(traj, 2, reason="best_assistant")
    assert cropped.response_ids == [10, 11]
    assert cropped.generation_spans == [(0, 2)]
    # Bundled crop output satisfies the Framework's postprocessor provenance check.
    GatewayAgentFramework._validate_generation_spans(cropped)

    # Zero-width tombstones at or before the boundary survive, like the Gateway trim.
    tombstoned = Trajectory(
        prompt_ids=[1, 2],
        response_ids=[10, 11, 90, 12, 13],
        response_mask=[1, 1, 0, 1, 1],
        generation_spans=[(0, 0), (0, 2), (2, 2), (3, 5)],
        finished=True,
        reward_score=0.5,
    )
    cropped = crop_to_assistant_prefix(tombstoned, 2, reason="best_assistant")
    assert cropped.generation_spans == [(0, 0), (0, 2), (2, 2)]
