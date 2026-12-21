"""End-to-end repetition guard behavior through TransferQueue writes."""

import json

import numpy as np
import pytest

from tests.uni_agent.framework.support import (
    _async_noop_runner,
    _build_framework_with_agent_runners,
    _build_prompts,
    _FakeGatewayManager,
    _inline_runner_config,
    _trajectory,
)
from uni_agent.framework.framework import _normalize_repetition_detect_config
from uni_agent.tasks import TaskResult


def _install_fake_score(monkeypatch, *, default_score=1.0):
    from uni_agent.framework.framework import GatewayAgentFramework

    async def fake_score(self, trajectories, sample_fields, task_result):
        return [(float(default_score), {})] * len(trajectories)

    monkeypatch.setattr(GatewayAgentFramework, "_score_trajectories", fake_score)


def _repetition_config(*, zero_reward=False):
    return {
        "enable": True,
        "ngram_size": 3,
        "window_size": 30,
        "min_content_length": 0,
        "min_repeat": 4,
        "zero_reward": zero_reward,
    }


def _enable_repetition(framework, *, zero_reward=True):
    framework._repetition_detect = _normalize_repetition_detect_config(_repetition_config(zero_reward=zero_reward))
    return framework


async def _rewarding_runner(*, raw_prompt, session, sample_index, **kwargs):
    return TaskResult(reward=1.0, finished=True)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_repetition_guard_zeroes_session_reward_and_writes_masks(monkeypatch, fake_tq):
    loop = [7, 7, 7] * 20
    clean = list(range(100, 130))
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(response_ids=clean, response_mask=[1] * 30, generation_spans=[(0, 30)], reward_score=1.0, num_turns=1),
                _trajectory(
                    response_ids=clean + loop,
                    response_mask=[1] * 90,
                    generation_spans=[(0, 30), (30, 90)],
                    reward_score=1.0,
                    num_turns=2,
                ),
            ]
        }
    )
    _install_fake_score(monkeypatch)
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=["sentinel"],
    )
    _enable_repetition(framework)

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    put = fake_tq.batch_puts[0]
    fields, tags = put["fields"], put["tags"]
    assert fields["rm_scores"][0].tolist() == [0.0] * 30
    assert fields["rm_scores"][1].tolist() == [0.0] * 90  # session-wide override
    assert fields["repetition_mask"][0].sum().item() == 0
    assert fields["repetition_mask"][1].tolist() == [0.0] * 30 + [1.0] * 60
    assert fields["response_mask"][1].tolist() == [1] * 90  # masking is the trainer's decision
    assert (tags[0]["repetition_hit"], tags[0]["repetition_zeroed_reward"]) == (0, 1)
    assert (tags[1]["repetition_hit"], tags[1]["repetition_zeroed_reward"]) == (1, 1)
    assert (tags[1]["repetition_alignment"], tags[1]["repetition_segment_count"]) == ("ok", 1)
    assert fields["extra_fields"][1]["repetition_hit_segments"] == [1]
    assert fields["extra_fields"][1]["repetition_original_reward"] == 1.0


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_repetition_guard_zeroes_retained_clean_sibling_displacing_hit_under_longest(monkeypatch, fake_tq):
    loop = [7, 7, 7] * 20  # 60 repetitive tokens, dropped by selection
    clean = list(range(100, 170))  # 70 clean tokens, selected as longest
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_ids=loop,
                    response_mask=[1] * len(loop),
                    generation_spans=[(0, len(loop))],
                    reward_score=1.0,
                    num_turns=1,
                    chain_id=1,
                ),
                _trajectory(
                    response_ids=clean,
                    response_mask=[1] * len(clean),
                    generation_spans=[(0, len(clean))],
                    reward_score=1.0,
                    num_turns=1,
                    chain_id=2,
                ),
            ]
        }
    )
    _install_fake_score(monkeypatch)
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner, trajectory_selection="longest")},
        gateway_manager=runtime,
        reward_loop_worker_handles=["sentinel"],
        repetition_detect=_repetition_config(zero_reward=True),
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    put = fake_tq.batch_puts[0]
    fields, tags = put["fields"], put["tags"]
    assert put["keys"] == ["uid-0_0_0"]  # only the clean longest trajectory is retained
    assert fields["responses"][0].tolist() == clean
    assert fields["rm_scores"][0].tolist() == [0.0] * len(clean)
    assert fields["repetition_mask"][0].tolist() == [0.0] * len(clean)
    assert (tags[0]["repetition_hit"], tags[0]["repetition_zeroed_reward"]) == (0, 1)
    assert (tags[0]["repetition_alignment"], tags[0]["repetition_segment_count"]) == ("ok", 0)
    extra = fields["extra_fields"][0]
    assert extra["repetition_hit_segments"] == []
    assert extra["repetition_hit"] is False
    assert extra["repetition_original_reward"] == 1.0
    assert extra["repetition_zeroed_reward"] is True


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_repetition_guard_keeps_reward_when_zero_reward_disabled(monkeypatch, fake_tq):
    loop = [7, 7, 7] * 20
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(response_ids=loop, generation_spans=[(0, 60)], reward_score=1.0),
            ]
        }
    )
    _install_fake_score(monkeypatch)
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=["sentinel"],
    )
    _enable_repetition(framework, zero_reward=False)

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    put = fake_tq.batch_puts[0]
    assert put["fields"]["rm_scores"][0].tolist()[-1] == 1.0
    assert (put["tags"][0]["repetition_hit"], put["tags"][0]["repetition_zeroed_reward"]) == (1, 0)
    assert "repetition_original_reward" not in put["fields"]["extra_fields"][0]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_repetition_guard_disabled_leaves_rows_untouched(monkeypatch, fake_tq):
    loop = [7, 7, 7] * 20
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(response_ids=loop, generation_spans=[(0, 60)], reward_score=1.0),
            ]
        }
    )
    _install_fake_score(monkeypatch)
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=runtime,
        reward_loop_worker_handles=["sentinel"],
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    put = fake_tq.batch_puts[0]
    assert put["fields"]["rm_scores"][0].tolist()[-1] == 1.0
    assert "repetition_mask" not in put["fields"]
    assert not any(key.startswith("repetition_") for key in put["tags"][0])


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_repetition_generation_spans_dumped_only_when_enabled(tmp_path, fake_tq, enabled):
    clean = list(range(100, 130))
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_ids=clean,
                    response_mask=[1] * len(clean),
                    generation_spans=[(0, len(clean))],
                    reward_score=1.0,
                    num_turns=1,
                ),
            ]
        }
    )
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_rewarding_runner)},
        gateway_manager=runtime,
        log_dir=str(tmp_path),
        repetition_detect=_repetition_config(zero_reward=False) if enabled else None,
    )

    await framework.generate_sequences(_build_prompts(count=1, global_steps=3))

    session_dir = next((tmp_path / "step_3").iterdir())
    summary = json.loads((session_dir / "trajectory.json").read_text())
    with np.load(session_dir / "trajectory.npz") as arrays:
        if enabled:
            assert summary["trajectories"][0]["generation_spans"] == [[0, len(clean)]]
            assert arrays["traj0_generation_spans"].tolist() == [[0, len(clean)]]
        else:
            assert "generation_spans" not in summary["trajectories"][0]
            assert "traj0_generation_spans" not in arrays.files
