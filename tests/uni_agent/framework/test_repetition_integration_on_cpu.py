"""End-to-end repetition guard behavior through TransferQueue writes."""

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


def _install_fake_score(monkeypatch, *, default_score=1.0):
    from uni_agent.framework.framework import GatewayAgentFramework

    async def fake_score(self, trajectories, sample_fields, task_result):
        return [(float(default_score), {})] * len(trajectories)

    monkeypatch.setattr(GatewayAgentFramework, "_score_trajectories", fake_score)


def _enable_repetition(framework, *, zero_reward=True):
    framework._repetition_detect = _normalize_repetition_detect_config(
        {
            "enable": True,
            "ngram_size": 3,
            "window_size": 30,
            "min_content_length": 0,
            "min_repeat": 4,
            "zero_reward": zero_reward,
        }
    )
    return framework


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_repetition_guard_zeroes_reward_and_writes_repetition_mask(monkeypatch, fake_tq):
    loop = [7, 7, 7] * 20
    clean = list(range(100, 130))
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_ids=clean + loop,
                    response_mask=[1] * 90,
                    generation_spans=[(0, 30), (30, 90)],
                    reward_score=1.0,
                    num_turns=2,
                )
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
    fields, tag = put["fields"], put["tags"][0]
    assert fields["rm_scores"][0].tolist() == [0.0] * 90
    assert fields["repetition_mask"][0].tolist() == [0.0] * 30 + [1.0] * 60
    assert fields["response_mask"][0].tolist() == [1] * 90  # masking is the trainer's decision
    assert (tag["repetition_hit"], tag["repetition_zeroed_reward"]) == (1, 1)
    assert (tag["repetition_alignment"], tag["repetition_segment_count"]) == ("ok", 1)
    assert fields["extra_fields"][0]["repetition_hit_segments"] == [1]
    assert fields["extra_fields"][0]["repetition_original_reward"] == 1.0


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_repetition_guard_disabled_leaves_rows_untouched(monkeypatch, fake_tq):
    loop = [7, 7, 7] * 20
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(
                    response_ids=loop,
                    response_mask=[1] * 60,
                    generation_spans=[(0, 60)],
                    reward_score=1.0,
                    num_turns=1,
                )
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
    assert "repetition_mask" not in put["fields"].keys()
    assert not any(key.startswith("repetition_") for key in put["tags"][0])


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_repetition_guard_zeroes_clean_siblings_within_session(monkeypatch, fake_tq):
    loop = [7, 7, 7] * 20
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(response_ids=list(range(60)), generation_spans=[(0, 60)], reward_score=1.0),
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
    _enable_repetition(framework)

    await framework.generate_sequences(_build_prompts(count=1, global_steps=7))

    fields = fake_tq.batch_puts[0]["fields"]
    tags = fake_tq.batch_puts[0]["tags"]
    assert fields["rm_scores"][0].tolist() == [0.0] * 60
    assert fields["rm_scores"][1].tolist() == [0.0] * 60
    assert fields["repetition_mask"][0].sum().item() == 0
    assert fields["repetition_mask"][1].sum().item() == 60
    assert (tags[0]["repetition_hit"], tags[0]["repetition_zeroed_reward"]) == (0, 1)
    assert (tags[1]["repetition_hit"], tags[1]["repetition_zeroed_reward"]) == (1, 1)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_repetition_guard_keeps_reward_with_zero_reward_disabled(monkeypatch, fake_tq):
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
    assert put["tags"][0]["repetition_hit"] == 1
    assert put["tags"][0]["repetition_zeroed_reward"] == 0
    assert "repetition_original_reward" not in put["fields"]["extra_fields"][0]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_repetition_guard_without_hits_writes_zero_mask_and_ok_tags(monkeypatch, fake_tq):
    runtime = _FakeGatewayManager(
        {
            "session-sample-0-rollout-0": [
                _trajectory(response_ids=list(range(60)), generation_spans=[(0, 60)], reward_score=1.0),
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
    assert put["fields"]["rm_scores"][0].tolist()[-1] == 1.0
    assert put["fields"]["repetition_mask"][0].sum().item() == 0
    assert put["tags"][0]["repetition_alignment"] == "ok"
    assert put["tags"][0]["repetition_segment_count"] == 0
    assert put["tags"][0]["repetition_hit"] == 0
