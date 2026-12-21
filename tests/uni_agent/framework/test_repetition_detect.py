"""Repetition guard: detector, hit projection, reward handling, and config."""

import collections
from dataclasses import replace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from uni_agent.framework.framework import (
    GatewayAgentFramework,
    _normalize_repetition_detect_config,
    _repetition_hit_segments,
    _repetition_mask,
    repetition_first_hit,
)
from uni_agent.gateway.session import Trajectory


def _reference_implementation(token_ids, ngram_size, window_size, min_content_length, min_repeat):
    """Reference detector returning the first hit offset (i + ngram_size) instead of a bool."""
    seq_len = len(token_ids)
    if seq_len < min_content_length or seq_len < ngram_size:
        return -1
    ngram_counts: dict[tuple, int] = {}
    queue: collections.deque = collections.deque()
    queue_start = 0
    for i in range(seq_len - ngram_size + 1):
        ngram = tuple(token_ids[i : i + ngram_size])
        queue.append(ngram)
        ngram_counts[ngram] = ngram_counts.get(ngram, 0) + 1
        min_start = (i + ngram_size) - window_size
        while queue_start < min_start:
            old = queue.popleft()
            count = ngram_counts[old] - 1
            if count:
                ngram_counts[old] = count
            else:
                del ngram_counts[old]
            queue_start += 1
        if ngram_counts[ngram] >= min_repeat:
            return i + ngram_size
    return -1


@pytest.mark.cpu
@pytest.mark.level0
def test_repetition_first_hit_matches_reference():
    assert repetition_first_hit([5] * 20, ngram_size=1, window_size=10, min_content_length=0, min_repeat=4) == 4
    assert repetition_first_hit([1, 2, 3], ngram_size=2, window_size=2, min_content_length=0, min_repeat=1) == 2

    rng = np.random.default_rng(1234)
    for _ in range(100):
        n = int(rng.integers(40, 300))
        tokens = rng.integers(0, 6, size=n).tolist()
        if rng.random() < 0.7:
            period = int(rng.integers(1, 5))
            unit = rng.integers(0, 6, size=period).tolist()
            length = int(rng.integers(15, 150))
            start = int(rng.integers(0, max(1, n - length)))
            tokens[start : start + length] = (unit * (length // period + 1))[:length]
        ngram = int(rng.integers(1, 10))
        window = int(rng.integers(ngram, 60))
        min_repeat = int(rng.integers(2, 7))
        expected = _reference_implementation(tokens, ngram, window, 0, min_repeat)
        actual = repetition_first_hit(
            tokens,
            ngram_size=ngram,
            window_size=window,
            min_content_length=0,
            min_repeat=min_repeat,
        )
        assert actual == expected, (tokens, ngram, window, min_repeat)


@pytest.mark.cpu
@pytest.mark.level0
def test_repetition_first_hit_boundaries():
    loop = [7] * 5000
    assert repetition_first_hit(loop, ngram_size=300, window_size=8300, min_content_length=16384, min_repeat=15) == -1
    assert repetition_first_hit(loop, ngram_size=300, window_size=8300, min_content_length=0, min_repeat=15) == 314
    # 15 occurrences need starts spanning 14 positions; a smaller window never hits.
    assert repetition_first_hit(loop, ngram_size=300, window_size=310, min_content_length=0, min_repeat=15) == -1
    assert repetition_first_hit(list(range(5000)), ngram_size=300, window_size=8300, min_content_length=0, min_repeat=2) == -1


def _trajectory(*, response_ids, spans, reward=1.0, extra_fields=None):
    return Trajectory(
        prompt_ids=[1],
        response_ids=list(response_ids),
        response_mask=[1] * len(response_ids),
        generation_spans=list(spans),
        extra_fields=dict(extra_fields or {}),
        reward_score=reward,
    )


def _cfg(**overrides):
    cfg = {"enable": True, "ngram_size": 3, "window_size": 30, "min_content_length": 0, "min_repeat": 4}
    cfg.update(overrides)
    return _normalize_repetition_detect_config(cfg)


@pytest.mark.cpu
@pytest.mark.level0
def test_repetition_hit_segments_and_mask():
    loop = [9, 9, 9] * 20
    clean = list(range(100, 140))
    traj = _trajectory(response_ids=clean + loop + clean, spans=[(0, 40), (40, 100), (100, 140)])
    assert _repetition_hit_segments(traj, _cfg()) == [1]
    # Tombstones and malformed spans are skipped.
    assert _repetition_hit_segments(_trajectory(response_ids=loop + [9] * 20, spans=[(0, 0), (0, 60), (60, 60)]), _cfg()) == [1]
    assert _repetition_hit_segments(_trajectory(response_ids=loop, spans=[(0, 0), (0, 61)]), _cfg()) == []
    assert _repetition_hit_segments(_trajectory(response_ids=loop, spans=[(None, 60)]), _cfg()) == []

    traj = _trajectory(response_ids=list(range(10)), spans=[(0, 4), (4, 10)])
    untouched, status, count = _repetition_mask(traj)
    assert status == "not_detected" and count == 0 and not untouched.any()
    hit = replace(traj, extra_fields={"repetition_hit_segments": [1]})
    mask, status, count = _repetition_mask(hit)
    assert status == "ok" and count == 1
    assert torch.equal(mask, torch.tensor([0.0] * 4 + [1.0] * 6))
    for malformed, expected_status in (
        ({"repetition_hit_segments": [5]}, "invalid_hit_index"),
        ({"repetition_hit_segments": "0"}, "invalid_hits"),
    ):
        mask, status, _ = _repetition_mask(replace(traj, extra_fields=malformed))
        assert status == expected_status and not mask.any()
    bad_span = replace(_trajectory(response_ids=list(range(10)), spans=[(0, 4), (4, 11)]), extra_fields={"repetition_hit_segments": [1]})
    mask, status, _ = _repetition_mask(bad_span)
    assert status == "invalid_span" and not mask.any()


def _framework(repetition_detect):
    fw = object.__new__(GatewayAgentFramework)
    fw._repetition_detect = _normalize_repetition_detect_config(repetition_detect)
    return fw


@pytest.mark.cpu
@pytest.mark.level0
def test_annotate_repetition_rewards_and_flags():
    loop = [3, 3, 3] * 20
    hit_traj = _trajectory(response_ids=loop, spans=[(0, 60)], reward=1.0)
    clean_traj = _trajectory(response_ids=list(range(60)), spans=[(0, 60)], reward=1.0)
    framework = _framework(
        {"enable": True, "ngram_size": 3, "window_size": 30, "min_content_length": 0, "min_repeat": 4, "zero_reward": True}
    )
    out = framework._annotate_repetition("s", [clean_traj, hit_traj])
    assert [t.reward_score for t in out] == [0.0, 0.0]  # session-wide override
    assert out[0].extra_fields["repetition_hit_segments"] == [] and out[0].extra_fields["repetition_hit"] is False
    assert out[1].extra_fields["repetition_hit_segments"] == [0] and out[1].extra_fields["repetition_hit"] is True
    assert all(t.extra_fields["repetition_original_reward"] == 1.0 for t in out)
    assert all(t.extra_fields["repetition_zeroed_reward"] is True for t in out)
    mask, status, _ = _repetition_mask(out[1])
    assert status == "ok" and mask.sum() == 60

    # A hit in a dropped trajectory still zeroes the retained clean sibling,
    # whose own evidence and mask stay clean.
    (retained_clean,) = framework._annotate_repetition("s", [clean_traj], prior_session_hit=True)
    assert retained_clean.reward_score == 0.0
    assert retained_clean.extra_fields["repetition_hit_segments"] == []
    assert retained_clean.extra_fields["repetition_hit"] is False
    assert retained_clean.extra_fields["repetition_original_reward"] == 1.0
    assert retained_clean.extra_fields["repetition_zeroed_reward"] is True
    assert not _repetition_mask(retained_clean)[0].any()

    framework = _framework({"enable": True, "ngram_size": 3, "window_size": 30, "min_content_length": 0, "min_repeat": 4})
    (kept,) = framework._annotate_repetition("s", [hit_traj])
    assert kept.reward_score == 1.0 and kept.extra_fields["repetition_hit_segments"] == [0]
    assert "repetition_zeroed_reward" not in kept.extra_fields and "repetition_original_reward" not in kept.extra_fields

    disabled = _framework({"enable": False})
    assert disabled._annotate_repetition("s", [hit_traj], prior_session_hit=True) == [hit_traj]
    assert "repetition_hit_segments" not in hit_traj.extra_fields


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.asyncio
async def test_zero_reward_requires_streaming_reward_worker_handles():
    from tests.uni_agent.framework.support import (
        _async_noop_runner,
        _build_framework_with_agent_runners,
        _FakeGatewayManager,
        _inline_runner_config,
    )

    settings = {
        "enable": True,
        "ngram_size": 3,
        "window_size": 30,
        "min_content_length": 0,
        "min_repeat": 4,
        "zero_reward": True,
    }

    async def build(**kwargs):
        return await _build_framework_with_agent_runners(
            agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
            gateway_manager=_FakeGatewayManager({}),
            **kwargs,
        )

    # zero_reward depends on the framework owning rm_scores; colocated VERL
    # scoring without streaming handles would overwrite the zeroed reward.
    with pytest.raises(ValueError, match="zero_reward=true requires streaming reward worker handles"):
        await build(repetition_detect=settings)
    # Config validation runs before the handles check.
    with pytest.raises(ValueError, match="ngram_size"):
        await build(repetition_detect={**settings, "ngram_size": 0})
    # Masks and tags remain available without handles when rewards are kept.
    masks_only = await build(repetition_detect={**settings, "zero_reward": False})
    assert (masks_only._repetition_detect["enable"], masks_only._repetition_detect["zero_reward"]) == (True, False)
    assert masks_only.reward_loop_worker_handles is None
    # Streaming handles make framework-owned scoring (and the override) possible.
    guarded = await build(repetition_detect=settings, reward_loop_worker_handles=["sentinel"])
    assert guarded._repetition_detect["zero_reward"] is True
    assert guarded.reward_loop_worker_handles == ["sentinel"]


@pytest.mark.cpu
@pytest.mark.level0
def test_normalize_and_parse_repetition_config():
    defaults = _normalize_repetition_detect_config(OmegaConf.create({"enable": True}))
    assert defaults == {
        "enable": True,
        "ngram_size": 300,
        "window_size": 8300,
        "min_content_length": 16384,
        "min_repeat": 15,
        "zero_reward": False,
    }
    assert _normalize_repetition_detect_config(None)["enable"] is False
    for bad in (
        {"enable": "yes"},
        {"ngram_size": 0},
        {"window_size": 100, "ngram_size": 300},
        {"unknown_key": 1},
        {"min_repeat": True},
        {"min_content_length": -1},
        {"zero_reward": 1},
    ):
        with pytest.raises(ValueError):
            _normalize_repetition_detect_config(bad)

    base = {
        "actor_rollout_ref": {
            "rollout": {
                "custom": {
                    "agent_framework": {
                        "agent_runners": {"runner": {"runner_fqn": "unused", "dispatch_mode": "ray_task"}},
                    }
                }
            }
        }
    }
    assert "repetition_detect" not in GatewayAgentFramework._parse_framework_config(OmegaConf.create(base))
    base["actor_rollout_ref"]["rollout"]["custom"]["agent_framework"]["repetition_detect"] = None
    assert "repetition_detect" not in GatewayAgentFramework._parse_framework_config(OmegaConf.create(base))
    settings = {"enable": True, "ngram_size": 3, "window_size": 30, "min_content_length": 0, "min_repeat": 4, "zero_reward": True}
    base["actor_rollout_ref"]["rollout"]["custom"]["agent_framework"]["repetition_detect"] = settings
    assert GatewayAgentFramework._parse_framework_config(OmegaConf.create(base))["repetition_detect"] == settings
    base["actor_rollout_ref"]["rollout"]["custom"]["agent_framework"]["repetition_detect"] = {"ngram_size": 0}
    with pytest.raises(ValueError, match="ngram_size"):
        GatewayAgentFramework._parse_framework_config(OmegaConf.create(base))
