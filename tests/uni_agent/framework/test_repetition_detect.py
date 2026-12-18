"""Repetition guard: detector port, reward zeroing, mask projection, and config."""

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
    """Verbatim port of the reference repetition detector,
    returning the first hit offset (i + ngram_size) instead of a bool."""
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
def test_repetition_first_hit_matches_reference_on_random_sequences():
    rng = np.random.default_rng(1234)
    for _ in range(300):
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
def test_repetition_first_hit_honours_length_gate_and_window():
    loop = [7] * 5000
    assert repetition_first_hit(loop, ngram_size=300, window_size=8300, min_content_length=16384, min_repeat=15) == -1
    assert repetition_first_hit(loop, ngram_size=300, window_size=8300, min_content_length=0, min_repeat=15) == 314
    # 15 occurrences need starts spanning 14 positions: a window smaller than that never hits.
    assert repetition_first_hit(loop, ngram_size=300, window_size=310, min_content_length=0, min_repeat=15) == -1
    assert (
        repetition_first_hit(list(range(5000)), ngram_size=300, window_size=8300, min_content_length=0, min_repeat=2)
        == -1
    )


@pytest.mark.cpu
@pytest.mark.level0
def test_repetition_first_hit_supports_single_token_ngrams():
    tokens = [5] * 20
    expected = _reference_implementation(tokens, 1, 10, 0, 4)
    assert repetition_first_hit(tokens, ngram_size=1, window_size=10, min_content_length=0, min_repeat=4) == expected
    assert expected == 4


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
def test_repetition_hit_segments_scans_each_generation_span_separately():
    clean = list(range(100, 140))
    loop = [9, 9, 9] * 20
    traj = _trajectory(response_ids=clean + loop + clean, spans=[(0, 40), (40, 100), (100, 140)])
    assert _repetition_hit_segments(traj, _cfg()) == [1]


@pytest.mark.cpu
@pytest.mark.level0
def test_repetition_hit_segments_skips_tombstones_and_invalid_spans():
    loop = [9, 9, 9] * 20
    traj = _trajectory(
        response_ids=loop,
        spans=[(0, 0), (0, 60), (60, 60)],
    )
    assert _repetition_hit_segments(traj, _cfg()) == [1]

    bad = _trajectory(response_ids=loop, spans=[(0, 0), (0, 61)])
    assert _repetition_hit_segments(bad, _cfg()) == []


@pytest.mark.cpu
@pytest.mark.level0
def test_repetition_mask_projects_hits_and_fails_closed():
    traj = _trajectory(response_ids=list(range(10)), spans=[(0, 4), (4, 10)])
    untouched, status, count = _repetition_mask(traj)
    assert status == "not_detected" and count == 0 and not untouched.any()

    hit = replace(traj, extra_fields={"repetition_hit_segments": [1]})
    mask, status, count = _repetition_mask(hit)
    assert status == "ok" and count == 1
    assert torch.equal(mask, torch.tensor([0.0] * 4 + [1.0] * 6))

    bad_index = replace(traj, extra_fields={"repetition_hit_segments": [5]})
    mask, status, _ = _repetition_mask(bad_index)
    assert status == "invalid_hit_index" and not mask.any()

    bad_hits = replace(traj, extra_fields={"repetition_hit_segments": "0"})
    mask, status, _ = _repetition_mask(bad_hits)
    assert status == "invalid_hits" and not mask.any()

    bad_span = _trajectory(response_ids=list(range(10)), spans=[(0, 4), (4, 11)])
    bad_span = replace(bad_span, extra_fields={"repetition_hit_segments": [1]})
    mask, status, _ = _repetition_mask(bad_span)
    assert status == "invalid_span" and not mask.any()


def _framework(repetition_detect):
    fw = object.__new__(GatewayAgentFramework)
    fw._repetition_detect = _normalize_repetition_detect_config(repetition_detect)
    return fw


@pytest.mark.cpu
@pytest.mark.level0
def test_annotate_repetition_zeroes_session_reward_and_stamps_hits():
    loop = [3, 3, 3] * 20
    hit_traj = _trajectory(response_ids=loop, spans=[(0, 60)], reward=1.0)
    clean_traj = _trajectory(response_ids=list(range(60)), spans=[(0, 60)], reward=1.0)
    fw = _framework(
        {
            "enable": True,
            "ngram_size": 3,
            "window_size": 30,
            "min_content_length": 0,
            "min_repeat": 4,
            "zero_reward": True,
        }
    )

    out = fw._annotate_repetition("s", [clean_traj, hit_traj])

    assert [t.reward_score for t in out] == [0.0, 0.0]  # session-wide override
    assert out[0].extra_fields["repetition_hit_segments"] == []
    assert out[0].extra_fields["repetition_hit"] is False
    assert out[0].extra_fields["repetition_original_reward"] == 1.0
    assert out[0].extra_fields["repetition_zeroed_reward"] is True
    assert out[1].extra_fields["repetition_hit_segments"] == [0]
    assert out[1].extra_fields["repetition_hit"] is True
    assert out[1].extra_fields["repetition_original_reward"] == 1.0
    assert out[1].extra_fields["repetition_zeroed_reward"] is True

    mask, status, _ = _repetition_mask(out[1])
    assert status == "ok" and mask.sum() == 60


@pytest.mark.cpu
@pytest.mark.level0
def test_annotate_repetition_keeps_reward_when_zero_reward_disabled():
    loop = [3, 3, 3] * 20
    traj = _trajectory(response_ids=loop, spans=[(0, 60)], reward=1.0)
    fw = _framework({"enable": True, "ngram_size": 3, "window_size": 30, "min_content_length": 0, "min_repeat": 4})
    (out,) = fw._annotate_repetition("s", [traj])
    assert out.reward_score == 1.0
    assert out.extra_fields["repetition_hit_segments"] == [0]
    assert "repetition_zeroed_reward" not in out.extra_fields
    assert "repetition_original_reward" not in out.extra_fields


@pytest.mark.cpu
@pytest.mark.level0
def test_annotate_repetition_disabled_is_identity():
    traj = _trajectory(response_ids=[3, 3, 3] * 20, spans=[(0, 60)], reward=1.0)
    fw = _framework({"enable": False})
    assert fw._annotate_repetition("s", [traj]) == [traj]
    assert "repetition_hit_segments" not in traj.extra_fields


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    "bad",
    [
        {"enable": "yes"},
        {"ngram_size": 0},
        {"window_size": 100, "ngram_size": 300},
        {"unknown_key": 1},
        {"min_repeat": True},
        {"min_content_length": -1},
        {"zero_reward": 1},
    ],
)
def test_normalize_repetition_detect_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        _normalize_repetition_detect_config(bad)


@pytest.mark.cpu
@pytest.mark.level0
def test_normalize_repetition_detect_config_fills_defaults():
    cfg = _normalize_repetition_detect_config(OmegaConf.create({"enable": True}))
    assert cfg == {
        "enable": True,
        "ngram_size": 300,
        "window_size": 8300,
        "min_content_length": 16384,
        "min_repeat": 15,
        "zero_reward": False,
    }
    assert _normalize_repetition_detect_config(None)["enable"] is False


@pytest.mark.cpu
@pytest.mark.level0
def test_parse_framework_config_reads_and_validates_repetition_detect():
    base = {
        "actor_rollout_ref": {
            "rollout": {
                "custom": {
                    "agent_framework": {
                        "agent_runners": {
                            "runner": {"runner_fqn": "unused", "dispatch_mode": "ray_task"},
                        },
                    }
                }
            }
        }
    }
    default = GatewayAgentFramework._parse_framework_config(OmegaConf.create(base))
    assert "repetition_detect" not in default

    base["actor_rollout_ref"]["rollout"]["custom"]["agent_framework"]["repetition_detect"] = None
    assert "repetition_detect" not in GatewayAgentFramework._parse_framework_config(OmegaConf.create(base))

    base["actor_rollout_ref"]["rollout"]["custom"]["agent_framework"]["repetition_detect"] = {
        "enable": True,
        "ngram_size": 3,
        "window_size": 30,
        "min_content_length": 0,
        "min_repeat": 4,
        "zero_reward": True,
    }
    configured = GatewayAgentFramework._parse_framework_config(OmegaConf.create(base))
    assert configured["repetition_detect"] == {
        "enable": True,
        "ngram_size": 3,
        "window_size": 30,
        "min_content_length": 0,
        "min_repeat": 4,
        "zero_reward": True,
    }

    base["actor_rollout_ref"]["rollout"]["custom"]["agent_framework"]["repetition_detect"] = {"ngram_size": 0}
    with pytest.raises(ValueError, match="ngram_size"):
        GatewayAgentFramework._parse_framework_config(OmegaConf.create(base))
