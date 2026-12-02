"""Cache layouts describe group semantics, independently of cache residency."""

import logging
from copy import deepcopy

import pytest

from uni_agent.agent_aware_router.store.cache_registry import build_cache_registry
from uni_agent.agent_aware_router.store.kv_cache_store import KVCacheStore

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def test_native_unit_and_input_isolation(metadata):
    raw = metadata()
    # PP alone does not reject a resolved layout or change its hash unit.
    raw["parallel_config"]["pipeline_parallel_size"] = 2
    state = build_cache_registry(raw)
    assert state.status == "registered"
    registry = state.registry
    assert registry.local_hash_unit == 32
    assert [g.group_idx for g in registry.required_groups] == [0, 3]
    raw["groups"][0]["block_size"] = 2
    assert registry.group(0).block_size == 64


@pytest.mark.parametrize(
    "kind,match_kind",
    [
        ("full_attention", "full"),
        ("mla_attention", "full"),
        ("sink_full_attention", "full"),
        ("sliding_window", "sliding"),
        ("sliding_window_mla", "sliding"),
        ("chunked_local_attention", "chunked"),
        ("mamba", "mamba"),
    ],
)
def test_all_seven_kinds_keep_their_parameters(kind, match_kind, metadata):
    raw = metadata()
    window = 257 if match_kind == "sliding" else None
    raw["groups"] = [{"group_idx": 4, "kind": kind, "block_size": 64, "sliding_window": window}]
    state = build_cache_registry(raw)
    assert state.status == "registered"
    group = state.registry.group(4)
    assert group.kind == kind
    assert group.match_kind == match_kind
    assert group.sliding_window == window
    assert group.attention_chunk_size == (8192 if match_kind == "chunked" else None)


@pytest.mark.parametrize("mode,unit,alignment", [("align", 16, 192), ("all", 32, 192)])
def test_hash_granularity_uses_native_unit_and_separate_alignment(mode, unit, alignment, metadata):
    raw = metadata()
    raw["cache_config"].update(mamba_cache_mode=mode, prefix_match_unit=3, hash_block_size=5)
    raw["native_hash_config"].update(unit=unit, hit_alignment=alignment)
    registry = build_cache_registry(raw).registry
    assert registry.local_hash_unit == unit
    assert registry.prefix_match_alignment == alignment


@pytest.mark.parametrize(
    "fields,reason",
    [
        (None, "missing_native_hash_unit"),
        ({"unit": 3}, "incompatible_native_hash_unit"),
        ({"hit_alignment": None}, "missing_hit_alignment"),
        ({"hit_alignment": 48}, "incompatible_hit_alignment"),
        ({"codec_unavailable_reason": "unsupported_lookahead"}, "unavailable_eagle_drop_policy"),
        ({"vllm_version": "0.33.0"}, "missing_hash_lookahead"),
    ],
)
def test_unusable_hash_profile_disables_matching(fields, reason, layout):
    raw = layout((("full_attention", 32), ("sliding_window", 64)), unit=32)
    if fields is None:
        raw["native_hash_config"] = None
    else:
        raw["native_hash_config"].update(fields)
    state = build_cache_registry(raw)
    assert state.registry is None and state.reason == reason


@pytest.mark.parametrize(
    "groups,reason",
    [
        ([{"group_idx": 0, "kind": "sliding_window", "block_size": 16}], "sliding_window"),
        ([{"group_idx": 0, "kind": "encoder_only_attention", "block_size": 16}], "no_prefix_cache_groups"),
    ],
)
def test_incomplete_or_unsupported_groups_are_not_installed(groups, reason, metadata):
    raw = metadata()
    raw["groups"] = groups
    state = build_cache_registry(raw)
    assert state.registry is None
    assert reason in state.reason


@pytest.mark.parametrize("kind", ["sliding_window", "unknown"])
def test_native_non_cacheable_groups_are_retained_but_not_required(kind, metadata, caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("uni_agent"), "propagate", True)
    raw = metadata()
    raw["groups"].append(
        dict(group_idx=8, kind=kind, block_size=16, sliding_window=128, prefix_cacheable=False, prefix_replay_tokens=0)
    )
    state = build_cache_registry(raw)
    assert state.status == "registered"
    assert state.registry.local_hash_unit == 32
    assert [g.group_idx for g in state.registry.required_groups] == [0, 3]
    auxiliary = state.registry.group(8)
    assert auxiliary.prefix_cacheable is False
    assert not auxiliary.participates
    assert state.registry.prefix_replay_tokens == 0
    del raw["groups"][-1]["prefix_cacheable"]
    del raw["groups"][-1]["prefix_replay_tokens"]
    if kind == "sliding_window":
        raw["native_hash_config"]["unit"] = 16
    state = build_cache_registry(raw)
    assert state.status == "registered"
    if kind == "unknown":
        assert not state.registry.group(8).participates
        assert state.registry.group(8).prefix_cacheable is False
        assert state.registry.local_hash_unit == 32
        assert "unknown groups [8]" in caplog.text
        assert "prefix_cacheable" not in raw["groups"][-1]
        raw["groups"][-1].update(prefix_cacheable=True, prefix_replay_tokens=0)
        assert build_cache_registry(raw).status == "unsupported"
        del raw["groups"][-1]["prefix_replay_tokens"]
        assert build_cache_registry(raw).status == "invalid"
    else:
        assert state.registry.group(8).participates


@pytest.mark.parametrize(
    "policy,reason",
    [
        ({"prefix_cacheable": False}, "prefix_replay_tokens"),
        ({"prefix_replay_tokens": 128}, "prefix_cacheable"),
    ],
)
def test_malformed_prefix_policy_never_creates_a_partial_registry(policy, reason, metadata):
    raw = metadata()
    raw["groups"][0].update(policy)
    state = build_cache_registry(raw)
    assert state.registry is None
    assert reason in state.reason


def test_replay_windows_must_agree_and_some_group_must_participate(metadata):
    raw = metadata()
    for idx, replay in [(8, 128), (9, 256)]:
        raw["groups"].append(
            dict(
                group_idx=idx,
                kind="sliding_window_mla",
                block_size=16,
                prefix_cacheable=False,
                prefix_replay_tokens=replay,
            )
        )
    assert build_cache_registry(raw).reason == "inconsistent_prefix_replay_tokens"
    raw["groups"] = raw["groups"][-1:]
    assert build_cache_registry(raw).reason == "no_prefix_cache_groups"


@pytest.mark.parametrize("key", ["data_parallel_size", "decode_context_parallel_size", "prefill_context_parallel_size"])
def test_parallel_layouts_are_not_silently_assumed_supported(key, metadata):
    raw = metadata()
    raw["parallel_config"][key] = 2
    assert build_cache_registry(raw).status == "unsupported"


def test_store_owns_registry_separately_from_event_granularity_and_residency(
    metadata, layout, stored, parse, install_metadata, translate
):
    store = KVCacheStore()
    state = install_metadata(store, "replica-a", metadata())
    events = parse([stored(block=64, tokens=list(range(64)), hashes=["h64"])])
    store.apply_update(translate(store, "replica-a", events))
    assert store.registry_state("replica-a") is state
    assert state.registry.local_hash_unit == 32
    assert store.per_replica_block_counts() == {"replica-a": 1}
    store.clear_replica("replica-a")
    assert store.registry_state("replica-a") is state
    assert store.per_replica_block_counts() == {}
    invalid = metadata()
    invalid["groups"] = []
    assert not store.refresh_replica_metadata("replica-a", invalid)
    assert store.registry_state("replica-a") is state
    assert store.metadata_status("replica-a")["reason"] == "missing_groups"
    invalid["groups"] = [
        {"group_idx": 0, "kind": "unknown", "block_size": 64, "prefix_cacheable": True, "prefix_replay_tokens": 0}
    ]
    assert not store.refresh_replica_metadata("replica-a", invalid)
    assert store.registry_state("replica-a") is state
    assert "unsupported_kind" in store.metadata_status("replica-a")["reason"]
    raw = layout(unit=4)
    assert store.refresh_replica_metadata("replica-a", raw)
    assert store.metadata_status("replica-a")["gated"]


def test_native_unit_includes_non_matching_group_without_deriving_from_groups(layout):
    raw = layout((("full_attention", 32), ("sliding_window", 16), ("encoder_only_attention", 8)), unit=8, alignment=32)
    raw["vllm_version"] = "0.23.0"
    raw["native_hash_config"]["vllm_version"] = "0.23.0"
    state = build_cache_registry(raw)
    assert state.registry.local_hash_unit == 8
    assert [group.group_idx for group in state.registry.required_groups] == [0, 1]


def test_mamba_mode_is_checked_only_for_mamba_layouts(layout):
    raw = layout((("full_attention", 4), ("sliding_window", 4)), mode="future-mode")
    state = build_cache_registry(raw)
    assert state.status == "registered" and state.registry.mamba_cache_mode is None
    raw["groups"][1]["kind"] = "mamba"
    assert build_cache_registry(raw).reason == "unsupported_mamba_cache_mode"


@pytest.mark.parametrize("shareable", [True, False])
def test_refresh_ignores_diagnostics_but_invalidates_changed_root(
    layout, install_metadata, stored, parse, translate, shareable
):
    cache = KVCacheStore()
    raw = layout((("full_attention", 4),), unit=4)
    profile = raw["native_hash_config"]
    profile["root_hash_hex"] = "ab" * 32
    if shareable:
        profile.update(algorithm="sha256", int_hashes=False, pickle_protocol=5)
    install_metadata(cache, "a", raw)
    cache.apply_update(translate(cache, "a", parse([stored()])))
    epoch = cache.event_context("a")[1]
    profile["root_hash_hex"] = profile["root_hash_hex"].upper()
    profile["diagnostic"] = "new note"
    assert not cache.refresh_replica_metadata("a", raw)
    assert cache.event_context("a")[1] == epoch
    assert not cache.metadata_status("a")["gated"]
    assert cache.per_replica_block_counts()["a"] == 4

    profile["root_hash_hex"] = "cd" * 32
    assert cache.refresh_replica_metadata("a", raw)
    assert cache.event_context("a")[1] != epoch
    assert cache.metadata_status("a")["gated"] and not cache.per_replica_block_counts()


def test_compatible_query_hashes_use_each_replicas_layout(layout, stored, parse, translate, install_metadata):
    from uni_agent.agent_aware_router.utils.hash import get_prefix_hashes_incremental

    cache = KVCacheStore()
    for node, full_size, tp, sliding_id, sliding_ends in [("a", 8, 2, 1, [4, 8, 12, 16]), ("b", 4, 4, 3, [4, 8])]:
        raw = layout((("full_attention", full_size), ("sliding_window", 4)), unit=4, window=9)
        raw["parallel_config"]["tensor_parallel_size"] = tp
        raw["parallel_config"].pop("pipeline_parallel_size")
        raw["groups"][1]["group_idx"] = sliding_id
        assert install_metadata(cache, node, raw).status == "registered"
        slide = stored(
            sliding_id,
            "sliding_window",
            4,
            tokens=list(range(sliding_ends[-1])),
            hashes=[f"r{end}" for end in sliding_ends],
            kv_cache_spec_sliding_window=9,
        )
        cache.apply_update(translate(cache, node, parse([stored(block=full_size), slide], node)))
    hashes = list(map(str, get_prefix_hashes_incremental(list(range(17)), 4, 0, 0)[0]))
    hits = cache.estimate_prefixes(["a", "b"], hashes, 17)
    assert {node: result.estimated_hit_tokens for node, result in hits.items()} == {"a": 16, "b": 8}


@pytest.mark.parametrize("different", ["model", "unit", "lookahead"])
def test_incompatible_query_inputs_still_decline_second_replica(layout, install_metadata, different):
    cache = KVCacheStore()
    raw = layout((("full_attention", 4),), unit=4)
    install_metadata(cache, "a", raw)
    if different == "model":
        raw["model_config"]["model"] = "another-model"
    elif different == "unit":
        raw["native_hash_config"]["unit"] = 2
    else:
        raw["native_hash_config"]["lookahead_tokens"] = 1
    assert install_metadata(cache, "b", raw).reason == "incompatible_replica_layout"


def test_authoritative_disable_supersedes_unreadable_groups(layout, install_metadata, stored, translate, parse):
    cache = KVCacheStore()
    raw = layout((("full_attention", 4),), unit=4)
    install_metadata(cache, "a", raw)
    update = translate(cache, "a", parse([stored()]))
    assert cache.apply_update(update)
    assert cache.record_dispatch_blocks("a", ["other"]) == 1
    cache.incr_block_refs("a", ["held"])
    disabled = deepcopy(raw)
    disabled["groups"][0]["kind"] = "future_attention"
    disabled["cache_config"]["enable_prefix_caching"] = False
    for unreadable in ({"status": "error", "reason": "rpc_timeout"}, dict(disabled, schema_version=2)):
        cache.refresh_replica_metadata("a", unreadable)
        assert cache.registry_state("a").status == "registered"
        assert cache.per_replica_block_counts()["a"] == 4
    cache.refresh_replica_metadata("a", disabled)
    result = cache.estimate_prefixes(["a"], ["other"], 5)["a"]
    assert (result.status, result.estimated_hit_tokens) == ("disabled", 0)
    assert not cache.per_replica_block_counts() and cache.inflight_block_count("a") == 1
    assert not cache.apply_update(update) and cache.record_dispatch_blocks("a", ["other"]) == 0
    assert install_metadata(cache, "a", raw).status == "registered"
    assert cache.estimate_prefixes(["a"], ["other"], 5)["a"].estimated_hit_tokens == 0


def test_capacity_error_is_independent_of_prefix_metadata(layout, install_metadata):
    cache = KVCacheStore()
    raw = layout()
    raw["metadata_errors"] = {"cache_reservation_profile": {"reason": "rpc_timeout"}}
    install_metadata(cache, "a", raw)
    assert cache.record_dispatch_blocks("a", ["h2", "h4", "h6", "h8"])
    assert cache.estimate_prefixes(["a"], ["h2", "h4", "h6", "h8"], 9)["a"].estimated_hit_tokens == 8
    status = cache.get_cache_status()["a"]
    assert status["ready"] and status["reason"] is None and status["capacity_error"] == "rpc_timeout"

    raw["metadata_errors"]["native_hash_config"] = {"reason": "native_error"}
    cache.refresh_replica_metadata("a", raw)
    status = cache.metadata_status("a")
    assert not status["ready"] and status["reason"] == "native_error" and status["capacity_error"] == "rpc_timeout"

    raw["metadata_errors"] = {}
    cache.refresh_replica_metadata("a", raw)
    status = cache.metadata_status("a")
    assert status["ready"] and status["capacity_error"] is None
