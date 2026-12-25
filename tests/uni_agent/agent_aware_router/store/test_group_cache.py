"""Behavioral tests for event-driven hybrid cache residency and routing."""

from collections import OrderedDict
from unittest.mock import patch

import msgpack
import pytest

from uni_agent.agent_aware_router.collectors.parse import KVCacheUpdate
from uni_agent.agent_aware_router.collectors.parse.vllm.kv import ReplicaHashMap, VLLMKVParser
from uni_agent.agent_aware_router.store.cache_registry import build_cache_registry
from uni_agent.agent_aware_router.store.group_cache import ReplicaCacheIndex
from uni_agent.agent_aware_router.store.kv_cache_store import KVCacheStore
from uni_agent.agent_aware_router.utils.hash import get_prefix_hashes_incremental

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


class ReplicaPipeline(ReplicaCacheIndex):
    """Exercise translation followed by application of the ordered delta."""

    def __init__(self, registry, node, **limits):
        super().__init__(registry, node, history_limit=limits.get("history_limit", 8192))
        self.source = ReplicaHashMap(registry, node, **limits)

    def receive(self, events):
        update = KVCacheUpdate(self.replica_id)
        self.source.translate(events, update)
        self.apply(update)


@pytest.fixture
def index(layout):
    def make_index(raw=None, **kwargs):
        registry = build_cache_registry(raw or layout()).registry
        assert registry is not None
        return ReplicaPipeline(registry, "a", **kwargs)

    return make_index


def estimate(cache, n=17, tokens=None):
    tokens = list(range(n)) if tokens is None else tokens
    hashes, _ = get_prefix_hashes_incremental(tokens, cache.registry.local_hash_unit, 0, 0)
    return cache.estimate([str(h) for h in hashes], len(tokens))


def dispatch(cache, n=17):
    hashes, _ = get_prefix_hashes_incremental(list(range(n)), cache.registry.local_hash_unit, 0, 0)
    return cache.record_dispatch([str(h) for h in hashes])


@pytest.mark.parametrize("drops", [[0, 1], [0, 1, 2]])
def test_mamba_checkpoint_after_full_and_sliding_eagle_drop(drops, index, layout, parse, stored, removed):
    raw = layout((("full_attention", 4), ("sliding_window", 4), ("mamba", 4)), unit=4, window=9)
    raw["native_hash_config"]["drop_eagle_group_ids"] = drops
    cache = index(raw)
    tokens = list(range(20))
    cache.receive(
        parse(
            [
                stored(tokens=tokens),
                stored(1, "sliding_window", tokens=tokens, kv_cache_spec_sliding_window=9),
                stored(2, "mamba", tokens=tokens, hashes=["r12"]),
            ]
        )
    )
    assert estimate(cache, 21).estimated_hit_tokens == 12
    cache.receive(parse([removed(1, ["r16"])]))
    assert estimate(cache, 21).estimated_hit_tokens == 0
    cache.receive(parse([stored(2, "mamba", tokens=tokens, hashes=["r8"])]))
    assert estimate(cache, 21).estimated_hit_tokens == 8


@pytest.fixture
def seed(parse, stored):
    def make_seed(cache, endpoints=("r8", "r16")):
        cache.receive(parse([stored(), stored(1, "mamba", 8, hashes=list(endpoints))]))

    return make_seed


def test_sparse_state_waits_for_cross_group_identity_without_inventing_endpoints(index, parse, stored):
    cache = index()
    with patch("uni_agent.agent_aware_router.collectors.parse.vllm.kv.get_prefix_hashes_incremental") as compute:
        cache.receive(parse([stored(1, "mamba", 8, hashes=["r16"])]))
        compute.assert_not_called()
    with patch.object(cache.source, "_store", wraps=cache.source._store) as store_event:
        cache.receive([])
        store_event.assert_not_called()
    assert estimate(cache).status == "ready"
    assert estimate(cache).estimated_hit_tokens == 0
    assert cache.source.pending and not cache.source.entries
    assert len(cache.source.retained_hashes) == 1
    cache.receive(parse([stored()]))
    assert not cache.source.pending
    assert len(cache.source.retained_hashes) == 5
    assert len(cache.source.positions.anchors) == 4  # r4/r8/r12/r16; not every local unit.
    assert len(cache.by_group[1]) == 1
    result = estimate(cache)
    assert result.status == "ready"
    assert result.estimated_hit_tokens == 16
    assert result.hit_rate == 16 / 17
    assert estimate(cache, 13).estimated_hit_tokens == 0


def test_pending_parent_chain_recovers_in_dependency_order(index, layout, parse, stored):
    cache = index(layout((("full_attention", 4),)))
    cache.receive(
        parse(
            [
                stored(parent="r8", hashes=["r12"], tokens=list(range(8, 12))),
                stored(parent="r4", hashes=["r8"], tokens=list(range(4, 8))),
            ]
        )
    )
    assert len(cache.source.pending) == 2
    cache.receive(parse([stored(hashes=["r4"], tokens=list(range(4)))]))
    assert not cache.source.pending
    assert estimate(cache, 13).estimated_hit_tokens == 12


def test_removing_unknown_sparse_hash_recovers_remaining_checkpoint(index, parse, removed, stored):
    cache = index()
    cache.receive(parse([stored()]))
    cache.receive(parse([stored(1, "mamba", 4, hashes=["unknown", "r16"])]))
    assert cache.source.pending
    cache.receive(parse([removed(1, ["unknown"])]))
    assert not cache.source.pending
    assert estimate(cache).estimated_hit_tokens == 16


def test_group_removal_preserves_live_full_anchors(index, parse, removed, seed):
    cache = index(history_limit=0)
    seed(cache)
    cache.receive(parse([removed(1, ["r8", "r8"])]))
    assert estimate(cache).estimated_hit_tokens == 16
    assert cache.source.positions.references["r8"] == 1
    assert (0, "r8") in cache.source.retained_hashes and (1, "r8") not in cache.source.retained_hashes
    cache.receive(parse([removed(0, ["r12"])]))
    assert estimate(cache).estimated_hit_tokens == 0
    cache.receive(parse([removed(1, ["r16"])]))
    assert set(cache.source.positions.anchors) == {"r4", "r8", "r16"}
    cache.receive(parse([removed(0, ["r4", "r8", "r16"])]))
    assert not cache.source.positions.anchors


def test_mamba_groups_need_a_common_checkpoint_not_minimum_of_maxima(index, layout, parse, stored):
    cache = index(layout((("full_attention", 4), ("mamba", 4), ("mamba", 4))))
    cache.receive(
        parse([stored(), stored(1, "mamba", 4, hashes=["r8", "r16"]), stored(2, "mamba", 4, hashes=["r8", "r12"])])
    )
    assert estimate(cache).estimated_hit_tokens == 8


def test_full_block_covers_shorter_common_mamba_checkpoint(index, layout, parse, stored, removed):
    cache = index(layout((("full_attention", 528), ("mamba", 528)), unit=16))
    cache.receive(
        parse(
            [
                stored(block=528, tokens=list(range(528)), hashes=["full-528"]),
                stored(1, "mamba", 512, tokens=list(range(512)), hashes=["mamba-512"]),
            ]
        )
    )
    assert estimate(cache, 529).estimated_hit_tokens == 512

    cache.receive(parse([removed(0, ["full-528"])]))
    assert estimate(cache, 529).estimated_hit_tokens == 0


def test_partial_mamba_uses_actual_event_size(index, parse, stored, removed):
    cache = index()
    cache.receive(parse([stored()]))
    partial = stored(1, "mamba", 2, tokens=[4, 5], hashes=["r6"], parent="r4")
    cache.receive(parse([partial, partial]))
    assert estimate(cache, 7).estimated_hit_tokens == 0
    cache.receive(parse([stored(block=2, tokens=[4, 5], hashes=["r6"], parent="r4")]))
    assert estimate(cache, 7).estimated_hit_tokens == 6
    cache.receive(parse([removed(0, ["r4"])]))
    assert estimate(cache, 7).estimated_hit_tokens == 0


def test_full_and_sliding_hit_respects_engine_alignment(index, layout, parse, stored):
    cache = index(layout((("full_attention", 32), ("sliding_window", 16)), unit=16, alignment=32, window=17))
    cache.receive(
        parse(
            [
                stored(block=32, tokens=list(range(32))),
                stored(block=16, tokens=list(range(32, 48)), hashes=["full-48"], parent="r32"),
                stored(1, "sliding_window", 16, tokens=list(range(48)), kv_cache_spec_sliding_window=17),
            ]
        )
    )
    assert estimate(cache, 49).estimated_hit_tokens == 32


def test_confirmed_sliding_window_needs_only_window_minus_one_tokens(index, layout, parse, removed, stored):
    cache = index(layout((("full_attention", 4), ("sliding_window", 4)), window=9))
    dispatch(cache)
    cache.receive(
        parse([stored(), stored(1, "sliding_window", 4, hashes=["r12", "r16"], kv_cache_spec_sliding_window=9)])
    )
    assert len(cache.dispatch_hints[1]) == 2
    cache.dispatch_hints[1].clear()  # Only the two reported window blocks can contribute.
    assert estimate(cache).estimated_hit_tokens == 16
    cache.receive(parse([removed(1, ["r12"])]))
    assert estimate(cache).estimated_hit_tokens == 0


def test_sliding_can_use_short_contiguous_prefix_at_start(index, layout, parse, stored):
    cache = index(layout((("sliding_window", 4),), window=17))
    cache.receive(parse([stored(kind="sliding_window", tokens=list(range(8)), kv_cache_spec_sliding_window=17)]))
    assert estimate(cache).estimated_hit_tokens == 8


@pytest.mark.parametrize("prefix_policy", [False, True], ids=["original-rpc", "prefix-policy-rpc"])
def test_original_and_extended_metadata_keep_ordinary_cache_hits(prefix_policy, index, layout, parse, removed, seed):
    raw = layout()
    if prefix_policy:
        for group in raw["groups"]:
            group.update(prefix_cacheable=True, prefix_replay_tokens=0)
    cache = index(raw)
    seed(cache)
    result = estimate(cache)
    assert result.estimated_hit_tokens == result.estimated_saved_tokens == 16
    assert result.replayed_tokens == 0
    assert result.hit_rate == result.saved_token_rate == 16 / 17
    cache.receive(parse([removed(1, ["r16"])]))
    assert estimate(cache).estimated_hit_tokens == 8


@pytest.mark.parametrize("kind,policy", [("sliding_window", True), ("unknown", True), ("unknown", False)])
def test_non_cacheable_auxiliary_group_does_not_require_events_or_add_residency(
    kind, policy, index, layout, parse, removed, stored
):
    raw = layout((("full_attention", 4), (kind, 4)))
    if policy:
        raw["groups"][1].update(prefix_cacheable=False, prefix_replay_tokens=0)
    cache = index(raw)
    cache.receive(parse([stored()]))
    assert estimate(cache).estimated_hit_tokens == 16
    before = set(cache.source.entries)
    cache.receive(parse([stored(1, kind, 4, kv_cache_spec_sliding_window=5), removed(1, ["r16"])]))
    assert set(cache.source.entries) == before
    assert not any(group == 1 for group, _ in cache.source.retained_hashes)
    assert estimate(cache).estimated_hit_tokens == 16


@pytest.mark.parametrize(
    "source,hit,replay,expected",
    [("native", 4, 8, 0), ("native", 8, 8, 0), ("native", 12, 8, 12), ("dispatch", 16, 7, 16)],
)
def test_bounded_replay_distinguishes_native_hits_from_saved_prefill(
    hit, replay, expected, source, index, layout, parse, stored
):
    raw = layout((("full_attention", 4), ("sliding_window_mla", 4)), window=replay)
    for group in raw["groups"]:
        group.update(prefix_cacheable=True, prefix_replay_tokens=0)
    raw["groups"][1].update(prefix_cacheable=False, prefix_replay_tokens=replay)
    cache = index(raw)
    if source == "native":
        cache.receive(parse([stored(tokens=list(range(hit)))]))
    else:
        dispatch(cache, hit)
    result = estimate(cache)
    assert result.estimated_hit_tokens == expected
    assert result.replayed_tokens == (replay if expected else 0)
    assert result.estimated_saved_tokens == max(0, hit - replay)
    assert result.hit_rate == expected / 17
    assert result.saved_token_rate == max(0, hit - replay) / 17
    cache.receive(parse([dict(type="AllBlocksCleared")]))
    cleared = estimate(cache)
    assert cleared.estimated_hit_tokens == cleared.replayed_tokens == cleared.estimated_saved_tokens == 0


def test_chunked_rechecks_chunk_when_full_reduces_candidate(index, layout, parse, removed, stored):
    cache = index(layout((("full_attention", 4), ("chunked_local_attention", 4)), unit=4, chunk=8))
    cache.receive(parse([stored(), removed(0, ["r16"]), stored(1, "chunked_local_attention", 4, hashes=["r12"])]))
    assert estimate(cache).estimated_hit_tokens == 12
    cache.receive(parse([removed(1, ["r12"])]))
    assert estimate(cache).estimated_hit_tokens == 8  # New chunk needs no older KV.
    cache.receive(parse([removed(0, ["r8"])]))
    assert estimate(cache).estimated_hit_tokens == 0  # At 4, chunk 0's block is needed.


def test_exact_prompt_boundary_retains_one_token_for_recompute(index, seed):
    cache = index()
    seed(cache)
    result = estimate(cache, 16)
    assert result.lookup_limit_tokens == 14
    assert result.estimated_hit_tokens == 8
    assert result.hit_rate == 0.5
    assert estimate(cache, 0).status == "empty"


@pytest.mark.parametrize("copies", [1, 2])
def test_unknown_parent_is_not_rebased_to_root_and_remove_cancels_pending(copies, index, parse, removed, stored):
    cache = index()
    tail = stored(1, "mamba", 8, tokens=list(range(8, 16)), hashes=["r16"], parent="r8")
    cache.receive(parse([tail] * copies + [removed(1, ["r16"])]))
    assert bool(cache.source.pending) == (copies == 2)
    cache.receive(parse([stored()]))
    assert not cache.source.pending
    assert estimate(cache).estimated_hit_tokens == (16 if copies == 2 else 0)
    cache.receive(parse([removed(1, ["r16"])]))
    assert estimate(cache).estimated_hit_tokens == 0
    cache.receive(parse([tail]))
    assert estimate(cache).estimated_hit_tokens == 16


def test_duplicate_copies_survive_one_removal(index, parse, removed, seed):
    cache = index()
    seed(cache)
    seed(cache)
    assert len(cache.source.entries) == 6
    assert len(cache.source.retained_hashes) == 6
    assert cache.source.positions.references["r16"] == 2
    cache.receive(parse([removed(0, ["r16"]), removed(1, ["r16"])]))
    assert estimate(cache).estimated_hit_tokens == 16
    cache.receive(parse([removed(1, ["r16"])]))
    assert estimate(cache).estimated_hit_tokens == 8
    assert (0, "r16") in cache.source.retained_hashes and (1, "r16") not in cache.source.retained_hashes
    cache.receive(parse([removed(1, ["r8", "r8"])]))
    assert estimate(cache).estimated_hit_tokens == 0


@pytest.mark.parametrize("modifier", [dict(medium="CPU"), dict(locality="REMOTE"), dict(ownership="offload")])
def test_other_storage_domains_cannot_delete_local_gpu_entries(modifier, index, parse, removed, seed, stored):
    cache = index()
    seed(cache)
    event = removed(1, ["r16"])
    event.update(modifier)
    cache.receive(parse([stored(hashes=["excluded"], tokens=list(range(4)), **modifier), event]))
    assert estimate(cache).estimated_hit_tokens == 16
    assert len(cache.source.retained_hashes) == 6


@pytest.mark.parametrize("identity", [dict(lora_id=1), dict(lora_name="adapter"), dict(extra_keys=[["salt"]])])
def test_non_text_cache_identity_is_not_aliased_to_plain_tokens(identity, index, layout, parse, stored):
    cache = index(layout((("full_attention", 4),)))
    cache.receive(parse([stored(**identity)]))
    assert not cache.source.entries and not cache.source.positions.anchors and not cache.source.retained_hashes


def test_unknown_group_removal_preserves_hits_and_valid_siblings(index, parse, removed, seed):
    cache = index()
    seed(cache)
    bad = removed(77, ["r16"])
    with patch("uni_agent.agent_aware_router.collectors.parse.vllm.kv.logger.warning") as warn:
        cache.receive(parse([bad]))
        warn.assert_called_once()
    assert estimate(cache).estimated_hit_tokens == 16
    cache.receive(parse([bad, removed(1, ["r16"])]))
    assert estimate(cache).estimated_hit_tokens == 8


def test_pending_limits_preserve_hits_without_reviving_expired_events(index, parse, seed, stored):
    cache = index(pending_limit=1, pending_ttl=60)
    seed(cache)
    with patch("uni_agent.agent_aware_router.collectors.parse.vllm.kv.time.monotonic", return_value=0):
        # Both unresolved reports also reference an independently confirmed r4.
        overflow = stored(parent="r20", block=2, hashes=["r22", "r4"], tokens=[20, 21, 22, 23])
        expire = stored(parent="r24", block=2, hashes=["r26", "r4"], tokens=[24, 25, 26, 27])
        cache.receive(parse([overflow, overflow, expire]))
        assert (0, "r22") not in cache.source.retained_hashes
        assert cache.source.retained_hashes[0, "r4"] == 2
        assert len(cache.source.pending) == 1
        assert estimate(cache).estimated_hit_tokens == 16
    with patch("uni_agent.agent_aware_router.collectors.parse.vllm.kv.time.monotonic", return_value=61):
        cache.receive([])
        assert estimate(cache).estimated_hit_tokens == 16
        assert not cache.source.pending
        assert (0, "r26") not in cache.source.retained_hashes
        assert cache.source.retained_hashes[0, "r4"] == 1
        cache.receive(
            parse(
                [
                    stored(tokens=list(range(16, 24)), hashes=["r20", "r24"], parent="r16"),
                    stored(1, "mamba", 2, hashes=["r26"], tokens=[24, 25], parent="r24"),
                ]
            )
        )
        assert estimate(cache, 27).estimated_hit_tokens == 16


def test_pruning_stops_after_finding_the_oldest_unused_anchor(index, parse, removed, stored):
    visited = []

    class TrackingAnchors(OrderedDict):
        def __iter__(self):
            for remote in super().__iter__():
                visited.append(remote)
                yield remote

    cache = index(history_limit=1)
    cache.source.positions.anchors = TrackingAnchors()
    cache.receive(parse([stored(), removed(0, ["r16", "r8"])]))

    assert visited == ["r4", "r8"]
    assert list(cache.source.positions.anchors) == ["r4", "r12", "r16"]


def test_mamba_all_uses_scheduler_unit_and_only_actual_states(index, layout, parse, removed, stored):
    cache = index(layout(groups=(("full_attention", 8), ("mamba", 8)), unit=8, mode="all"))
    assert cache.registry.local_hash_unit == 8
    assert cache.registry.mamba_cache_mode == "all"
    cache.receive(parse([stored(block=8), stored(1, "mamba", 8)]))
    assert estimate(cache, 9).estimated_hit_tokens == 8
    cache.receive(parse([removed(1, ["r8"])]))
    assert estimate(cache).estimated_hit_tokens == 16
    assert estimate(cache, 9).estimated_hit_tokens == 0
    cache.receive(parse([removed(0, ["r8"])]))
    assert estimate(cache).estimated_hit_tokens == 0
    cache.receive(parse([stored(block=8, tokens=list(range(8)))]))
    assert estimate(cache).estimated_hit_tokens == 16
    cache.receive(parse([removed(1, ["r16"])]))
    assert estimate(cache).estimated_hit_tokens == 0
    assert len(cache.by_group[0]) == 2


def test_empty_mamba_hashes_do_not_claim_root_checkpoint(index, parse, stored):
    cache = index()
    cache.receive(parse([stored(1, "mamba", 8, tokens=list(range(8)), hashes=[]), stored(tokens=list(range(8)))]))
    assert estimate(cache, 9).estimated_hit_tokens == 0
    cache.receive(
        parse(
            [
                stored(1, "mamba", 8, tokens=list(range(8, 16)), hashes=["r16"], parent="r8"),
                stored(tokens=list(range(8, 16)), hashes=["r12", "r16"], parent="r8"),
            ]
        )
    )
    assert estimate(cache).estimated_hit_tokens == 16


@pytest.mark.parametrize("kind,block", [("full_attention", 4), ("mamba", 8), ("sliding_window", 4)])
def test_dispatch_predictions_are_confirmed_independently_per_group(kind, block, index, layout, parse, stored):
    cache = index(layout((("full_attention", 4), (kind, block)), window=9))
    assert dispatch(cache) == 4 + 16 // block
    assert dispatch(cache) == 0
    assert not cache.source.positions.anchors and not cache.source.entries and not cache.source.retained_hashes
    predicted = estimate(cache)
    assert predicted.estimated_hit_tokens == 16

    cache.receive(parse([stored()]))
    assert not cache.dispatch_hints[0]
    assert len(cache.dispatch_hints[1]) == 16 // block
    assert len(cache.source.retained_hashes) == 4
    assert estimate(cache) == predicted  # Native Full must not confirm the other group.

    cache.receive(parse([stored(1, kind, block, kv_cache_spec_sliding_window=9)]))
    assert not cache.dispatch_hints[1]
    assert estimate(cache) == predicted
    assert len(cache.source.retained_hashes) == 4 + 16 // block


def test_dispatch_removal_and_clear_preserve_group_boundaries(index, layout, parse, stored, removed):
    cache = index(layout((("full_attention", 4), ("full_attention", 4))))
    dispatch(cache)
    cache.receive(parse([stored(tokens=list(range(4)))]))
    other_hints = dict(cache.dispatch_hints[0])
    cache.receive(parse([removed(1, ["r4"])]))
    assert len(cache.dispatch_hints[1]) == 3  # Known identities remove only that endpoint.
    assert dict(cache.dispatch_hints[0]) == other_hints
    assert len(cache.source.retained_hashes) == 1

    remaining_hints = dict(cache.dispatch_hints[1])
    cache.receive(parse([removed(0, ["unknown-identity"])]))
    assert dict(cache.dispatch_hints[0]) == other_hints
    assert cache.source.diagnostics["removed_unmapped"] == 1
    assert dict(cache.dispatch_hints[1]) == remaining_hints
    assert len(cache.source.retained_hashes) == 1
    cache.receive(parse([{"type": "AllBlocksCleared"}]))
    assert not cache.dispatch_hints and not cache.source.entries and not cache.source.retained_hashes
    assert estimate(cache).estimated_hit_tokens == 0


def test_dispatch_predictions_use_only_expressible_boundaries_and_bounded_history(index, layout):
    cache = index(layout((("full_attention", 4), ("mamba", 6)), unit=12, mode="all"), history_limit=1)
    assert cache.registry.local_hash_unit == 12
    assert dispatch(cache, 25) == 4
    assert [list(hints.values()) for hints in cache.dispatch_hints.values()] == [[24], [24]]
    assert not cache.source.positions.anchors and not cache.source.entries and not cache.source.retained_hashes


@pytest.mark.parametrize(
    ("evicted", "survivor", "position", "expected_hit"), [("r12", "r8", 8, 8), ("r8", "r12", 12, 4)]
)
def test_partial_eviction_keeps_pending_dense_positions(
    index, layout, parse, removed, stored, evicted, survivor, position, expected_hit
):
    cache = index(layout((("full_attention", 4),)))
    cache.receive(parse([stored(parent="r4", hashes=["r8", "r12"], tokens=list(range(4, 12)))]))
    cache.receive(parse([removed(0, [evicted])]))
    assert cache.source.pending and survivor not in cache.source.positions.anchors
    cache.receive(parse([stored(hashes=["r4"], tokens=list(range(4)))]))
    assert not cache.source.pending
    assert cache.source.entries[(0, survivor)].tokens == position
    assert (0, evicted) not in cache.source.entries
    assert estimate(cache, 13).estimated_hit_tokens == expected_hit


def test_rejected_stored_releases_only_its_own_retained_hashes(index, layout, parse, stored, removed):
    cache = index(layout((("full_attention", 4),), unit=4))
    parent = stored(hashes=["r4"], tokens=list(range(4)))
    bad = stored(parent="r4", block=2, hashes=["r6", "r8"], tokens=list(range(4, 8)))
    good = stored(block=8, hashes=["r8"], tokens=list(range(8)))
    cache.receive(parse([bad, good]))
    assert cache.source.pending
    cache.receive(parse([parent]))
    assert not cache.source.pending
    assert cache.source.diagnostics["unrepresentable_remote_endpoint"] == 1
    assert cache.source.retained_hashes == {(0, "r4"): 1, (0, "r8"): 1}
    assert estimate(cache, 9).estimated_hit_tokens == 8
    cache.receive(parse([removed(0, ["r8"])]))
    assert estimate(cache, 9).estimated_hit_tokens == 4


@pytest.mark.parametrize("peer_root", ["same", "different", "unknown"])
def test_peer_positions_are_consumed_lazily_without_copying_residency(
    peer_root, install_metadata, layout, stored, removed
):
    store = KVCacheStore()
    metadata = layout((("full_attention", 8), ("sliding_window", 4)), unit=4, window=9)
    profile = metadata["native_hash_config"]
    profile.update(root_hash_hex="11" * 32, algorithm="sha256", pickle_protocol=5, int_hashes=True)
    install_metadata(store, "a", metadata)
    if peer_root == "different":
        profile["root_hash_hex"] = "22" * 32
    elif peer_root == "unknown":
        del profile["root_hash_hex"]
    install_metadata(store, "b", metadata)

    parser = VLLMKVParser(store.event_context)

    def apply(events, node):
        store.apply_update(parser.parse(msgpack.packb([0, events]), node))

    sparse = [stored(1, "sliding_window", hashes=["p", "x", "q"], kv_cache_spec_sliding_window=9)]
    full = [stored(block=8, hashes=["p", "q"])]
    apply(sparse, "b")
    b = store.group_caches["b"]
    apply(full, "a")
    assert parser.replicas["b"].pending and not parser.replicas["b"].entries

    apply([], "b")
    if peer_root == "same":
        assert not parser.replicas["b"].pending
        assert parser.replicas["b"].entries[(1, "x")].tokens == 12
        assert estimate(b).estimated_hit_tokens == 0  # B has only reported Sliding.
        store.clear_replica("a")
        assert parser.replicas["b"].positions.anchors["p"].tokens == 8
    else:
        assert parser.replicas["b"].pending and not parser.replicas["b"].entries
    apply(full, "b")
    assert not parser.replicas["b"].pending and estimate(b).estimated_hit_tokens == 16
    apply(full + sparse, "a")
    apply([removed(1, ["x"])], "a")
    assert estimate(store.group_caches["a"]).estimated_hit_tokens == 0
    assert estimate(b).estimated_hit_tokens == 16


def test_sparse_gap_with_too_many_candidates_stays_pending(index, layout, stored, removed, parse):
    cache = index(layout((("full_attention", 16), ("sliding_window", 4)), unit=4, window=9))
    tokens = list(range(32))
    cache.receive(parse([stored(block=16, tokens=tokens, hashes=["left", "right"])]))
    cache.receive(
        parse(
            [
                stored(
                    1,
                    "sliding_window",
                    tokens=tokens,
                    hashes=["left", "unknown", "right"],
                    kv_cache_spec_sliding_window=9,
                )
            ]
        )
    )
    assert cache.source.pending and not cache.by_group[1]
    cache.receive(parse([removed(1, ["unknown"])]))
    assert not cache.source.pending and (1, "unknown") not in cache.source.entries


def test_removed_anchor_can_locate_surviving_pending_blocks(index, layout, parse, stored, removed):
    cache = index(layout((("full_attention", 8), ("sliding_window", 4)), unit=4, window=9))
    cache.receive(
        parse([stored(1, "sliding_window", hashes=["p", "x", "q"], kv_cache_spec_sliding_window=9), removed(1, ["p"])])
    )
    cache.receive(parse([stored(block=8, hashes=["p", "q"])]))
    assert not cache.source.pending and (1, "p") not in cache.source.entries
    assert cache.source.entries[(1, "x")].tokens == 12 and estimate(cache).estimated_hit_tokens == 16


def test_concatenated_hashes_recover_after_their_parent_arrives(index, layout, stored, removed, parse):
    raw = layout((("full_attention", 8),), unit=4)
    raw["vllm_version"] = "0.23.0"
    raw["native_hash_config"].update(vllm_version="0.23.0", algorithm="sha256")
    cache = index(raw)
    h4, h8, h12, h16 = (bytes([i]) * 32 for i in range(4))
    parent, child = h4 + h8, h12 + h16
    cache.receive(parse([stored(block=8, tokens=list(range(8, 16)), hashes=[child], parent=parent)]))
    assert cache.source.pending and not cache.source.positions.anchors
    cache.receive(parse([stored(block=8, tokens=list(range(8)), hashes=[parent])]))
    assert not cache.source.pending and cache.source.positions.anchors[str(h12)].tokens == 12

    assert set(cache.source.entries) == {(0, str(parent)), (0, str(child))}
    assert estimate(cache).estimated_hit_tokens == 16
    cache.receive(parse([removed(0, [child])]))
    assert estimate(cache).estimated_hit_tokens == 8
