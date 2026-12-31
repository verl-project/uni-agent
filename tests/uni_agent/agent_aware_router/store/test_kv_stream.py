"""Ordered cache boundaries with authoritative engine layouts."""

import msgpack
import pytest

from uni_agent.agent_aware_router.collectors.parse.vllm.kv import VLLMKVParser
from uni_agent.agent_aware_router.store.kv_cache_store import KVCacheStore
from uni_agent.agent_aware_router.utils.hash import get_prefix_hashes_incremental

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.fixture
def stream():
    cache = KVCacheStore()
    parser = VLLMKVParser(cache.event_context)

    def send(events, node="a"):
        cache.apply_update(parser.parse(msgpack.packb([0, events]), node))

    return cache, parser, send


def _old_stored(remote="cached", tokens=None, block=4):
    return ["BlockStored", [remote], None, list(range(block)) if tokens is None else tokens, block, None, None]


def _estimate(cache, node="a", tokens=None, unit=4):
    tokens = list(range(5)) if tokens is None else tokens
    hashes, _ = get_prefix_hashes_incremental(tokens, unit, 0, 0)
    return cache.estimate_prefixes([node], [str(value) for value in hashes], len(tokens))[node]


def test_clear_discards_old_positions_and_pending_only_for_its_publisher(stream, layout, install_metadata, stored):
    cache, parser, send = stream
    for node in ("a", "b"):
        install_metadata(cache, node, layout((("full_attention", 4),), unit=4))

    before = _old_stored("old")
    after = _old_stored("new", list(range(4, 8)))
    waiting = stored(parent="new", tokens=list(range(8, 12)), hashes=["child"])
    send([before], "b")
    send([before, waiting])
    assert parser.replicas["a"].pending
    send([before, ["AllBlocksCleared"], after])

    source = parser.replicas["a"]
    assert source.epoch == 1 and not source.pending
    assert set(source.positions.anchors) == {"new"}
    assert _estimate(cache).estimated_hit_tokens == 0
    assert _estimate(cache, tokens=list(range(4, 9))).estimated_hit_tokens == 4
    assert _estimate(cache, "b").estimated_hit_tokens == 4
    assert cache.per_replica_block_counts() == {"a": 1, "b": 1}


@pytest.mark.parametrize("initial_state", ["missing", "not_ready", "disabled", "multiple_groups"])
def test_untagged_event_requires_an_unambiguous_layout_then_recovers(
    initial_state, stream, layout, install_metadata, stored
):
    cache, _, send = stream
    if initial_state != "missing":
        raw = layout()
        raw["status"] = "not_ready" if initial_state == "not_ready" else "ok"
        raw["cache_config"]["enable_prefix_caching"] = initial_state != "disabled"
        install_metadata(cache, "a", raw)

    initial_schema = cache.hash_schema()
    send([_old_stored(), _old_stored(block=2)])
    if initial_state == "missing":
        send([stored()])
    assert _estimate(cache).estimated_hit_tokens == 0
    assert not any(cache.per_replica_block_counts().values())
    assert cache.hash_schema() == initial_schema

    install_metadata(cache, "a", layout((("full_attention", 4),), unit=4))
    generation, unit, _ = cache.hash_schema()
    assert generation > initial_schema[0] and unit == 4
    assert _estimate(cache).estimated_hit_tokens == 0
    send([_old_stored()])
    assert _estimate(cache).estimated_hit_tokens == 4


@pytest.mark.parametrize("sparse", [False, True], ids=["unindexed-tail", "sparse-range"])
def test_old_full_tail_adapter_does_not_trim_sparse_token_ranges(sparse, stream, layout, install_metadata):
    cache, parser, send = stream
    install_metadata(cache, "a", layout((("full_attention", 4),), unit=4))
    tokens = list(range(16 if sparse else 9))
    event = ["BlockStored", ["r8", "r12", "r16"] if sparse else ["r4", "r8"], None, tokens, 4, None, None]
    send([event])
    assert _estimate(cache, tokens=list(range(17))).estimated_hit_tokens == (0 if sparse else 8)
    if sparse:
        assert parser.replicas["a"].pending[0][1].raw_token_ids == tuple(tokens)


@pytest.mark.parametrize("medium", ["CPU", "SSD"])
def test_untagged_external_events_do_not_invalidate_known_gpu_groups(medium, stream, layout, stored, install_metadata):
    cache, _, send = stream
    install_metadata(cache, "a", layout())
    events = [stored(), stored(1, "mamba", 8, hashes=["r16"])]
    send(events)
    assert _estimate(cache, tokens=list(range(17)), unit=2).estimated_hit_tokens == 16
    counts = cache.per_replica_block_counts()
    external = [
        ["BlockStored", ["r16"], None, list(range(16)), 16, None, medium],
        ["BlockRemoved", ["r16"], medium],
    ]
    send(external)
    assert _estimate(cache, tokens=list(range(17)), unit=2).estimated_hit_tokens == 16
    assert cache.per_replica_block_counts() == counts
