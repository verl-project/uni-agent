# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Canonical token estimates after unsequenced Stored, Removed, and Clear."""

import pytest
from conftest import BLOCK_SIZE, REPLICA_ID, FakeZMQTransport, kv_payload, mapping_event

from uni_agent.agent_aware_router.collectors.collector import Collector
from uni_agent.agent_aware_router.collectors.parse.vllm.kv import VLLMKVParser
from uni_agent.agent_aware_router.store.data_store import DataStore
from uni_agent.agent_aware_router.utils.hash import get_prefix_hashes_incremental

LONG_IDS = list(range(2 * BLOCK_SIZE))


def estimate(store, tokens):
    hashes = [str(h) for h in get_prefix_hashes_incremental(tokens, BLOCK_SIZE, 0, 0)[0]]
    return store.kv.estimate_prefixes([REPLICA_ID], hashes, len(tokens))[REPLICA_ID]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("removed_hash,expected_hit", [(102, BLOCK_SIZE), (101, 0)])
def test_wire_events_change_prefix_hit_rate(removed_hash, expected_hit, layout, install_metadata):
    store = DataStore()
    install_metadata(store, REPLICA_ID, layout((("full_attention", BLOCK_SIZE),), unit=BLOCK_SIZE))
    collector = Collector(FakeZMQTransport([]), VLLMKVParser())

    def apply(event):
        update = collector._parser.parse(kv_payload(mapping_event(event)), REPLICA_ID)
        assert update is not None
        collector._sink.apply_kv(update)

    try:
        apply(["BlockStored", [101], None, LONG_IDS[:BLOCK_SIZE], BLOCK_SIZE, None, "GPU"])
        apply(["BlockStored", [102], 101, LONG_IDS[BLOCK_SIZE:], BLOCK_SIZE, None, "GPU"])
        for tokens, expected in [(LONG_IDS[:BLOCK_SIZE], 0), (LONG_IDS, BLOCK_SIZE), (LONG_IDS + [999], len(LONG_IDS))]:
            result = estimate(store, tokens)
            assert result.estimated_hit_tokens == expected
            assert result.hit_rate == pytest.approx(expected / len(tokens))
        apply(["BlockRemoved", [removed_hash], "GPU"])
        assert estimate(store, LONG_IDS + [999]).estimated_hit_tokens == expected_hit
        apply(["AllBlocksCleared"])
        assert estimate(store, LONG_IDS + [999]).estimated_hit_tokens == 0
    finally:
        collector.stop()
