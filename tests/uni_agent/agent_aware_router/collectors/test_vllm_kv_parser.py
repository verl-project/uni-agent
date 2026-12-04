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

"""Native KV frames preserve ordered event semantics without cache state."""

from __future__ import annotations

import logging

import msgpack
import pytest
from conftest import mapping_event

from uni_agent.agent_aware_router.collectors.parse.vllm import kv_event as kv_decoder
from uni_agent.agent_aware_router.collectors.parse.vllm.kv import VLLMKVParser


def _stored_event(block_hash, parent, token_ids, block_size, medium):
    return ["BlockStored", [block_hash], parent, token_ids, block_size, None, medium]


def _frame(batch):
    return msgpack.packb(batch)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("wire_format", ["array", "mapping"])
@pytest.mark.parametrize("replay", [False, True])
def test_mixed_media_preserve_order_and_identity_fields(wire_format, replay):
    """Wire decoding preserves the order and source fields for translation."""
    non_gpu_medium = "cpu"
    parser = VLLMKVParser()
    events = [
        _stored_event("rh_gpu", None, [1, 2], 2, "GPU"),
        _stored_event("rh_gpu", None, [9, 8, 7, 6], 4, non_gpu_medium),
        ["BlockRemoved", ["rh_gpu"], non_gpu_medium],
        _stored_event("rh_child", "rh_gpu", [3, 4], 2, "GPU"),
    ]
    if wire_format == "mapping":
        events = [mapping_event(event) for event in events]
    payload = [[0, events[:2]], [1, events[2:]]] if replay else [0, events]
    update = parser.decode(_frame(payload), "node1")

    assert [event.event_type for event in update] == ["stored", "stored", "removed", "stored"]
    assert [event.medium for event in update] == ["GPU", non_gpu_medium, non_gpu_medium, "GPU"]
    assert [event.block_hashes for event in update] == [["rh_gpu"], ["rh_gpu"], ["rh_gpu"], ["rh_child"]]
    assert update[1].raw_token_ids == (9, 8, 7, 6)
    assert update[1].block_size == 4
    assert update[-1].parent_block_hash == "rh_gpu"
    assert update[-1].raw_token_ids == (3, 4)
    assert all(event.replica_id == "node1" for event in update)
    assert parser.decode(_frame([1, [events[-1]]]), "node2")[0].parent_block_hash == "rh_gpu"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("medium", [None, "GPU", "gpu"])
def test_legacy_medium_defaults_to_gpu_without_inventing_a_layout(medium):
    parser = VLLMKVParser()
    events = [_stored_event("rh", None, [1, 2], 2, medium), ["BlockRemoved", ["rh"], medium]]

    update = parser.decode(_frame([0, events]), "node1")

    assert [event.medium for event in update] == ["GPU" if medium is None else medium] * 2
    assert all(event.group_idx is None and event.kind is None for event in update)
    assert update[0].raw_token_ids == (1, 2)
    assert update[1].block_hashes == ["rh"]


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    ("payload", "error"),
    [
        (b"\xc1\xc1\xc1", "FormatError"),
        (msgpack.packb([0, {}]), "ValueError"),
        (msgpack.packb("private-cache-field" * 4)[:-1] + b"\xff", "UnicodeDecodeError"),
    ],
)
def test_parse_failure_reports_real_exception(payload, error):
    """Invalid msgpack must log the actual error without inventing cache events."""
    records = []
    capture = logging.Handler()
    capture.emit = records.append
    capture.setLevel(logging.WARNING)
    module_logger = logging.getLogger(VLLMKVParser.__module__)
    module_logger.addHandler(capture)
    try:
        assert VLLMKVParser.decode(payload, "node1") is None
    finally:
        module_logger.removeHandler(capture)

    text = "\n".join(record.getMessage() for record in records)
    assert text == f"Invalid KV event payload from node1 ({error}, {len(payload)} bytes)"


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize("medium", [None, "GPU", "CPU"])
def test_mapping_matches_array_normalization(medium):
    """Named and positional fields retain the same native identities and full token range."""
    array_events = [
        ["BlockStored", [101, 102], 100, [1, 2, 3, 4], 2, None, medium, None, None, 0, "full_attention"]
        + [None, "REMOTE", "external"],
        ["BlockRemoved", [101], medium, 0, "REMOTE", "external"],
        ["AllBlocksCleared"],
        ["BlockStored", [103], None, list(range(17)), 8, None, medium, None, [None], 1, "mamba"],
    ]
    mapping_events = [mapping_event(event) for event in array_events]
    mapping_events[0]["future_field"] = "ignored"
    if medium is None:
        for event in mapping_events:
            event.pop("medium", None)
    parser = VLLMKVParser()
    expected = parser.decode(_frame([0, array_events, 0]), "node1")
    actual = parser.decode(_frame([0, mapping_events, 0]), "node1")

    assert actual == expected
    assert [event.event_type for event in actual] == ["stored", "removed", "clear", "stored"]
    assert all(event.replica_id == "node1" for event in actual)
    assert actual[2].block_hashes == []
    assert all((event.locality, event.ownership) == ("REMOTE", "external") for event in actual[:2])
    assert expected[0].parent_block_hash == "100"
    assert expected[-1].raw_token_ids == tuple(range(17))
    assert expected[-1].block_hashes == ["103"]
    assert (expected[-1].group_idx, expected[-1].kind, expected[-1].block_size) == (1, "mamba", 8)


@pytest.mark.cpu
@pytest.mark.level0
def test_malformed_events_emit_one_warning_per_batch_and_keep_valid_sibling(caplog, monkeypatch):
    bad_stored = {
        "type": "BlockStored",
        "block_hashes": "private-event-value",
        "parent_block_hash": None,
        "token_ids": [1, 2],
        "block_size": 2,
    }
    bad_removed = {"type": "BlockRemoved", "block_hashes": [7], "medium": "GPU", "group_idx": -1}
    valid = {"type": "BlockRemoved", "block_hashes": [7]}
    module_logger = kv_decoder.logger
    monkeypatch.setattr(module_logger, "propagate", False)
    module_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=module_logger.name):
            parser = VLLMKVParser()
            events = [bad_stored, bad_removed, {"type": "BlockStored"}, ["CacheClearStarted"], valid]
            update = parser.decode(_frame([0, events]), "node1")
            records = [record for record in caplog.records if record.name == module_logger.name]
            assert len(records) == 1 and records[0].levelno == logging.WARNING
            message = records[0].getMessage()
            assert "node=node1, count=3, first_type=stored" in message
            assert "block_hashes must be a list or tuple" in message
            assert "private-event-value" not in message
            assert len(update) == 1 and update[0].block_hashes == ["7"]
            caplog.clear()
            assert len(parser.decode(_frame([1, [valid]]), "node1")) == 1
            assert not caplog.records
    finally:
        module_logger.removeHandler(caplog.handler)


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    "tag,wire_format,bad_hashes",
    [
        ("BlockStored", "array", "101"),
        ("BlockRemoved", "mapping", b"101"),
        ("BlockStored", "mapping", {"101": "ignored"}),
        ("BlockRemoved", "array", [True]),
        ("BlockStored", "mapping", [None]),
        ("BlockRemoved", "mapping", [{}]),
    ],
)
def test_bad_hashes_skip_only_the_malformed_row(tag, wire_format, bad_hashes):
    bad = [tag, bad_hashes, None, [20, 21], 2, None, "GPU"] if tag == "BlockStored" else [tag, bad_hashes, "GPU", 0]
    valid = _stored_event(200, None, [10, 11], 2, "GPU")
    if wire_format == "mapping":
        bad, valid = mapping_event(bad), mapping_event(valid)
    assert VLLMKVParser.decode(_frame([0, [bad]]), "node1") == []
    decoded = VLLMKVParser.decode(_frame([0, [bad, valid]]), "node1")
    assert len(decoded) == 1 and decoded[0].is_store
    assert decoded[0].block_hashes == ["200"] and decoded[0].raw_token_ids == (10, 11)


@pytest.mark.cpu
@pytest.mark.level0
def test_unexpected_decode_error_is_not_swallowed(monkeypatch):
    def broken_unpack(payload, **kwargs):
        raise RuntimeError("unexpected decode error")

    monkeypatch.setattr("uni_agent.agent_aware_router.collectors.parse.vllm.kv.msgpack.unpackb", broken_unpack)
    with pytest.raises(RuntimeError, match="unexpected decode error"):
        VLLMKVParser.decode(_frame([0, []]), "node1")
