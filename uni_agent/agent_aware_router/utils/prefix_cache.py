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

"""Per-request incremental cache: skip re-hashing the unchanged prefix across turns."""

from __future__ import annotations

from array import array

import xxhash

from ..store.contracts import RoutingState
from .hash import get_prefix_hashes_incremental


def resolve_prefix_hashes(
    prompt_ids: list[int],
    request_id: str | None,
    store: RoutingState,
) -> list[str]:
    """Return ``str(h)`` for each full-block chained prefix hash of ``prompt_ids``.

    Gateway branches can share a session ID without sharing a token prefix.
    Only extend a checkpoint if its complete blocks still match the prompt.
    Returns ``[]`` when ``block_size`` is unknown.
    """
    block_size = store.kv.get_block_size()
    if not block_size or block_size <= 0:
        return []

    if request_id is None:
        hashes, _ = get_prefix_hashes_incremental(prompt_ids, block_size, 0, 0)
        return [str(h) for h in hashes]

    # Fingerprint complete blocks only. The last partial block was never hashed.
    # This adds a linear scan but avoids retaining each session's token IDs.
    end = len(prompt_ids) // block_size * block_size
    tokens = memoryview(array("I", prompt_ids if end == len(prompt_ids) else prompt_ids[:end]))
    cached = store.requests.get_prefix_cache(request_id)
    prefix: list[str] = []
    parent = 0
    if cached and cached.get("block_size") == block_size:
        previous = len(cached["hash_strs"]) * block_size
        if previous <= end and cached.get("digest") == xxhash.xxh3_128_hexdigest(tokens[:previous]):
            if previous == end:
                return cached["hash_strs"]
            prefix, parent = cached["hash_strs"], cached["parent_hash"]

    tail, parent = get_prefix_hashes_incremental(prompt_ids, block_size, parent, len(prefix))
    hash_strs = prefix + [str(h) for h in tail]
    store.requests.set_prefix_cache(
        request_id,
        {
            "hash_strs": hash_strs,
            "parent_hash": parent,
            "block_size": block_size,
            "digest": xxhash.xxh3_128_hexdigest(tokens),
        },
    )
    return hash_strs
