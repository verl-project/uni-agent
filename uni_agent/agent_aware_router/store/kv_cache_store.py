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

"""Ordered cache events and a single group-aware prefix index per replica."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..types import Layer
from .cache_registry import CacheRegistry, CacheRegistryState, build_cache_registry
from .group_cache import PrefixEstimate, ReplicaCacheIndex

if TYPE_CHECKING:
    from ..collectors.parse import KVCacheUpdate


def _error_reason(error) -> str:
    return str(error.get("reason", "metadata_unavailable") if isinstance(error, Mapping) else error)


class KVCacheStore:
    """Own the engine layouts, stream progress, and per-replica cache indexes."""

    _instance: KVCacheStore | None = None

    def __init__(self) -> None:
        self.registry_generation = 0
        self._event_generations: dict[str, int] = {}
        self.group_caches: dict[str, ReplicaCacheIndex] = {}
        self._replica_registries: dict[str, CacheRegistryState] = {}
        self._metadata_errors: dict[str, str] = {}
        self._capacity_errors: dict[str, str] = {}
        self._gated_replicas: set[str] = set()
        self.block_size: int | None = None
        self._inflight_blocks: dict[str, dict[str, int]] = {}
        self._inflight_pins: dict[str, dict] = {}
        self._lock = threading.Lock()

    @classmethod
    def singleton(cls) -> KVCacheStore:
        """Return the shared singleton instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def registry_state(self, node) -> CacheRegistryState:
        with self._lock:
            return self._node_layout_state_locked(node)

    def hash_schema(self) -> tuple[int, int | None, int]:
        with self._lock:
            unit, lookahead = self._hash_parameters_locked()
            return self.registry_generation, unit, lookahead

    def _hash_parameters_locked(self):
        return next(
            (
                (state.registry.local_hash_unit, state.registry.lookahead_tokens)
                for state in self._replica_registries.values()
                if state.registry is not None
            ),
            (None, 0),
        )

    def _node_layout_state_locked(self, node):
        return self._replica_registries.get(node, CacheRegistryState(reason="replica_metadata_unavailable"))

    def _metadata_status_locked(self, node):
        state = self._node_layout_state_locked(node)
        return {
            "ready": state.status == "registered" and node not in self._metadata_errors,
            "reason": self._metadata_errors.get(node) or state.reason,
            "matching": state.status,
            "capacity_error": self._capacity_errors.get(node),
            "gated": node in self._gated_replicas,
        }

    def metadata_status(self, node):
        with self._lock:
            return self._metadata_status_locked(node)

    def get_cache_status(self):
        with self._lock:
            nodes = self._replica_registries.keys() | self._metadata_errors.keys()
            return {node: self._metadata_status_locked(node) for node in sorted(nodes)}

    def refresh_replica_metadata(self, node, metadata):
        """Apply one validated source snapshot without resetting unrelated caches or holds."""
        with self._lock:
            if not isinstance(metadata, Mapping):
                self._metadata_errors[node] = "invalid_metadata"
                return False
            errors = metadata.get("metadata_errors")
            if errors is not None and not isinstance(errors, Mapping):
                self._metadata_errors[node] = "invalid_metadata_errors"
                return False
            errors = errors or {}
            if "cache_reservation_profile" in errors:
                self._capacity_errors[node] = _error_reason(errors["cache_reservation_profile"])
            elif metadata.get("status") == "ok" or "cache_reservation_profile" in metadata:
                self._capacity_errors.pop(node, None)
            error_reason = next(
                (_error_reason(errors[k]) for k in ("groups", "native_hash_config") if k in errors), None
            )
            if metadata.get("status") != "ok":
                self._metadata_errors[node] = str(metadata.get("reason") or error_reason or "metadata_unavailable")
                return False
            old = self._node_layout_state_locked(node)
            state = build_cache_registry(metadata)
            if not state.has_layout and state.status != "disabled":
                reason = error_reason or state.reason or "invalid_metadata"
                self._metadata_errors[node] = reason
                return False
            registry = state.registry
            if registry is not None:
                for other, peer in self._replica_registries.items():
                    if other == node or peer.registry is None:
                        continue
                    candidate = peer.registry
                    if (
                        registry.local_hash_unit != candidate.local_hash_unit
                        or registry.lookahead_tokens != candidate.lookahead_tokens
                        or (
                            registry.model is not None
                            and candidate.model is not None
                            and registry.model != candidate.model
                        )
                    ):
                        state = replace(
                            state, status="unsupported", registry=None, reason="incompatible_replica_layout"
                        )
                        break
            old_key = old.registry.refresh_key if old.registry else None
            new_key = state.registry.refresh_key if state.registry else None
            changed = old_key != new_key
            old_hash_parameters = self._hash_parameters_locked()
            self._replica_registries[node] = state
            if old_hash_parameters != self._hash_parameters_locked():
                self.registry_generation += 1
            if error_reason is not None:
                self._metadata_errors[node] = error_reason
            else:
                self._metadata_errors.pop(node, None)
            if changed:
                self._drop_cache_locked(node)
                if state.status != "disabled":
                    self._gated_replicas.add(node)
            return bool(changed and state.registry is not None)

    def event_context(self, node: str) -> tuple[CacheRegistry | None, int]:
        """Return a single snapshot of the replica layout and event-stream generation."""
        with self._lock:
            return self._node_layout_state_locked(node).registry, self._event_generations.get(node, 0)

    def apply_update(self, update: KVCacheUpdate) -> bool:
        """Commit translated changes only if the stream and layout are still current."""
        with self._lock:
            node = update.replica_id
            if update.generation != self._event_generations.get(node, 0):
                return False
            if self.block_size is None:
                self.block_size = update.block_size
            if self._node_layout_state_locked(node).registry is not None:
                self._replica_index_locked(node).apply(update)
            return True

    def get_layer_prefix_hit_rate(
        self, node_id: str, hash_strs: list[str], layer: Layer = Layer.GPU, *, query_tokens: int | None = None
    ) -> float:
        if layer != Layer.GPU or not hash_strs:
            return 0.0
        if query_tokens is None:
            _, unit, lookahead = self.hash_schema()
            if not unit:
                return 0.0
            extent = len(hash_strs) * unit
            # Legacy hash-only callers supplied complete blocks and expected
            # their matched fraction. Supply the tail required by the engine.
            estimate = self.estimate_prefixes([node_id], hash_strs, extent + max(1, lookahead))[node_id]
            return estimate.estimated_saved_tokens / extent
        return self.estimate_prefixes([node_id], hash_strs, query_tokens)[node_id].saved_token_rate

    def estimate_prefixes(self, replica_ids, hashes, query_tokens) -> dict[str, PrefixEstimate]:
        with self._lock:
            result = {}
            for node in replica_ids:
                state = self._node_layout_state_locked(node)
                index = self.group_caches.get(node)
                unit = state.registry.local_hash_unit if state.registry else None
                if node in self._gated_replicas and state.status != "disabled":
                    result[node] = PrefixEstimate("warming", 0, query_tokens, 0, unit, "stream_rebuilding")
                elif state.registry is None:
                    result[node] = PrefixEstimate(state.status, 0, query_tokens, 0, None, state.reason)
                elif index is None:
                    result[node] = PrefixEstimate(
                        "warming", 0, query_tokens, state.registry.lookup_limit(query_tokens), unit, "no_events"
                    )
                else:
                    result[node] = index.estimate(hashes, query_tokens)
            return result

    def invalidate_replica(self, replica_id: str) -> None:
        """Discard residency and gate estimates while preserving request holds."""
        with self._lock:
            self._gated_replicas.add(replica_id)
            self._drop_cache_locked(replica_id)

    def mark_replica_ready(self, replica_id: str) -> None:
        """Expose the known resident subset after transport rebuilding."""
        with self._lock:
            self._gated_replicas.discard(replica_id)

    def enable_dispatch_estimates(self, replica_id: str) -> None:
        """Discard the partial view and allow fresh dispatch predictions."""
        with self._lock:
            self._drop_cache_locked(replica_id)
            self._gated_replicas.discard(replica_id)

    def clear_resident_blocks(self, replica_id: str) -> None:
        """Clear residency without changing request holds or gating state."""
        with self._lock:
            self._drop_cache_locked(replica_id)

    def clear_replica(self, replica_id: str) -> None:
        """Discard residency and request reservations without changing stream progress."""
        with self._lock:
            self._drop_cache_locked(replica_id)
            self._inflight_blocks.pop(replica_id, None)
            for rid in [rid for rid, marker in self._inflight_pins.items() if marker["replica"] == replica_id]:
                del self._inflight_pins[rid]

    def per_replica_block_counts(self) -> dict[str, int]:
        """Count reported group/hash identities, including unresolved Stored events."""
        with self._lock:
            return {node: index.retained_blocks for node, index in self.group_caches.items()}

    def _drop_cache_locked(self, node):
        self.group_caches.pop(node, None)
        self._event_generations[node] = self._event_generations.get(node, 0) + 1

    def _replica_index_locked(self, node):
        index = self.group_caches.get(node)
        if index is None:
            registry = self._node_layout_state_locked(node).registry
            index = self.group_caches[node] = ReplicaCacheIndex(registry, node)
        return index

    def record_dispatch_blocks(self, replica_id: str, hashes: list[str]) -> int:
        """Record group-aligned prefix predictions for this replica."""
        with self._lock:
            registry = self._node_layout_state_locked(replica_id).registry
            if not hashes or registry is None or replica_id in self._gated_replicas:
                return 0
            return self._replica_index_locked(replica_id).record_dispatch(hashes)

    def incr_block_refs(self, replica_id: str, hash_strs: list[str]) -> None:
        """Add one reference to every hash on ``replica_id`` (multiset insert).

        Deduplicated by hash: a hash already referenced counts once more per
        ``incr_block_refs`` call, not once per block. Blocks already resident in
        the prefix cache are ref'd too. Empty ``hash_strs`` is a no-op.
        """
        with self._lock:
            held = self._inflight_blocks.setdefault(replica_id, {})
            for h in hash_strs:
                held[h] = held.get(h, 0) + 1

    def decr_block_refs(self, replica_id: str, hash_strs: list[str]) -> None:
        """Drop one reference to every hash on ``replica_id`` (multiset remove).

        A hash leaves the table when its last reference goes. ``hash_strs`` must
        mirror the references previously added for them to reach zero.
        """
        with self._lock:
            held = self._inflight_blocks.get(replica_id)
            if not held:
                return
            for h in hash_strs:
                ref_cnt = held.get(h, 0) - 1
                if ref_cnt > 0:
                    held[h] = ref_cnt
                else:
                    held.pop(h, None)

    def inflight_block_count(self, replica_id: str) -> int:
        """Number of distinct hashes currently referenced on ``replica_id``."""
        with self._lock:
            return len(self._inflight_blocks.get(replica_id, {}))

    def put_marker(self, request_id: str, replica_id: str, hash_strs: list[str]) -> None:
        """Store a per-request snapshot row (overwrites any previous row).

        Caller-defined payload; the caller owns its semantics.
        """
        with self._lock:
            self._inflight_pins[request_id] = {"replica": replica_id, "hashes": list(hash_strs)}

    def get_marker(self, request_id: str) -> dict[str, Any] | None:
        """Return a copy of ``request_id``'s marker row without clearing it (``None`` if absent)."""
        with self._lock:
            marker = self._inflight_pins.get(request_id)
            if marker is None:
                return None
            return {"replica": marker["replica"], "hashes": list(marker["hashes"])}

    def pop_marker(self, request_id: str) -> dict[str, Any] | None:
        """Remove and return ``request_id``'s marker row (``None`` if absent).

        Read-and-clear is one locked step, so a duplicated consumer can never
        process the same row twice — the second one finds no row.
        """
        with self._lock:
            return self._inflight_pins.pop(request_id, None)
