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

"""Translate vLLM cache events to ordered operations on local prefix hashes."""

from __future__ import annotations

import logging
import time
from collections import ChainMap, Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import islice, pairwise
from typing import Literal, NamedTuple

import msgpack

from ....store.cache_registry import CacheGroupSpec, CacheRegistry
from ....utils.hash import get_prefix_hashes_incremental
from ..base import KVBlockChange, KVCacheUpdate, Parser
from .kv_event import KVCacheEvent

logger = logging.getLogger(__name__)


class VLLMKVParser(Parser):
    """The collector serializes parse and subscription reset on its event loop."""

    def __init__(self, event_context: Callable[[str], tuple[CacheRegistry | None, int]] | None = None):
        if event_context is None:
            from ....store.kv_cache_store import KVCacheStore

            event_context = KVCacheStore.singleton().event_context
        self._event_context = event_context
        self.replicas: dict[str, ReplicaHashMap] = {}

    @property
    def stats(self) -> dict[str, int]:
        counts = Counter()
        for replica in self.replicas.values():
            counts.update(replica.diagnostics)
        return dict(counts)

    def reset_replica(self, replica_id: str) -> None:
        state = self.replicas.pop(replica_id, None)
        if state is not None:
            state.clear()

    @staticmethod
    def decode(raw_data: bytes | str, replica_id: str) -> list[KVCacheEvent] | None:
        if isinstance(raw_data, str):
            return None
        try:
            raw = msgpack.unpackb(raw_data, raw=False)
            if not isinstance(raw, list) or not raw:
                raise ValueError(f"Unexpected msgpack format (type={type(raw).__name__})")
            batches = raw if isinstance(raw[0], list) else [raw]
            return [event for batch in batches for event in KVCacheEvent.from_raw(batch, replica_id)]
        except (msgpack.UnpackException, ValueError, TypeError) as exc:
            logger.warning(
                "Invalid KV event payload from %s (%s, %d bytes)", replica_id, type(exc).__name__, len(raw_data)
            )
            return None

    def parse(self, raw_data: bytes | str, replica_id: str) -> KVCacheUpdate | None:
        context = self._event_context(replica_id)
        events = self.decode(raw_data, replica_id)
        return None if events is None else self._translate(events, replica_id, context)

    def _translate(
        self, events: list[KVCacheEvent], replica_id: str, context: tuple[CacheRegistry | None, int]
    ) -> KVCacheUpdate:
        registry, generation = context
        state = self.replicas.get(replica_id)
        if state is not None and state.generation != generation:
            self.reset_replica(replica_id)
            state = None
        update = KVCacheUpdate(replica_id, generation=generation)
        for event in events:
            if event.is_store and event.raw_token_ids is not None and event.storage_domain == ("GPU", "LOCAL", None):
                update.block_size = event.block_size
                break
        if registry is None:
            if any(event.is_clear for event in events):
                update.changes.append(KVBlockChange("clear"))
            return update
        if state is None:
            positions = None
            if registry.position_key is not None:
                positions = next(
                    (
                        peer.positions
                        for peer in self.replicas.values()
                        if peer.registry.position_key == registry.position_key
                    ),
                    None,
                )
            state = self.replicas[replica_id] = ReplicaHashMap(registry, replica_id, generation, positions=positions)
        state.translate(events, update)
        return update


@dataclass(frozen=True)
class CacheEndpoint:
    local_hash: str
    tokens: int


class PrefixPositions:
    """Wire hash to local prefix position. Residency always belongs to a replica."""

    def __init__(self):
        self.anchors: OrderedDict[str, CacheEndpoint] = OrderedDict()
        self.references: Counter[str] = Counter()
        self.revision = 0


class _PendingStore(NamedTuple):
    enqueued_at: float
    event: KVCacheEvent
    retained: Counter[str]


class ReplicaHashMap:
    """Translate one publisher's wire IDs, preserving outstanding copies on retry.

    entries pins the observed positions required to translate future removals.
    Only local-prefix membership changes cross the StoreUpdater boundary.
    """

    def __init__(
        self,
        registry,
        replica_id,
        generation=0,
        *,
        pending_limit=1024,
        pending_ttl=60.0,
        history_limit=8192,
        positions=None,
    ):
        self.registry = registry
        self.replica_id = replica_id
        self.generation = generation
        self.positions = positions if positions is not None else PrefixPositions()
        self.entries: dict[tuple[int, str], CacheEndpoint] = {}
        # Incremental Stored/Removed counts, independent of hash resolution.
        # Partial aliases may share physical blocks.
        self.retained_hashes: Counter[tuple[int, str]] = Counter()
        self.pending: list[_PendingStore] = []
        self.pending_limit = pending_limit
        self.pending_ttl = pending_ttl
        self.history_limit = history_limit
        self.epoch = 0
        self.status = "warming"
        self.reason: str | None = "no_events"
        self.diagnostics: Counter[str] = Counter()
        self._small_events: set[tuple[int, int]] = set()
        self._retried_revision: int | None = self.positions.revision

    def clear(self) -> None:
        self.epoch += 1
        if self.registry.position_key is None:
            self.positions.anchors.clear()
            self.positions.references.clear()
        else:
            for _, remote in self.entries:
                self._unreference(remote)
            self._prune_anchors()
        self.entries.clear()
        self.retained_hashes.clear()
        self.pending.clear()
        self._small_events.clear()
        self._retried_revision = self.positions.revision
        self.status, self.reason = "ready", None

    def _reject_event(self, reason: str) -> None:
        """Consume an uninterpretable event without erasing known residency."""
        self.diagnostics[reason] += 1
        if self.diagnostics[reason] == 1:
            logger.warning("Skipping KV event: replica=%s epoch=%s reason=%s", self.replica_id, self.epoch, reason)

    def translate(self, events: list[KVCacheEvent], update: KVCacheUpdate) -> None:
        changes = update.changes
        # Drop stale waiting references before new events or peer identities can resolve them.
        self._expire_pending(changes)
        # Share token hashing between group events within this received batch.
        chains: dict[tuple, dict[int, str]] = {}
        for event in events:
            if event.is_clear:
                changes.append(KVBlockChange("clear"))
                self.clear()
                chains.clear()
                continue
            self._apply_event(event.for_layout(self.registry), chains, changes)
        self._retry(chains, changes)
        self._prune_anchors()
        update.status, update.reason = self.status, self.reason
        update.retained_blocks = len(self.retained_hashes)

    def _apply_event(self, event: KVCacheEvent, chains: dict, changes) -> None:
        """Filter and dispatch one non-Clear event, preserving its state transition."""
        domain = event.storage_domain
        if domain is None:
            self._reject_event("missing_or_unknown_medium")
            return
        if domain != ("GPU", "LOCAL", None):
            # These sources cannot establish identities for local GPU
            # events either. Their removal cannot delete local entries.
            self.diagnostics["excluded_storage_domain"] += 1
            return
        try:
            group = self.registry.group(event.group_idx)
        except KeyError:
            reason = f"unregistered_group:{event.group_idx}"
            self._reject_event(reason)
            return
        if not group.participates:
            return
        if event.is_remove:
            for remote in event.block_hashes:
                endpoint = self.positions.anchors.get(remote)
                if endpoint is None:
                    self.diagnostics["removed_unmapped"] += 1
                else:
                    changes.append(KVBlockChange("forget_hint", group.group_idx, endpoint.local_hash))
            self._remove(group.group_idx, event.block_hashes, changes)
        elif event.is_store:
            if not self._accept_stored_event(event, group):
                return
            resolved = self._store(event, chains, changes)
            self._record_stored_result(event, group.group_idx, resolved, changes)
        if self.status == "warming":
            self.status, self.reason = "ready", None

    def _accept_stored_event(self, event: KVCacheEvent, group: CacheGroupSpec) -> bool:
        """Check Stored identity eligibility and diagnose supported partial events."""
        if event.kind != group.kind or (group.match_kind == "sliding" and event.sliding_window != group.sliding_window):
            reason = f"group_metadata_mismatch:{group.group_idx}"
            self._reject_event(reason)
            return False
        lookahead = self.registry.lookahead_tokens
        rows = event.lookahead_token_ids
        if rows is not None and any(len(row) != lookahead for row in rows):
            self._reject_event("lookahead_length_mismatch")
            return False
        if lookahead and rows is None:
            self._reject_event("missing_event_lookahead")
            return False
        if event.lora_id not in (None, 0) or event.lora_name or any(event.extra_keys or ()):
            self.diagnostics["excluded_cache_identity"] += 1
            return False
        if event.block_size < group.block_size:
            self.diagnostics["smaller_event_block_size"] += 1
            warning_key = (group.group_idx, event.block_size)
            if warning_key not in self._small_events:
                self._small_events.add(warning_key)
                logger.warning(
                    "Smaller KV event block size: replica=%s epoch=%s group=%s group_block_size=%s "
                    "event_block_size=%s local_hash_unit=%s",
                    self.replica_id,
                    self.epoch,
                    group.group_idx,
                    group.block_size,
                    event.block_size,
                    self.registry.local_hash_unit,
                )
        return True

    def _record_stored_result(self, event: KVCacheEvent, group_idx: int, resolved: bool | None, changes) -> None:
        """Count one arrival and defer unresolved events when the layout is supported.

        Retries resolve previously counted arrivals and must not call this method.
        """
        if resolved is not None:
            self.retained_hashes.update((group_idx, remote) for remote in event.block_hashes)
        if resolved is not False:
            return
        if event.parent_block_hash is not None and event.parent_block_hash not in self.positions.anchors:
            self.diagnostics["parent_unresolved"] += 1
        for pending in self.pending:
            if pending.event == event:
                pending.retained.update(event.block_hashes)
                break
        else:
            self.pending.append(_PendingStore(time.monotonic(), event, Counter(event.block_hashes)))
        excess = len(self.pending) - self.pending_limit
        if excess > 0:
            self._drop_pending(excess, "pending_overflow", changes)

    def _store(self, event: KVCacheEvent, chains: dict, changes, evicted: frozenset[str] = frozenset()) -> bool | None:
        """Return True if resolved, False if waiting for identities, None if rejected."""
        if not event.block_hashes:
            return True
        if event.raw_token_ids is None:
            return self._reject_event("missing_tokens")
        resolved = self._resolve_local_endpoints(event, chains, evicted)
        if resolved is False or resolved is None:
            return resolved
        for remote, endpoint in resolved:
            if remote not in evicted:
                self._put(remote, endpoint, event.group_idx, changes)
        return True

    def _sparse_ends(self, event, parent):
        """Return relative ends when all unknowns fit exactly between observed anchors."""
        ends = []
        left_index = None
        for index, remote in enumerate(event.block_hashes):
            endpoint = self.positions.anchors.get(remote)
            end = endpoint.tokens - parent.tokens if endpoint is not None else None
            if left_index is not None and end is not None and index > left_index + 1:
                start = ends[left_index]
                if end - start == (index - left_index) * event.block_size and start % event.block_size == 0:
                    ends[left_index + 1 :] = range(start + event.block_size, end, event.block_size)
            ends.append(end)
            if end is not None:
                left_index = index
        return ends

    def _resolve_local_endpoints(
        self, event: KVCacheEvent, chains: dict, evicted: frozenset[str]
    ) -> list[tuple[str, CacheEndpoint]] | Literal[False] | None:
        """Resolve token endpoints; False waits for dependencies and None rejects."""
        unit = self.registry.local_hash_unit
        parent = CacheEndpoint("0", 0)
        if event.parent_block_hash is not None:
            parent = self.positions.anchors.get(event.parent_block_hash)
            if parent is None:
                return False
        tokens = event.raw_token_ids
        if not tokens or len(tokens) % unit or parent.tokens % unit:
            return self._reject_event("unrepresentable_event_boundary")
        dense = len(tokens) == len(event.block_hashes) * event.block_size
        if dense:
            ends = range(event.block_size, len(tokens) + 1, event.block_size)
        else:
            ends = self._sparse_ends(event, parent)
        if evicted and not dense:
            # Use the original order (including removed anchors) to locate the
            # surviving hashes; publish and retry only the surviving copies.
            kept = [i for i, remote in enumerate(event.block_hashes) if remote not in evicted]
            if not kept:
                return []
            ends = [ends[i] for i in kept]
            rows = event.lookahead_token_ids
            event = replace(
                event,
                block_hashes=[event.block_hashes[i] for i in kept],
                lookahead_token_ids=tuple(rows[i] for i in kept) if rows is not None else None,
            )
        if not dense:
            if None in ends:
                return False
            if ends[0] <= 0 or ends[-1] > len(tokens) or any(a >= b for a, b in pairwise(ends)):
                return self._reject_event("sparse_endpoint_mismatch")
        lookahead = self.registry.lookahead_tokens
        if lookahead:
            tokens = event.hash_input_tokens(ends, lookahead)
            if tokens is None:
                return self._reject_event("inconsistent_lookahead_tokens")
        chain = self._local_hash_chain(parent, tokens, chains)
        resolved = []
        for remote, offset in zip(event.block_hashes, ends, strict=True):
            end = parent.tokens + offset
            if end not in chain:
                return self._reject_event("unrepresentable_remote_endpoint")
            endpoint = CacheEndpoint(chain[end], end)
            known = self.positions.anchors.get(remote)
            if known is not None and known != endpoint:
                return self._reject_event("sparse_endpoint_mismatch")
            resolved.append((remote, endpoint))
        if len(set(event.block_hashes)) != len(resolved):
            return self._reject_event("duplicate_block_endpoint")
        if (
            event.coarse_bytes
            and self.registry.concatenated_sha256
            and self.registry.group(event.group_idx).match_kind == "full"
        ):
            # Validate all aliases before publishing any position from this event.
            aliases = {}
            known_positions = ChainMap(aliases, dict(resolved), self.positions.anchors)
            for remote, endpoint in resolved:
                start = endpoint.tokens - event.block_size
                if remote in evicted or start < parent.tokens:
                    continue
                for i, alias in enumerate(event.unit_hashes(remote, unit), 1):
                    pos = start + i * unit
                    fine = CacheEndpoint(chain[pos], pos)
                    if known_positions.get(alias, fine) != fine:
                        return self._reject_event("conflicting_unit_hash")
                    aliases[alias] = fine
            for alias, fine in aliases.items():
                self._remember_position(alias, fine)
        return resolved

    def _local_hash_chain(self, parent: CacheEndpoint, tokens, chains: dict) -> dict[int, str]:
        """Reuse token hashing across group events within the current batch."""
        unit = self.registry.local_hash_unit
        key = (parent, tokens)
        chain = chains.get(key)
        if chain is None:
            values, _ = get_prefix_hashes_incremental(
                tokens, unit, int(parent.local_hash), 0, lookahead=self.registry.lookahead_tokens
            )
            chain = {parent.tokens + i * unit: str(value) for i, value in enumerate(values, start=1)}
            chains[key] = chain
        return chain

    def _remember_position(self, remote, endpoint):
        if remote not in self.positions.anchors:
            self.positions.revision += 1
        self.positions.anchors[remote] = endpoint
        self.positions.anchors.move_to_end(remote)

    def _put(self, remote, endpoint, group, changes):
        self._remember_position(remote, endpoint)
        key = (group, remote)
        if key not in self.entries:
            self.positions.references[remote] += 1
            self.entries[key] = endpoint
            changes.append(KVBlockChange("add", group, endpoint.local_hash))

    def _remove(self, group: int, hashes: list[str], changes) -> None:
        removals = Counter(hashes)
        self._release_hashes(group, removals, changes)
        if not self.pending:
            return
        # Charge removals to confirmed copies first. Pending arrivals own at
        # most the total still retained for each hash; a later rejection
        # must only roll back that arrival's surviving copies.
        remaining = {remote: self.retained_hashes[group, remote] for remote in removals}
        for item in self.pending:
            if item.event.group_idx != group:
                continue
            for remote in remaining.keys() & item.retained.keys():
                count = item.retained[remote]
                keep = min(count, remaining[remote])
                remaining[remote] -= keep
                if keep < count:
                    if keep:
                        item.retained[remote] = keep
                    else:
                        del item.retained[remote]
                    self._retried_revision = None
        self.pending = [item for item in self.pending if item.retained]
        for remote, confirmed in remaining.items():
            if not confirmed and self.retained_hashes[group, remote]:
                self._discard_endpoint(group, remote, changes)

    def _release_hashes(self, group: int, removals: Counter[str], changes) -> None:
        for remote, count in removals.items():
            key = (group, remote)
            if self.retained_hashes[key] > count:
                self.retained_hashes[key] -= count
                continue
            self.retained_hashes.pop(key, None)
            self._discard_endpoint(group, remote, changes)

    def _discard_endpoint(self, group: int, remote: str, changes) -> None:
        endpoint = self.entries.pop((group, remote), None)
        if endpoint is None:
            return
        self._unreference(remote)
        changes.append(KVBlockChange("remove", group, endpoint.local_hash))

    def _unreference(self, remote):
        self.positions.references[remote] -= 1
        if not self.positions.references[remote]:
            del self.positions.references[remote]

    def _retry(self, chains: dict, changes) -> None:
        while self.pending and self.positions.revision != self._retried_revision:
            self._retried_revision = self.positions.revision
            old = self.pending
            self.pending = []
            for item in old:
                evicted = frozenset(item.event.block_hashes).difference(item.retained)
                resolved = self._store(item.event, chains, changes, evicted)
                if resolved is False:
                    self.pending.append(item)
                elif resolved is None:
                    self._release_hashes(item.event.group_idx, item.retained, changes)

    def _expire_pending(self, changes) -> None:
        # Missing Stored dependencies only hide additional residency; they do
        # not invalidate entries already established by other events.
        if not self.pending:
            return
        now = time.monotonic()
        # Retries and removals preserve enqueue order.
        expired = 0
        for item in self.pending:
            if now - item.enqueued_at <= self.pending_ttl:
                break
            expired += 1
        if expired:
            self._drop_pending(expired, "pending_expired", changes)

    def _drop_pending(self, count: int, reason: str, changes) -> None:
        for item in self.pending[:count]:
            self._release_hashes(item.event.group_idx, item.retained, changes)
        del self.pending[:count]
        self.diagnostics[reason] += count

    def _prune_anchors(self) -> None:
        excess = len(self.positions.anchors) - len(self.positions.references) - self.history_limit
        if excess <= 0:
            return
        history = (remote for remote in self.positions.anchors if remote not in self.positions.references)
        for remote in list(islice(history, excess)):
            del self.positions.anchors[remote]
