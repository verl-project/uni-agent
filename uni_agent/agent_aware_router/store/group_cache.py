"""Per-replica local prefix residency, predictions, and group matching rules."""

from __future__ import annotations

from collections import ChainMap, Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from math import lcm
from typing import TYPE_CHECKING

from .cache_registry import CacheGroupSpec, CacheRegistry

if TYPE_CHECKING:
    from ..collectors.parse import KVCacheUpdate


@dataclass(frozen=True)
class PrefixEstimate:
    status: str
    estimated_hit_tokens: int
    query_tokens: int
    lookup_limit_tokens: int
    local_hash_unit: int | None
    reason: str | None = None
    replayed_tokens: int = 0

    @property
    def hit_rate(self) -> float:
        return self.estimated_hit_tokens / self.query_tokens if self.query_tokens else 0.0

    @property
    def estimated_saved_tokens(self) -> int:
        return max(0, self.estimated_hit_tokens - self.replayed_tokens)

    @property
    def saved_token_rate(self) -> float:
        return self.estimated_saved_tokens / self.query_tokens if self.query_tokens else 0.0


class ReplicaCacheIndex:
    """Track the translated local hashes reported by each cache group."""

    def __init__(self, registry: CacheRegistry, replica_id: str, *, history_limit=8192):
        self.registry = registry
        self.replica_id = replica_id
        self.history_limit = history_limit
        self.by_group: dict[int, Counter[str]] = defaultdict(Counter)
        self.dispatch_hints: dict[int, OrderedDict[str, int]] = {}
        self.retained_blocks = 0
        self.status = "warming"
        self.reason = "no_events"

    def apply(self, update: KVCacheUpdate) -> None:
        for action, group, local in update.changes:
            if action == "clear":
                self.by_group.clear()
                self.dispatch_hints.clear()
            elif action == "add":
                self.by_group[group][local] += 1
                self.dispatch_hints.get(group, {}).pop(local, None)
            elif action == "remove":
                counts = self.by_group[group]
                if counts[local] <= 1:
                    counts.pop(local, None)
                else:
                    counts[local] -= 1
            elif action == "forget_hint":
                self.dispatch_hints.get(group, {}).pop(local, None)
        self.retained_blocks = update.retained_blocks
        if update.status != "warming" or self.status == "warming":
            self.status, self.reason = update.status, update.reason

    def record_dispatch(self, hashes: list[str]) -> int:
        """Predict expressible block endpoints from the canonical local hash chain.

        Predictions use each group's block boundaries and matching rules, but
        never establish remote identities or increment reported residency.
        """
        if self.status == "unsupported":
            return 0
        added = sum(self._record_group_dispatch(group, hashes) for group in self.registry.required_groups)
        if any(self.dispatch_hints.values()) and self.status == "warming":
            self.status, self.reason = "ready", None
        return added

    def _record_group_dispatch(self, group, hashes):
        reported = self.by_group.get(group.group_idx, {})
        hints = self.dispatch_hints.setdefault(group.group_idx, OrderedDict())
        unit = self.registry.local_hash_unit
        added = 0
        for i, local in enumerate(hashes):
            end = (i + 1) * unit
            if end % group.block_size == 0 and local not in reported:
                added += local not in hints
                hints[local] = end
                hints.move_to_end(local)
        # Bound predictions independently of native residency for every group.
        while len(hints) > self.history_limit:
            hints.popitem(last=False)
        return added

    def _matching_index(self, group):
        reported = self.by_group.get(group.group_idx, {})
        hints = self.dispatch_hints.get(group.group_idx)
        if hints:
            return ChainMap(reported, hints)
        return reported

    def estimate(self, hashes: list[str], query_tokens: int) -> PrefixEstimate:
        unit = self.registry.local_hash_unit
        limit = self.registry.lookup_limit(query_tokens)
        status, reason = self.status, self.reason
        if status != "ready" or query_tokens == 0:
            return PrefixEstimate(status if query_tokens else "empty", 0, query_tokens, limit, unit, reason)
        candidate = self._common_hit(hashes, limit, query_tokens)
        replay = self.registry.prefix_replay_tokens
        # vLLM abandons hits no longer than the replay window. Longer hits
        # still count as H cached tokens, while only H - W tokens save prefill.
        if candidate <= replay:
            candidate = 0
        return PrefixEstimate(
            "ready",
            candidate,
            query_tokens,
            limit,
            unit,
            replayed_tokens=replay if candidate else 0,
        )

    def _common_hit(self, hashes, limit, query_tokens):
        """Intersect group matches, reusing verified Full coverage for shorter candidates."""
        groups = sorted(self.registry.required_groups, key=lambda group: group.match_kind != "full")
        indexes = {group.group_idx: self._matching_index(group) for group in groups}
        legacy_mamba = self.registry.eagle_probes_mamba
        if not legacy_mamba and any(not indexes[g.group_idx] and g.match_kind != "chunked" for g in groups):
            return 0
        unit = self.registry.local_hash_unit
        alignment = self.registry.prefix_match_alignment
        available = min(len(hashes) * unit, query_tokens)
        candidate = min(limit, available)
        probe_limit = available if self.registry.eagle_probes_prompt_tail else candidate
        hybrid = len(self.registry.groups) > 1
        candidate = candidate // alignment * alignment
        validated = {}
        eagle_verified = set()
        while candidate:
            previous_candidate = candidate
            for group in groups:
                gid = group.group_idx
                drop = gid in self.registry.drop_eagle_group_ids and gid not in eagle_verified
                previous_hit = validated.get(gid)
                if group.match_kind == "full" and previous_hit is not None:
                    if not legacy_mamba:
                        candidate = min(candidate, previous_hit)
                    continue
                if previous_hit == candidate and not drop:
                    continue
                # A hybrid group may prove a candidate with one extra unit,
                # then drop it. The unitary coordinator has no such margin.
                group_limit = candidate
                if drop and hybrid and (group.match_kind != "mamba" or legacy_mamba):
                    margin = min(alignment, group.block_size) if group.match_kind == "full" else group.block_size
                    group_limit = min(candidate + margin, probe_limit)
                hit = _find_hit(group, indexes[gid], hashes, group_limit, unit, alignment, drop)
                validated[gid] = hit
                if drop:
                    eagle_verified.add(gid)
                elif hit < candidate:
                    # vLLM rechecks the extra blocks if an ordinary lookup
                    # moves the common boundary to an earlier window.
                    eagle_verified.clear()
                candidate = hit // alignment * alignment
                if not candidate and not legacy_mamba:
                    return 0
            if candidate >= previous_candidate:
                return previous_candidate
        return candidate


def _find_hit(
    group: CacheGroupSpec, index: dict, hashes: list[str], limit: int, unit: int, alignment: int, drop: bool
) -> int:
    """Largest valid endpoint <= limit in the supplied group index."""
    if group.match_kind == "mamba":
        return _find_mamba_hit(index, hashes, limit, unit)
    if group.match_kind == "full":
        hit = _find_full_hit(group, index, hashes, limit, unit)
        return max(0, hit - min(alignment, group.block_size)) if drop else hit
    if group.match_kind == "sliding":
        return _find_sliding_hit(group, index, hashes, limit, unit, alignment, drop)
    if group.match_kind == "chunked":
        return _find_chunked_hit(group, index, hashes, limit, unit)
    raise ValueError(f"Unsupported match kind: {group.match_kind}")


def _find_mamba_hit(index: dict, hashes: list[str], limit: int, unit: int) -> int:
    for i in range(limit // unit - 1, -1, -1):
        if hashes[i] in index:
            return (i + 1) * unit
    return 0


def _find_full_hit(group: CacheGroupSpec, index: dict, hashes: list[str], limit: int, unit: int) -> int:
    # Mamba "all" can make the canonical unit larger than this group's
    # physical blocks. Check only endpoints expressible in both units.
    block = lcm(group.block_size, unit)
    hit = 0
    for end in range(block, limit + 1, block):
        if hashes[end // unit - 1] not in index:
            break
        hit = end
    # Check explicit partial endpoints only within the first incomplete block.
    tail = min(limit, hit + block - 1) // unit
    for i in range(tail - 1, hit // unit - 1, -1):
        if hashes[i] in index:
            return (i + 1) * unit
    return hit


def _find_sliding_hit(
    group: CacheGroupSpec, index: dict, hashes: list[str], limit: int, unit: int, alignment: int, drop: bool
) -> int:
    block = group.block_size
    needed = max(1, (group.sliding_window - 1 + block - 1) // block + int(drop))
    trim = block if drop else 0
    run = 0
    top = 0
    for end in range(limit // block * block, 0, -block):
        if end % unit == 0 and hashes[end // unit - 1] in index:
            if not run:
                if (end - trim) % alignment:
                    continue
                top = end
            run += 1
            if run >= needed:
                return top - trim
        else:
            run = 0
    # A shorter run is valid at the prompt start. vLLM aligns this run
    # before dropping its last block and aligns the result again afterwards.
    boundary = lcm(block, alignment)
    prefix = top // boundary * boundary if run else 0
    return max(0, prefix - trim) // boundary * boundary


def _find_chunked_hit(group: CacheGroupSpec, index: dict, hashes: list[str], limit: int, unit: int) -> int:
    block = group.block_size
    # At a chunk boundary the preceding chunk requires no cached blocks.
    # If a miss moves the candidate into another chunk, re-evaluate there.
    candidate = limit // block * block
    while candidate > 0:
        start = candidate // group.attention_chunk_size * group.attention_chunk_size
        hit = start // block * block
        while hit + block <= candidate and (hit + block) % unit == 0 and hashes[(hit + block) // unit - 1] in index:
            hit += block
        hit = hit // unit * unit
        if hit == candidate:
            return hit
        candidate = hit
    return 0
