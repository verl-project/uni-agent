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

"""Decode native vLLM arrays and mappings into shared KV events."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KVCacheEvent:
    """Normalized cache identity and residency event shared across layers.

    Attributes:
        event_type: ``"stored"`` / ``"removed"`` / ``"clear"``.
        replica_id: Replica or event-source identifier.
        block_hashes: Normalized remote identities reported by the source.
        parent_block_hash: Parent identity for the reported token range.
        block_size: Block size (only present in BlockStored events).
        raw_token_ids: Complete token range, including partial/sparse-event tokens.
        group_idx: Cache group identifier when known.
        kind: Cache type used to select the matching rule.
        sliding_window: Window size reported by a sliding-attention event.
    """

    event_type: str
    replica_id: str
    block_hashes: list[str]
    parent_block_hash: str | None
    block_size: int | None
    medium: str | None = None
    raw_token_ids: tuple[int, ...] | None = None
    group_idx: int | None = None
    kind: str | None = None
    sliding_window: int | None = None
    lora_id: Any = None
    lora_name: str | None = None
    extra_keys: Any = None
    locality: str | None = None
    ownership: str | None = None
    lookahead_token_ids: tuple[tuple[int, ...], ...] | None = None

    # Keep the wire bytes of possible concatenations alongside the normalized IDs.
    coarse_bytes: dict[str, bytes] = field(default_factory=dict, repr=False)

    def unit_hashes(self, remote: str, unit: int):
        raw = self.coarse_bytes.get(remote)
        count, remainder = divmod(self.block_size, unit)
        if raw is not None and not remainder and count > 1 and len(raw) == count * 32:
            for offset in range(0, len(raw), 32):
                yield str(raw[offset : offset + 32])

    def hash_input_tokens(self, ends: Sequence[int], lookahead: int) -> tuple[int, ...] | None:
        """Extend the event range to include the suffix of its last reported block.

        Each suffix is relative to its own reported endpoint. Intersecting
        suffixes must agree with the tokens inside the event and with each other.
        """
        tokens = self.raw_token_ids
        if tokens is None or not ends:
            return None
        if lookahead == 0:
            return tokens
        rows = self.lookahead_token_ids
        if rows is None or len(rows) != len(ends) or ends[-1] > len(tokens):
            return None
        last = ends[-1]
        overlap = min(lookahead, len(tokens) - last)
        if rows[-1][:overlap] != tokens[last : last + overlap]:
            return None
        extended = tokens[:last] + rows[-1]
        for end, row in zip(ends, rows, strict=True):
            if end <= 0 or len(row) != lookahead or extended[end : end + lookahead] != row:
                return None
        return extended

    @property
    def storage_domain(self) -> tuple[str, str, str | None] | None:
        """Classify residency and evictions consistently, including older events without locality."""
        medium = self.medium.upper() if isinstance(self.medium, str) else None
        if medium not in {"GPU", "CPU", "STORAGE", "SSD"}:
            return None
        locality = self.locality.upper() if isinstance(self.locality, str) else "LOCAL"
        return medium, locality, self.ownership

    @property
    def is_store(self) -> bool:
        """True if this is a block-stored event."""
        return "stored" in self.event_type.lower()

    @property
    def is_remove(self) -> bool:
        """True if this is a block-removed event."""
        return any(k in self.event_type.lower() for k in ("removed", "evicted"))

    @property
    def is_clear(self) -> bool:
        """True if this is an all-blocks-cleared event."""
        return "clear" in self.event_type.lower()

    def for_layout(self, registry):
        """Fill old event fields only when this layout identifies one group."""
        if self.is_clear:
            return self
        group_idx = self.group_idx
        if group_idx is None and len(registry.groups) == 1:
            group_idx = registry.groups[0].group_idx
        try:
            group = registry.group(group_idx)
        except KeyError:
            return self  # Ambiguous and unknown groups remain unsupported.
        tokens = self.raw_token_ids
        if (
            self.is_store
            and self.group_idx is None
            and self.kind is None
            and group.match_kind == "full"
            and tokens is not None
            and len(self.block_hashes) == len(tokens) // self.block_size
        ):
            # Old dense Full events can include an uncached incomplete tail.
            # Sparse/masked events need their entire token range for identity.
            tokens = tokens[: len(self.block_hashes) * self.block_size]
        return replace(
            self,
            group_idx=group_idx,
            kind=group.kind if self.kind is None else self.kind,
            sliding_window=group.sliding_window if self.sliding_window is None else self.sliding_window,
            raw_token_ids=tokens,
        )

    @classmethod
    def from_raw(cls, raw_data: Any, default_replica_id: str | None = None) -> list[KVCacheEvent]:
        """Parse msgpack-decoded raw data into a list of KVCacheEvent instances.

        Parsing pattern::

            timestamp  = raw_data[0]  # ignored for routing
            event_list = raw_data[1]

            # Array event:
            event_tag    = event_entry[0]
            event_fields = event_entry[1:]

            # Mapping event:
            event_tag    = event_entry["type"]
            event_fields = event_entry

        Args:
            raw_data: Msgpack-decoded batch ``[timestamp, [event, ...], ...]``.
            default_replica_id: Fallback replica_id when raw data lacks it.

        Returns:
            A list of KVCacheEvent instances in delivery order.

        Raises:
            ValueError: If the batch format is invalid.
        """
        if not isinstance(raw_data, list | tuple) or len(raw_data) < 2:
            raise ValueError(f"Expected a KV event batch, got {type(raw_data)}")
        event_list = raw_data[1]
        if not isinstance(event_list, list | tuple):
            raise ValueError(f"Expected event list, got {type(event_list)}")

        results: list[KVCacheEvent] = []
        replica_id = default_replica_id or ""
        malformed_count = 0
        first_error: tuple[str, str] | None = None
        for event_entry in event_list:
            if isinstance(event_entry, Mapping):
                tag = event_entry.get("type")
                fields = event_entry
            elif isinstance(event_entry, list | tuple) and event_entry:
                tag = event_entry[0]
                fields = event_entry[1:]
            else:
                continue

            event_type = cls._resolve_event_type(tag)
            if event_type is None:
                continue

            try:
                event = cls._build_event(event_type, fields, replica_id)
                if event is not None:
                    results.append(event)
            except (ValueError, TypeError, IndexError, KeyError) as exc:
                malformed_count += 1
                if first_error is None:
                    first_error = (event_type, str(exc))
                continue

        if first_error is not None:
            logger.warning(
                "Skipping malformed KV events (node=%s, count=%d, first_type=%s): %s",
                replica_id,
                malformed_count,
                *first_error,
            )
        return results

    @classmethod
    def _build_event(
        cls,
        event_type: str,
        fields: list | tuple | Mapping,
        replica_id: str,
    ) -> KVCacheEvent | None:
        """Normalize named fields to the legacy layout and share the builders."""
        if isinstance(fields, Mapping):
            if event_type == "stored":
                fields = [
                    fields["block_hashes"],
                    fields.get("parent_block_hash"),
                    fields.get("token_ids"),
                    fields["block_size"],
                    fields.get("lora_id"),
                    fields.get("medium"),
                    fields.get("lora_name"),
                    fields.get("extra_keys"),
                    fields.get("group_idx"),
                    fields.get("kv_cache_spec_kind"),
                    fields.get("kv_cache_spec_sliding_window"),
                    fields.get("locality"),
                    fields.get("ownership"),
                    fields.get("session_id"),
                    fields.get("lookahead_token_ids"),
                ]
            elif event_type == "removed":
                fields = [
                    fields["block_hashes"],
                    fields.get("medium"),
                    fields.get("group_idx"),
                    fields.get("locality"),
                    fields.get("ownership"),
                ]

        if event_type in {"stored", "removed"}:
            hashes = fields[0]
            if not isinstance(hashes, list | tuple):
                raise TypeError("block_hashes must be a list or tuple")
            if any(not isinstance(h, bytes | int | str) or isinstance(h, bool) for h in hashes):
                raise ValueError("Invalid block hash identity")

        if event_type == "stored":
            return cls._build_block_stored(fields, replica_id)
        elif event_type == "removed":
            return cls._build_block_removed(fields, replica_id)
        elif event_type == "clear":
            return cls._build_all_blocks_cleared(replica_id)
        return None

    @staticmethod
    def _opt_str(fields: list | tuple, idx: int) -> str | None:
        """A field as str, or None when absent/None.

        Older vLLM omits trailing event fields, so absence is normal here.
        """
        if idx >= len(fields) or fields[idx] is None:
            return None
        if not isinstance(fields[idx], str):
            raise ValueError(f"Invalid string field at index {idx}")
        return fields[idx]

    @classmethod
    def _build_block_stored(cls, fields: list | tuple, replica_id: str) -> KVCacheEvent:
        """Build a BlockStored event from its field list.

        Field order (after tag):
            0: block_hashes         — list of block hash values
            1: parent_block_hash    — single value or None
            2: token_ids            — list of int or None
            3: block_size           — int
            4: lora_id              — optional adapter identity
            5: medium               — optional storage layer
            6: lora_name            — optional adapter name
            7: extra_keys           — optional additional cache identity
            8: group_idx            — optional cache group
            9: kv_cache_spec_kind   — optional cache type
           10: kv_cache_spec_sliding_window — optional window size
           11: locality             — optional LOCAL/REMOTE domain
           12: ownership            — optional storage owner
           13: session_id           — optional reporting session
           14: lookahead_token_ids  — optional suffix tokens per reported hash

        ``raw_token_ids`` retains the complete token range.
        """
        if len(fields) < 4:
            raise ValueError(f"BlockStored needs >= 4 fields, got {len(fields)}")

        block_hashes = []
        coarse_bytes = {}
        for value in fields[0]:
            remote = str(value)
            block_hashes.append(remote)
            if isinstance(value, bytes) and len(value) > 32:
                coarse_bytes[remote] = value
        parent = fields[1]
        if parent is not None and (not isinstance(parent, bytes | int | str) or isinstance(parent, bool)):
            raise ValueError("Invalid parent hash identity")
        parent_block_hash = str(parent) if parent is not None else None
        raw_token_ids = fields[2]
        block_size = fields[3]
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("Invalid event block size")
        if raw_token_ids is not None and (
            not isinstance(raw_token_ids, list | tuple)
            or any(type(t) is not int or not 0 <= t < 2**32 for t in raw_token_ids)
        ):
            raise ValueError("Invalid token ids")
        medium = cls._opt_str(fields, 5)  # vLLM medium: "GPU" / "cpu"
        if medium is None:
            medium = "GPU"  # Native older events omit the GPU medium.
        extra_keys = fields[7] if len(fields) > 7 else None
        if extra_keys is not None and not isinstance(extra_keys, list | tuple):
            raise ValueError("Invalid extra_keys")
        group_idx = fields[8] if len(fields) > 8 else None
        if group_idx is not None and (type(group_idx) is not int or group_idx < 0):
            raise ValueError("Invalid group index")

        lookahead = fields[14] if len(fields) > 14 else None
        if lookahead is not None and (
            not isinstance(lookahead, list | tuple)
            or len(lookahead) != len(block_hashes)
            or any(
                not isinstance(row, list | tuple) or any(type(t) is not int or not 0 <= t < 2**32 for t in row)
                for row in lookahead
            )
        ):
            raise ValueError("Invalid lookahead token IDs")
        return cls(
            event_type="stored",
            coarse_bytes=coarse_bytes,
            lookahead_token_ids=tuple(map(tuple, lookahead)) if lookahead is not None else None,
            replica_id=replica_id,
            block_hashes=block_hashes,
            parent_block_hash=parent_block_hash,
            block_size=block_size,
            medium=medium,
            raw_token_ids=tuple(raw_token_ids) if raw_token_ids is not None else None,
            group_idx=group_idx,
            kind=cls._opt_str(fields, 9),
            sliding_window=fields[10] if len(fields) > 10 else None,
            lora_id=fields[4] if len(fields) > 4 else None,
            lora_name=cls._opt_str(fields, 6),
            extra_keys=extra_keys,
            locality=cls._opt_str(fields, 11),
            ownership=cls._opt_str(fields, 12),
        )

    @classmethod
    def _build_block_removed(cls, fields: list | tuple, replica_id: str) -> KVCacheEvent:
        """Build a BlockRemoved event from its field list.

        Field order (after tag):
            0: block_hashes — list of block hash values
            1: medium       — str or None
            2: group_idx    — int or None
            3: locality     — str or None
            4: ownership    — str or None
        """
        block_hashes = [str(bh) for bh in fields[0]]
        medium = cls._opt_str(fields, 1)
        if medium is None:
            medium = "GPU"
        group_idx = fields[2] if len(fields) > 2 else None
        if group_idx is not None and (type(group_idx) is not int or group_idx < 0):
            raise ValueError("Invalid group index")

        return cls(
            event_type="removed",
            replica_id=replica_id,
            block_hashes=block_hashes,
            parent_block_hash=None,
            block_size=None,
            medium=medium,
            group_idx=group_idx,
            locality=cls._opt_str(fields, 3),
            ownership=cls._opt_str(fields, 4),
        )

    @classmethod
    def _build_all_blocks_cleared(cls, replica_id: str) -> KVCacheEvent:
        """Build an AllBlocksCleared event — no fields after tag."""
        return cls(
            event_type="clear",
            replica_id=replica_id,
            block_hashes=[],
            parent_block_hash=None,
            block_size=None,
        )

    @staticmethod
    def _resolve_event_type(tag: Any) -> str | None:
        """Accept native and legacy wire tags, ignoring unknown event types."""
        if isinstance(tag, str):
            tag = tag.lower()
        elif type(tag) is not int:
            return None
        if tag in (0, "blockstored", "stored"):
            return "stored"
        if tag in (1, "blockremoved", "removed", "blockevicted", "evicted"):
            return "removed"
        if tag in (2, "allblockscleared", "cleared", "clear"):
            return "clear"
        return None
