"""Shared cache layout for replicas with the same configuration."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

from packaging.version import InvalidVersion, Version

MatchKind = Literal["full", "sliding", "chunked", "mamba"]
_MATCH_KINDS: dict[str, MatchKind] = {
    "full_attention": "full",
    "mla_attention": "full",
    "sink_full_attention": "full",
    "sliding_window": "sliding",
    "sliding_window_mla": "sliding",
    "chunked_local_attention": "chunked",
    "mamba": "mamba",
}
_NON_PREFIX_KINDS = {"encoder_only_attention", "cross_attention"}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CacheGroupSpec:
    """Immutable layout and prefix-matching policy for one cache group."""

    group_idx: int
    kind: str
    block_size: int
    match_kind: MatchKind | None
    sliding_window: int | None = None
    attention_chunk_size: int | None = None
    prefix_cacheable: bool | None = None
    prefix_replay_tokens: int = 0

    @property
    def participates(self) -> bool:
        return self.match_kind is not None


@dataclass(frozen=True)
class CacheRegistry:
    groups: tuple[CacheGroupSpec, ...]
    local_hash_unit: int
    vllm_version: str
    model: str | None
    mamba_cache_mode: str | None
    tensor_parallel_size: int
    prefix_replay_tokens: int = 0
    prefix_match_alignment: int = 1
    lookahead_tokens: int = 0
    drop_eagle_group_ids: frozenset[int] = frozenset()

    wire_identity: tuple = ()
    share_positions: bool = False
    concatenated_sha256: bool = False

    @property
    def position_key(self) -> tuple | None:
        return self.wire_identity if self.share_positions else None

    @property
    def refresh_key(self) -> tuple:
        """Rules and wire identities that existing local cache records depend on."""
        return (
            self.layout_key,
            self.model,
            self.mamba_cache_mode,
            self.wire_identity,
            self.share_positions,
            self.concatenated_sha256,
        )

    @cached_property
    def _hybrid_eagle_release(self) -> tuple[int, ...]:
        if len(self.groups) == 1 or not self.drop_eagle_group_ids:
            return ()
        try:
            return Version(self.vllm_version).release[:2]
        except InvalidVersion:
            return ()

    @property
    def eagle_probes_prompt_tail(self) -> bool:
        """vLLM 0.32+ hybrid lookup may use the last prompt block as proof."""
        return self._hybrid_eagle_release >= (0, 32)

    @cached_property
    def eagle_probes_mamba(self) -> bool:
        """Before 0.26 the coordinator gave marked Mamba groups a margin too."""
        return () < self._hybrid_eagle_release < (0, 26) and any(
            g.match_kind == "mamba" and g.group_idx in self.drop_eagle_group_ids for g in self.groups
        )

    @property
    def required_groups(self) -> tuple[CacheGroupSpec, ...]:
        return tuple(group for group in self.groups if group.participates)

    @property
    def layout_key(self) -> tuple:
        """Compare normalized matching rules, not optional publication details."""
        groups = tuple(
            (
                g.group_idx,
                g.kind,
                g.block_size,
                g.match_kind,
                g.sliding_window,
                g.attention_chunk_size,
                g.prefix_replay_tokens,
            )
            for g in self.groups
        )
        return (
            groups,
            self.local_hash_unit,
            self.tensor_parallel_size,
            self.prefix_replay_tokens,
            self.prefix_match_alignment,
            self.lookahead_tokens,
            self.drop_eagle_group_ids,
            self.eagle_probes_prompt_tail,
            self.eagle_probes_mamba,
        )

    def lookup_limit(self, query_tokens: int) -> int:
        unit = self.local_hash_unit
        return max(0, (query_tokens - max(1, self.lookahead_tokens)) // unit * unit)

    def group(self, group_idx: int) -> CacheGroupSpec:
        for group in self.groups:
            if group.group_idx == group_idx:
                return group
        raise KeyError(group_idx)


@dataclass(frozen=True)
class CacheRegistryState:
    status: str = "unavailable"
    registry: CacheRegistry | None = None
    reason: str | None = None
    has_layout: bool = False  # Group metadata passed validation, independently of matching support.


class _RegistryError(ValueError):
    def __init__(self, reason: str, status: str = "invalid"):
        super().__init__(reason)
        self.status = status


def _mapping(value, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise _RegistryError(f"invalid_{name}")
    return value


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise _RegistryError(f"invalid_{name}")
    return value


def _parse_parallel_layout(raw) -> int:
    """Validate supported parallel dimensions and return tensor parallel size."""
    parallel = _mapping(raw, "parallel_config")
    tp = _positive_int(parallel.get("tensor_parallel_size"), "tensor_parallel_size")
    for key in (
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
    ):
        if _positive_int(parallel.get(key), key) != 1:
            raise _RegistryError(f"unsupported_{key}", "unsupported")
    return tp


def _mamba_mode(groups, cache):
    if not any(group.kind == "mamba" for group in groups):
        return None
    mode = cache.get("mamba_cache_mode")
    if mode is not None and mode not in ("align", "all", "none"):
        raise _RegistryError("unsupported_mamba_cache_mode", "unsupported")
    return mode


def _parse_group_prefix_policy(item: Mapping, idx: int, kind: str) -> tuple[bool | None, int, bool]:
    """Resolve explicit policy or the legacy non-cacheable unknown-group fallback."""
    cacheable = item.get("prefix_cacheable")
    replay = item.get("prefix_replay_tokens", 0)
    inferred_auxiliary = False
    if "prefix_cacheable" in item or "prefix_replay_tokens" in item:
        if type(cacheable) is not bool:
            raise _RegistryError(f"invalid_prefix_cacheable:group={idx}")
        if "prefix_replay_tokens" not in item or type(replay) is not int or replay < 0:
            raise _RegistryError(f"invalid_prefix_replay_tokens:group={idx}")
        if cacheable and replay:
            raise _RegistryError(f"unsupported_cacheable_prefix_replay:group={idx}", "unsupported")
    elif kind == "unknown":
        cacheable = False
        inferred_auxiliary = True
    return cacheable, replay, inferred_auxiliary


def _parse_group_spec(item: Mapping, idx: int, model: Mapping) -> tuple[CacheGroupSpec, bool]:
    """Parse one group after its identifier has passed collection-level checks."""
    kind = item.get("kind")
    if not isinstance(kind, str) or not kind:
        raise _RegistryError(f"missing_kind:group={idx}")
    block_size = _positive_int(item.get("block_size"), f"block_size:group={idx}")
    cacheable, replay, inferred_auxiliary = _parse_group_prefix_policy(item, idx, kind)
    excluded = cacheable is False or kind in _NON_PREFIX_KINDS
    match_kind = None if excluded else _MATCH_KINDS.get(kind)
    if not excluded and match_kind is None:
        raise _RegistryError(f"unsupported_kind:group={idx},kind={kind}", "unsupported")
    window = item.get("sliding_window")
    if window is not None or match_kind == "sliding":
        window = _positive_int(window, f"sliding_window:group={idx}")
    chunk = None
    if match_kind == "chunked":
        chunk = _positive_int(model.get("attention_chunk_size"), f"attention_chunk_size:group={idx}")
    return CacheGroupSpec(idx, kind, block_size, match_kind, window, chunk, cacheable, replay), inferred_auxiliary


def _parse_group_specs(raw, model: Mapping) -> tuple[list[CacheGroupSpec], list[int]]:
    """Validate unique identifiers and retain input order for group validation."""
    if not isinstance(raw, list) or not raw:
        raise _RegistryError("missing_groups")
    groups = []
    inferred_auxiliary_groups = []
    seen = set()
    for item in raw:
        item = _mapping(item, "group")
        idx = item.get("group_idx")
        if type(idx) is not int or idx < 0 or idx in seen:
            raise _RegistryError("invalid_or_duplicate_group_idx")
        seen.add(idx)
        group, inferred_auxiliary = _parse_group_spec(item, idx, model)
        groups.append(group)
        if inferred_auxiliary:
            inferred_auxiliary_groups.append(idx)
    return groups, inferred_auxiliary_groups


def _resolve_prefix_layout(
    groups: list[CacheGroupSpec], profile, mode: str | None
) -> tuple[int, int, int, int, frozenset[int]]:
    """Use the engine's hash unit; matching alignment is a separate constraint."""
    replay_windows = {group.prefix_replay_tokens for group in groups if group.prefix_replay_tokens}
    if len(replay_windows) > 1:
        raise _RegistryError("inconsistent_prefix_replay_tokens", "unsupported")
    required = [group for group in groups if group.participates]
    if not required:
        raise _RegistryError("no_prefix_cache_groups", "unsupported")
    if not isinstance(profile, Mapping) or "unit" not in profile:
        raise _RegistryError("missing_native_hash_unit", "unavailable")
    if (
        type(profile.get("schema_version")) is not int
        or profile["schema_version"] != 1
        or not isinstance(profile.get("vllm_version"), str)
        or not profile["vllm_version"]
    ):
        raise _RegistryError("invalid_native_hash_unit")
    unit = _positive_int(profile.get("unit"), "native_hash_unit")
    mamba_all = any(group.kind == "mamba" for group in groups) and mode == "all"
    # Sliding windows need consecutive resident block ends. Even in Mamba all
    # mode, a coarser hash chain cannot establish the intervening endpoints.
    if any(group.block_size % unit for group in required if not mamba_all or group.match_kind == "sliding"):
        raise _RegistryError("incompatible_native_hash_unit")
    if profile.get("hit_alignment") is None:
        raise _RegistryError("missing_hit_alignment", "unavailable")
    alignment = _positive_int(profile["hit_alignment"], "hit_alignment")
    if alignment % unit:
        raise _RegistryError("incompatible_hit_alignment")
    if "lookahead_tokens" in profile:
        lookahead = profile["lookahead_tokens"]
        if type(lookahead) is not int or lookahead < 0:
            raise _RegistryError("invalid_hash_lookahead")
    else:
        # Older engines did not hash tokens beyond a block. A recent engine
        # served by an older plugin may have omitted the length on failure.
        version = profile["vllm_version"].split(".")
        if (
            len(version) < 2
            or not version[0].isdigit()
            or not version[1].isdigit()
            or (int(version[0]), int(version[1])) > (0, 29)
            or profile.get("codec_unavailable_reason") == "unsupported_hash_lookahead"
        ):
            raise _RegistryError("missing_hash_lookahead", "unavailable")
        lookahead = 0
    # Legacy successful codec profiles required zero speculative lookahead.
    # A codec failure could mask the hit policy on an older metadata producer.
    legacy = None if not lookahead and profile.get("codec_unavailable_reason") else []
    drops = profile.get("drop_eagle_group_ids", legacy)
    group_ids = {group.group_idx for group in groups}
    if not isinstance(drops, list) or any(type(i) is not int or i not in group_ids for i in drops):
        raise _RegistryError("unavailable_eagle_drop_policy", "unavailable")
    drop_ids = frozenset(g.group_idx for g in required if g.group_idx in drops and g.match_kind != "chunked")
    if drop_ids and lookahead:
        raise _RegistryError("unsupported_eagle_block_drop", "unsupported")
    return unit, next(iter(replay_windows), 0), alignment, lookahead, drop_ids


def _concatenates_sha256(profile, version):
    if profile["vllm_version"] != version or profile.get("algorithm") not in ("sha256", "sha256_cbor"):
        return False
    try:
        release = Version(version)
    except InvalidVersion:
        return False
    return not release.is_prerelease and (0, 12) <= release.release[:2] < (0, 24)


def _wire_identity(profile, model, version, unit, lookahead):
    """Track known hash settings even when incomplete metadata precludes sharing."""
    root = profile.get("root_hash_hex")
    algorithm = profile.get("algorithm")
    integers = profile.get("int_hashes")
    protocol = profile.get("pickle_protocol")
    root = root.lower() if isinstance(root, str) else None
    algorithm = algorithm if isinstance(algorithm, str) else None
    integers = integers if type(integers) is bool else None
    protocol = protocol if algorithm == "sha256" and type(protocol) is int else None
    identity = (model, profile["vllm_version"], root, algorithm, protocol, integers, unit, lookahead)
    shareable = bool(
        model
        and not profile.get("codec_unavailable_reason")
        and profile["vllm_version"] == version
        and root is not None
        and len(root) == 64
        and all(c in "0123456789abcdef" for c in root)
        and integers is not None
        and (
            (algorithm == "sha256" and protocol is not None and protocol >= 0)
            or (algorithm == "sha256_cbor" and profile.get("pickle_protocol") is None)
        )
    )
    return identity, shareable


def build_cache_registry(metadata) -> CacheRegistryState:
    """Build a cache registry from vLLM metadata."""
    try:
        raw = _mapping(metadata, "metadata")
        status = raw.get("status")
        if status != "ok":
            if not isinstance(status, str) or status not in {"not_ready", "headless", "unsupported", "error"}:
                raise _RegistryError("invalid_metadata_status")
            return CacheRegistryState(
                status="unavailable" if status == "not_ready" else status,
                reason=str(raw.get("reason") or f"metadata_{status}"),
            )
        if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
            raise _RegistryError("unsupported_metadata_schema", "unsupported")
        version = raw.get("vllm_version")
        if not isinstance(version, str) or not version:
            raise _RegistryError("missing_vllm_version")
        cache = _mapping(raw.get("cache_config"), "cache_config")
        if type(cache.get("enable_prefix_caching")) is not bool:
            raise _RegistryError("missing_prefix_caching_config")
        if not cache["enable_prefix_caching"]:
            return CacheRegistryState(status="disabled", reason="prefix_caching_disabled")
        tp = _parse_parallel_layout(raw.get("parallel_config"))
        model = _mapping(raw.get("model_config"), "model_config")
        model_name = model.get("model")
        if model_name is not None and not isinstance(model_name, str):
            raise _RegistryError("invalid_model_name")
        groups, inferred_auxiliary_groups = _parse_group_specs(raw.get("groups"), model)
        groups.sort(key=lambda group: group.group_idx)
        mode = _mamba_mode(groups, cache)
        try:
            unit, replay, alignment, lookahead, drop_ids = _resolve_prefix_layout(
                groups, raw.get("native_hash_config"), mode
            )
        except _RegistryError as exc:
            return CacheRegistryState(
                status=exc.status,
                reason=str(exc),
                has_layout=True,
            )
        wire_identity, shareable = _wire_identity(raw["native_hash_config"], model_name, version, unit, lookahead)
        registry = CacheRegistry(
            tuple(groups),
            unit,
            version,
            model_name,
            mode,
            tp,
            replay,
            alignment,
            lookahead,
            drop_ids,
            wire_identity=wire_identity,
            share_positions=shareable,
            concatenated_sha256=_concatenates_sha256(raw["native_hash_config"], version),
        )
        if inferred_auxiliary_groups:
            logger.warning(
                "KV metadata has no prefix policy for unknown groups %s; treating them as non-cacheable",
                inferred_auxiliary_groups,
            )
        return CacheRegistryState(status="registered", registry=registry, has_layout=True)
    except _RegistryError as exc:
        return CacheRegistryState(status=exc.status, reason=str(exc))
