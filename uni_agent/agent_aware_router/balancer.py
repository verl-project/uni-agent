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

"""Balancer orchestration for agent-aware routing."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import httpx
import ray
from omegaconf import DictConfig, OmegaConf

from .collectors import CollectorManager
from .config import KVCAwareConfig
from .store import DataStore
from .strategies import (
    ReplicaInfo,
    StrategyRegistry,
    route,
)

logger = logging.getLogger(__name__)


class KVCAwareBalancer:
    """Route requests and manage collector-backed state."""

    _ROUTE_LOG_EVERY = 64
    _MAX_DISCOVERY_WORKERS = 8
    _DISCOVERY_TIMEOUT_SECONDS = 5.0

    def __init__(
        self,
        servers: dict[str, Any],
        config: dict[str, Any] | DictConfig | None = None,
        provider_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not servers:
            raise ValueError("servers must be non-empty")
        if provider_factory is None:
            provider_factory = CollectorManager
        self._provider_factory = provider_factory

        self._servers: dict[str, Any] = dict(servers)
        self._initial_servers = dict(servers)
        rollout_config = self._fetch_rollout_config()
        self._config = self._init_config(config, rollout_config)
        logger.info("KVCAwareBalancer, config=%s", self._config)

        primary_cfg = self._config.strategy
        self._strategy = StrategyRegistry.get(type(primary_cfg)).from_config(primary_cfg)
        self._strategy_summary = str(self._strategy)

        self._inflight: dict[str, int] = {sid: 0 for sid in self._servers}
        # Named requests have one active dispatch, matching the inflight updater.
        # Re-acquiring replaces that dispatch rather than adding drain work.
        self._active_requests: dict[str, str] = {}
        self._anonymous_inflight: dict[str, int] = {}
        self._anonymous_removed: dict[str, int] = {}
        max_num_seqs = self._rollout_config_int(rollout_config, "max_num_seqs", 256)
        max_num_batched_tokens = self._rollout_config_int(rollout_config, "max_num_batched_tokens", 2048)
        if hasattr(self._strategy, "set_capacity"):
            self._strategy.set_capacity(max_num_seqs, max_num_batched_tokens)
        logger.info(
            "KVCAwareBalancer: max_num_seqs=%s, max_num_batched_tokens=%s",
            max_num_seqs,
            max_num_batched_tokens,
        )

        self._route_calls = 0
        self._route_time_total_ms = 0.0
        self._route_time_max_ms = 0.0
        self._callbacks: dict[str, list[Callable[..., None]]] = {
            "on_account_acquire": [],
            "on_account_release": [],
            "on_acquire": [],
            "on_release": [],
            "on_servers_removed": [],
        }
        self._store = DataStore()
        self._init_provider()

    def _fetch_rollout_config(self) -> Any | None:
        """Return the first available rollout config."""
        for handle in self._servers.values():
            if not hasattr(handle, "get_rollout_config"):
                continue
            try:
                return ray.get(handle.get_rollout_config.remote())
            except Exception as e:  # noqa: BLE001
                logger.warning("get_rollout_config failed on %s: %s", type(handle).__name__, e)
        return None

    @staticmethod
    def _read_nested(obj: Any, *keys: str) -> Any:
        """Walk ``obj`` down ``keys``, accepting mappings or plain objects."""
        current = obj
        for key in keys:
            if current is None:
                return None
            if isinstance(current, dict | DictConfig):
                current = current.get(key)
            else:
                current = getattr(current, key, None)
        return current

    @classmethod
    def _router_override(cls, rollout_config: Any | None) -> dict[str, Any] | None:
        if rollout_config is None:
            return None
        router = cls._read_nested(rollout_config, "custom", "agent_framework", "router")
        if not router:
            return None
        if isinstance(router, DictConfig):
            return OmegaConf.to_container(router, resolve=True)
        return dict(router)

    @staticmethod
    def _rollout_config_int(rollout_config: Any | None, name: str, default: int) -> int:
        if rollout_config is None:
            return default
        if isinstance(rollout_config, dict | DictConfig):
            value = rollout_config.get(name, default)
        else:
            value = getattr(rollout_config, name, default)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            logger.warning("server returned invalid %s=%r; using default=%s", name, value, default)
            return default
        return value

    def _init_config(self, config: dict[str, Any] | DictConfig | None, rollout_config: Any | None) -> KVCAwareConfig:
        _config = KVCAwareConfig.from_config(config)
        _config.apply_override(self._router_override(rollout_config))
        return _config

    def _init_provider(self) -> None:
        """Resolve per-server endpoints from vLLM HTTP servers, then start collectors.

        Non-actor handles (plain strings in unit tests) have no
        ``get_server_address``; discovery is skipped and collectors fall back
        to configured/default endpoints.
        """
        collection_names = sorted(self._strategy.collection_names)
        address_futures = []
        replica_ids = []
        for replica_id, handle in self._servers.items():
            if not hasattr(handle, "get_server_address"):
                logger.warning(
                    "server '%s' handle has no get_server_address remote (type=%s); "
                    "skipping dynamic endpoint discovery",
                    replica_id,
                    type(handle).__name__,
                )
                continue
            replica_ids.append(replica_id)
            address_futures.append(handle.get_server_address.remote())

        server_addresses: dict[str, str] = {}
        if replica_ids:
            addresses = ray.get(address_futures)
            server_addresses = {
                replica_id: self._format_host_port(ip, port)
                for replica_id, (ip, port) in zip(replica_ids, addresses, strict=True)
            }
        kv_event_endpoints = self._discover_kv_event_endpoints(server_addresses)
        self._provider = self._provider_factory(
            self._config.collector,
            collection_names,
            server_addresses=server_addresses,
            kv_event_endpoints=kv_event_endpoints,
            balancer_handler=self,
        )
        self._install_initial_metadata()
        self._provider.start()

    def _install_initial_metadata(self) -> None:
        """Install available layouts before consuming the initial event streams."""
        sources = {}
        for replica_id, handle in self._servers.items():
            method = getattr(handle, "get_kv_cache_metadata", None)
            if method is None:
                continue
            try:
                sources[method.remote()] = replica_id
            except Exception as exc:
                logger.warning("Cannot request KV cache metadata for %s: %s", replica_id, exc)

        if not sources:
            return
        ready, pending = ray.wait(list(sources), num_returns=len(sources), timeout=self._DISCOVERY_TIMEOUT_SECONDS)
        for ref in pending:
            logger.warning("KV cache metadata timed out for %s", sources[ref])
        for ref in ready:
            node = sources[ref]
            try:
                metadata = ray.get(ref)
            except Exception as exc:
                logger.warning("Cannot read KV cache metadata for %s: %s", node, exc)
                continue
            self._store.kv.refresh_replica_metadata(node, metadata)

    def _discover_kv_event_endpoints(self, server_addresses: dict[str, str]) -> dict[str, list[str]]:
        if not server_addresses:
            return {}

        endpoints: dict[str, list[str]] = {}
        max_workers = min(len(server_addresses), self._MAX_DISCOVERY_WORKERS)
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="kv-event-discovery") as executor:
            futures = {
                executor.submit(self._fetch_kv_event_endpoints, address): replica_id
                for replica_id, address in server_addresses.items()
            }
            for future in as_completed(futures):
                replica_id = futures[future]
                try:
                    source = future.result()
                except httpx.HTTPError as e:
                    logger.warning("failed to discover KV-event endpoint from server '%s': %s", replica_id, e)
                    continue
                if source is not None:
                    endpoints[replica_id] = source
        return endpoints

    @staticmethod
    def _format_host_port(ip: Any, port: Any) -> str:
        """Format ``(ip, port)`` as ``host:port``, bracketing bare IPv6 literals."""
        host = str(ip)
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"{host}:{port}"

    @classmethod
    def _collector_address(cls, endpoint: Any) -> str:
        """Convert a vLLM TCP URI into the address expected by ZMQTransport."""
        if endpoint is None:
            return ""
        if not isinstance(endpoint, str) or not endpoint.startswith("tcp://"):
            raise RuntimeError(f"unsupported KV-event endpoint: {endpoint!r}")
        addr = endpoint.removeprefix("tcp://")
        if addr.count(":") > 1 and not addr.startswith("["):
            host, _, port = addr.rpartition(":")
            return cls._format_host_port(host, port)
        return addr

    @classmethod
    def _parse_kv_event_sources(cls, sources: Any) -> list[str] | None:
        """Convert vLLM's rank-keyed response into the current single-DP shape."""
        if not isinstance(sources, dict):
            raise RuntimeError(f"vLLM returned invalid KV-event sources: {sources!r}")
        if not sources:
            return None
        if len(sources) > 1:
            raise RuntimeError(
                "agent-aware-router does not support multiple DP ranks per rollout server yet: "
                f"reported ranks={sorted(sources)}"
            )

        rank, config = next(iter(sources.items()))
        if not isinstance(config, dict):
            raise RuntimeError(f"vLLM returned invalid KV-event config for DP rank {rank}: {config!r}")
        publisher = config.get("publisher")
        if publisher != "zmq":
            raise RuntimeError(f"unsupported KV-event publisher for DP rank {rank}: {publisher!r}")
        topic = config.get("topic")
        if not isinstance(topic, str):
            raise RuntimeError(f"invalid KV-event topic for DP rank {rank}: {topic!r}")
        return [
            cls._collector_address(config.get("endpoint")),
            cls._collector_address(config.get("replay_endpoint")),
            publisher,
            topic,
        ]

    @classmethod
    def _fetch_kv_event_endpoints(cls, server_address: str) -> list[str] | None:
        """Query the endpoint-discovery API provided by vLLM #55844."""
        with httpx.Client(timeout=cls._DISCOVERY_TIMEOUT_SECONDS, trust_env=False) as client:
            response = client.get(f"http://{server_address}/kv_event_sources")
            response.raise_for_status()
            return cls._parse_kv_event_sources(response.json())

    def register_call_back(self, event: str, fn: Callable[..., None]) -> None:
        """Register an event callback."""
        self._callbacks.setdefault(event, []).append(fn)

    def un_register_call_back(self, event: str, fn: Callable[..., None]) -> None:
        """Remove ``fn`` from ``event``'s callback list (idempotent)."""
        lst = self._callbacks.get(event, [])
        if fn in lst:
            lst.remove(fn)

    def _fire(self, event: str, *args: Any, required: bool = False) -> None:
        """Invoke accounting callbacks before publishing best-effort events."""
        for fn in self._callbacks.get(event, []):
            try:
                fn(*args)
            except Exception as exc:  # noqa: BLE001
                if required:
                    raise
                logger.warning("callback %s failed: %s: %s", event, type(exc).__name__, exc)

    def get_all_servers(self) -> list[str]:
        """List all active server ids."""
        return list(self._servers.keys())

    def get_status(self) -> dict:
        """Construction + routing snapshot for debugging."""
        collector_status = getattr(self._provider, "get_status", None)
        return {
            "servers": list(self._servers.keys()),
            "provider": type(self._provider).__name__,
            "strategies": [{"type": type(self._strategy).__name__}],  # legacy key; single strategy
            "route_calls": self._route_calls,
            "sticky_size": self._store.requests.sticky_status()["size"],
            "total_inflight": self.get_total_inflight(),
            "collectors": collector_status() if callable(collector_status) else [],
            "cache": self._store.kv.get_cache_status(),
        }

    def release_server(self, server_id: str, request_id: str | None = None) -> None:
        """Release a named dispatch or consume one matching anonymous acquire.

        Without a dispatch generation, a delayed release on the same replica
        cannot be distinguished from the current turn's release. Named callers
        must forward request_id and preserve per-request callback ordering.
        """
        self._fire("on_account_release", server_id, request_id, required=True)
        if request_id is None:
            self._release_anonymous(server_id)
        elif self._active_requests.get(request_id) == server_id:
            del self._active_requests[request_id]
            self._inflight[server_id] -= 1
        # Still notify collectors: removed replicas no longer count toward drain,
        # but their outstanding store bookings may need this release for cleanup.
        self._fire("on_release", server_id, request_id)

    def _release_anonymous(self, server_id: str) -> None:
        # DataStore consumes anonymous bookings in FIFO order. Releases for
        # removed work must not decrease drain counts after a replica rejoins.
        removed = server_id in self._anonymous_removed
        pending = self._anonymous_removed if removed else self._anonymous_inflight
        count = pending.get(server_id, 0)
        if count == 0:
            return
        if count == 1:
            del pending[server_id]
        else:
            pending[server_id] = count - 1
        if not removed:
            self._inflight[server_id] -= 1

    def acquire_server(self, request_id: str | None, prompt_ids: list[int] | None = None) -> tuple[str, Any]:
        """Return the highest-ranked server id and handle."""
        replicas = [ReplicaInfo(replica_id=sid) for sid in self._servers]
        self._route_calls += 1
        t0 = time.perf_counter()
        ranking = route(
            self._strategy,
            prompt_ids,
            self._store,
            replicas,
            request_id,
        )
        dt_ms = (time.perf_counter() - t0) * 1000
        self._route_time_total_ms += dt_ms
        self._route_time_max_ms = max(self._route_time_max_ms, dt_ms)
        if not ranking:
            raise RuntimeError("no available replica to route to")
        server_id = ranking[0]
        # A failed booking keeps the old DataStore and drain state paired.
        self._fire("on_account_acquire", request_id, server_id, prompt_ids, required=True)
        if request_id is not None:
            previous = self._active_requests.get(request_id)
            if previous is not None and self._inflight.get(previous, 0) > 0:
                self._inflight[previous] -= 1
            self._active_requests[request_id] = server_id
        else:
            self._anonymous_inflight[server_id] = self._anonymous_inflight.get(server_id, 0) + 1
        self._inflight[server_id] = self._inflight.get(server_id, 0) + 1
        self._fire("on_acquire", request_id, server_id, prompt_ids)
        logger.debug(
            "request=%s routed to server=%s (ranking=%s, pool=%s, route=%.2fms, strategy=[%s])",
            request_id,
            server_id,
            ranking,
            list(self._servers),
            dt_ms,
            self._strategy_summary,
        )
        if self._route_calls % self._ROUTE_LOG_EVERY == 0:
            logger.info(
                "route-stats: calls=%s total=%.3fs mean=%.2fms max=%.2fms strategy=[%s]",
                self._route_calls,
                self._route_time_total_ms / 1000,
                self._route_time_total_ms / self._route_calls,
                self._route_time_max_ms,
                self._strategy_summary,
            )
        return server_id, self._servers[server_id]

    def require_acquire_fields(self) -> list[str]:
        """Declare fields forwarded by verl during acquire."""
        return ["prompt_ids"]

    def require_release_fields(self) -> list[str]:
        """Declare fields forwarded by verl during release."""
        return ["request_id"]

    def clear_sticky_cache(self) -> dict:
        """Clear sticky bindings while preserving prefix checkpoints."""
        cleared = self._store.requests.clear_sticky_bindings()
        loads = dict(self._inflight)
        logger.info("clear_sticky_cache: cleared %s binding(s); server_loads=%s", cleared, loads)
        return {"cleared_entries": cleared, "server_loads": loads}

    def get_total_inflight(self) -> int:
        """Total in-flight requests across the pool (verl #7115 drain polling)."""
        return sum(self._inflight.values())

    def add_servers(self, servers: dict[str, Any]) -> None:
        """Add routing targets without changing the collector source set."""
        for sid, handle in servers.items():
            if sid in self._initial_servers and handle != self._initial_servers[sid]:
                raise ValueError(f"Replacing the event source for replica {sid!r} requires a new balancer")
        for sid, handle in servers.items():
            self._servers[sid] = handle
            self._inflight.setdefault(sid, 0)

    def remove_servers(self, server_ids: list[str]) -> None:
        """Bulk-remove servers; fires ``on_servers_removed`` to invalidate sticky bindings."""
        for sid in server_ids:
            self._servers.pop(sid, None)
            self._inflight.pop(sid, None)
            anonymous = self._anonymous_inflight.pop(sid, 0)
            if anonymous:
                self._anonymous_removed[sid] = self._anonymous_removed.get(sid, 0) + anonymous
        if server_ids:
            removed = set(server_ids)
            self._active_requests = {rid: sid for rid, sid in self._active_requests.items() if sid not in removed}
            self._fire("on_servers_removed", server_ids)
