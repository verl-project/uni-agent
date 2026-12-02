# Routing: how a request gets a model replica

Checked against `be7acb0039dc4302ceb19c1c04cf3c085641d76a`. Paths are relative to the repository. Use this guide for replica selection, KV cache hits, capacity accounting, and sticky routing.

The Router chooses a model-serving replica. Task execution, Sandbox lifecycle, and Gateway session export have different owners.

| File | Start here |
| --- | --- |
| [balancer.py](../../../../uni_agent/agent_aware_router/balancer.py) | `KVCAwareBalancer.acquire_server` and `release_server` |
| [strategies/routing.py](../../../../uni_agent/agent_aware_router/strategies/routing.py) | `RoutingStrategy`, the interface for scoring replicas |
| [strategies/kvc_aware.py](../../../../uni_agent/agent_aware_router/strategies/kvc_aware.py) | `KVCacheAwareStrategy.score` and `_capacity_token_scores` |
| [store/data_store.py](../../../../uni_agent/agent_aware_router/store/data_store.py) | `DataStore`, the default implementation of [RoutingState](../../../../uni_agent/agent_aware_router/store/contracts.py) |
| [collectors/provider.py](../../../../uni_agent/agent_aware_router/collectors/provider.py) | Construction and wiring of collectors |

Strategies and `route()` depend on `RoutingState`, not the concrete store. To trace a score, read replica capacity and related metrics via `store.metrics`, prefix hits and in-flight blocks via `store.kv`, and sticky request bindings via `store.requests`. A new strategy can use those interfaces without importing the default storage class.

## Acquire and release

```text
acquire_server(request_id, prompt_ids)
  -> build ReplicaInfo list -> route(strategy, prompt_ids, store, replicas, request_id)
  -> take top-ranked server -> on_account_acquire must finish -> update local count -> notify on_acquire
request completes -> release_server(server_id, request_id)
  -> on_account_release must finish -> release matching local count -> notify on_release
collectors update the store -> subsequent routing decisions read it
```

`acquire_server` returns the server ID and handle; it raises if no replica can be ranked. For a named request, release decrements the replica's local in-flight count only if that replica **still owns** the `request_id`. An anonymous release consumes one matching anonymous acquire. Callers should return the original request ID and preserve callback order within a request.

[`_fire` distinguishes accounting from notification](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/balancer.py#L266-L274). An accounting callback failure propagates and the local count is not updated. A later notification callback failure logs a warning. A successful return therefore establishes that accounting completed, not that every observer updated successfully.

## Capacity scoring

For the capacity-token-aware branch, `_capacity_token_scores` distinguishes tokens from blocks:

```text
avail = capacity - inflight_blocks * block_size
need = prompt_length * (1 - gpu_hit)
remaining = avail - need
eligible = avail >= capacity * (1 - load_threshold)
```

If any replica is eligible, prefer larger remaining capacity. If none is eligible, prefer smaller need. Unknown capacity falls back to lower in-flight count; `_soft_pick` handles near ties, so repeated requests need not select the same replica. The occupancy in this calculation comes from the Router's in-flight block accounting, not directly from the asynchronously sampled `kv_cache_usage_perc`.

- GatewayManager balances Gateway actors by active sessions; this balancer selects inference replicas. They use different controls.
- A sticky binding is eligible for a shortcut only under `do_shortcut`. Its existence alone does not force another turn onto the same replica.
- Hits affect `need`; capacity usage affects `avail`. A single load number does not explain both.
- Missing initial capacity or KV events can trigger a fallback. Check collector readiness before diagnosing the scoring function.
- The strategy has other `slow_cut` branches. Confirm which branch the effective configuration selects.

## Verify a routing decision

1. Resolve the actual strategy and collectors in the balancer's `_init_config` and `_init_provider`.
2. For an acquire, capture the candidate replicas, prompt length, capacity source, in-flight counts, cache hits, and selected branch.
3. Confirm release ran for the matching `request_id` and `server_id`, then inspect subsequent occupancy.
4. Check boundary inputs in [test_kvc_aware_strategy.py](../../../../tests/uni_agent/agent_aware_router/strategies/test_kvc_aware_strategy.py) and [test_route.py](../../../../tests/uni_agent/agent_aware_router/strategies/test_route.py).
5. See [agent-aware-router.md](../../../../docs/source/concepts/agent-aware-router.md) for configuration and operation. Unit behavior alone does not establish a throughput gain.

For why a replacement publisher cannot inherit the previous replay cursor, see [#302 and its downstream test change #335](../history/routing.md).
