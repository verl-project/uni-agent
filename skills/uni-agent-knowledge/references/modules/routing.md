# Agent-aware Router：选择模型副本

基准 SHA：`be7acb0039dc4302ceb19c1c04cf3c085641d76a`。路径相对仓库；更新后请重新核对入口。
适用：多副本请求分配、KV 命中、容量占用或粘性行为问题。

## 职责与入口

Router 给模型请求选择服务副本；它不管理 Task、Sandbox 或 Gateway 会话导出。

| 代码 | 关键符号及用途 |
|---|---|
| [balancer.py](../../../../uni_agent/agent_aware_router/balancer.py) | `KVCAwareBalancer.acquire_server` / `release_server` |
| [strategies/routing.py](../../../../uni_agent/agent_aware_router/strategies/routing.py) | `RoutingStrategy`：策略评分接口 |
| [strategies/kvc_aware.py](../../../../uni_agent/agent_aware_router/strategies/kvc_aware.py) | `KVCacheAwareStrategy.score`、`_capacity_token_scores` |
| [store/data_store.py](../../../../uni_agent/agent_aware_router/store/data_store.py) | `DataStore`：按能力提供共享状态，策略通过 [RoutingState](../../../../uni_agent/agent_aware_router/store/contracts.py) 读取 |
| [collectors/provider.py](../../../../uni_agent/agent_aware_router/collectors/provider.py) | collector 的构造与接线入口 |

策略和 `route()` 依赖的是 `RoutingState` 接口；balancer 默认构造的 `DataStore` 是该接口的实现。跟一次评分时，从 `store.metrics` 查副本容量等指标，从 `store.kv` 查前缀命中和在途块，从 `store.requests` 查请求的粘性绑定。新增策略只需使用这些接口，不必依赖具体存储类。

## 选择与释放链

```text
acquire_server(request_id, prompt_ids)
  → 构造 ReplicaInfo 列表 → route(strategy, prompt_ids, store, replicas, request_id)
  → 取排名第一的 server → 必须完成 on_account_acquire → 更新本地请求计数 → 发 on_acquire
请求结束 → release_server(server_id, request_id) → 必须完成 on_account_release → 释放匹配的本地计数 → 发 on_release
collectors 更新 store → 下一次策略决策读取
```

`acquire_server` 返回 server_id 和 handle；如果无可用排名会报错。
具名请求释放时，只有 `request_id` 当前仍属于这台副本，才递减该副本的本地在途计数；匿名请求则消耗一次匹配的匿名 acquire。外部调用方应原样传回请求 ID，并保持同一请求的回调顺序。

[`_fire` 区分两类回调](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/balancer.py#L266-L274)：记账回调失败会传播异常，本次本地计数不更新；后续通知回调失败只记警告。因此成功返回代表记账已完成，不保证每个观察者都更新成功。

## 容量与命中的实际关系

`_capacity_token_scores` 使用如下量，单位要区分 token 和 block：

```text
avail = capacity - inflight_blocks × block_size
need = prompt长度 × (1 - gpu_hit)
remaining = avail - need
eligible = avail >= capacity × (1 - load_threshold)
```

有 eligible 副本时选 remaining 较大者；全部不满足门槛时选 need 较小者。
capacity 未知时回退到较低 inflight 数；近似并列经 `_soft_pick` 选择，不保证重复请求每次同结果。
这里的占用来自 router 自己的 inflight block 记账，不直接等于异步采样的 `kv_cache_usage_perc`。

## 易混淆边界

- GatewayManager 根据活跃 session 数分配 Gateway actor；本页 balancer 分配模型副本，调参对象不同。
- 粘性短路受 `do_shortcut` 控制；不应看到 sticky 记录就断言每轮强制回原副本。
- 缓存命中影响 need，容量占用影响 avail，两者不能仅用一个“负载高低”概括。
- 缺少首次容量/KV 事件可能走回退路径；先查采集是否就绪，再判断策略公式。
- strategy 支持其他 slow_cut 分支，以上描述针对 capacity-token-aware；以运行配置为准。

## 如何核验当前行为

1. 从 balancer 的 `_init_config`、`_init_provider` 找实际 strategy 和 collector 配置。
2. 对一次 acquire 记录候选副本、prompt 长度、容量来源、inflight、命中及选择分支。
3. 确认 release 被调用，request_id 与 server_id 对得上，再观察后续占用。
4. 阅读 [test_kvc_aware_strategy.py](../../../../tests/uni_agent/agent_aware_router/strategies/test_kvc_aware_strategy.py) 及 [test_route.py](../../../../tests/uni_agent/agent_aware_router/strategies/test_route.py) 对照边界输入。
5. 配置与运行说明见 [agent-aware-router.md](../../../../docs/source/concepts/agent-aware-router.md)；单元行为不能直接证明吞吐收益。

设计追溯：[发布者重启与 replay 游标（#302，含 #335 的测试复用）](../history/routing.md)。
