# routing: PR 历史

生成入口： `render_history.py`. [English](README.en.md) · [中文](README.zh.md) · [人工审查原文](../../history/routing.md)

第一父提交历史截至 [`be7acb00`](https://github.com/verl-project/uni-agent/tree/be7acb0039dc4302ceb19c1c04cf3c085641d76a). 选择了 8 个路径；8 次主线变更带 PR 编号；本专题有 1 张主卡。

## 近期合入、尚待提炼

只显示最近五个尚未写入卡片的匹配项。改过同一文件能证明有交集，不能证明设计理由。

- 2026-11-24 [#311](https://github.com/verl-project/uni-agent/pull/311) [BREAKING][router] refactor: decouple collector application and store capabilities (#311) · [diff](https://github.com/verl-project/uni-agent/commit/795e40d85f98ecf5dfc25990009347821823eaae)

- 2026-11-04 [#257](https://github.com/verl-project/uni-agent/pull/257) [router, examples, docs] feat: dispatch-time in-flight block book for cold-start-free capacity routing and remaining-cap sticky rebind (#257) · [diff](https://github.com/verl-project/uni-agent/commit/df07daaa9ebef24bd84915e8f660b0a5f3de1f21)

- 2026-10-13 [#225](https://github.com/verl-project/uni-agent/pull/225) [gateway] feat: capacity_token_aware soft random pick top one (#225) · [diff](https://github.com/verl-project/uni-agent/commit/13f14f361912bf0c4cd53701bfe1e9d09510a3df)

- 2026-09-20 [#212](https://github.com/verl-project/uni-agent/pull/212) [framework] feat: discover vLLM KV event sources for agent-aware routing (#212) · [diff](https://github.com/verl-project/uni-agent/commit/092fdb0b78bfa24be2def642e050a687aa2045aa)

- 2026-09-17 [#177](https://github.com/verl-project/uni-agent/pull/177) [logging, docs, ci] feat: enhance terminal logger (#177) · [diff](https://github.com/verl-project/uni-agent/commit/ef9e784f9b05d43a775b10e106dfaac3c9c53485)

## 实现与测试文件覆盖

| 固定版本路径 | 带编号的变更次数 |
| --- | ---: |
| [`tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py) | 2 |
| [`uni_agent/agent_aware_router/balancer.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/balancer.py) | 5 |
| [`uni_agent/agent_aware_router/collectors/collector.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/collectors/collector.py) | 5 |
| [`uni_agent/agent_aware_router/collectors/transport/zmq.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/collectors/transport/zmq.py) | 3 |
| [`uni_agent/agent_aware_router/store/contracts.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/store/contracts.py) | 1 |
| [`uni_agent/agent_aware_router/store/data_store.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/store/data_store.py) | 4 |
| [`uni_agent/agent_aware_router/strategies/kvc_aware.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/strategies/kvc_aware.py) | 6 |
| [`uni_agent/agent_aware_router/strategies/routing.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/strategies/routing.py) | 3 |

## 主线 PR 时间线

按主线从新到旧。旁引表示被人工卡引用；其余路径匹配仅供发现。

| 提交日期 | PR 和主题 | 覆盖 | 本专题变更路径 |
| --- | --- | --- | --- |
| 2026-11-24 | [#311](https://github.com/verl-project/uni-agent/pull/311) [BREAKING][router] refactor: decouple collector application and store capabilities (#311) | 仅路径命中 | `uni_agent/agent_aware_router/balancer.py`, `uni_agent/agent_aware_router/collectors/collector.py`, `uni_agent/agent_aware_router/store/contracts.py`, `uni_agent/agent_aware_router/store/data_store.py`, `uni_agent/agent_aware_router/strategies/kvc_aware.py`, `uni_agent/agent_aware_router/strategies/routing.py` |
| 2026-11-19 | [#335](https://github.com/verl-project/uni-agent/pull/335) [router] test: wait for publisher shutdown before rebinding (#335) | 被旁引：[routing #302](../routing/README.zh.md#pr-302) | `tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py` |
| 2026-11-16 | [#302](https://github.com/verl-project/uni-agent/pull/302) [router] fix: recover KV streams after disconnects and harden cleanup (#302) | 主卡：[routing #302](../routing/README.zh.md#pr-302) | `tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py`, `uni_agent/agent_aware_router/balancer.py`, `uni_agent/agent_aware_router/collectors/collector.py`, `uni_agent/agent_aware_router/collectors/transport/zmq.py`, `uni_agent/agent_aware_router/store/data_store.py`, `uni_agent/agent_aware_router/strategies/kvc_aware.py` |
| 2026-11-04 | [#257](https://github.com/verl-project/uni-agent/pull/257) [router, examples, docs] feat: dispatch-time in-flight block book for cold-start-free capacity routing and remaining-cap sticky rebind (#257) | 仅路径命中 | `uni_agent/agent_aware_router/collectors/collector.py`, `uni_agent/agent_aware_router/store/data_store.py`, `uni_agent/agent_aware_router/strategies/kvc_aware.py` |
| 2026-10-13 | [#225](https://github.com/verl-project/uni-agent/pull/225) [gateway] feat: capacity_token_aware soft random pick top one (#225) | 仅路径命中 | `uni_agent/agent_aware_router/strategies/kvc_aware.py` |
| 2026-09-20 | [#212](https://github.com/verl-project/uni-agent/pull/212) [framework] feat: discover vLLM KV event sources for agent-aware routing (#212) | 仅路径命中 | `uni_agent/agent_aware_router/balancer.py` |
| 2026-09-17 | [#177](https://github.com/verl-project/uni-agent/pull/177) [logging, docs, ci] feat: enhance terminal logger (#177) | 仅路径命中 | `uni_agent/agent_aware_router/balancer.py`, `uni_agent/agent_aware_router/collectors/collector.py`, `uni_agent/agent_aware_router/collectors/transport/zmq.py`, `uni_agent/agent_aware_router/strategies/kvc_aware.py`, `uni_agent/agent_aware_router/strategies/routing.py` |
| 2026-09-11 | [#141](https://github.com/verl-project/uni-agent/pull/141) [framework, gateway] feat: add agent-aware router (#141) | 主卡：[testing #141](../testing/README.zh.md#pr-141) | `uni_agent/agent_aware_router/balancer.py`, `uni_agent/agent_aware_router/collectors/collector.py`, `uni_agent/agent_aware_router/collectors/transport/zmq.py`, `uni_agent/agent_aware_router/store/data_store.py`, `uni_agent/agent_aware_router/strategies/kvc_aware.py`, `uni_agent/agent_aware_router/strategies/routing.py` |

## 决策卡与变更摘录

<a name="pr-302"></a>

### [#302](https://github.com/verl-project/uni-agent/pull/302) [router] fix: recover KV streams after disconnects and harden cleanup

2026-11-16 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/ed1e932e876de7dcccfb80a05faf1b64158c59c2) · 共变更 35 个文件

**引入了什么。** [#302](https://github.com/verl-project/uni-agent/pull/302)修正 agent-aware router 的 KV 事件恢复。发布者重启后可以在原地址从序号 0 开始；订阅端若沿用旧游标，会错过新版事件，导致路由器相信过时的缓存位置。这是发布者会话之间的恢复边界，不是说每收到一个事件都要清空游标。

**为什么这样做。** 在[自动 review](https://github.com/verl-project/uni-agent/pull/302#discussion_r4450971165)中，CodeRabbit 举例：“Retained cursor 100 makes replay start at 101; restarted publishers number events from 0.” 它建议在协议上携带发布者代际标识。作者在 PR 正文解释并采用了有界的恢复方案：已知连接中断或订阅重启时结束旧会话、失效旧游标，按发布者保留的历史重建；同一会话内仍可按序号去重。不能把评审建议写成线上协议必须提供代际字段，也不能保证发布者已丢弃的历史还能重放。

**后来谁复用。** [#335](https://github.com/verl-project/uni-agent/pull/335)维护的是 #302 已有的[同地址重启回归用例](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py#L183-L210)：让旧订阅退出、旧发布者 context 完全关闭后，再用同一地址和同一 transport 验证序号 40 → 0；改的是测试偶发的重绑竞态，没有改变生产游标契约。

**今天怎么核对。** 2026-12-01 静态核对上游 `main@be7acb00`。先看 [ZMQ transport 的 `stop()`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/collectors/transport/zmq.py#L180-L188) 关闭连接并清空游标，再看[会话开始及中断时按副本丢弃游标的分支](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/collectors/transport/zmq.py#L278-L325)。换端口或新建 transport 都可能让测试变绿，却绕开“同一订阅对象重连后不能沿用旧游标”这个要验证的条件。本卡未重跑真实 vLLM 后端。

- test: [`tests/uni_agent/agent_aware_router/collectors/test_collector_lifecycle.py`](https://github.com/verl-project/uni-agent/blob/ed1e932e876de7dcccfb80a05faf1b64158c59c2/tests/uni_agent/agent_aware_router/collectors/test_collector_lifecycle.py#L100) (+400/−0); 历史 diff 节选

````diff
+def test_startup_timeout_keeps_cleanup_failure_as_its_cause(monkeypatch, cleanup_error):
+def test_stop_timeout_retains_pending_cleanup_until_retry():
+def test_stop_reports_dead_loop_cleanup_failure_without_waiting(monkeypatch, closed_loop):
````

- test: [`tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py`](https://github.com/verl-project/uni-agent/blob/ed1e932e876de7dcccfb80a05faf1b64158c59c2/tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py#L53) (+1207/−0); 历史 diff 节选

````diff
+async def _request(router):
+    "disconnected_socket", ["pub", "router"], ids=["only-sub-disconnects", "only-replay-disconnects"]
+                await _respond(source.router, [(0, b"recovered")])
````

- implementation: [`uni_agent/agent_aware_router/collectors/transport/zmq.py`](https://github.com/verl-project/uni-agent/blob/ed1e932e876de7dcccfb80a05faf1b64158c59c2/uni_agent/agent_aware_router/collectors/transport/zmq.py#L38) (+453/−174); 历史 diff 节选

````diff
+class _StreamReset(Exception):
+    """Invalid wire framing, counted separately from recoverable interruptions."""
-    """Per-endpoint ZMQ socket bundle (internal — not exported)."""
````

## 尚未合入的候选

仅按标题匹配，不代表已合入。快照： 2026-12-01.

- [#357](https://github.com/verl-project/uni-agent/pull/357) [examples] feat: add opt-in agent-aware routing to Claude Code SWE tr…

- [#356](https://github.com/verl-project/uni-agent/pull/356) [BREAKING][router, docs] refactor: finish the collector/store boundar…

- [#350](https://github.com/verl-project/uni-agent/pull/350) [router] feat: recover KV cache estimates when metadata or endpoints arrive late

- [#349](https://github.com/verl-project/uni-agent/pull/349) [router] feat: account for per-replica KV capacity when routing

- [#348](https://github.com/verl-project/uni-agent/pull/348) [router] feat: estimate reusable prefixes across hybrid KV cache groups

- [#345](https://github.com/verl-project/uni-agent/pull/345) [sandbox, framework] feat: add AgentEnv sandbox and traffic-split routing

- [#340](https://github.com/verl-project/uni-agent/pull/340) [router] feat: add PD decode policies with exact reservation accounting

- [#328](https://github.com/verl-project/uni-agent/pull/328) [router, ci] feat: add Ascend e2e coverage for agent-aware routing

- [#320](https://github.com/verl-project/uni-agent/pull/320) [router] fix: preserve LRU recency during bulk operations

- [#301](https://github.com/verl-project/uni-agent/pull/301) [router] fix: synchronize router cache lifecycle
