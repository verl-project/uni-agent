# 路由历史：同一个地址是否还是同一份 KV 事件流？

## #302：发布者重启回到序号 0，订阅端能否继续用旧游标？

**引入了什么。** [#302](https://github.com/verl-project/uni-agent/pull/302)修正 agent-aware router 的 KV 事件恢复。发布者重启后可以在原地址从序号 0 开始；订阅端若沿用旧游标，会错过新版事件，导致路由器相信过时的缓存位置。这是发布者会话之间的恢复边界，不是说每收到一个事件都要清空游标。

**为什么这样做。** 在[自动 review](https://github.com/verl-project/uni-agent/pull/302#discussion_r4450971165)中，CodeRabbit 举例：“Retained cursor 100 makes replay start at 101; restarted publishers number events from 0.” 它建议在协议上携带发布者代际标识。作者在 PR 正文解释并采用了有界的恢复方案：已知连接中断或订阅重启时结束旧会话、失效旧游标，按发布者保留的历史重建；同一会话内仍可按序号去重。不能把评审建议写成线上协议必须提供代际字段，也不能保证发布者已丢弃的历史还能重放。

**后来谁复用。** [#335](https://github.com/verl-project/uni-agent/pull/335)维护的是 #302 已有的[同地址重启回归用例](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py#L183-L210)：让旧订阅退出、旧发布者 context 完全关闭后，再用同一地址和同一 transport 验证序号 40 → 0；改的是测试偶发的重绑竞态，没有改变生产游标契约。

**今天怎么核对。** 2026-12-01 静态核对上游 `main@be7acb00`。先看 [ZMQ transport 的 `stop()`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/collectors/transport/zmq.py#L180-L188) 关闭连接并清空游标，再看[会话开始及中断时按副本丢弃游标的分支](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agent_aware_router/collectors/transport/zmq.py#L278-L325)。换端口或新建 transport 都可能让测试变绿，却绕开“同一订阅对象重连后不能沿用旧游标”这个要验证的条件。本卡未重跑真实 vLLM 后端。

> EN: A publisher can restart at the same address and reset sequence numbers. End the old session and discard its cursor before replay; within a session deduplication still matters. #335 preserves the same transport and address and fixes test teardown, not production semantics.
