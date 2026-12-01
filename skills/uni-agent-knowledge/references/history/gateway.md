# Gateway 历史：协议保真与未完成状态

这两张卡分别处理协议输入和生成过程中的分支状态。#224 已合入，能作为实现来源；#64 关闭未合并，只作为设计反例。

## #224：Gateway 接收了请求，是否就能保证执行它的语义？

**引入了什么。** [#224](https://github.com/verl-project/uni-agent/pull/224) 给 Gateway 增加 Responses API 适配和连续 token 归一化。调用方可以用 Responses 协议发起生成，但 Gateway 不能把后端做不到的约束当作成功，例如把“禁止并行工具调用”交给一个不能保证只生成一次工具调用的后端。

**为什么这样做。** zackcxb 在 [review](https://github.com/verl-project/uni-agent/pull/224#discussion_r4131885928) 中提出：“we can reject parallel_tool_calls=false in responses_to_internal when the request enters the adapter”。[作者回复](https://github.com/verl-project/uni-agent/pull/224#discussion_r4225797518)解释了后端的能力限制，并确认把检查从输出端移到生成前，流式与非流式请求都要走它。另两个边界有各自的讨论：[不支持的图片来源不能降级成文字](https://github.com/verl-project/uni-agent/pull/224#discussion_r4255457620)；[有加密内容的 compaction 不能变成空消息](https://github.com/verl-project/uni-agent/pull/224#discussion_r4282744441)，但通知类的 `context_compaction` 与它不同。[流式 review](https://github.com/verl-project/uni-agent/pull/224#discussion_r4266349550)和[作者回复](https://github.com/verl-project/uni-agent/pull/224#discussion_r4268838744)说明为什么该版本先完成生成、再复用同一份响应发事件：条目 ID 和时间不能前后不一。

**后来谁复用。** [#168（Codex SWE recipe）](https://github.com/verl-project/uni-agent/pull/168) 合入晚于 #224；其 [Codex Agent 配置](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/codex/agent.py#L75-L89)用 `wire_api="responses"` 选择这个接口。它是协议的使用者，不能用来证明某个字段在 Gateway 已支持。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。沿 [Gateway 的 Responses 入口](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/gateway.py#L296-L315) 到 [`responses_to_internal` 的字段检查](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/adapters/openai_response.py#L476-L513)：先校验，后调用生成；`parallel_tool_calls=false` 仍显式拒绝。要新增媒体来源，另看[图片块的转换和报错](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/adapters/openai_response.py#L119-L149)。这次的伪流式选择不是所有客户端的永久契约；临时 system-message helper 也有[作者列明的依赖和行为条件](https://github.com/verl-project/uni-agent/pull/224#discussion_r4258861723)，不能只看到 TODO 就删除。

> EN: The Responses adapter must reject a request option it cannot honor before generation. Check both stream and non-stream paths; do not interpret streaming event reconstruction as a general requirement to buffer all responses. The Codex recipe consumes the protocol.

## #64：树分支已预留但生成失败，谁负责清理？

**提议了什么（关闭未合并）。** [#64](https://github.com/verl-project/uni-agent/pull/64) 尝试在一个 session 中用 prefix trie 存多条轨迹：先为分支预留 pending 节点，编码、生成完成后再提交。风险出在预留之后、提交之前。这个 PR 没有把该状态机引入主线；以下修订只发生在提案分支。

**为什么要处理失败路径。** 自动 reviewer `gemini-code-assist[bot]` [提醒](https://github.com/verl-project/uni-agent/pull/64#discussion_r3434009383)：“the pending node will be leaked.” 具体条件是 `prepare` 已调用，增量编码或多模态提取抛异常、被取消。[作者回复](https://github.com/verl-project/uni-agent/pull/64#discussion_r3434102204)称已在编码失败时 abandon 并检查 inflight 归零，另[补了生成被取消时的清理](https://github.com/verl-project/uni-agent/pull/64#discussion_r3434229595)。[全量重编码的修订](https://github.com/verl-project/uni-agent/pull/64#discussion_r3434169843)也只针对该方案：节点存本轮新增媒体，后端仍接收完整输入。作者报告的分支测试不等于主线验证。

**后来谁接手。** 作者在[关闭讨论](https://github.com/verl-project/uni-agent/pull/64#issuecomment-4740982457)指向更完整的 [#65](https://github.com/verl-project/uni-agent/pull/65)，它同样关闭未合并。后来真正合入可选共享前缀树的是 [#273](https://github.com/verl-project/uni-agent/pull/273)。它解决相近需求；没有证据说明直接复用了 #64 的 `prepare/abandon` 接口，不把它记为该接口的使用者。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。先看 [`use_tree_trajectory_manager` 默认关闭](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/config.py#L64-L71)和 [Gateway 的 session 类型选择](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/gateway.py#L402-L409)，确认要查的路径确实走树实现。沿 [`TreeGatewaySession` 异常处理](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/session/tree_session.py#L341-L360)查 mounted branch 的回滚及 inflight 请求的解除，再读[失败与等待提交锁时取消的测试](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/gateway/test_session_trajectory_tree_on_cpu.py#L358-L415)。应验证的是失败后分支和请求状态是否恢复，不是源码里有没有一个叫 `abandon` 的方法。

> EN: Closed without merging. The proposed tree reserved a branch before encoding; failure or cancellation could leave a pending node. The author's branch fix is not evidence about main. Check the optional implementation later merged in #273 and its own cleanup tests.

## #333：回滚到容量上限时，记录里还有 token，就一定要留作训练吗？

**改了什么。** [#333](https://github.com/verl-project/uni-agent/pull/333)修正普通 Gateway 会话关闭回滚链时的一个判断。连续改写最后一轮 assistant 后，响应缓冲区可能还有环境回显，却不再有可训练的模型输出。以前用“响应前缀长度不为零”决定保留；[合入改动](https://github.com/verl-project/uni-agent/commit/27455aecadd58ae9170a2a6023f8609bd35cf3c2)改为检查回滚后存活的 `response_mask`。这一步由 session 在把链转成轨迹前完成；它不判断任务奖励，也不改变客户端收到的长度终止。

**为什么这样做。** 作者 DeerTrodis 在 [PR 说明](https://github.com/verl-project/uni-agent/pull/333)中写道：“the remaining response buffer can contain observation tokens but no trainable model output.” 是否还有模型输出，由 mask 标记决定，不能靠 token 数推断。人工 reviewer yyDing1 的[评审原文](https://github.com/verl-project/uni-agent/pull/333#pullrequestreview-5968667084)只有 “LGTM”；上述理由来自作者，不是 reviewer 另提的要求。

**沿用了谁，后来谁复用。** [#88](https://github.com/verl-project/uni-agent/pull/88)引入对最后一轮 assistant 的边界回滚；[#123](https://github.com/verl-project/uni-agent/pull/123)让首轮改写也能复用链，并明确容量耗尽且没有可训练前缀时应丢弃。#333 沿用这个意图，补上“前缀非空、训练位全零”的漏判。它不是回滚机制的起源，也不要求丢弃所有达到容量的链。截至此次核对，尚未核实后续直接复用这一判断的合入 PR。

**今天怎么核对。** 2026-12-01，按上游 `main@be7acb00` 静态核对：先看 [`GatewaySession._close_length_exhausted_chain`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/session/session.py#L1052-L1083)，仅在已回滚且存活 mask 没有训练位时删除链；再读[同一个 CPU 回归的两个分支](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py#L447-L505)：两种输入都返回 `length`、不再调用后端；只有回显时 finalize 得到零条轨迹，保留较早模型输出时得到一条，且 token、mask、logprob 对齐。这里核的是普通链的关闭行为，不是 TransferQueue 消费或训练作业的运行证明。

> EN: At capacity after a rollback, a nonempty response prefix can contain observations but no trainable output. Check the surviving mask before materializing the chain. Test both branches: observations only and a prefix with earlier model output; neither should trigger another generation.
