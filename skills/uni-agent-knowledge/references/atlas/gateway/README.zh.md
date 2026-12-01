# gateway: PR 历史

生成入口： `render_history.py`. [English](README.en.md) · [中文](README.zh.md) · [人工审查原文](../../history/gateway.md)

第一父提交历史截至 [`be7acb00`](https://github.com/verl-project/uni-agent/tree/be7acb0039dc4302ceb19c1c04cf3c085641d76a). 选择了 9 个路径；43 次主线变更带 PR 编号；本专题有 3 张主卡。

## 近期合入、尚待提炼

只显示最近五个尚未写入卡片的匹配项。改过同一文件能证明有交集，不能证明设计理由。

- 2026-12-01 [#364](https://github.com/verl-project/uni-agent/pull/364) [gateway] fix: preserve routes across generation turns (#364) · [diff](https://github.com/verl-project/uni-agent/commit/be7acb0039dc4302ceb19c1c04cf3c085641d76a)

- 2026-12-01 [#362](https://github.com/verl-project/uni-agent/pull/362) [framework, gateway] feat: support sampler top-k heads for score centering (#362) · [diff](https://github.com/verl-project/uni-agent/commit/81e6237ef274a2ef3aef2e10970a0791f20d0793)

- 2026-11-24 [#346](https://github.com/verl-project/uni-agent/pull/346) [gateway] feat: bind HTTP addresses from the node environment (#346) · [diff](https://github.com/verl-project/uni-agent/commit/3445cdaa6ae023d78e32e94078a6d452a45dc6f6)

- 2026-11-20 [#310](https://github.com/verl-project/uni-agent/pull/310) [framework, gateway, examples] feat: support custom trajectory selection (#310) · [diff](https://github.com/verl-project/uni-agent/commit/aa33dab753beb2294dad727207dee59b19bf7eb2)

- 2026-11-10 [#323](https://github.com/verl-project/uni-agent/pull/323) [gateway] fix: preserve call order for Claude Code parallel tool results (#323) · [diff](https://github.com/verl-project/uni-agent/commit/3e752058bc421bfe5bdd2196d02cdc825b56dd0f)

## 实现与测试文件覆盖

| 固定版本路径 | 带编号的变更次数 |
| --- | ---: |
| [`tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py) | 21 |
| [`uni_agent/gateway/adapters/anthropic.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/adapters/anthropic.py) | 4 |
| [`uni_agent/gateway/adapters/openai_response.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/adapters/openai_response.py) | 1 |
| [`uni_agent/gateway/config.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/config.py) | 14 |
| [`uni_agent/gateway/gateway.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/gateway.py) | 21 |
| [`uni_agent/gateway/manager.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/manager.py) | 3 |
| [`uni_agent/gateway/session/codec.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/session/codec.py) | 19 |
| [`uni_agent/gateway/session/session.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/session/session.py) | 25 |
| [`uni_agent/gateway/session/tree_session.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/session/tree_session.py) | 4 |

## 主线 PR 时间线

按主线从新到旧。旁引表示被人工卡引用；其余路径匹配仅供发现。

| 提交日期 | PR 和主题 | 覆盖 | 本专题变更路径 |
| --- | --- | --- | --- |
| 2026-12-01 | [#364](https://github.com/verl-project/uni-agent/pull/364) [gateway] fix: preserve routes across generation turns (#364) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/session.py`, `uni_agent/gateway/session/tree_session.py` |
| 2026-12-01 | [#362](https://github.com/verl-project/uni-agent/pull/362) [framework, gateway] feat: support sampler top-k heads for score centering (#362) | 仅路径命中 | `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/session.py`, `uni_agent/gateway/session/tree_session.py` |
| 2026-11-24 | [#346](https://github.com/verl-project/uni-agent/pull/346) [gateway] feat: bind HTTP addresses from the node environment (#346) | 仅路径命中 | `uni_agent/gateway/gateway.py` |
| 2026-11-20 | [#310](https://github.com/verl-project/uni-agent/pull/310) [framework, gateway, examples] feat: support custom trajectory selection (#310) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/session.py`, `uni_agent/gateway/session/tree_session.py` |
| 2026-11-19 | [#333](https://github.com/verl-project/uni-agent/pull/333) [gateway] fix: discard observation-only rollback chains at capacity (#333) | 主卡：[gateway #333](../gateway/README.zh.md#pr-333) | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/session.py` |
| 2026-11-10 | [#323](https://github.com/verl-project/uni-agent/pull/323) [gateway] fix: preserve call order for Claude Code parallel tool results (#323) | 仅路径命中 | `uni_agent/gateway/adapters/anthropic.py` |
| 2026-11-06 | [#313](https://github.com/verl-project/uni-agent/pull/313) [gateway] fix: preserve legacy CT API for text-only VL contexts (#313) | 仅路径命中 | `uni_agent/gateway/session/codec.py` |
| 2026-11-04 | [#283](https://github.com/verl-project/uni-agent/pull/283) [framework, gateway, training, examples] feat: add multi-agent multi-policy training recipe (#283) | 仅路径命中 | `uni_agent/gateway/gateway.py`, `uni_agent/gateway/manager.py` |
| 2026-10-31 | [#273](https://github.com/verl-project/uni-agent/pull/273) [gateway] feat: add shared-prefix tree trajectory manager (#273) | 被旁引：[gateway #64](../gateway/README.zh.md#pr-64) | `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/tree_session.py` |
| 2026-10-30 | [#291](https://github.com/verl-project/uni-agent/pull/291) [tasks, gateway] feat: support Harbor endpoint allowlisting and DeepSeek V4 prompts (#291) | 仅路径命中 | `uni_agent/gateway/session/codec.py` |
| 2026-10-20 | [#270](https://github.com/verl-project/uni-agent/pull/270) [gateway] feat: preserve harness identity through generation (#270) | 仅路径命中 | `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/session.py` |
| 2026-10-16 | [#224](https://github.com/verl-project/uni-agent/pull/224) [gateway] feat: add Responses API and continuous-token normalization (#224) | 主卡：[gateway #224](../gateway/README.zh.md#pr-224); 被旁引：[architecture #25](../architecture/README.zh.md#pr-25), [agent-integration #168](../agent-integration/README.zh.md#pr-168) | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/adapters/openai_response.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/session.py` |
| 2026-10-15 | [#214](https://github.com/verl-project/uni-agent/pull/214) [gateway] feat: support incremental images in Continuous Token context merging (#214) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/session.py` |
| 2026-10-14 | [#260](https://github.com/verl-project/uni-agent/pull/260) [gateway] perf: skip streaming deltas for all ParserEngine complete responses (#260) | 仅路径命中 | `uni_agent/gateway/session/codec.py` |
| 2026-09-30 | [#236](https://github.com/verl-project/uni-agent/pull/236) [gateway] perf: skip unused Qwen3 argument deltas for complete responses (#236) | 仅路径命中 | `uni_agent/gateway/session/codec.py` |
| 2026-09-28 | [#221](https://github.com/verl-project/uni-agent/pull/221) [gateway, framework, docs] feat: expose trajectory observability (#221) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/session.py` |
| 2026-09-17 | [#204](https://github.com/verl-project/uni-agent/pull/204) [BREAKING][gateway, framework, docs] feat: coalesce all exact in-flight requests by default (#204) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/config.py`, `uni_agent/gateway/session/session.py` |
| 2026-09-17 | [#193](https://github.com/verl-project/uni-agent/pull/193) [agents, framework, gateway, docs, examples] refactor: align white-box sampling configuration (#193) | 仅路径命中 | `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py` |
| 2026-09-17 | [#203](https://github.com/verl-project/uni-agent/pull/203) [gateway] fix: warn when trajectory capacity stops generation (#203) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/session.py` |
| 2026-09-17 | [#189](https://github.com/verl-project/uni-agent/pull/189) [gateway] fix: exclude chains with a positive assistant span (#189) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/session.py` |
| 2026-09-17 | [#177](https://github.com/verl-project/uni-agent/pull/177) [logging, docs, ci] feat: enhance terminal logger (#177) | 仅路径命中 | `uni_agent/gateway/adapters/anthropic.py`, `uni_agent/gateway/gateway.py` |
| 2026-09-17 | [#187](https://github.com/verl-project/uni-agent/pull/187) [gateway] feat: coalesce exact in-flight retries (#187) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/session.py` |
| 2026-09-11 | [#164](https://github.com/verl-project/uni-agent/pull/164) [gateway] feat: integrate Continuous Token encoding (#164) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/session.py` |
| 2026-09-11 | [#141](https://github.com/verl-project/uni-agent/pull/141) [framework, gateway] feat: add agent-aware router (#141) | 主卡：[testing #141](../testing/README.zh.md#pr-141) | `uni_agent/gateway/session/session.py` |
| 2026-09-04 | [#109](https://github.com/verl-project/uni-agent/pull/109) [BREAKING][framework, gateway, tasks] refactor: replace mixed reward info with typed runner results (#109) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/session.py` |
| 2026-09-01 | [#159](https://github.com/verl-project/uni-agent/pull/159) [ci] refactor: add cpu and level label (#159) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py` |
| 2026-08-25 | [#124](https://github.com/verl-project/uni-agent/pull/124) [tools, agents] feat: Instrument Uni-Agent with RL-Insight Agent Loop Observability (#124) | 仅路径命中 | `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/session.py` |
| 2026-08-21 | [#131](https://github.com/verl-project/uni-agent/pull/131) [gateway] feat: add tool parser cache opt-out (#131) | 仅路径命中 | `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/codec.py` |
| 2026-08-19 | [#127](https://github.com/verl-project/uni-agent/pull/127) [gateway] perf: add tool parser cache (#127) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/codec.py` |
| 2026-08-18 | [#115](https://github.com/verl-project/uni-agent/pull/115) [gateway] feat: fall back to a builtin Hermes tool-call parser (#115) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/codec.py` |
| 2026-08-17 | [#123](https://github.com/verl-project/uni-agent/pull/123) [gateway] fix: reuse first-assistant rollback chains (#123) | 被旁引：[gateway #333](../gateway/README.zh.md#pr-333) | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/session.py` |
| 2026-08-12 | [#116](https://github.com/verl-project/uni-agent/pull/116) [gateway] fix: support vLLM 0.18 tool parsers (#116) | 仅路径命中 | `uni_agent/gateway/session/codec.py` |
| 2026-08-04 | [#101](https://github.com/verl-project/uni-agent/pull/101) [gateway, agents] fix: align Gateway tokenization and ReAct tool execution (#101) | 仅路径命中 | `uni_agent/gateway/session/codec.py` |
| 2026-08-04 | [#106](https://github.com/verl-project/uni-agent/pull/106) [gateway] fix: remove stale generation prompt on rollback (#106) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/session.py` |
| 2026-07-30 | [#103](https://github.com/verl-project/uni-agent/pull/103) [gateway, framework] fix: propagate gateway-reported weight versions to trajectories (#103) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/session/session.py` |
| 2026-07-29 | [#97](https://github.com/verl-project/uni-agent/pull/97) [core] fix: enforce total trajectory capacity instead of response length (#97) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/config.py`, `uni_agent/gateway/session/session.py` |
| 2026-07-24 | [#92](https://github.com/verl-project/uni-agent/pull/92) [core] fix: stop fabricating rollout log probabilities (#92) | 仅路径命中 | `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py` |
| 2026-07-23 | [#88](https://github.com/verl-project/uni-agent/pull/88) [core] feat: support rollback for rewritten last assistant messages (#88) | 被旁引：[gateway #333](../gateway/README.zh.md#pr-333) | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/session.py` |
| 2026-07-20 | [#83](https://github.com/verl-project/uni-agent/pull/83) [BREAKING][core] refactor: unify agent runtime and training interfaces (#83) | 仅路径命中 | `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/session.py` |
| 2026-07-17 | [#66](https://github.com/verl-project/uni-agent/pull/66) [train] feat: Multiple Linear Chains for Gateway Sessions (#66) | 仅路径命中 | `tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`, `uni_agent/gateway/adapters/anthropic.py`, `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/session.py` |
| 2026-07-16 | [#78](https://github.com/verl-project/uni-agent/pull/78) [examples] feat: add Claude Code blackbox training recipe (#78) | 仅路径命中 | `uni_agent/gateway/adapters/anthropic.py`, `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/session.py` |
| 2026-06-18 | [#58](https://github.com/verl-project/uni-agent/pull/58) [train] feat: Add AgentFramework base class and OpenAI example implementation (#58) | 被旁引：[architecture #25](../architecture/README.zh.md#pr-25) | `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/manager.py`, `uni_agent/gateway/session/codec.py`, `uni_agent/gateway/session/session.py` |
| 2026-06-10 | [#25](https://github.com/verl-project/uni-agent/pull/25) [train] feat: add blackbox agent gateway (#25) | 主卡：[architecture #25](../architecture/README.zh.md#pr-25) | `uni_agent/gateway/config.py`, `uni_agent/gateway/gateway.py`, `uni_agent/gateway/manager.py` |

## 决策卡与变更摘录

<a name="pr-64"></a>

### [#64](https://github.com/verl-project/uni-agent/pull/64) [gateway] Prefix Trie for multi-trajectory storage (M1)

2026-06-18 · **closed-unmerged** · [变更](https://github.com/verl-project/uni-agent/pull/64/files) · 共变更 8 个文件

**提议了什么（关闭未合并）。** [#64](https://github.com/verl-project/uni-agent/pull/64) 尝试在一个 session 中用 prefix trie 存多条轨迹：先为分支预留 pending 节点，编码、生成完成后再提交。风险出在预留之后、提交之前。这个 PR 没有把该状态机引入主线；以下修订只发生在提案分支。

**为什么要处理失败路径。** 自动 reviewer `gemini-code-assist[bot]` [提醒](https://github.com/verl-project/uni-agent/pull/64#discussion_r3434009383)：“the pending node will be leaked.” 具体条件是 `prepare` 已调用，增量编码或多模态提取抛异常、被取消。[作者回复](https://github.com/verl-project/uni-agent/pull/64#discussion_r3434102204)称已在编码失败时 abandon 并检查 inflight 归零，另[补了生成被取消时的清理](https://github.com/verl-project/uni-agent/pull/64#discussion_r3434229595)。[全量重编码的修订](https://github.com/verl-project/uni-agent/pull/64#discussion_r3434169843)也只针对该方案：节点存本轮新增媒体，后端仍接收完整输入。作者报告的分支测试不等于主线验证。

**后来谁接手。** 作者在[关闭讨论](https://github.com/verl-project/uni-agent/pull/64#issuecomment-4740982457)指向更完整的 [#65](https://github.com/verl-project/uni-agent/pull/65)，它同样关闭未合并。后来真正合入可选共享前缀树的是 [#273](https://github.com/verl-project/uni-agent/pull/273)。它解决相近需求；没有证据说明直接复用了 #64 的 `prepare/abandon` 接口，不把它记为该接口的使用者。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。先看 [`use_tree_trajectory_manager` 默认关闭](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/config.py#L64-L71)和 [Gateway 的 session 类型选择](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/gateway.py#L402-L409)，确认要查的路径确实走树实现。沿 [`TreeGatewaySession` 异常处理](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/session/tree_session.py#L341-L360)查 mounted branch 的回滚及 inflight 请求的解除，再读[失败与等待提交锁时取消的测试](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/gateway/test_session_trajectory_tree_on_cpu.py#L358-L415)。应验证的是失败后分支和请求状态是否恢复，不是源码里有没有一个叫 `abandon` 的方法。

- test: [`tests/uni_agent/gateway/test_trie_on_cpu.py`](https://github.com/verl-project/uni-agent/blob/7f9f42ec69cafa1dbc27d5c9a1c7f0cec73afeab/tests/uni_agent/gateway/test_trie_on_cpu.py#L1) (+395/−0); 历史 diff 节选

````diff
+"""CPU-only unit tests for the gateway prefix trie (issue #51, M1).
+    trie = PrefixTrie()
+    trie = PrefixTrie()
````

- implementation: [`uni_agent/gateway/config.py`](https://github.com/verl-project/uni-agent/blob/7f9f42ec69cafa1dbc27d5c9a1c7f0cec73afeab/uni_agent/gateway/config.py#L32) (+5/−0); 历史 diff 节选

````diff
+        gateway_trie_enabled: When True, sessions store turns in a prefix trie
+            (multi-branch reattachment, best-of-N, sub-agent, warm-start) instead
+            of a single linear active trajectory. Off by default; flag-off must
````

- implementation: [`uni_agent/gateway/gateway.py`](https://github.com/verl-project/uni-agent/blob/7f9f42ec69cafa1dbc27d5c9a1c7f0cec73afeab/uni_agent/gateway/gateway.py#L54) (+2/−0); 历史 diff 节选

````diff
+        self._trie_enabled = config.gateway_trie_enabled
````

<a name="pr-224"></a>

### [#224](https://github.com/verl-project/uni-agent/pull/224) [gateway] feat: add Responses API and continuous-token normalization

2026-10-16 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/b2bbf83b0ee54fe31d68f4363ddb8aba72fe9913) · 共变更 14 个文件

**引入了什么。** [#224](https://github.com/verl-project/uni-agent/pull/224) 给 Gateway 增加 Responses API 适配和连续 token 归一化。调用方可以用 Responses 协议发起生成，但 Gateway 不能把后端做不到的约束当作成功，例如把“禁止并行工具调用”交给一个不能保证只生成一次工具调用的后端。

**为什么这样做。** zackcxb 在 [review](https://github.com/verl-project/uni-agent/pull/224#discussion_r4131885928) 中提出：“we can reject parallel_tool_calls=false in responses_to_internal when the request enters the adapter”。[作者回复](https://github.com/verl-project/uni-agent/pull/224#discussion_r4225797518)解释了后端的能力限制，并确认把检查从输出端移到生成前，流式与非流式请求都要走它。另两个边界有各自的讨论：[不支持的图片来源不能降级成文字](https://github.com/verl-project/uni-agent/pull/224#discussion_r4255457620)；[有加密内容的 compaction 不能变成空消息](https://github.com/verl-project/uni-agent/pull/224#discussion_r4282744441)，但通知类的 `context_compaction` 与它不同。[流式 review](https://github.com/verl-project/uni-agent/pull/224#discussion_r4266349550)和[作者回复](https://github.com/verl-project/uni-agent/pull/224#discussion_r4268838744)说明为什么该版本先完成生成、再复用同一份响应发事件：条目 ID 和时间不能前后不一。

**后来谁复用。** [#168（Codex SWE recipe）](https://github.com/verl-project/uni-agent/pull/168) 合入晚于 #224；其 [Codex Agent 配置](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/codex/agent.py#L75-L89)用 `wire_api="responses"` 选择这个接口。它是协议的使用者，不能用来证明某个字段在 Gateway 已支持。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。沿 [Gateway 的 Responses 入口](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/gateway.py#L296-L315) 到 [`responses_to_internal` 的字段检查](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/adapters/openai_response.py#L476-L513)：先校验，后调用生成；`parallel_tool_calls=false` 仍显式拒绝。要新增媒体来源，另看[图片块的转换和报错](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/adapters/openai_response.py#L119-L149)。这次的伪流式选择不是所有客户端的永久契约；临时 system-message helper 也有[作者列明的依赖和行为条件](https://github.com/verl-project/uni-agent/pull/224#discussion_r4258861723)，不能只看到 TODO 就删除。

- documentation: [`docs/source/concepts/gateway-and-trajectories.md`](https://github.com/verl-project/uni-agent/blob/074b1ab142d85410b9233a4f728b8c74ad7f3273/docs/source/concepts/gateway-and-trajectories.md#L38) (+50/−1); 历史 diff 节选

````diff
-5. The Agent sends OpenAI Chat Completions or Anthropic Messages requests to the session URL.
+5. The Agent sends OpenAI Chat Completions, Responses, or Anthropic Messages requests to the session URL.
````

- test: [`tests/uni_agent/gateway/adapters/test_responses_adapter.py`](https://github.com/verl-project/uni-agent/blob/b2bbf83b0ee54fe31d68f4363ddb8aba72fe9913/tests/uni_agent/gateway/adapters/test_responses_adapter.py#L662) (+1137/−0); 历史 diff 节选

````diff
+def test_responses_system_normalization_preserves_mixed_image_content():
+def test_responses_rejects_chat_token_limit_field(overrides):
+def test_responses_maps_only_canonical_output_token_limit(limit, expected):
````

- implementation: [`uni_agent/gateway/adapters/openai_response.py`](https://github.com/verl-project/uni-agent/blob/b2bbf83b0ee54fe31d68f4363ddb8aba72fe9913/uni_agent/gateway/adapters/openai_response.py#L1) (+849/−0); 历史 diff 节选

````diff
+"""OpenAI Responses wire adapter for per-session gateway endpoints.
+        raise MalformedRequestError(f"Responses tool type {tool_type!r} is not supported by this gateway")
+            raise MalformedRequestError(f"{key} is not a Responses field; use max_output_tokens")
````

<a name="pr-333"></a>

### [#333](https://github.com/verl-project/uni-agent/pull/333) [gateway] fix: discard observation-only rollback chains at capacity

2026-11-19 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/27455aecadd58ae9170a2a6023f8609bd35cf3c2) · 共变更 2 个文件

**改了什么。** [#333](https://github.com/verl-project/uni-agent/pull/333)修正普通 Gateway 会话关闭回滚链时的一个判断。连续改写最后一轮 assistant 后，响应缓冲区可能还有环境回显，却不再有可训练的模型输出。以前用“响应前缀长度不为零”决定保留；[合入改动](https://github.com/verl-project/uni-agent/commit/27455aecadd58ae9170a2a6023f8609bd35cf3c2)改为检查回滚后存活的 `response_mask`。这一步由 session 在把链转成轨迹前完成；它不判断任务奖励，也不改变客户端收到的长度终止。

**为什么这样做。** 作者 DeerTrodis 在 [PR 说明](https://github.com/verl-project/uni-agent/pull/333)中写道：“the remaining response buffer can contain observation tokens but no trainable model output.” 是否还有模型输出，由 mask 标记决定，不能靠 token 数推断。人工 reviewer yyDing1 的[评审原文](https://github.com/verl-project/uni-agent/pull/333#pullrequestreview-5968667084)只有 “LGTM”；上述理由来自作者，不是 reviewer 另提的要求。

**沿用了谁，后来谁复用。** [#88](https://github.com/verl-project/uni-agent/pull/88)引入对最后一轮 assistant 的边界回滚；[#123](https://github.com/verl-project/uni-agent/pull/123)让首轮改写也能复用链，并明确容量耗尽且没有可训练前缀时应丢弃。#333 沿用这个意图，补上“前缀非空、训练位全零”的漏判。它不是回滚机制的起源，也不要求丢弃所有达到容量的链。截至此次核对，尚未核实后续直接复用这一判断的合入 PR。

**今天怎么核对。** 2026-12-01，按上游 `main@be7acb00` 静态核对：先看 [`GatewaySession._close_length_exhausted_chain`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/gateway/session/session.py#L1052-L1083)，仅在已回滚且存活 mask 没有训练位时删除链；再读[同一个 CPU 回归的两个分支](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py#L447-L505)：两种输入都返回 `length`、不再调用后端；只有回显时 finalize 得到零条轨迹，保留较早模型输出时得到一条，且 token、mask、logprob 对齐。这里核的是普通链的关闭行为，不是 TransferQueue 消费或训练作业的运行证明。

- test: [`tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py`](https://github.com/verl-project/uni-agent/blob/27455aecadd58ae9170a2a6023f8609bd35cf3c2/tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py#L421) (+62/−0); 历史 diff 节选

````diff
+async def test_repeated_rollback_at_capacity_keeps_only_trainable_prefixes(keep_earlier_output):
+    """An observation-only response prefix is not a trainable trajectory."""
+        "repeated-rollback-capacity",
````

- implementation: [`uni_agent/gateway/session/session.py`](https://github.com/verl-project/uni-agent/blob/521efceb651d35a4ca67f4720020f474d4878a8f/uni_agent/gateway/session/session.py#L948) (+3/−2); 历史 diff 节选

````diff
-        if encoded.rollback_applied and chain.last_assistant_start.response_ids_len == 0:
+        if encoded.rollback_applied and not any(encoded.buffer.response_mask):
+            # A nonempty response prefix can contain only observation tokens.
````

## 尚未合入的候选

仅按标题匹配，不代表已合入。快照： 2026-12-01.

- [#353](https://github.com/verl-project/uni-agent/pull/353) [gateway] feat: expose per-generation token spans

- [#332](https://github.com/verl-project/uni-agent/pull/332) [gateway, tools] feat: inspect session exports and evaluate diagnostic guidance

- [#286](https://github.com/verl-project/uni-agent/pull/286) [gateway] feat: support json_schema response_format in chat completions

- [#256](https://github.com/verl-project/uni-agent/pull/256) [gateway] fix: settle generation before aborting session ownership

- [#244](https://github.com/verl-project/uni-agent/pull/244) [framework, gateway] feat: bind backend routes inside gateway sessions

- [#242](https://github.com/verl-project/uni-agent/pull/242) [framework, gateway] feat: expose model request and session admission metrics

- [#241](https://github.com/verl-project/uni-agent/pull/241) [framework, gateway] fix: settle cancelled session creation

- [#218](https://github.com/verl-project/uni-agent/pull/218) [gateway, framework] feat: annotate inferred trajectory split signals

- [#186](https://github.com/verl-project/uni-agent/pull/186) [gateway] feat: support opt-in repeated-prompt rollback

- [#179](https://github.com/verl-project/uni-agent/pull/179) [gateway] feat: add agent-aware KV cache offload
