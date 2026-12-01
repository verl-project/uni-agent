# architecture: PR 历史

生成入口： `render_history.py`. [English](README.en.md) · [中文](README.zh.md) · [人工审查原文](../../history/architecture.md)

第一父提交历史截至 [`be7acb00`](https://github.com/verl-project/uni-agent/tree/be7acb0039dc4302ceb19c1c04cf3c085641d76a). 选择了 7 个路径；31 次主线变更带 PR 编号；本专题有 2 张主卡。

## 近期合入、尚待提炼

只显示最近五个尚未写入卡片的匹配项。改过同一文件能证明有交集，不能证明设计理由。

- 2026-12-01 [#362](https://github.com/verl-project/uni-agent/pull/362) [framework, gateway] feat: support sampler top-k heads for score centering (#362) · [diff](https://github.com/verl-project/uni-agent/commit/81e6237ef274a2ef3aef2e10970a0791f20d0793)

- 2026-11-20 [#310](https://github.com/verl-project/uni-agent/pull/310) [framework, gateway, examples] feat: support custom trajectory selection (#310) · [diff](https://github.com/verl-project/uni-agent/commit/aa33dab753beb2294dad727207dee59b19bf7eb2)

- 2026-11-19 [#264](https://github.com/verl-project/uni-agent/pull/264) [framework] feat: publish per-session status markers to TransferQueue (#264) · [diff](https://github.com/verl-project/uni-agent/commit/521efceb651d35a4ca67f4720020f474d4878a8f)

- 2026-11-04 [#283](https://github.com/verl-project/uni-agent/pull/283) [framework, gateway, training, examples] feat: add multi-agent multi-policy training recipe (#283) · [diff](https://github.com/verl-project/uni-agent/commit/02760c3d222366d513845401833caed06be79b47)

- 2026-10-01 [#237](https://github.com/verl-project/uni-agent/pull/237) [framework, tasks] feat: retain runner scoring diagnostics in trajectories (#237) · [diff](https://github.com/verl-project/uni-agent/commit/00b20d72d35816a3d66e6137c424a5b60e92d062)

## 实现与测试文件覆盖

| 固定版本路径 | 带编号的变更次数 |
| --- | ---: |
| [`tests/uni_agent/framework/test_task_runner.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/framework/test_task_runner.py) | 6 |
| [`uni_agent/framework/base.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/framework/base.py) | 3 |
| [`uni_agent/framework/framework.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/framework/framework.py) | 29 |
| [`uni_agent/framework/task_runner.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/framework/task_runner.py) | 9 |
| [`uni_agent/framework/trajectory_selection.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/framework/trajectory_selection.py) | 1 |
| [`uni_agent/tasks/base.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/tasks/base.py) | 5 |
| [`uni_agent/tasks/config.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/tasks/config.py) | 2 |

## 主线 PR 时间线

按主线从新到旧。旁引表示被人工卡引用；其余路径匹配仅供发现。

| 提交日期 | PR 和主题 | 覆盖 | 本专题变更路径 |
| --- | --- | --- | --- |
| 2026-12-01 | [#362](https://github.com/verl-project/uni-agent/pull/362) [framework, gateway] feat: support sampler top-k heads for score centering (#362) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-11-20 | [#310](https://github.com/verl-project/uni-agent/pull/310) [framework, gateway, examples] feat: support custom trajectory selection (#310) | 仅路径命中 | `uni_agent/framework/framework.py`, `uni_agent/framework/trajectory_selection.py` |
| 2026-11-19 | [#264](https://github.com/verl-project/uni-agent/pull/264) [framework] feat: publish per-session status markers to TransferQueue (#264) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-11-04 | [#283](https://github.com/verl-project/uni-agent/pull/283) [framework, gateway, training, examples] feat: add multi-agent multi-policy training recipe (#283) | 仅路径命中 | `uni_agent/framework/base.py`, `uni_agent/framework/framework.py`, `uni_agent/framework/task_runner.py` |
| 2026-11-02 | [#280](https://github.com/verl-project/uni-agent/pull/280) [sandbox, framework] feat: support OpenJiuwen agent-dx sandbox (#280) | 被旁引：[architecture #128](../architecture/README.zh.md#pr-128) | `tests/uni_agent/framework/test_task_runner.py`, `uni_agent/framework/task_runner.py` |
| 2026-10-31 | [#273](https://github.com/verl-project/uni-agent/pull/273) [gateway] feat: add shared-prefix tree trajectory manager (#273) | 被旁引：[gateway #64](../gateway/README.zh.md#pr-64) | `uni_agent/framework/framework.py` |
| 2026-10-01 | [#237](https://github.com/verl-project/uni-agent/pull/237) [framework, tasks] feat: retain runner scoring diagnostics in trajectories (#237) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-09-28 | [#221](https://github.com/verl-project/uni-agent/pull/221) [gateway, framework, docs] feat: expose trajectory observability (#221) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-09-17 | [#193](https://github.com/verl-project/uni-agent/pull/193) [agents, framework, gateway, docs, examples] refactor: align white-box sampling configuration (#193) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-09-14 | [#190](https://github.com/verl-project/uni-agent/pull/190) [framework] fix: mark prompt groups running before rollout (#190) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-09-11 | [#144](https://github.com/verl-project/uni-agent/pull/144) [BREAKING][framework, docs] feat: pass task results to trajectory postprocessors (#144) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-09-11 | [#164](https://github.com/verl-project/uni-agent/pull/164) [gateway] feat: integrate Continuous Token encoding (#164) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-09-11 | [#141](https://github.com/verl-project/uni-agent/pull/141) [framework, gateway] feat: add agent-aware router (#141) | 主卡：[testing #141](../testing/README.zh.md#pr-141) | `uni_agent/framework/framework.py`, `uni_agent/framework/task_runner.py` |
| 2026-09-04 | [#109](https://github.com/verl-project/uni-agent/pull/109) [BREAKING][framework, gateway, tasks] refactor: replace mixed reward info with typed runner results (#109) | 仅路径命中 | `tests/uni_agent/framework/test_task_runner.py`, `uni_agent/framework/base.py`, `uni_agent/framework/framework.py`, `uni_agent/framework/task_runner.py`, `uni_agent/tasks/base.py` |
| 2026-09-01 | [#159](https://github.com/verl-project/uni-agent/pull/159) [ci] refactor: add cpu and level label (#159) | 仅路径命中 | `tests/uni_agent/framework/test_task_runner.py` |
| 2026-08-26 | [#153](https://github.com/verl-project/uni-agent/pull/153) [framework] chore: clarify Gateway framework and runner names (#153) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-08-25 | [#145](https://github.com/verl-project/uni-agent/pull/145) [framework] fix: clean up cancelled runner sessions (#145) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-08-25 | [#143](https://github.com/verl-project/uni-agent/pull/143) [framework] feat: add trajectory postprocessor hook (#143) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-08-25 | [#124](https://github.com/verl-project/uni-agent/pull/124) [tools, agents] feat: Instrument Uni-Agent with RL-Insight Agent Loop Observability (#124) | 仅路径命中 | `uni_agent/framework/framework.py`, `uni_agent/framework/task_runner.py` |
| 2026-08-23 | [#128](https://github.com/verl-project/uni-agent/pull/128) [examples] feat: blackbox mini-swe-agent training recipe (#128) | 主卡：[architecture #128](../architecture/README.zh.md#pr-128); 被旁引：[sandbox #235](../sandbox/README.zh.md#pr-235) | `tests/uni_agent/framework/test_task_runner.py`, `uni_agent/framework/framework.py`, `uni_agent/framework/task_runner.py` |
| 2026-08-22 | [#134](https://github.com/verl-project/uni-agent/pull/134) [BREAKING][framework, tasks, examples, docs] feat: render task prompts from recipes (#134) | 仅路径命中 | `tests/uni_agent/framework/test_task_runner.py`, `uni_agent/framework/framework.py`, `uni_agent/framework/task_runner.py`, `uni_agent/tasks/base.py`, `uni_agent/tasks/config.py` |
| 2026-07-30 | [#103](https://github.com/verl-project/uni-agent/pull/103) [gateway, framework] fix: propagate gateway-reported weight versions to trajectories (#103) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-07-28 | [#96](https://github.com/verl-project/uni-agent/pull/96) [agents, framework, tasks] feat: add trainability-aware trajectory masking (#96) | 仅路径命中 | `tests/uni_agent/framework/test_task_runner.py`, `uni_agent/framework/framework.py`, `uni_agent/framework/task_runner.py`, `uni_agent/tasks/base.py` |
| 2026-07-24 | [#90](https://github.com/verl-project/uni-agent/pull/90) [examples, docs] feat: add end-to-end Agent RL training recipes (#90) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-07-24 | [#92](https://github.com/verl-project/uni-agent/pull/92) [core] fix: stop fabricating rollout log probabilities (#92) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-07-21 | [#85](https://github.com/verl-project/uni-agent/pull/85) [BREAKING][core] refactor: centralize distributed session logging (#85) | 仅路径命中 | `uni_agent/framework/framework.py`, `uni_agent/tasks/base.py` |
| 2026-07-20 | [#83](https://github.com/verl-project/uni-agent/pull/83) [BREAKING][core] refactor: unify agent runtime and training interfaces (#83) | 仅路径命中 | `uni_agent/framework/framework.py`, `uni_agent/framework/task_runner.py`, `uni_agent/tasks/base.py`, `uni_agent/tasks/config.py` |
| 2026-07-20 | [#81](https://github.com/verl-project/uni-agent/pull/81) [core] fix: wrap TQ write in try-except to prevent training hang on write failure (#81) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-07-17 | [#66](https://github.com/verl-project/uni-agent/pull/66) [train] feat: Multiple Linear Chains for Gateway Sessions (#66) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-07-16 | [#78](https://github.com/verl-project/uni-agent/pull/78) [examples] feat: add Claude Code blackbox training recipe (#78) | 仅路径命中 | `uni_agent/framework/framework.py` |
| 2026-06-18 | [#58](https://github.com/verl-project/uni-agent/pull/58) [train] feat: Add AgentFramework base class and OpenAI example implementation (#58) | 被旁引：[architecture #25](../architecture/README.zh.md#pr-25) | `uni_agent/framework/base.py`, `uni_agent/framework/framework.py` |

## 决策卡与变更摘录

<a name="pr-25"></a>

### [#25](https://github.com/verl-project/uni-agent/pull/25) [train] feat: add blackbox agent gateway

2026-06-10 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/862314f0e5dfd4a57f6eb54d5023b454afc78960) · 共变更 15 个文件

**引入了什么。** [#25](https://github.com/verl-project/uni-agent/pull/25)合入了 `uni_agent.gateway`：Agent 可以用兼容 OpenAI 的 HTTP 接口发起多轮请求，Gateway 替它关联会话和后端生成结果。虽然早期 diff 也含 framework 和例程，这个 PR [最后只合入 Gateway](https://github.com/verl-project/uni-agent/commit/862314f0e5dfd4a57f6eb54d5023b454afc78960)。

**为什么这样分。** wangtiance [解释目录归属](https://github.com/verl-project/uni-agent/pull/25#issuecomment-4483613954)：“我觉得这是黑盒调用训推通用的流程。” 如果放在 trainer 内，推理使用同一能力时就要依赖训练层。wuxibin89 [进一步要求](https://github.com/verl-project/uni-agent/pull/25#discussion_r3317972728)将 HTTP 收发和会话的编码、生成、解码拆开。[抽象接口拆分意见](https://github.com/verl-project/uni-agent/pull/25#discussion_r3309665286)及[作者移到 base.py 的回复](https://github.com/verl-project/uni-agent/pull/25#discussion_r3311590160)针对当时的草稿；后续[明确要求分 PR](https://github.com/verl-project/uni-agent/pull/25#issuecomment-4608537696)，不能据此把 framework 接口也记在 #25 名下。

**后来谁复用，谁扩展。** [#58](https://github.com/verl-project/uni-agent/pull/58)沿用既有 Gateway，另行引入面向训练的 `AgentFramework`；[#224](https://github.com/verl-project/uni-agent/pull/224)则增加 Responses API，复用已有的会话生成与轨迹链路。它们分别说明“谁消费 Gateway”和“新协议在哪里接入”，都不是 Gateway 的起源。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。沿 [`_GatewayActor._handle_openai_chat_completions`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/gateway.py#L246-L285) → [`GatewaySession.run_generation`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/session/session.py#L255-L285) 查协议请求如何变成会话生成，再看 [`AgentFramework` 抽象](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/framework/base.py#L12-L38)所属目录。不要把旧讨论里的多任务 runner YAML 当成现行注册协议；[teacher_client 的兼容建议](https://github.com/verl-project/uni-agent/pull/25#discussion_r3310576442)和[公共 API 文档要求](https://github.com/verl-project/uni-agent/pull/25#issuecomment-4608537696)也应按实际改动分别核对。

- test: [`tests/uni_agent/gateway/test_gateway_actor_on_cpu.py`](https://github.com/verl-project/uni-agent/blob/862314f0e5dfd4a57f6eb54d5023b454afc78960/tests/uni_agent/gateway/test_gateway_actor_on_cpu.py#L32) (+1198/−0); 历史 diff 节选

````diff
+async def test_gateway_actor_max_tokens_clamped_to_remaining_response_budget():
+    from uni_agent.gateway.config import GatewayActorConfig
+    from uni_agent.gateway.gateway import _GatewayActor
````

- implementation: [`uni_agent/gateway/gateway.py`](https://github.com/verl-project/uni-agent/blob/862314f0e5dfd4a57f6eb54d5023b454afc78960/uni_agent/gateway/gateway.py#L15) (+233/−0); 历史 diff 节选

````diff
+from uni_agent.gateway.codec import MessageCodec
+from uni_agent.gateway.config import GatewayActorConfig
+from uni_agent.gateway.protocol import ChatCompletionRequest, ChatCompletionResponse
````

- implementation: [`uni_agent/gateway/session.py`](https://github.com/verl-project/uni-agent/blob/862314f0e5dfd4a57f6eb54d5023b454afc78960/uni_agent/gateway/session.py#L13) (+439/−0); 历史 diff 节选

````diff
+from uni_agent.gateway.codec import MalformedRequestError, MessageCodec
+from uni_agent.gateway.types import SessionHandle, Trajectory
+class GatewaySession:
````

<a name="pr-128"></a>

### [#128](https://github.com/verl-project/uni-agent/pull/128) [examples] feat: blackbox mini-swe-agent training recipe

2026-08-23 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/3cbaecc4dc5175fbde61e6cb5d4336a75a7035e4) · 共变更 17 个文件

**引入了什么。** [#128（黑盒 mini-SWE 训练配方）](https://github.com/verl-project/uni-agent/pull/128)把这个配方接到统一的 `run_task`：有反向隧道时，runner 在启动 Agent 前准备好沙箱内可用的 `model.base_url`，Agent 只消费它。不是 #128 发明了隧道：[更早的 #105](https://github.com/verl-project/uni-agent/pull/105) 已经修过 Claude Code 的代理端口。这里追的是**谁负责改写地址**。

**为什么这样分。** Erpim [要求隧道逻辑与 Agent 解耦](https://github.com/verl-project/uni-agent/pull/128#discussion_r3802828949)。那是否把整段移进 sandbox？ShengDev 在 [review 原话](https://github.com/verl-project/uni-agent/pull/128#discussion_r3828242622)中说：“I think sandbox level should not concern about gateway_url. Maybe move them to where they are actually used”。作者[回复 “moved”](https://github.com/verl-project/uni-agent/pull/128#discussion_r3829323737)；[合入代码](https://github.com/verl-project/uni-agent/blob/3cbaecc4dc5175fbde61e6cb5d4336a75a7035e4/uni_agent/framework/task_runner.py#L19-L74)确认，会话 URL 改写最终落在 runner。这样既不用每个 Agent 重写一遍，也不用各个 sandbox 理解 `/sessions/…/v1` 的含义。

**后来谁复用，谁改了规则。** [#259（DeepSeek Harness）](https://github.com/verl-project/uni-agent/pull/259)是使用者：Agent 取准备好的地址启动 CLI，没有重新设计隧道。[#280（agent-dx）](https://github.com/verl-project/uni-agent/pull/280)则是扩展：把写死的 OpenYuanRong 判断改成 provider 声明能力。不能据 #128 断言“只有 OpenYuanRong 能转发”，也不能以 #259 代替最初解释分工的 review。

**今天怎么核对。** 2026-11-18 核对上游 `main@ee49233d`。先看 [`run_task` 的调用条件](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/framework/task_runner.py#L139-L146)，再看 [`_inject_gateway_tunnel` 与 `_rewrite_gateway_url`](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/framework/task_runner.py#L22-L74)：runner 检查能力，改 host/port、保留会话 path；[agent-dx 的 `tunnel_upstream`](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/agent_dx.py#L122-L142)可以按 SDK 需要生成 upstream。审新后端时应分别问“谁改会话地址”和“谁知道转发目标格式”；直连时另外核对 sandbox 到 Gateway 的可达性。

相关但独立的讨论：[Task 特有配置进 task_config](https://github.com/verl-project/uni-agent/pull/128#discussion_r3827803673)；[直连与隧道的网络条件](https://github.com/verl-project/uni-agent/pull/128#discussion_r3835491852)。

- example: [`examples/mini_swe_agent/run_train.sh`](https://github.com/verl-project/uni-agent/blob/3cbaecc4dc5175fbde61e6cb5d4336a75a7035e4/examples/mini_swe_agent/run_train.sh#L2) (+400/−0); 历史 diff 节选

````diff
+# Megatron + V1 async training for the blackbox mini-swe-agent recipe.
+TASK_CONFIG="${TASK_CONFIG:-examples/mini_swe_agent/task_config_mini_swe_agent.yaml}"
+echo "=== SWE-Agent Blackbox Megatron Async Training ==="
````

- test: [`tests/uni_agent/agents/test_mini_swe_agent_agent.py`](https://github.com/verl-project/uni-agent/blob/603aa6073d67c17ed45c749f814ba7a9975a675e/tests/uni_agent/agents/test_mini_swe_agent_agent.py#L3) (+113/−86); 历史 diff 节选

````diff
-mini-swe-agent owns its own loop and runs entirely *inside* the sandbox (like
-sandbox / mini-swe-agent install -- :class:`_FakeSandbox` is a tiny in-memory
+mini-swe-agent runs entirely *inside* the sandbox from a prebuilt tool image
````

- implementation: [`uni_agent/framework/task_runner.py`](https://github.com/verl-project/uni-agent/blob/3cbaecc4dc5175fbde61e6cb5d4336a75a7035e4/uni_agent/framework/task_runner.py#L8) (+69/−0); 历史 diff 节选

````diff
+from urllib.parse import urlparse
+from uni_agent.tasks.config import _deep_merge
````

## 尚未合入的候选

仅按标题匹配，不代表已合入。快照： 2026-12-01.

- [#365](https://github.com/verl-project/uni-agent/pull/365) [framework] feat: support multiple AgentFrameworkWorker actors via num_workers

- [#363](https://github.com/verl-project/uni-agent/pull/363) [training, sandbox] feat: add partial rollout with sandbox pause and resume

- [#345](https://github.com/verl-project/uni-agent/pull/345) [sandbox, framework] feat: add AgentEnv sandbox and traffic-split routing

- [#303](https://github.com/verl-project/uni-agent/pull/303) [agents, framework, tasks] feat: add ATRL compaction and segment rewards

- [#294](https://github.com/verl-project/uni-agent/pull/294) [BREAKING][framework, training, sandbox] fix: settle validation with stock verl

- [#250](https://github.com/verl-project/uni-agent/pull/250) [framework] feat: run agent framework across multiple Ray workers

- [#248](https://github.com/verl-project/uni-agent/pull/248) [framework, sandbox, tasks, tools] feat: report rollout stage durations

- [#244](https://github.com/verl-project/uni-agent/pull/244) [framework, gateway] feat: bind backend routes inside gateway sessions

- [#242](https://github.com/verl-project/uni-agent/pull/242) [framework, gateway] feat: expose model request and session admission metrics

- [#241](https://github.com/verl-project/uni-agent/pull/241) [framework, gateway] fix: settle cancelled session creation

- [#240](https://github.com/verl-project/uni-agent/pull/240) [framework] feat: add explicit session admission backpressure

- [#218](https://github.com/verl-project/uni-agent/pull/218) [gateway, framework] feat: annotate inferred trajectory split signals
