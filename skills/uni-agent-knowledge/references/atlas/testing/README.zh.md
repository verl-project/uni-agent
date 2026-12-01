# testing: PR 历史

生成入口： `render_history.py`. [English](README.en.md) · [中文](README.zh.md) · [人工审查原文](../../history/testing.md)

第一父提交历史截至 [`be7acb00`](https://github.com/verl-project/uni-agent/tree/be7acb0039dc4302ceb19c1c04cf3c085641d76a). 选择了 6 个路径；40 次主线变更带 PR 编号；本专题有 2 张主卡。

## 近期合入、尚待提炼

只显示最近五个尚未写入卡片的匹配项。改过同一文件能证明有交集，不能证明设计理由。

- 2026-11-25 [#347](https://github.com/verl-project/uni-agent/pull/347) [router] feat: expose native vLLM cache metadata (#347) · [diff](https://github.com/verl-project/uni-agent/commit/13ea8e25e7aa8bc3e70d9683c0c2a6b3f3d31d50)

- 2026-11-24 [#311](https://github.com/verl-project/uni-agent/pull/311) [BREAKING][router] refactor: decouple collector application and store capabilities (#311) · [diff](https://github.com/verl-project/uni-agent/commit/795e40d85f98ecf5dfc25990009347821823eaae)

- 2026-11-20 [#310](https://github.com/verl-project/uni-agent/pull/310) [framework, gateway, examples] feat: support custom trajectory selection (#310) · [diff](https://github.com/verl-project/uni-agent/commit/aa33dab753beb2294dad727207dee59b19bf7eb2)

- 2026-11-19 [#264](https://github.com/verl-project/uni-agent/pull/264) [framework] feat: publish per-session status markers to TransferQueue (#264) · [diff](https://github.com/verl-project/uni-agent/commit/521efceb651d35a4ca67f4720020f474d4878a8f)

- 2026-11-12 [#304](https://github.com/verl-project/uni-agent/pull/304) [build] feat: add a reproducible uv workspace (#304) · [diff](https://github.com/verl-project/uni-agent/commit/1fb99945acbe14dd870161bd55c4f9718f472ee3)

## 实现与测试文件覆盖

| 固定版本路径 | 带编号的变更次数 |
| --- | ---: |
| [`.github/workflows/ci-cpu.yml`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/.github/workflows/ci-cpu.yml) | 5 |
| [`.github/workflows/ci-gpu.yml`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/.github/workflows/ci-gpu.yml) | 5 |
| [`tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py) | 4 |
| [`tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py) | 2 |
| [`tests/uni_agent/framework/test_generate_sequences_on_cpu.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/framework/test_generate_sequences_on_cpu.py) | 29 |
| [`tests/uni_agent/framework/test_trajectory_selection_on_cpu.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/framework/test_trajectory_selection_on_cpu.py) | 1 |

## 主线 PR 时间线

按主线从新到旧。旁引表示被人工卡引用；其余路径匹配仅供发现。

| 提交日期 | PR 和主题 | 覆盖 | 本专题变更路径 |
| --- | --- | --- | --- |
| 2026-11-25 | [#347](https://github.com/verl-project/uni-agent/pull/347) [router] feat: expose native vLLM cache metadata (#347) | 仅路径命中 | `.github/workflows/ci-cpu.yml` |
| 2026-11-24 | [#311](https://github.com/verl-project/uni-agent/pull/311) [BREAKING][router] refactor: decouple collector application and store capabilities (#311) | 仅路径命中 | `tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py` |
| 2026-11-20 | [#310](https://github.com/verl-project/uni-agent/pull/310) [framework, gateway, examples] feat: support custom trajectory selection (#310) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py`, `tests/uni_agent/framework/test_trajectory_selection_on_cpu.py` |
| 2026-11-19 | [#335](https://github.com/verl-project/uni-agent/pull/335) [router] test: wait for publisher shutdown before rebinding (#335) | 被旁引：[routing #302](../routing/README.zh.md#pr-302) | `tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py` |
| 2026-11-19 | [#264](https://github.com/verl-project/uni-agent/pull/264) [framework] feat: publish per-session status markers to TransferQueue (#264) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-11-16 | [#302](https://github.com/verl-project/uni-agent/pull/302) [router] fix: recover KV streams after disconnects and harden cleanup (#302) | 主卡：[routing #302](../routing/README.zh.md#pr-302) | `tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py`, `tests/uni_agent/agent_aware_router/collectors/test_zmq_transport.py` |
| 2026-11-12 | [#304](https://github.com/verl-project/uni-agent/pull/304) [build] feat: add a reproducible uv workspace (#304) | 仅路径命中 | `.github/workflows/ci-cpu.yml`, `.github/workflows/ci-gpu.yml` |
| 2026-11-04 | [#283](https://github.com/verl-project/uni-agent/pull/283) [framework, gateway, training, examples] feat: add multi-agent multi-policy training recipe (#283) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-10-31 | [#293](https://github.com/verl-project/uni-agent/pull/293) [ci] refactor: fix detect logic (#293) | 被旁引：[testing #274](../testing/README.zh.md#pr-274) | `.github/workflows/ci-cpu.yml`, `.github/workflows/ci-gpu.yml` |
| 2026-10-29 | [#284](https://github.com/verl-project/uni-agent/pull/284) [ci] refactor: add test cases filter (#284) | 被旁引：[testing #274](../testing/README.zh.md#pr-274) | `.github/workflows/ci-cpu.yml`, `.github/workflows/ci-gpu.yml` |
| 2026-10-25 | [#279](https://github.com/verl-project/uni-agent/pull/279) [ci] refactor: optimize codecov upload (#279) | 仅路径命中 | `.github/workflows/ci-gpu.yml` |
| 2026-10-22 | [#216](https://github.com/verl-project/uni-agent/pull/216) [router] fix: support mapping-formatted vLLM KV events (#216) | 被旁引：[testing #141](../testing/README.zh.md#pr-141) | `tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py` |
| 2026-10-14 | [#198](https://github.com/verl-project/uni-agent/pull/198) [ci] refactor: add gpu ci (#198) | 仅路径命中 | `.github/workflows/ci-cpu.yml`, `.github/workflows/ci-gpu.yml` |
| 2026-10-01 | [#237](https://github.com/verl-project/uni-agent/pull/237) [framework, tasks] feat: retain runner scoring diagnostics in trajectories (#237) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-09-28 | [#221](https://github.com/verl-project/uni-agent/pull/221) [gateway, framework, docs] feat: expose trajectory observability (#221) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-09-17 | [#204](https://github.com/verl-project/uni-agent/pull/204) [BREAKING][gateway, framework, docs] feat: coalesce all exact in-flight requests by default (#204) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-09-17 | [#193](https://github.com/verl-project/uni-agent/pull/193) [agents, framework, gateway, docs, examples] refactor: align white-box sampling configuration (#193) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-09-14 | [#190](https://github.com/verl-project/uni-agent/pull/190) [framework] fix: mark prompt groups running before rollout (#190) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-09-11 | [#144](https://github.com/verl-project/uni-agent/pull/144) [BREAKING][framework, docs] feat: pass task results to trajectory postprocessors (#144) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-09-11 | [#164](https://github.com/verl-project/uni-agent/pull/164) [gateway] feat: integrate Continuous Token encoding (#164) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-09-11 | [#141](https://github.com/verl-project/uni-agent/pull/141) [framework, gateway] feat: add agent-aware router (#141) | 主卡：[testing #141](../testing/README.zh.md#pr-141) | `tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py` |
| 2026-09-04 | [#109](https://github.com/verl-project/uni-agent/pull/109) [BREAKING][framework, gateway, tasks] refactor: replace mixed reward info with typed runner results (#109) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-09-01 | [#159](https://github.com/verl-project/uni-agent/pull/159) [ci] refactor: add cpu and level label (#159) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-08-26 | [#153](https://github.com/verl-project/uni-agent/pull/153) [framework] chore: clarify Gateway framework and runner names (#153) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-08-25 | [#145](https://github.com/verl-project/uni-agent/pull/145) [framework] fix: clean up cancelled runner sessions (#145) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-08-25 | [#143](https://github.com/verl-project/uni-agent/pull/143) [framework] feat: add trajectory postprocessor hook (#143) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-08-25 | [#124](https://github.com/verl-project/uni-agent/pull/124) [tools, agents] feat: Instrument Uni-Agent with RL-Insight Agent Loop Observability (#124) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-08-23 | [#128](https://github.com/verl-project/uni-agent/pull/128) [examples] feat: blackbox mini-swe-agent training recipe (#128) | 主卡：[architecture #128](../architecture/README.zh.md#pr-128); 被旁引：[sandbox #235](../sandbox/README.zh.md#pr-235) | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-08-21 | [#131](https://github.com/verl-project/uni-agent/pull/131) [gateway] feat: add tool parser cache opt-out (#131) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-08-19 | [#127](https://github.com/verl-project/uni-agent/pull/127) [gateway] perf: add tool parser cache (#127) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-07-30 | [#103](https://github.com/verl-project/uni-agent/pull/103) [gateway, framework] fix: propagate gateway-reported weight versions to trajectories (#103) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-07-29 | [#97](https://github.com/verl-project/uni-agent/pull/97) [core] fix: enforce total trajectory capacity instead of response length (#97) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-07-28 | [#96](https://github.com/verl-project/uni-agent/pull/96) [agents, framework, tasks] feat: add trainability-aware trajectory masking (#96) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-07-24 | [#90](https://github.com/verl-project/uni-agent/pull/90) [examples, docs] feat: add end-to-end Agent RL training recipes (#90) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-07-24 | [#92](https://github.com/verl-project/uni-agent/pull/92) [core] fix: stop fabricating rollout log probabilities (#92) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-07-23 | [#88](https://github.com/verl-project/uni-agent/pull/88) [core] feat: support rollback for rewritten last assistant messages (#88) | 被旁引：[gateway #333](../gateway/README.zh.md#pr-333) | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-07-21 | [#85](https://github.com/verl-project/uni-agent/pull/85) [BREAKING][core] refactor: centralize distributed session logging (#85) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-07-17 | [#66](https://github.com/verl-project/uni-agent/pull/66) [train] feat: Multiple Linear Chains for Gateway Sessions (#66) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-07-16 | [#78](https://github.com/verl-project/uni-agent/pull/78) [examples] feat: add Claude Code blackbox training recipe (#78) | 仅路径命中 | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |
| 2026-06-18 | [#58](https://github.com/verl-project/uni-agent/pull/58) [train] feat: Add AgentFramework base class and OpenAI example implementation (#58) | 被旁引：[architecture #25](../architecture/README.zh.md#pr-25) | `tests/uni_agent/framework/test_generate_sequences_on_cpu.py` |

## 决策卡与变更摘录

<a name="pr-141"></a>

### [#141](https://github.com/verl-project/uni-agent/pull/141) [framework, gateway] feat: add agent-aware router

2026-09-11 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/9f7b02413f883257a1f8cc84dd783beb9ad27985) · 共变更 114 个文件

**引入了什么。** [#141](https://github.com/verl-project/uni-agent/pull/141) 合入 agent-aware router，也给路由引入了分层测试：用模拟 vLLM 服务检查事件如何影响路由状态，另留 GPU 端到端用例。这里记录的是这套 router 的验证选择，不是整个仓库测试分层的起源。

**为什么这样做。** 参与者 yyyyrrrrif 在[回复中转引评审要求](https://github.com/verl-project/uni-agent/pull/141#issuecomment-5534522272)：“optimize gpu ut without launching vLLM replica”，并确认改为模拟服务、转 CPU。这里的关注点是收到事件后算得对不对，不要求为此启动真实副本；[删除部分内部接口测试](https://github.com/verl-project/uni-agent/pull/141#issuecomment-5568244955)也不等于取消所有单元测试。另一条[配置拆分建议](https://github.com/verl-project/uni-agent/pull/141#discussion_r3909899946)带兼容性前提；[作者最终说明](https://github.com/verl-project/uni-agent/pull/141#issuecomment-5614620047)受 verl 注入方式限制，精简字段但没有按建议拆文件。

**后来谁复用。** [#216](https://github.com/verl-project/uni-agent/pull/216) 为另一种 vLLM 事件格式补支持，直接在 #141 引入的 CPU 测试文件增加 `test_wire_events_change_prefix_hit_rate`：构造事件、送进 parser，再检查前缀命中率。这是沿用验证方法并扩展覆盖，不是重新引入路由。

**今天怎么核对。** 2026-11-20，上游 `main@541ec633`。[CPU 用例的说明和标记](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py#L15-L43)写明注入 KV 事件；[具体断言](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py#L123-L144)检查 store 返回的命中率。文件名中虽有 `gpu`，不是实卡证据；真实后端路径另看 [GPU / level1 端到端用例](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agent_aware_router/e2e/test_router_e2e.py#L26-L36)，该用例的 sandbox 仍是模拟的。[25.84 秒](https://github.com/verl-project/uni-agent/pull/141#issuecomment-5534552311)是当时参与者自报的 CPU 用时，不是今天的性能指标。

- example: [`examples/agent_aware_router/run_infer.py`](https://github.com/verl-project/uni-agent/blob/9f7b02413f883257a1f8cc84dd783beb9ad27985/examples/agent_aware_router/run_infer.py#L1) (+589/−0); 历史 diff 节选

````diff
+"""Parallel agent inference over a verl-launched engine with the KV-cache-aware router.
+``uni_agent/agent_aware_router/configs/agent_aware_router.yaml``. Runtime knob overrides
+            "Parallel agent inference over a verl-launched engine with the KV-cache-aware router (framework + TQ path)."
````

- test: [`tests/uni_agent/agent_aware_router/e2e/test_router_e2e.py`](https://github.com/verl-project/uni-agent/blob/9f7b02413f883257a1f8cc84dd783beb9ad27985/tests/uni_agent/agent_aware_router/e2e/test_router_e2e.py#L38) (+125/−0); 历史 diff 节选

````diff
+_RUN_INFER = os.path.join(_PROJECT_ROOT, "examples", "agent_aware_router", "run_infer.sh")
+_SIMULATED_RUNNER_FQN = "tests.uni_agent.agent_aware_router.e2e.utils.simulated_sandbox.simulated_runner"
+_TASK_CONFIG = os.path.join(_PROJECT_ROOT, "examples", "agent_aware_router", "task_config_mini_swe_agent.yaml")
````

- implementation: [`uni_agent/agent_aware_router/insight/verl_agentic_rollout.json`](https://github.com/verl-project/uni-agent/blob/9f7b02413f883257a1f8cc84dd783beb9ad27985/uni_agent/agent_aware_router/insight/verl_agentic_rollout.json#L5) (+3265/−0); 历史 diff 节选

````diff
+    "name": "verl_agentic_rollout_v1",
+    "uid": "verl_agentic_rollout_v1",
+      "agentic-rollout",
````

<a name="pr-274"></a>

### [#274](https://github.com/verl-project/uni-agent/pull/274) [ci] refactor: test retest

2026-10-21 · **closed-unmerged** · [变更](https://github.com/verl-project/uni-agent/pull/274/files) · 共变更 3 个文件

**提议了什么（关闭未合并）。** [#274](https://github.com/verl-project/uni-agent/pull/274) 尝试通过评论命令触发重测，没有把这项能力引入主线。这是一张未采纳提案的反例卡：判断某次重测前，要分清触发事件、被检出的提交、是否实际执行测试。

**讨论说了什么。** 自动审查 CodeRabbit [指出](https://github.com/verl-project/uni-agent/pull/274#discussion_r4333847688)：“Test the commented PR, not the default branch.” 它还区分了[测试 job 被跳过](https://github.com/verl-project/uni-agent/pull/274#discussion_r4333847694)、[普通 issue 评论触发](https://github.com/verl-project/uni-agent/pull/274#discussion_r4334011765)及[事件输入边界](https://github.com/verl-project/uni-agent/pull/274#discussion_r4333847700)。这些是针对提案版本的自动意见；作者的[评论命令](https://github.com/verl-project/uni-agent/pull/274#issuecomment-6310174628)既非人类 reviewer 背书，也不能证明测试跑在目标 SHA 上。没有依据把意见写成采纳或宣称本卡已复现。

**后来谁复用。** 未确认合入 PR 复用了 #274 的评论重测实现。[#284](https://github.com/verl-project/uni-agent/pull/284) 合入的是按文件变更筛选测试，[#293](https://github.com/verl-project/uni-agent/pull/293) 调整筛选逻辑；这是另一个决策，不是 #274 换了编号落地。

**今天怎么核对。** 2026-11-20，上游 `main@541ec633`。[CPU workflow 的触发和 run 条件](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/.github/workflows/ci-cpu.yml#L3-L24)是面向 main 的 `pull_request`，且要求 `changes.outputs.cpu` 为真；不是 #274 提出的评论流程。复核某次实际检查，应查运行记录里的事件、checkout SHA、`run` job 是否执行及 pytest 输出，再看 [`cpu-gate` 的判定](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/.github/workflows/ci-cpu.yml#L77-L87)。不能从一个绿色 gate 直接推断测试运行过。

- workflow: [`.github/workflows/ci-cpu.yml`](https://github.com/verl-project/uni-agent/blob/f502c237b96b4113fcb012d0dd0a9416ce0fff99/.github/workflows/ci-cpu.yml#L4) (+24/−0); 历史 diff 节选

````diff
+  issue_comment:
+    types: created
````

- workflow: [`.github/workflows/ci-gpu.yml`](https://github.com/verl-project/uni-agent/pull/274/files) (+1/−1); 历史 diff 节选

````diff
-    branches: [ "main" ]
+    branches: [ "develop" ]
````

- workflow: [`.github/workflows/ci-npu.yml`](https://github.com/verl-project/uni-agent/pull/274/files) (+1/−1); 历史 diff 节选

````diff
-    branches: [ "main" ]
+    branches: [ "develop" ]
````

## 尚未合入的候选

仅按标题匹配，不代表已合入。快照： 2026-12-01.

- [#354](https://github.com/verl-project/uni-agent/pull/354) [ci] perf: drop unused pip cache and in-cluster nginx pypi mirror from NPU workflow

- [#328](https://github.com/verl-project/uni-agent/pull/328) [router, ci] feat: add Ascend e2e coverage for agent-aware routing

- [#306](https://github.com/verl-project/uni-agent/pull/306) [ci] refactor: add card number detector for npu

- [#278](https://github.com/verl-project/uni-agent/pull/278) [examples] test: isolate prompt-length CLI parsing

- [#247](https://github.com/verl-project/uni-agent/pull/247) [tasks] fix: expose Sphinx pytest results to the official scorer

- [#246](https://github.com/verl-project/uni-agent/pull/246) [tasks] fix: restore official tests before SWE evaluation

- [#160](https://github.com/verl-project/uni-agent/pull/160) [ci] refactor: add cpu and level label
