# 测试历史：测试经过了哪个实现、哪个提交？

## #141：路由逻辑什么时候可以只用 CPU 验证？

**引入了什么。** [#141](https://github.com/verl-project/uni-agent/pull/141) 合入 agent-aware router，也给路由引入了分层测试：用模拟 vLLM 服务检查事件如何影响路由状态，另留 GPU 端到端用例。这里记录的是这套 router 的验证选择，不是整个仓库测试分层的起源。

**为什么这样做。** 参与者 yyyyrrrrif 在[回复中转引评审要求](https://github.com/verl-project/uni-agent/pull/141#issuecomment-5534522272)：“optimize gpu ut without launching vLLM replica”，并确认改为模拟服务、转 CPU。这里的关注点是收到事件后算得对不对，不要求为此启动真实副本；[删除部分内部接口测试](https://github.com/verl-project/uni-agent/pull/141#issuecomment-5568244955)也不等于取消所有单元测试。另一条[配置拆分建议](https://github.com/verl-project/uni-agent/pull/141#discussion_r3909899946)带兼容性前提；[作者最终说明](https://github.com/verl-project/uni-agent/pull/141#issuecomment-5614620047)受 verl 注入方式限制，精简字段但没有按建议拆文件。

**后来谁复用。** [#216](https://github.com/verl-project/uni-agent/pull/216) 为另一种 vLLM 事件格式补支持，直接在 #141 引入的 CPU 测试文件增加 `test_wire_events_change_prefix_hit_rate`：构造事件、送进 parser，再检查前缀命中率。这是沿用验证方法并扩展覆盖，不是重新引入路由。

**今天怎么核对。** 2026-11-20，上游 `main@541ec633`。[CPU 用例的说明和标记](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py#L15-L43)写明注入 KV 事件；[具体断言](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agent_aware_router/collectors/test_route_data_provider_gpu_prefix_hit_rate.py#L123-L144)检查 store 返回的命中率。文件名中虽有 `gpu`，不是实卡证据；真实后端路径另看 [GPU / level1 端到端用例](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agent_aware_router/e2e/test_router_e2e.py#L26-L36)，该用例的 sandbox 仍是模拟的。[25.84 秒](https://github.com/verl-project/uni-agent/pull/141#issuecomment-5534552311)是当时参与者自报的 CPU 用时，不是今天的性能指标。

> EN: CPU tests can inject cache events to check routing state without starting a model replica. They cannot validate real inference or training. #216 extended this test path for another event format; an earlier configuration split proposed in review was not adopted as written.

## #274：看到 CI 变绿，怎么知道测的是哪一个 PR？

**提议了什么（关闭未合并）。** [#274](https://github.com/verl-project/uni-agent/pull/274) 尝试通过评论命令触发重测，没有把这项能力引入主线。这是一张未采纳提案的反例卡：判断某次重测前，要分清触发事件、被检出的提交、是否实际执行测试。

**讨论说了什么。** 自动审查 CodeRabbit [指出](https://github.com/verl-project/uni-agent/pull/274#discussion_r4333847688)：“Test the commented PR, not the default branch.” 它还区分了[测试 job 被跳过](https://github.com/verl-project/uni-agent/pull/274#discussion_r4333847694)、[普通 issue 评论触发](https://github.com/verl-project/uni-agent/pull/274#discussion_r4334011765)及[事件输入边界](https://github.com/verl-project/uni-agent/pull/274#discussion_r4333847700)。这些是针对提案版本的自动意见；作者的[评论命令](https://github.com/verl-project/uni-agent/pull/274#issuecomment-6310174628)既非人类 reviewer 背书，也不能证明测试跑在目标 SHA 上。没有依据把意见写成采纳或宣称本卡已复现。

**后来谁复用。** 未确认合入 PR 复用了 #274 的评论重测实现。[#284](https://github.com/verl-project/uni-agent/pull/284) 合入的是按文件变更筛选测试，[#293](https://github.com/verl-project/uni-agent/pull/293) 调整筛选逻辑；这是另一个决策，不是 #274 换了编号落地。

**今天怎么核对。** 2026-11-20，上游 `main@541ec633`。[CPU workflow 的触发和 run 条件](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/.github/workflows/ci-cpu.yml#L3-L24)是面向 main 的 `pull_request`，且要求 `changes.outputs.cpu` 为真；不是 #274 提出的评论流程。复核某次实际检查，应查运行记录里的事件、checkout SHA、`run` job 是否执行及 pytest 输出，再看 [`cpu-gate` 的判定](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/.github/workflows/ci-cpu.yml#L77-L87)。不能从一个绿色 gate 直接推断测试运行过。

> EN: Closed without merging. A successful gate is not proof that the intended PR revision ran tests. Inspect the event, checked-out revision and actual test job. Automated review of the proposal is not evidence that its behavior exists on main.
