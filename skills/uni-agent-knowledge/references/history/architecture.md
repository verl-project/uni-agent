# 架构历史：职责应该放在哪一层

路由子专题：[同址重启与 replay 游标](routing.md)。

适用：新增 Agent、Task、Gateway 或 sandbox 能力时，判断业务逻辑和基础设施逻辑的归属。

核对版本与日期见各卡末段。引用评审解释历史决定；静态查阅不代表已重新运行对应环境。

## #25：黑盒 Gateway 为什么放在 trainer 外？哪一层负责会话生成？

**引入了什么。** [#25](https://github.com/verl-project/uni-agent/pull/25)合入了 `uni_agent.gateway`：Agent 可以用兼容 OpenAI 的 HTTP 接口发起多轮请求，Gateway 替它关联会话和后端生成结果。虽然早期 diff 也含 framework 和例程，这个 PR [最后只合入 Gateway](https://github.com/verl-project/uni-agent/commit/862314f0e5dfd4a57f6eb54d5023b454afc78960)。

**为什么这样分。** wangtiance [解释目录归属](https://github.com/verl-project/uni-agent/pull/25#issuecomment-4483613954)：“我觉得这是黑盒调用训推通用的流程。” 如果放在 trainer 内，推理使用同一能力时就要依赖训练层。wuxibin89 [进一步要求](https://github.com/verl-project/uni-agent/pull/25#discussion_r3317972728)将 HTTP 收发和会话的编码、生成、解码拆开。[抽象接口拆分意见](https://github.com/verl-project/uni-agent/pull/25#discussion_r3309665286)及[作者移到 base.py 的回复](https://github.com/verl-project/uni-agent/pull/25#discussion_r3311590160)针对当时的草稿；后续[明确要求分 PR](https://github.com/verl-project/uni-agent/pull/25#issuecomment-4608537696)，不能据此把 framework 接口也记在 #25 名下。

**后来谁复用，谁扩展。** [#58](https://github.com/verl-project/uni-agent/pull/58)沿用既有 Gateway，另行引入面向训练的 `AgentFramework`；[#224](https://github.com/verl-project/uni-agent/pull/224)则增加 Responses API，复用已有的会话生成与轨迹链路。它们分别说明“谁消费 Gateway”和“新协议在哪里接入”，都不是 Gateway 的起源。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。沿 [`_GatewayActor._handle_openai_chat_completions`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/gateway.py#L246-L285) → [`GatewaySession.run_generation`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/gateway/session/session.py#L255-L285) 查协议请求如何变成会话生成，再看 [`AgentFramework` 抽象](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/framework/base.py#L12-L38)所属目录。不要把旧讨论里的多任务 runner YAML 当成现行注册协议；[teacher_client 的兼容建议](https://github.com/verl-project/uni-agent/pull/25#discussion_r3310576442)和[公共 API 文档要求](https://github.com/verl-project/uni-agent/pull/25#issuecomment-4608537696)也应按实际改动分别核对。

> EN: The merged change introduced the shared Gateway, not the training framework discussed in the initial draft. Follow the HTTP handler into session generation before assigning protocol logic to a trainer; #58 introduced the framework separately.

## #128：谁给沙箱里的 Agent 准备模型地址？

**引入了什么。** [#128（黑盒 mini-SWE 训练配方）](https://github.com/verl-project/uni-agent/pull/128)把这个配方接到统一的 `run_task`：有反向隧道时，runner 在启动 Agent 前准备好沙箱内可用的 `model.base_url`，Agent 只消费它。不是 #128 发明了隧道：[更早的 #105](https://github.com/verl-project/uni-agent/pull/105) 已经修过 Claude Code 的代理端口。这里追的是**谁负责改写地址**。

**为什么这样分。** Erpim [要求隧道逻辑与 Agent 解耦](https://github.com/verl-project/uni-agent/pull/128#discussion_r3802828949)。那是否把整段移进 sandbox？ShengDev 在 [review 原话](https://github.com/verl-project/uni-agent/pull/128#discussion_r3828242622)中说：“I think sandbox level should not concern about gateway_url. Maybe move them to where they are actually used”。作者[回复 “moved”](https://github.com/verl-project/uni-agent/pull/128#discussion_r3829323737)；[合入代码](https://github.com/verl-project/uni-agent/blob/3cbaecc4dc5175fbde61e6cb5d4336a75a7035e4/uni_agent/framework/task_runner.py#L19-L74)确认，会话 URL 改写最终落在 runner。这样既不用每个 Agent 重写一遍，也不用各个 sandbox 理解 `/sessions/…/v1` 的含义。

**后来谁复用，谁改了规则。** [#259（DeepSeek Harness）](https://github.com/verl-project/uni-agent/pull/259)是使用者：Agent 取准备好的地址启动 CLI，没有重新设计隧道。[#280（agent-dx）](https://github.com/verl-project/uni-agent/pull/280)则是扩展：把写死的 OpenYuanRong 判断改成 provider 声明能力。不能据 #128 断言“只有 OpenYuanRong 能转发”，也不能以 #259 代替最初解释分工的 review。

**今天怎么核对。** 2026-11-18 核对上游 `main@ee49233d`。先看 [`run_task` 的调用条件](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/framework/task_runner.py#L139-L146)，再看 [`_inject_gateway_tunnel` 与 `_rewrite_gateway_url`](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/framework/task_runner.py#L22-L74)：runner 检查能力，改 host/port、保留会话 path；[agent-dx 的 `tunnel_upstream`](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/agent_dx.py#L122-L142)可以按 SDK 需要生成 upstream。审新后端时应分别问“谁改会话地址”和“谁知道转发目标格式”；直连时另外核对 sandbox 到 Gateway 的可达性。

相关但独立的讨论：[Task 特有配置进 task_config](https://github.com/verl-project/uni-agent/pull/128#discussion_r3827803673)；[直连与隧道的网络条件](https://github.com/verl-project/uni-agent/pull/128#discussion_r3835491852)。

> EN: The runner prepares the session URL before starting the agent. The agent need not understand tunnels; the provider still knows how to format its upstream address. Check direct and forwarded paths separately. The later provider capability check was added by #280.
