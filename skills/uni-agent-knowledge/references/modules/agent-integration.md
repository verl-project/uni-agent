# Agent 接入：保留解题器自身职责

基准 SHA：`be7acb0039dc4302ceb19c1c04cf3c085641d76a`。路径相对仓库；更新后请重新核对入口。
适用：新增 Agent、修改第三方 harness 启动，或排查输入/模型 endpoint/输出产物不一致。

## 职责与输入输出

`Agent.run(*, sandbox, messages, workdir=None)` 接收已启动的 Sandbox 与 OpenAI chat 形式消息。
模型 endpoint、模型名等由 `AgentConfig.model` 承载；Agent 应返回 `AgentResult`。
Task 决定如何使用产物和评分。Agent 基类文档明确：环境由 Task 在之后停止。

| 入口 | 用途 |
|---|---|
| `AgentConfig` / `ModelConfig` | Agent 参数及模型连接信息 |
| `AgentResult` | output、transcript、info、finished |
| `register_agent` / `build_agent` | 注册名到实现类及配置构造 |
| `Task.build_agent` | 任务内建立具体 Agent |
| `run_task` | 训练 runner 将实时 Gateway 地址传给任务配置 |

## 实际调用链

```text
run_task(session, raw_prompt, tools_kwargs)
  → TaskConfigResolver.resolve(runtime_model=...)
  → get_task → Task.run
      → build_sandbox + async with
      → build_agent → Agent.run
      → 任务专属 reward → TaskResult
```

`run_task` 先把 `raw_prompt` 写入序列化 Task 配置的副本，再用 `session.base_url` 解析运行时模型配置；仅当同时有 `proxy_port` 与实时地址时才注入隧道。Agent 消费最终 endpoint，不应再次改写。
具体 Task 可以有特殊路径，例如 SWE-bench oracle 模式跳过 Agent，直接应用 gold patch 再评分。

## 两种实现例子

- [react/agent.py](../../../../uni_agent/agents/react/agent.py)：`ReActAgent.run` 构造 Toolbox，循环里通过 `toolbox.call` 调用工具。
- [hermes/agent.py](../../../../uni_agent/agents/hermes/agent.py)：`HermesAgent.run` 写入 input.json，构建 runner 命令，经 `sandbox.exec_shell` 启动真实循环；非命令超时路径先读结果文件、拿不到有效结果再解析 stdout；`exit_code=-1` 则按超时结果处理。
- Hermes 的 run timeout、terminal timeout 和最终产物收集各有字段/分支；参考时保留各自语义，不能合并成一个“超时”。

## 关键代码入口

- [agents/base.py](../../../../uni_agent/agents/base.py)：`Agent.run` 与结果字段的定义。
- [agents/registry.py](../../../../uni_agent/agents/registry.py)：`AGENT_MODULES` 懒加载、`config_model` 与 `build_agent`。
- [tasks/base.py](../../../../uni_agent/tasks/base.py)：Task 与 Agent 配置/实例边界。
- [framework/task_runner.py](../../../../uni_agent/framework/task_runner.py)：`run_task` 及 runtime endpoint 注入。
- [swe_bench/task.py](../../../../uni_agent/tasks/swe_bench/task.py)：实际环境、Agent、reward 的组合方式。

## 容易混淆的边界

- Agent transcript 是解题器产物；训练 token 轨迹来自 Gateway，不能互相替代。
- built-in ReAct 使用 uni-agent Toolbox；第三方 harness 可以有自己的工具执行循环，不能假设也经过 Toolbox。
- 注册成功只证明名称可以解析；不证明 Sandbox 内解释器、runner、依赖已安装。
- `finished=None` 是未知状态；不要擅自转成成功或失败。

## 如何核验当前行为

1. 确认配置 name 对应的注册类、`config_model` 与实际 Sandbox provider。
2. 依次核对原始 messages、合并后的 model endpoint、Sandbox 内 runner 输入、结果解析。
3. 读 [test_task_runner.py](../../../../tests/uni_agent/framework/test_task_runner.py) 核对配置与注入边界。
4. 要验证一次实际接入，还需该 Agent 的最小执行与 Task 评分；仅导入/注册检查覆盖不了运行链路。
