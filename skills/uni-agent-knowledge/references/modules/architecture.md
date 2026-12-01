# 整体架构：先判断改动属于哪一层

基准 SHA：`be7acb0039dc4302ceb19c1c04cf3c085641d76a`。路径相对仓库；更新后请重新核对入口。
适用：初次阅读仓库，或准备接入 Agent、任务、工具、环境及训练流程。

## 职责地图

| 层 | 负责什么 | 首先查什么 |
|---|---|---|
| Task | 题目、环境使用、解题调用、结果评分 | `Task.run()`、具体任务实现 |
| Agent | 在已启动的环境内解题并返回产物 | `Agent.run()`、具体 Agent |
| Sandbox | 命令、文件及环境生命周期 | `Sandbox`、provider 实现 |
| Toolbox | 工具 schema、参数校验、实例分发 | `Toolbox.call()` |
| Gateway | 接收模型请求、维护会话、生成 token 轨迹 | `GatewayActor`、`GatewaySession` |
| Framework | 调度 runner、结束会话、处理奖励并写训练数据 | `GatewayAgentFramework` |
| Router | 选择模型服务副本 | `KVCAwareBalancer` |

## 训练侧调用链

```text
AgentFrameworkRolloutAdapter
  → build_gateway_manager / build_agent_framework
  → GatewayAgentFramework.generate_sequences
  → _run_prompt_rollouts（一个 UID）→ _run_session_rollout（该 UID 的一次独立会话）
  → _run_agent_episode 创建 Gateway session → 调用 AgentRunner
      → 默认 run_task → Task.run → Agent.run
          → 模型 HTTP 请求 → Gateway → 模型 backend
          → 工具调用 → Sandbox
  → finalize_session → trajectory 选择/处理/奖励 → 写入该会话的轨迹
  → 支持时写会话完成标记 → 所有会话结束后汇总 UID 状态
```

runner 是可配置的 callable；以上 `run_task` 是仓库提供的任务运行入口，不代表所有 runner 都必须调用 Task。
普通 Task/Agent 推理不必经过训练 Framework；不要把整张图当成任意脚本的实际执行路径。

## 关键代码入口

- [framework/entry.py](../../../../uni_agent/framework/entry.py)：`AgentFrameworkRolloutAdapter`、两个 build 工厂负责接线。
- [framework/base.py](../../../../uni_agent/framework/base.py)：`AgentRunner` 与 `AgentFramework` 契约。
- [framework/framework.py](../../../../uni_agent/framework/framework.py)：`_run_agent_episode` 产生轨迹；`_run_session_rollout` 按会话调用 `_write_session_trajectories_to_tq`；`_run_prompt_rollouts` 汇总同一 UID 的结果。
- [framework/task_runner.py](../../../../uni_agent/framework/task_runner.py)：`run_task` 合并任务配置并注入当前 endpoint。
- [tasks/base.py](../../../../uni_agent/tasks/base.py)：`TaskConfig`、`TaskResult`、`Task`。
- [agents/base.py](../../../../uni_agent/agents/base.py)：`AgentConfig`、`AgentResult`、`Agent`。

## 容易混淆的边界

- `AgentResult` 描述 Agent 产物；评分属于 Task/Framework，不能仅因 Agent 返回就判定任务正确。
- `finished` 是 True/False/None 三态；None 表示没有已知完成状态，不自动表示不可训练。
- `_run_agent_episode` 的 runner/finalize/选择阶段受 try 保护，捕获异常或取消后尝试 abort；create 在 try 前，奖励/后处理在其后，不是所有异常都会 abort。必须按异常位置判断有没有轨迹。
- `_run_session_rollout` 将空轨迹视为失败。仅当安装的 verl 提供 `tq_schema` 时才写每个 session 的标记；正常路径先写完该会话的所有轨迹，再标 `SESSION_FINISHED`。普通异常走 `SESSION_FAILURE`，取消不等同于普通失败。
- `_run_prompt_rollouts` 先写 UID 的 `running`。收齐结果后，只要至少一个 session 成功，UID 就是 `finished`；全部普通失败则是 `failure`。一个成功的 session 不保证兄弟会话已结束，UID 完成也不证明训练端消费了轨迹。
- Gateway actor 的负载分配不等于推理副本的 KV 感知路由；分别见 Gateway、Routing 页。

## 如何核验当前行为

1. 从运行配置找 `framework_class_fqn`、runner 的 `runner_fqn`，再确认实际类，而非只看默认值。
2. 沿 `_run_agent_episode` 查 finalize/abort，再按会话查看 `_run_session_rollout` 的写入与标记，最后在 `_run_prompt_rollouts` 核对同一 UID 的成功/失败计数。
3. 对照 [test_generate_sequences_on_cpu.py](../../../../tests/uni_agent/framework/test_generate_sequences_on_cpu.py) 中的 `test_generate_sequences_finishes_session_before_siblings_settle` 和 `test_generate_sequences_keeps_successful_sessions_when_one_session_fails`，分别核对会话完成顺序与部分成功的汇总行为。
4. 需要修改哪个层，继续读对应模块页；本页是导航，不替代入口代码和具体 provider 契约。
