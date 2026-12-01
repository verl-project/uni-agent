# Gateway 与轨迹：区分会话、链和训练输出

基准 SHA：`be7acb0039dc4302ceb19c1c04cf3c085641d76a`。路径相对仓库；更新后请重新核对入口。
适用：模型请求接入、session 生命周期、轨迹导出或 token/mask 不一致。

## 职责与入口

| 代码 | 关键符号及用途 |
|---|---|
| [manager.py](../../../../uni_agent/gateway/manager.py) | `GatewayManager`：分配 actor、记录 session 路由、释放计数 |
| [gateway.py](../../../../uni_agent/gateway/gateway.py) | `GatewayActor`：HTTP handler、会话创建/finalize/abort |
| [session.py](../../../../uni_agent/gateway/session/session.py) | `GatewaySession`、`SessionPhase`：链状态及轨迹物化 |
| [tree_session.py](../../../../uni_agent/gateway/session/tree_session.py) | `TreeGatewaySession`：配置选择的另一种会话实现 |
| [codec.py](../../../../uni_agent/gateway/session/codec.py) | `MessageCodec`：消息、模型模板与连续 token 合并 |
| [types.py](../../../../uni_agent/gateway/session/types.py) | `SessionHandle`、`Trajectory`、`AgentContext` |

## 正常链路

```text
Framework → GatewayManager.create_session
  → 最少活跃会话的 GatewayActor → SessionHandle.base_url
Agent HTTP 请求 → 协议 adapter → 会话与 codec → backend.generate
Framework → GatewayManager.finalize_session
  → actor.session.finalize → list[Trajectory] → 移除会话
  → Framework 选择轨迹/附加奖励 → TransferQueue
```

Manager 在 await 前预占会话计数，远端 create 失败会回滚；它选择的是 Gateway actor。
Actor 创建的地址包含 `/sessions/{session_id}/v1`；应使用本次返回的 handle。
Actor 根据 `use_tree_trajectory_manager` 选择会话实现，分析前先确认该配置。

## 轨迹字段怎样读

- `prompt_ids` 是初始 prompt；`response_ids` 同时包含生成 token 与后续上下文 token。
- `response_mask=1` 标记模型输出，0 标记插入的上下文；不能把 response_ids 全算成模型生成量。
- `response_logprobs` 若存在需与 response_ids 对齐；上下文位置为 0.0。
- `chain_id`、`extra_fields` 可携带物化信息；session、chain、最终训练输出数量并非一一对应。
- `finished`、`reward_score`、`reward_metrics` 由 Framework/评分路径补充，单看 Gateway 请求成功不能判断任务得分。

## 身份与生命周期边界

- [agent_context.py](../../../../uni_agent/gateway/adapters/agent_context.py) 的 `agent_context_from_headers` 解析 agent 身份。
- 外层 Gateway session 与 harness/子 Agent 身份应分别追踪；具体协议约束看 parser 与文档。
- 会话 phase 包含 ACTIVE、FINALIZED、ABORTED；abort 不应被当成正常 finalize。Actor 仅在 session.finalize 成功返回后移除会话。
- Actor abort 对不存在的 session 可直接返回；Manager 先查路由，两层幂等行为不能混称。
- [轨迹选择](../../../../uni_agent/framework/trajectory_selection.py)发生在 session finalize 后、评分和 TQ 写入前。除 `all`、`longest` 外，runner 还可在 `trajectory_selection.custom_select_function` 下指定 `path` 和 `name`。自定义函数即使只收到一条轨迹也会执行：返回空列表会使本次无输出；函数执行抛出普通异常时则保留全部候选。因此诊断条数不同应分别查看 finalize 的候选数、选择结果和最终写入数。
- Framework 的 runner/finalize/选择阶段若有异常继续向外传播，会尝试 abort；create、后处理及奖励阶段位于该 try 外。奖励报错可能发生在会话已 finalize 之后。

## 如何核验当前行为

1. 固定运行目录、样本 uid、session ID、实际配置，确认日志来自同一次运行。
2. 看 Framework 是否走到 finalize、选择了哪些轨迹，随后是否调用 TQ 写入。
3. 查 token 长度、mask、chain 信息；把请求数、session 数、链数、导出数分开记录。
4. 对照 [test_session_multiple_chains_on_cpu.py](../../../../tests/uni_agent/gateway/test_session_multiple_chains_on_cpu.py) 与 [test_gateway_manager_on_cpu.py](../../../../tests/uni_agent/gateway/test_gateway_manager_on_cpu.py)。
5. 协议能力清单见 [gateway-and-trajectories.md](../../../../docs/source/concepts/gateway-and-trajectories.md)，需要精确行为时再读对应 adapter。
