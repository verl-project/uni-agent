# PR 363 沙箱暂停恢复时序与方法调用分析

本文分析 [PR 363](https://github.com/verl-project/uni-agent/pull/363) 的沙箱暂停恢复实现，源码基准固定为：[6db3c6a](https://github.com/ChibiQuest/uni-agent/commit/6db3c6a891c64ca44f9f462f528417ddcbf6df67)。图中的方法均以该提交源码为准。

这个版本中，VERL 原生流程保存生成进度；新增代码协调请求放行、虚拟机暂停恢复、原进程命令重连和 HTTP 回调重试。学习时先看图三至图六，再回头看初始化和登记。

以下以 `sandbox_pause.enabled=true` 且通过专用入口能力检查的运行路径为前提；关闭功能时不会创建这套生命周期控制对象。

## 一 先分清各条线在哪里运行

| 图中角色 | 实际对象或方法 | 所在位置 |
|---|---|---|
| Trainer | SandboxPauseTrainer | 训练控制侧 |
| Adapter | AgentFrameworkRolloutAdapter | driver 侧；将同步控制转成 Ray RPC |
| Gateway | _GatewayActor | 沙箱外的 Ray actor；HTTP 请求和私有控制 RPC 都由它承接 |
| Lifecycle | SandboxLifecycle | Gateway 内的请求状态和放行闸门 |
| Coordinator | SandboxPauseCoordinator | Gateway 内的沙箱操作协调器 |
| Replay | RequestReplay | Gateway 内保存 HTTP 任务和完整响应 |
| Client | SandboxRolloutClient | Gateway 使用的模型客户端，继承 VERL 原生生成循环 |
| 命令等待方 | E2BSandbox._exec_managed / wait_registered_command | 沙箱外的命令所有者，通过 SDK 观察 guest 里的原进程 |
| Relay | callback_relay.serve / Handler | 沙箱内部的 HTTP 中继 |
| Claude | Claude Code CLI | 沙箱内部的 Agent 主进程 |

多个角色可以是同一个 Gateway actor 内的不同 Python 对象，并非每条生命线都代表一个独立进程。

### 组件位置与容易混淆的名称

```text
沙箱内                              沙箱外
Claude → Relay ── HTTP 请求 ──→ Gateway
                                  ├─ RequestReplay：复用 HTTP 任务与响应
                                  ├─ SandboxRolloutClient：调用原生推理流程
                                  │     └─ SandboxLifecycle：请求状态与放行闸门
                                  └─ SandboxPauseCoordinator：操作沙箱与协调重连
```

这张图表示组件位置和主要使用关系；准确的方法调用顺序见图三。Relay 是沙箱内部的 HTTP 服务；RequestReplay 是 Gateway 内的 Python 对象，没有单独的网络服务。恢复时可能断开的是 Relay 到 Gateway 的外部 HTTP 连接。

`SandboxLifecycle` 决定请求何时能继续：`pause()` 关闸，`admitted()` 等待准入，`resume()` 开闸，`cancel()` 通知终止。它不负责调用 SDK 暂停虚拟机。

`SandboxPauseCoordinator` 负责实际沙箱操作：`register()` 登记沙箱和原进程，`_pause_one()` 检查进程并协调断流后暂停，`_resume_one()` 恢复并核验原进程，`_reconnect()` 等待命令连接重新就绪。它通过 Lifecycle 的 `waiting()` 判断逻辑请求是否到达等待点，失败时调用 `cancel()`。

二者的关键连接在 `Gateway.lifecycle_control()`：暂停阶段先调用 `Lifecycle.pause()`，后续 drain 再调用 `Coordinator.begin_pause()`；恢复阶段先等待 `Coordinator.resume()` 完成，再调用 `Lifecycle.resume()`。逻辑暂停和 VM 实际暂停是两个不同的状态。

图中的“命令等待方”只是角色名称，对应沙箱外的 `E2BSandbox._exec_managed()` 和其中调用的 `wait_registered_command()`，并不存在一个叫 Owner 的方法。另外，`wait_registered_command()` 源码里的变量 `owner = session.lifecycle_owner` 指向 Gateway Ray actor 句柄，用于发送控制 RPC；不要把这个变量与图中的角色当成同一个对象。

读图约定：实线箭头表示调用或消息，虚线箭头表示结果或状态通知；图中省略的网络代理和协议转换不改变列出的控制顺序。`RPC(op)` 表示经 `Gateway.lifecycle_control(op)` 分发，不代表命令等待方直接持有 Coordinator 对象。

## 二 图一 初始化组件并首次放行

```mermaid
sequenceDiagram
    participant Run as SandboxPauseTaskRunner
    participant T as SandboxPauseTrainer
    participant A as RolloutAdapter
    participant G as GatewayActor
    participant L as SandboxLifecycle
    participant P as SandboxPauseCoordinator
    Run->>Run: run(config) 与 validate_sandbox_config
    Run->>T: init() 与 get_llm_client()
    Run->>A: create(config, llm_client)
    A->>A: build_gateway_manager()
    A->>G: GatewayManager 创建并启动 actor
    G->>L: __init__，global_paused=True
    G->>P: __init__(lifecycle)
    Note over G: 同时创建 RequestReplay 和 SandboxRolloutClient
    A->>A: 创建 FrameworkWorker 并等待 ready
    Run->>A: resume(global_steps)
    A->>A: _control("resume", version)
    A->>G: lifecycle_control.remote("resume")
    G->>P: resume()，初始通常没有 lease
    G->>L: resume(version)
    L->>L: 发布 ready_version，global_paused=False
    Run->>T: fit(adapter)
```

方法关系：`SandboxPauseTaskRunner.run → Adapter.create → build_gateway_manager → GatewayManager.__init__ → _GatewayActor.__init__`。图中 Adapter 到 Gateway 的创建调用经 GatewayManager 完成。

首次 `resume` 很重要：Lifecycle 初始关闭闸门。初始化对象成功，并不等于请求已经允许推理。

源码入口：[main_ppo.py](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/main_ppo.py#L41)、[Adapter.create](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/framework/entry.py#L178)、[Gateway 初始化](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/gateway/gateway.py#L125)。

## 三 图二 创建会话并登记原 Agent 进程

```mermaid
sequenceDiagram
    participant F as GatewayAgentFramework
    participant G as GatewayManager 与 GatewayActor
    participant Task as run_task 与 ClaudeCodeAgent
    participant O as _exec_managed / wait_registered_command
    participant V as guest SDK 命令接口
    participant P as SandboxPauseCoordinator
    F->>F: _run_agent_episode() 生成 session_id
    F->>F: _run_agent_episode_impl()
    F->>F: _create_session(session_id)
    F->>G: GatewayManager.create_session(session_id)
    G->>G: GatewayActor.create_session → Lifecycle.create
    G-->>F: SessionHandle，填 lifecycle_owner
    Note over F,G: 启用时启动 _watch_lifecycle
    F->>Task: 执行 runner，进入 run_task
    Task->>Task: sandbox_session(session)
    Task->>Task: ClaudeCodeAgent.run → running_agent()
    Task->>O: sandbox.exec → E2BSandbox._exec
    O->>O: _exec_managed → managed_command
    O->>V: 启动 Relay，等待 ready，预热端口
    O->>V: process_census() 采集启动前基线
    O->>V: commands.run()，启动一次 Claude 主命令
    V-->>O: handle.pid
    O->>O: wait_registered_command()
    O->>G: RPC(sandbox_register)，携带 PID 和 baseline
    G->>P: register(session_id, sandbox_id, agent_pid, baseline)
    P->>V: _connect 与 process_census
    P->>P: 保存原 agent_key 与 SandboxLease
    P-->>O: 经 Gateway 返回登记状态
    O->>G: RPC(sandbox_wait)，等待 sequence 变化
    O->>V: handle.wait()，同时等待命令结束
```

这里有两个上下文标记：`sandbox_session` 指明当前任务属于哪个会话；`running_agent` 指明当前执行的是 Claude 主命令。`E2BSandbox._exec` 只有在这些标记及内部 owner 句柄存在时才进入受管路径。

`managed_command` 的 `yield` 返回改写后的命令、环境、基线和目录；它本身不启动 Claude。Claude 主命令在 `_exec_managed` 中启动，随后登记原 PID。

主命令一启动就可能发出 HTTP 请求；此图单独展示登记控制线，不表示首个 HTTP 请求一定晚于登记完成。没有成功登记的沙箱不会被协调器当作可暂停 lease。

源码入口：[run_task](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/framework/task_runner.py#L100)、[E2BSandbox._exec_managed](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox/e2b.py#L236)、[wait_registered_command](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/sandbox_pause.py#L72)。

## 四 图三 一次模型请求经过哪些方法

```mermaid
sequenceDiagram
    participant C as Claude
    participant R as Relay.Handler
    participant G as GatewayActor
    participant Q as RequestReplay
    participant S as GatewaySession
    participant N as SandboxRolloutClient
    participant L as SandboxLifecycle
    C->>R: POST 模型请求
    R->>R: do_POST() 创建请求 ID A
    R->>G: HTTP POST，携带 X-Uniagent-Request-Id=A
    G->>G: _anthropic_messages → _handle_replay_request
    G->>Q: run(session_id, A, payload, handler)
    Q->>Q: 首次 A，create_task(materialize)
    Q->>G: materialize → handler → _handle_anthropic_messages
    G->>G: anthropic_to_internal()
    G->>S: run_generation(internal, backend)
    S->>N: generate(request_id=session_id)
    N->>L: begin_request(session_id)
    N->>N: super().generate() 原生循环
    N->>L: _acquire_server 内 admitted(session_id)
    L-->>N: 允许时返回，否则等待
    Note over N: 原生流程申请服务器并生成，可能经过多次 partial 续生成
    N->>L: 最终结果交付前 admitted(session_id)
    L-->>N: 允许交付
    N-->>S: TokenOutput
    S-->>G: GenerationOutcome
    G-->>Q: HTTP Response 或 StreamingResponse
    Q->>Q: 收集完整 body，保存 status、headers、body
    Q-->>R: 返回完整 HTTP 响应
    R-->>C: do_POST 转回完整响应
```

这条调用链的完整方法名是：

```text
Relay.serve.Handler.do_POST
  → Gateway._register_routes 中的 _anthropic_messages
  → Gateway._handle_replay_request
  → RequestReplay.run
  → RequestReplay.run.materialize
  → Gateway._handle_replay_request.generate
  → Gateway._handle_anthropic_messages
  → GatewaySession.run_generation
  → SandboxRolloutClient.generate
  → VERL 父类 generate
```

两种 ID 要分开：HTTP 请求编号 A 用于重放；模型 backend 的 `request_id` 在这里传入的是 session_id，用于 rollout 生命周期。它们不是同一个字段。

两个等待位置也要分开：`_acquire_server` 中的 admitted 控制能否继续推理；`generate` 最后的 admitted 控制能否把完整结果交给 Agent。模型已经算完，也可能仍停在第二个等待位置。

原生 VERL 的内部 token 合并没有在本 PR 中重写。图中父类循环按该包装类与原生流程的调用约定展示；其交互行为由 `test_native_client.py` 验证。

源码入口：[Gateway 请求包装](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/gateway/gateway.py#L267)、[GatewaySession.run_generation](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/gateway/session/session.py#L262)、[原生客户端包装](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/native_client.py#L24)。

## 五 图四 推理切训练并暂停沙箱

```mermaid
sequenceDiagram
    participant T as SandboxPauseTrainer
    participant A as RolloutAdapter
    participant G as GatewayActor
    participant L as SandboxLifecycle
    participant P as SandboxPauseCoordinator
    participant O as wait_registered_command
    participant V as 沙箱 SDK 与 VM
    T->>A: on_sample_end → pause()
    A->>G: _control → lifecycle_control("pause")
    G->>L: pause()，关闭闸门并设置超时
    G-->>T: 返回暂停请求状态
    T->>T: checkpoint_manager.abort_replicas(reject_request=True)
    Note over L: 原生流程处理 partial 后，模型请求到达 waiting=True
    T->>A: wait_paused()
    A->>G: _control → lifecycle_control("drain")
    G->>L: wait_drained()
    L-->>G: 全部已跟踪模型请求到达等待点
    G->>P: begin_pause → pause_idle → _pause_one
    P->>L: waiting(rollout_id)
    P->>V: process_census，检查原 Agent 与额外进程
    alt 存在不符合规则的额外进程
        P-->>G: 本次先不暂停，后续 watcher 重试
    else 满足当前暂停判据
        P->>P: _state(PAUSING)，sequence 递增
        P-->>O: wait_change 返回 PAUSING
        O->>V: handle.disconnect()，断开 SDK 事件流
        O->>O: cancel 并等待旧 handle.wait task 结束
        O->>G: RPC(sandbox_stream_quiet, sequence)
        G->>P: acknowledge()，设置 stream_quiet
        P->>V: pause(mode=full)
        P->>V: get_info() 确认 paused
        P->>P: _state(PAUSED)
    end
    P->>P: begin_pause 启动 _watch
    G-->>T: drain 控制完成
    T->>T: checkpoint_manager.sleep_replicas()
```

`pause()` 只是关闸；真正执行 VM 暂停的是 `_pause_one()`。`wait_drained()` 等的是模型请求到等待点；`begin_pause()` 检查当前可暂停的沙箱并启动 watcher。因此不能把 `wait_paused()` 返回解释为所有沙箱都已 PAUSED。

图中省略了 `_acquire_server` 的竞争复查：如果申请推理服务器时闸门关闭，客户端取得占位后会释放它并重新等待，避免继续提交生成。

为什么释放服务器还不够：`_release_server()` 仅清 active，保留 waiting=False；原生 token 合并可能发生在它之后。只有下一次申请服务器或最终结果交付时，才设置 waiting=True。

源码入口：[Trainer.on_sample_end](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/trainer.py#L12)、[Lifecycle.wait_drained](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/lifecycle.py#L178)、[Coordinator._pause_one](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/sandbox_pause.py#L260)。

## 六 图五 恢复原进程并重新放行

```mermaid
sequenceDiagram
    participant T as SandboxPauseTrainer
    participant G as GatewayActor
    participant P as SandboxPauseCoordinator
    participant V as 沙箱 SDK 与 VM
    participant O as wait_registered_command
    participant R as Relay.watch_restore
    participant L as SandboxLifecycle
    T->>T: on_step_end → super().on_step_end()
    Note over T: 父类完成对应阶段逻辑后才发布可用版本
    T->>G: Adapter.resume → _control → lifecycle_control("resume", version)
    G->>P: resume(session_id)
    P->>P: 全局恢复先停止 watcher 并等待在途检查
    P->>P: _resume_one → _state(RESUMING)
    P->>V: connect(on_resume=restore, timeout=runtime_timeout)
    P->>V: process_census，核对原 agent_key
    P->>V: files.write(resume 信号, sequence)
    V-->>R: 恢复信号文件发生变化
    R->>R: 关闭旧外部连接，do_POST 随后重试
    P->>P: _reconnect → _state(RECONNECTING)
    P-->>O: wait_change 返回 RECONNECTING
    O->>V: commands.connect(原 PID, timeout=0)
    O->>O: 建立新的 handle.wait task
    O->>G: RPC(sandbox_stream_ready, sequence)
    G->>P: acknowledge_ready()，设置 stream_ready
    P->>P: _state(RUNNING)
    P-->>G: 相应沙箱恢复完成
    G->>L: resume(version)
    L->>L: 发布版本、打开闸门、通知 admitted 等待者
```

这张图的关键顺序是：`Coordinator.resume()` 完成后，才调用 `Lifecycle.resume()`。恢复失败或命令所有者迟迟不确认，正常成功路径就不能走到最终放行。

`commands.connect(pid)` 是观察原进程，不是重新执行启动命令。`PID:starttime` 核对用于识别原进程，文件、内存等内容的保存依赖 provider 的 full-memory restore 能力，不能只凭 PID 核对宣称所有内容逐项恢复。

Relay watcher、命令等待方重连和 Gateway 的其他协程是并行执行的。图画的是必要先后约束；并不保证 Relay 的新 HTTP 请求一定先于或晚于打开闸门到达。

源码入口：[Coordinator._resume_one](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/sandbox_pause.py#L338)、[Gateway.lifecycle_control](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/gateway/gateway.py#L514)、[Relay.watch_restore](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/callback_relay.py#L115)。

## 七 图六 断线重试怎样接回原任务和原响应

这是重放机制的两条可能路径，按代码逻辑推演；不表示每次恢复都必然发生全部步骤。

```mermaid
sequenceDiagram
    participant C as Claude
    participant R as Relay.do_POST
    participant G as Gateway._handle_replay_request
    participant Q as RequestReplay
    participant H as 原 handler 与模型任务
    C->>R: 发出一次逻辑请求
    R->>R: 创建 ID=A，保存 body
    R->>G: 第一次 HTTP POST(A, body)
    G->>Q: run(S, A, body, handler)
    Q->>Q: 保存 entries[A]=(digest, task)
    Q->>H: task=materialize()，只创建一次
    Note over R,G: 外部连接超时或恢复后被关闭
    R->>G: 新连接重发 POST(A, 相同 body)
    G->>Q: 再次 run(S, A, body, handler)
    Q->>Q: 命中 entries[A]，核对 digest
    alt task 尚未完成
        Q->>H: 等待原 task，不再创建 handler
        H-->>Q: 原任务最终生成并序列化完成
    else task 已完成且记录仍保留
        Q->>Q: 直接取原 status、headers、body
    end
    Q-->>R: 构建并返回保存的 Response
    R-->>C: 返回完整响应
```

`RequestReplay.run` 记录的不是一个“重新生成的函数配方”，而是已经启动的同一个 task。第一次创建，后续同 ID 的调用复用它。

`materialize()` 负责调用 handler 并收集完整响应；包括 SSE 也会先读完。外层 HTTP 调用取消时，`asyncio.shield(task)` 防止原 task 顺带取消。新连接再来时仍可等待它。会话结束时则由 `discard()` 主动取消并清理。

原模型已经算完但还在 admitted 等待时，materialize task 仍未完成；闸门打开、会话提交并序列化之后，才得到可重放的完整 HTTP 响应。因此“模型计算完成”和“HTTP 响应缓存完成”不能当成同一时刻。

旧 Gateway 的 in-flight exact request coalescing 发生在 `GatewaySession.run_generation` 内，按请求指纹合并正在进行的生成，生成结束后移除对应记录。新增 RequestReplay 位于更外层，保存原 HTTP 任务和序列化结果，可覆盖“生成已经结束但响应没有送达”的重试窗口。

这套机制限定在当前 Gateway 的会话记录存活范围内：同 ID 不同 body 报 409；收到新 ID 时会清理已完成旧记录；Gateway 崩溃后不会从持久化存储恢复这些记录。

源码入口：[RequestReplay.run](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/request_replay.py#L15)、[Relay.do_POST](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/callback_relay.py#L45)、[原有在途合并记录释放](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/gateway/session/session.py#L842)。

## 八 图七 出错时如何结束任务

```mermaid
sequenceDiagram
    participant P as Coordinator 或生成流程
    participant L as SandboxLifecycle
    participant G as GatewayManager 与 GatewayActor
    participant W as Framework._watch_lifecycle
    participant F as Framework episode task
    participant O as wait_registered_command 与任务清理
    W->>G: wait_failure(S)，此前已在后台等待
    G->>L: wait_failure(S)
    P->>P: 扫描异常、暂停确认失败或恢复失败
    P->>L: cancel(S, reason)
    L->>L: terminal=CANCELLED，设置 stopped 与 changed
    Note over L: admitted 等待者醒来后检查终态并报错
    L-->>W: 经 Gateway 返回失败理由
    W->>F: cancel_rollout(S, reason) → task.cancel()
    F->>O: 进入 runner 与沙箱资源既有收尾逻辑
    O->>G: sandbox_unregister / abort_session 等相应收尾
    G->>G: discard Replay，unregister lease，finish lifecycle
```

这张图展示失败传播的主要关系，不承诺所有异步清理通知都有同一个固定先后顺序。取消可能与模型异常、命令异常等路径同时发生。

`pause_attempted` 在发 pause API 前设置。请求超时不代表服务端没有完成暂停；`unregister` 必要时先 restore 再移除 lease，且 `reconnect=False` 不等待正常运行时的命令重连握手。这样可以让收尾路径继续处理资源。

源码入口：[框架失败监听与取消](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/framework/framework.py#L863)、[Coordinator.unregister](https://github.com/ChibiQuest/uni-agent/blob/6db3c6a891c64ca44f9f462f528417ddcbf6df67/uni_agent/sandbox_pause/sandbox_pause.py#L393)。

## 九 方法之间的直接关系索引

以下把图中的折叠路径展开，箭头表示调用链；后台协程创建与事件通知用说明注明。

| 入口方法 | 下一层方法 | 交接的信息或等待条件 |
|---|---|---|
| TaskRunner.run | Adapter.create、Adapter.resume、Trainer.fit | 配置、模型客户端、初始策略版本 |
| Adapter.create | build_gateway_manager、AgentFrameworkWorker.remote、ready | driver 创建 Gateway，worker 持有框架 |
| Framework._run_agent_episode | _run_agent_episode_impl | 唯一 session_id，登记当前 task |
| _run_agent_episode_impl | Framework._create_session、runner | 会话句柄与任务；启用时创建失败 watcher |
| Framework._create_session | GatewayManager.create_session | 将会话参数交给 manager 创建与路由 |
| GatewayManager.create_session | GatewayActor.create_session | 选择 owner，返回时填 lifecycle_owner |
| GatewayActor.create_session | Lifecycle.create | 建立 rollout 控制记录 |
| run_task | sandbox_session、task_instance.run | 将当前会话放入 ContextVar |
| ClaudeCodeAgent.run | running_agent、sandbox.exec | 标记主 Agent 命令 |
| E2BSandbox._exec | _exec_managed | 满足上下文及 owner 条件时走受管分支 |
| _exec_managed | managed_command、commands.run、wait_registered_command | 先准备 Relay/基线，再启动主命令并观察原 PID |
| wait_registered_command | rpc → lifecycle_control | register、wait、quiet、ready、unregister |
| lifecycle_control(sandbox_register) | Coordinator.register | sandbox_id、agent_pid、baseline、运行时长 |
| Coordinator.register | _connect、process_census、SandboxLease | 保存原进程 key |
| Relay.Handler.do_POST | Gateway 的 HTTP 模型路由 | 固定 ID 与原 body；仅上游传输失败重试 |
| _anthropic_messages 路由 | _handle_replay_request | 协议 handler、session_id、payload、headers |
| _handle_replay_request | RequestReplay.run 或直接 generate 回调 | 启用且有重试 ID 才进入 Replay |
| RequestReplay.run | materialize → handler | 新 ID 启动一次；旧 ID 等已有 task |
| _handle_anthropic_messages | anthropic_to_internal、Session.run_generation | 协议请求转内部生成输入 |
| Session.run_generation | Client.generate | request_id=session_id，prompt 和采样参数 |
| Client.generate | Lifecycle.begin_request、super.generate、admitted、end_request | 生成状态归父类，最终返回需过闸门 |
| 父类生成循环 | Client._acquire_server、Client._release_server | 动态分派到子类钩子 |
| Client._acquire_server | Lifecycle.admitted、原 client._acquire_server、is_paused | 等准入并在取得服务器后复查竞争 |
| Client._release_server | 原 client._release_server、Lifecycle.touch | 只清 active，不提前宣称 waiting |
| Trainer.on_sample_end | Adapter.pause、abort_replicas、Adapter.wait_paused、sleep_replicas | 先关闭再中断，再等安全点 |
| Adapter.pause | _control → lifecycle_control(pause) → Lifecycle.pause | 关闭准入，不在这里直接暂停 VM |
| Adapter.wait_paused | _control → lifecycle_control(drain) | 排空逻辑请求，再开始沙箱协调 |
| lifecycle_control(drain) | Lifecycle.wait_drained、Coordinator.begin_pause | 全部已登记模型请求 waiting |
| Coordinator.begin_pause | pause_idle → _pause_one，创建 _watch task | 首次检查与之后每秒重试 |
| Coordinator._pause_one | Lifecycle.waiting、process_census、_state、SDK.pause/get_info | 安全判据、断流确认、服务端确认 |
| Coordinator._state | Condition.notify_all | 修改 state 并递增 sequence，通知 wait_change |
| wait_registered_command 的 PAUSING 分支 | handle.disconnect、rpc(sandbox_stream_quiet) | 确认命令观察流已断开 |
| lifecycle_control(sandbox_stream_quiet) | Coordinator.acknowledge | sequence 与 PAUSING 同时匹配才确认 |
| Trainer.on_step_end | super.on_step_end、Adapter.resume | 父类阶段结束后发布版本 |
| Adapter.resume | _control → lifecycle_control(resume) | 先验版本，再恢复沙箱，最后开闸 |
| Coordinator.resume | 等 watcher、逐 lease 加锁 → _resume_one | 不强行取消歧义在途 pause；保留单独暂停任务 |
| Coordinator._resume_one | SDK.connect restore、process_census、files.write、_reconnect | 原 key 核验与恢复信号 |
| Relay.watch_restore | 关闭旧 HTTPConnection | 唤醒 do_POST 的重试循环，不关闭 Claude loopback |
| Coordinator._reconnect | _state(RECONNECTING)、等待 stream_ready、_state(RUNNING) | 等命令所有者接回原 PID |
| wait_registered_command 的 RECONNECTING 分支 | commands.connect(pid)、rpc(sandbox_stream_ready) | 创建新的 handle.wait，确认原命令通道接回 |
| lifecycle_control(sandbox_stream_ready) | Coordinator.acknowledge_ready | sequence 与 RECONNECTING 同时匹配才确认 |
| Gateway.resume 的末尾 | Lifecycle.resume → changed.set | admitted 等待者醒来后重新判断能否通过 |
| Coordinator 或 Client 异常 | Lifecycle.cancel | 终止理由与 stopped/changed 通知 |
| Framework._watch_lifecycle | Manager.wait_failure、Framework.cancel_rollout | 失败理由转实际任务取消 |
| Gateway.finalize_session / abort_session | Replay.discard、Coordinator.unregister、Lifecycle.finish | 清任务、lease 与生命周期记录 |

## 十 评审时可以逐项确认的先后约束

1. `Lifecycle.pause` 先于 `abort_replicas`：先关闭准入，再让原生生成返回。
2. `waiting=True` 晚于对应原生 partial 处理：释放服务器本身不等于安全点。
3. `stream_quiet` 确认先于 `SDK.pause`：不能只取消 handle.wait 而留下 SDK 事件流。
4. `get_info.state == paused` 先于报告 PAUSED：调用返回不能替代服务端确认。
5. restore 后核验原 key，并完成命令重连，先于 `Lifecycle.resume`。
6. 同一次 Relay 上游重试必须保留相同 ID/body；Replay 复用已有 task。
7. 旧 sequence 的 quiet/ready 不得确认新一轮状态。

## 十一 支持范围

本功能默认关闭，启用时要求单 policy 和顺序轨迹；沙箱后端须支持 full pause、restore 与原 PID 命令重连。

该源码版本使用内嵌 `PROCESS_CENSUS`，其中包含 AgentENV 的 envd/socat 识别规则。进程扫描结果用于判断是否满足当前暂停判据，不构成对所有线程、任意文件写入或网络活动均已结束的证明。额外进程一直存活时，协调器会保守地等待，即使该进程当前没有使用 CPU。

这些图分析控制与数据关系，不构成对整个根文件系统、任意并发工具、外部 TCP 原连接保持或 Gateway 崩溃恢复的证明。RequestReplay 的记录只保留在当前 Gateway 内存中。

## 十二 用测试核对图中的关系

| 图或约束 | 本提交中的测试入口 |
|---|---|
| 原生 partial 衔接与最终结果交付 | test_native_client.py：test_real_native_loop_retains_prefix_budget_logprobs_and_versions、test_final_response_is_held_and_no_tool_can_start_while_paused |
| 等待原生合并完成 | test_native_client.py：test_drain_waits_for_native_merge_and_next_acquisition |
| 暂停与恢复握手 | test_sandbox_pause.py：test_original_command_is_reconnected_without_reexecution、test_restore_without_owner_reconnection_fails_before_gate_opens |
| 原进程身份 | test_sandbox_pause.py：test_reboot_or_pid_reuse_is_not_reported_as_successful_resume |
| 请求已完成和仍在运行时的重放 | test_request_replay.py：test_transport_retry_reuses_live_generation_and_exact_serialized_response |
| Relay 恢复信号触发重连 | test_callback_relay.py：test_transport_timeout_and_restore_reuse_one_generation_and_deliver_full_sse |
| Trainer 阶段顺序 | test_integration.py：test_native_sampler_and_weight_update_are_inherited_and_barriers_are_ordered |

上述测试入口可在固定提交的 [GitHub 测试目录](https://github.com/ChibiQuest/uni-agent/tree/6db3c6a891c64ca44f9f462f528417ddcbf6df67/tests/uni_agent/sandbox_pause) 可供评审逐项定位。
