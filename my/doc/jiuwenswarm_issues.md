# Jiuwenswarm 故障记录

OfficeBench 任务上传 Uni Agent 的包装脚本。包装脚本复用 Agent 镜像的 run_agent，以下问题来自启动脚本本身的进程管理、结果输出和 CLI 连接重试。上游评估器的问题见 [OfficeBench 已知评分问题](officebench_known_issues.md)。

## 1. 后台 Gateway 持有命令管道

**示例。** Agent CLI 已输出结果，Agent DX 执行却迟迟不返回，最终可能记录 OUTPUT_TRUNCATED 或超时。非交互 shell 中，单独使用 nohup 不保证后台进程脱离原来的标准输入和输出管道。

**修复。** 给整个后台子进程显式设置三个标准流。它从 /dev/null 读取输入，把标准输出和错误写入 startup.log。外层继续等待 Gateway 并收集 CLI 的结果。

    ( cd "$JWS_WS" && exec nohup jiuwenswarm-app ) </dev/null >"$JWS_WS/logs/startup.log" 2>&1 &

[镜像中的启动脚本](../../examples/jiuwenswarm_officebench_task/run_agent.sh#L91-L108) · [修复提交](https://github.com/uhuuh/uni-agent/commit/f57a2de9d1d0850e23f329118d49d7ac6cecd7c9)

## 2. CLI 提前退出时错误详情丢失

**示例。** 训练日志只有 exit_status=error、ok=None、exit_code=0。镜像脚本会把 CLI 的失败包装成 JSON，并以 0 退出。旧的 Uni Agent 解析逻辑没有保留这种 JSON 的 error 字段，导致训练日志看不到 CLI 返回码及真正报错。

**修复。** Uni Agent 保留 error 和 timeout 的结果 JSON，并在失败时记录标准错误末尾。只要 Gateway 已有模型输出，框架可以保存部分轨迹并附上实际评估奖励。Gateway 从未收到模型输出的会话只会留下诊断日志。

[结果解析和错误日志](../../uni_agent/agents/jiuwenswarm/agent.py#L79-L104) · [修复提交](https://github.com/uhuuh/uni-agent/commit/6f43ef6)

## 3. TCP 端口就绪时 WebSocket 仍可能连不上

**示例。** 同一次执行先显示端口就绪，随后 CLI 在连接 /tui 时退出。

    [ok] gateway ready on :19001
    Cannot connect to JiuwenSwarm Gateway at ws://127.0.0.1:19001/tui.
    CLI failed rc=3

镜像脚本检查的是 TCP 端口。CLI 的 rc=3 来自 WebSocket 连接失败，发生在发送聊天请求之前。此时 Gateway 没有生成轨迹所需的 token。

**修复。** 原先对 rc=3 有限重试。更新后的启动脚本直接检查 TUI 的 WebSocket 握手和首帧 connection.ack，区别记录失败阶段。只有收到正确首帧才调用一次 CLI。独立沙箱中将首个 ACK 延迟到探测超时之后，新脚本等到后续确认才执行 CLI。0.6 首批并发再次出现 CLI 失败，阶段日志确认 CLI 的 WebSocket 握手触发原生 10 秒上限。实际沙箱在端口监听后还要约 19–20 秒应用初始频道配置。现在包装器继续等 startup.log 出现 channel_configuration_applied，再激活工具并首次调用 CLI。等待超出 60 秒时会报告启动错误。独立测试覆盖标记延迟出现和始终缺失。

[WebSocket 就绪检查](../../examples/jiuwenswarm_officebench_task/run_agent.sh#L94-L132) · [早期重试提交](https://github.com/uhuuh/uni-agent/commit/46e8946)

## 4. 重试时标准输入已经读完

**示例。** 初次连接失败后，第二次 CLI 读取同一条输入流，出现以下错误。

    Cannot connect to JiuwenSwarm Gateway at ws://127.0.0.1:19001/tui.
    no prompt provided and stdin is empty
    CLI failed rc=2

**当时的修复。** 包装器先保存 prompt，再把同一份输入写给每次 CLI 尝试。当前脚本在调用前确认 ACK，只执行一次 CLI，每次输入只读取一次。

[历史重放修复提交](https://github.com/uhuuh/uni-agent/commit/e207c46)

## 5. Agent 镜像的 filelock 版本与 write_file 不兼容

**示例。** Agent 执行内置 write_file 时，文件系统工具曾返回以下错误。

    file system operation execution error, execution: write_file, reason: Cannot close an active file lock

**原因。** filelock 4.0.2 起要求锁由获取它的 asyncio 任务释放。这个版本的 Jiuwenswarm 文件操作不满足该约束，导致关闭活动锁时报错。问题出在 Agent 镜像的包组合。

**修复。** jiuwenswarm:0.5 将 filelock 固定为 3.32.7，实际沙箱已查到这个版本。修复位于 Agent 镜像依赖声明。

[Agent 镜像依赖](../../examples/jiuwenswarm_officebench_task/Dockerfile.jiuwenswarm#L42-L48) · [镜像版本提交](https://github.com/uhuuh/uni-agent/commit/740fcd4)

## 6. 直接调用延迟工具 list_files

旧版本的 Code 系统提示把 glob 和 list_files 并列推荐。当前任务里，glob 是直接工具，list_files 则需要先搜索，再由 tool_call 执行。

典型轨迹先直接调用 list_files，搜索到它后再次按工具名直接调用，两次都收到同一个错误。

    Deferred tool 'list_files' must be found with tool_search before it can be called.

正确的调用顺序如下。

    tool_search(query="列出目录文件")
    tool_call(name="list_files", args={"path": "/testbed/data"})

上游移除了固定推荐 list_files 的提示。OfficeBench 的 Agent 镜像 0.6 移植了这项删除，第 2 步仍有轨迹在搜索后直接调用 list_files。0.7 在 Code 系统提示的原位置明确写出 tool_search → tool_call，并给出 list_files 的调用示例。openJiuwen 的拒绝状态 PR 增加 success=false，错误文案保持原样。

实验 20261225_020944_onMuWN 的第 1 步中，64 条训练轨迹的系统提示均包含 0.7 的调用说明，其中 31 条仍出现至少一次对 list_files 的直接调用拒绝。提示已经实际送到模型，模型仍可能违反延迟工具调用顺序。

[Jiuwenswarm 提示修复 PR #14483](https://github.com/openJiuwen-ai/jiuwenswarm/pull/14483) · [删除推荐语的提交](https://github.com/openJiuwen-ai/jiuwenswarm/commit/32bb937221e7f9d05ad58686c15a5e0c4c8a36a2) · [openJiuwen 拒绝状态 PR #3199](https://github.com/openJiuwen-ai/agent-core/pull/3199) · [Agent 镜像构建](../../examples/jiuwenswarm_officebench_task/Dockerfile.jiuwenswarm)

## 7. 协作异步训练期间的 Agent 超时

**示例。** 实验 20261224_233129_jkskN3 的第 3 步，actor 更新约用 9 分 10 秒。该步新启动的 16 个 Agent 都触发了 600 秒执行总时限。其中 5 个已有可保存的模型输出，框架保留了部分轨迹。另 11 个在退出前未收到可保存的模型输出，只有会话日志和评估结果。该步实际训练批次从队列取到 16 条真实轨迹，填充为 0。

**原因。** colocate_async 凑齐一批后先暂停推理并释放推理显存给 actor，权重更新结束才恢复生成。已经启动的 Agent 仍按墙钟时间计时。网关返回可用的模型输出前，Agent 可能耗尽时限。

**当前处理。** 接受这种由共享设备调度引起的超时。沙箱仍按实际成果评估，轨迹只保存网关已经收集到的模型输出。通过 Agent 超时状态与轨迹文件是否存在一起核对，不能用训练批次的占位数反推空轨迹会话数。

[协作异步暂停与恢复](../../verl/verl/trainer/ppo/v1/trainer_colocate_async.py#L37-L48) · [第 3 步训练日志](/home/hzk/model-rsi-1218/exp/20261224_233129_jkskN3/run.log)
