# Tools 与 Toolbox：schema、调度和真实副作用

基准 SHA：`be7acb0039dc4302ceb19c1c04cf3c085641d76a`。路径相对仓库；更新后请重新核对入口。
适用：模型工具参数错误、工具返回成功但产物错误、工具状态或启动清理问题。

## 职责与入口

| 入口 | 职责 |
|---|---|
| `Tool` | 单个工具的 schema、参数模型和 run/start/close |
| `register_tool` / `get_tool` | 注册名解析并绑定 SandboxBackend |
| `Toolbox.from_specs` | 根据 name 和 kwargs 构造工具实例 |
| `Toolbox.call` | 定位工具、解析/校验参数、调度执行 |
| `ToolResult` | 工具结果及面向模型的 observation |

上述定义集中在 [tools/base.py](../../../../uni_agent/tools/base.py)。
Toolbox 持有实例，因此有状态工具可以跨调用保留状态；并非每次调用都重新构造。

## 调用链

```text
工具 specs → Toolbox.from_specs → get_tool → Tool(sandbox, **kwargs)
Toolbox.schemas → 发给模型
模型工具调用 → Toolbox.call → 参数解析/校验 → Tool.run
  → SandboxBackend 命令/文件接口 → ToolResult → observation
```

`call` 先解析参数。工具提供 `args_model` 时，`_validate_arguments` 拒绝未知字段，并执行 Pydantic 与公开 JSON Schema 校验；未提供参数模型时直接传入解析后的字典，不能假定每个工具都经过这三步。
`ToolCallFormatError` 变成 `status="format_error"`，`ToolError` 变成 `status="error"`；未预期异常会记录日志并继续抛出。排查时先区分模型提交的参数与实际执行失败。

## 具体实现怎么读

- [react/agent.py](../../../../uni_agent/agents/react/agent.py)：`ReActAgent` 创建 Toolbox 并消费模型的工具调用。
- [edit_file.py](../../../../uni_agent/tools/edit_file.py)：`EditFileTool` 的 view/create/str_replace/insert/undo_edit 分支。
- editor 中 `_read`、`_str_replace`、`_insert`、`_undo_edit` 是文件内容与历史恢复的关键入口。
- [shell.py](../../../../uni_agent/tools/shell.py)：shell 工具实现；命令会话状态和超时应跟随具体类阅读。

## 生命周期

`async with toolbox` 会启动工具，并在启动失败时关闭已开始的工具；正常退出也会关闭。
裸 `start()` 与上下文进入的重试语义不同，不能直接互换。
`close()` 对单个工具清理异常作容错；“退出无异常”不等于所有资源清理均被外部证明。

## 容易混淆的边界

- 注册名与模型看到的名称可以不同；例如 registry 说明里的 stateful_shell 对外为 shell。
- ToolResult 成功只说明该执行分支报告成功；文件是否保留格式、命令是否有预期副作用，要检查真实产物。
- view/observation 是显示结果；持久化文件和 undo 历史是另一条数据路径。
- 第三方 harness 的内置工具可能绕过此 Toolbox；先确认实际 Agent，不能按工具同名就归因。
- SandboxBackend 协议相同，不保证各 provider 的命令和文件传输实现相同。

## 如何核验当前行为

1. 找到 registry key、对外 tool name、公开 schema 与实际 Tool 类。
2. 用真实 `Toolbox.call` 重现参数校验与分发，确认是否已进入工具 run。
3. 对文件工具分别核对编辑前、编辑后、undo 后的原始字节；不要只读展示文本。
4. 参数边界读 [test_edit_file_arguments.py](../../../../tests/uni_agent/tools/test_edit_file_arguments.py)，错误边界读 [test_toolbox_call_errors.py](../../../../tests/uni_agent/tools/test_toolbox_call_errors.py)。
5. 概念说明见 [tool-and-toolbox.md](../../../../docs/source/concepts/tool-and-toolbox.md)；变更时以当前实现和实际 provider 为准。
