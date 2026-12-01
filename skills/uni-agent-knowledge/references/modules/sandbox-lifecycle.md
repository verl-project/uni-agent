# Sandbox：环境生命周期与执行错误

基准 SHA：`be7acb0039dc4302ceb19c1c04cf3c085641d76a`。路径相对仓库；更新后请重新核对入口。
适用：环境启动失败、执行超时、远端消失、文件传输或 runner 解释器路径问题。

## 职责与入口

Sandbox 抽象承载命令执行和文件访问；具体 provider 决定命令在哪里运行、环境如何创建与销毁。
Task 通常持有环境生命周期；Agent 获得已经启动的实例。

| 代码 | 首先关注的符号 |
|---|---|
| [base.py](../../../../uni_agent/sandbox/base.py) | `SandboxConfig`、`SandboxBackend`、`Sandbox`、`ExecResult` |
| [registry.py](../../../../uni_agent/sandbox/registry.py) | `register_sandbox`、`build_sandbox` |
| [local.py](../../../../uni_agent/sandbox/local.py) | `LocalSandbox.from_config`、`_exec`、直接文件读写 |
| [docker.py](../../../../uni_agent/sandbox/docker.py) | `DockerSandbox.write_file`：通过 Docker exec 的 stdin 写入；不要把基类分块写入误作 Docker 实现 |

## 生命周期链

```text
Task.build_sandbox → build_sandbox(config) → provider.from_config
  → async with sandbox → __aenter__ → _run_start → provider.start
  → Agent / reward 调用 exec、read_file、write_file
  → __aexit__ → provider.stop
```

基类 start 包装有 `SANDBOX_STARTUP_TIMEOUT`；进入失败时有清理路径，因为失败的 `__aenter__` 不会自动触发 `__aexit__`。
启动超时与清理超时分别配置。启动失败后的 stop 使用 `SANDBOX_STOP_TIMEOUT`，该值非正时不设清理上限；取消不走普通重试。
清理超时或 stop 异常只记警告，属于 best-effort，不能据此宣称资源一定释放。
启动失败路径有 shield 辅助函数；正常 `__aexit__`/`entered` 直接 await stop，没有同样的 shield/超时包装。Sandbox 没有通用 abort 接口，不要与 Gateway.abort_session 混称。

## 命令与错误链

```text
exec(argv) → provider._exec
  → ExecResult，或异常交给基类错误分类
exec_shell(script) → exec(["bash", "-c", script])
```

- 基类先区分 fatal error、timeout，再通过 `is_alive()` 判断非超时异常是否来自失效环境。
- 基类将识别出的非致命超时转为 `exit_code=-1`；其他异常在环境仍可用时转为 `127`，环境不可用时重新抛出。命令自行返回非零与执行入口抛异常是两条路径。
- 基类 `is_alive` 默认 True；真实远端可用性取决于 provider 是否覆盖它。
- `_is_timeout_error` 支持标准超时；provider 的 SDK 异常类型要看该 provider 自己的覆盖。

## 易混淆边界

- `LocalSandbox` 直接运行宿主子进程、直接访问宿主文件；它没有容器隔离。
- Local provider 拒绝 image、image_mounts、executable_paths；配置名存在不表示所有 provider 都支持。
- `exec` 的 argv 和 `exec_shell` 的 shell 字符串语义不同，排查引号、环境变量与管道时先确定入口。
- `SandboxBackend` 是工具依赖的接口；不意味着任意替身都实现完整 Sandbox 生命周期。
- Gateway endpoint 可达性与 Sandbox 存活不同；Agent 进程能启动不等于能访问模型。

## 如何核验当前行为

1. 记录实际 provider 和最终 SandboxConfig，确认入口是否真的执行了 start。
2. 从最小 exec/read/write 开始定位，保留 exit_code、stdout、stderr 和异常类型。
3. 启动清理看 [test_startup_cleanup.py](../../../../tests/uni_agent/sandbox/test_startup_cleanup.py)；错误分类看 [test_exec_error_policy.py](../../../../tests/uni_agent/sandbox/test_exec_error_policy.py)。
4. executable_paths 看 [test_executable_paths.py](../../../../tests/uni_agent/sandbox/test_executable_paths.py) 和 provider 实现。
5. provider 专属验证不能被 LocalSandbox 结果替代；启动操作说明见 [launch-sandbox.md](../../../../docs/source/quickstart/launch-sandbox.md)。
