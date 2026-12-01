# Agent 接入历史：输入契约与启动职责

## #168：接 Codex CLI 时，还需要 recipe 自带的启动脚本吗？

**引入了什么。** [#168](https://github.com/verl-project/uni-agent/pull/168)合入 Codex 的 SWE-bench 推理配方和 `CodexAgent`；Agent 将任务文本和本轮模型配置交给沙箱里的原生 Codex CLI，再把它的 JSONL 输出转成 Agent 结果。原生 CLI、Gateway Responses API 和挂载工具镜像是本配方使用的能力；不是本 PR 全部新造的接口。

**为什么这样分。** yyDing1 [直接追问](https://github.com/verl-project/uni-agent/pull/168#discussion_r4310159297)：“Why use another script rather than directly using the Codex CLI.” 作者[回复已删除 run_agent.sh](https://github.com/verl-project/uni-agent/pull/168#discussion_r4311767723)，[合入版本](https://github.com/verl-project/uni-agent/blob/f12695b0207a242df07eaa55799fb92a06f35286/uni_agent/agents/codex/agent.py#L214-L252)确实由 Agent 构造并执行 CLI 命令。这是去掉没有增加语义的中转脚本，不是禁止有输入转换或资源准备职责的 runner。

**后来谁复用。** 在该 Agent 和配方目录的主线变更记录中，尚未核到后续 PR 明确复用这个启动决定。[#224](https://github.com/verl-project/uni-agent/pull/224)虽然直接提到 #168，实际**先于** #168 合入，提供的是 Gateway Responses 协议支持，是依赖，不是后来复用。其他接入也直接调用 CLI，不足以证明沿用了 #168。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。[`build_agent_command`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/codex/agent.py#L42-L97)组装 `codex exec` 并经 stdin 传入任务；[`CodexAgent.run`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/codex/agent.py#L214-L252)把命令交给 sandbox，随后调用 `parse_agent_result`。评审还要求[完整路径作为输入](https://github.com/verl-project/uni-agent/pull/168#discussion_r3985742830)以及[使用 CI 可识别的测试标记](https://github.com/verl-project/uni-agent/pull/168#discussion_r3985697964)；可对照[现行命令测试的 cpu/level0 标记](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agents/test_codex_agent.py#L41-L47)。历史 CLI 版本不是所有配方的硬要求。

> EN: The Codex recipe launches the CLI directly and parses its output. Review removed a wrapper that added no behavior; it did not ban launchers that translate inputs. Check the command, stdin, and result parser together. #224 was an earlier dependency, not a downstream consumer.

## #174：OpenClaw 收到多条消息时，应忽略一部分还是拒绝？

**引入了什么。** [#174](https://github.com/verl-project/uni-agent/pull/174)合入 OpenClaw 的 SWE-bench 推理配方。该适配器把任务 YAML 渲染出的一条 user 文本写入文件，再通过 CLI 的 `--message-file` 参数传入；[补充任务要求属于 prompt_template](https://github.com/verl-project/uni-agent/pull/174#discussion_r4225857581)，不应由通用适配器私自附加。

**为什么这样分。** [早期回复](https://github.com/verl-project/uni-agent/pull/174#discussion_r4142060133)说可忽略可选的 system 消息。zackcxb [再次追问](https://github.com/verl-project/uni-agent/pull/174#discussion_r4236252614)：“Or should it be changed to len(messages)==1,since we are ignoring system messages”。[作者最终答复](https://github.com/verl-project/uni-agent/pull/174#discussion_r4246228722)并在[合入代码](https://github.com/verl-project/uni-agent/blob/1f585238f8e9a6c41fea8b916bf0367b818ae194/uni_agent/agents/openclaw/agent.py#L146-L153)落实：只接受恰好一条、内容为非空文本的 user 消息，在操作 sandbox 前拒绝其他形状，避免调用者以为 system 指令传进了 CLI。

**后来谁复用。** [#281](https://github.com/verl-project/uni-agent/pull/281)在工具镜像构建指南里引用 OpenClaw 的 Dockerfile 和构建脚本，复用的是**打包实例**，没有沿用或改变消息契约。同样在 #174 之后合入的 [#168](https://github.com/verl-project/uni-agent/pull/168)可作反例：[`_extract_prompt`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/codex/agent.py#L162-L191)允许一条前置 system 消息但不把它送给 CLI，不能把 OpenClaw 的拒绝策略写成所有 Agent 的规则。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。从[配方 YAML 的 prompt_template](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/examples/blackbox_recipes/openclaw_swe_task/task_config_openclaw.yaml#L25-L33)读到 [`_extract_user_prompt`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/openclaw/agent.py#L146-L153)，再看 [`OpenClawAgent.run` 的校验和文件准备顺序](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/openclaw/agent.py#L199-L224)。验收另有边界：作者[撤回“取最长轨迹”策略并降级旧实验证据](https://github.com/verl-project/uni-agent/pull/174#discussion_r4142058033)，配方现[要求每个已评分会话恰好一条已完成轨迹](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/examples/blackbox_recipes/openclaw_swe_task/run_infer_openclaw.sh#L104-L113)；[CLI、外层命令、sandbox 生命周期](https://github.com/verl-project/uni-agent/pull/174#discussion_r4246229033)不是同一项超时。

> EN: The final OpenClaw adapter accepts one nonempty user message, written to a file. An earlier suggestion to ignore a system message did not survive review. Validate the message before sandbox side effects. Later documentation reused the image recipe, not this input contract.
