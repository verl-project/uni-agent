# agent-integration: PR 历史

生成入口： `render_history.py`. [English](README.en.md) · [中文](README.zh.md) · [人工审查原文](../../history/agent-integration.md)

第一父提交历史截至 [`be7acb00`](https://github.com/verl-project/uni-agent/tree/be7acb0039dc4302ceb19c1c04cf3c085641d76a). 选择了 8 个路径；18 次主线变更带 PR 编号；本专题有 2 张主卡。

## 近期合入、尚待提炼

只显示最近五个尚未写入卡片的匹配项。改过同一文件能证明有交集，不能证明设计理由。

- 2026-10-22 [#220](https://github.com/verl-project/uni-agent/pull/220) [agents, examples] feat: add Hermes SWE-bench inference recipe (#220) · [diff](https://github.com/verl-project/uni-agent/commit/2353341a05ac695e5e093dd4e426e7b51a51b4b6)

- 2026-10-20 [#150](https://github.com/verl-project/uni-agent/pull/150) [agents, tasks, examples] feat: add DeepEyes training recipe (#150) · [diff](https://github.com/verl-project/uni-agent/commit/2cd74c2ecdd7a8545e5020117a1e84069be0bb1b)

- 2026-09-22 [#226](https://github.com/verl-project/uni-agent/pull/226) [examples, agents] fix: Claude runtime settings and kernel recipe documentation (#226) · [diff](https://github.com/verl-project/uni-agent/commit/7426af3a7d588293e06984938140ceade9d78eac)

- 2026-09-17 [#193](https://github.com/verl-project/uni-agent/pull/193) [agents, framework, gateway, docs, examples] refactor: align white-box sampling configuration (#193) · [diff](https://github.com/verl-project/uni-agent/commit/ffc2d5d1db4d68d7be66e968db13abf4b4df5ed6)

- 2026-09-17 [#200](https://github.com/verl-project/uni-agent/pull/200) [agents, examples] refactor: declare mini-swe-agent conda env path in task config (#200) · [diff](https://github.com/verl-project/uni-agent/commit/cb8118b28bbb47ca5a3f0ce9eb16c02bb1a90aa2)

## 实现与测试文件覆盖

| 固定版本路径 | 带编号的变更次数 |
| --- | ---: |
| [`uni_agent/agents/base.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agents/base.py) | 5 |
| [`uni_agent/agents/claude_code/agent.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agents/claude_code/agent.py) | 8 |
| [`uni_agent/agents/codex/agent.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agents/codex/agent.py) | 1 |
| [`uni_agent/agents/deepseek_harness/agent.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agents/deepseek_harness/agent.py) | 1 |
| [`uni_agent/agents/hermes/agent.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agents/hermes/agent.py) | 1 |
| [`uni_agent/agents/mini_swe_agent/agent.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agents/mini_swe_agent/agent.py) | 4 |
| [`uni_agent/agents/openclaw/agent.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agents/openclaw/agent.py) | 1 |
| [`uni_agent/agents/registry.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/agents/registry.py) | 7 |

## 主线 PR 时间线

按主线从新到旧。旁引表示被人工卡引用；其余路径匹配仅供发现。

| 提交日期 | PR 和主题 | 覆盖 | 本专题变更路径 |
| --- | --- | --- | --- |
| 2026-10-22 | [#220](https://github.com/verl-project/uni-agent/pull/220) [agents, examples] feat: add Hermes SWE-bench inference recipe (#220) | 仅路径命中 | `uni_agent/agents/hermes/agent.py`, `uni_agent/agents/registry.py` |
| 2026-10-21 | [#168](https://github.com/verl-project/uni-agent/pull/168) [agents, examples] feat: add Codex SWE-bench inference recipe (#168) | 主卡：[agent-integration #168](../agent-integration/README.zh.md#pr-168); 被旁引：[agent-integration #174](../agent-integration/README.zh.md#pr-174), [gateway #224](../gateway/README.zh.md#pr-224), [sandbox #235](../sandbox/README.zh.md#pr-235) | `uni_agent/agents/codex/agent.py`, `uni_agent/agents/registry.py` |
| 2026-10-20 | [#150](https://github.com/verl-project/uni-agent/pull/150) [agents, tasks, examples] feat: add DeepEyes training recipe (#150) | 仅路径命中 | `uni_agent/agents/registry.py` |
| 2026-10-15 | [#259](https://github.com/verl-project/uni-agent/pull/259) [agents, examples] feat: add DeepSeek Harness blackbox SWE recipe (#259) | 被旁引：[architecture #128](../architecture/README.zh.md#pr-128) | `uni_agent/agents/deepseek_harness/agent.py`, `uni_agent/agents/registry.py` |
| 2026-10-13 | [#174](https://github.com/verl-project/uni-agent/pull/174) [agents, examples] feat: add OpenClaw SWE-bench inference recipe (#174) | 主卡：[agent-integration #174](../agent-integration/README.zh.md#pr-174); 被旁引：[sandbox #235](../sandbox/README.zh.md#pr-235) | `uni_agent/agents/openclaw/agent.py`, `uni_agent/agents/registry.py` |
| 2026-09-22 | [#226](https://github.com/verl-project/uni-agent/pull/226) [examples, agents] fix: Claude runtime settings and kernel recipe documentation (#226) | 仅路径命中 | `uni_agent/agents/claude_code/agent.py` |
| 2026-09-17 | [#193](https://github.com/verl-project/uni-agent/pull/193) [agents, framework, gateway, docs, examples] refactor: align white-box sampling configuration (#193) | 仅路径命中 | `uni_agent/agents/base.py` |
| 2026-09-17 | [#200](https://github.com/verl-project/uni-agent/pull/200) [agents, examples] refactor: declare mini-swe-agent conda env path in task config (#200) | 仅路径命中 | `uni_agent/agents/mini_swe_agent/agent.py` |
| 2026-09-16 | [#194](https://github.com/verl-project/uni-agent/pull/194) [agents] feat: forward system messages to Claude Code (#194) | 仅路径命中 | `uni_agent/agents/claude_code/agent.py` |
| 2026-09-11 | [#170](https://github.com/verl-project/uni-agent/pull/170) [agents, examples] feat: support Claude Code on OpenYuanRong (#170) | 主卡：[sandbox #170](../sandbox/README.zh.md#pr-170) | `uni_agent/agents/claude_code/agent.py` |
| 2026-09-04 | [#109](https://github.com/verl-project/uni-agent/pull/109) [BREAKING][framework, gateway, tasks] refactor: replace mixed reward info with typed runner results (#109) | 仅路径命中 | `uni_agent/agents/base.py` |
| 2026-08-25 | [#138](https://github.com/verl-project/uni-agent/pull/138) [BREAKING][agents, tasks] feat: refine Claude Code rollouts and add workdir support (#138) | 仅路径命中 | `uni_agent/agents/base.py`, `uni_agent/agents/claude_code/agent.py`, `uni_agent/agents/mini_swe_agent/agent.py` |
| 2026-08-23 | [#128](https://github.com/verl-project/uni-agent/pull/128) [examples] feat: blackbox mini-swe-agent training recipe (#128) | 主卡：[architecture #128](../architecture/README.zh.md#pr-128); 被旁引：[sandbox #235](../sandbox/README.zh.md#pr-235) | `uni_agent/agents/mini_swe_agent/agent.py` |
| 2026-08-11 | [#100](https://github.com/verl-project/uni-agent/pull/100) [agents, framework, tasks] feat: add modular context management (#100) | 仅路径命中 | `uni_agent/agents/registry.py` |
| 2026-07-28 | [#96](https://github.com/verl-project/uni-agent/pull/96) [agents, framework, tasks] feat: add trainability-aware trajectory masking (#96) | 仅路径命中 | `uni_agent/agents/base.py`, `uni_agent/agents/claude_code/agent.py` |
| 2026-07-24 | [#90](https://github.com/verl-project/uni-agent/pull/90) [examples, docs] feat: add end-to-end Agent RL training recipes (#90) | 仅路径命中 | `uni_agent/agents/claude_code/agent.py` |
| 2026-07-21 | [#85](https://github.com/verl-project/uni-agent/pull/85) [BREAKING][core] refactor: centralize distributed session logging (#85) | 仅路径命中 | `uni_agent/agents/claude_code/agent.py` |
| 2026-07-20 | [#83](https://github.com/verl-project/uni-agent/pull/83) [BREAKING][core] refactor: unify agent runtime and training interfaces (#83) | 仅路径命中 | `uni_agent/agents/base.py`, `uni_agent/agents/claude_code/agent.py`, `uni_agent/agents/mini_swe_agent/agent.py`, `uni_agent/agents/registry.py` |

## 决策卡与变更摘录

<a name="pr-174"></a>

### [#174](https://github.com/verl-project/uni-agent/pull/174) [agents, examples] feat: add OpenClaw SWE-bench inference recipe

2026-10-13 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/1f585238f8e9a6c41fea8b916bf0367b818ae194) · 共变更 10 个文件

**引入了什么。** [#174](https://github.com/verl-project/uni-agent/pull/174)合入 OpenClaw 的 SWE-bench 推理配方。该适配器把任务 YAML 渲染出的一条 user 文本写入文件，再通过 CLI 的 `--message-file` 参数传入；[补充任务要求属于 prompt_template](https://github.com/verl-project/uni-agent/pull/174#discussion_r4225857581)，不应由通用适配器私自附加。

**为什么这样分。** [早期回复](https://github.com/verl-project/uni-agent/pull/174#discussion_r4142060133)说可忽略可选的 system 消息。zackcxb [再次追问](https://github.com/verl-project/uni-agent/pull/174#discussion_r4236252614)：“Or should it be changed to len(messages)==1,since we are ignoring system messages”。[作者最终答复](https://github.com/verl-project/uni-agent/pull/174#discussion_r4246228722)并在[合入代码](https://github.com/verl-project/uni-agent/blob/1f585238f8e9a6c41fea8b916bf0367b818ae194/uni_agent/agents/openclaw/agent.py#L146-L153)落实：只接受恰好一条、内容为非空文本的 user 消息，在操作 sandbox 前拒绝其他形状，避免调用者以为 system 指令传进了 CLI。

**后来谁复用。** [#281](https://github.com/verl-project/uni-agent/pull/281)在工具镜像构建指南里引用 OpenClaw 的 Dockerfile 和构建脚本，复用的是**打包实例**，没有沿用或改变消息契约。同样在 #174 之后合入的 [#168](https://github.com/verl-project/uni-agent/pull/168)可作反例：[`_extract_prompt`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/codex/agent.py#L162-L191)允许一条前置 system 消息但不把它送给 CLI，不能把 OpenClaw 的拒绝策略写成所有 Agent 的规则。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。从[配方 YAML 的 prompt_template](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/examples/blackbox_recipes/openclaw_swe_task/task_config_openclaw.yaml#L25-L33)读到 [`_extract_user_prompt`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/openclaw/agent.py#L146-L153)，再看 [`OpenClawAgent.run` 的校验和文件准备顺序](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/openclaw/agent.py#L199-L224)。验收另有边界：作者[撤回“取最长轨迹”策略并降级旧实验证据](https://github.com/verl-project/uni-agent/pull/174#discussion_r4142058033)，配方现[要求每个已评分会话恰好一条已完成轨迹](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/examples/blackbox_recipes/openclaw_swe_task/run_infer_openclaw.sh#L104-L113)；[CLI、外层命令、sandbox 生命周期](https://github.com/verl-project/uni-agent/pull/174#discussion_r4246229033)不是同一项超时。

- example: [`examples/blackbox_recipes/openclaw_swe_task/run_infer_openclaw.sh`](https://github.com/verl-project/uni-agent/blob/1f585238f8e9a6c41fea8b916bf0367b818ae194/examples/blackbox_recipes/openclaw_swe_task/run_infer_openclaw.sh#L2) (+114/−0); 历史 diff 节选

````diff
+# Submit one or more OpenClaw SWE-bench rollouts through Ray Jobs.
+: "${DATA_PATH:?Set DATA_PATH to a prepared SWE-bench parquet path}"
+TASK_CONFIG="${TASK_CONFIG:-examples/blackbox_recipes/openclaw_swe_task/task_config_openclaw.yaml}"
````

- test: [`tests/uni_agent/agents/test_openclaw_agent.py`](https://github.com/verl-project/uni-agent/blob/1f585238f8e9a6c41fea8b916bf0367b818ae194/tests/uni_agent/agents/test_openclaw_agent.py#L13) (+208/−0); 历史 diff 节选

````diff
+from uni_agent.agents.openclaw.agent import OpenClawAgent, OpenClawConfig, _diagnostic, _redact, parse_openclaw_result
+            raise FileNotFoundError("openclaw")
+    cfg = OpenClawConfig(model=ModelConfig(base_url="http://endpoint/v1", model_name="policy"), **config_overrides)
````

- implementation: [`uni_agent/agents/openclaw/agent.py`](https://github.com/verl-project/uni-agent/blob/1f585238f8e9a6c41fea8b916bf0367b818ae194/uni_agent/agents/openclaw/agent.py#L37) (+341/−0); 历史 diff 节选

````diff
+def parse_openclaw_result(stdout: str) -> dict[str, Any] | None:
+def build_openclaw_config(
+class OpenClawConfig(AgentConfig):
````

<a name="pr-168"></a>

### [#168](https://github.com/verl-project/uni-agent/pull/168) [agents, examples] feat: add Codex SWE-bench inference recipe

2026-10-21 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/f12695b0207a242df07eaa55799fb92a06f35286) · 共变更 14 个文件

**引入了什么。** [#168](https://github.com/verl-project/uni-agent/pull/168)合入 Codex 的 SWE-bench 推理配方和 `CodexAgent`；Agent 将任务文本和本轮模型配置交给沙箱里的原生 Codex CLI，再把它的 JSONL 输出转成 Agent 结果。原生 CLI、Gateway Responses API 和挂载工具镜像是本配方使用的能力；不是本 PR 全部新造的接口。

**为什么这样分。** yyDing1 [直接追问](https://github.com/verl-project/uni-agent/pull/168#discussion_r4310159297)：“Why use another script rather than directly using the Codex CLI.” 作者[回复已删除 run_agent.sh](https://github.com/verl-project/uni-agent/pull/168#discussion_r4311767723)，[合入版本](https://github.com/verl-project/uni-agent/blob/f12695b0207a242df07eaa55799fb92a06f35286/uni_agent/agents/codex/agent.py#L214-L252)确实由 Agent 构造并执行 CLI 命令。这是去掉没有增加语义的中转脚本，不是禁止有输入转换或资源准备职责的 runner。

**后来谁复用。** 在该 Agent 和配方目录的主线变更记录中，尚未核到后续 PR 明确复用这个启动决定。[#224](https://github.com/verl-project/uni-agent/pull/224)虽然直接提到 #168，实际**先于** #168 合入，提供的是 Gateway Responses 协议支持，是依赖，不是后来复用。其他接入也直接调用 CLI，不足以证明沿用了 #168。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。[`build_agent_command`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/codex/agent.py#L42-L97)组装 `codex exec` 并经 stdin 传入任务；[`CodexAgent.run`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/agents/codex/agent.py#L214-L252)把命令交给 sandbox，随后调用 `parse_agent_result`。评审还要求[完整路径作为输入](https://github.com/verl-project/uni-agent/pull/168#discussion_r3985742830)以及[使用 CI 可识别的测试标记](https://github.com/verl-project/uni-agent/pull/168#discussion_r3985697964)；可对照[现行命令测试的 cpu/level0 标记](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/agents/test_codex_agent.py#L41-L47)。历史 CLI 版本不是所有配方的硬要求。

- example: [`examples/blackbox_recipes/codex_swe_task/README.md`](https://github.com/verl-project/uni-agent/blob/f12695b0207a242df07eaa55799fb92a06f35286/examples/blackbox_recipes/codex_swe_task/README.md#L31) (+191/−0); 历史 diff 节选

````diff
+bash examples/blackbox_recipes/codex_swe_task/build_tool.sh \
+`examples/blackbox_recipes/codex_swe_task/task_config_codex.yaml`. The task
+  model_catalog_path: examples/blackbox_recipes/codex_swe_task/model_catalog_qwen35.json
````

- test: [`tests/uni_agent/agents/test_codex_agent.py`](https://github.com/verl-project/uni-agent/blob/f12695b0207a242df07eaa55799fb92a06f35286/tests/uni_agent/agents/test_codex_agent.py#L16) (+267/−0); 历史 diff 节选

````diff
+from uni_agent.agents.codex.agent import CodexAgent, CodexConfig, build_agent_command, parse_agent_result
+def test_recipe_configures_the_sandbox_environment():
+    recipe = Path(__file__).resolve().parents[3] / "examples/blackbox_recipes/codex_swe_task/task_config_codex.yaml"
````

- implementation: [`uni_agent/agents/codex/agent.py`](https://github.com/verl-project/uni-agent/blob/f12695b0207a242df07eaa55799fb92a06f35286/uni_agent/agents/codex/agent.py#L165) (+279/−0); 历史 diff 节选

````diff
+    The Codex sidecar accepts one task string.  Like mini-swe-agent, an optional
+class CodexConfig(AgentConfig):
+class CodexAgent(Agent):
````

## 尚未合入的候选

仅按标题匹配，不代表已合入。快照： 2026-12-01.

- [#342](https://github.com/verl-project/uni-agent/pull/342) [agents, examples] feat: add Aider black-box agent harness

- [#303](https://github.com/verl-project/uni-agent/pull/303) [agents, framework, tasks] feat: add ATRL compaction and segment rewards

- [#298](https://github.com/verl-project/uni-agent/pull/298) [agents, sandbox, examples] feat: add OpenCode black-box agent, sidecar and SWE-rebench training recipe

- [#292](https://github.com/verl-project/uni-agent/pull/292) [agents, docs, examples] feat: add pinned OpenCode adapter and task smoke example

- [#268](https://github.com/verl-project/uni-agent/pull/268) [tools, agents, tasks] feat: add GUI agent support (screenshots, gui tools, gui task)

- [#210](https://github.com/verl-project/uni-agent/pull/210) [agents] feat: jiuwenswarm blackbox agent for SWE-bench
