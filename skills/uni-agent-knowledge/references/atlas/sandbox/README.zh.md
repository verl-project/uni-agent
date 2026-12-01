# sandbox: PR 历史

生成入口： `render_history.py`. [English](README.en.md) · [中文](README.zh.md) · [人工审查原文](../../history/sandbox.md)

第一父提交历史截至 [`be7acb00`](https://github.com/verl-project/uni-agent/tree/be7acb0039dc4302ceb19c1c04cf3c085641d76a). 选择了 8 个路径；23 次主线变更带 PR 编号；本专题有 2 张主卡。

## 近期合入、尚待提炼

只显示最近五个尚未写入卡片的匹配项。改过同一文件能证明有交集，不能证明设计理由。

- 2026-11-23 [#341](https://github.com/verl-project/uni-agent/pull/341) [sandbox] feat: Add GKE Sandbox for TPU DeepSWE recipe (#341) · [diff](https://github.com/verl-project/uni-agent/commit/6d895be5bbddb0dd7c9b191b4b5aeeeddee25735)

- 2026-10-14 [#261](https://github.com/verl-project/uni-agent/pull/261) [sandbox] feat: support e2b sandbox (#261) · [diff](https://github.com/verl-project/uni-agent/commit/8f2fb688587d05a5601965fe0a3843ae667e3a9f)

- 2026-10-01 [#239](https://github.com/verl-project/uni-agent/pull/239) [sandbox] fix: clean up cancelled sandbox startup (#239) · [diff](https://github.com/verl-project/uni-agent/commit/54618af66196e388eb00731edb85330e47d5dd2c)

- 2026-09-17 [#208](https://github.com/verl-project/uni-agent/pull/208) [tasks, sandbox] feat: add SWE-bench Pro support (#208) · [diff](https://github.com/verl-project/uni-agent/commit/e797b955d41117d7274e5a0ffcaf9f768ecebd98)

- 2026-09-17 [#206](https://github.com/verl-project/uni-agent/pull/206) [sandbox] fix: preserve OpenYuanRong command exit results (#206) · [diff](https://github.com/verl-project/uni-agent/commit/2114bda5b74abb585f0dc37ab29ed57b1982c968)

## 实现与测试文件覆盖

| 固定版本路径 | 带编号的变更次数 |
| --- | ---: |
| [`uni_agent/sandbox/agent_dx.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/sandbox/agent_dx.py) | 1 |
| [`uni_agent/sandbox/base.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/sandbox/base.py) | 11 |
| [`uni_agent/sandbox/docker.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/sandbox/docker.py) | 4 |
| [`uni_agent/sandbox/local.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/sandbox/local.py) | 2 |
| [`uni_agent/sandbox/modal.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/sandbox/modal.py) | 3 |
| [`uni_agent/sandbox/openyuanrong.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/sandbox/openyuanrong.py) | 9 |
| [`uni_agent/sandbox/registry.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/sandbox/registry.py) | 6 |
| [`uni_agent/sandbox/vefaas.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/sandbox/vefaas.py) | 4 |

## 主线 PR 时间线

按主线从新到旧。旁引表示被人工卡引用；其余路径匹配仅供发现。

| 提交日期 | PR 和主题 | 覆盖 | 本专题变更路径 |
| --- | --- | --- | --- |
| 2026-11-23 | [#341](https://github.com/verl-project/uni-agent/pull/341) [sandbox] feat: Add GKE Sandbox for TPU DeepSWE recipe (#341) | 仅路径命中 | `uni_agent/sandbox/registry.py` |
| 2026-11-18 | [#305](https://github.com/verl-project/uni-agent/pull/305) [sandbox] fix: stream Docker file writes through stdin (#305) | 被旁引：[tools #325](../tools/README.zh.md#pr-325) | `uni_agent/sandbox/docker.py` |
| 2026-11-17 | [#325](https://github.com/verl-project/uni-agent/pull/325) [sandbox] fix: chunk large write_file payloads to avoid E2BIG (#325) | 主卡：[tools #325](../tools/README.zh.md#pr-325) | `uni_agent/sandbox/base.py` |
| 2026-11-02 | [#280](https://github.com/verl-project/uni-agent/pull/280) [sandbox, framework] feat: support OpenJiuwen agent-dx sandbox (#280) | 被旁引：[architecture #128](../architecture/README.zh.md#pr-128) | `uni_agent/sandbox/agent_dx.py`, `uni_agent/sandbox/base.py`, `uni_agent/sandbox/openyuanrong.py`, `uni_agent/sandbox/registry.py` |
| 2026-10-14 | [#261](https://github.com/verl-project/uni-agent/pull/261) [sandbox] feat: support e2b sandbox (#261) | 仅路径命中 | `uni_agent/sandbox/registry.py` |
| 2026-10-09 | [#235](https://github.com/verl-project/uni-agent/pull/235) [BREAKING][sandbox] feat: support mounted agent runtime images (#235) | 主卡：[sandbox #235](../sandbox/README.zh.md#pr-235) | `uni_agent/sandbox/base.py`, `uni_agent/sandbox/docker.py`, `uni_agent/sandbox/local.py`, `uni_agent/sandbox/modal.py`, `uni_agent/sandbox/openyuanrong.py`, `uni_agent/sandbox/vefaas.py` |
| 2026-10-01 | [#239](https://github.com/verl-project/uni-agent/pull/239) [sandbox] fix: clean up cancelled sandbox startup (#239) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-09-17 | [#208](https://github.com/verl-project/uni-agent/pull/208) [tasks, sandbox] feat: add SWE-bench Pro support (#208) | 仅路径命中 | `uni_agent/sandbox/modal.py` |
| 2026-09-17 | [#206](https://github.com/verl-project/uni-agent/pull/206) [sandbox] fix: preserve OpenYuanRong command exit results (#206) | 仅路径命中 | `uni_agent/sandbox/openyuanrong.py` |
| 2026-09-14 | [#178](https://github.com/verl-project/uni-agent/pull/178) [sandbox] feat: switch OpenYuanrong provider to yr_sandbox SDK (#178) | 仅路径命中 | `uni_agent/sandbox/openyuanrong.py` |
| 2026-09-11 | [#170](https://github.com/verl-project/uni-agent/pull/170) [agents, examples] feat: support Claude Code on OpenYuanRong (#170) | 主卡：[sandbox #170](../sandbox/README.zh.md#pr-170) | `uni_agent/sandbox/openyuanrong.py` |
| 2026-09-09 | [#176](https://github.com/verl-project/uni-agent/pull/176) [sandbox, docs] feat: add pull_timeout and start_timeout to DockerSan… (#176) | 仅路径命中 | `uni_agent/sandbox/docker.py` |
| 2026-08-24 | [#142](https://github.com/verl-project/uni-agent/pull/142) [examples, sandbox] fix: map SWE parquet images onto OpenYuanrong SWR paths (#142) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-08-23 | [#128](https://github.com/verl-project/uni-agent/pull/128) [examples] feat: blackbox mini-swe-agent training recipe (#128) | 主卡：[architecture #128](../architecture/README.zh.md#pr-128); 被旁引：[sandbox #235](../sandbox/README.zh.md#pr-235) | `uni_agent/sandbox/openyuanrong.py` |
| 2026-08-23 | [#136](https://github.com/verl-project/uni-agent/pull/136) [docs, sandbox] chore: remove unused app and clarify local sandbox behavior (#136) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-08-22 | [#125](https://github.com/verl-project/uni-agent/pull/125) [sandbox, tasks] feat: map sandbox images at run time via image_map (#125) | 仅路径命中 | `uni_agent/sandbox/base.py`, `uni_agent/sandbox/vefaas.py` |
| 2026-08-21 | [#133](https://github.com/verl-project/uni-agent/pull/133) [sandbox] feat: run OpenYuanrong commands through base exec via _exec (#133) | 仅路径命中 | `uni_agent/sandbox/openyuanrong.py` |
| 2026-08-11 | [#113](https://github.com/verl-project/uni-agent/pull/113) [sandbox] fix: align OpenYuanrong with native SDK command and file APIs (#113) | 仅路径命中 | `uni_agent/sandbox/base.py`, `uni_agent/sandbox/openyuanrong.py` |
| 2026-08-07 | [#110](https://github.com/verl-project/uni-agent/pull/110) [tasks] feat: support swe bench multiligual (#110) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-07-28 | [#95](https://github.com/verl-project/uni-agent/pull/95) [tools, examples] refactor: refactor openyuanrong sandbox (#95) | 仅路径命中 | `uni_agent/sandbox/base.py`, `uni_agent/sandbox/openyuanrong.py`, `uni_agent/sandbox/registry.py` |
| 2026-07-26 | [#94](https://github.com/verl-project/uni-agent/pull/94) [core] feat: support multiple veFaaS functions and fix KillSandbox hang (#94) | 仅路径命中 | `uni_agent/sandbox/vefaas.py` |
| 2026-07-23 | [#89](https://github.com/verl-project/uni-agent/pull/89) [env] feat: add local Docker sandbox provider (#89) | 仅路径命中 | `uni_agent/sandbox/docker.py`, `uni_agent/sandbox/registry.py` |
| 2026-07-20 | [#83](https://github.com/verl-project/uni-agent/pull/83) [BREAKING][core] refactor: unify agent runtime and training interfaces (#83) | 仅路径命中 | `uni_agent/sandbox/base.py`, `uni_agent/sandbox/local.py`, `uni_agent/sandbox/modal.py`, `uni_agent/sandbox/registry.py`, `uni_agent/sandbox/vefaas.py` |

## 决策卡与变更摘录

<a name="pr-170"></a>

### [#170](https://github.com/verl-project/uni-agent/pull/170) [agents, examples] feat: support Claude Code on OpenYuanRong

2026-09-11 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/f22f6f6080b3a16ab905a3fc70d8b089c0c6242d) · 共变更 5 个文件

**引入了什么。** [#170](https://github.com/verl-project/uni-agent/pull/170) 让 Claude Code 使用 OpenYuanRong 上预装的 sidecar 工具，给该 provider 加入可选的 `sandbox_kwargs.add_to_path`。目录由 recipe 指定，provider 在远端执行时前置目录；不是在 Claude Agent 或 Ray 公共模块里写死工具位置。

**为什么这样做。** zackcxb 在 [review](https://github.com/verl-project/uni-agent/pull/170#discussion_r3955142543) 中问：“Could we avoid replacing the task image's entire PATH here?” 替换整条 PATH 会丢掉任务镜像原有的 conda、Node 或 Python。[另一条 review](https://github.com/verl-project/uni-agent/pull/170#discussion_r3955563810)建议让 `open_shell` 与 `_exec` 一致，使用 sandbox 环境作为底层再接受调用方覆盖。[最终合入代码](https://github.com/verl-project/uni-agent/commit/f22f6f6080b3a16ab905a3fc70d8b089c0c6242d)在单次命令和持久 shell 共用 PATH 初始化；不能把评论中的“在 Python 里合并两个 env 字典”写成必用做法。yyDing1 强调的[Ray 环境](https://github.com/verl-project/uni-agent/pull/170#discussion_r3928939741)和[sandbox 启动边界](https://github.com/verl-project/uni-agent/pull/170#discussion_r3928959611)也不是同一个执行层。

**后来谁复用。** [#207（Claude Code SWE 训练 recipe）](https://github.com/verl-project/uni-agent/pull/207) 沿用已有的 `sandbox_kwargs.add_to_path` 配置挂载目录，整理了训练示例；没有新建 provider 接口。`/opt/claude-code/bin` 是这个工具的目录，不能因此变成所有 Agent 的默认值。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。在 [`OpenyuanrongSandbox.start`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/openyuanrong.py#L184-L194) 看 sandbox 环境从哪里传给 SDK；再对照 [`_path_setup_command` 和 `_exec`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/openyuanrong.py#L300-L328) 与 [`open_shell`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/openyuanrong.py#L229-L244)。前者在每条命令前置目录，后者在持久 shell 建立时执行同一段初始化；都保留远端原 PATH。现有[两个入口的回归用例](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/sandbox/test_openyuanrong_path.py#L61-L88)可作检查点。其他 provider 或 SDK 的实际继承行为须单独验证。

- example: [`examples/quickstart/training/task_config_claude_code_openyuanrong.yaml`](https://github.com/verl-project/uni-agent/blob/f22f6f6080b3a16ab905a3fc70d8b089c0c6242d/examples/quickstart/training/task_config_claude_code_openyuanrong.yaml#L1) (+58/−0); 历史 diff 节选

````diff
+# Claude Code tasks running in an OpenYuanrong sandbox. The task image is
+          image_url: swr.cn-east-3.myhuaweicloud.com/openyuanrong/claude-code-tool:20260910
+          image_url: swr.cn-east-3.myhuaweicloud.com/openyuanrong/claude-code-tool:20260910
````

- test: [`tests/uni_agent/sandbox/test_openyuanrong_path.py`](https://github.com/verl-project/uni-agent/blob/f22f6f6080b3a16ab905a3fc70d8b089c0c6242d/tests/uni_agent/sandbox/test_openyuanrong_path.py#L62) (+92/−0); 历史 diff 节选

````diff
+    sandbox, commands, _ = _sandbox(add_to_path=["/opt/claude-code/bin", "/opt/other/bin"])
+            'export PATH=/opt/claude-code/bin:/opt/other/bin:"${PATH:-}"; claude --version',
+    sandbox, _, shells = _sandbox(add_to_path=["/opt/claude-code/bin"])
````

- implementation: [`uni_agent/sandbox/openyuanrong.py`](https://github.com/verl-project/uni-agent/blob/4f04d954caa8a4852a6865d3300a506c6f4e5bce/uni_agent/sandbox/openyuanrong.py#L206) (+31/−3); 历史 diff 节选

````diff
-        return _OpenyuanrongShell(shell)
+        shell = _OpenyuanrongShell(await sb.shells.create(cwd=cwd, envs=env))
+            if result.exit_code != 0:
````

<a name="pr-235"></a>

### [#235](https://github.com/verl-project/uni-agent/pull/235) [BREAKING][sandbox] feat: support mounted agent runtime images

2026-10-09 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/1622670bf156c0c11bb1a7317e4eb1f3c3fc7680) · 共变更 19 个文件

**引入了什么。** [#235（mounted agent runtime images）](https://github.com/verl-project/uni-agent/pull/235)引入共享的 `sandbox.image_mounts` 和 `sandbox.executable_paths`。前者把工具镜像挂到指定目录；后者按需把名字指向沙箱内的可执行文件。前者不要求一定配后者。[#128](https://github.com/verl-project/uni-agent/pull/128)已有具体配方使用工具镜像；[#235 的合入改动](https://github.com/verl-project/uni-agent/commit/1622670bf156c0c11bb1a7317e4eb1f3c3fc7680)把这种需求做成共享接口，并迁移原来的 mini-SWE 配置。

**为什么这样做。** 隔离和复用的动机来自 **PR 作者说明**：工具依赖不属于 benchmark 任务环境；独立挂载后，升级工具不必重建每个任务镜像。review 则解释了命令映射的一条边界：同名命令可能已存在。zackcxb [原话](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227799536)：“consider logging a warning when an existing path is to be overwritten, since "a tool in my task image changed" is otherwise hard to debug.” 作者[回复 “added”](https://github.com/verl-project/uni-agent/pull/235#discussion_r4228257209)。这支持的是**覆盖应可察觉**，不是要求所有工具都建立命令链接。

**后来谁复用。** 按主线合入顺序，[#174（OpenClaw）](https://github.com/verl-project/uni-agent/pull/174)在自己的 recipe 配了挂载和命令映射；[#168（Codex SWE）](https://github.com/verl-project/uni-agent/pull/168)也消费了挂载接口。它们的编号较小，但合入晚于 #235；具体 CLI、挂载目录和镜像标签属于使用方，不是框架通用规定。

**今天怎么核对。** 2026-11-18 核对上游 `main@ee49233d`。先看 [`SandboxConfig` 的两个独立字段](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/base.py#L138-L170)，再看 [Modal 挂载后才设置命令路径](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/modal.py#L71-L85)和 [`_setup_executable_paths` 对已有命令的检查与警告](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/base.py#L402-L430)。反例：review [曾问 veFaaS 为何拒绝挂载却接受命令映射](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227824375)，作者[回复 “fixed”](https://github.com/verl-project/uni-agent/pull/235#discussion_r4228258232)；[当前 veFaaS 构造器](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/vefaas.py#L272-L279)对两项非空配置都明确拒绝。共享配置模型不等于所有后端都支持。

同一 PR 的其他决定：[Docker 单独拉取镜像改变超时边界](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227789629)，[作者改用显式默认超时](https://github.com/verl-project/uni-agent/pull/235#discussion_r4228256212)，并不证明进程取消或资源清理；[删除重复构造器测试](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227872452)得到[作者确认](https://github.com/verl-project/uni-agent/pull/235#discussion_r4228261893)，并非不需行为测试；[旧参数清理留给单独 PR](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227896450)。

- example: [`examples/claude_code_swe_task/task_config_claude_code_openyuanrong.yaml`](https://github.com/verl-project/uni-agent/blob/b737924407e89559da910a436e79337d854ae67b/examples/claude_code_swe_task/task_config_claude_code_openyuanrong.yaml#L3) (+11/−12); 历史 diff 节选

````diff
-# mounted at /opt/claude-code. OpenYuanRong prepends its bin directory to the
-# task image's existing PATH.
+# mounted at /opt/claude-code. Its executable is linked to /usr/bin/claude.
````

- test: [`tests/uni_agent/sandbox/test_image_mounts.py`](https://github.com/verl-project/uni-agent/blob/1622670bf156c0c11bb1a7317e4eb1f3c3fc7680/tests/uni_agent/sandbox/test_image_mounts.py#L9) (+212/−0); 历史 diff 节选

````diff
+from uni_agent.sandbox import ImageMount, SandboxConfig, build_sandbox
+    from uni_agent.sandbox import openyuanrong
+    class _Sandbox:
````

- implementation: [`uni_agent/sandbox/base.py`](https://github.com/verl-project/uni-agent/blob/b737924407e89559da910a436e79337d854ae67b/uni_agent/sandbox/base.py#L107) (+95/−9); 历史 diff 节选

````diff
-        description="Max sandbox runtime/lifetime (seconds) before it is killed; used by remote providers.",
+        description="Max sandbox runtime/lifetime in seconds.",
````

## 尚未合入的候选

仅按标题匹配，不代表已合入。快照： 2026-12-01.

- [#363](https://github.com/verl-project/uni-agent/pull/363) [training, sandbox] feat: add partial rollout with sandbox pause and resume

- [#361](https://github.com/verl-project/uni-agent/pull/361) [sandbox] feat: add AgentKit sandbox provider

- [#345](https://github.com/verl-project/uni-agent/pull/345) [sandbox, framework] feat: add AgentEnv sandbox and traffic-split routing

- [#337](https://github.com/verl-project/uni-agent/pull/337) [sandbox] fix: kill the whole E2B process group when a command times out

- [#336](https://github.com/verl-project/uni-agent/pull/336) [sandbox] fix: wait for a successful E2B template build before creating sandboxes

- [#334](https://github.com/verl-project/uni-agent/pull/334) [sandbox] feat: support OpenSandbox sandbox provider

- [#331](https://github.com/verl-project/uni-agent/pull/331) [sandbox, docs] feat: add boxd sandbox provider

- [#330](https://github.com/verl-project/uni-agent/pull/330) [sandbox] feat: add nono local sandbox backend

- [#308](https://github.com/verl-project/uni-agent/pull/308) [sandbox] fix: stop timed-out docker exec commands inside the container

- [#298](https://github.com/verl-project/uni-agent/pull/298) [agents, sandbox, examples] feat: add OpenCode black-box agent, sidecar and SWE-rebench training recipe

- [#294](https://github.com/verl-project/uni-agent/pull/294) [BREAKING][framework, training, sandbox] fix: settle validation with stock verl

- [#276](https://github.com/verl-project/uni-agent/pull/276) [sandbox] feat: add AgentEnv offload-restore demo with 64 MiB pre-restore validation

- [#248](https://github.com/verl-project/uni-agent/pull/248) [framework, sandbox, tasks, tools] feat: report rollout stage durations

- [#238](https://github.com/verl-project/uni-agent/pull/238) [sandbox] feat: discover external provider modules

- [#234](https://github.com/verl-project/uni-agent/pull/234) [sandbox] fix: kill the local exec process group on timeout or cancellation

- [#233](https://github.com/verl-project/uni-agent/pull/233) [sandbox] perf: single-exec snapshot shell and pooled connections for veFaaS

- [#199](https://github.com/verl-project/uni-agent/pull/199) [BREAKING][sandbox] fix: clean up interrupted Docker rollouts and writes

- [#49](https://github.com/verl-project/uni-agent/pull/49) [gui] feat: add GUI agent loop (sandbox-as-environment VLM training)
