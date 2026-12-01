# Sandbox 历史：环境传播、工具镜像与启动预算

适用：Agent runtime 镜像、PATH、exec/open_shell、provider 能力和启动超时变更。

两例均已合入。每张卡标明各自核对的源码版本；下面的检查是源码与评审核对，没有重新运行历史环境。

## #170：如何让沙箱找到 sidecar 命令，又不弄丢任务镜像的 PATH？

**引入了什么。** [#170](https://github.com/verl-project/uni-agent/pull/170) 让 Claude Code 使用 OpenYuanRong 上预装的 sidecar 工具，给该 provider 加入可选的 `sandbox_kwargs.add_to_path`。目录由 recipe 指定，provider 在远端执行时前置目录；不是在 Claude Agent 或 Ray 公共模块里写死工具位置。

**为什么这样做。** zackcxb 在 [review](https://github.com/verl-project/uni-agent/pull/170#discussion_r3955142543) 中问：“Could we avoid replacing the task image's entire PATH here?” 替换整条 PATH 会丢掉任务镜像原有的 conda、Node 或 Python。[另一条 review](https://github.com/verl-project/uni-agent/pull/170#discussion_r3955563810)建议让 `open_shell` 与 `_exec` 一致，使用 sandbox 环境作为底层再接受调用方覆盖。[最终合入代码](https://github.com/verl-project/uni-agent/commit/f22f6f6080b3a16ab905a3fc70d8b089c0c6242d)在单次命令和持久 shell 共用 PATH 初始化；不能把评论中的“在 Python 里合并两个 env 字典”写成必用做法。yyDing1 强调的[Ray 环境](https://github.com/verl-project/uni-agent/pull/170#discussion_r3928939741)和[sandbox 启动边界](https://github.com/verl-project/uni-agent/pull/170#discussion_r3928959611)也不是同一个执行层。

**后来谁复用。** [#207（Claude Code SWE 训练 recipe）](https://github.com/verl-project/uni-agent/pull/207) 沿用已有的 `sandbox_kwargs.add_to_path` 配置挂载目录，整理了训练示例；没有新建 provider 接口。`/opt/claude-code/bin` 是这个工具的目录，不能因此变成所有 Agent 的默认值。

**今天怎么核对。** 2026-11-20 核对上游 `main@541ec633`。在 [`OpenyuanrongSandbox.start`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/openyuanrong.py#L184-L194) 看 sandbox 环境从哪里传给 SDK；再对照 [`_path_setup_command` 和 `_exec`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/openyuanrong.py#L300-L328) 与 [`open_shell`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/openyuanrong.py#L229-L244)。前者在每条命令前置目录，后者在持久 shell 建立时执行同一段初始化；都保留远端原 PATH。现有[两个入口的回归用例](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/sandbox/test_openyuanrong_path.py#L61-L88)可作检查点。其他 provider 或 SDK 的实际继承行为须单独验证。

> EN: The provider may prepend a mounted runtime directory without replacing the task image's PATH. Check that a single command and a persistent shell both see the path. This does not assign all environment wiring to one layer or require a hardcoded runtime directory.

## #235：为什么把工具镜像挂进沙箱，而不把依赖装进任务镜像？

**引入了什么。** [#235（mounted agent runtime images）](https://github.com/verl-project/uni-agent/pull/235)引入共享的 `sandbox.image_mounts` 和 `sandbox.executable_paths`。前者把工具镜像挂到指定目录；后者按需把名字指向沙箱内的可执行文件。前者不要求一定配后者。[#128](https://github.com/verl-project/uni-agent/pull/128)已有具体配方使用工具镜像；[#235 的合入改动](https://github.com/verl-project/uni-agent/commit/1622670bf156c0c11bb1a7317e4eb1f3c3fc7680)把这种需求做成共享接口，并迁移原来的 mini-SWE 配置。

**为什么这样做。** 隔离和复用的动机来自 **PR 作者说明**：工具依赖不属于 benchmark 任务环境；独立挂载后，升级工具不必重建每个任务镜像。review 则解释了命令映射的一条边界：同名命令可能已存在。zackcxb [原话](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227799536)：“consider logging a warning when an existing path is to be overwritten, since "a tool in my task image changed" is otherwise hard to debug.” 作者[回复 “added”](https://github.com/verl-project/uni-agent/pull/235#discussion_r4228257209)。这支持的是**覆盖应可察觉**，不是要求所有工具都建立命令链接。

**后来谁复用。** 按主线合入顺序，[#174（OpenClaw）](https://github.com/verl-project/uni-agent/pull/174)在自己的 recipe 配了挂载和命令映射；[#168（Codex SWE）](https://github.com/verl-project/uni-agent/pull/168)也消费了挂载接口。它们的编号较小，但合入晚于 #235；具体 CLI、挂载目录和镜像标签属于使用方，不是框架通用规定。

**今天怎么核对。** 2026-11-18 核对上游 `main@ee49233d`。先看 [`SandboxConfig` 的两个独立字段](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/base.py#L138-L170)，再看 [Modal 挂载后才设置命令路径](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/modal.py#L71-L85)和 [`_setup_executable_paths` 对已有命令的检查与警告](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/base.py#L402-L430)。反例：review [曾问 veFaaS 为何拒绝挂载却接受命令映射](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227824375)，作者[回复 “fixed”](https://github.com/verl-project/uni-agent/pull/235#discussion_r4228258232)；[当前 veFaaS 构造器](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/vefaas.py#L272-L279)对两项非空配置都明确拒绝。共享配置模型不等于所有后端都支持。

同一 PR 的其他决定：[Docker 单独拉取镜像改变超时边界](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227789629)，[作者改用显式默认超时](https://github.com/verl-project/uni-agent/pull/235#discussion_r4228256212)，并不证明进程取消或资源清理；[删除重复构造器测试](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227872452)得到[作者确认](https://github.com/verl-project/uni-agent/pull/235#discussion_r4228261893)，并非不需行为测试；[旧参数清理留给单独 PR](https://github.com/verl-project/uni-agent/pull/235#discussion_r4227896450)。

> EN: Keep reusable tool dependencies outside benchmark task images. Shared image mounts and optional command mappings are distinct; an existing executable may be shadowed. Check the provider implementation and name resolution; a shared config field is not a promise of backend support.
