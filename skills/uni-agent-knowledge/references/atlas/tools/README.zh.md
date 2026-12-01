# tools: PR 历史

生成入口： `render_history.py`. [English](README.en.md) · [中文](README.zh.md) · [人工审查原文](../../history/tools.md)

第一父提交历史截至 [`be7acb00`](https://github.com/verl-project/uni-agent/tree/be7acb0039dc4302ceb19c1c04cf3c085641d76a). 选择了 5 个路径；17 次主线变更带 PR 编号；本专题有 2 张主卡。

## 近期合入、尚待提炼

只显示最近五个尚未写入卡片的匹配项。改过同一文件能证明有交集，不能证明设计理由。

- 2026-10-01 [#239](https://github.com/verl-project/uni-agent/pull/239) [sandbox] fix: clean up cancelled sandbox startup (#239) · [diff](https://github.com/verl-project/uni-agent/commit/54618af66196e388eb00731edb85330e47d5dd2c)

- 2026-08-25 [#138](https://github.com/verl-project/uni-agent/pull/138) [BREAKING][agents, tasks] feat: refine Claude Code rollouts and add workdir support (#138) · [diff](https://github.com/verl-project/uni-agent/commit/b4b502cd9913ec5f4899a3208fe1d9f03b48c0ad)

- 2026-08-24 [#142](https://github.com/verl-project/uni-agent/pull/142) [examples, sandbox] fix: map SWE parquet images onto OpenYuanrong SWR paths (#142) · [diff](https://github.com/verl-project/uni-agent/commit/eac798589593503924dba0e340c6a6b8f186896e)

- 2026-08-23 [#136](https://github.com/verl-project/uni-agent/pull/136) [docs, sandbox] chore: remove unused app and clarify local sandbox behavior (#136) · [diff](https://github.com/verl-project/uni-agent/commit/603aa6073d67c17ed45c749f814ba7a9975a675e)

- 2026-08-22 [#125](https://github.com/verl-project/uni-agent/pull/125) [sandbox, tasks] feat: map sandbox images at run time via image_map (#125) · [diff](https://github.com/verl-project/uni-agent/commit/f0ba3c05d4795ff342c885433a2e12a7683d774b)

## 实现与测试文件覆盖

| 固定版本路径 | 带编号的变更次数 |
| --- | ---: |
| [`tests/uni_agent/tools/test_edit_file_formatting.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/tests/uni_agent/tools/test_edit_file_formatting.py) | 1 |
| [`uni_agent/sandbox/base.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/sandbox/base.py) | 11 |
| [`uni_agent/tools/base.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/tools/base.py) | 4 |
| [`uni_agent/tools/edit_file.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/tools/edit_file.py) | 4 |
| [`uni_agent/tools/shell.py`](https://github.com/verl-project/uni-agent/blob/be7acb0039dc4302ceb19c1c04cf3c085641d76a/uni_agent/tools/shell.py) | 3 |

## 主线 PR 时间线

按主线从新到旧。旁引表示被人工卡引用；其余路径匹配仅供发现。

| 提交日期 | PR 和主题 | 覆盖 | 本专题变更路径 |
| --- | --- | --- | --- |
| 2026-11-17 | [#325](https://github.com/verl-project/uni-agent/pull/325) [sandbox] fix: chunk large write_file payloads to avoid E2BIG (#325) | 主卡：[tools #325](../tools/README.zh.md#pr-325) | `uni_agent/sandbox/base.py` |
| 2026-11-12 | [#316](https://github.com/verl-project/uni-agent/pull/316) [tools] fix: keep tabs, line endings and the final newline in str_replace_editor edits (#316) | 主卡：[tools #316](../tools/README.zh.md#pr-316) | `tests/uni_agent/tools/test_edit_file_formatting.py`, `uni_agent/tools/edit_file.py` |
| 2026-11-02 | [#280](https://github.com/verl-project/uni-agent/pull/280) [sandbox, framework] feat: support OpenJiuwen agent-dx sandbox (#280) | 被旁引：[architecture #128](../architecture/README.zh.md#pr-128) | `uni_agent/sandbox/base.py` |
| 2026-10-09 | [#235](https://github.com/verl-project/uni-agent/pull/235) [BREAKING][sandbox] feat: support mounted agent runtime images (#235) | 主卡：[sandbox #235](../sandbox/README.zh.md#pr-235) | `uni_agent/sandbox/base.py` |
| 2026-10-01 | [#239](https://github.com/verl-project/uni-agent/pull/239) [sandbox] fix: clean up cancelled sandbox startup (#239) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-08-25 | [#138](https://github.com/verl-project/uni-agent/pull/138) [BREAKING][agents, tasks] feat: refine Claude Code rollouts and add workdir support (#138) | 仅路径命中 | `uni_agent/tools/base.py` |
| 2026-08-24 | [#142](https://github.com/verl-project/uni-agent/pull/142) [examples, sandbox] fix: map SWE parquet images onto OpenYuanrong SWR paths (#142) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-08-23 | [#136](https://github.com/verl-project/uni-agent/pull/136) [docs, sandbox] chore: remove unused app and clarify local sandbox behavior (#136) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-08-22 | [#125](https://github.com/verl-project/uni-agent/pull/125) [sandbox, tasks] feat: map sandbox images at run time via image_map (#125) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-08-13 | [#120](https://github.com/verl-project/uni-agent/pull/120) [tools] fix: align text editor behavior (#120) | 仅路径命中 | `uni_agent/tools/edit_file.py` |
| 2026-08-11 | [#113](https://github.com/verl-project/uni-agent/pull/113) [sandbox] fix: align OpenYuanrong with native SDK command and file APIs (#113) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-08-07 | [#110](https://github.com/verl-project/uni-agent/pull/110) [tasks] feat: support swe bench multiligual (#110) | 仅路径命中 | `uni_agent/sandbox/base.py` |
| 2026-08-04 | [#101](https://github.com/verl-project/uni-agent/pull/101) [gateway, agents] fix: align Gateway tokenization and ReAct tool execution (#101) | 仅路径命中 | `uni_agent/tools/base.py`, `uni_agent/tools/shell.py` |
| 2026-07-28 | [#95](https://github.com/verl-project/uni-agent/pull/95) [tools, examples] refactor: refactor openyuanrong sandbox (#95) | 仅路径命中 | `uni_agent/sandbox/base.py`, `uni_agent/tools/shell.py` |
| 2026-07-21 | [#85](https://github.com/verl-project/uni-agent/pull/85) [BREAKING][core] refactor: centralize distributed session logging (#85) | 仅路径命中 | `uni_agent/tools/edit_file.py` |
| 2026-07-20 | [#83](https://github.com/verl-project/uni-agent/pull/83) [BREAKING][core] refactor: unify agent runtime and training interfaces (#83) | 仅路径命中 | `uni_agent/sandbox/base.py`, `uni_agent/tools/base.py`, `uni_agent/tools/edit_file.py`, `uni_agent/tools/shell.py` |
| 2026-05-24 | [#38](https://github.com/verl-project/uni-agent/pull/38) [deployment,tools] feat: add attached-docker deployment for local lark-cli run (#38) | 仅路径命中 | `uni_agent/tools/base.py` |

## 决策卡与变更摘录

<a name="pr-316"></a>

### [#316](https://github.com/verl-project/uni-agent/pull/316) [tools] fix: keep tabs, line endings and the final newline in str_replace_editor edits

2026-11-12 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/3874e05db2a2fed2113cfc80faa80bd3b936b8d9) · 共变更 2 个文件

**引入了什么。** [#316](https://github.com/verl-project/uni-agent/pull/316) 修正已有的 `str_replace_editor`，没有引入编辑器本身。旧实现展开 tab，并可能改写未编辑行的换行符。合入版保留原文供写回与撤销；匹配时 tab 与空格不再等价，界面显示的逻辑行与磁盘上 LF、CRLF、裸 CR 的编码分开处理。

**为什么这样做。** yyDing1 [请作者确认混合换行和插入行号](https://github.com/verl-project/uni-agent/pull/316#issuecomment-6795471965)，并指出：“The tests now use real files and check the exact bytes after editing and undo.” 工具返回“替换成功”看不出未改区域是否也被重写。[作者确认](https://github.com/verl-project/uni-agent/pull/316#issuecomment-6796340816)：两行且以 CRLF 结尾的文件，可以在第 2 行后插入；并没有可供插入的第 3 行。这里有意改变旧行为。作者报告两份测试文件通过，未运行完整套件。

**后来谁复用。** 从 #316 合入到本次核对的主线提交，未找到能证明另一项改动依赖这一格式约定的 PR。`Sandbox.write_file` 的传输改动也不证明编辑器保留了原格式；不要把二者记成复用。

**今天怎么核对。** 2026-11-20，上游 `main@541ec633`。看 [`_splice`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/tools/edit_file.py#L99-L127) 如何按匹配区域原有顺序复用换行，再看 [`test_replacement_reuses_each_line_ending_inside_mixed_block`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/tools/test_edit_file_formatting.py#L194-L226) 如何检查实际文件。调查撤销，看 [`_undo_edit`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/tools/edit_file.py#L367-L373) 写回保存的文本；不要据此推定创建文件后撤销会删除文件，或写入具有原子性。

- test: [`tests/uni_agent/tools/test_edit_file_formatting.py`](https://github.com/verl-project/uni-agent/blob/3874e05db2a2fed2113cfc80faa80bd3b936b8d9/tests/uni_agent/tools/test_edit_file_formatting.py#L19) (+375/−0); 历史 diff 节选

````diff
+        Toolbox.from_specs([{"name": "str_replace_editor"}], sandbox=sandbox) as tools,
+            result = await tools.call("str_replace_editor", {"path": str(path), "command": command, **arguments})
+async def test_replace_lines_copied_from_numbered_view(editor, tmp_path, ending):
````

- implementation: [`uni_agent/tools/edit_file.py`](https://github.com/verl-project/uni-agent/blob/19e00551738079018956603fb64b05cdb81b35d2/uni_agent/tools/edit_file.py#L91) (+103/−50); 历史 diff 节选

````diff
-def _make_output(file_content: str, file_descriptor: str, init_line: int = 1) -> str:
+def _file_lines(text: str) -> list[str]:
+def _splice(raw: str, start: int, start_line: int, old: str, new: str) -> str:
````

<a name="pr-325"></a>

### [#325](https://github.com/verl-project/uni-agent/pull/325) [sandbox] fix: chunk large write_file payloads to avoid E2BIG

2026-11-17 · **merged** · [变更](https://github.com/verl-project/uni-agent/commit/ee49233df7b817c08643228e3a46a70e1310ea00) · 共变更 2 个文件

**引入了什么。** [#325](https://github.com/verl-project/uni-agent/pull/325) 修改的是基类 `Sandbox.write_file` 的通用后备路径。小内容仍用一条命令；大的 base64 文本分成 48 KiB 的片段暂存到 `/tmp`，再统一解码。限制针对单个进程参数，不是文件大小或文件系统容量。暂存不放目标旁，以免给“已有文件可写”额外加上“父目录也必须可写”的条件。

**为什么这样测。** cjyhjy [核对两个并行改动](https://github.com/verl-project/uni-agent/pull/325#issuecomment-6861633352)后指出：“which selects #305's native stdin override and bypasses their mocked `exec`.” 在 Docker 实例上按常规方式调用同名方法，两项改动合并后会跑到 Docker 专属实现。[作者回复并修改](https://github.com/verl-project/uni-agent/pull/325#issuecomment-6906324410)：三处测试显式调用 `Sandbox.write_file(sandbox, ...)`。跨 PR 验证是 CPU/子进程检查，不是容器内验收。

**后来谁复用。** [#305](https://github.com/verl-project/uni-agent/pull/305) 是并行开发、后来合入的 Docker 专属实现：直接走 stdin，不调用 #325 的分片后备路径。两个 PR 同修写入限制，却不是复用关系。到此次核对的主线，未确认另有合入 PR 明确复用分片写入。

**今天怎么核对。** 2026-11-20，上游 `main@541ec633`。对读 [基类 `Sandbox.write_file`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/base.py#L566-L600) 和 [`DockerSandbox.write_file`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/docker.py#L230-L248)，再看 [后备路径测试](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/sandbox/test_docker_sandbox.py#L452-L503) 的显式基类调用。`finally` 表示尝试清理，不保证取消时清理已完成；[取消时序](https://github.com/verl-project/uni-agent/pull/325#discussion_r4545610419)与[暂存权限](https://github.com/verl-project/uni-agent/pull/325#discussion_r4581661888)是自动审查提出的问题，本卡不把它们写成已修复事实。

- test: [`tests/uni_agent/sandbox/test_docker_sandbox.py`](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/tests/uni_agent/sandbox/test_docker_sandbox.py#L4) (+69/−0); 历史 diff 节选

````diff
+import base64
+import re
````

- implementation: [`uni_agent/sandbox/base.py`](https://github.com/verl-project/uni-agent/blob/ee49233df7b817c08643228e3a46a70e1310ea00/uni_agent/sandbox/base.py#L33) (+36/−5); 历史 diff 节选

````diff
+# Base64 characters per staged write_file chunk. The kernel caps a single argv
+# each chunk well below that even after shell quoting overhead.
+_WRITE_FILE_B64_CHUNK_SIZE = 48 * 1024
````

## 尚未合入的候选

仅按标题匹配，不代表已合入。快照： 2026-12-01.

- [#332](https://github.com/verl-project/uni-agent/pull/332) [gateway, tools] feat: inspect session exports and evaluate diagnostic guidance

- [#327](https://github.com/verl-project/uni-agent/pull/327) [tools] fix: wait for existing apt/dpkg processes in tmux install

- [#269](https://github.com/verl-project/uni-agent/pull/269) [tools] fix: preserve argument names and literal values in function schemas

- [#268](https://github.com/verl-project/uni-agent/pull/268) [tools, agents, tasks] feat: add GUI agent support (screenshots, gui tools, gui task)

- [#248](https://github.com/verl-project/uni-agent/pull/248) [framework, sandbox, tasks, tools] feat: report rollout stage durations

- [#245](https://github.com/verl-project/uni-agent/pull/245) [tools] fix: capture normal shell exit and reopen on the next command
