# 工具历史：编辑内容与传输路径

## #316：编辑一行，为什么要查文件里没编辑的字节？

**引入了什么。** [#316](https://github.com/verl-project/uni-agent/pull/316) 修正已有的 `str_replace_editor`，没有引入编辑器本身。旧实现展开 tab，并可能改写未编辑行的换行符。合入版保留原文供写回与撤销；匹配时 tab 与空格不再等价，界面显示的逻辑行与磁盘上 LF、CRLF、裸 CR 的编码分开处理。

**为什么这样做。** yyDing1 [请作者确认混合换行和插入行号](https://github.com/verl-project/uni-agent/pull/316#issuecomment-6795471965)，并指出：“The tests now use real files and check the exact bytes after editing and undo.” 工具返回“替换成功”看不出未改区域是否也被重写。[作者确认](https://github.com/verl-project/uni-agent/pull/316#issuecomment-6796340816)：两行且以 CRLF 结尾的文件，可以在第 2 行后插入；并没有可供插入的第 3 行。这里有意改变旧行为。作者报告两份测试文件通过，未运行完整套件。

**后来谁复用。** 从 #316 合入到本次核对的主线提交，未找到能证明另一项改动依赖这一格式约定的 PR。`Sandbox.write_file` 的传输改动也不证明编辑器保留了原格式；不要把二者记成复用。

**今天怎么核对。** 2026-11-20，上游 `main@541ec633`。看 [`_splice`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/tools/edit_file.py#L99-L127) 如何按匹配区域原有顺序复用换行，再看 [`test_replacement_reuses_each_line_ending_inside_mixed_block`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/tools/test_edit_file_formatting.py#L194-L226) 如何检查实际文件。调查撤销，看 [`_undo_edit`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/tools/edit_file.py#L367-L373) 写回保存的文本；不要据此推定创建文件后撤销会删除文件，或写入具有原子性。

> EN: Editing a match must preserve the untouched bytes and original line endings. Check a real file after both edit and undo, including mixed line endings and the final newline. A successful tool response alone does not establish this property.

## #325：为什么修好了大文件写入，还要确认测试究竟调了谁？

**引入了什么。** [#325](https://github.com/verl-project/uni-agent/pull/325) 修改的是基类 `Sandbox.write_file` 的通用后备路径。小内容仍用一条命令；大的 base64 文本分成 48 KiB 的片段暂存到 `/tmp`，再统一解码。限制针对单个进程参数，不是文件大小或文件系统容量。暂存不放目标旁，以免给“已有文件可写”额外加上“父目录也必须可写”的条件。

**为什么这样测。** cjyhjy [核对两个并行改动](https://github.com/verl-project/uni-agent/pull/325#issuecomment-6861633352)后指出：“which selects #305's native stdin override and bypasses their mocked `exec`.” 在 Docker 实例上按常规方式调用同名方法，两项改动合并后会跑到 Docker 专属实现。[作者回复并修改](https://github.com/verl-project/uni-agent/pull/325#issuecomment-6906324410)：三处测试显式调用 `Sandbox.write_file(sandbox, ...)`。跨 PR 验证是 CPU/子进程检查，不是容器内验收。

**后来谁复用。** [#305](https://github.com/verl-project/uni-agent/pull/305) 是并行开发、后来合入的 Docker 专属实现：直接走 stdin，不调用 #325 的分片后备路径。两个 PR 同修写入限制，却不是复用关系。到此次核对的主线，未确认另有合入 PR 明确复用分片写入。

**今天怎么核对。** 2026-11-20，上游 `main@541ec633`。对读 [基类 `Sandbox.write_file`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/base.py#L566-L600) 和 [`DockerSandbox.write_file`](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/uni_agent/sandbox/docker.py#L230-L248)，再看 [后备路径测试](https://github.com/verl-project/uni-agent/blob/541ec6335b406debd96c2148ceecab73369ffd76/tests/uni_agent/sandbox/test_docker_sandbox.py#L452-L503) 的显式基类调用。`finally` 表示尝试清理，不保证取消时清理已完成；[取消时序](https://github.com/verl-project/uni-agent/pull/325#discussion_r4545610419)与[暂存权限](https://github.com/verl-project/uni-agent/pull/325#discussion_r4581661888)是自动审查提出的问题，本卡不把它们写成已修复事实。

> EN: Large writes in the generic sandbox fallback split the transfer into bounded chunks. The parallel Docker implementation uses stdin and bypasses the fallback; call the base method explicitly when testing its behavior. Passing one path does not validate the other.
