# OfficeBench 已知评分问题

以下问题在 OfficeBench 快照 b978b808667c32b52ce19a67ce1def1de9ae02b7 和 126 上的实验 20261224_203916_WgF03f 中核实。Uni Agent 使用原始用例和评分函数。评分函数抛出异常时，会话日志会记录异常并返回 0 分。分析结果时应将这类记录与模型产物未通过检查区分开。

## 邮件账号回退访问未赋值变量

以 2-45/1 为例，评分器检查 Bob 的邮箱，要求邮件包含 business、travel、new york 和 meeting。若产物只包含 emails/BOB，评分器找不到精确的 emails/Bob 或 emails/bob，随后进入账号枚举分支。循环在给 email_account 赋值前就读取它，于是抛出异常。

    UnboundLocalError: local variable 'email_account' referenced before assignment

即使 emails/BOB 里有符合要求的邮件，检查也会因异常返回 0 分。邮箱缺失时也会触发相同分支。上一轮会话日志确认有 10 次这类异常。

[原始用例](../dep/OfficeBench/tasks/2-45/subtasks/1.json) · [上游评分函数](https://github.com/zlwang-cs/OfficeBench/blob/b978b808667c32b52ce19a67ce1def1de9ae02b7/utils/evaluate.py#L37-L53)

## Word 文件被当成 Excel 读取

3-82/0 要求把期中考试的前五名写入 data/list.docx。用例先检查该文件存在，随后用两项关键词检查验证应包含和不应包含的姓名。两项检查都把 doc_type 填成了 xlsx，所以评分器会用 openpyxl 打开 Word 文件。

    openpyxl does not support .docx file format

例如，list.docx 已写入 Rachel、Tina、Sam、Bob 和 Carol，评分器仍会在第一项关键词检查抛异常。上一轮有 2 次这类评分异常。

[原始用例](../dep/OfficeBench/tasks/3-82/subtasks/0.json) · [上游文件类型分派](https://github.com/zlwang-cs/OfficeBench/blob/b978b808667c32b52ce19a67ce1def1de9ae02b7/utils/evaluate.py#L55-L70)

## 原始评分入口的 Python 版本

上游 README 的示例环境使用 Python 3.10。直接在该版本运行 evaluation.py 时，构造评分结果目录的 f-string 会触发 SyntaxError，因为表达式和外层字符串用了同一种引号。Python 3.12 支持这种写法。当前集成从 utils/evaluate.py 加载原始检查函数，由 Uni Agent 按用例列出的顺序调用。

[上游安装说明](https://github.com/zlwang-cs/OfficeBench/blob/b978b808667c32b52ce19a67ce1def1de9ae02b7/README.md#setup) · [上游评分入口](https://github.com/zlwang-cs/OfficeBench/blob/b978b808667c32b52ce19a67ce1def1de9ae02b7/evaluation.py#L54-L62)
