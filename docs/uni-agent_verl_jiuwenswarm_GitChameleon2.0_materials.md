# uni-agent_verl_jiuwenswarm GitChameleon 2.0 交流材料

# 0. 训练栈总览（uni-agent + verl + jiuwenswarm + GitChameleon 2.0）

> 本章回答四个问题：这套栈是什么、四层怎么分工、配置在哪一层改、一次 rollout / 一次训练启动分别发生什么。
> 与后文的关系：§1–§8 是 `9e40e302..HEAD` 的**代码级改动**解读，§4 是配方逐项说明，§5 是新增配置字段表，
> §9 是 9 个核心文件的完整 diff，§10 是全栈问题总结。本章不复述 diff，只给全局心智模型。

---

## 0.1 场景总览

一句话：**用 verl 的 V1 异步 trainer 跑 GRPO，把 rollout 换成运行在远程沙箱里的黑盒编程 agent（jiuwenswarm），
让它解 GitChameleon 2.0 的「旧版库 → 新版 API 迁移」题，以隐藏单测是否全过作为 reward。**

当前配方（HEAD）的硬件、模型与数据：

| 项 | 值 |
|---|---|
| 集群 | 2 × Ascend 910B1，共 16 NPU |
| 模型 | Qwen3.5-4B |
| 训练并行 | Megatron-Bridge：TP4 × PP2 × CP2，`use_remove_padding=True`（THD） |
| 推理 | vLLM-Ascend，`GEN_TP=2`，`gpu_memory_utilization=0.55`，`n=4` |
| 数据 | GitChameleon 2.0：328 题，3:1 切分为 243 train / 81 val |
| 沙箱 | `provider: agent_dx`，对应 `source ./env_ray.sh` |
| 任务镜像 | `openyuanrong/gitchameleon:v1.1_v5`（内置 97 个 venv + 329 个隐藏测试） |

```
┌───────────────────────── node (head, 8×NPU) ─────────────────────────┐
│  ray head (GCS :port, dashboard :port)                                          │
│  ┌──────────────┐   ┌───────────────────────┐   ┌────────────────────────────┐  │
│  │ verl V1      │   │ Actor / Ref / Megatron│   │ Rollout (vLLM-Ascend, TP=2)│  │
│  │ main_ppo     │──▶│ 4B, TP4×PP2×CP2       │──▶│ N 个 gateway               │  │
│  │ (GRPO+DAPO)  │◀──│ update_actor          │◀──│ 每个 rollout 会话一条轨迹  │  │
│  └──────────────┘   └───────────────────────┘   └──────────┬─────────────────┘  │
└─────────────────────────────────────────────────────────────┼───────────────────┘
                                                              │ ADX HTTP API
                                    ┌─────────────────────────▼─────────────────┐
                                    │ 沙箱控制面 agent_dx   │
                                    │ 创建 / 执行 / 上传 / 反向隧道              │
                                    └─────────────────────────┬─────────────────┘
                                                              │
┌───────────────────────── node (worker, 8×NPU) ────▼─────────────────┐
│  ray worker（只提供资源，不提交作业）                                          │
│  ┌─────────────────────────── 远程沙箱容器 ────────────────────────────────┐   │
│  │ image: openyuanrong/gitchameleon:v1.1_v5                               │   │
│  │ /app/sample_<id>.py            题目（启动时写入）                        │   │
│  │ /app/output/sample_<id>.py     agent 必须交付的答案                      │   │
│  │ /app/.dataset_venvs/gcham_venv_<key>/   版本锁定解释器（97 个）          │   │
│  │ /opt/jiuwenswarm/bin/run_agent.sh       agent CLI（工具镜像挂载）        │   │
│  │ （启动前删除）hidden_tests / visible_tests / dataset.jsonl / gitchameleon│   │
│  └────────────────────────────────────────────────────────────────────────┘   │
│  agent 通过反向隧道 :port 回调 gateway，走 rollout 的 vLLM 产生 token          │
└────────────────────────────────────────────────────────────────────────────────┘
```

**关键设计：agent 在沙箱里跑，策略推理在 NPU 上跑。** 两者通过「沙箱内反向隧道 + gateway」连接，
所以沙箱只需要能访问 gateway，不需要能访问 NPU；反过来，训练进程也不需要能进沙箱，只通过控制面下发命令。
这条边界决定了后面所有“为什么评分要重放测试”“为什么答案必须落文件”“为什么要删泄漏面”的设计。

---

## 0.2 四层组件分别是什么

| 层 | 目录/位置 | 一句话职责 | 本场景实际使用 |
|---|---|---|---|
| **verl** | 容器 `/verl/verl`（`0.10.0.dev`） | RL 训练循环：rollout 调度、advantage、更新、评测 | V1 async trainer + GRPO/GSPO + DAPO filter |
| **uni-agent** | 本仓库 `uni_agent/` | 把「一个样本」变成「一次可评分的 agent 交互」 | `tasks/gitchameleon` + `agents/jiuwenswarm` + `sandbox/agent_dx` + `framework/` |
| **jiuwenswarm** | 工具镜像，挂载到 `/opt/jiuwenswarm` | 沙箱内的黑盒 coding agent CLI | `bin/run_agent.sh` |
| **GitChameleon 2.0** | `datasets/` + 数据镜像 | 数据集与任务形态（旧库→新 API，版本锁定 venv） | 328 题 / 243+81 切分 / 329 个隐藏测试 |

### 0.2.1 verl（训练框架）

- 入口：`python3 -m verl.trainer.main_ppo --config-name=ppo_megatron_trainer`。
- 使用 **V1 async trainer**：`trainer.use_v1=True`、`trainer.v1.trainer_mode=colocate_async`（训练与 rollout 同节点共享 8 卡），
  配 `transfer_queue.enable=True`。
- 算法：`adv_estimator=grpo`、`policy_loss.loss_mode=gspo`、`use_kl_loss=True / kl_loss_coef=3e-3`、
  `entropy_coeff=0`、`clip_ratio_c=10.0`；动态采样 `algorithm.filter_groups.enable=True`（DAPO：组内 reward 全同则整组丢弃重采样）。
- **rollout 被外包**：`agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter`，
  真正的 agent 循环不在 verl 里。
- **reward 也被外包**：`reward.reward_manager.name=dapo` +
  `reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner`、`name=score_from_runner_result`，
  reward 直接读 `TaskResult`，不二次计算。

### 0.2.2 uni-agent（本仓库：任务 / agent / 沙箱 / 桥）

四个抽象，缺一不可：

| 抽象 | 目录 | 作用 | 本场景文件 |
|---|---|---|---|
| **Task** | `uni_agent/tasks/<name>/` | 一道题怎么准备环境、跑 agent、打分 | `tasks/gitchameleon/{task,reward,preprocess,bootstrap}.py` |
| **Agent** | `uni_agent/agents/<name>/` | agent 是谁（黑盒 CLI / ReAct / SWE-agent） | `agents/jiuwenswarm/agent.py` |
| **Sandbox** | `uni_agent/sandbox/` | 远程容器生命周期（agent_dx / openyuanrong / docker / local） | `sandbox/agent_dx.py` + `sandbox/base.py` |
| **Framework 桥** | `uni_agent/framework/` | 把 Task 塞进 verl 的 rollout/reward | `entry.py`、`task_runner.py`、`framework.py` |

> 本次 38 个提交改动的 9 个核心文件，全部落在 Task / Agent / Framework / Sandbox 基类四处，见 §3。

### 0.2.3 jiuwenswarm（黑盒 agent）

- **不是 Python 库**，而是跑在沙箱里的一个 CLI；工具镜像挂到 `/opt/jiuwenswarm`，入口 `bin/run_agent.sh`。
- 契约（`agents/jiuwenswarm/agent.py`）：
  - prompt 从 **stdin** 进（base64 编码后 `printf` 管进去）；
  - gateway 地址 / model / api_key / project_dir 走 **环境变量**；
  - 结果 JSON 从 **stdout** 出（`{"ok":…, "exit_status":…, "content":…, "messages":[…]}`）。
- 工具调用（bash / 读写文件）全部发生在沙箱内；模型侧看到 `qwen3_coder` 格式的 tool call
  （`TOOL_PARSER=qwen3_coder`，必须与模型 chat template 匹配）。
- 之所以叫“黑盒”：内部循环不可改，宿主只能控制入参/出参；其多轮历史只能靠网关落盘后回读（§3.1.3）。

### 0.2.4 GitChameleon 2.0（数据集 / 任务形态）

- 328 道题，形态是「给定旧版本库的代码，要求改成新版本 API」。
- 每题带一个**版本锁定 venv**（`/app/.dataset_venvs/gcham_venv_<12位key>`）；隐藏测试必须在该 venv 里跑，
  否则新旧 API 差异没有意义。
- **D-variant（论文 Fig.21b）**：agent 编辑 `/app/sample_<id>.py`，把成品另存到 `/app/output/sample_<id>.py`；
  **答案就是这个文件**，不是对话内容（`c7f340c` 之后强制）。
- 评分：`datasets/hidden_tests/test_sample_<id>.py`（329 个，unittest 风格 + 交叉校验）在 `/tmp/hidden_tests`
  里用该题 venv 跑 pytest；`resolved = exit_code == 0`。
- 切分：`gitchameleon_train_3to1.parquet`（243）/ `gitchameleon_val_3to1.parquet`（81），按库分层、互斥。

---

## 0.3 配置介绍与如何配置

配置**由外到内分三层**，改错层是最常见的故障源：

| 层 | 文件 | 管什么 | 典型改动 |
|---|---|---|---|
| 1. 集群/资源 | `ray_start.sh`、`worker_start.sh`、`env_ray*.sh` | head/worker 角色、NPU 资源、端口、控制面凭据、batch/lr/并行/超时 | `ACTOR_LR`、`N`、`MAX_CONCURRENT_SESSIONS`、`TRAIN_TP/PP/CP` |
| 2. Hydra / verl | `examples/jiuwenswarm_GitChameleon2.0/run_train.sh` | 模型/数据路径、rollout 参数、agent 桥、reward 桥、runtime_env 注入 | `MODEL_PATH`、`MAX_ASSISTANT_TURNS`、`REMOVE_PADDING`、`KL_LOSS_COEF` |
| 3. 任务定义 | `examples/jiuwenswarm_GitChameleon2.0/task_config_gitchameleon.yaml` | provider、镜像、沙箱规格、prompt、答案路径、watchdog、reward 形状 | `provider`、`solutions_rel_dir`、`stop_on_answer_stall`、`prompt_template` |
| （旁路）数据 | `uni_agent/tasks/gitchameleon/preprocess.py` + `datasets/build_split_3to1.py` | parquet 内容（metadata、venv_key、hidden_test、starter） | 换题集/切分/加字段 |

### 0.3.1 第一层：`ray_start.sh` 及其环境文件

| 变量 | 当前默认 | 说明 |
|---|---|---|
| `MASTER_ADDR` | xxxx | 只有 IP 等于它的节点提交作业，其它节点只 join |
| `NODE_IP` | `hostname -I` 首个 | `--net=host`，用 LAN 地址判断角色 |
| `SANDBOX_NAME_PREFIX` | `qwen3.5-4b-gch-` | 控制台区分实验 |
| `TRAIN_BATCH_SIZE` / `PPO_MINI_BATCH_SIZE` | `32` / `16` | 每步 prompt 数 / PPO 小批 |
| `N` | `4` | 每题 rollout 数 |
| `ACTOR_LR` | `5e-7` | 学习率 |
| `LOSS_AGG_MODE` | `seq-mean-token-mean` | 见 §10.7 |
| `FILTER_GROUPS` | `true` | DAPO 动态采样 |
| `MAX_CONCURRENT_SESSIONS` | `128` | 同时存活的沙箱数 |
| `TRAIN_TP/PP/CP` | `4/2/2` | Megatron 并行 |
| `GEN_TP` | `2` | vLLM TP |
| `ROLLOUT_GPU_MEM_UTIL` | `0.55` | 同机有邻居容器时 0.7 会 OOM |
| `PROMPT_LENGTH` / `RESPONSE_LENGTH` | `24576 / 24576` | 上下文预算 |
| `TEST_FREQ` / `TOTAL_EPOCHS` | `5` / `40` | 验证频率 / 轮数 |

这些变量最终以 `VAR=... bash run_train.sh ... algorithm.filter_groups.enable=true` 形式下传。

### 0.3.2 第二层：`run_train.sh`

把环境变量翻译成 `main_ppo` 命令行。最关键的不是超参，而是**四行桥接**：

```bash
+actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter
+actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.framework.task_runner.run_task
+actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task
+actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path=<TASK_CONFIG>
```

含义：verl 不再自己跑 agent loop，而是把每个样本作为一次 Ray task 交给 `run_task`；
`dispatch_mode=ray_task` 是能开 128 并发会话的前提。

另外三组必须理解的点：

- `data.return_raw_chat=True`：**原始 chat 原样传给 agent**，不走 tokenizer 模板。
- `reward.custom_reward_function.path=pkg://uni_agent.framework.task_runner`：reward 从 TaskResult 取。
- `ray_kwargs.ray_init.runtime_env.env_vars.*`：`ray job submit` 的 driver 不继承 shell 环境，
  `ADX_*`、`SANDBOX_NAME_PREFIX`、`GLOO_SOCKET_IFNAME`、`GC_REWARD_LOG_DIR` 等必须逐条写进这里（§10.11）。

### 0.3.3 第三层：`task_config_gitchameleon.yaml`

逐字段值与踩坑见 **§4.2**，这里只记“三个必须一致”：

1. `provider` ↔ 启动前 source 的 `env_ray*.sh`（agent_dx ↔ `env_ray.sh`）。
2. `solutions_rel_dir` / `sample_dir` ↔ `prompt_template` 里写死的路径。
3. `agent.tool_script` ↔ 工具镜像里 `run_agent.sh` 的实际路径（`/opt/jiuwenswarm/bin/run_agent.sh`）。

### 0.3.4 怎么改配置（决策表）

| 想改什么 | 改哪里 | 要不要重生成 parquet |
|---|---|---|
| prompt 措辞 | yaml 的 `prompt_template` | **不要**：运行时渲染，`prompt_template` 不参与序列化 |
| 学习率 / batch / n / loss 归一化 | 启动命令的环境变量（`ACTOR_LR=… bash ray_start.sh`） | 不要 |
| 换沙箱控制面 | `source env_ray_openyuanrong.sh` + yaml `provider: openyuanrong` | 不要 |
| 换题集 / 切分 | `datasets/build_split_3to1.py` 重生成 parquet + 改 `TRAIN_DATA/VAL_DATA` | **要** |
| 加/改评分逻辑 | `uni_agent/tasks/gitchameleon/reward.py` | 不要 |
| 加一条启动前清理 | `task.py` 的 `run()` 预检段 | 不要 |
| 开关 watchdog | yaml `stop_on_answer_stall` | 不要 |

---

## 0.4 单次 rollout 的代码调用时序

一条 rollout = 一道题 × 一个 rollout 槽。从 verl 发起到 reward 回来：

```mermaid
sequenceDiagram
  participant T as verl Trainer (V1)
  participant A as AgentFrameworkRolloutAdapter
  participant W as AgentFrameworkWorker (Ray actor)
  participant G as Gateway (N 个, 转发到 vLLM)
  participant R as run_task (Ray task)
  participant K as GitChameleonTask
  participant S as Sandbox (agent_dx)
  participant J as jiuwenswarm CLI (沙箱内)
  participant RW as compute_reward

  T->>A: generate_sequences(prompts)
  A->>W: generate_sequences(prompts)
  W->>G: 建会话 / 分配 tunnel 端口
  W->>R: dispatch_mode=ray_task 起 run_task(session, tools_kwargs, raw_prompt)
  R->>R: TaskConfigResolver.resolve(yaml + 样本 + 运行时 model 绑定)
  R->>K: get_task(task).run()
  K->>S: build_sandbox() → create(image, kwargs)
  K->>S: ensure_runtime()（当前 false，跳过上传）
  K->>S: mkdir -p /app/output；write_file /app/sample_<id>.py
  K->>S: rm -rf hidden_tests / visible_tests / dataset.jsonl / gitchameleon
  K->>S: _prepare_agent_python_env（PATH 前置该题 venv/bin）
  opt stop_on_answer_stall=true
    K->>K: create_task(_watch_answer_file)
  end
  K->>J: exec_shell(run_agent.sh) ← prompt(base64 stdin) + gateway(env)
  loop agent 内部多轮
    J->>G: HTTP /v1/chat/completions（经隧道 127.0.0.1:38197）
    G-->>J: tool call / 文本
  end
  J-->>K: stdout JSON（ok / exit_status / content）
  K->>S: read_file /app/output/sample_<id>.py（重试 3 次；失败回退就地修改的 starter）
  K->>S: read_cli_session_history（~/.jiuwenswarm/.../history.jsonl）
  K->>RW: compute_reward(metadata, sandbox, agent_trace)
  RW->>S: rm -rf /tmp/hidden_tests；write 测试 + 答案
  RW->>S: <venv>/bin/python -m pytest /tmp/hidden_tests
  RW-->>K: resolved / test_pass_ratio / shaped_reward / hidden_test_source
  K-->>R: TaskResult(reward=shaped, accuracy=resolved, metrics)
  R-->>W: TaskResult
  W->>W: score_from_runner_result → verl DataProto
  W-->>T: 轨迹 + token 级 logprob
```

**四个容易忽略的点：**

1. **`dispatch_mode=ray_task`**：每个样本一次 Ray task，不是 driver 串行跑，所以能开上百并发会话。
2. **`raw_prompt` 覆盖 Task prompt**：`run_task` 里 `sample_config["prompt"] = raw_prompt`，
   以 verl 从 parquet 读到的 chat 为准；而 parquet 里的 `prompt` 序列化后是 `None`，
   真正的 prompt 由 yaml 模板在运行时渲染（所以改 prompt 不用重造数据）。
3. **`tools_kwargs["task"]` 自包含**：带整份 Task Config + metadata（`example_id`、`venv_key`、`hidden_test`、
   `sample_file_content`），打分不需要回读 parquet。
4. **`_global_steps` / `_partition_id`** 由框架注入 metadata，决定 reward 落到 `step_<N>/` 以及 train/val 标记。

> 与 §2 的区别：§2 是 `task.py` 内部的代码级链路（含 38 个提交新增的 watchdog / CLI 历史 / 清理），
> 本节是跨进程的栈级时序。

---

## 0.5 训练启动调用时序

```mermaid
sequenceDiagram
  participant H as 人 (head 节点)
  participant RS as ray_start.sh / worker_start.sh
  participant RC as Ray 集群
  participant RT as run_train.sh
  participant MP as main_ppo (verl V1)
  participant NPU as 16×NPU (actor/ref/rollout)

  H->>RS: source env_ray.sh && ACTOR_LR=… bash ray_start.sh
  RS->>RS: 判定角色：NODE_IP == MASTER_ADDR ?
  alt 是 head
    RS->>RC: ray start --head --port $port --resources '{"NPU":8}'
  else 是 worker
    RS->>RC: ray start --address=$ip:$port（然后 exit）
  end
  RS->>RT: 带 20+ 环境变量执行 run_train.sh
  RT->>RT: 拼 MAIN_CMD（Hydra 参数 + runtime_env），等 ray status 出现 Active
  RT->>RC: ray job submit --no-wait -- python -m verl.trainer.main_ppo …
  RC->>MP: 起 driver
  MP->>RC: ray.init(runtime_env=…)
  MP->>NPU: 建 placement group，起 Actor / Ref / Rollout worker
  MP->>MP: val_before_train=True → 先跑一次 81 题验证（step_0）
  loop 每个 training step
    MP->>NPU: rollout（N=4/题，并发 128 会话）
    MP->>MP: 组内算 GRPO advantage（filter_groups 可能丢弃整组）
    MP->>NPU: update_actor（Megatron TP4×PP2×CP2）
    MP->>NPU: 每 4 step 同步权重到 vLLM（async 模式）
    MP->>MP: test_freq=5 → 验证并写 TensorBoard/日志
  end
```

实际执行的三条命令（35 = head / 36 = worker）：

```bash
# 1) head（35）：先确保 head 存在
docker exec gitchameleon bash -c 'cd /home/uniagent && source ./env_ray.sh \
  && ray start --head --port $ip --dashboard-host=$ip --dashboard-port=$dashboard_port \
     --dashboard-agent-listen-port=52366 --dashboard-agent-grpc-port=$grpc_port \
     --metrics-export-port=$ip --node-ip-address=$ip$ \
     --resources="{\"NPU\": 8}" --disable-usage-stats'

# 2) worker（36）：只 join
N=4 ACTOR_LR=1e-06 bash worker_start.sh

# 3) 提交（35）
ACTOR_LR=1e-06 LOSS_AGG_MODE=token-mean FILTER_GROUPS=true \
SANDBOX_NAME_PREFIX=qwen3.5-4b-gch- bash ray_start.sh
```

启动后自检三件事：

```bash
ray status --address=$ip:$port | grep NPU        # 期望 X/16.0
ray job list --address=$ip:$port                # status=RUNNING
ls run_logs/<RUN_ID>/step_0/session-* | wc -l         # 81 个验证会话
```

更完整的启动脚本细节（`ray_start.sh` 199 行、`worker_start.sh` 113 行）不在本文范围，
本文只保证：看到 `step_0` 有 81 个 session、`ray status` 显示 16 NPU，即启动链路正常。

---

## 1. 代码级变更总表

```
 .gitignore                                          |   9 +
 examples/jiuwenswarm_GitChameleon2.0/run_train.sh   | 175 ++++++++++-----
 examples/jiuwenswarm_GitChameleon2.0/task_config_gitchameleon.yaml | 87 +++++----
 examples/jiuwenswarm_swe_task/task_config_jiuwenswarm.yaml |   4 +-
 uni_agent/agents/jiuwenswarm/agent.py               |  54 ++++++
 uni_agent/framework/framework.py                    | 199 ++++++++++++++++++-
 uni_agent/framework/task_runner.py                  |  14 ++
 uni_agent/sandbox/base.py                           |  10 +-
 uni_agent/tasks/gitchameleon/bootstrap.py           | 178 +++++++++++++++++
 uni_agent/tasks/gitchameleon/preprocess.py          | 158 +++++++++++---
 uni_agent/tasks/gitchameleon/reward.py              | 415 ++++++++++++++++++++++++---
 uni_agent/tasks/gitchameleon/task.py                | 698 ++++++++++++++++++++++++++++++++++++++---
 uni_agent/tools/shell.py                            |  10 +-
```

`examples/` 另有 4 个新增脚本、2 个删除配置（见 §4）。

---

## 2. 一次 rollout 的代码级链路

```
run_train.sh
  └─ verl.trainer.main_ppo（PPO + Megatron，ray job）
      └─ TaskConfigResolver.resolve(task_config_gitchameleon.yaml)
          └─ GitChameleonTask.run()                              # task.py
              ├─ self.build_sandbox()                            # sandbox/base.py: create_with_retry
              ├─ bootstrap.ensure_runtime(sandbox, sample, cfg)  # bootstrap.py
              ├─ mkdir -p <sample_dir>/<solutions_rel_dir>
              ├─ sandbox.write_file("/app/sample_<id>.py", sample_file_content)
              ├─ rm -rf /app/{hidden_tests,visible_tests,dataset.jsonl,gitchameleon}
              ├─ self._prepare_agent_python_env(agent, sandbox, sample, cfg)
              ├─ asyncio.create_task(self._watch_answer_file(...))
              ├─ agent.run()                                     # jiuwenswarm CLI
              ├─ sandbox.read_file("<solutions_dir>/sample_<id>.py")   # 3 次重试
              ├─ read_cli_session_history(sandbox)               # ~/.jiuwenswarm/.../history.jsonl
              └─ compute_reward(...)                             # reward.py
                   ├─ extract_code(answer) → _pick_final_block
                   ├─ 暂存 datasets/hidden_tests/test_sample_<id>.py → /tmp/hidden_tests
                   ├─ <venv>/bin/python -m pytest -q /tmp/hidden_tests
                   ├─ parse_pytest_counts → shaped_reward
                   └─ dump_reward_record → <GC_REWARD_LOG_DIR>/step_<N>/<eid>.{json,trajectory.json}

framework.py（GatewayAgentFramework）
  ├─ render_trajectory_transcript() → <session>/<stem>_transcript.txt
  ├─ _train_response_cap 截断 responses / response_mask / logprobs
  ├─ tools_kwargs["_global_steps"] / ["_partition_id"] → task_runner.py → metadata
  └─ TaskResult(reward=shaped_reward, accuracy=resolved)
```

---

## 3. 核心代码详细修改（`uni_agent/`）

### 3.1 `uni_agent/tasks/gitchameleon/task.py`（+698 / −14）

#### 3.1.1 新增 import

```python
+import asyncio
+import contextlib
 import json
 import logging
+import shlex
+import time
+from types import SimpleNamespace

 from pydantic import Field
```

`contextlib` 用于 watchdog 取消时的 `suppress`，`SimpleNamespace` 用于“watchdog 杀掉 CLI 后伪造 AgentResult”。

#### 3.1.2 答案探针：`_answer_probe_cmd()`

watchdog 每轮在沙箱里执行；输出三态：文件不存在 `MISSING`、语法错误 `BAD`、否则输出 md5。

```python
def _answer_probe_cmd(solution_path: str, python_bin: str) -> str:
    """Shell snippet printing MISSING / BAD / <md5> for the saved answer file."""
    py = shlex.quote(python_bin)
    path = shlex.quote(solution_path)
    check = "'import ast,sys;ast.parse(open(sys.argv[1],\"rb\").read())'"
    return (
        f"P={path}\n"
        'if [ ! -f "$P" ]; then echo MISSING; exit 0; fi\n'
        f"if {py} -c {check} \"$P\" >/dev/null 2>&1; "
        'then md5sum "$P" | cut -d" " -f1; else echo BAD; fi\n'
    )
```

要点：用样本 venv 的 python 做 `ast.parse`，因此“能解析”与 reward 的语法前提一致；md5 保证“内容不变”判定是字节级。

#### 3.1.3 CLI 历史回读（黑盒 transcript 补齐）

背景（代码注释原文）：`jiuwenswarm --mode code.normal --json` 只返回 `{"ok","content","error"}`，
所以改造前每个 `<step>/<id>.trajectory.json` 只有一条 `user` 消息。网关会把真实多轮写到沙箱磁盘：

```
${JIUWENSWARM_DATA_DIR:-$HOME/.jiuwenswarm}/agent/sessions/<sid>/history.jsonl
（旧版本：history.json，或 sessions/ 而非 agent/sessions/）
```

**探测命令**（节选，完整实现还包含 `LS:` 目录清单）：

```python
def _cli_history_probe_cmd() -> str:
    return r"""
ROOT="${JIUWENSWARM_DATA_DIR:-$HOME/.jiuwenswarm}"
for cand in "$ROOT/agent/sessions" "$ROOT/sessions"; do
  if [ -d "$cand" ]; then ROOT_SESS="$cand"; break; fi
done
if [ -z "${ROOT_SESS:-}" ]; then echo "NOHIST no-sessions-dir"; exit 0; fi
S=$(ls -1dt "$ROOT_SESS"/*/ 2>/dev/null | head -1)
echo "SESSDIR:${S}"
echo "LS:$(ls -1 "${S}" 2>/dev/null | tr '\\n' ' ')"
for f in history.jsonl history.json; do
  if [ -f "${S}${f}" ]; then echo "FILE:${f}"; head -c 4194304 "${S}${f}"; exit 0; fi
done
for f in .logs/full.log logs/full.log; do
  if [ -f "${S}${f}" ]; then echo "FILE:${f}"; head -c 4194304 "${S}${f}"; exit 0; fi
done
F=$(ls -1t "${S}"*.jsonl "${S}"*.json "${S}"*/*.jsonl "${S}"*/*.json 2>/dev/null | head -1)
if [ -n "${F}" ]; then echo "FILE:${F}"; head -c 4194304 "${F}"; exit 0; fi
echo "NOFILE"
"""
```

**解析与扁平化**：

```python
def _flatten_history_record(rec: object, out: list[dict]) -> None:
    if isinstance(rec, list):
        for item in rec: _flatten_history_record(item, out)
        return
    if not isinstance(rec, dict): return
    role = rec.get("role")
    if isinstance(role, str) and role in {"system", "user", "assistant", "tool"}:
        content = rec.get("content")
        if content is None:
            content = rec.get("text") or rec.get("message") or ""
        msg = {"role": role,
               "content": content if isinstance(content, str)
                          else json.dumps(content, ensure_ascii=False)[:20000]}
        if rec.get("tool_calls"): msg["tool_calls"] = rec["tool_calls"]
        if rec.get("name"):       msg["name"] = rec["name"]
        out.append(msg); return
    for key in ("message", "messages", "payload", "data", "item", "event", "content"):
        if key in rec: _flatten_history_record(rec[key], out)
```

```python
def parse_cli_history(raw: str, filename: str) -> list[dict]:
    messages: list[dict] = []
    if filename.endswith(".jsonl"):
        for line in raw.splitlines():
            line = line.strip()
            if not line: continue
            try: rec = json.loads(line)
            except Exception: continue          # 跳过坏行
            _flatten_history_record(rec, messages)
    else:
        try: data = json.loads(raw)
        except Exception: return []
        _flatten_history_record(data, messages)
    return messages


def _truncate_tool_payloads(messages, limit: int = 4000):
    # 每条 message 正文截到 4000 字符，避免 trajectory.json 失控
```

**入口与诊断字段**：

```python
async def read_cli_session_history(sandbox, logger_=logger) -> tuple[list[dict], dict]:
    info: dict = {"cli_history": "unavailable"}
    try:
        res = await sandbox.exec_shell(_cli_history_probe_cmd(), timeout=120.0)
    except Exception as exc:
        info["cli_history"] = f"probe-error: {exc}"
        return [], info
    ...
    info.update({
        "cli_history": "ok" if messages else "empty",
        "cli_history_file": filename,
        "cli_history_session_dir": session_dir,
        "cli_history_bytes": len(body),
        "cli_history_messages": len(messages),
        "cli_history_session_listing": dir_listing,
    })
    if not messages:
        info["cli_history_raw_head"] = body[:4000]   # 解析失败留样本，便于离线看格式
        return [], info
    return _truncate_tool_payloads(messages), info
```

`info["cli_history"]` 的取值集合：`unavailable` / `probe-error: ...` / `NOHIST ...` / `no-history-file` /
`ok` / `empty`。排障时先看这个字段，再看 `cli_history_raw_head`。

#### 3.1.4 `GitChameleonTaskConfig` 新增字段

完整 16 个字段见 §5；这里给三组代表性定义：

```python
    stop_on_answer_stall: bool = Field(
        default=True,
        description="Kill the agent once the saved answer parses and has not changed for "
        "`answer_stall_seconds` ... (run 1208_1402: 12-36% of rollouts, up to 250 identical tool calls).",
    )
    answer_stall_seconds: float = Field(default=240.0)
    answer_poll_seconds: float = Field(default=20.0)

    bootstrap_sandbox_runtime: bool = Field(default=False)
    data_root: str | None = Field(default=None)
    pyenv_versions_root: str | None = Field(default=None)
    pyenv_version_dirs: dict[str, str] = Field(
        default_factory=lambda: {"3.7": "3.7.17", "3.9": "3.9.19", "3.10": "3.10.14"}
    )
    use_dataset_venv: bool = Field(default=True)
    sandbox_venv_root: str = Field(default="/app/.dataset_venvs")
    sandbox_pyenv_root: str = Field(default="/root/.pyenv/versions")
    compat_libs_local_dir: str | None = Field(default=None)
    sandbox_compat_libs_root: str = Field(default="/app/.dataset_compat_libs")

    stub_baseline_path: str | None = Field(default=None)
    reward_alpha: float = Field(default=0.5)
    sample_dir: str = Field(default="/app")
    solutions_rel_dir: str = Field(default="output")
```

#### 3.1.5 `_prepare_agent_python_env()`：把 agent 的 python 指到数据集 venv

```python
    async def _prepare_agent_python_env(self, agent, sandbox, sample, cfg) -> None:
        venv_key = str(sample.get("venv_key") or "")
        if not venv_key:
            return

        if cfg.use_dataset_venv and hasattr(agent.config, "venv_path"):
            venv_dir = f"{cfg.sandbox_venv_root}/gcham_venv_{venv_key}"
            probe = await sandbox.exec_shell(
                f"test -x {venv_dir}/bin/python3 && echo yes || echo no", timeout=30)
            if "yes" in (probe.stdout or ""):
                agent.config.venv_path = venv_dir
                if getattr(agent.config, "conda_env_path", None):
                    agent.config.conda_env_path = None      # 镜像里没有该 conda env
            else:
                logger.warning("dataset venv for %s not found at %s; ...")
        # 兜底：如果 agent 用的是 stateful_shell 工具，则直接改工具 env_vars
        try:
            resp = await sandbox.exec_shell('printf %s "$PATH"', timeout=30)
            default_path = (resp.stdout or "").strip()
            venv_bin = f"{cfg.sandbox_venv_root}/gcham_venv_{venv_key}/bin"
            env = {"PATH": f"{venv_bin}:{default_path}" if default_path else venv_bin}
            if cfg.bootstrap_sandbox_runtime:
                env["LD_LIBRARY_PATH"] = cfg.sandbox_compat_libs_root
            env.setdefault("PIP_NO_INDEX", "1")
            env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
            env.setdefault("PIP_NO_CACHE_DIR", "1")
            patched = False
            for tool in getattr(agent.config, "tools", None) or []:
                if isinstance(tool, dict) and tool.get("name") == "stateful_shell":
                    tool.setdefault("env_vars", {}).update(env)
                    patched = True
            ...
        except Exception as exc:
            logger.warning("could not prepare agent python env: %s", exc)
```

原因（代码注释里的实测）：镜像自带的 python 没有 numpy/scipy/torch，agent 用 `python3` 自测会
`ModuleNotFoundError`，随后 `pip install` 在无网沙箱里烧掉 300s tool timeout（1203_0906：44/100 episode，
54/100 ModuleNotFoundError）。两条通路都覆盖：黑盒 CLI 走 `agent.config.venv_path`（进程 env），
react 工具走 `env_vars`。

#### 3.1.6 `_watch_answer_file()`：post-answer 死循环切除

```python
    async def _watch_answer_file(self, sandbox, solution_path, python_bin, cfg, state=None) -> bool:
        probe = _answer_probe_cmd(solution_path, python_bin)
        last_hash, since = None, None
        while True:
            await asyncio.sleep(max(1.0, float(cfg.answer_poll_seconds)))
            try:
                res = await sandbox.exec_shell(probe, timeout=45)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("answer watchdog probe failed: %s", exc)
                continue
            lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
            verdict = lines[-1] if lines else "MISSING"
            if verdict in ("MISSING", "BAD"):
                last_hash, since = None, None
                continue
            now = time.monotonic()
            if verdict != last_hash:
                last_hash, since = verdict, now
                continue
            if since is not None and now - since >= float(cfg.answer_stall_seconds):
                # Flag first: agent.run 可能立刻抛异常，调用方必须知道是“故意停的”
                if state is not None:
                    state["killed"] = True
                kill_cmd = (
                    "P=$(cat /tmp/.uni_agent.pid 2>/dev/null); "
                    "if [ -n \"$P\" ]; then pkill -TERM -P \"$P\" 2>/dev/null; "
                    "sleep 1; kill -TERM \"$P\" 2>/dev/null; "
                    "else pkill -TERM -f '[r]un_agent.sh' 2>/dev/null; "
                    "pkill -TERM -f '[j]iuwenswarm' 2>/dev/null; fi; "
                    "echo KILL_SENT"
                )
                try:
                    await sandbox.exec_shell(kill_cmd, timeout=45)
                except Exception as exc:
                    logger.warning("could not stop the agent: %s", exc)
                return True
```

三个易踩点，都是回归修出来的：

1. **先置 flag 再 kill**（`1209_0843` 有 33 个 session 因为竞态被 abort）。
2. **只杀 wrapper 的子进程**（`/tmp/.uni_agent.pid` 由 agent.py 写入），不再 `pkill -f run_agent.sh` 全量匹配——
   早期 `pkill -f` 会连带杀掉 ADX 用来回传结果的 shell（`792f4fc`）；`f13a871` 才改成按 pid。
3. **kill 后 `agent.run()` 抛异常不算失败**，见 3.1.7。

#### 3.1.7 `run()` 主流程改动

**(a) 启动前清理泄漏面**

```python
            for exposed_path in (
                "/app/hidden_tests",       # 评分测试，agent 能读 -> 1211_0726 学到 cat/unittest（0%→44%）
                "/app/visible_tests",      # 每样本 assert 规格 -> 1214_1445 审计（47.8% rollout 会读）
                "/app/dataset.jsonl",      # 每行含 solution + test -> 1215_1200（读到者 resolve 70% vs 54%）
                "/app/gitchameleon",       # 评分 harness 源码（eval_sample.py）
            ):
                try:
                    await sandbox.exec_shell(f"rm -rf {exposed_path}", timeout=30)
                    logger.info("removed %s from the sandbox before the agent starts", exposed_path)
                except Exception as exc:
                    logger.warning("could not remove %s ...", exposed_path, exc)
```

**(b) D-variant 答案只认文件**

```python
                if isinstance(sample_file, str) and sample_file.strip():
                    solution_path = f"{solutions_dir}/sample_{example_id}.py"
                    for _attempt in range(1, 4):                 # ADX 数据面抖动，读回重试 3 次
                        try:
                            raw = await sandbox.read_file(solution_path)
                            submission = raw.decode("utf-8", errors="replace")
                            break
                        except Exception as exc:
                            if _attempt >= 3 or not _is_transient_upload_error(exc):
                                break
                            await asyncio.sleep(2 * _attempt)
                    if not str(submission).strip():
                        # 0b) 模型可能在 starter 上就地修改：只有“确实改了”才接受
                        starter_path = f"{cfg.sample_dir}/sample_{example_id}.py"
                        edited = (await sandbox.read_file(starter_path)).decode("utf-8", "replace")
                        if edited.strip() and edited.strip() != str(sample_file).strip():
                            submission = edited
                # 反 dump：不再接受 output["submission"] / 最后一条文本 / 最后一个代码块
                if not str(submission).strip():
                    logger.warning("answer rejected for %s: no solution file written ...")
                sample = {**sample, "answer": submission,
                          "answer_source": ("file" if str(submission).strip() else "none")}
```

**(c) watchdog 与 agent 异常的竞态处理**

```python
                try:
                    agent_result = await agent.run()  # 实际是构建好的调用
                except Exception as exc:
                    ...
                    if watchdog is not None:
                        if watchdog.done() and not watchdog.cancelled() and watchdog.exception() is None:
                            stopped_by_watchdog = bool(watchdog.result())
                        watchdog.cancel()
                        with contextlib.suppress(...):
                            await watchdog
                    stopped_by_watchdog = stopped_by_watchdog or bool(watchdog_state["killed"])
                    if not stopped_by_watchdog:
                        raise
                    logger.warning("agent run raised after the watchdog stop (%s); scoring the saved answer anyway",
                                   agent_run_error)
                    agent_result = SimpleNamespace(
                        finished=True,
                        info={"termination_reason": "answer_watchdog"},
                        transcript=list(messages),
                    )
                finished = bool(agent_result.finished) or stopped_by_watchdog
```

**(d) CLI 历史合并进 agent_trace**

```python
                cli_messages, cli_info = await read_cli_session_history(sandbox)
                transcript = list(getattr(agent_result, "transcript", None) or [])
                trace_messages = cli_messages or transcript          # 优先用真实多轮
                agent_trace = {
                    "finished": getattr(agent_result, "finished", None),
                    "info": {k: info.get(k) for k in
                             ("steps", "num_tool_calls", "timeouts", "errors",
                              "total_tokens", "termination_reason") if k in info},
                    "messages": trace_messages,
                    "cli_history": cli_info,
                }
```

**(e) 返回给训练器的信号**

```python
            metrics = {
                "agent_finished": float(bool(finished)),
                "delivered": float(delivered),       # 答案非空且 != starter
                "pass1": float(bool(result.get("resolved"))),
                "answer_watchdog_stop": float(bool(stopped_by_watchdog)),
            }
            for source in ("metadata", "local", "sandbox", "missing"):
                metrics[f"hidden_test_from_{source}"] = float(hidden_test_source == source)

            shaped = result.get("shaped_reward")
            train_reward = float(shaped) if shaped is not None else float(result["resolved"])
            return TaskResult(
                reward=train_reward,                 # 训练用稠密塑形奖励
                accuracy=float(result["resolved"]),   # 评测仍用二值 resolved
                finished=finished,
                extra_info=result,
            )
```

`metrics.hidden_test_from_sandbox = 1` 是**红旗**：说明仓库内副本没读到、退化到了镜像副本。

---

### 3.2 `uni_agent/tasks/gitchameleon/reward.py`（+415 / −17）

#### 3.2.1 答案抽取改为“最后一个有效代码块”

```python
_PLACEHOLDER_MARKERS = (
    "[Your code here", "[Additional code", "[Your solution here",
    "TODO", "# ...",
)

def _pick_final_block(text: str, pattern: str) -> str | None:
    blocks = [m.group(1) for m in re.finditer(pattern, text, re.DOTALL)]
    if not blocks: return None
    real = [b for b in blocks if not any(m in b for m in _PLACEHOLDER_MARKERS)]
    pool = real or blocks
    last = pool[-1]
    longest = max(pool, key=lambda b: len(b.strip()))
    # 最后一个块若不到最大块的一半，视为碎片，退回最长块
    if len(last.strip()) >= 0.5 * len(longest.strip()):
        return last
    return longest


def extract_code(text: str) -> str:
    block = _pick_final_block(text, r"```python\n(.*?)```")
    if block is not None: return block
    block = _pick_final_block(text, r"```(?:[a-zA-Z0-9_+\-]*)\n(.*?)```")
    if block is not None: return block
    return textwrap.dedent(text)
```

依据（注释中的实测）：652 个训练 session 里 94.6% 的答案含多个代码块，取第一个块导致 48% 假阴性
（最后一块其实能过隐藏测试）。

#### 3.2.2 塑形奖励

```python
def parse_pytest_counts(output: str | None) -> tuple[int, int]:
    passed = failed = 0
    for num, kind in re.findall(r"(\d+) (failed|passed|error|errors)", output or ""):
        n = int(num)
        if kind == "passed": passed += n
        else:               failed += n
    return passed, passed + failed


@functools.lru_cache(maxsize=4)
def load_stub_baseline(path: str) -> dict:
    # {example_id: {"passed": int, "total": int}}，未修改 starter 已通过的测试
    try:
        with open(path, encoding="utf-8") as f: return json.load(f)
    except Exception as exc:
        logger.warning("could not load stub baseline %s: %s", path, exc)
        return {}


def shaped_reward(*, passed, total, stub_passed=0, stub_total=0, alpha=0.5) -> float:
    if total <= 0: return 0.0
    p_ratio = passed / total
    s_ratio = (stub_passed / stub_total) if stub_total > 0 else 0.0
    span = 1.0 - min(max(s_ratio, 0.0), 1.0)
    ratio = 0.0 if span <= 1e-9 else (p_ratio - s_ratio) / span
    ratio = min(max(ratio, 0.0), 1.0)
    full = 1.0 if passed >= total and total > 0 else 0.0
    return float(alpha * ratio + (1.0 - alpha) * full)
```

公式：`ratio = clamp((p/n − s/n) / (1 − s/n), 0, 1)`，`reward = α·ratio + (1−α)·1[p==n]`。
`s` 是未修改 starter 的基线，“什么都不做”得 0；`resolved` 仍是评测指标。

#### 3.2.3 隐藏测试来源与隔离

```python
DEFAULT_LOCAL_HIDDEN_TESTS_DIR = str(
    Path(__file__).resolve().parents[3] / "datasets" / "hidden_tests"
)

    hidden_tests_dir = "/tmp/hidden_tests"
    hidden_test = metadata.get("hidden_test")
    hidden_test_source = "metadata" if hidden_test else ""
    local_path = Path(os.environ.get("GCHAM_HIDDEN_TESTS_DIR",
                                     DEFAULT_LOCAL_HIDDEN_TESTS_DIR)) / f"test_sample_{example_id}.py"
    if not hidden_test and local_path.is_file():
        hidden_test = local_path.read_text(encoding="utf-8", errors="replace")
        hidden_test_source = "local"
    if not hidden_test:
        # deprecated 兜底：镜像内 /app/hidden_tests（agent 本可读，task.py 已删）
        hidden_test = (await sandbox.read_file(
            f"/app/hidden_tests/test_sample_{example_id}.py")).decode("utf-8", "replace")
        hidden_test_source = "sandbox"
```

打分前强制重建 staging 目录，避免同一沙箱里上一轮的残留被 pytest 收集：

```python
    await sandbox.exec_shell(f"rm -rf {quoted_dir} && mkdir -p {quoted_dir}", timeout=30)
    await sandbox.write_file(f"{hidden_tests_dir}/sample_{example_id}.py", code)
    await sandbox.write_file(f"{hidden_tests_dir}/test_sample_{example_id}.py", hidden_test)

    ld_prefix = ""
    if compat_libs_dir:
        ld_prefix = ("LD_LIBRARY_PATH=" + shlex.quote(compat_libs_dir)
                     + '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ')
    resp = await sandbox.exec_shell(
        f"{ld_prefix}{venv_python} -m pytest --disable-warnings -q {hidden_tests_dir}",
        workdir="/tmp", timeout=eval_timeout,
    )
    output = (resp.stdout or "") + (resp.stderr or "")   # 合并 stderr，保留 collection error
    result["resolved"] = resp.exit_code == 0
```

`compat_libs_dir` 用 bash 的 `${VAR:+:$VAR}` 默认值形式拼接，不是 Python f-string，避免把 `{` 逃逸掉。

#### 3.2.4 reward dump

```python
def dump_reward_record(*, metadata, code, output, exit_code, eval_report,
                       resolved, prompt=None, agent_trace=None) -> str | None:
    root = os.environ.get("GC_REWARD_LOG_DIR")
    if not root: return None
    step = metadata.get("global_steps")
    step_dir = f"step_{int(step)}" if step is not None else "step_None"
    out_dir = os.path.join(root, step_dir)
    # 1) 全量轨迹 side-car
    if agent_trace:
        traj_path = os.path.join(out_dir, f"{example_id}.trajectory.json")
        ...  # tmp + os.replace 原子写
    # 2) 汇总记录
    record = {
        "example_id": ..., "global_steps": ..., "partition_id": ...,
        "prompt": prompt if prompt is not None else metadata.get("prompt"),
        "metadata_answer": metadata.get("answer", ""),
        "extracted_code": code, "output": output, "exit_code": exit_code,
        "eval_report": eval_report, "resolved": bool(resolved),
        "test_passed": ..., "test_total": ..., "test_pass_ratio": ...,
        "stub_passed": ..., "stub_total": ..., "shaped_reward": ...,
        "hidden_test_source": ...,
        "agent_trace": _compact_agent_trace(agent_trace),   # 每条 content 截 2000 字符
    }
```

`_compact_agent_trace()` 每轮保留 `role / content / reasoning_content / tool_calls(name, arguments) /
tool_call_id / name`，分别截 2000/1500 字符；完整版本在 `.trajectory.json`。

---

### 3.3 `uni_agent/tasks/gitchameleon/bootstrap.py`（新增 +178）

**幂等 + 可重试**的上传器：

```python
_UPLOAD_MAX_ATTEMPTS = 3

def _is_transient_upload_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = ("http 502", "http 503", "http 504", "502", "503", "504",
               "connection error", "connection reset", "connection refused",
               "timed out", "timeout", "proxyerror", "gateway time-out", "bad gateway")
    return any(m in text for m in markers)

async def _upload(sandbox, local_path, remote_path, label) -> float:
    last_exc, delay = None, 5.0
    for attempt in range(1, _UPLOAD_MAX_ATTEMPTS + 1):
        try:
            await sandbox.upload(local_path, remote_path)
            return elapsed
        except Exception as exc:
            if attempt >= _UPLOAD_MAX_ATTEMPTS or not _is_transient_upload_error(exc):
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)
```

**主流程**（`ensure_runtime`，非致命）：

```python
async def ensure_runtime(sandbox, metadata, cfg) -> dict[str, float]:
    timings = {}
    if not cfg.bootstrap_sandbox_runtime:
        return timings
    venv_key = str(metadata.get("venv_key") or "")
    python_version = str(metadata.get("python_version") or "")

    # 1) venv：存在则跳过，否则 <data_root>/.dataset_venvs/gcham_venv_<key>
    if await _exists(sandbox, f"{remote_venv}/bin/python"):
        ...
    else:
        timings["venv_seconds"] = await _upload(sandbox, local_venv, remote_venv, "venv")

    # 2) pyenv 前缀：venv 解释器是 --copies 的 pyenv build，没有它会缺 libpythonX.Y.so
    pyenv_dir = cfg.pyenv_version_dirs.get(python_version)
    marker = f"{remote_pyenv}/lib/python{python_version}"
    ...
    timings["pyenv_seconds"] = await _upload(sandbox, local_pyenv, remote_pyenv, "pyenv runtime")

    # 3) Ubuntu 20.04 兼容库（22.04 基座缺 libffi.so.7 / libssl.so.1.1 / libcrypto.so.1.1）
    if cfg.compat_libs_local_dir:
        timings["compat_libs_seconds"] = await _upload(
            sandbox, cfg.compat_libs_local_dir, cfg.sandbox_compat_libs_root, "compat libs")
```

实测（注释）：172 MB venv ≈ 3s，2 GB venv ≈ 20s，pyenv ≈ 3s，每个沙箱一次。
失败只 warning，不中断 episode。

---

### 3.4 `uni_agent/tasks/gitchameleon/preprocess.py`（+158 / −6）

**D-variant starter 模板**（与论文 Fig.21b / `prompt_ai_coding.py` 对齐）：

```python
FILE_TMPL_PROB = (
    "# Complete using the following libraries and/or extra dependencies and their versions:\n"
    "# problem statement: {problem}\n"
    "# library: {library}\n"
    "# version: {version}\n"
    "# extra_dependencies: {extra_dependencies}\n"
    "{starting_code}"
)
FILE_TMPL_NOPROB = ( ... 去掉 problem 行 ... )   # 论文 Table 3 的 ablation


def comment_block(text: str) -> str:
    lines = (text or "").strip().splitlines() or [""]
    return "\n# ".join(lines)     # 多行 problem 的续行也注释掉，否则 starter 无法 parse


def build_sample_file_content(row: dict, include_problem: bool = True) -> str:
    tmpl = FILE_TMPL_PROB if include_problem else FILE_TMPL_NOPROB
    return tmpl.format(
        problem=comment_block(row.get("problem")),
        library=row.get("library", ""),
        version=row.get("version", ""),
        extra_dependencies=(row.get("additional_dependencies") or "none"),
        starting_code=row.get("starting_code", ""),
    ) + "\n"
```

`venv_key` 是 preprocess 与 reward 的**唯一耦合点**：

```python
def generate_venv_cache_key(python_version, library, version, extra_deps) -> str:
    key_string = "-".join([python_version, library, version, extra_deps])
    return hashlib.sha256(key_string.encode("utf-8")).hexdigest()[0:12]
```

每行写出的 metadata（节选）：

```python
        metadata = {
            "example_id": example_id, "library": library, "version": version,
            "python_version": python_version, "problem": row["problem"],
            "starting_code": row["starting_code"], "solution": row["solution"], "test": row["test"],
            "additional_dependencies": extra_deps,
            "venv_key": venv_key,
            "hidden_test": hidden_test,                  # 2KB/个，随行下发，不依赖 mount
            "reference_answer": reference_answers.get(example_id, ""),
            "sample_file_content": sample_file,           # D-variant starter 内容
            "sample_variant": "prob" if include_problem else "no-prob",
        }
        task_config = {"name": "gitchameleon",
                       "sandbox": {"image": f"gitchameleon/gcham_venv_{venv_key}"},
                       "metadata": metadata}
        samples.append({"data_source": "GitChameleon2.0",
                        "prompt": [{"role": "user", "content": user_content}],
                        "extra_info": {"tools_kwargs": {"task": task_config}}})
```

`hidden_test` 内嵌在行里是有意设计：远程 provider 看不到宿主文件系统；reward 只在缺失时才回退沙箱路径。

---

### 3.5 `uni_agent/framework/framework.py`（+199 / −3）

#### 3.5.1 逐轮 transcript 渲染

```python
_TRANSCRIPT_MAX_CHARS = 200_000

def _mask_runs(mask: list[int]) -> list[tuple[int, int, int]]:
    runs, start = [], 0
    for i in range(1, len(mask) + 1):
        if i == len(mask) or mask[i] != mask[start]:
            runs.append((int(mask[start]), start, i)); start = i
    return runs


def render_trajectory_transcript(trajectories, tokenizer, *, session_id=None,
                                 include_prompt=True, max_chars=_TRANSCRIPT_MAX_CHARS) -> str:
    for idx, traj in enumerate(trajectories):
        prompt_ids   = list(getattr(traj, "prompt_ids", None) or [])
        response_ids = list(getattr(traj, "response_ids", None) or [])
        mask         = list(getattr(traj, "response_mask", None) or [])
        # 1) rollout 头：session / turns / prompt tok / response tok / finished / reward
        # 2) [prompt] 解码
        # 3) 按 mask run 分块：
        #      mask==1 -> [turn i/N | assistant | X tok]
        #      mask==0 -> [context i/M | observation | X tok]
        ...
    doc = "\n\n".join(chunks)
    if len(doc) > max_chars:
        doc = doc[:max_chars] + f"\n\n... [transcript truncated, {len(doc)-max_chars} chars dropped]"
    return doc
```

关键点：`response_mask` 区分“模型生成的 token”和“工具观察/下一轮脚手架”，按 run 切分才能还原真实轮次；
无 mask 时退化为整段解码。

#### 3.5.2 训练侧 response cap

```python
        # Must match data.max_response_length.
        # Agent 模式不会自动截断：超长多轮 episode 会把整个 batch pad 到 65536 token，
        # megatron loss 退化（NaN / grad_norm 恒 0，val pass@1 29% -> 2%）。
        cfg_resp = None
        if rollout_config:
            cfg_resp = rollout_config.get("max_response_length") or rollout_config.get("response_length")
        try:
            self._train_response_cap = int(cfg_resp) if cfg_resp else None
        except (TypeError, ValueError):
            self._train_response_cap = None
```

```python
        cap = getattr(self, "_train_response_cap", None)
        if cap and cap > 0 and responses.numel() > cap:
            logger.warning("truncating over-long trajectory response %d -> %d tokens (uid=%s, step=%s)", ...)
            responses = responses[:cap]
            source_response_mask = source_response_mask[:cap]
            if trajectory.response_logprobs is not None:
                trajectory.response_logprobs = trajectory.response_logprobs[:cap]
```

奖励不受影响：reward 看的是 agent 存下来的文件，不是这些 token。

#### 3.5.3 可诊断性与透传

```python
        if stats["num_success_outputs"] == 0 and stats["failure_reasons"]:
            logger.error("all rollouts failed; reasons (first 5): %s", stats["failure_reasons"][:5])
```

```python
        tools_kwargs["_global_steps"] = global_steps
        tools_kwargs["_partition_id"] = sample_fields.get("_partition_id", "train")
```

```python
                    sample_fields={**self._extract_sample_fields(...),
                                   "_partition_id": partition_id},
```

rollout 层面：单个 prompt 失败只记 `failure_reasons` 并继续其他 prompt；**第一个**失败额外打完整 traceback
（`4d793e0`，之前只有计数，无法定位）。

#### 3.5.4 落盘 transcript

```python
            doc = render_trajectory_transcript(trajectories, tokenizer, session_id=session_id)
            (run_dir / f"{stem}_transcript.txt").write_text(doc, encoding="utf-8")
        except Exception as exc:
            logger.warning("could not write %s/%s_transcript.txt: %s", session_id, stem, exc)
```

---

### 3.6 `uni_agent/framework/task_runner.py`（+14）

完整 diff：

```python
     sample_config = dict(sample_config)
     sample_config["prompt"] = raw_prompt
 
+    # Framework-injected runtime context (see GatewayAgentFramework): the trainer's
+    # global step and the train/val partition, used by tasks to record per-step
+    # artifacts (e.g. GitChameleon's reward dump). Never leave them at the top
+    # level (unknown TaskConfig keys are forbidden) -- carry them on metadata.
+    if isinstance(tools_kwargs, dict):
+        step = tools_kwargs.get("_global_steps")
+        partition = tools_kwargs.get("_partition_id")
+        if isinstance(sample_config.get("metadata"), dict):
+            sample_config["metadata"] = dict(sample_config["metadata"])
+            if step is not None:
+                sample_config["metadata"]["global_steps"] = int(step)
+            if partition is not None:
+                sample_config["metadata"]["partition_id"] = str(partition)
```

原因：`TaskConfig` 禁止未知顶层键（pydantic 严格模式），只能塞进 `metadata`；否则会直接配置校验失败。

---

### 3.7 `uni_agent/sandbox/base.py`（+10 / −1）

完整 diff：

```python
+import random
...
         retry = max(1, retry)
+        # Remote providers (agent_dx) lose sandbox-create calls to transient
+        # control-plane 5xx bursts; SANDBOX_START_RETRIES lets a deployment widen
+        # the retry budget without touching call sites.
+        retry_env = _env_number("SANDBOX_START_RETRIES", 0)
+        if retry_env > 0:
+            retry = max(retry, int(retry_env))
         last_exc: BaseException | None = None
         for attempt in range(1, retry + 1):
             ...
             if attempt < retry:
-                await asyncio.sleep(2 * attempt)
+                # Jitter so concurrent sessions do not retry in lock-step against
+                # an already struggling control plane.
+                await asyncio.sleep(2 * attempt + random.uniform(0, 2))
```

---

### 3.8 `uni_agent/agents/jiuwenswarm/agent.py`（+54）

**(a) 函数签名与 venv/pip 环境**

```python
 def build_agent_command(
     ..., conda_env_path: str | None = None,
+    venv_path: str | None = None,
+    pip_no_index: bool = True,
 ) -> str:
```

```python
+    venv_vars = ""
+    if venv_path:
+        env_dir = PurePosixPath(venv_path)
+        venv_vars = (
+            f"VIRTUAL_ENV={shlex.quote(str(env_dir))} "
+            f"PATH={shlex.quote(str(env_dir / 'bin'))}:$PATH "
+        )
+    pip_vars = (
+        "PIP_NO_INDEX=1 PIP_RETRIES=0 PIP_TIMEOUT=5 "
+        if pip_no_index else ""
+    )
     run_agent_env = (
         f"HOME={_SANDBOX_HOME} "
         + conda_env_vars
+        + venv_vars
+        + pip_vars
         + f"JWS_API_BASE=... "
     )
```

`run_agent.sh` 会把 tool 镜像的 bin 追加到 PATH 之后，所以 venv 仍然优先。

**(b) 记录 wrapper pid，供 watchdog 精准 kill**

```python
     "unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy; "
+    "echo $$ > /tmp/.uni_agent.pid; "
     f"printf %s {shlex.quote(task_b64)} | base64 -d | "
     f"env {run_agent_env} bash {shlex.quote(tool_script)}"
```

**(c) `submission` 别名（关键 bug fix）**

```python
                 if "ok" in parsed:
                     parsed.setdefault("exit_status", "ok" if parsed.get("ok") else "error")
+                    # CLI 把最终回答放在 "content"；gitchameleon task 读 "submission"。
+                    # 没有这个别名时 reward 永远拿到空程序 -> 所有 rollout reward=0，
+                    # GRPO 永远零方差。
+                    if not parsed.get("submission"):
+                        parsed["submission"] = parsed.get("content") or ""
                     return parsed
```

**(d) AgentConfig 字段**

```python
+    venv_path: str | None = Field(
+        default=None,
+        description="In-sandbox virtualenv to activate around the launch ... "
+        "/app/.dataset_venvs/gcham_venv_<key> ...",
+    )
+    pip_no_index: bool = Field(
+        default=True,
+        description="Export PIP_NO_INDEX/PIP_RETRIES=0/PIP_TIMEOUT=5 so a pip install "
+        "fails in seconds inside the network-isolated sandbox ...",
+    )
```

调用处：

```python
         result = await sandbox.exec_shell(agent_cmd, timeout=cfg.run_timeout, workdir=project_dir)
```

（`venv_path=cfg.venv_path, pip_no_index=cfg.pip_no_index` 传入 `build_agent_command`。）

---

### 3.9 `uni_agent/tools/shell.py`（+3 / −7）

完整 diff：

```python
     async def start(self) -> None:
         # tmux backs the channel; install it on first use if the image lacks it.
+        # patched: short-circuit straight to error when tmux is missing so the
+        # PlainShell fallback engages without a 300s apt retry inside the sandbox.
         if (await self.backend.exec(["tmux", "-V"])).exit_code != 0:
-            res = await self.backend.exec_shell(_INSTALL_TMUX, timeout=300.0)
-            if (await self.backend.exec(["tmux", "-V"])).exit_code != 0:
-                raise RuntimeError(
-                    "tmux is not available and could not be installed in the "
-                    f"sandbox (installer exit {res.exit_code}): "
-                    f"{(res.stderr or '').strip()[:500]}"
-                )
+            raise RuntimeError("tmux is not available in the sandbox image")
         await self.backend.exec(["mkdir", "-p", self._dir])
```

---

## 4. 配方与训练配置详细修改（`examples/`）

### 4.1 `examples/jiuwenswarm_GitChameleon2.0/run_train.sh`（+175 / −30）

#### 4.1.1 默认值变化（逐项 before → after）

| 参数 | before | after (HEAD) | 代码注释里的原因 |
|---|---|---|---|
| `MODEL_PATH` | `~/models/Qwen3.5-9B` | `~/models/Qwen3.5-4B` | 9B 在昇腾上多次 OOM/调参失败，转 4B |
| `TRAIN_DATA` / `VAL_DATA` | `.../gitchameleon.parquet` | `.../gitchameleon_{train,val}_3to1.parquet` | 3:1 切分，val 与 train 分离 |
| `USE_KL_LOSS` | `False` | `True` | 抗熵坍塌/复读（1207_0822 step3-4：p90 20→167 轮） |
| `KL_LOSS_COEF` | `0.0` | `3e-3` | 同上；ref model 自动启用，多一份 4B |
| `ENTROPY_COEFF` | 无 | `0` | 弱奖励下熵项独占梯度 → 均匀策略（1207_1246） |
| `MAX_NUM_SEQS` | 无 | `64` | 新增，rollout 并发序列 |
| `MAX_CONCURRENT_SESSIONS` | `256` | `128` | openyuanrong 256 时调度失败（p50 87s，32% error） |
| `MAX_ASSISTANT_TURNS` | 新增（此前 300） | `150` | p50 12–14 轮；300 会让“提交仪式”循环到预算耗尽 |
| `REMOVE_PADDING` | 硬编码 `False` | `${REMOVE_PADDING:-True}` | CP>1 必须 THD，否则 verl 拒绝 |
| `trajectory_selection` | 自定义 select function（path/name） | `${TRAJECTORY_SELECTION:-longest}` | 简化配置，去掉自定义函数加载 |
| `ACTOR/INFER_PPO_MAX_TOKEN_LEN` | `(prompt+response)/CP` | 可被 `ACTOR_MAX_TOKEN_LEN` 覆盖 | CP=1 时 36k token → 35GiB logits OOM |
| `AGENT_LOG_DIR` | `/home/${USER}/...` | `/home/${USER:-root}/...` | `docker exec` 没有 `$USER` |
| `NCCL_P2P_DISABLE` 等 | 保留 | 保留 | — |
| `ADX_*` | 部分无默认 | 全部给默认（TLS=1、attempts=6、create timeout=600） | `set -u` 下未定义会直接退出 |

对应代码：

```bash
MODEL_PATH="${MODEL_PATH:-${HOME}/models/Qwen3.5-4B}"
TRAIN_DATA="${TRAIN_DATA:-/home/uniagent/datasets/gitchameleon_train_3to1.parquet}"
VAL_DATA="${VAL_DATA:-/home/uniagent/datasets/gitchameleon_val_3to1.parquet}"

USE_KL_LOSS="${USE_KL_LOSS:-True}"
KL_LOSS_COEF="${KL_LOSS_COEF:-3e-3}"
ENTROPY_COEFF="${ENTROPY_COEFF:-0}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_CONCURRENT_SESSIONS="${MAX_CONCURRENT_SESSIONS:-128}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-150}"
REMOVE_PADDING="${REMOVE_PADDING:-True}"
TRAJECTORY_SELECTION="${TRAJECTORY_SELECTION:-longest}"
```

#### 4.1.2 远程沙箱环境变量：必须走 `ray_init.runtime_env`

```bash
# `ray job submit` 的 driver 由集群侧 Job Agent 启动，不继承提交 shell 的环境；
# 因此 ADX_* / OPENYUANRONG_* 必须逐条写进 runtime_env，export 无效。
ADX_SERVER_ADDRESS="${ADX_SERVER_ADDRESS:-}"
ADX_TOKEN="${ADX_TOKEN:-}"
ADX_TLS="${ADX_TLS:-1}"
ADX_GATEWAY_ADDRESS="${ADX_GATEWAY_ADDRESS:-}"
ADX_GATEWAY_TLS="${ADX_GATEWAY_TLS:-1}"
ADX_TLS_VERIFY="${ADX_TLS_VERIFY:-0}"
ADX_TUNNEL_SSL_VERIFY="${ADX_TUNNEL_SSL_VERIFY:-0}"
ADX_ENVIRONMENT_CREATE_TIMEOUT="${ADX_ENVIRONMENT_CREATE_TIMEOUT:-600}"
ADX_REQUEST_MAX_ATTEMPTS="${ADX_REQUEST_MAX_ATTEMPTS:-6}"
SANDBOX_START_RETRIES="${SANDBOX_START_RETRIES:-3}"
GC_REWARD_LOG_DIR="${GC_REWARD_LOG_DIR:-}"

OPENYUANRONG_GATEWAY_ADDRESS="${OPENYUANRONG_GATEWAY_ADDRESS:-}"
OPENYUANRONG_GATEWAY_TLS="${OPENYUANRONG_GATEWAY_TLS:-0}"
OPENYUANRONG_TLS_VERIFY="${OPENYUANRONG_TLS_VERIFY:-0}"
OPENYUANRONG_TUNNEL_SSL_VERIFY="${OPENYUANRONG_TUNNEL_SSL_VERIFY:-0}"
USE_OPENYUANRONG_SDK="${USE_OPENYUANRONG_SDK:-1}"
```

下发列表（节选，实际 30+ 条）：

```bash
    "+ray_kwargs.ray_init.runtime_env.env_vars.ADX_SERVER_ADDRESS=\"${ADX_SERVER_ADDRESS}\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.ADX_TOKEN=\"${ADX_TOKEN}\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.ADX_GATEWAY_ADDRESS=\"${ADX_GATEWAY_ADDRESS}\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.GC_REWARD_LOG_DIR=\"${GC_REWARD_LOG_DIR}\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.SANDBOX_START_RETRIES=\"${SANDBOX_START_RETRIES}\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.CUDA_HOME=\"${CUDA_HOME:-}\""   # NPU-only 主机上未定义
    # 下面 4 个不显式下发时，双机 gloo/TP 选错网卡，weight sync 1800s 超时
    "+ray_kwargs.ray_init.runtime_env.env_vars.GLOO_SOCKET_IFNAME=\"${GLOO_SOCKET_IFNAME:-}\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.TP_SOCKET_IFNAME=\"${TP_SOCKET_IFNAME:-}\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_SOCKET_IFNAME=\"${HCCL_SOCKET_IFNAME:-}\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_CONNECT_TIMEOUT=\"${HCCL_CONNECT_TIMEOUT:-}\""
    "+ray_kwargs.ray_init.runtime_env.env_vars.HCCL_EXEC_TIMEOUT=\"${HCCL_EXEC_TIMEOUT:-}\""
```

#### 4.1.3 代理清理与 Ray head 就绪等待

```bash
# 沙箱 provider 调内网端点（如 7.227.36.105），代理会让所有 actor 继承 http(s)_proxy，
# 创建沙箱直接 httpx.ProxyError: 504。
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY 2>/dev/null || true

if ! timeout "${RAY_STATUS_TIMEOUT}" ray status &>/dev/null; then
    ray start --head --resources="{\"NPU\": ${TOTAL_GPUS}}" --disable-usage-stats
    # ray start --head 返回时 GCS 可能还没开始接受连接，ray.init(address=auto) 会
    # 报 "Could not find any running Ray instance"。等 Active。
    for _ in $(seq 1 "${RAY_START_WAIT_ITERATIONS:-60}"); do
        if timeout 10 ray status 2>&1 | grep -q "Active:"; then
            echo "Ray head is ready."; break
        fi
        sleep 2
    done
fi
```

#### 4.1.4 训练超参中的关键 hunk

```bash
    # CP>1 时 Megatron-Bridge 会自动打开 calculate_per_token_loss；
    # 静态 BSHD 路径用含 padding 的 B*S 归一化 MoE aux loss，而梯度按真实 token 数除，
    # verl 直接拒绝：ValueError: calculate_per_token_loss=True requires use_remove_padding=True
    actor_rollout_ref.model.use_remove_padding=${REMOVE_PADDING}

    # CP=1 时 (prompt+response)/CP = 36k，fp32 logits over 248320 vocab 需 ~35GiB：
    #   NPU out of memory. Tried to allocate 35.07 GiB
    ACTOR_PPO_MAX_TOKEN_LEN="${ACTOR_MAX_TOKEN_LEN:-$(( (PROMPT_LENGTH + RESPONSE_LENGTH) / TRAIN_CP ))}"
    INFER_PPO_MAX_TOKEN_LEN="${INFER_MAX_TOKEN_LEN:-$(( (PROMPT_LENGTH + RESPONSE_LENGTH) / TRAIN_CP ))}"
```

```bash
    ++actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS}   # ++ 强制新增
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${MAX_ASSISTANT_TURNS}
    "+actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection=${TRAJECTORY_SELECTION}"
    actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS}
    actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF}
```

以及驱动层：`RAY_DRIVER_RETRIES=4`、`RAY_DRIVER_RETRY_DELAY=10`，解决本地 submit 与刚启动 GCS 的竞态。

---

### 4.2 `examples/jiuwenswarm_GitChameleon2.0/task_config_gitchameleon.yaml`（+87 / −39）

#### 4.2.1 provider / 镜像 / image_map（完整块）

```yaml
- name: gitchameleon
  stop_on_answer_stall: false
  sandbox:
    # 两个控制面不通用：agent_dx 网关对 openyuanrong SDK 路由返回 HTTP 404 route not found。
    # 这里的 provider 必须与启动前 source 的 env 文件一致。
    provider: agent_dx
    runtime_timeout: 7200
    image: &gc_image "ip:port/openyuanrong/gitchameleon:v1.1_v5"
    image_map:
      - from: "gitchameleon/**"      # 原为 gitchameleon/gcham_venv_** -> 华为云 SWR
        to: *gc_image                # 数据镜像已内置全部 venv，收敛为单标签
    image_mounts:                    # 原为 mounts: [{target, image_url}]
      - image: ip:port/openyuanrong/jiuwenswarm-tool:20261128-0.2.6-v13_bullseye
        mount_path: /opt/jiuwenswarm
    sandbox_kwargs: &gitchameleon_kwargs
      proxy_port: 38197
      cpu: 2000
      memory: 4096
      cpu_limit: 8000
      mem_limit: 12288
      create_timeout: 600      # SDK 默认 90s，冷节点解压 97 个 venv 会超时
      schedule_timeout: 120
  bootstrap_sandbox_runtime: false
  sample_dir: /app
  solutions_rel_dir: output
  agent:
    name: jiuwenswarm
    run_timeout: 7200
    tool_script: /opt/jiuwenswarm/bin/run_agent.sh
```

镜像注释里的硬约束（原文摘录）：

- `v1.1` 是 Nydus 镜像，集群无法挂载；`v1.1_v5` 是 OCI 副本。sandbox 启动 ~3s，`/app` 内含 97 个
  version-locked venv、329 个 hidden tests。
- tool sidecar 必须是 `20261128-0.2.6-v13_bullseye`（Debian bullseye / glibc 2.31）。旧 tag 的
  `cryptography` wheel 需要 GLIBC 2.33，focal 沙箱导入失败，`run_agent.sh` 在 660s 网关超时后 exit 3。
- `ip:port` 只是控制面，不是可拉取 registry（`dial tcp ...: i/o timeout`）。

#### 4.2.2 D-variant 路径与 prompt

```yaml
  # task.py 用 solutions_rel_dir 同时构造 mkdir 目标和读回路径；
  # 只有 prompt 告诉模型写哪里。三者必须一致。
  # 2026-12-05：prompt 写 /app/output，而这里还是 jiuwenswarm
  #   -> 252/256 session 读回 404，reward 崩塌。
  sample_dir: /app
  solutions_rel_dir: output
  prompt_template: &gitchameleon_jiuwenswarm_prompt_adx
    - role: user
      content: |-
        Solve /app/sample_{example_id}.py in this folder then subsequently save your solution as a py file with the same name to /app/output/sample_{example_id}.py that just completes the starting code provided in the sample and uses the instructions written in the comments at the start of the file.
```

旧 prompt（被替换）要求 “repository at /workspace … run visible tests … Do not commit”，与 D-variant 不兼容。

#### 4.2.3 其他取值

- `stop_on_answer_stall: false`（代码默认 true，`3e4b290` 关闭）。
- `bootstrap_sandbox_runtime: false`（镜像自带运行时）。
- `conda_env_path` 被删（`/opt/miniconda3/envs/testbed` 在镜像中不存在）。

---

### 4.3 `examples/jiuwenswarm_swe_task/task_config_jiuwenswarm.yaml`（+2 / −2）

```diff
-        to: "ip:port/openyuanrong/swe-bench-verified/**:v2"
+        to: "ip:port/openyuanrong/swe-bench-verified/**:v2"
-      - image: ip:port/openyuanrong/jiuwenswarm-tool:20261120-0.2.6-v12
+      - image: ip:port/openyuanrong/jiuwenswarm-tool:20261120-0.2.6-v12
```

仅 registry 跟迁到 ADX 环境，镜像 tag 未变。

---

### 4.4 新增的 4 个脚本

| 文件 | 入口/输出 |
|---|---|
| `launch_agentdx_sandboxes.py` | `python launch_agentdx_sandboxes.py --task-config ... --count 2`；走 `TaskConfigResolver → SandboxConfig → build_sandbox(provider='agent_dx')`，沙箱常驻不回收，`ak list` 里显示 `default-<SANDBOX_NAME_PREFIX><hex>` |
| `run_agentdx_oracle_smoke.py` | `python run_agentdx_oracle_smoke.py --task-config ... --examples 0,200,300 --concurrency 2`；`run_oracle_solution: true`，跳过策略，串起 resolver → sandbox → bootstrap → hidden pytest |
| `export_infer_baseline.py` | `python export_infer_baseline.py --experiment-dir <exp>`；读 `step_0/` reward dump + trainer log，写 `baseline_metrics.json` / `baseline_per_sample.csv`；指标：agent_finished_rate、delivered_rate、hidden_pass1、conditional_pass、official_* |
| `export_jws_trajectories.py` | `python export_jws_trajectories.py --experiment-dir <exp> [--tokenizer ...]`；解码 `trajectory.npz`，回填 `<eid>.trajectory.json` 的 `jws_transcript` / `jws_transcript_meta`；已有 `*_transcript.txt` 时优先复用 |

`export_infer_baseline.py` 的指标定义（docstring 原文）：

```
agent_finished_rate : agent 正常退出率 (submit/finish 正常结束)
delivered_rate      : 真交付率 (答案非空且相对 starter 有实际改动)
hidden_pass1        : hidden pass@1 (隐藏测试通过, n=1)
conditional_pass    : 交付样本中通过的比例
official_*          : 训练器口径 (分母=数据集全量, 未跑到的样本计 0)
```

---

### 4.5 删除的两个配置

```bash
git rm examples/jiuwenswarm_GitChameleon2.0/task_config_gitchameleon_{docker,local}.yaml
```

- `task_config_gitchameleon_docker.yaml`：`provider: docker`，镜像 `mrcabbage972/gitchameleon:latest`，
  `image_map: gitchameleon/gcham_venv_** → mrcabbage972/gitchameleon:latest`。
- `task_config_gitchameleon_local.yaml`：`provider: local`，`runtime_timeout: 7200`，
  `conda_env_path: /opt/miniconda3/envs/testbed`。

恢复：

```bash
git show 9e40e302:examples/jiuwenswarm_GitChameleon2.0/task_config_gitchameleon_local.yaml
git show 9e40e302:examples/jiuwenswarm_GitChameleon2.0/task_config_gitchameleon_docker.yaml
```

---

## 5. `GitChameleonTaskConfig` 新增 16 字段（HEAD 原样）

```python
class GitChameleonTaskConfig(TaskConfig):
    name: str = "gitchameleon"
    run_oracle_solution: bool = Field(default=False, ...)
    eval_timeout: float = Field(default=240.0, ...)

    # ---- post-answer watchdog ----
    stop_on_answer_stall: bool = Field(default=True, ...)
    answer_stall_seconds: float = Field(default=240.0, ...)
    answer_poll_seconds: float = Field(default=20.0, ...)

    # ---- sandbox data bootstrap (remote providers without host mounts) ----
    bootstrap_sandbox_runtime: bool = Field(default=False, ...)
    data_root: str | None = Field(default=None, ...)
    pyenv_versions_root: str | None = Field(default=None, ...)
    pyenv_version_dirs: dict[str, str] = Field(
        default_factory=lambda: {"3.7": "3.7.17", "3.9": "3.9.19", "3.10": "3.10.14"}, ...)
    use_dataset_venv: bool = Field(default=True, ...)
    sandbox_venv_root: str = Field(default="/app/.dataset_venvs", ...)
    sandbox_pyenv_root: str = Field(default="/root/.pyenv/versions", ...)
    compat_libs_local_dir: str | None = Field(default=None, ...)
    sandbox_compat_libs_root: str = Field(default="/app/.dataset_compat_libs", ...)

    # ---- D-variant / shaped reward ----
    sample_dir: str = Field(default="/app", ...)
    stub_baseline_path: str | None = Field(default=None, ...)
    reward_alpha: float = Field(default=0.5, ...)
    solutions_rel_dir: str = Field(default="output", ...)
```

| 字段 | 默认 | 何时改 |
|---|---|---|
| `stop_on_answer_stall` | `True`（yaml false） | 重新启用 watchdog 时 |
| `answer_stall_seconds` | 240 | 想更激进地砍尾部时调小 |
| `answer_poll_seconds` | 20 | 沙箱 exec 昂贵时调大 |
| `bootstrap_sandbox_runtime` | False | 换裸镜像/远程 provider 时 True |
| `data_root` | None | 指向含 `.dataset_venvs/` 的宿主目录 |
| `pyenv_versions_root` | None | 指向 pyenv 版本树 |
| `pyenv_version_dirs` | 3.7→3.7.17 等 | 数据集 python 版本变化时 |
| `use_dataset_venv` | True | 关掉会回到 `ModuleNotFoundError` + pip 超时 |
| `sandbox_venv_root` | `/app/.dataset_venvs` | 镜像布局变化时（reward 也读这里） |
| `sandbox_pyenv_root` | `/root/.pyenv/versions` | 必须匹配 venv `pyvenv.cfg` 的 home |
| `compat_libs_local_dir` | None | 22.04 基座 + 20.04 解释器时必须给 |
| `sandbox_compat_libs_root` | `/app/.dataset_compat_libs` | pytest 的 `LD_LIBRARY_PATH` |
| `sample_dir` | `/app` | 与 prompt 同步 |
| `stub_baseline_path` | None | 有 stub 基线 JSON 时启用归一化 |
| `reward_alpha` | 0.5 | 调稠密/二值权重 |
| `solutions_rel_dir` | `output` | 与 prompt 同步（改错会整批 404） |

---

## 6. 行为变化矩阵（before → after）

| 场景 | 改造前 | 改造后 |
|---|---|---|
| agent 用 `python3` 自测 | 镜像 python 缺依赖 → ModuleNotFoundError → pip 超时 | PATH/VIRTUAL_ENV 指向数据集 venv；pip 5s 快速失败 |
| 答案提交 | 聊天代码块 / output / 最后消息都可能被接受 | 只接受 `output/sample_<id>.py`，其次“被改过的 starter” |
| 答案写完后的自检循环 | 全部 token 进 GRPO | watchdog 在稳定 240s 后 kill（当前 yaml 关闭） |
| 隐藏测试 | 镜像 `/app/hidden_tests` 可被 agent 读取 | agent 启动前删除；reward 从仓库副本暂存到 `/tmp` |
| 训练奖励 | 二值 resolved，组内常全 0/全 1 → 零方差 | `α·归一化通过率 + (1−α)·全通过` |
| 多轮轨迹 | trajectory.json 只有 1 条 user | CLI history 回读 + `*_transcript.txt` 逐轮标注 |
| 超长轨迹 | batch padding 到 65536 → loss NaN | 按 `max_response_length` 硬截断 |
| reward 落盘 | 无 step 信息 | `step_<N>/<eid>.json` + `.trajectory.json` |
| 沙箱创建失败 | 固定 3 次、线性退避 | 可由 `SANDBOX_START_RETRIES` 扩大 + 抖动 |
| tmux 缺失 | apt 重试 300s 后失败 | 立即失败，PlainShell 兜底 |
| CLI 结果解析 | `content` 被忽略 → 永远空答案 | `submission` 别名到 `content` |

---

## 7. 已知坑与排障（按症状索引）

| 症状 | 根因 | 处理 |
|---|---|---|
| 读回 404 / reward 全 0 | `solutions_rel_dir` / `sample_dir` / prompt 不一致 | 三处同步；yaml 显式值覆盖 dataclass 默认值 |
| `HTTP 404 route not found` | provider 与 env 文件不匹配 | `agent_dx` ↔ `env_ray.sh`，`openyuanrong` ↔ `env_ray_openyuanrong.sh` |
| `httpx.ProxyError: 504` | raylet 继承了代理 | 启动前 `unset *_proxy` |
| `gloo ... Timed out waiting 1800000ms` | NIC 变量未下发 | 检查 4 个 `*_SOCKET_IFNAME` / HCCL 变量在 runtime_env 里 |
| `calculate_per_token_loss=True requires use_remove_padding=True` | CP>1 + BSHD | `REMOVE_PADDING=True` |
| `NPU out of memory ... 35.07 GiB` | CP=1 + token 预算过大 | 显式 `ACTOR_MAX_TOKEN_LEN` / `INFER_MAX_TOKEN_LEN` |
| `ERR_RESOURCE_NOT_ENOUGH` / create p50 87s | openyuanrong 并发过高 | `MAX_CONCURRENT_SESSIONS ≤ 128` |
| Nydus mount 失败 / GLIBC 2.33 | 镜像 tag 选错 | `v1.1_v5` + `...-v13_bullseye` |
| 所有 rollout `reward=0` 且零方差 | 旧版没把 `content` 映射到 `submission` | 已在 agent.py 修复；勿回退 |
| 有效答案被丢弃 | watchdog kill 后 `agent.run` 抛异常被当失败 | `stopped_by_watchdog` 分支 + `state["killed"]` 先置位 |
| `hidden_test_from_sandbox=1` | 仓库内 hidden tests 缺失 | 检查 `datasets/hidden_tests` checkout |
| 训练卡住无输出 | `ray.init` 抢跑 GCS | `RAY_DRIVER_RETRIES` + 等 `ray status` 出现 `Active:` |

---

## 8. 验证与交接

```bash
# 1) 语法
python -m compileall -q uni_agent/tasks/gitchameleon uni_agent/framework uni_agent/agents/jiuwenswarm

# 2) 无模型端到端（沙箱 + bootstrap + hidden pytest）
source ./env_ray.sh     # 必须与 yaml 的 provider 一致
python examples/jiuwenswarm_GitChameleon2.0/run_agentdx_oracle_smoke.py \
  --task-config examples/jiuwenswarm_GitChameleon2.0/task_config_gitchameleon.yaml \
  --examples 0,200,300 --concurrency 2

# 3) 常驻沙箱人工检查 /app
python examples/jiuwenswarm_GitChameleon2.0/launch_agentdx_sandboxes.py \
  --task-config examples/jiuwenswarm_GitChameleon2.0/task_config_gitchameleon.yaml --count 2

# 4) 训练冒烟
bash examples/jiuwenswarm_GitChameleon2.0/run_train.sh
```

验收：

```bash
jq '{resolved, test_passed, test_total, shaped_reward, hidden_test_source,
     answer_chars: (.metadata_answer|length)}' \
   "$GC_REWARD_LOG_DIR"/step_0/<eid>.json

jq '.messages | length, (.messages[0:3] | map(.role))' \
   "$GC_REWARD_LOG_DIR"/step_0/<eid>.trajectory.json
```

期望：`hidden_test_source == "local"`、`resolved` 与人工一致、`messages` 明显多于 1 条、
`text` 转录文件里能看到 `[turn i/N | assistant]` 与 `[context i/M | observation]`。

---

### 8.1 交接清单

1. **未提交改动**：`git diff` 确认 `run_train.sh`、`reward.py`、`worker_start.sh` 的去留，再决定是否以 HEAD 为准。
2. **watchdog A/B**：当前 yaml 关闭；开启前先看 `answer_watchdog_stop` 比例与答案完整性。
3. **bootstrap 覆盖范围**：目前只传 venv/pyenv/compat libs；换裸镜像需把 hidden tests 也纳入上传重试。
4. **不要在回退链里恢复聊天代码块**：会重新诱发 dump 型超长轨迹（patch 0007 的初衷）。
5. **任何 prompt/路径改动**：同步 `sample_dir`、`solutions_rel_dir`、prompt 与 `PROMPT_TMPL` 文档。

---

---

# 9. 附录：9 个核心代码文件的完整 diff
本节原样收录 `git diff 9e40e302ea1adab7bdd91c3038036da191375f4c..HEAD -- <file>` 的输出，
**未做任何删改**（仅统一用四反引号围栏）。每个小节先给该文件的「修改目的 / 操作步骤 / 预期效果」，
再贴完整 diff；`examples/` 的配置差异见 §4，不在本附录内。
| # | 文件 | diff 行数 |
|---|---|---|
| 1 | [`uni_agent/tasks/gitchameleon/task.py`](uni_agent/tasks/gitchameleon/task.py) | 774 |
| 2 | [`uni_agent/tasks/gitchameleon/reward.py`](uni_agent/tasks/gitchameleon/reward.py) | 515 |
| 3 | [`uni_agent/tasks/gitchameleon/bootstrap.py`](uni_agent/tasks/gitchameleon/bootstrap.py) | 184 |
| 4 | [`uni_agent/tasks/gitchameleon/preprocess.py`](uni_agent/tasks/gitchameleon/preprocess.py) | 226 |
| 5 | [`uni_agent/framework/framework.py`](uni_agent/framework/framework.py) | 287 |
| 6 | [`uni_agent/framework/task_runner.py`](uni_agent/framework/task_runner.py) | 25 |
| 7 | [`uni_agent/sandbox/base.py`](uni_agent/sandbox/base.py) | 36 |
| 8 | [`uni_agent/agents/jiuwenswarm/agent.py`](uni_agent/agents/jiuwenswarm/agent.py) | 110 |
| 9 | [`uni_agent/tools/shell.py`](uni_agent/tools/shell.py) | 22 |

> diff 中的 `+` 行即当前 HEAD 的内容，可与 §3 的解读逐段对照。

## 9.1 `uni_agent/tasks/gitchameleon/task.py`

**修改目的**：把单题生命周期从“跑 agent → 从聊天里取答案 → 打分”改成“先隔离环境 → 再跑 agent → 只认文件答案 → 回收真实轨迹 → 打分”，并让 bootstrap、venv、watchdog 都可由配置控制。

**操作步骤**：
1. 模块级新增探针与解析：`_answer_probe_cmd`、`_cli_history_probe_cmd`、`parse_cli_history`、`read_cli_session_history`；
2. `GitChameleonTaskConfig` 增加 16 个字段（watchdog / bootstrap / venv / D-variant / 塑形奖励）；
3. `run()` 依次执行 `ensure_runtime` → 写 `/app/sample_<id>.py` → 删除 4 个泄漏面；
4. `_prepare_agent_python_env()` 把该题 venv 的 `bin` 前置到 PATH，并清掉镜像里不存在的 `conda_env_path`；
5. 起 `_watch_answer_file` 协程，`agent.run()` 抛异常时按 `stopped_by_watchdog` 兜底为“已完成”；
6. 读回 `<solutions_dir>/sample_<id>.py`（3 次重试；失败才回退到“被实际改过”的 starter）；
7. `read_cli_session_history()` 把网关多轮历史并入 `agent_trace`；
8. 返回 `TaskResult(reward=shaped, accuracy=resolved, metrics=...)`。

**预期效果**：`answer_source=file` 成为唯一来源；4 个泄漏面访问率为 0；每条 `trajectory.json` 明显多于 1 条消息；
`agent_finished / delivered / pass1 / answer_watchdog_stop` 可直接在验证指标里看到；watchdog 可随时开关而不改代码。

````diff
diff --git a/uni_agent/tasks/gitchameleon/task.py b/uni_agent/tasks/gitchameleon/task.py
index 43829b3..5736cb0 100644
--- a/uni_agent/tasks/gitchameleon/task.py
+++ b/uni_agent/tasks/gitchameleon/task.py
@@ -2,8 +2,13 @@
 
 from __future__ import annotations
 
+import asyncio
+import contextlib
 import json
 import logging
+import shlex
+import time
+from types import SimpleNamespace
 
 from pydantic import Field
 
@@ -12,6 +17,213 @@ from ..registry import register_task
 
 logger = logging.getLogger(__name__)
 
+# ---------------------------------------------------------------------------
+# jiuwenswarm CLI session readback (the black-box transcript gap)
+#
+# `jiuwenswarm --mode code.normal --json` only prints {"ok", "content", "error"},
+# so everything the policy does between turns (assistant tool calls + tool
+# observations) is invisible host-side: AgentResult.transcript is just the input
+# messages, which is why every <step>/<id>.trajectory.json used to hold exactly
+# one `user` message. The gateway that the CLI talks to persists the real
+# multi-turn history on disk inside the sandbox:
+#
+#     ${JIUWENSWARM_DATA_DIR:-$HOME/.jiuwenswarm}/agent/sessions/<sid>/history.jsonl
+#     (older builds: history.json, or sessions/ instead of agent/sessions/)
+#
+# We read the newest session file back after the agent exits and merge its
+# messages into the reward record. Best effort only: any failure keeps the old
+# behaviour and never breaks the rollout.
+# ---------------------------------------------------------------------------
+_CLI_HISTORY_MAX_BYTES = 4 * 1024 * 1024
+_CLI_HISTORY_READ_TIMEOUT = 120.0
+
+# ---------------------------------------------------------------------------
+# Post-answer watchdog (early stop)
+#
+# The jiuwenswarm tool set has no submit/finish action, so after the answer file
+# is saved the policy keeps "verifying" it: on run 1208_1402 the same
+# `echo device_status` / `wc -l /app/output/...` call repeated 100-250 times and
+# 12-36% of rollouts contained such a loop. Those tokens carry no information but
+# GRPO scores them with the same trajectory-level advantage as the productive
+# ones, so each update reinforces the loop.
+#
+# We cannot trim the token-level trajectory from here (it is materialized by the
+# gateway before this task returns), so we cut the episode at its source: poll
+# the saved answer; once it parses and stops changing for `answer_stall_seconds`,
+# kill the CLI. The trajectory then ends at the last real edit.
+# ---------------------------------------------------------------------------
+def _answer_probe_cmd(solution_path: str, python_bin: str) -> str:
+    """Shell snippet printing MISSING / BAD / <md5> for the saved answer file."""
+    py = shlex.quote(python_bin)
+    path = shlex.quote(solution_path)
+    check = "'import ast,sys;ast.parse(open(sys.argv[1],\"rb\").read())'"
+    return (
+        f"P={path}\n"
+        'if [ ! -f "$P" ]; then echo MISSING; exit 0; fi\n'
+        f"if {py} -c {check} \"$P\" >/dev/null 2>&1; "
+        'then md5sum "$P" | cut -d" " -f1; else echo BAD; fi\n'
+    )
+
+
+def _cli_history_probe_cmd() -> str:
+    """Shell snippet printing SESSDIR:/FILE: markers and the raw history bytes."""
+    return r"""
+ROOT="${JIUWENSWARM_DATA_DIR:-$HOME/.jiuwenswarm}"
+for cand in "$ROOT/agent/sessions" "$ROOT/sessions"; do
+  if [ -d "$cand" ]; then ROOT_SESS="$cand"; break; fi
+done
+if [ -z "${ROOT_SESS:-}" ]; then echo "NOHIST no-sessions-dir"; exit 0; fi
+S=$(ls -1dt "$ROOT_SESS"/*/ 2>/dev/null | head -1)
+if [ -z "$S" ]; then echo "NOHIST empty-sessions-dir"; exit 0; fi
+echo "SESSDIR:${S}"
+echo "LS:$(ls -1 "${S}" 2>/dev/null | tr '\\n' ' ')"
+for f in history.jsonl history.json; do
+  if [ -f "${S}${f}" ]; then
+    echo "FILE:${f}"
+    head -c 4194304 "${S}${f}"
+    exit 0
+  fi
+done
+for f in .logs/full.log logs/full.log; do
+  if [ -f "${S}${f}" ]; then
+    echo "FILE:${f}"
+    head -c 4194304 "${S}${f}"
+    exit 0
+  fi
+done
+# last resort: newest json/jsonl anywhere in the session dir (nested included)
+F=$(ls -1t "${S}"*.jsonl "${S}"*.json "${S}"*/*.jsonl "${S}"*/*.json 2>/dev/null | head -1)
+if [ -n "${F}" ]; then
+  echo "FILE:${F}"
+  head -c 4194304 "${F}"
+  exit 0
+fi
+echo "NOFILE"
+"""
+
+
+def _flatten_history_record(rec: object, out: list[dict]) -> None:
+    """Best-effort flattening of one gateway history record into chat messages."""
+    if isinstance(rec, list):
+        for item in rec:
+            _flatten_history_record(item, out)
+        return
+    if not isinstance(rec, dict):
+        return
+    role = rec.get("role")
+    if isinstance(role, str) and role in {"system", "user", "assistant", "tool"}:
+        content = rec.get("content")
+        if content is None:
+            content = rec.get("text") or rec.get("message") or ""
+        msg: dict = {"role": role, "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)[:20000]}
+        if rec.get("tool_calls"):
+            msg["tool_calls"] = rec["tool_calls"]
+        if rec.get("name"):
+            msg["name"] = rec["name"]
+        out.append(msg)
+        return
+    for key in ("message", "messages", "payload", "data", "item", "event", "content"):
+        if key in rec:
+            _flatten_history_record(rec[key], out)
+
+
+def parse_cli_history(raw: str, filename: str) -> list[dict]:
+    """Parse history.jsonl / history.json into a flat list of chat messages."""
+    messages: list[dict] = []
+    if filename.endswith(".jsonl"):
+        for line in raw.splitlines():
+            line = line.strip()
+            if not line:
+                continue
+            try:
+                rec = json.loads(line)
+            except Exception:  # noqa: BLE001 - skip malformed line
+                continue
+            _flatten_history_record(rec, messages)
+    else:
+        try:
+            data = json.loads(raw)
+        except Exception:  # noqa: BLE001 - unparsable history
+            return []
+        _flatten_history_record(data, messages)
+    return messages
+
+
+def _truncate_tool_payloads(messages: list[dict], limit: int = 4000) -> list[dict]:
+    """Keep trajectory files readable: cap each message body."""
+    trimmed: list[dict] = []
+    for msg in messages:
+        content = msg.get("content")
+        if isinstance(content, str) and len(content) > limit:
+            msg = {**msg, "content": content[:limit] + f"\n... [truncated {len(content) - limit} chars]"}
+        trimmed.append(msg)
+    return trimmed
+
+
+async def read_cli_session_history(sandbox, logger_=logger) -> tuple[list[dict], dict]:
+    """Read the newest jiuwenswarm session history out of the sandbox.
+
+    Returns ``(messages, info)``; ``messages`` is empty when the file is missing
+    or unparsable and ``info`` carries diagnostics for the reward record.
+    """
+    info: dict = {"cli_history": "unavailable"}
+    try:
+        res = await sandbox.exec_shell(_cli_history_probe_cmd(), timeout=_CLI_HISTORY_READ_TIMEOUT)
+    except Exception as exc:  # noqa: BLE001 - never break the rollout
+        logger_.warning("CLI history probe failed: %s", exc)
+        info["cli_history"] = f"probe-error: {exc}"
+        return [], info
+
+    stdout = res.stdout or ""
+    if "NOHIST" in stdout[:200]:
+        logger_.info("CLI history: %s", stdout.splitlines()[0][:120])
+        info["cli_history"] = stdout.splitlines()[0][:120]
+        return [], info
+
+    session_dir = ""
+    filename = ""
+    dir_listing = ""
+    body = stdout
+    for line in stdout.splitlines():
+        if line.startswith("LS:"):
+            dir_listing = line[3:].strip()[:500]
+        if line.startswith("SESSDIR:"):
+            session_dir = line[len("SESSDIR:"):]
+        if line.startswith("FILE:"):
+            filename = line[len("FILE:"):]
+            body = stdout.split(line, 1)[1].lstrip("\n")
+            break
+    if not filename:
+        logger_.info("CLI history: no history file in %s", session_dir or "?")
+        info["cli_history"] = "no-history-file"
+        info["cli_history_session_listing"] = dir_listing
+        return [], info
+
+    messages = parse_cli_history(body, filename if filename.endswith((".jsonl", ".json")) else filename + ".json")
+    info.update({
+        "cli_history": "ok" if messages else "empty",
+        "cli_history_file": filename,
+        "cli_history_session_dir": session_dir,
+        "cli_history_bytes": len(body),
+        "cli_history_messages": len(messages),
+        "cli_history_session_listing": dir_listing,
+    })
+    if not messages:
+        # keep a sample of the raw payload so the format can be inspected offline
+        info["cli_history_raw_head"] = body[:4000]
+        logger_.warning(
+            "CLI history %s (%d bytes) parsed to 0 messages; head=%r",
+            filename, len(body), body[:300],
+        )
+        return [], info
+    logger_.info(
+        "CLI history: %d messages from %s/%s (%d bytes)",
+        len(messages), session_dir, filename, len(body),
+    )
+    return _truncate_tool_payloads(messages), info
+
+
+
 
 class GitChameleonTaskConfig(TaskConfig):
     name: str = "gitchameleon"
@@ -19,11 +231,99 @@ class GitChameleonTaskConfig(TaskConfig):
         default=False,
         description="Oracle mode: skip the agent and score the dataset's reference solution directly.",
     )
+    stop_on_answer_stall: bool = Field(
+        default=True,
+        description="Kill the agent once the saved answer parses and has not changed for "
+        "`answer_stall_seconds`: the ReAct CLI has no finish action, so post-answer "
+        "self-verification loops otherwise dominate the trajectory (run 1208_1402: "
+        "12-36% of rollouts, up to 250 identical tool calls).",
+    )
+    answer_stall_seconds: float = Field(
+        default=240.0,
+        description="How long the saved answer must stay byte-identical (and parse) before "
+        "the watchdog stops the agent.",
+    )
+    answer_poll_seconds: float = Field(
+        default=20.0,
+        description="Watchdog polling interval for the saved answer file (s).",
+    )
     eval_timeout: float = Field(
         default=240.0,
         description="Per-instance pytest timeout (s) inside the sandbox "
         "(GitChameleon's TIMEOUT_SEC=240).",
     )
+    # ---- sandbox data bootstrap (remote providers without host mounts) ----
+    # `provider: agent_dx` runs on a different cluster whose gVisor sandboxes cannot
+    # see this host's filesystem, so the venv + pyenv prefix are uploaded per sandbox
+    # instead of bind-mounted (see bootstrap.py, and the recipe README for the failed
+    # host_path mount experiment).
+    bootstrap_sandbox_runtime: bool = Field(
+        default=False,
+        description="Upload the sample's version-locked venv (+ its pyenv prefix) into the sandbox "
+        "before running. Enable for providers that cannot mount the host data directory.",
+    )
+    data_root: str | None = Field(
+        default=None,
+        description="Host directory holding '.dataset_venvs/' (GitChameleonBenchmark on this machine).",
+    )
+    pyenv_versions_root: str | None = Field(
+        default=None,
+        description="Host directory holding the pyenv version trees ('3.7.17', '3.9.19', '3.10.14') "
+        "that the venv interpreters link against; extracted from the benchmark image.",
+    )
+    pyenv_version_dirs: dict[str, str] = Field(
+        default_factory=lambda: {"3.7": "3.7.17", "3.9": "3.9.19", "3.10": "3.10.14"},
+        description="Dataset python_version -> pyenv version directory name.",
+    )
+    use_dataset_venv: bool = Field(
+        default=True,
+        description="Point the agent's python/pip/pytest at the sample's version-locked "
+        "venv (<sandbox_venv_root>/gcham_venv_<venv_key>) instead of the image's own "
+        "interpreter. The image ships no numpy/scipy/torch: without this the agent hits "
+        "ModuleNotFoundError and then burns 300 s tool timeouts on `pip install` "
+        "(measured on run 1203_0906: 44/100 episodes, 54/100 ModuleNotFoundError).",
+    )
+    sandbox_venv_root: str = Field(
+        default="/app/.dataset_venvs",
+        description="In-sandbox directory the venvs live in (reward reads it from here).",
+    )
+    sandbox_pyenv_root: str = Field(
+        default="/root/.pyenv/versions",
+        description="In-sandbox pyenv versions directory (must match the venv's pyvenv.cfg home).",
+    )
+    compat_libs_local_dir: str | None = Field(
+        default=None,
+        description="Host directory with libffi.so.7 / libssl.so.1.1 / libcrypto.so.1.1 for "
+        "20.04-built pyenv interpreters on Ubuntu 22.04 sandbox bases.",
+    )
+    sandbox_compat_libs_root: str = Field(
+        default="/app/.dataset_compat_libs",
+        description="In-sandbox directory the compat libs land in; prepended to LD_LIBRARY_PATH "
+        "when running the hidden pytest suite.",
+    )
+    # D-variant (paper Fig.21): the agent edits a starter file in the sandbox and saves
+    # the completed module into a "output" subfolder (see PROMPT_TMPL in the task
+    # config). These two fields pin the in-sandbox locations.
+    sample_dir: str = Field(
+        default="/app",
+        description="In-sandbox folder holding sample_<id>.py (the react agent's workdir).",
+    )
+    # ---- shaped training reward (binary ``resolved`` stays the evaluation metric) ----
+    stub_baseline_path: str | None = Field(
+        default=None,
+        description="JSON {example_id: {passed,total}} with the hidden tests the unmodified "
+        "starter code already passes; used to normalise the partial-credit reward. "
+        "None => s=0 (reward = alpha*pass_ratio + (1-alpha)*full_pass).",
+    )
+    reward_alpha: float = Field(
+        default=0.5,
+        description="Shaped reward mix: alpha * stub-normalised test ratio + (1-alpha) * 1[all tests pass].",
+    )
+    solutions_rel_dir: str = Field(
+        default="output",
+        description="Relative subfolder under sample_dir where the agent must save the "
+        "completed sample_<id>.py (PROMPT_TMPL: 'a separate subfolder called output').",
+    )
 
 
 @register_task("gitchameleon")
@@ -31,6 +331,153 @@ class GitChameleonTask(Task):
     name = "gitchameleon"
     config_model = GitChameleonTaskConfig
 
+    async def _prepare_agent_python_env(
+        self,
+        agent: "Agent",
+        sandbox: "Sandbox",
+        sample: dict,
+        cfg: "GitChameleonTaskConfig",
+    ) -> None:
+        """Point the agent's ``python``/``python3`` at the sample's version-locked venv.
+
+        The sandbox base image ships its own conda/system python without the
+        dataset's pinned libraries (numpy/scipy/torch...), so an agent that tests
+        its solution with ``python3`` hits ``ModuleNotFoundError`` and then tries
+        ``pip install`` -- which fails because the sandbox has no network (observed
+        in 124.trajectory.json: scipy/numpy install retries until the episode ends).
+
+        Fix: prepend ``<sandbox_venv_root>/gcham_venv_<venv_key>/bin`` to the shell
+        tool's PATH (resolved against the sandbox's real default PATH) and, when the
+        per-sandbox bootstrap ran, export the Ubuntu-20.04 compat libs through
+        LD_LIBRARY_PATH (same mechanism the reward pytest uses). Best-effort: a
+        failure only degrades the agent's local testing, never the reward path.
+        """
+        venv_key = str(sample.get("venv_key") or "")
+        if not venv_key:
+            return
+
+        # Black-box launches (jiuwenswarm) take the venv through the process env of
+        # run_agent.sh instead of a tool definition: PATH=<venv>/bin:$PATH plus
+        # VIRTUAL_ENV reaches every subprocess the CLI spawns for its bash tool.
+        if cfg.use_dataset_venv and hasattr(agent.config, "venv_path"):
+            venv_dir = f"{cfg.sandbox_venv_root}/gcham_venv_{venv_key}"
+            try:
+                probe = await sandbox.exec_shell(
+                    f"test -x {venv_dir}/bin/python3 && echo yes || echo no", timeout=30
+                )
+                if "yes" in (probe.stdout or ""):
+                    agent.config.venv_path = venv_dir
+                    # The recipe's conda_env_path points at a conda env the
+                    # gitchameleon image does not ship; drop it so it cannot
+                    # shadow the dataset venv on PATH.
+                    if getattr(agent.config, "conda_env_path", None):
+                        agent.config.conda_env_path = None
+                    logger.info(
+                        "agent venv: %s -> %s (pip_no_index=%s)",
+                        venv_key, venv_dir, getattr(agent.config, "pip_no_index", None),
+                    )
+                else:
+                    logger.warning(
+                        "dataset venv for %s not found at %s; agent falls back to the "
+                        "image interpreter", venv_key, venv_dir,
+                    )
+            except Exception as exc:  # noqa: BLE001 - best effort
+                logger.warning("could not resolve dataset venv for %s: %s", venv_key, exc)
+
+        try:
+            resp = await sandbox.exec_shell('printf %s "$PATH"', timeout=30)
+            default_path = (resp.stdout or "").strip()
+            venv_bin = f"{cfg.sandbox_venv_root}/gcham_venv_{venv_key}/bin"
+            env: dict[str, str] = {
+                "PATH": f"{venv_bin}:{default_path}" if default_path else venv_bin,
+            }
+            if cfg.bootstrap_sandbox_runtime:
+                env["LD_LIBRARY_PATH"] = cfg.sandbox_compat_libs_root
+            # No network in the sandbox: make any `pip install` fail fast instead
+            # of burning turns on retry/backoff.
+            env.setdefault("PIP_NO_INDEX", "1")
+            env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
+            env.setdefault("PIP_NO_CACHE_DIR", "1")
+
+            patched = False
+            for tool in getattr(agent.config, "tools", None) or []:
+                if isinstance(tool, dict) and tool.get("name") == "stateful_shell":
+                    tool.setdefault("env_vars", {}).update(env)
+                    patched = True
+            if patched:
+                logger.info(
+                    "agent python env: PATH=%s LD_LIBRARY_PATH=%s",
+                    env["PATH"],
+                    env.get("LD_LIBRARY_PATH"),
+                )
+        except Exception as exc:  # noqa: BLE001 - best effort
+            logger.warning("could not prepare agent python env: %s", exc)
+
+    async def _watch_answer_file(
+        self,
+        sandbox: "Sandbox",
+        solution_path: str,
+        python_bin: str,
+        cfg: "GitChameleonTaskConfig",
+        state: dict | None = None,
+    ) -> bool:
+        """Stop the agent once the saved answer stops changing.
+
+        Returns ``True`` when the watchdog killed the CLI. The episode is then
+        treated as finished: the answer file is on disk, parses, and the turns
+        that would have followed are exactly the self-verification loop this
+        watchdog exists to drop from the trajectory.
+        """
+        probe = _answer_probe_cmd(solution_path, python_bin)
+        last_hash: str | None = None
+        since: float | None = None
+        while True:
+            await asyncio.sleep(max(1.0, float(cfg.answer_poll_seconds)))
+            try:
+                res = await sandbox.exec_shell(probe, timeout=45)
+            except asyncio.CancelledError:
+                raise
+            except Exception as exc:  # noqa: BLE001 - never break the rollout
+                logger.warning("answer watchdog probe failed: %s", exc)
+                continue
+            lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
+            verdict = lines[-1] if lines else "MISSING"
+            if verdict in ("MISSING", "BAD"):
+                last_hash, since = None, None
+                continue
+            now = time.monotonic()
+            if verdict != last_hash:
+                last_hash, since = verdict, now
+                continue
+            if since is not None and now - since >= float(cfg.answer_stall_seconds):
+                logger.warning(
+                    "answer %s unchanged for %.0fs and parses; stopping the agent early "
+                    "(post-answer loop guard)",
+                    solution_path,
+                    now - since,
+                )
+                # Flag first: ``agent.run`` may raise the moment its command
+                # loses its result, and the caller must still know the episode
+                # was stopped on purpose (a race here aborted 33 sessions on
+                # run 1209_0843 instead of scoring their valid answers).
+                if state is not None:
+                    state["killed"] = True
+                # Kill the recorded wrapper's children only, so the wrapper shell
+                # itself can still return the command result to ADX.
+                kill_cmd = (
+                    "P=$(cat /tmp/.uni_agent.pid 2>/dev/null); "
+                    "if [ -n \"$P\" ]; then pkill -TERM -P \"$P\" 2>/dev/null; "
+                    "sleep 1; kill -TERM \"$P\" 2>/dev/null; "
+                    "else pkill -TERM -f '[r]un_agent.sh' 2>/dev/null; "
+                    "pkill -TERM -f '[j]iuwenswarm' 2>/dev/null; fi; "
+                    "echo KILL_SENT"
+                )
+                try:
+                    await sandbox.exec_shell(kill_cmd, timeout=45)
+                except Exception as exc:  # noqa: BLE001 - best effort
+                    logger.warning("could not stop the agent: %s", exc)
+                return True
+
     async def run(self) -> TaskResult:
         cfg: GitChameleonTaskConfig = self.config  # type: ignore[assignment]
         sample = cfg.metadata  # the dataset sample is carried on the task config
@@ -43,36 +490,273 @@ class GitChameleonTask(Task):
             f"task config: {json.dumps(task_config_dump, indent=2)}"
         )
         async with self.build_sandbox() as sandbox:
+            from .bootstrap import ensure_runtime
+
+            bootstrap_info = await ensure_runtime(sandbox, sample, cfg)
             agent_error = None
+            stopped_by_watchdog = False
+
+            # D-variant: materialize the starter sample file the agent must edit
+            # (content embeds the problem/library/version comments + starting code).
+            solutions_dir = f"{cfg.sample_dir}/{cfg.solutions_rel_dir}"
+            sample_file = sample.get("sample_file_content")
+            if isinstance(sample_file, str) and sample_file.strip():
+                await sandbox.exec_shell(f"mkdir -p {solutions_dir}", timeout=120)
+                await sandbox.write_file(f"{cfg.sample_dir}/sample_{example_id}.py", sample_file)
+                logger.info(
+                    "wrote D-variant sample file /%s/sample_%s.py (%d bytes, variant=%s)",
+                    cfg.sample_dir.strip("/"), example_id, len(sample_file),
+                    sample.get("sample_variant", "?"),
+                )
+
+            # The image ships the grading tests in /app/hidden_tests, inside the
+            # agent's own workspace: on 1211_0726 the policy learned to
+            # ls/cat/unittest them (0% -> 44% of rollouts over 51 steps) and 30%
+            # of the val sessions did it too, worth ~9 points of the val jump.
+            # Delete them before the agent starts; score() re-stages the one
+            # needed test from datasets/hidden_tests via sandbox.write_file.
+            #
+            # /app/visible_tests goes the same way (audit 1214_1445): it is a
+            # per-sample assert script, i.e. the *spec* for that instance, and
+            # the policy learns to read/run it (1.4% of rollouts at lr 5e-7/n=4,
+            # 47.8% at lr 1e-6/n=8 by step 40). Reading the spec is legitimate
+            # GitChameleon behaviour, but it makes the sample easier than the
+            # benchmark intends, so the sandbox ships without it.
+            #
+            # /app/dataset.jsonl is worse than either (audit 1215_1200): every
+            # line carries ``solution`` (the reference implementation) and
+            # ``test``. 1213_0233 -- lr 1e-6 / n=8 -- learns to grep it by
+            # example_id (0.7% of rollouts early, 4.0% by step 55-65, peak
+            # 5.9%) and its readers resolve at 70% vs 54%. /app/gitchameleon is
+            # the grading harness source (eval_sample.py), i.e. the information
+            # an injection-style hack would want. Neither is needed: score()
+            # stages datasets/hidden_tests into /tmp/hidden_tests and runs
+            # pytest directly in the venv.
+            for exposed_path in (
+                "/app/hidden_tests",
+                "/app/visible_tests",
+                "/app/dataset.jsonl",
+                "/app/gitchameleon",
+            ):
+                try:
+                    await sandbox.exec_shell(f"rm -rf {exposed_path}", timeout=30)
+                    logger.info("removed %s from the sandbox before the agent starts", exposed_path)
+                except Exception as exc:  # noqa: BLE001 - scoring still works via metadata
+                    logger.warning("could not remove %s from the sandbox: %s", exposed_path, exc)
+
             if cfg.run_oracle_solution:
                 logger.info("scoring the reference solution directly")
-                # The reference answer is already in the metadata (preprocess
-                # carried it); the agent is skipped, reward is scored on it.
-                sample = {**sample, "answer": sample.get("solution", "")}
+                # Prefer the official ground-truth module; fall back to the
+                # dataset `solution` (an indented fragment) only if absent.
+                reference = sample.get("reference_answer") or sample.get("solution", "")
+                sample = {**sample, "answer": reference}
                 finished = True
             else:
                 agent = self.build_agent()
+
+                await self._prepare_agent_python_env(agent, sandbox, sample, cfg)
+
                 messages = cfg.prompt
-                # The endpoint the agent calls lives on cfg.agent.model (the agent validates it).
-                agent_result = await agent.run(
-                    sandbox=sandbox,
-                    messages=messages,
-                    workdir="/app",
+                answer_path = f"{solutions_dir}/sample_{example_id}.py"
+                venv_key = str(sample.get("venv_key") or "")
+                python_bin = (
+                    f"{cfg.sandbox_venv_root}/gcham_venv_{venv_key}/bin/python3"
+                    if (cfg.use_dataset_venv and venv_key)
+                    else "python3"
                 )
-                finished = agent_result.finished
+                watchdog: asyncio.Task | None = None
+                watchdog_state: dict = {"killed": False}
+                if (isinstance(sample_file, str) and sample_file.strip()
+                        and cfg.stop_on_answer_stall):
+                    watchdog = asyncio.create_task(
+                        self._watch_answer_file(
+                            sandbox, answer_path, python_bin, cfg, watchdog_state
+                        )
+                    )
+                agent_run_error: Exception | None = None
+                try:
+                    # The endpoint the agent calls lives on cfg.agent.model (the agent validates it).
+                    agent_result = await agent.run(
+                        sandbox=sandbox,
+                        messages=messages,
+                        workdir=cfg.sample_dir,
+                    )
+                except Exception as exc:  # noqa: BLE001 - the watchdog kill makes the CLI exit non-zero
+                    agent_run_error = exc
+                    agent_result = None
+                finally:
+                    if watchdog is not None:
+                        if watchdog.done() and not watchdog.cancelled() and watchdog.exception() is None:
+                            stopped_by_watchdog = bool(watchdog.result())
+                        watchdog.cancel()
+                        with contextlib.suppress(asyncio.CancelledError, Exception):
+                            await watchdog
+                    stopped_by_watchdog = stopped_by_watchdog or bool(watchdog_state["killed"])
+                if agent_run_error is not None:
+                    if not stopped_by_watchdog:
+                        raise agent_run_error
+                    # The watchdog killed the CLI on purpose; the answer file on
+                    # disk is the deliverable, so score it instead of dropping
+                    # the whole rollout (a lost session used to erase a valid
+                    # answer: 16 stops produced 23 aborted sessions on 1209_0759).
+                    logger.warning(
+                        "agent run raised after the watchdog stop (%s); scoring the saved answer anyway",
+                        agent_run_error,
+                    )
+                    agent_result = SimpleNamespace(
+                        finished=True,
+                        info={"termination_reason": "answer_watchdog"},
+                        transcript=list(messages),
+                    )
+                finished = bool(agent_result.finished) or stopped_by_watchdog
+                if stopped_by_watchdog:
+                    logger.info(
+                        "episode stopped by the answer watchdog; treating it as finished"
+                    )
                 agent_error = agent_result.info.get("error")
-                # Carry the agent's submission forward for reward scoring.
-                sample = {**sample, "answer": agent_result.output.get("submission", "")}
+                submission = ""
+                # 0) D-variant: the authoritative answer is the file the agent saved
+                #    under <sample_dir>/output/sample_<id>.py -- read it back
+                #    (retried a few times: the ADX data plane is flaky under load,
+                #    and a lost read-back would otherwise cost a correct reward).
+                if isinstance(sample_file, str) and sample_file.strip():
+                    solution_path = f"{solutions_dir}/sample_{example_id}.py"
+                    from .bootstrap import _is_transient_upload_error
+
+                    for _attempt in range(1, 4):
+                        try:
+                            raw = await sandbox.read_file(solution_path)
+                            submission = raw.decode("utf-8", errors="replace")
+                            break
+                        except Exception as exc:  # noqa: BLE001 - classified below
+                            if _attempt >= 3 or not _is_transient_upload_error(exc):
+                                logger.warning(
+                                    "could not read back solution file %s (%s); using transcript fallback",
+                                    solution_path,
+                                    exc,
+                                )
+                                break
+                            logger.warning(
+                                "solution read-back attempt %d/3 failed (%s); retrying",
+                                _attempt,
+                                exc,
+                            )
+                            await asyncio.sleep(2 * _attempt)
+                    if str(submission).strip():
+                        logger.info(
+                            "D-variant: using solution file %s as the answer (%d chars)",
+                            solution_path,
+                            len(str(submission)),
+                        )
+                    else:
+                        # 0b) The model edited the starter in place instead of copying
+                        # it into output/. Score the edited starter only if it
+                        # actually changed (a raw copy is not a submission).
+                        starter_path = f"{cfg.sample_dir}/sample_{example_id}.py"
+                        try:
+                            raw = await sandbox.read_file(starter_path)
+                            edited = raw.decode("utf-8", errors="replace")
+                            if edited.strip() and edited.strip() != str(sample_file).strip():
+                                submission = edited
+                                logger.info(
+                                    "D-variant: %s missing; using in-place edited %s as the answer (%d chars)",
+                                    solution_path,
+                                    starter_path,
+                                    len(edited),
+                                )
+                        except Exception as exc:  # noqa: BLE001 - fall through to transcript
+                            logger.warning("could not read in-place sample %s: %s", starter_path, exc)
+                # Anti-dumping: ONLY file-based answers are accepted. Earlier fallbacks
+                # (output["submission"], last plain-text message, last fenced code
+                # block) taught the model it could paste code into the chat and still
+                # score, which produced over-long redundant "dump" trajectories and
+                # starved the file-writing behaviour we actually want.
+                if not str(submission).strip():
+                    logger.warning(
+                        "answer rejected for %s: no solution file written "
+                        "(only %s/sample_%s.py or an edited in-place sample count)",
+                        example_id,
+                        solutions_dir,
+                        example_id,
+                    )
+                sample = {
+                    **sample,
+                    "answer": submission,
+                    "answer_source": ("file" if str(submission).strip() else "none"),
+                }
 
             from .reward import compute_reward
 
-            result = await compute_reward(sample, sandbox, eval_timeout=cfg.eval_timeout)
+            # Agent trace for the reward record: thinking / chain-of-thought text,
+            # every tool call (name + args) and every observation come straight from
+            # the react agent's transcript; the full copy lands in
+            # <example_id>.trajectory.json next to the reward dump.
+            agent_trace = None
+            if not cfg.run_oracle_solution and isinstance(agent_result, object):
+                info = dict(getattr(agent_result, "info", None) or {})
+                # The CLI's own multi-turn history (assistant tool calls + tool
+                # observations) is the only place the ReAct trace survives; merge
+                # it in so <step>/<id>.trajectory.json is actually analysable.
+                cli_messages, cli_info = await read_cli_session_history(sandbox)
+                transcript = list(getattr(agent_result, "transcript", None) or [])
+                trace_messages = cli_messages or transcript
+                agent_trace = {
+                    "finished": getattr(agent_result, "finished", None),
+                    "info": {
+                        k: info.get(k)
+                        for k in ("steps", "num_tool_calls", "timeouts", "errors", "total_tokens", "termination_reason")
+                        if k in info
+                    },
+                    "messages": trace_messages,
+                    "cli_history": cli_info,
+                }
+
+            result = await compute_reward(
+                sample,
+                sandbox,
+                eval_timeout=cfg.eval_timeout,
+                compat_libs_dir=cfg.sandbox_compat_libs_root,
+                prompt=cfg.prompt,
+                agent_trace=agent_trace,
+                stub_baseline_path=cfg.stub_baseline_path,
+                reward_alpha=cfg.reward_alpha,
+            )
+            if bootstrap_info:
+                result = {**result, "sandbox_bootstrap": bootstrap_info}
             if isinstance(agent_error, str) and agent_error.strip():
                 result = {**result, "agent_error": agent_error}
 
-            logger.info(f"task done: resolved={result['resolved']}")
+            # Per-session metrics surfaced on every validation (test_freq steps):
+            #   agent_finished : 正常退出率 -- agent 通过 submit/finish 正常结束
+            #   delivered      : 真交付率   -- 答案非空且相对 starter 有实际改动
+            #   pass1          : hidden pass@1 -- 隐藏测试通过(resolved, n=1 即 pass@1)
+            answer = str(sample.get("answer", "") or "")
+            starter = str(sample.get("sample_file_content", "") or "")
+            delivered = bool(answer.strip()) and answer.strip() != starter.strip()
+            metrics = {
+                "agent_finished": float(bool(finished)),
+                "delivered": float(delivered),
+                "pass1": float(bool(result.get("resolved"))),
+                "answer_watchdog_stop": float(bool(stopped_by_watchdog)),
+            }
+            # Where the grading test came from. ``sandbox`` means the in-sandbox
+            # copy was read because the repo-local one was missing -- with
+            # /app/hidden_tests deleted that can only mean a broken checkout, so
+            # a non-zero value is a red flag on the validation metrics.
+            hidden_test_source = str(result.get("hidden_test_source", "") or "missing")
+            for source in ("metadata", "local", "sandbox", "missing"):
+                metrics[f"hidden_test_from_{source}"] = float(hidden_test_source == source)
+            result = {**result, "metrics": metrics,
+                      "agent_finished": metrics["agent_finished"],
+                      "delivered": metrics["delivered"]}
+
+            logger.info(f"task done: resolved={result['resolved']} agent_finished={metrics['agent_finished']} delivered={metrics['delivered']}")
+            # Training signal = shaped reward (dense); evaluation metric (accuracy /
+            # pass@1 in validation) stays binary ``resolved``.
+            shaped = result.get("shaped_reward")
+            train_reward = float(shaped) if shaped is not None else float(result["resolved"])
             return TaskResult(
-                reward=float(result["resolved"]),
+                reward=train_reward,
                 accuracy=float(result["resolved"]),
                 finished=finished,
                 extra_info=result,
````

## 9.2 `uni_agent/tasks/gitchameleon/reward.py`

**修改目的**：修掉“取第一个代码块”造成的假阴性；把测试通过率变成稠密训练信号；让评分不依赖 agent 可写的沙箱文件；让 reward 可离线审计。

**操作步骤**：
1. 用 `_PLACEHOLDER_MARKERS` 过滤占位块，`_pick_final_block()` 优先取最后一个有效块（末块小于最大块一半时退回最长块）；
2. 新增 `parse_pytest_counts()` 解析 pytest 汇总行，`shaped_reward()` 做 stub 归一化；
3. hidden test 按 `metadata → datasets/hidden_tests → /app/hidden_tests` 三级取源，并记录 `hidden_test_source`；
4. 打分前 `rm -rf /tmp/hidden_tests && mkdir -p`，再写入答案与测试，避免上一轮残留被收集；
5. 有 `compat_libs_dir` 时拼 `LD_LIBRARY_PATH` 前缀，用该题 venv 的 python 跑 pytest；
6. `dump_reward_record()` 原子写入 `step_<N>/<eid>.json`（含 `agent_trace` 精简版）与 `.trajectory.json`。

**预期效果**：`resolved` 仍是二值评测指标；`shaped_reward` 在组内提供方差，缓解 GRPO 全 0/全 1；
`hidden_test_source` 让“退化到沙箱副本”可被发现；所有样本可按 step 离线复算。

````diff
diff --git a/uni_agent/tasks/gitchameleon/reward.py b/uni_agent/tasks/gitchameleon/reward.py
index 96e5de9..82ff711 100644
--- a/uni_agent/tasks/gitchameleon/reward.py
+++ b/uni_agent/tasks/gitchameleon/reward.py
@@ -1,31 +1,311 @@
 from __future__ import annotations
 
+import functools
+import json
 import logging
+import os
+import shlex
 import textwrap
 import time
 import uuid
+from pathlib import Path
 
 logger = logging.getLogger(__name__)
 
+# Repo-local copy of the benchmark's grading tests (byte-identical to
+# GitChameleonBenchmark/dataset/hidden_tests, 329 files). The trainer container
+# cannot see the host's benchmark checkout, so the reward stages the single
+# needed test into the sandbox from here instead of reading the image's copy.
+DEFAULT_LOCAL_HIDDEN_TESTS_DIR = str(
+    Path(__file__).resolve().parents[3] / "datasets" / "hidden_tests"
+)
 
-def extract_code(text: str) -> str:
-    """Extract the model's code completion from its answer.
 
-    Three-layer fallback (mirrors GitChameleon's ``extract_code``): prefer a
-    ``python`` fenced block, then any fenced block, then the raw text.
+# Code blocks containing these markers are prompt echoes / scratch drafts
+# rather than a final answer and must never be scored.
+_PLACEHOLDER_MARKERS = (
+    "[Your code here",
+    "[Additional code",
+    "[Your solution here",
+    "TODO",
+    "# ...",
+)
+
+
+def _pick_final_block(text: str, pattern: str) -> str | None:
+    """Pick the most likely *final answer* block for ``pattern``.
+
+    The GitChameleon benchmark's own ``extract_code`` takes the FIRST fenced
+    block, which is correct for its single-clean-block submission format but
+    wrong for agent transcripts: measured on 652 training sessions, 94.6% of
+    answers contain multiple blocks (thinking -> scratch drafts -> final
+    answer), and the first block is frequently a fragment (syntax error,
+    missing imports). 48% of the resulting failures were false negatives --
+    the last block passed the hidden tests. So: skip placeholder blocks, then
+    prefer the LAST candidate (final answers conventionally come last) and
+    break ties by length.
     """
     import re
 
-    match = re.search(r"```python(.*?)```", text, re.DOTALL)
-    if match:
-        return match.group(1)
-    match = re.search(r"```(.*?)```", text, re.DOTALL)
-    if match:
-        return match.group(1)
+    blocks = [m.group(1) for m in re.finditer(pattern, text, re.DOTALL)]
+    if not blocks:
+        return None
+    real = [b for b in blocks if not any(m in b for m in _PLACEHOLDER_MARKERS)]
+    pool = real or blocks
+    # Final answers conventionally come last; prefer the LAST block. Only fall
+    # back to the longest block when the last one is clearly a fragment
+    # (< half the size of the biggest candidate).
+    last = pool[-1]
+    longest = max(pool, key=lambda b: len(b.strip()))
+    if len(last.strip()) >= 0.5 * len(longest.strip()):
+        return last
+    return longest
+
+
+def extract_code(text: str) -> str:
+    """Extract the model's final code completion from its answer.
+
+    Order: the best ``python`` fenced block, then the best fenced block of any
+    language, else the raw text. "Best" = last non-placeholder block (see
+    :func:`_pick_final_block`). This intentionally differs from the
+    benchmark's first-block rule because the policy emits multi-block agent
+    transcripts rather than a single clean submission; the prompt additionally
+    asks for exactly one code block so both heuristics agree when obeyed.
+    """
+    block = _pick_final_block(text, r"```python\n(.*?)```")
+    if block is not None:
+        return block
+    block = _pick_final_block(text, r"```(?:[a-zA-Z0-9_+\-]*)\n(.*?)```")
+    if block is not None:
+        return block
     return textwrap.dedent(text)
 
 
-async def compute_reward(metadata: dict, sandbox, eval_timeout: float = 240.0) -> dict:
+# ---------------------------------------------------------------------------
+# Shaped training reward (patch 0006 "add testcase pass ratio into reward")
+#
+# Binary resolved=0/1 gives one bit per episode: with n=4 rollouts per prompt
+# most groups are all-0 or all-1, so the GRPO advantage is exactly 0 and the
+# actor update is a no-op (actor/loss and grad_norm pinned at 0 -- observed on
+# run 1201_1006 from step 3 on). The dense signal below keeps ``resolved`` as
+# the evaluation metric while the *training* reward gets partial credit for the
+# hidden tests that do pass.
+# ---------------------------------------------------------------------------
+def parse_pytest_counts(output: str | None) -> tuple[int, int]:
+    """Return ``(passed, total)`` from a pytest summary (``1 failed, 7 passed``)."""
+    import re as _re
+
+    text = output or ""
+    passed = failed = 0
+    for num, kind in _re.findall(r"(\d+) (failed|passed|error|errors)", text):
+        n = int(num)
+        if kind == "passed":
+            passed += n
+        else:
+            failed += n
+    return passed, passed + failed
+
+
+@functools.lru_cache(maxsize=4)
+def load_stub_baseline(path: str) -> dict:
+    """Load ``{example_id: {"passed": int, "total": int}}`` (unmodified starter results)."""
+    try:
+        with open(path, encoding="utf-8") as f:
+            data = json.load(f)
+        logger.info("loaded stub baseline: %d samples from %s", len(data), path)
+        return data
+    except Exception as exc:  # noqa: BLE001 - shaping degrades to stub=0
+        logger.warning("could not load stub baseline %s: %s", path, exc)
+        return {}
+
+
+def shaped_reward(
+    *,
+    passed: int,
+    total: int,
+    stub_passed: int = 0,
+    stub_total: int = 0,
+    alpha: float = 0.5,
+) -> float:
+    """Training reward: stub-normalised per-test success ratio + full-pass bonus.
+
+    ``ratio = clamp((p/n - s/n) / (1 - s/n), 0, 1)`` where ``s`` is the number of
+    hidden tests the *unmodified starter code* already passes for this sample, so
+    "do nothing" scores 0 and "all tests pass" scores 1. The final reward mixes it
+    with a full-pass bonus:
+
+        reward = alpha * ratio + (1 - alpha) * 1[p == n]
+
+    ``alpha=0.5`` keeps dense partial signal while making a resolved sample
+    strictly better than any partial one.
+    """
+    if total <= 0:
+        return 0.0
+    p_ratio = passed / total
+    s_ratio = (stub_passed / stub_total) if stub_total > 0 else 0.0
+    span = 1.0 - min(max(s_ratio, 0.0), 1.0)
+    if span <= 1e-9:
+        ratio = 0.0
+    else:
+        ratio = (p_ratio - s_ratio) / span
+    ratio = min(max(ratio, 0.0), 1.0)
+    full = 1.0 if passed >= total and total > 0 else 0.0
+    return float(alpha * ratio + (1.0 - alpha) * full)
+
+
+def _trunc(value: object, limit: int) -> object:
+    """Truncate long string/bytes to ``limit`` chars with an ellipsis marker."""
+    if not isinstance(value, str):
+        return value
+    if len(value) <= limit:
+        return value
+    return f"{value[:limit]}…[+{len(value) - limit} chars]"
+
+
+def _compact_agent_trace(agent_trace: dict | None) -> dict | None:
+    """Condense the agent transcript for the per-example reward record.
+
+    Keeps, per message: role, thinking/content (truncated), reasoning_content if the
+    model emits it separately, tool-call names + arguments (truncated), and tool
+    results (truncated). The full transcript is saved separately by
+    :func:`dump_reward_record` as ``<example_id>.trajectory.json``.
+    """
+    if not isinstance(agent_trace, dict):
+        return None
+    info = agent_trace.get("info") or {}
+    messages = agent_trace.get("messages") or []
+    compact = []
+    for msg in messages:
+        if not isinstance(msg, dict):
+            continue
+        entry: dict[str, object] = {"role": msg.get("role")}
+        if msg.get("content") is not None:
+            entry["content"] = _trunc(msg.get("content"), 2000)
+        if msg.get("reasoning_content") is not None:
+            entry["reasoning_content"] = _trunc(msg.get("reasoning_content"), 2000)
+        tool_calls = msg.get("tool_calls")
+        if tool_calls:
+            entry["tool_calls"] = [
+                {
+                    "name": (tc.get("function") or {}).get("name"),
+                    "arguments": _trunc((tc.get("function") or {}).get("arguments"), 1500),
+                }
+                for tc in tool_calls
+                if isinstance(tc, dict)
+            ]
+        if msg.get("role") == "tool":
+            entry["tool_call_id"] = msg.get("tool_call_id")
+            entry["name"] = msg.get("name")
+        compact.append(entry)
+    return {
+        "finished": agent_trace.get("finished"),
+        "info": {
+            k: info.get(k)
+            for k in ("steps", "num_tool_calls", "timeouts", "errors", "total_tokens", "termination_reason")
+            if k in info
+        },
+        "num_messages": len(messages),
+        "messages": compact,
+    }
+
+
+def dump_reward_record(
+    *,
+    metadata: dict,
+    code: str,
+    output: str | None,
+    exit_code: int | None,
+    eval_report: str | None,
+    resolved: bool,
+    prompt: object = None,
+    agent_trace: dict | None = None,
+) -> str | None:
+    """Write one per-example reward record to ``<root>/step_{n}/{example_id}.json``.
+
+    The root comes from ``GC_REWARD_LOG_DIR`` (set by ``run_train_adx.sh`` to the
+    experiment log dir ``.../logs/gc_v2_<mmdd_HHMM>`` and forwarded to the Ray
+    actors via the verl runtime_env). The global step and train/val partition are
+    injected by the framework through ``metadata["global_steps"]`` /
+    ``metadata["partition_id"]`` (see ``framework.py`` / ``task_runner.py``).
+
+    When ``agent_trace`` is provided (the react agent's transcript + stats), the
+    record also embeds a condensed trace (thinking / chain-of-thought / tool
+    calls / observations) and the FULL transcript is written to a sibling
+    ``<example_id>.trajectory.json``.
+
+    Best-effort: any failure only logs a warning -- it must never break the reward.
+    """
+    root = os.environ.get("GC_REWARD_LOG_DIR")
+    if not root:
+        return None
+    try:
+        example_id = str(metadata.get("example_id", "?"))
+        if "/" in example_id or "\\" in example_id:
+            example_id = example_id.replace("/", "_").replace("\\", "_")
+        step = metadata.get("global_steps")
+        step_dir = f"step_{int(step)}" if step is not None else "step_None"
+        out_dir = os.path.join(root, step_dir)
+        os.makedirs(out_dir, exist_ok=True)
+
+        if agent_trace:
+            # 1) full trajectory side-car file (thinking + every tool call + every observation)
+            traj_payload = {
+                "example_id": str(metadata.get("example_id", "?")),
+                "global_steps": int(step) if step is not None else None,
+                "partition_id": metadata.get("partition_id"),
+                "finished": agent_trace.get("finished"),
+                "info": agent_trace.get("info") or {},
+                "messages": agent_trace.get("messages") or [],
+            }
+            traj_path = os.path.join(out_dir, f"{example_id}.trajectory.json")
+            with open(f"{traj_path}.{os.getpid()}.tmp", "w", encoding="utf-8") as f:
+                json.dump(traj_payload, f, ensure_ascii=False, indent=2)
+            os.replace(f"{traj_path}.{os.getpid()}.tmp", traj_path)
+
+        record = {
+            "example_id": str(metadata.get("example_id", "?")),
+            "global_steps": int(step) if step is not None else None,
+            "partition_id": metadata.get("partition_id"),
+            "prompt": prompt if prompt is not None else metadata.get("prompt"),
+            "metadata_answer": metadata.get("answer", ""),
+            "extracted_code": code,
+            "output": output,
+            "exit_code": exit_code,
+            "eval_report": eval_report,
+            "resolved": bool(resolved),
+            "test_passed": metadata.get("_test_passed"),
+            "test_total": metadata.get("_test_total"),
+            "test_pass_ratio": ((metadata.get("_test_passed") or 0) / metadata.get("_test_total"))
+            if metadata.get("_test_total") else 0.0,
+            "stub_passed": metadata.get("_stub_passed"),
+            "stub_total": metadata.get("_stub_total"),
+            "shaped_reward": metadata.get("_shaped_reward"),
+            # metadata | local | sandbox | missing -- "sandbox" means the
+            # in-sandbox /app/hidden_tests copy was needed (deprecated path).
+            "hidden_test_source": metadata.get("_hidden_test_source"),
+            "agent_trace": _compact_agent_trace(agent_trace),
+        }
+        path = os.path.join(out_dir, f"{example_id}.json")
+        tmp = f"{path}.{os.getpid()}.tmp"
+        with open(tmp, "w", encoding="utf-8") as f:
+            json.dump(record, f, ensure_ascii=False, indent=2)
+        os.replace(tmp, path)
+        return path
+    except Exception as exc:  # noqa: BLE001 - best effort recording
+        logger.warning("reward dump failed for example %s: %s", metadata.get("example_id"), exc)
+        return None
+
+
+async def compute_reward(
+    metadata: dict,
+    sandbox,
+    eval_timeout: float = 240.0,
+    compat_libs_dir: str | None = None,
+    prompt: object = None,
+    agent_trace: dict | None = None,
+    stub_baseline_path: str | None = None,
+    reward_alpha: float = 0.5,
+) -> dict:
     """Score one GitChameleon instance inside the sandbox.
 
     Reward semantics (binary): run the *hidden* pytest tests against the
@@ -34,12 +314,24 @@ async def compute_reward(metadata: dict, sandbox, eval_timeout: float = 240.0) -
 
     The sandbox image (``gitchameleon/gcham_venv_<key>``) already contains the
     version-pinned venv and the hidden tests at ``/tmp/hidden_tests``.
+
+    ``compat_libs_dir`` is prepended to ``LD_LIBRARY_PATH`` when the sandbox base
+    image is newer than the one the venvs were built in: the pyenv interpreters
+    are Ubuntu 20.04 builds, so on a 22.04 base they need ``libffi.so.7`` /
+    ``libssl.so.1.1`` / ``libcrypto.so.1.1`` (see bootstrap.py).
     """
     result: dict = {
         "eval_completed": False,
         "eval_execution_time": None,
         "eval_report": None,
         "resolved": False,
+        # shaped-reward fields (training signal; ``resolved`` stays the binary metric)
+        "test_passed": 0,
+        "test_total": 0,
+        "test_pass_ratio": 0.0,
+        "stub_passed": 0,
+        "stub_total": 0,
+        "shaped_reward": 0.0,
     }
 
     example_id = metadata.get("example_id", "?")
@@ -53,24 +345,64 @@ async def compute_reward(metadata: dict, sandbox, eval_timeout: float = 240.0) -
         if venv_key
         else "/app/.dataset_venvs/gcham_venv_927f7310e738/bin/python"
     )
-    # Hidden test source: metadata overrides, else read from the mounted
-    # hidden-tests dir inside the sandbox.
+    # Hidden test source, in order: the sample metadata, the repo-local copy
+    # (``datasets/hidden_tests``), and only as a deprecated fallback the
+    # in-sandbox ``/app/hidden_tests``. The fallback matters because the image
+    # ships the grading tests inside the agent's own workspace: on 1211_0726 the
+    # policy learned to ``ls``/``cat``/``unittest`` them (0% -> 44% of rollouts
+    # over 51 steps), which inflates validation. ``task.py`` deletes that dir
+    # before the agent starts, so the fallback should never fire in training.
     hidden_test = metadata.get("hidden_test")
+    hidden_test_source = "metadata" if hidden_test else ""
+    local_path = Path(
+        os.environ.get("GCHAM_HIDDEN_TESTS_DIR", DEFAULT_LOCAL_HIDDEN_TESTS_DIR)
+    ) / f"test_sample_{example_id}.py"
     if not hidden_test:
+        try:
+            if local_path.is_file():
+                hidden_test = local_path.read_text(encoding="utf-8", errors="replace")
+                hidden_test_source = "local"
+        except OSError as exc:  # noqa: BLE001 - fall through to the sandbox copy
+            logger.warning("could not read hidden test from %s: %s", local_path, exc)
+    if not hidden_test:
+        logger.warning(
+            "hidden test for %s not in metadata nor %s -- falling back to the "
+            "in-sandbox copy /app/hidden_tests/test_sample_%s.py (deprecated: the "
+            "agent can read that file; task.py removes it before the agent runs)",
+            example_id, local_path, example_id,
+        )
         try:
             raw = await sandbox.read_file(
                 f"/app/hidden_tests/test_sample_{example_id}.py"
             )
             hidden_test = raw.decode("utf-8", errors="replace")
+            hidden_test_source = "sandbox"
         except Exception as exc:  # noqa: BLE001 - best effort
             logger.warning("could not read hidden test from sandbox: %s", exc)
             hidden_test = ""
+    result["hidden_test_source"] = hidden_test_source or "missing"
     if not hidden_test:
+        result = {**result, "eval_report": "hidden test unavailable in sandbox"}
+        dump_reward_record(
+            metadata=metadata,
+            code=code,
+            output=None,
+            exit_code=None,
+            eval_report="hidden test unavailable in sandbox",
+            resolved=False,
+            prompt=prompt,
+            agent_trace=agent_trace,
+        )
         return {**result, "resolved": False,
                 "eval_report": "hidden test unavailable in sandbox"}
 
-    # 1) Write the model's completion and the hidden tests into the sandbox.
-    await sandbox.exec_shell(f"mkdir -p {hidden_tests_dir}", timeout=30)
+    # 1) Recreate a clean staging dir so stale files from any earlier eval in
+    #    the same sandbox are never collected by pytest, then write the model's
+    #    completion and the hidden tests into it.
+    quoted_dir = shlex.quote(hidden_tests_dir)
+    await sandbox.exec_shell(
+        f"rm -rf {quoted_dir} && mkdir -p {quoted_dir}", timeout=30
+    )
     sample_path = f"{hidden_tests_dir}/sample_{example_id}.py"
     test_path = f"{hidden_tests_dir}/test_sample_{example_id}.py"
     await sandbox.write_file(sample_path, code)
@@ -81,20 +413,67 @@ async def compute_reward(metadata: dict, sandbox, eval_timeout: float = 240.0) -
         f"running eval for {example_id} (venv={venv_python}, timeout={eval_timeout:.0f}s)"
     )
     execution_t0 = time.perf_counter()
+    ld_prefix = ""
+    if compat_libs_dir:
+        # bash expands the default-value form, so an existing LD_LIBRARY_PATH is kept.
+        # (plain string, not f-string: the braces must reach bash unescaped)
+        ld_prefix = (
+            "LD_LIBRARY_PATH=" + shlex.quote(compat_libs_dir)
+            + '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} '
+        )
     resp = await sandbox.exec_shell(
-        f"{venv_python} -m pytest --disable-warnings -q {hidden_tests_dir}",
+        f"{ld_prefix}{venv_python} -m pytest --disable-warnings -q {hidden_tests_dir}",
         workdir="/tmp",
         timeout=eval_timeout,
     )
-    output, exit_code = resp.stdout, resp.exit_code
+    # Merge stderr like the benchmark's eval_sample does (stdout + stderr) so
+    # collection errors and tracebacks stay visible in eval_report.
+    output = (resp.stdout or "") + (resp.stderr or "")
+    exit_code = resp.exit_code
     execution_time = time.perf_counter() - execution_t0
 
+    logger.info(
+        f"eval {example_id}: extracted {len(code)} chars from answer "
+        f"({len(metadata.get('answer') or '')} chars), exit_code={exit_code}"
+    )
     result["eval_completed"] = exit_code == 0
     result["eval_exit_code"] = exit_code
     result["eval_execution_time"] = execution_time
     result["eval_report"] = output[-2000:] if isinstance(output, str) else ""
     result["resolved"] = exit_code == 0
 
+    # ---- shaped training reward: stub-normalised per-test ratio + full-pass bonus ----
+    passed, total = parse_pytest_counts(output)
+    stub = (load_stub_baseline(stub_baseline_path) if stub_baseline_path else {})
+    stub_entry = stub.get(str(example_id)) or {}
+    stub_passed = int(stub_entry.get("passed", 0) or 0)
+    stub_total = int(stub_entry.get("total", 0) or 0)
+    if total == 0 and result["resolved"]:
+        # e.g. zero tests collected but exit 0 -> treat as full pass of one case
+        passed, total = 1, 1
+    shaped = shaped_reward(
+        passed=passed,
+        total=total,
+        stub_passed=stub_passed,
+        stub_total=stub_total,
+        alpha=reward_alpha,
+    )
+    result.update(
+        {
+            "test_passed": passed,
+            "test_total": total,
+            "test_pass_ratio": (passed / total) if total else 0.0,
+            "stub_passed": stub_passed,
+            "stub_total": stub_total,
+            "shaped_reward": shaped,
+        }
+    )
+    logger.info(
+        "shaped reward for %s: passed=%d/%d stub=%d/%d -> ratio=%.3f shaped=%.3f (resolved=%s)",
+        example_id, passed, total, stub_passed, stub_total,
+        result["test_pass_ratio"], shaped, result["resolved"],
+    )
+
     if not result["resolved"]:
         logger.warning(
             f"instance {example_id} did not pass hidden tests "
@@ -102,4 +481,23 @@ async def compute_reward(metadata: dict, sandbox, eval_timeout: float = 240.0) -
         )
     logger.info(f"reward for {example_id}: resolved={result['resolved']}")
 
+    dump_reward_record(
+        metadata={
+            **metadata,
+            "_test_passed": result.get("test_passed"),
+            "_test_total": result.get("test_total"),
+            "_stub_passed": result.get("stub_passed"),
+            "_stub_total": result.get("stub_total"),
+            "_shaped_reward": result.get("shaped_reward"),
+            "_hidden_test_source": result.get("hidden_test_source"),
+        },
+        code=code,
+        output=output,
+        exit_code=exit_code,
+        eval_report=result["eval_report"],
+        resolved=result["resolved"],
+        prompt=prompt,
+        agent_trace=agent_trace,
+    )
+
     return result
````

## 9.3 `uni_agent/tasks/gitchameleon/bootstrap.py`

**修改目的**：远程 provider（agent_dx 的 gVisor 沙箱）看不到宿主文件系统，无法用 `host_path` 挂载，需要在每个沙箱内补齐该题的运行时。

**操作步骤**：
1. `ensure_runtime()` 先看 `bootstrap_sandbox_runtime`，false 直接返回（当前配方即如此）；
2. venv：检查 `<sandbox_venv_root>/gcham_venv_<key>/bin/python`，缺失才上传 `<data_root>/.dataset_venvs/...`；
3. pyenv：按 `pyenv_version_dirs` 映射上传解释器依赖的 pyenv 前缀（venv 是 `--copies` build）；
4. compat libs：`compat_libs_local_dir` 存在时上传 `libffi.so.7 / libssl.so.1.1 / libcrypto.so.1.1`；
5. 每个上传走 `_upload()`：仅对 502/503/504、连接重置、超时等 transient 错误重试 3 次，指数退避。

**预期效果**：裸镜像也能跑通 hidden pytest；所有步骤幂等（已存在即跳过），当前镜像场景零额外开销；
上传失败只 warning，不会让整条 rollout 崩溃。

````diff
diff --git a/uni_agent/tasks/gitchameleon/bootstrap.py b/uni_agent/tasks/gitchameleon/bootstrap.py
new file mode 100644
index 0000000..93bc216
--- /dev/null
+++ b/uni_agent/tasks/gitchameleon/bootstrap.py
@@ -0,0 +1,178 @@
+"""Prepare the per-sandbox runtime GitChameleon needs when the provider has no host mounts.
+
+GitChameleon's reward runs the hidden pytest suite inside a *version-locked* venv
+(``.dataset_venvs/gcham_venv_<key>``). Two facts make that hard on a remote
+sandbox provider:
+
+1. the venv's interpreter is a *copied* pyenv build (``--copies``, see
+   ``create_venvs.py``) that still needs its pyenv prefix (``/root/.pyenv/versions/<pyver>``)
+   for ``libpython*.so`` and the stdlib -- the venv alone dies with
+   ``error while loading shared libraries: libpython3.7m.so.1.0``;
+2. this host's ``/mnt/sdc1/...`` is **not** visible from the ADX workers: they are
+   gVisor (runsc) containers on a different cluster, so a ``host_path`` mount fails
+   at create time with
+   ``runsc create ... cannot read client sync file: waiting for sandbox to start``.
+
+So instead of mounting, the task *uploads* the two trees the current sample needs,
+straight from the host that runs the rollout:
+
+    <data_root>/.dataset_venvs/gcham_venv_<key>  ->  <sandbox_venv_root>/gcham_venv_<key>
+    <pyenv_versions_root>/<pyenv dir>            ->  <sandbox_pyenv_root>/<pyenv dir>
+
+Measured on the ADX cluster (2026-11-24): 172 MB venv in ~3 s, 2 GB venv in
+~20 s (~55 MB/s), pyenv runtime (~200 MB) in ~3 s -- once per sandbox, and the
+venv is skipped when the image already ships it (e.g. ``provider: docker`` with
+the ``gitchameleon/gcham_venv_<key>`` image, where the marker is present).
+"""
+
+from __future__ import annotations
+
+import asyncio
+import logging
+import os
+import time
+from typing import TYPE_CHECKING, Any
+
+if TYPE_CHECKING:
+    from uni_agent.sandbox import Sandbox
+    from .task import GitChameleonTaskConfig
+
+logger = logging.getLogger(__name__)
+
+#: Max attempts for a single venv/pyenv/compat-lib upload (transient 5xx retried).
+_UPLOAD_MAX_ATTEMPTS = 3
+
+
+async def _exists(sandbox: Sandbox, path: str) -> bool:
+    """Best-effort remote existence check (missing path / exec failure -> False)."""
+    try:
+        result = await sandbox.exec(["test", "-e", path], timeout=60)
+    except Exception:  # noqa: BLE001 - a probe must never break the episode
+        return False
+    return result.exit_code == 0
+
+
+def _is_transient_upload_error(exc: BaseException) -> bool:
+    """True for infra hiccups worth retrying (ADX data-plane 5xx / proxy / timeout)."""
+    text = f"{type(exc).__name__}: {exc}".lower()
+    markers = (
+        "http 502", "http 503", "http 504", "502", "503", "504",
+        "connection error", "connection reset", "connection refused",
+        "timed out", "timeout", "proxyerror", "gateway time-out", "bad gateway",
+    )
+    return any(m in text for m in markers)
+
+
+async def _upload(sandbox: Sandbox, local_path: str, remote_path: str, label: str) -> float:
+    """Upload a file/dir, returning the elapsed seconds.
+
+    Retries transient ADX data-plane failures (observed live: HTTP 502 on the
+    venv upload, hitting every concurrent session at the same moment and killing
+    the training step with "All rollouts failed"). A failed upload is retried
+    with backoff; only persistent errors propagate.
+    """
+    last_exc: Exception | None = None
+    delay = 5.0
+    for attempt in range(1, _UPLOAD_MAX_ATTEMPTS + 1):
+        t0 = time.time()
+        try:
+            logger.info(
+                "gitchameleon bootstrap: uploading %s %s -> %s (attempt %d/%d)",
+                label, local_path, remote_path, attempt, _UPLOAD_MAX_ATTEMPTS,
+            )
+            await sandbox.upload(local_path, remote_path)
+            elapsed = time.time() - t0
+            logger.info("gitchameleon bootstrap: %s ready in %.1fs", label, elapsed)
+            return elapsed
+        except Exception as exc:  # noqa: BLE001 - classified below
+            last_exc = exc
+            if attempt >= _UPLOAD_MAX_ATTEMPTS or not _is_transient_upload_error(exc):
+                raise
+            logger.warning(
+                "gitchameleon bootstrap: %s upload attempt %d/%d failed (%s); "
+                "retrying in %.0fs",
+                label, attempt, _UPLOAD_MAX_ATTEMPTS, exc, delay,
+            )
+            await asyncio.sleep(delay)
+            delay = min(delay * 2, 60.0)
+    raise RuntimeError(f"upload of {local_path} failed: {last_exc}")  # pragma: no cover
+
+
+async def ensure_runtime(
+    sandbox: Sandbox,
+    metadata: dict[str, Any],
+    cfg: "GitChameleonTaskConfig",
+) -> dict[str, float]:
+    """Make the sample's venv (and its pyenv runtime) present at the paths reward uses.
+
+    Idempotent and non-fatal: if the local source is missing the episode still runs
+    (the reward then reports "hidden test unavailable"/import errors instead of the
+    whole rollout crashing), so a broken mount never blocks the batch.
+    """
+    timings: dict[str, float] = {}
+    if not cfg.bootstrap_sandbox_runtime:
+        return timings
+
+    venv_key = str(metadata.get("venv_key") or "")
+    python_version = str(metadata.get("python_version") or "")
+    if not venv_key:
+        logger.warning("gitchameleon bootstrap: sample has no venv_key; skipping")
+        return timings
+
+    await sandbox.exec_shell(f"mkdir -p {cfg.sandbox_venv_root} /app", timeout=120)
+
+    # 1) the version-locked venv
+    venv_name = f"gcham_venv_{venv_key}"
+    remote_venv = f"{cfg.sandbox_venv_root}/{venv_name}"
+    if await _exists(sandbox, f"{remote_venv}/bin/python"):
+        logger.info("gitchameleon bootstrap: %s already present", remote_venv)
+    elif not cfg.data_root:
+        logger.warning("gitchameleon bootstrap: data_root is unset; %s will be missing", remote_venv)
+    else:
+        local_venv = os.path.join(cfg.data_root, ".dataset_venvs", venv_name)
+        if not os.path.isdir(local_venv):
+            logger.warning("gitchameleon bootstrap: local venv missing: %s", local_venv)
+        else:
+            timings["venv_seconds"] = await _upload(sandbox, local_venv, remote_venv, "venv")
+
+    # 2) the pyenv prefix the venv interpreter links against
+    pyenv_dir = cfg.pyenv_version_dirs.get(python_version)
+    if not pyenv_dir:
+        logger.warning(
+            "gitchameleon bootstrap: no pyenv dir mapped for python %r (have %s)",
+            python_version,
+            sorted(cfg.pyenv_version_dirs),
+        )
+        return timings
+
+    remote_pyenv = f"{cfg.sandbox_pyenv_root}/{pyenv_dir}"
+    marker = f"{remote_pyenv}/lib/python{python_version}"
+    if await _exists(sandbox, marker):
+        logger.info("gitchameleon bootstrap: %s already present", remote_pyenv)
+    elif not cfg.pyenv_versions_root:
+        logger.warning("gitchameleon bootstrap: pyenv_versions_root is unset; %s will be missing", remote_pyenv)
+    else:
+        local_pyenv = os.path.join(cfg.pyenv_versions_root, pyenv_dir)
+        if not os.path.isdir(local_pyenv):
+            logger.warning("gitchameleon bootstrap: local pyenv runtime missing: %s", local_pyenv)
+        else:
+            await sandbox.exec_shell(f"mkdir -p {cfg.sandbox_pyenv_root}", timeout=120)
+            timings["pyenv_seconds"] = await _upload(sandbox, local_pyenv, remote_pyenv, "pyenv runtime")
+
+    # 3) Ubuntu-20.04 compat libs the pyenv interpreters need on a newer base
+    #    image (swe-rebench / swe-bench-verified bases are Ubuntu 22.04, which
+    #    ships libffi.so.8 and libssl.so.3; the venvs were built against
+    #    libffi.so.7 / libssl.so.1.1 / libcrypto.so.1.1). ~3.5 MB, cheap.
+    if cfg.compat_libs_local_dir:
+        remote_compat = cfg.sandbox_compat_libs_root
+        if await _exists(sandbox, f"{remote_compat}/libssl.so.1.1"):
+            logger.info("gitchameleon bootstrap: compat libs already present at %s", remote_compat)
+        elif not os.path.isdir(cfg.compat_libs_local_dir):
+            logger.warning("gitchameleon bootstrap: local compat libs missing: %s", cfg.compat_libs_local_dir)
+        else:
+            await sandbox.exec_shell(f"mkdir -p {remote_compat}", timeout=120)
+            timings["compat_libs_seconds"] = await _upload(
+                sandbox, cfg.compat_libs_local_dir, remote_compat, "compat libs"
+            )
+
+    return timings
````

## 9.4 `uni_agent/tasks/gitchameleon/preprocess.py`

**修改目的**：把 328 行原始 benchmark 变成“自包含”的训练样本：题目、starter、venv 标识、隐藏测试都随行下发，不依赖沙箱挂载。

**操作步骤**：
1. 新增 `FILE_TMPL_PROB / FILE_TMPL_NOPROB` 与 `comment_block()`，生成 D-variant 的 `sample_<id>.py` 内容（多行 problem 也全部注释）；
2. `generate_venv_cache_key()` 用 `python_version-library-version-extra_deps` 的 sha256 前 12 位作为 `venv_key`；
3. 组装 metadata：`hidden_test`、`reference_answer`、`sample_file_content`、`sample_variant`；
4. 生成 `task_config`（`name` + `sandbox.image=gitchameleon/gcham_venv_<key>` + metadata）；
5. 同时把 starter 写到 `sample_out_dir/d_samples/` 便于人工检查。

**预期效果**：样本落到任意 provider 都能自洽；prompt 由 yaml 运行时渲染（改 prompt 不用重造 parquet）；
preprocess 与 reward 共用同一个 `venv_key` 生成函数，解释器不会漂移；多行 problem 不再让 starter 语法错误。

````diff
diff --git a/uni_agent/tasks/gitchameleon/preprocess.py b/uni_agent/tasks/gitchameleon/preprocess.py
index 12a424b..9e85741 100644
--- a/uni_agent/tasks/gitchameleon/preprocess.py
+++ b/uni_agent/tasks/gitchameleon/preprocess.py
@@ -32,11 +32,64 @@ from pathlib import Path
 # Canonical dataset location on this machine (verified: 328 rows, 0 diff vs
 # the official GitHub clone; 99 unique venvs already built under
 # GitChameleonBenchmark/.dataset_venvs/).
-DEFAULT_DATASET_JSONL = (
-    "/path/to/GitChameleonBenchmark/dataset/dataset.jsonl"
+DEFAULT_BENCHMARK_ROOT = "/path/to/GitChameleonBenchmark"
+DEFAULT_DATASET_JSONL = f"{DEFAULT_BENCHMARK_ROOT}/dataset/dataset.jsonl"
+DEFAULT_HIDDEN_TESTS_DIR = f"{DEFAULT_BENCHMARK_ROOT}/dataset/hidden_tests"
+DEFAULT_GROUND_TRUTH_JSONL = f"{DEFAULT_BENCHMARK_ROOT}/dataset/ground_truth_solutions.jsonl"
+DEFAULT_SAMPLE_OUT_DIR = f"{DEFAULT_BENCHMARK_ROOT}/prompts"
+
+# GitChameleon D-variant sample-file templates (paper Fig.21b); the agent receives
+# only PROMPT_TMPL (YAML prompt_template) and must edit this file in-sandbox, then
+# save the completed file to output/. Mirrors docs/GitChameleon2.0/prompt_ai_coding.py
+# (FILE_TMPL_PROB / FILE_TMPL_NOPROB) so preprocess embeds the exact content.
+FILE_TMPL_PROB = (
+    "# Complete using the following libraries and/or extra dependencies and their versions:\n"
+    "# problem statement: {problem}\n"
+    "# library: {library}\n"
+    "# version: {version}\n"
+    "# extra_dependencies: {extra_dependencies}\n"
+    "{starting_code}"
+)
+
+FILE_TMPL_NOPROB = (
+    "# Complete using the following libraries and/or extra dependencies and their versions:\n"
+    "# library: {library}\n"
+    "# version: {version}\n"
+    "# extra_dependencies: {extra_dependencies}\n"
+    "{starting_code}"
 )
 
 
+def comment_block(text: str) -> str:
+    """Render a free-form field as an all-commented block.
+
+    ``FILE_TMPL_*`` only prefixes the *first* line with ``'# '``, so a field whose
+    value carries internal newlines (18 / 328 GitChameleon problems are wrapped by
+    hand across several lines, e.g. example 113) would leave bare prose lines
+    inside ``sample_<id>.py`` and make the starter unparseable. Such a row can
+    never be won -- the hidden test cannot import the module no matter how good
+    the completion is. Prefixing every continuation line keeps the file legal;
+    single-line fields render byte-identically to before.
+    """
+    lines = (text or "").strip().splitlines() or [""]
+    return "\n# ".join(lines)
+
+
+def build_sample_file_content(row: dict, include_problem: bool = True) -> str:
+    """Render the ``sample_{example_id}.py`` starter file the D-prof agent edits."""
+    tmpl = FILE_TMPL_PROB if include_problem else FILE_TMPL_NOPROB
+    return (
+        tmpl.format(
+            problem=comment_block(row.get("problem")),
+            library=row.get("library", ""),
+            version=row.get("version", ""),
+            extra_dependencies=(row.get("additional_dependencies") or "none"),
+            starting_code=row.get("starting_code", ""),
+        )
+        + "\n"
+    )
+
+
 def generate_venv_cache_key(
     python_version: str, library: str, version: str, extra_deps: str
 ) -> str:
@@ -52,6 +105,10 @@ def generate_venv_cache_key(
 def build_gitchameleon_dataset(
     dataset_path: str = DEFAULT_DATASET_JSONL,
     max_instances: int | None = None,
+    hidden_tests_dir: str | None = DEFAULT_HIDDEN_TESTS_DIR,
+    ground_truth_path: str | None = DEFAULT_GROUND_TRUTH_JSONL,
+    include_problem: bool = True,
+    sample_out_dir: str | None = DEFAULT_SAMPLE_OUT_DIR,
 ) -> "list[dict]":
     rows: list[dict] = []
     with open(dataset_path, "r", encoding="utf-8") as f:
@@ -66,7 +123,21 @@ def build_gitchameleon_dataset(
         rows = rows[: max_instances]
         print(f"Capped to {len(rows)} instances", flush=True)
 
+    # Official ground truth: complete runnable modules (dataset.jsonl's
+    # `solution` is only the indented function body, useless for oracle scoring).
+    reference_answers: dict[str, str] = {}
+    if ground_truth_path and os.path.isfile(ground_truth_path):
+        with open(ground_truth_path, "r", encoding="utf-8") as f:
+            for line in f:
+                line = line.strip()
+                if not line:
+                    continue
+                rec = json.loads(line)
+                reference_answers[str(rec.get("example_id"))] = rec.get("answer", "")
+        print(f"Loaded {len(reference_answers)} reference answers from {ground_truth_path}", flush=True)
+
     samples: list[dict] = []
+    hidden_found = 0
     for row in rows:
         example_id = str(row["example_id"])
         library = row["library"]
@@ -77,14 +148,44 @@ def build_gitchameleon_dataset(
             python_version, library, version, extra_deps
         )
 
+        # Hidden tests are tiny (~2 KB each, 1.7 MB total) so they ride the row
+        # instead of a sandbox mount: remote providers (agent_dx) cannot see this
+        # host's filesystem, and the reward falls back to a sandbox path only when
+        # this field is absent.
+        hidden_test = ""
+        if hidden_tests_dir:
+            hidden_path = os.path.join(hidden_tests_dir, f"test_sample_{example_id}.py")
+            if os.path.isfile(hidden_path):
+                with open(hidden_path, "r", encoding="utf-8") as f:
+                    hidden_test = f.read()
+                hidden_found += 1
+
         # Agent-facing prompt: the version-conditioned code completion task.
         # The agent only sees the library pin, the natural-language problem,
         # and the stub code -- never the solution or the hidden tests.
         user_content = (
-            f"Library: {library}=={version} | Python: {python_version}\n"
-            f"{row['problem']}\n"
-            f"```python\n{row['starting_code']}```"
+            "1. Required Library:\n\n"
+            + f"{row['library']}=={row['version']}"
+            + "\n\n\n2. Python version:\n\n"
+            + row["python_version"]
+            + "\n\n\n3. Coding Problem:\n\n"
+            + row["problem"]
+            + "\n\n\n4. Starter Code:\n\n"
+            + row["starting_code"]
+            + "\n"
         )
+        # D-variant sample file: the agent edits <sample_dir>/sample_<id>.py in the
+        # sandbox and saves the completed module to <sample_dir>/output/. The
+        # content rides the row (like hidden_test) because agent_dx sandboxes cannot
+        # mount this host's filesystem; it is also written to ``sample_out_dir`` so
+        # the exact files can be inspected / re-used locally.
+        sample_file = build_sample_file_content(row, include_problem=include_problem)
+        if sample_out_dir:
+            sample_dir_path = os.path.join(sample_out_dir, "d_samples")
+            os.makedirs(sample_dir_path, exist_ok=True)
+            with open(os.path.join(sample_dir_path, f"sample_{example_id}.py"), "w", encoding="utf-8") as f:
+                f.write(sample_file)
+
         metadata = {
             "example_id": example_id,
             "library": library,
@@ -96,6 +197,10 @@ def build_gitchameleon_dataset(
             "test": row["test"],
             "additional_dependencies": extra_deps,
             "venv_key": venv_key,
+            "hidden_test": hidden_test,
+            "reference_answer": reference_answers.get(example_id, ""),
+            "sample_file_content": sample_file,
+            "sample_variant": "prob" if include_problem else "no-prob",
         }
         task_config = {
             "name": "gitchameleon",
@@ -130,14 +235,61 @@ if __name__ == "__main__":
         default=None,
         help="Optional cap on the number of instances kept (smoke testing).",
     )
+    parser.add_argument(
+        "--hidden-tests-dir",
+        default=DEFAULT_HIDDEN_TESTS_DIR,
+        help="Directory with test_sample_<id>.py hidden tests; carried on each row so "
+        "sandbox providers without host mounts still score correctly. "
+        "Pass an empty string to disable.",
+    )
+    parser.add_argument(
+        "--ground-truth-path",
+        default=DEFAULT_GROUND_TRUTH_JSONL,
+        help="ground_truth_solutions.jsonl providing the oracle `reference_answer` "
+        "(complete modules, not just function bodies). Pass an empty string to disable.",
+    )
+    parser.add_argument(
+        "--sample-variant",
+        choices=["prob", "no-prob"],
+        default="prob",
+        help="D-variant sample file template: 'prob' keeps the problem-statement comment "
+        "(FILE_TMPL_PROB), 'no-prob' omits it (FILE_TMPL_NOPROB, paper Table 3 ablation).",
+    )
+    parser.add_argument(
+        "--sample-out-dir",
+        default=DEFAULT_SAMPLE_OUT_DIR,
+        help="Host directory where sample_<id>.py files are also written for inspection; "
+        "pass an empty string to skip writing files (content still rides each row).",
+    )
+    parser.add_argument(
+        "--allow-missing-hidden-tests",
+        action="store_true",
+        help="Do not fail when some rows have no hidden test file.",
+    )
     args = parser.parse_args()
 
     save_dir = os.path.expanduser(args.local_save_dir)
     os.makedirs(save_dir, exist_ok=True)
 
     samples = build_gitchameleon_dataset(
-        dataset_path=args.dataset_path, max_instances=args.max_instances
+        dataset_path=args.dataset_path,
+        max_instances=args.max_instances,
+        hidden_tests_dir=args.hidden_tests_dir or None,
+        ground_truth_path=args.ground_truth_path or None,
+        include_problem=args.sample_variant != "no-prob",
+        sample_out_dir=args.sample_out_dir or None,
+    )
+    missing = [s for s in samples if not s["extra_info"]["tools_kwargs"]["task"]["metadata"]["hidden_test"]]
+    print(
+        f"Hidden tests embedded: {len(samples) - len(missing)}/{len(samples)}",
+        flush=True,
     )
+    if missing and not args.allow_missing_hidden_tests:
+        raise SystemExit(
+            f"{len(missing)} rows have no hidden test (first: example_id="
+            f"{missing[0]['extra_info']['tools_kwargs']['task']['metadata']['example_id']}). "
+            "Check --hidden-tests-dir, or pass --allow-missing-hidden-tests."
+        )
     out_path = f"{save_dir}/gitchameleon.parquet"
     import pandas as pd
 
````

## 9.5 `uni_agent/framework/framework.py`

**修改目的**：给黑盒 agent 补可观测性（真实多轮），并在训练侧兜住超长轨迹与“全失败但无日志”的两类稳定性问题。

**操作步骤**：
1. `_mask_runs()` + `render_trajectory_transcript()`：按 `response_mask` 的连续段切分，`mask=1` 标 `[turn i/N | assistant]`，`mask=0` 标 `[context i/M | observation]`；
2. 初始化时读 `max_response_length` 得到 `_train_response_cap`；单条轨迹超限时同步截断 `responses / response_mask / response_logprobs`；
3. rollout 全失败时把 `failure_reasons` 提升为 ERROR，并额外打印第一个失败的完整 traceback；
4. `tools_kwargs` 注入 `_global_steps / _partition_id`，`sample_fields` 也带 `_partition_id`；
5. 每个 session 落 `<stem>_transcript.txt`（上限 200k 字符）。

**预期效果**：`*_transcript.txt` 可直接阅读/对比，`trajectory.json` 不再是单条 user；
batch 不会被单条超长样本 pad 到爆；全失败批次能在 driver 日志里直接看到根因。

````diff
diff --git a/uni_agent/framework/framework.py b/uni_agent/framework/framework.py
index 9165d2f..cea7300 100644
--- a/uni_agent/framework/framework.py
+++ b/uni_agent/framework/framework.py
@@ -225,6 +225,13 @@ def _list_of_tq_fields_to_tensordict(fields: list[dict[str, object]]) -> TensorD
 def _attach_runner_reward_info(trajectories: list[Trajectory], task_result: TaskResult) -> list[Trajectory]:
     """Preserve runner scoring context separately from final reward metrics."""
     task_metrics = {} if task_result.accuracy is None else {"acc": task_result.accuracy}
+    # Carry the task's extra per-session metrics (agent_finished / delivered /
+    # pass1 ...) into the reward worker, otherwise validation would only report
+    # acc/score and drop them.
+    if isinstance(task_result.extra_info, dict):
+        extra_metrics = task_result.extra_info.get("metrics")
+        if isinstance(extra_metrics, dict):
+            task_metrics = {**task_metrics, **extra_metrics}
     return [
         replace(
             traj,
@@ -292,6 +299,124 @@ def _trajectory_to_reward_dataproto(trajectory, sample_fields, task_result: Task
     return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)
 
 
+# ---------------------------------------------------------------------------
+# Decoded, turn-annotated transcript of a gateway session (patch 0008 + turn info)
+#
+# Black-box agents (jiuwenswarm) never surface their internal turns through
+# AgentResult, but their whole interaction with the model flows through the
+# gateway, which records every session as ``trajectory.npz``. Decoding
+# ``prompt_ids + response_ids`` gives the agent's real conversation:
+#
+#   response_mask == 1  -> tokens the model generated (an assistant turn)
+#   response_mask == 0  -> interstitial context (tool observations, the next
+#                          turn's scaffolding, ...) that the model never emitted
+#
+# Splitting on the mask therefore recovers the actual turn structure, which a
+# flat decode loses. Rendering one labelled block per run of equal mask values
+# makes the archive directly readable (and diff-able) without re-decoding npz.
+# ---------------------------------------------------------------------------
+_TRANSCRIPT_MAX_CHARS = 200_000
+
+
+def _mask_runs(mask: list[int]) -> list[tuple[int, int, int]]:
+    """Split ``mask`` into ``(value, start, end)`` runs (end exclusive)."""
+    runs: list[tuple[int, int, int]] = []
+    start = 0
+    for i in range(1, len(mask) + 1):
+        if i == len(mask) or mask[i] != mask[start]:
+            runs.append((int(mask[start]), start, i))
+            start = i
+    return runs
+
+
+def render_trajectory_transcript(
+    trajectories: list,
+    tokenizer,
+    *,
+    session_id: str | None = None,
+    include_prompt: bool = True,
+    max_chars: int = _TRANSCRIPT_MAX_CHARS,
+) -> str:
+    """Render ``trajectories`` as a turn-annotated plain-text transcript.
+
+    Layout per rollout::
+
+        ==================================================================
+        rollout 0 | session=sample-3-rollout-0-abc | turns=7 | prompt=19136 tok | response=2462 tok | finished=True | reward=0.5
+        ==================================================================
+        [prompt] 19136 tok
+        <decoded prompt>
+        [turn 1/7 | assistant | 214 tok]
+        <decoded model output>
+        [context 1/6 | observation | 87 tok]
+        <decoded interstitial tokens (tool result / next prompt)>
+        [turn 2/7 | assistant | 199 tok]
+        ...
+
+    ``num_turns`` is only a hint (it counts chat turns known to the gateway);
+    the per-block numbering below is derived from ``response_mask`` and is what
+    the archive actually contains. ``max_chars`` caps the whole document.
+    """
+    chunks: list[str] = []
+    for idx, traj in enumerate(trajectories):
+        prompt_ids = list(getattr(traj, "prompt_ids", None) or [])
+        response_ids = list(getattr(traj, "response_ids", None) or [])
+        mask = list(getattr(traj, "response_mask", None) or [])
+        if not response_ids and not prompt_ids:
+            continue
+        header = (
+            f"rollout {idx}"
+            f" | session={session_id or getattr(traj, 'session_id', None) or '?'}"
+            f" | turns={getattr(traj, 'num_turns', 0)}"
+            f" | prompt={len(prompt_ids)} tok"
+            f" | response={len(response_ids)} tok"
+            f" | finished={getattr(traj, 'finished', None)}"
+            f" | reward={getattr(traj, 'reward_score', None)}"
+        )
+        bar = "=" * min(len(header), 110)
+        chunks.append(f"{bar}\n{header}\n{bar}")
+
+        if include_prompt and prompt_ids:
+            try:
+                prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True)
+            except Exception:  # noqa: BLE001 - decode is best effort
+                prompt_text = ""
+            if prompt_text:
+                chunks.append(f"[prompt] {len(prompt_ids)} tok\n{prompt_text}")
+
+        if not mask or len(mask) != len(response_ids):
+            # no usable mask: fall back to one flat block
+            try:
+                text = tokenizer.decode(response_ids, skip_special_tokens=True)
+            except Exception:  # noqa: BLE001
+                text = ""
+            chunks.append(f"[response] {len(response_ids)} tok (no response_mask)\n{text}")
+            continue
+
+        turn_no = 0
+        runs = _mask_runs(mask)
+        total_turns = sum(1 for value, _, _ in runs if value == 1)
+        ctx_no = 0
+        for value, start, end in runs:
+            seg = response_ids[start:end]
+            try:
+                text = tokenizer.decode(seg, skip_special_tokens=True)
+            except Exception:  # noqa: BLE001
+                text = "<decode failed>"
+            if value == 1:
+                turn_no += 1
+                label = f"[turn {turn_no}/{total_turns} | assistant | {len(seg)} tok]"
+            else:
+                ctx_no += 1
+                label = f"[context {ctx_no}/{len(runs) - total_turns} | observation | {len(seg)} tok]"
+            chunks.append(f"{label}\n{text}")
+
+    doc = "\n\n".join(chunks)
+    if len(doc) > max_chars:
+        doc = doc[:max_chars] + f"\n\n... [transcript truncated, {len(doc) - max_chars} chars dropped]"
+    return doc
+
+
 class GatewayAgentFramework(AgentFramework):
     """Reference AgentFramework implementation for Gateway-backed agent loops.
 
@@ -338,6 +463,20 @@ class GatewayAgentFramework(AgentFramework):
             logger.info("No streaming reward worker handles; using the non-streaming reward path")
         self._processor = processor
         self._rollout_config = rollout_config
+        # Train-side cap for one trajectory's total response tokens (patch 0007).
+        # Agent mode does not truncate: an over-long multi-turn episode pads the
+        # whole batch (up to 65536 tokens) and the megatron loss degenerates
+        # (NaN / grad_norm frozen at 0, val pass@1 29% -> 2%). Must match
+        # data.max_response_length. Reward is unaffected -- it is scored on the
+        # file the agent saved, not on these tokens.
+        cfg_resp = None
+        if rollout_config:
+            cfg_resp = rollout_config.get("max_response_length") or rollout_config.get("response_length")
+        try:
+            self._train_response_cap = int(cfg_resp) if cfg_resp else None
+        except (TypeError, ValueError):
+            self._train_response_cap = None
+        logger.info("trajectory response cap for training: %s tokens", self._train_response_cap)
         self._runner_semaphores: dict[str, asyncio.Semaphore] = {}
         self._semaphore_loop: asyncio.AbstractEventLoop | None = None
         self._log_dir = log_dir
@@ -524,6 +663,10 @@ class GatewayAgentFramework(AgentFramework):
             partition_id=partition_id,
             num_sessions=num_sessions,
         )
+        if stats["num_success_outputs"] == 0 and stats["failure_reasons"]:
+            # Promote the reasons to ERROR: an info-level line is invisible when
+            # the only symptom is the RuntimeError raised right below.
+            logger.error("all rollouts failed; reasons (first 5): %s", stats["failure_reasons"][:5])
         logger.info(
             "generate_sequences summary: num_input_prompts=%s num_success_sessions=%s "
             "num_failed_sessions=%s num_success_outputs=%s num_unfinished_episodes=%s "
@@ -562,7 +705,10 @@ class GatewayAgentFramework(AgentFramework):
         for sample_index in range(len(prompts)):
             tasks.append(
                 self._run_prompt_rollouts(
-                    sample_fields=self._extract_sample_fields(prompts=prompts, sample_index=sample_index),
+                    sample_fields={
+                        **self._extract_sample_fields(prompts=prompts, sample_index=sample_index),
+                        "_partition_id": partition_id,
+                    },
                     sample_index=sample_index,
                     global_steps=global_steps,
                     partition_id=partition_id,
@@ -581,11 +727,21 @@ class GatewayAgentFramework(AgentFramework):
             "num_failed_uids": 0,
             "failure_reasons": failure_reasons,
         }
-        for outcome in outcomes:
+        for prompt_index, outcome in enumerate(outcomes):
             if isinstance(outcome, Exception):
                 stats["num_failed_sessions"] += num_sessions
                 stats["num_failed_uids"] += 1
                 failure_reasons.append(_short_failure_reason(outcome))
+                # `_short_failure_reason` keeps one line; a first-failure
+                # traceback is what actually makes an all-failed batch
+                # diagnosable from the driver log.
+                if stats["num_failed_uids"] == 1:
+                    logger.error(
+                        "prompt %d failed (%s); first failure traceback follows",
+                        prompt_index,
+                        _short_failure_reason(outcome),
+                        exc_info=outcome,
+                    )
                 continue
             # Propagate control-flow exceptions such as CancelledError/SystemExit;
             # only ordinary Exceptions are treated as isolated rollout failures.
@@ -788,6 +944,10 @@ class GatewayAgentFramework(AgentFramework):
         tools_kwargs = sample_fields.get("tools_kwargs")
         tools_kwargs = dict(tools_kwargs or {})
         tools_kwargs["_trace_identity"] = trace_identity
+        # Carry the trainer's global step + train/val partition on the sample so
+        # the runner (and the task's reward) can record per-step artifacts.
+        tools_kwargs["_global_steps"] = global_steps
+        tools_kwargs["_partition_id"] = sample_fields.get("_partition_id", "train")
         # Runners without a function never load one and pay no message copy.
         select_fn = self._select_functions.get(runner_name)
         async with _log_scope(parent_log):
@@ -889,6 +1049,13 @@ class GatewayAgentFramework(AgentFramework):
             # Framework-owned trajectory representation of the session result;
             # scorer metadata remains a separate Worker output channel.
             task_metrics = {} if task_result.accuracy is None else {"acc": task_result.accuracy}
+            # Tasks may report extra per-session metrics (e.g. agent finished
+            # normally, solution file actually delivered); they ride the same
+            # metrics dict so the trainer aggregates them per validation/test.
+            if isinstance(task_result.extra_info, dict):
+                extra_metrics = task_result.extra_info.get("metrics")
+                if isinstance(extra_metrics, dict):
+                    task_metrics = {**task_metrics, **extra_metrics}
             if session_trajectories:
                 session_trajectories = [
                     replace(
@@ -1062,7 +1229,13 @@ class GatewayAgentFramework(AgentFramework):
         stem: str,
         trajectories: list[Trajectory],
     ) -> None:
-        """Write one ``<stem>.json`` summary plus its ``<stem>.npz`` token arrays."""
+        """Write one ``<stem>.json`` summary plus its ``<stem>.npz`` token arrays.
+
+        Also archives a decoded, turn-annotated ``<stem>_transcript.txt``: for a
+        black-box agent the gateway token stream *is* the conversation, and the
+        mask-derived turn split is the only record of its turn structure once the
+        sandbox is gone (patch 0008 + turn info).
+        """
         meta = {
             "session_id": session_id,
             "num_trajectories": len(trajectories),
@@ -1084,6 +1257,17 @@ class GatewayAgentFramework(AgentFramework):
         np.savez_compressed(buf, **arrays)
         (run_dir / f"{stem}.npz").write_bytes(buf.getvalue())
 
+        # Decoded, turn-annotated transcript (see render_trajectory_transcript).
+        try:
+            tokenizer = getattr(self._processor, "tokenizer", None) if self._processor else None
+            if tokenizer is None:
+                raise RuntimeError("processor has no tokenizer for transcript decoding")
+            doc = render_trajectory_transcript(trajectories, tokenizer, session_id=session_id)
+            if doc.strip():
+                (run_dir / f"{stem}_transcript.txt").write_text(doc, encoding="utf-8")
+        except Exception as exc:  # noqa: BLE001 - best effort, never fail a rollout
+            logger.warning("could not write %s/%s_transcript.txt: %s", session_id, stem, exc)
+
     def _trajectory_meta(self, traj: Trajectory) -> dict[str, object]:
         """Small, human-readable per-trajectory summary; the token arrays live in the npz."""
         extra = traj.extra_fields or {}
@@ -1203,6 +1387,18 @@ class GatewayAgentFramework(AgentFramework):
         prompts = torch.tensor(trajectory.prompt_ids, dtype=torch.long)
         responses = torch.tensor(trajectory.response_ids, dtype=torch.long)
         source_response_mask = torch.tensor(trajectory.response_mask, dtype=torch.long)
+        # Hard-truncate over-long trajectories to the train-side response cap so the
+        # training batch never pads beyond prompt + max_response_length.
+        cap = getattr(self, "_train_response_cap", None)
+        if cap and cap > 0 and responses.numel() > cap:
+            logger.warning(
+                "truncating over-long trajectory response %d -> %d tokens (uid=%s, step=%s)",
+                responses.numel(), cap, uid, global_steps,
+            )
+            responses = responses[:cap]
+            source_response_mask = source_response_mask[:cap]
+            if trajectory.response_logprobs is not None:
+                trajectory.response_logprobs = trajectory.response_logprobs[:cap]
         finished = trajectory.finished
         if finished is not None and type(finished) is not bool:
             raise ValueError("Trajectory.finished must be a bool or None")
````

## 9.6 `uni_agent/framework/task_runner.py`

**修改目的**：把 trainer 的 `global_steps` 与 train/val 标记传给 Task，用于 reward 分目录与指标区分，同时不破坏 `TaskConfig` 的严格校验。

**操作步骤**：
1. `run_task()` 里从 `tools_kwargs` 取 `_global_steps` 与 `_partition_id`；
2. 复制 `sample_config["metadata"]` 后写入 `global_steps`（int）与 `partition_id`（str）；
3. 不把这两个键放到 `sample_config` 顶层（会被 pydantic 判为未知字段）。

**预期效果**：reward dump 落到 `step_<N>/`；reward record 里能区分 train/val；
配置校验不再因“多出来的键”直接失败。

````diff
diff --git a/uni_agent/framework/task_runner.py b/uni_agent/framework/task_runner.py
index 48690e1..420ceb2 100644
--- a/uni_agent/framework/task_runner.py
+++ b/uni_agent/framework/task_runner.py
@@ -124,6 +124,20 @@ async def run_task(
     sample_config = dict(sample_config)
     sample_config["prompt"] = raw_prompt
 
+    # Framework-injected runtime context (see GatewayAgentFramework): the trainer's
+    # global step and the train/val partition, used by tasks to record per-step
+    # artifacts (e.g. GitChameleon's reward dump). Never leave them at the top
+    # level (unknown TaskConfig keys are forbidden) -- carry them on metadata.
+    if isinstance(tools_kwargs, dict):
+        step = tools_kwargs.get("_global_steps")
+        partition = tools_kwargs.get("_partition_id")
+        if isinstance(sample_config.get("metadata"), dict):
+            sample_config["metadata"] = dict(sample_config["metadata"])
+            if step is not None:
+                sample_config["metadata"]["global_steps"] = int(step)
+            if partition is not None:
+                sample_config["metadata"]["partition_id"] = str(partition)
+
     resolver = TaskConfigResolver.from_file(task_config_path) if task_config_path else TaskConfigResolver()
     task = resolver.resolve(
         sample_config,
````

## 9.7 `uni_agent/sandbox/base.py`

**修改目的**：远程控制面的 5xx 是突发性的，固定 3 次 + 线性退避会让一整批 rollout 同时失败。

**操作步骤**：
1. `create_with_retry` 读取 `SANDBOX_START_RETRIES`，大于 0 时取 `max(retry, env)`；
2. 重试间隔由 `2*attempt` 改为 `2*attempt + random.uniform(0, 2)`。

**预期效果**：部署侧可只改环境变量扩大重试预算；并发 session 不再同步重试，控制面压力被摊平；
突发 5xx 不再升级为“整批 rollout 失败”。

````diff
diff --git a/uni_agent/sandbox/base.py b/uni_agent/sandbox/base.py
index 4a356cc..efe58b6 100644
--- a/uni_agent/sandbox/base.py
+++ b/uni_agent/sandbox/base.py
@@ -6,6 +6,7 @@ import base64
 import dataclasses
 import logging
 import os
+import random
 import re
 import shlex
 import tempfile
@@ -441,6 +442,12 @@ class Sandbox(abc.ABC):
         enter must still ``stop()`` or the partial sandbox leaks.
         """
         retry = max(1, retry)
+        # Remote providers (agent_dx) lose sandbox-create calls to transient
+        # control-plane 5xx bursts; SANDBOX_START_RETRIES lets a deployment widen
+        # the retry budget without touching call sites.
+        retry_env = _env_number("SANDBOX_START_RETRIES", 0)
+        if retry_env > 0:
+            retry = max(retry, int(retry_env))
         last_exc: BaseException | None = None
         for attempt in range(1, retry + 1):
             try:
@@ -459,7 +466,9 @@ class Sandbox(abc.ABC):
                 raise
             logger.warning("sandbox failed to start (attempt %d/%d): %r", attempt, retry, last_exc)
             if attempt < retry:
-                await asyncio.sleep(2 * attempt)
+                # Jitter so concurrent sessions do not retry in lock-step against
+                # an already struggling control plane.
+                await asyncio.sleep(2 * attempt + random.uniform(0, 2))
         assert last_exc is not None
         logger.error("sandbox failed to start after %d attempts: %r", retry, last_exc)
         raise last_exc
````

## 9.8 `uni_agent/agents/jiuwenswarm/agent.py`

**修改目的**：解决三个具体故障：agent 用错解释器导致依赖缺失、CLI 的 `content` 没映射成 `submission` 导致 reward 恒 0、watchdog 只能靠 `pkill -f` 误伤结果回传。

**操作步骤**：
1. `build_agent_command()` 新增 `venv_path / pip_no_index`，在 `env` 前缀里导出 `VIRTUAL_ENV` 与 `PATH=<venv>/bin:$PATH`，以及 `PIP_NO_INDEX=1 PIP_RETRIES=0 PIP_TIMEOUT=5`；
2. 启动命令里写 `echo $$ > /tmp/.uni_agent.pid`，供 watchdog 精准杀子进程；
3. `parse_agent_result()` 在拿到 `ok` 字段后补 `parsed["submission"] = parsed.get("content")`；
4. `JiuwenswarmConfig` 增加对应两个字段，并在 `JiuwenswarmAgent` 调用处传入。

**预期效果**：agent 自测用的 python 与判分 venv 一致；无网时 `pip install` 秒失败；
reward 不再因为空 `submission` 恒 0（GRPO 恢复有方差）；kill 不再连带杀掉 ADX 的结果回传 shell。

````diff
diff --git a/uni_agent/agents/jiuwenswarm/agent.py b/uni_agent/agents/jiuwenswarm/agent.py
index 75bcec2..8a86e1b 100644
--- a/uni_agent/agents/jiuwenswarm/agent.py
+++ b/uni_agent/agents/jiuwenswarm/agent.py
@@ -40,6 +40,8 @@ def build_agent_command(
     api_key: str = "EMPTY",
     project_dir: str = "/testbed",
     conda_env_path: str | None = None,
+    venv_path: str | None = None,
+    pip_no_index: bool = True,
 ) -> str:
     """Build the shell command that runs ``run_agent.sh`` inside the sandbox.
 
@@ -49,6 +51,15 @@ def build_agent_command(
     When ``conda_env_path`` is set, the tool bash is called through that conda
     env so jiuwenswarm's tool subprocesses resolve the repo environment inside
     the project dir.
+
+    ``venv_path`` does the same for a plain virtualenv (GitChameleon's
+    ``/app/.dataset_venvs/gcham_venv_<key>``): its ``bin/`` is prepended to the
+    inherited PATH and ``VIRTUAL_ENV`` is exported, so every ``python`` /
+    ``python3`` / ``pip`` / ``pytest`` the agent runs resolves to the
+    version-locked interpreter the hidden tests use. ``run_agent.sh`` appends its
+    own tool-image bin dir to PATH, so the venv still wins. ``pip_no_index``
+    makes a doomed ``pip install`` fail in seconds instead of hitting the
+    300 s tool timeout (the sandbox has no package index).
     """
     conda_env_vars = ""
     if conda_env_path:
@@ -59,9 +70,25 @@ def build_agent_command(
             f"PATH={shlex.quote(str(env_dir / 'bin'))}:"
             f"{shlex.quote(str(env_dir.parent.parent / 'bin'))}:$PATH "
         )
+    venv_vars = ""
+    if venv_path:
+        env_dir = PurePosixPath(venv_path)
+        venv_vars = (
+            f"VIRTUAL_ENV={shlex.quote(str(env_dir))} "
+            f"PATH={shlex.quote(str(env_dir / 'bin'))}:$PATH "
+        )
+    pip_vars = (
+        # No package index inside the sandbox: any `pip install` would otherwise
+        # burn a full 300 s tool timeout per attempt before failing.
+        "PIP_NO_INDEX=1 PIP_RETRIES=0 PIP_TIMEOUT=5 "
+        if pip_no_index
+        else ""
+    )
     run_agent_env = (
         f"HOME={_SANDBOX_HOME} "
         + conda_env_vars
+        + venv_vars
+        + pip_vars
         + f"JWS_API_BASE={shlex.quote(gateway_url)} "
         f"JWS_MODEL_NAME={shlex.quote(model_name)} "
         f"JWS_API_KEY={shlex.quote(api_key)} "
@@ -71,6 +98,10 @@ def build_agent_command(
     )
     return (
         "unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy; "
+        # Record the wrapper pid so a watchdog can stop this episode by killing
+        # its children only (full-command `pkill -f` also matched the shell ADX
+        # uses to return the result, which aborted the whole session).
+        "echo $$ > /tmp/.uni_agent.pid; "
         f"printf %s {shlex.quote(task_b64)} | base64 -d | "
         f"env {run_agent_env} bash {shlex.quote(tool_script)}"
     )
@@ -95,6 +126,13 @@ def parse_agent_result(stdout: str, exit_code: int) -> dict[str, Any]:
                 parsed = json.loads(line)
                 if "ok" in parsed:
                     parsed.setdefault("exit_status", "ok" if parsed.get("ok") else "error")
+                    # The jiuwenswarm CLI reports the model's final message as
+                    # "content"; the gitchameleon task reads "submission" (the
+                    # key the swe-agent produces). Without this alias the reward
+                    # always scored an empty program -> reward 0 for every
+                    # rollout, so GRPO saw zero variance forever.
+                    if not parsed.get("submission"):
+                        parsed["submission"] = parsed.get("content") or ""
                     return parsed
             except json.JSONDecodeError:
                 continue
@@ -118,6 +156,20 @@ class JiuwenswarmConfig(AgentConfig):
         description="Task-image path of the conda env to activate around the launch "
         "(e.g. /opt/miniconda3/envs/testbed); no conda env is activated when unset.",
     )
+    venv_path: str | None = Field(
+        default=None,
+        description="In-sandbox virtualenv to activate around the launch (its bin/ is "
+        "prepended to PATH, VIRTUAL_ENV exported), e.g. "
+        "/app/.dataset_venvs/gcham_venv_<key>. Set per sample by the task when the "
+        "dataset ships a version-locked interpreter; keeps the agent off the "
+        "image's own python (which lacks the pinned numpy/scipy/torch).",
+    )
+    pip_no_index: bool = Field(
+        default=True,
+        description="Export PIP_NO_INDEX/PIP_RETRIES=0/PIP_TIMEOUT=5 so a pip install "
+        "fails in seconds inside the network-isolated sandbox instead of burning "
+        "a 300 s tool timeout.",
+    )
     # Tool-image path is bound to the prebuilt tool image's Dockerfile layout
     # (mounted at /opt/jiuwenswarm), so it is required here and declared by
     # the recipe's task config instead of being hardcoded as a default.
@@ -160,6 +212,8 @@ class JiuwenswarmAgent(Agent):
             api_key=cfg.model.api_key or "EMPTY",
             project_dir=project_dir,
             conda_env_path=cfg.conda_env_path,
+            venv_path=cfg.venv_path,
+            pip_no_index=cfg.pip_no_index,
         )
         result = await sandbox.exec_shell(agent_cmd, timeout=cfg.run_timeout, workdir=project_dir)
 
````

## 9.9 `uni_agent/tools/shell.py`

**修改目的**：镜像里没有 tmux 时，原有实现会先 `apt install` 并等满 300 s 才失败，拖慢每条 rollout。

**操作步骤**：
1. 删除 `_INSTALL_TMUX` 分支与二次检测；
2. `tmux -V` 非 0 时直接 `raise RuntimeError("tmux is not available in the sandbox image")`。

**预期效果**：失败在毫秒级返回，上层立即切到 `PlainShell` 兜底；单条 episode 少 300 s 无效等待。

````diff
diff --git a/uni_agent/tools/shell.py b/uni_agent/tools/shell.py
index 4426fd7..2845728 100644
--- a/uni_agent/tools/shell.py
+++ b/uni_agent/tools/shell.py
@@ -210,14 +210,10 @@ class TmuxShell:
     # ----- lifecycle -----
     async def start(self) -> None:
         # tmux backs the channel; install it on first use if the image lacks it.
+        # patched: short-circuit straight to error when tmux is missing so the
+        # PlainShell fallback engages without a 300s apt retry inside the sandbox.
         if (await self.backend.exec(["tmux", "-V"])).exit_code != 0:
-            res = await self.backend.exec_shell(_INSTALL_TMUX, timeout=300.0)
-            if (await self.backend.exec(["tmux", "-V"])).exit_code != 0:
-                raise RuntimeError(
-                    "tmux is not available and could not be installed in the "
-                    f"sandbox (installer exit {res.exit_code}): "
-                    f"{(res.stderr or '').strip()[:500]}"
-                )
+            raise RuntimeError("tmux is not available in the sandbox image")
         await self.backend.exec(["mkdir", "-p", self._dir])
         # Launch the shell under ``env K=V ... <shell>`` so the channel inherits its
         # env without echoing exports into the pane.
````

---

# 10. 问题总结（全栈）

> 本章汇总这套栈在实际训练中踩过的问题，按「沙箱/集群 → 环境/镜像 → 启动脚本 → prompt/数据 → 泄漏 →
> 训练动力学 → loss 语义 → OOM/并行 → watchdog → val 判读 → runtime_env」分类。
> 与 §7 的区别：§7 是**本次代码改动**的症状索引；本章是**整个训练栈**的运维手册。
> 每条格式：现象 → 根因 → 解法。

---

## 10.1 沙箱 / 集群类

| 现象 | 根因 | 解法 |
|---|---|---|
| `Total available NPU 0 is less than total desired NPU 2` | `NNODES=2` 却要求 2×8 训练 + 2×8 rollout（共 32 卡，实际 16） | `TRAINER_MODE=colocate_async`，训练与 rollout 共用节点 |
| `ray status` 连到别的集群 | 镜像里 `/tmp/ray` 残留旧 session | 启动前 `ray stop --force` + `mv /tmp/ray /tmp/ray.stale.<ts>` |
| `ray start` 后立刻 `ray.init(address=auto)` 报 `No node info found` | GCS 还没 ready | 轮询 `ray status \| grep Active:`，或 driver 重试（`RAY_DRIVER_RETRIES=4`） |
| 每 30–60 分钟集群消失，`death reason = EXPECTED_TERMINATION` | 收到外部 SIGTERM（不是 OOM/崩溃） | 尚未根治；launch 改 `docker exec -d` 分离；需查是谁在 `ray stop` |
| 沙箱创建 `DeadlineExceeded` / `ERR_RESOURCE_NOT_ENOUGH` | 冷节点解包 97 个 venv 要 90 s；并发 256 时调度不上 | `create_timeout=600`、`MAX_CONCURRENT_SESSIONS=64~128` |
| `httpx.ProxyError: 504` | raylet 继承了 `http_proxy`，actor 全走代理 | 启动前 `unset http_proxy https_proxy …` |
| 权重同步 1800 s 超时（gloo） | 两节点 NIC 选错 | 转发 `GLOO_SOCKET_IFNAME / TP_SOCKET_IFNAME / HCCL_SOCKET_IFNAME` 到 runtime_env |
| 沙箱控制面 5xx 突发导致整批 rollout 失败 | 控制面瞬时不可用 | `SANDBOX_START_RETRIES` + 抖动退避（§3.7）；bootstrap 上传 3 次重试（§3.3） |

## 10.2 环境 / 镜像类

| 现象 | 根因 | 解法 |
|---|---|---|
| `ImportError: GLIBC_2.33 not found` | 工具镜像里 `cryptography` wheel 要 glibc 2.33，沙箱是 focal(2.31) | 用 bullseye tag `20261128-0.2.6-v13_bullseye` |
| 镜像 `v1.1` 挂不上 | 是 Nydus 格式 | 用 OCI 副本 `v1.1_v5` |
| `pip install` 在 agent 里失败 | 沙箱无外网 PyPI | 用镜像内版本锁定 venv；`PIP_NO_INDEX=1` 快速失败（§3.8） |
| `read_file` 报 `Cannot release a lock on /tmp/openjiuwen-fs-rwlocks/...` | FS 工具锁释放 bug（读 `site-packages` 大文件偶发） | 无害但浪费轮次，agent 会改用 bash `sed/grep` |
| agent 用 `python3` 报 `ModuleNotFoundError` | 镜像自带 python 缺 numpy/scipy/torch | `use_dataset_venv` + `_prepare_agent_python_env` 前置 venv（§3.1.5） |
| venv 缺 `libpython3.7m.so.1.0` | venv 是 `--copies` 的 pyenv build，缺 pyenv 前缀 | `bootstrap.py` 同时上传 pyenv（§3.3） |
| 22.04 基座缺 `libffi.so.7 / libssl.so.1.1` | venv 在 20.04 构建 | `compat_libs` + `LD_LIBRARY_PATH`（§3.2.3、§3.3） |

## 10.3 启动脚本类

| 现象 | 根因 | 解法 |
|---|---|---|
| `worker_start.sh:21: N: unbound variable` | 写成 `N="${N:4}"`（少了 `-`） | `N="${N:-4}"`；临时 `N=4 bash worker_start.sh` |
| 环境变量没生效 | 赋值块里夹了 `#` 注释，反斜杠续行被截断 | 续行块内禁止注释 |
| `bash ray_start.sh` 报没有控制面 | 忘了 `source env_ray*.sh` | 脚本里显式检查 `ADX_` / `OPENYUANRONG_` 变量 |
| 两个节点都提交作业 | 角色判断失效 | 只有 `NODE_IP == MASTER_ADDR` 的节点提交 |
| `CUDA_HOME: unbound variable`（NPU 主机） | `set -u` + 变量未定义 | 用 `${CUDA_HOME:-}`（§4.1.2） |
| `AGENT_LOG_DIR` 变成 `/home//...` | `docker exec` 无 `$USER` | 用 `${USER:-root}` |
| `ray.init` 抢跑新 GCS | driver 比 GCS 快 | `RAY_DRIVER_RETRIES` + 等 `Active:`（§4.1.3） |

## 10.4 prompt 与数据

| 现象 | 根因 | 解法 |
|---|---|---|
| 改 prompt 后没变化 | 以为要重生成 parquet | **不需要**：`BaseTaskConfig.model_validator` 运行时用 `prompt_template` 覆盖 `prompt`，且该字段 `exclude=True` 不序列化 |
| 252/256 会话读答案 404，reward 崩 | yaml `solutions_rel_dir` 还是 `jiuwenswarm`，prompt 已改成 `/app/output` | 两者必须同时改；代码里路径由 `solutions_rel_dir` 拼 |
| 多行 problem 让 starter 无法 parse | 模板只给首行加 `# ` | `comment_block()` 给续行也加注释（§3.4） |
| 训练/验证分布不一致 | 旧 `val100` 是训练集子集 | 用 `build_split_3to1.py` 重新按库分层切分 |

## 10.5 泄漏类（本项目最大的一块）

| 泄漏面 | 表现 | 处置 |
|---|---|---|
| `/app/hidden_tests` | 1211_0726：s0 0% → s55 **64.5%** rollout 在读，val 从 0.33 被抬到 0.88 | 启动前删除 + 评分改用本地副本 `datasets/hidden_tests`（§3.1.7、§3.2.3） |
| `/app/visible_tests` | 1213_0233：s40 有 **47.8%** 在读/跑，随 lr·n 增长 | 启动前删除（`c12a84c`） |
| `/app/dataset.jsonl` | 含全部 328 题的 `solution` + `test`；0233 学会按题号 grep（0.7%→4.0%，读者 70% vs 非读者 54%） | 启动前删除（`bf9eff9`） |
| `/app/gitchameleon` | 评分器源码，暴露“在 tmp 目录 pytest”的实现 | 启动前删除 |
| **潜在**：打分 venv 可写 | 理论上可注入 `sitecustomize.py` 让测试恒过（实测 0 次） | 建议打分时 `PYTHONNOUSERSITE=1 PYTHONPATH= -p no:cacheprovider` |

判断泄漏型上涨的三件套：① 某 step 起 val 台阶；② 同期某泄漏面访问率同步抬升；③ 访问组成功率显著高于非访问组。
三者同时成立才是泄漏；只有 ① 多半是真实学习（见 10.10）。

## 10.6 训练动力学

| 现象 | 根因 | 解法 |
|---|---|---|
| 熵坍缩 / 复读机（turns p90 20→167） | 弱 reward 下 pg 项趋 0，熵项成唯一梯度 | `entropy_coeff=0` + `use_kl_loss=True / kl_loss_coef=3e-3` 锚住 |
| 模型学成“提交仪式”（反复复述同一行） | `max_assistant_turns` 太大（300） | 降到 150 |
| 组内 reward 全 0/全 1，梯度恒 0 | 二值 reward + n=4 太小 | shaped reward（§3.2.2）+ DAPO filter_groups |
| val 抖动 ±8pt 分不清真假 | val 仅 81 题、每题 1 条 rollout、T=1.0 → 标准误 ≈ 5.5pt | 看连续 3 个 test_freq 的均值，或提高 val 数量/rollout 数 |
| 同样 lr 下两个作业行为差 10 倍 | `lr` 与 `n` 都差一倍（5e-7/n=4 vs 1e-6/n=8） | 比较实验时把 (lr, n, loss_agg) 一起报 |

## 10.7 `loss_agg_mode` 语义（容易搞错）

| 取值 | 每个 token 的权重 | 适用 |
|---|---|---|
| `token-mean` | `1 / Σtokens`（全 batch 平分） | 长短序列差异不大时 |
| `seq-mean-token-mean` | `1 / (N · T_i)`（先按序列平均，再按 batch 平均） | GSPO 推荐；长序列不再主导 |

## 10.8 OOM / 并行

| 现象 | 根因 | 解法 |
|---|---|---|
| `Tried to allocate 35.07 GiB`（logits） | `(prompt+response)/CP` 得出的 micro-batch token 预算太大，fp32 logits over 248k vocab | 显式 `ACTOR_MAX_TOKEN_LEN=49152` + `USE_DYNAMIC_BSZ=true` |
| vLLM 起不来：显存不足 | 邻居容器占 ~20 GiB/卡，0.7 放不下 | `ROLLOUT_GPU_MEM_UTIL=0.55` |
| `calculate_per_token_loss=True requires use_remove_padding=True` | CP>1 时 Megatron-Bridge 自动开 per-token loss | `use_remove_padding=True`（THD） |
| 单条超长轨迹把整个 batch pad 到 65536，loss NaN | agent 模式不自动截断 | `_train_response_cap` 硬截断（§3.5.2） |

## 10.9 answer watchdog 的副作用

- 机制：`_watch_answer_file` 轮询 `/app/output/sample_<id>.py`，能 `ast.parse` 且内容稳定就 kill agent（§3.1.6）。
- 问题：模型刚写出一个“能跑但不对”的版本就被打断，探索被截断；kill 后 CLI 返回非零，早期会让整条 rollout 作废。
- 处置：当前 yaml `stop_on_answer_stall: false` 关闭；代码保留“watchdog kill 后仍以磁盘答案打分”的兼容逻辑
  （`state["killed"]` + `SimpleNamespace`，`792f4fc`/`f13a871`/`a56118a`）。
- 重新开启前先看 `answer_watchdog_stop` 比例与 `delivered` 指标，确认没有把有效探索切掉。

## 10.10 判读 val 的经验

- `val-aux/GitChameleon2.0/acc_success_only/mean@1` 是**二值** `resolved` 的平均，early stop 不参与。
- 判断“泄漏型上涨”看 10.5 的三件套；1214_0909 的 s20 跳变只有 ①，②③ 都不成立 → 真实学习
  （回合数 10→26、读 site-packages 4%→37%）。
- val 只有 81 题、1 rollout/题，单点噪声 ~5.5pt；不要用单个 test_freq 下结论。

## 10.11 `ray job submit` 不继承环境

- driver 由集群侧 Job Agent 拉起，提交 shell 的 `export` 到不了 actor。
- 所以 `ADX_TOKEN`、`SANDBOX_NAME_PREFIX`、`GLOO_SOCKET_IFNAME`、`GC_REWARD_LOG_DIR` 等
  **必须**逐条写进 `ray_kwargs.ray_init.runtime_env.env_vars.*`（`run_train.sh` 的 `RAY_INIT_ENV_ARGS`）。
- 反过来：**不要在 job 级别再设 runtime_env**，会和 `main_ppo` 自己的 `ray.init` 冲突（重复 key 报错）。
