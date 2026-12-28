# Jiuwenswarm OfficeBench

## 1. 配置

在同一份 Uni-Agent 仓库中编辑 [my/config.sh](config.sh)。以下配置都使用同一套安装和启动命令。

| 运行方式 | 配置 |
| --- | --- |
| 单机八卡 | 将 `ASCEND_RT_VISIBLE_DEVICES` 设为 `0,1,2,3,4,5,6,7`，将 `RAY_WORKER_IP` 留空 |
| 单机部分卡 | 在 `ASCEND_RT_VISIBLE_DEVICES` 填入所用物理卡号，例如 `4,5,6,7`，将 `RAY_WORKER_IP` 留空 |
| 双机 | 填入 head 的内网 IP `RAY_NODE_IP` 和 worker 的内网 IP `RAY_WORKER_IP`，用 `ASCEND_RT_VISIBLE_DEVICES` 和 `RAY_WORKER_NPUS` 各选相同数量的卡 |

单机可以将 `RAY_NODE_IP` 留空，让脚本自动选择本机地址。已有 Agent DX 或 RL Insight 时，在配置文件填写 `ADX_ENV_FILE` 和 `RL_INSIGHT_SERVER_URL`。从零部署时留空，由安装脚本在 head 启动服务。训练超参和任务定义分别在 [train.yaml](../examples/jiuwenswarm_officebench_task/train.yaml) 和 [task_config.yaml](../examples/jiuwenswarm_officebench_task/task_config.yaml)。

## 2. 安装

在 head 的仓库根目录执行一次。单机时 head 就是本机。主机需要 Docker、匹配的 Ascend 驱动，以及下载子模块、模型、Python 包和镜像所需的网络。

```bash
bash my/install.sh
```

双机需要两台机器通过同一路径访问共享仓库、模型和实验目录，且 head 能免密 SSH 到 worker。安装脚本会连接 worker 准备训练容器。沙箱运行要求见 [Agent DX 容器部署](doc/agent_dx_docker_deployment.md#agent-dx-容器)。

## 3. 启动

从 head 的仓库根目录启动。每次运行都会在共享的 `exp` 下创建新目录，保存训练日志和轨迹。双机由脚本连接 worker 并加入 Ray。

```bash
bash my/run.sh
```
