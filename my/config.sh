# Single node: leave RAY_WORKER_IP empty. Omit RAY_NODE_IP for auto-detection.
# Two nodes: set both addresses and select the same number of cards on each host.
export RAY_NODE_IP="192.168.0.120"
export ASCEND_RT_VISIBLE_DEVICES="4,5,6,7"
RAY_WORKER_IP="192.168.0.51"
RAY_WORKER_NPUS="4,5,6,7"
RAY_WORKER_SSH_PORT=22

RAY_PORT=26776
export RAY_DASHBOARD_PORT=28270
RL_INSIGHT_PORT=18180

RUN_CONTAINER="hzk-office-bench-vllm030"
RUN_IMAGE="quay.io/ascend/vllm-ascend:v0.30.0.post2-openeuler"

# Leave empty to use the default deployment. Paths are on the training head.
ADX_ENV_FILE="/home/hzk/model-rsi-1218/data/agent-dx/agent_dx.env"
export RL_INSIGHT_SERVER_URL="http://192.168.0.120:18180"
