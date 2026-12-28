#!/usr/bin/env bash
set -euo pipefail

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

# Preserve the software stack supplied by the vLLM Ascend image.
python3 -m pip list --format=freeze | grep -Ei '^(torch|torch_npu|torchaudio|torchvision|transformers|triton|triton_ascend|vllm|vllm_ascend|numpy|fastapi|starlette)==' > /tmp/officebench-ascend-constraints.txt

python3 -m pip install --constraint /tmp/officebench-ascend-constraints.txt \
    accelerate==1.15.0 codetiming==1.4.0 datasets==5.0.1 hydra-core==1.3.7 \
    peft==0.21.0 pyarrow==24.0.0 pylatexenc==2.11 "ray[default]==2.58.0" \
    virtualenv==21.11.1 python-discovery==1.6.1 filelock==3.32.7 \
    torchdata==0.11.0 tensordict==0.10.0 tensorboard==2.21.0 \
    TransferQueue==0.1.12 rl-insight==0.4.0 einops==0.8.2 \
    qwen-vl-utils==0.0.14 wandb==0.30.0 flash-linear-attention==0.5.2 fla-core==0.5.2

python3 -m pip install expecttest==0.3.0 setuptools==80.10.2 wheel
