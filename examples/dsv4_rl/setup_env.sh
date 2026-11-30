#!/usr/bin/env bash
# Prepare or verify the Python environment for DeepSeek-V4-Flash-0731 inference and RL training.
#
# Intended to run inside the `verlai/verl:uv.cu130` container on every GPU node:
#   bash examples/dsv4_rl/setup_env.sh              # install + verify
#   bash examples/dsv4_rl/setup_env.sh --check-only # verify only

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

VERL_ROOT="${VERL_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)/verl-dsv4}"
VERL_REPO="${VERL_REPO:-https://github.com/verl-project/verl.git}"
# Merged DeepSeek-V4 prompt/reasoning-effort (#8822) + vLLM length stop_reason (#8680), compatible with vLLM 0.24.0.
VERL_COMMIT="${VERL_COMMIT:-d577845e4e5c55bf8cebb57928e01552b271440c}"

# VeOmni revision with DeepSeek-V4 per-expert EP checkpointing, unified checkpoint API, and fp8_blockwise QAT.
VEOMNI_SPEC="${VEOMNI_SPEC:-veomni @ git+https://github.com/ByteDance-Seed/VeOmni.git@19e3d3dd45c2a494152332541bc099b6ad86affc}"
HARBOR_SPEC="${HARBOR_SPEC:-harbor[e2b] @ git+https://github.com/harbor-framework/harbor.git@dba6b9de4bd014d0a9d430b6eb85f6a4ed883b35}"

CHECK_ONLY=0
if [[ "${1:-}" == "--check-only" ]]; then
    CHECK_ONLY=1
elif [[ $# -gt 0 ]]; then
    echo "Usage: bash examples/dsv4_rl/setup_env.sh [--check-only]" >&2
    exit 2
fi

if [[ "${CHECK_ONLY}" -eq 0 ]]; then
    for cmd in git uv; do
        if ! command -v "${cmd}" >/dev/null 2>&1; then
            echo "Missing required command: ${cmd}. Run inside verlai/verl:uv.cu130." >&2
            exit 2
        fi
    done

    # 1. Materialize /workspace/verl/.venv from the container's baked uv cache BEFORE resolving PYTHON_BIN
    #    (a fresh verlai/verl:uv.cu130 container has neither .venv nor /usr/bin/python until `uv sync` runs).
    if [[ -f /workspace/verl/uv.lock ]] && { [[ ! -x /workspace/verl/.venv/bin/python ]] || ! /workspace/verl/.venv/bin/python -c "import torch, vllm" >/dev/null 2>&1; }; then
        echo "[1/3] Initializing /workspace/verl/.venv from baked uv cache..."
        (
            cd /workspace/verl
            uv sync --frozen --all-packages --extra vllm --extra fsdp --no-install-project
        )
    else
        echo "[1/3] Base PyTorch + vLLM environment already present."
    fi
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "/workspace/verl/.venv/bin/python" ]]; then
        PYTHON_BIN="/workspace/verl/.venv/bin/python"
    elif command -v python >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python)"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3)"
    else
        echo "ERROR: No Python interpreter found. Run 'bash examples/dsv4_rl/setup_env.sh' inside verlai/verl:uv.cu130." >&2
        exit 2
    fi
fi
VENV_BIN_DIR="$(cd "$(dirname "${PYTHON_BIN}")" && pwd)"
export PATH="${VENV_BIN_DIR}:${PATH}"

if [[ "${CHECK_ONLY}" -eq 0 ]]; then
    # 2. Ensure the pinned verl checkout exists at VERL_ROOT (read-only if already at VERL_COMMIT).
    echo "[2/3] Ensuring verl checkout at ${VERL_ROOT} (${VERL_COMMIT})..."
    if [[ -d "${VERL_ROOT}/.git" ]] && [[ "$(git -C "${VERL_ROOT}" rev-parse HEAD 2>/dev/null || true)" == "${VERL_COMMIT}" ]]; then
        echo "      verl checkout already at ${VERL_COMMIT}."
    else
        if [[ ! -d "${VERL_ROOT}/.git" ]]; then
            mkdir -p "$(dirname "${VERL_ROOT}")"
            git clone "${VERL_REPO}" "${VERL_ROOT}"
        else
            git -C "${VERL_ROOT}" fetch origin "${VERL_COMMIT}" || git -C "${VERL_ROOT}" fetch --all
        fi
        git -C "${VERL_ROOT}" checkout "${VERL_COMMIT}"
    fi

    # 3. Install Harbor[E2B] first, then enforce exact --no-deps pins so transitive dependencies cannot override them.
    #    Run from /tmp so `uv pip` does not read `[tool.uv] override-dependencies` from uni-agent's root pyproject.toml.
    echo "[3/3] Installing Harbor[E2B], VeOmni, TileLang/TileKernels, TransferQueue, and editable repos..."
    (
        cd /tmp
        uv pip install --python "${PYTHON_BIN}" "${HARBOR_SPEC}"
        uv pip install --python "${PYTHON_BIN}" --no-deps \
            "${VEOMNI_SPEC}" \
            transformers==5.16.0 \
            tokenizers==0.23.1 \
            tilelang==0.1.9 \
            tile-kernels==1.0.0 \
            TransferQueue==0.1.12
        uv pip install --python "${PYTHON_BIN}" --no-deps -e "${VERL_ROOT}" -e "${REPO_ROOT}"
    )
fi

if [[ ! -d "${VERL_ROOT}" ]]; then
    echo "ERROR: VERL_ROOT directory does not exist: ${VERL_ROOT}" >&2
    exit 1
fi
VERL_ROOT="$(cd "${VERL_ROOT}" && pwd)"

echo "=== Verifying environment (${PYTHON_BIN}) ==="
for cmd in python ray harbor; do
    if ! command -v "${cmd}" >/dev/null 2>&1; then
        echo "ERROR: Missing CLI executable on PATH: ${cmd}" >&2
        exit 1
    fi
done

REPO_ROOT="${REPO_ROOT}" VERL_ROOT="${VERL_ROOT}" "${PYTHON_BIN}" - <<'PY'
import os
import sys
import urllib.error
import urllib.request
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

expected_exact = {
    "vllm": "0.24.0",
    "transformers": "5.16.0",
    "tokenizers": "0.23.1",
    "tilelang": "0.1.9",
    "tile-kernels": "1.0.0",
}
allowed_sets = {
    "TransferQueue": {"0.1.11", "0.1.12"},
}

print(f"Python: {sys.version.split()[0]} ({sys.executable})")
print(f"PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}")
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise SystemExit("ERROR: No CUDA GPUs detected inside container.")
cap = torch.cuda.get_device_capability(0)
print(f"GPU 0: {torch.cuda.get_device_name(0)} (SM {cap[0]}.{cap[1]})")
if cap[0] < 9:
    raise SystemExit(f"ERROR: DeepSeek-V4 TileLang kernels require SM90+ GPUs, found SM {cap[0]}.{cap[1]}.")

for pkg, req in expected_exact.items():
    try:
        actual = version(pkg)
    except PackageNotFoundError:
        actual = "not installed"
    if actual != req:
        raise SystemExit(f"ERROR: Expected {pkg}=={req}, found {actual}.")
    print(f"  [OK] {pkg}=={actual}")

for pkg, allowed in allowed_sets.items():
    try:
        actual = version(pkg)
    except PackageNotFoundError:
        actual = "not installed"
    if actual not in allowed:
        raise SystemExit(f"ERROR: Expected {pkg} in {sorted(allowed)}, found {actual}.")
    print(f"  [OK] {pkg}=={actual}")

for pkg in ("veomni", "harbor", "e2b"):
    try:
        actual = version(pkg)
    except PackageNotFoundError as exc:
        raise SystemExit(f"ERROR: Required package {pkg} is not installed.") from exc
    print(f"  [OK] {pkg}=={actual}")

import tile_kernels.modeling.mhc.ops  # noqa: F401
import uni_agent
import uni_agent.framework.entry  # noqa: F401
import uni_agent.framework.task_runner  # noqa: F401
import verl
from verl.utils.tokenizer.deepseek import REASONING_EFFORT_PROMPTS
from verl.workers.config import VeOmniEngineConfig
from verl.workers.engine.veomni.transformer_impl import _build_ops_implementation_config

verl_file = Path(verl.__file__).resolve()
uni_file = Path(uni_agent.__file__).resolve()
expected_verl = Path(os.environ["VERL_ROOT"]).resolve()
expected_uni = Path(os.environ["REPO_ROOT"]).resolve()
if not verl_file.is_relative_to(expected_verl):
    raise SystemExit(f"ERROR: verl imported from {verl_file}, expected under {expected_verl}")
if not uni_file.is_relative_to(expected_uni):
    raise SystemExit(f"ERROR: uni_agent imported from {uni_file}, expected under {expected_uni}")
if set(REASONING_EFFORT_PROMPTS) != {"low", "high", "max"}:
    raise SystemExit(f"ERROR: verl DeepSeek-V4 reasoning effort patch missing in {verl_file}")

ops_cfg = _build_ops_implementation_config(
    VeOmniEngineConfig(
        moe_implementation="fused_triton",
        attn_implementation="eager",
        dsa_indexer_implementation="tilelang",
        dsa_attention_implementation="tilelang",
        mhc_implementation="tilelang",
        qat_implementation="fp8_blockwise",
        cross_entropy_loss_implementation="chunk_loss",
    )
)
print(f"  [OK] verl ({verl_file})")
print(f"  [OK] uni_agent ({uni_file})")
print(f"  [OK] VeOmni DeepSeek-V4 ops config validated (qat={ops_cfg.qat_implementation}, mhc={ops_cfg.mhc_implementation})")

e2b_url = os.environ.get("E2B_API_URL", "").strip()
if e2b_url:
    probe_url = e2b_url.rstrip("/") + "/health"
    req = urllib.request.Request(probe_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"  [OK] E2B_API_URL reachable ({probe_url} -> HTTP {resp.status})")
    except urllib.error.HTTPError as exc:
        # 401/403/404 still proves TCP/HTTP reachability to the E2B gateway.
        if exc.code < 500:
            print(f"  [OK] E2B_API_URL reachable ({probe_url} -> HTTP {exc.code})")
        else:
            raise SystemExit(f"ERROR: E2B_API_URL returned server error ({probe_url} -> HTTP {exc.code})") from exc
    except Exception as exc:
        raise SystemExit(f"ERROR: Cannot reach E2B_API_URL ({probe_url}): {exc}") from exc
else:
    print("  [INFO] E2B_API_URL not set in current shell; skipped E2B endpoint probe.")
PY

echo "=== Environment check PASSED ==="
