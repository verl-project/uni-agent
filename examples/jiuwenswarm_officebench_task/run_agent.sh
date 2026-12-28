#!/usr/bin/env bash
# In-sandbox entry for the jiuwenswarm sidecar tool image.
#
# Reads the task prompt from **stdin** (piped in by the host via base64),
# configures the jiuwenswarm gateway to point at the reverse-tunneled policy
# endpoint (JWS_API_BASE), launches jiuwenswarm-app if needed, runs the
# jiuwenswarm CLI in code.normal mode against the project dir, and passes the
# CLI's --json output through to stdout (always exiting 0 — the sandbox masks
# non-zero exits to 127 and drops stdout).
#
# Env vars (set by the host agent's build_agent_command):
#   JWS_API_BASE      — gateway URL (http://127.0.0.1:<proxy_port>/sessions/.../v1)
#   JWS_MODEL_NAME    — model name sent to the endpoint (default: unknown)
#   JWS_API_KEY       — API key (default: EMPTY)
#   JWS_PROJECT_DIR   — the repo working dir (host's workdir, e.g. /testbed);
#                       falls back to $PWD
#
# Wallclock timeout is enforced host-side (sandbox.exec_shell(run_timeout)),
# so this script never sees a timeout signal.

set -uo pipefail

TOOL_BIN="/opt/jiuwenswarm/bin"
export PATH="${PATH}:${TOOL_BIN}"
JWS_WS="${JIUWENSWARM_DATA_DIR:-$HOME/.jiuwenswarm}"
ENV_FILE="$JWS_WS/config/.env"
GATEWAY_PORT="${GATEWAY_PORT:-19001}"

TASK="$(cat)"

: "${JWS_API_BASE:?missing gateway_url}"

PROJECT_DIR="${JWS_PROJECT_DIR:-$PWD}"
cd "$PROJECT_DIR"

echo "" | jiuwenswarm-init >/dev/null 2>&1 || true
mkdir -p "$JWS_WS/logs"

# Configure the generated config and package template.
# -P keeps the cwd off sys.path,
# where a task repo could shadow one of the sidecar's own dependencies.
"$TOOL_BIN/python3.12" -P - "$JWS_WS/config/config.yaml" <<'PY' || echo "[warn] config patch failed" >&2
import importlib.util, os, sys
from ruamel.yaml import YAML

root = os.path.dirname(importlib.util.find_spec("jiuwenswarm").origin)

def patch(cfg):
    # null probes the endpoint with a synthetic image per (api_base, model_name);
    # that probe's image trajectory breaks the rollout.
    cfg["react"]["enable_read_image_multimodal"] = False
    cfg["react"]["enable_task_loop"] = False
    cfg["react"]["max_iterations"] = sys.maxsize
    cfg["execution_guard"]["model_anomaly_detection_rail"]["tool_loop_compact"]["enabled"] = False

yaml = YAML()
yaml.preserve_quotes = True
yaml.default_flow_style = False
yaml.indent(mapping=2, sequence=4, offset=2)
yaml.width = 4096

for path in (sys.argv[1], os.path.join(root, "resources", "config.yaml")):
    if not os.path.isfile(path) or not os.access(path, os.W_OK):
        continue
    with open(path, encoding="utf-8") as f:
        cfg = yaml.load(f)
    patch(cfg)
    tmp = path + ".patch.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f)
    os.replace(tmp, path)
PY

cat > "$ENV_FILE" <<EOF
MODEL_PROVIDER=Anthropic
API_BASE=${JWS_API_BASE}
MODEL_NAME=${JWS_MODEL_NAME:-unknown}
API_KEY=${JWS_API_KEY:-EMPTY}
# The gateway's default budget is ~60s (240 attempts at a 0.25s local cap); a
# contended AgentServer misses it and the gateway exits before binding its port.
# 2400 attempts is ~605s, inside the 660s waited below.
AGENT_CONNECT_RETRY=2400
EOF

# Start gateway if not already listening. app.py spawns its children with -m, so
# the process cwd lands on sys.path; leaving the repo for the workspace keeps a
# task repo from shadowing a sidecar dependency at import time.
if ! (exec 3<>"/dev/tcp/127.0.0.1/$GATEWAY_PORT") 2>/dev/null; then
  ( cd "$JWS_WS" && exec nohup jiuwenswarm-app ) </dev/null >"$JWS_WS/logs/startup.log" 2>&1 &
fi

# TCP listening does not guarantee the TUI WebSocket is ready for the CLI.
if ! "$TOOL_BIN/python3.12" -P - "$GATEWAY_PORT" <<'PY'
import asyncio
import json
import sys

from jiuwenswarm.cli.gateway_client import _connect_ws
from websockets.exceptions import WebSocketException


async def wait_for_gateway(url):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 660
    while loop.time() < deadline:
        stage = "WebSocket handshake"
        socket = None
        try:
            async with asyncio.timeout(min(5, deadline - loop.time())):
                socket = await _connect_ws(url)
                stage = "connection.ack"
                frame = json.loads(await socket.recv())
                if (frame.get("type"), frame.get("event")) != ("event", "connection.ack"):
                    raise ValueError(f"unexpected frame: {frame.get('type')}/{frame.get('event')}")
        except (TimeoutError, OSError, ValueError, WebSocketException) as exc:
            print(f"[wait] gateway {stage}: {type(exc).__name__} {exc}", file=sys.stderr)
        else:
            print("[ok] gateway TUI acknowledged the connection", file=sys.stderr)
            return
        finally:
            if socket is not None:
                await socket.close()
        await asyncio.sleep(1)
    raise SystemExit("Gateway did not acknowledge a TUI connection within 660 seconds")


asyncio.run(wait_for_gateway(f"ws://127.0.0.1:{sys.argv[1]}/tui"))
PY
then
    tail -40 "$JWS_WS/logs/startup.log" >&2
    exit 3
fi

# Run CLI; emit a failure JSON when its output carries no "ok", so stdout always
# holds exactly one result.
CLI_OUT="$(printf '%s' "$TASK" | jiuwenswarm --mode code.normal --json \
  --cwd "$PROJECT_DIR" --trusted-dir "$PROJECT_DIR")"
CLI_RC=$?
# The sidecar's own python: the task image need not ship python3, and -P keeps
# the repo from shadowing json.
if printf '%s' "$CLI_OUT" | "$TOOL_BIN/python3.12" -P -c 'import json,sys; d=json.load(sys.stdin); assert "ok" in d' 2>/dev/null; then
  printf '%s\n' "$CLI_OUT"
else
  printf '%s\n' "{\"exit_status\": \"error\", \"content\": \"\", \"error\": \"CLI failed rc=${CLI_RC}\"}"
fi
exit 0
