#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
docker buildx build --platform linux/amd64 --load -t cline-gui-tool:3.32.7 -f Dockerfile.cline-tool .
