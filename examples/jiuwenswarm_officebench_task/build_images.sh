#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target=all
case "${1:-}" in
    all|officebench|jiuwenswarm) target="$1"; shift ;;
esac

registry=
if_missing=false
pip_index="${PIP_INDEX_URL:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --if-missing) if_missing=true; shift ;;
        --registry) registry="${2%/}"; shift 2 ;;
        --pip-index) pip_index="$2"; shift 2 ;;
        *) echo "Usage: $0 [all|officebench|jiuwenswarm] [--registry HOST] [--pip-index URL] [--if-missing]" >&2; exit 2 ;;
    esac
done

build_image() {
    local dockerfile="$1" context="$2" image="$3"
    shift 3
    if [[ "$if_missing" == true ]]; then
        if [[ -n "$registry" ]]; then
            docker manifest inspect --insecure "$registry/$image" >/dev/null 2>&1 && return 0
        else
            docker image inspect "$image" >/dev/null 2>&1 && return 0
        fi
    fi
    local args=(-t "$image" "$@")
    if [[ -n "$pip_index" ]]; then
        args+=(--build-arg "PIP_INDEX_URL=$pip_index")
    fi
    if [[ -n "$registry" ]]; then
        args+=(-t "$registry/$image")
    fi

    docker build -f "$HERE/$dockerfile" "${args[@]}" "$context"
    if [[ -n "$registry" ]]; then
        docker push "$registry/$image"
    fi
}

if [[ "$target" != jiuwenswarm ]]; then
    build_image Dockerfile.officebench "${OFFICEBENCH_ROOT:-$HERE/../../my/dep/OfficeBench}" \
        "${OFFICEBENCH_IMAGE:-officebench}:${OFFICEBENCH_TAG:-0.1}"
fi
if [[ "$target" != officebench ]]; then
    build_image Dockerfile.jiuwenswarm "$HERE" \
        "${JIUWENSWARM_IMAGE:-jiuwenswarm}:${JIUWENSWARM_TAG:-0.7}" \
        --build-arg "PBS_ARCH=${PBS_ARCH:-$(uname -m)}"
fi
