#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MY_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MY_DIR/.." && pwd)"
ROOT="$(cd "$REPO_ROOT/.." && pwd)"
ADX_SOURCE="$MY_DIR/dep/agent-dx"

write_client_env() {
    local role="$1" address="$2" registry="$3"
    (
        umask 077
        cat >"$ADX_ROOT/agent_dx.env" <<ENV
export ADX_ROLE=$role
export ADX_REGISTRY=$registry
export ADX_SERVER_ADDRESS=$address
export ADX_GATEWAY_ADDRESS=$address
export ADX_TOKEN=local
export ADX_TLS=0
export ADX_TLS_VERIFY=0
export ADX_GATEWAY_TLS=0
export ADX_TUNNEL_SSL_VERIFY=0
ENV
    )
}

write_runtime_config() {
    cat <<YAML
package_dir: $ADX_ROOT/install/current
state_dir: $ADX_ROOT/install/run/control
runtime_profile:
  rootfs:
    runtime_class: runsc
    type: local
    path: $ADX_ROOT/install/current/runtime/adx-runtime-rootfs.img
    readonly: false
  bootstrap:
    type: erofs
    root: $ADX_ROOT/install/current/runtime/adx-runtime-rootfs.img
    target: /__adx
    entrypoint:
      - /__adx/usr/local/bin/adx-execd
    image_process_config: /etc/adx-image-process.json
  env:
    PATH: /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
YAML
}

download() {
    local url="$1" name="$2" checksum="${3:-}"
    mkdir -p "$ADX_DOWNLOAD_DIR"
    if [[ ! -f "$ADX_DOWNLOAD_DIR/$name" ]]; then
        curl -fL --retry 3 "$url" -o "$ADX_DOWNLOAD_DIR/$name.part"
        if [[ -n "$checksum" ]]; then
            printf '%s  %s\n' "$checksum" "$ADX_DOWNLOAD_DIR/$name.part" | sha256sum -c -
        fi
        mv "$ADX_DOWNLOAD_DIR/$name.part" "$ADX_DOWNLOAD_DIR/$name"
    fi
    if [[ -n "$checksum" ]]; then
        printf '%s  %s\n' "$checksum" "$ADX_DOWNLOAD_DIR/$name" | sha256sum -c -
    fi
}

download_release() {
    download "$ADX_RELEASE_MANIFEST_URL" "manifest-$ADX_ARCH.json"
    local url checksum
    read -r url checksum < <(python3 -c '
import json, sys
manifest = json.load(open(sys.argv[1]))
artifact = next(item for item in manifest["artifacts"] if item["name"] == "adx-release.tar.gz")
print(artifact["url"], artifact["sha256"])
' "$ADX_DOWNLOAD_DIR/manifest-$ADX_ARCH.json")
    if [[ -n "${ADX_RELEASE_SHA256:-}" && "$checksum" != "$ADX_RELEASE_SHA256" ]]; then
        echo "Unexpected Agent DX release digest: $checksum" >&2
        return 1
    fi
    download "$url" "adx-release-$ADX_ARCH.tar.gz" "$checksum"

    read -r url checksum < <(python3 -c '
import json, sys
artifact = json.load(open(sys.argv[1]))["artifacts"][sys.argv[2]]
print(artifact["url"], artifact["sha256"])
' "$ADX_SOURCE/third_party/sandboxd/artifacts.json" "$ADX_TARGET")
    download "$url" backend-$ADX_ARCH.tar.gz "$checksum"
}

deploy() {
    if [[ -x "$ADX_ROOT/bin/adxctl" && -f "$ADX_ROOT/install/config/deployment.yaml" ]]; then
        return
    fi

    download_release
    mkdir -p "$ADX_ROOT"/{release,backend,sandboxd-config,sandboxd-state,registry-data,bin}
    tar -xzf "$ADX_DOWNLOAD_DIR/adx-release-$ADX_ARCH.tar.gz" -C "$ADX_ROOT/release"
    cmp "$ADX_ROOT/release/third_party/sandboxd/source.json" "$ADX_SOURCE/third_party/sandboxd/source.json"
    tar -xzf "$ADX_DOWNLOAD_DIR/backend-$ADX_ARCH.tar.gz" -C "$ADX_ROOT/backend"
    if [[ ! -x "$ADX_ROOT/backend/runsc" ]]; then
        python3 "$ADX_SOURCE/build/release/download_runsc.py" \
            --target "$ADX_TARGET" --output "$ADX_ROOT/backend/runsc"
    fi
    "$ADX_ROOT/release/install.sh" --prefix "$ADX_ROOT/install" --bin-dir "$ADX_ROOT/bin" --replace

    # Reuse the upstream sandboxd defaults with paths relative to this installation.
    local sandboxd_defaults="$ADX_SOURCE/build/release/sandboxd"
    sed -e "s|^ip_range = .*|ip_range = \"$ADX_SANDBOX_IP_RANGE\"|" \
        -e "s|/var/lib/adx-sandboxd/root|$ADX_RUNTIME_ROOT|g" \
        -e "s|/var/lib/adx-sandboxd|$ADX_ROOT/sandboxd-state|g" \
        -e "s|/opt/adx/current/runtime/sandboxd|$ADX_ROOT/backend|g" \
        -e "s|/etc/adx/sandboxd|$ADX_ROOT/sandboxd-config|g" \
        "$sandboxd_defaults/sandboxd.toml" >"$ADX_ROOT/sandboxd-config/sandboxd.toml"
    cp -n "$sandboxd_defaults"/*.json "$ADX_ROOT/sandboxd-config/"

    cat >"$ADX_ROOT/registry-config.yaml" <<YAML
version: 0.1
log:
  level: info
storage:
  filesystem:
    rootdirectory: $ADX_ROOT/registry-data
http:
  addr: $ADX_REGISTRY
YAML

    write_client_env standalone 127.0.0.1:8080 "$ADX_REGISTRY"

    local config="$ADX_ROOT/install/config/deployment.yaml"
    "$ADX_ROOT/bin/adxctl" -c "$config" config init --compact
    cat >>"$config" <<YAML
internal_security: network
ingress_http_listen: 127.0.0.1:8080
unauthenticated_tenant: hzk
YAML
    write_runtime_config >>"$config"
    cat >>"$config" <<YAML
service_overrides:
  redis:
    config:
      data_dir: $ADX_ROOT/install/data/redis
  adxlet:
    config:
      sandboxd_socket: $ADX_ROOT/sandboxd-state/sandboxd.sock
      proxy_socket: $ADX_ROOT/install/run/node/route.sock
      runtime_logs:
        directory: $ADX_ROOT/install/run/control/logs/runtime
      runtime_control:
        listen: $ADX_SANDBOX_GATEWAY:19003
        advertised_address: http://$ADX_SANDBOX_GATEWAY:19003
        key_file: $ADX_ROOT/install/data/runtime-control-key
      checkpoint_dir: $ADX_ROOT/install/data/checkpoints
      resource_source:
        kind: auto
        disk_path: $ADX_ROOT/install/data
      degradation_journal: $ADX_ROOT/install/data/degraded/results.sqlite
    env:
      ADX_DATA_PLANE_RELAY_ACTIVITY_UDS_DIR: $ADX_ROOT/install/run/node
      ADX_DATA_PLANE_ALLOWED_TARGET_CIDRS: $ADX_SANDBOX_CIDR
YAML
    "$ADX_ROOT/bin/adxctl" -c "$config" validate
}

wait_http() {
    local url="$1"
    for i in $(seq 1 60); do
        if curl -fsS --max-time 1 "$url" >/dev/null 2>&1; then
            return
        fi
        sleep 1
    done
    echo "Service did not become ready: $url" >&2
    return 1
}

start_services() {
    if [[ ! -x "$ADX_ROOT/bin/adxctl" || ! -f "$ADX_ROOT/install/config/deployment.yaml" ]]; then
        echo "Agent DX is not deployed: complete the container installation first." >&2
        return 1
    fi
    source "$ADX_ROOT/agent_dx.env"
    if [[ "${ADX_ROLE:-standalone}" != worker ]] && ! curl -fsS --max-time 2 "http://$ADX_REGISTRY/v2/" >/dev/null 2>&1; then
        nohup docker-registry serve "$ADX_ROOT/registry-config.yaml" >"$ADX_ROOT/registry.log" 2>&1 </dev/null &
        echo $! >"$ADX_ROOT/registry.pid"
    fi
    wait_http "http://$ADX_REGISTRY/v2/"

    install -d -m 700 "$ADX_RUNTIME_ROOT"
    if ! "$ADX_ROOT/backend/sbox" -a "$ADX_ROOT/sandboxd-state/sandboxd.sock" list >/dev/null 2>&1; then
        PATH="$ADX_ROOT/backend:$PATH" nohup "$ADX_ROOT/backend/sandboxd" \
            --root "$ADX_ROOT/sandboxd-state" --config "$ADX_ROOT/sandboxd-config/sandboxd.toml" \
            --socket "$ADX_ROOT/sandboxd-state/sandboxd.sock" --http-address 127.0.0.1:23099 \
            --log-file "$ADX_ROOT/sandboxd-state/sandboxd.log" >"$ADX_ROOT/sandboxd-supervisor.log" 2>&1 </dev/null &
        echo $! >"$ADX_ROOT/sandboxd.pid"
    fi

    if ! "$ADX_ROOT/bin/adxctl" -c "$ADX_ROOT/install/config/deployment.yaml" status >/dev/null 2>&1; then
        nohup "$ADX_ROOT/bin/adxctl" -c "$ADX_ROOT/install/config/deployment.yaml" run >"$ADX_ROOT/adx-supervisor.log" 2>&1 </dev/null &
    fi
    wait_http "http://$ADX_SERVER_ADDRESS/healthz"
}

configure_cluster() (
    local ROLE="$1" CONFIG PASSWORD PROFILE
    local PASSWORD_FILE="$ADX_ROOT/install/config/secrets/cluster-redis-password"
    CONFIG="$ADX_ROOT/install/config/deployment.yaml"
    if [[ "$ROLE" == head && ! -s "$PASSWORD_FILE" ]]; then
        (umask 077; openssl rand -hex 32 >"$PASSWORD_FILE")
    fi
    PASSWORD="$(cat "$PASSWORD_FILE")"
    PROFILE=node
    if [[ "$ROLE" == head ]]; then
        : "${ADX_CLIENT_CIDRS:?Set trusted training and worker CIDRs}"
        PROFILE=standalone
    fi

    umask 077
    cat > "$CONFIG.new" <<YAML
schema_version: 1
profile: $PROFILE
internal_security: network
redis_url: redis://:$PASSWORD@$ADX_HEAD_IP:6379/
namespace: adx
YAML
    write_runtime_config >>"$CONFIG.new"

    if [[ "$ROLE" == head ]]; then
        cat >> "$CONFIG.new" <<YAML
ingress_http_listen: $ADX_HEAD_IP:8080
unauthenticated_tenant: hzk
service_overrides:
  redis:
    config:
      bind: $ADX_HEAD_IP
      data_dir: $ADX_ROOT/install/data/redis
      password_file: $PASSWORD_FILE
  coordinator:
    config:
      listen: $ADX_HEAD_IP:19000
      advertised_address: http://$ADX_HEAD_IP:19000
      placement: spread
  ingress:
    env:
      ADX_DATA_PLANE_INGRESS_ALLOWED_CLIENT_CIDRS: $ADX_CLIENT_CIDRS,127.0.0.1/32
YAML
    else
        echo "service_overrides:" >> "$CONFIG.new"
    fi

    cat >> "$CONFIG.new" <<YAML
  adxlet:
    config:
      node_id: node-$ADX_NODE_IP
      listen: $ADX_NODE_IP:19001
      advertised_address: $ADX_NODE_IP:19001
      proxy_address: $ADX_NODE_IP:19002
      sandboxd_socket: $ADX_ROOT/sandboxd-state/sandboxd.sock
      proxy_socket: $ADX_ROOT/install/run/node/route.sock
      runtime_logs:
        directory: $ADX_ROOT/install/run/control/logs/runtime
      runtime_control:
        listen: $ADX_SANDBOX_GATEWAY:19003
        advertised_address: http://$ADX_SANDBOX_GATEWAY:19003
        key_file: $ADX_ROOT/install/data/runtime-control-key
      checkpoint_dir: $ADX_ROOT/install/data/checkpoints
      resource_source:
        kind: auto
        disk_path: $ADX_ROOT/install/data
      degradation_journal: $ADX_ROOT/install/data/degraded/results.sqlite
    env:
      ADX_DATA_PLANE_RELAY_ACTIVITY_UDS_DIR: $ADX_ROOT/install/run/node
      ADX_DATA_PLANE_RELAY_BIND: $ADX_NODE_IP:19002
      ADX_DATA_PLANE_RELAY_ADVERTISE_ADDRESS: $ADX_NODE_IP:19002
      ADX_DATA_PLANE_ALLOWED_INGRESS_CIDRS: $ADX_HEAD_IP/32,127.0.0.1/32
      ADX_DATA_PLANE_ALLOWED_TARGET_CIDRS: $ADX_SANDBOX_CIDR
YAML

    mv "$CONFIG.new" "$CONFIG.cluster.yaml"
    "$ADX_ROOT/bin/adxctl" -c "$CONFIG.cluster.yaml" validate
    mv "$CONFIG.cluster.yaml" "$CONFIG"

    write_client_env "$ROLE" "$ADX_HEAD_IP:8080" "$ADX_HEAD_IP:15000"
    if [[ "$ROLE" == head ]]; then
        sed -i "s/addr: .*/addr: 0.0.0.0:15000/" "$ADX_ROOT/registry-config.yaml"
    fi
)

deploy_inside() {
    if [[ ! -e /.dockerenv && ! -e /run/.containerenv ]]; then
        echo "The inside command must run in an Agent DX container." >&2
        return 2
    fi
    local role="$1"
    ADX_ROOT="$(realpath -m "$ADX_ROOT")"
    ADX_DOWNLOAD_DIR="$(realpath -m "$ADX_DOWNLOAD_DIR")"
    ADX_REGISTRY="${ADX_REGISTRY:-127.0.0.1:15000}"
    ADX_RUNTIME_ROOT="${ADX_RUNTIME_ROOT:-$ADX_ROOT/runtime}"
    case "$(uname -m)" in
        aarch64) ADX_ARCH=arm64; ADX_TARGET=aarch64-unknown-linux-gnu ;;
        x86_64) ADX_ARCH=amd64; ADX_TARGET=x86_64-unknown-linux-gnu ;;
        *) echo "Unsupported Agent DX architecture: $(uname -m)" >&2; exit 2 ;;
    esac
    ADX_SANDBOX_IP_RANGE="${ADX_SANDBOX_IP_RANGE:-10.88.0.1/22}"
    ADX_SANDBOX_GATEWAY="${ADX_SANDBOX_IP_RANGE%/*}"
    ADX_SANDBOX_CIDR="$(python3 -c 'import ipaddress,sys; print(ipaddress.ip_network(sys.argv[1], strict=False))' "$ADX_SANDBOX_IP_RANGE")"
    ADX_RELEASE_MANIFEST_URL="${ADX_RELEASE_MANIFEST_URL:-https://agent-dx.obs.cn-southwest-2.myhuaweicloud.com/adx/daily/master/linux/$ADX_ARCH/manifest.json}"

    deploy
    if [[ "$role" != standalone ]] && ! grep -qx "export ADX_ROLE=$role" "$ADX_ROOT/agent_dx.env"; then
        configure_cluster "$role"
    fi
    start_services
}

deploy_host() {
    local ROLE="${1:-standalone}" default_pool
    local ADX_CONTAINER="${ADX_CONTAINER:-officebench-agent-dx}"
    local ADX_IMAGE="${ADX_IMAGE:-officebench-agent-dx:ubuntu24.04}"
    local ADX_ROOT="${ADX_ROOT:-/var/lib/officebench-agent-dx}"
    local ADX_DOWNLOAD_DIR="${ADX_DOWNLOAD_DIR:-$ADX_ROOT/downloads}"
    local ADX_SDK_DIR="${ADX_SDK_DIR:-$ROOT/data/agent-dx-sdk}"

    case "$ROLE" in
        standalone|head) default_pool=10.88.0.1/22 ;;
        worker) default_pool=10.88.4.1/22 ;;
        stop) exec docker stop "$ADX_CONTAINER" ;;
        *) echo "Usage: $0 [standalone|head|worker|stop]" >&2; exit 2 ;;
    esac

    if [[ "$ROLE" != standalone ]]; then
        : "${ADX_HEAD_IP:?Set the Agent DX head IP}"
        : "${ADX_NODE_IP:?Set the local node IP}"
    fi

    if ! docker image inspect "$ADX_IMAGE" >/dev/null 2>&1; then
        docker build -t "$ADX_IMAGE" - < "$ADX_SOURCE/build/images/Dockerfile.e2e-runtime"
    fi

    mkdir -p "$ADX_ROOT" "$ADX_DOWNLOAD_DIR" "$ADX_SDK_DIR"
    if ! docker container inspect "$ADX_CONTAINER" >/dev/null 2>&1; then
        docker run -d --name "$ADX_CONTAINER" --privileged --network host --cgroupns private \
            -v "$REPO_ROOT:$REPO_ROOT:ro" \
            -v "$ADX_ROOT:$ADX_ROOT" \
            -v "$ADX_DOWNLOAD_DIR:$ADX_DOWNLOAD_DIR" \
            -e "ADX_ROOT=$ADX_ROOT" -e "ADX_DOWNLOAD_DIR=$ADX_DOWNLOAD_DIR" \
            "$ADX_IMAGE" sleep infinity
    elif [[ "$(docker inspect -f '{{.State.Running}}' "$ADX_CONTAINER")" != true ]]; then
        docker start "$ADX_CONTAINER" >/dev/null
    fi

    export ADX_SANDBOX_IP_RANGE="${ADX_SANDBOX_IP_RANGE:-$default_pool}"
    local run_in_container=(docker exec -e ADX_HEAD_IP -e ADX_NODE_IP -e ADX_CLIENT_CIDRS
        -e ADX_SANDBOX_IP_RANGE -e ADX_RELEASE_MANIFEST_URL -e ADX_RELEASE_SHA256 -e ADX_REGISTRY
        "$ADX_CONTAINER")
    "${run_in_container[@]}" bash "$SCRIPT_DIR/deploy_agent_dx.sh" inside "$ROLE"
    docker cp "$ADX_CONTAINER:$ADX_ROOT/install/current/sdk/." "$ADX_SDK_DIR"
    printf 'Connection settings: %s\nEnvironment SDK: %s\n' "$ADX_ROOT/agent_dx.env" "$ADX_SDK_DIR"
}

if [[ "${1:-}" == inside ]]; then
    deploy_inside "${2:?Set the Agent DX role}"
else
    deploy_host "${1:-standalone}"
fi
