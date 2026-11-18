# Launch a Sandbox

Uni-Agent provides an isolated and persistent execution environment for agents. Files, installed packages, and runtime state remain available across interactions within the same sandbox session.

This guide focuses on the ReAct Agent Tool workflow. It uses [`examples/quickstart/sandbox/demo.py`](https://github.com/verl-project/uni-agent/blob/main/examples/quickstart/sandbox/demo.py) to install a package, create and edit a Python script, execute it, and verify that state persists across tool calls.

```bash
DEBUG_MODE=1 SANDBOX_PROVIDER=xxx python examples/quickstart/sandbox/demo.py
```

!!! note "About `demo.py` and `DEBUG_MODE`"
    You can use this `demo.py` to run an end-to-end sandbox check.

    Set `DEBUG_MODE=1` to display the per-session `INFO` walkthrough in the console.

## Start a Sandbox

### Choose a Sandbox Backend

Uni-Agent supports multiple sandbox backends. Choose the backend that matches your workflow. Providers are loaded lazily, so only the selected backend SDK needs to be installed.

=== "Local"

    **Host execution only; `local` is not a sandbox.** Commands run directly on the host.

    !!! danger "Do not use `local` for sandboxed tasks"
        Use `local` **only** for tasks that do not require a sandbox, such as HotpotQA.
        Do not use it for tasks that require sandbox isolation: commands can read, modify,
        or delete files on the host and change the active Python environment. To run a
        sandbox locally, use the `Docker` backend instead.

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(provider="local")
    ```

=== "Docker"

    **Local, isolated.** [Docker](https://www.docker.com/) runs agents in containers on your machine.

    Install Docker and make sure its daemon is running. By default, Docker pulls the image when it is not already available locally.

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(
        provider="docker",
        image="python:3.12",
        runtime_timeout=3600,
        image_mounts=[
            {"image": "<tool-image>", "mount_path": "/opt/tool"},
        ],
        executable_paths={"tool": "/opt/tool/bin/tool"},
        sandbox_kwargs={
            # "missing" (default), "always", or "never".
            "pull_policy": "missing",
            # Optional arguments inserted before the image in `docker run`.
            "run_args": ["--network", "none"],
            # Optional seconds budget for pulling the image and for starting the container.
            "pull_timeout": 900,
            "start_timeout": 120,
        },
    )
    ```

    The provider starts an ephemeral container, executes commands with `docker exec`,
    transfers files with `docker cp`, and removes the container when the sandbox exits.
    Before `docker run`, the provider applies `pull_policy` uniformly to the task image
    and all mounted images. `pull_timeout` bounds each required `docker pull`, while
    `start_timeout` bounds `docker run`; both default to 600 seconds. The whole startup
    is also bounded by `SANDBOX_STARTUP_TIMEOUT` (600s by default).
    The container entrypoint is fixed to `sleep`, with `runtime_timeout` passed as
    its duration so the container exits at the configured lifetime. Task images must
    therefore provide `sleep`. Docker image mounts require the containerd image store;
    their source images are prepared according to `pull_policy` before `docker run`.
    Run `docker login <registry>` first when pulling from a private registry.

=== "veFaaS"

    **Remote cloud service.** [veFaaS](https://www.volcengine.com/product/vefaas) provides elastic, isolated sandboxes on Volcengine.

    Install its client dependencies:

    ```bash
    pip install volcengine-python-sdk swe-rex
    ```

    Configure the veFaaS endpoint and Volcengine credentials. You can follow the [Volcengine tutorial](https://www.volcengine.com/docs/6662/2278468?lang=zh) to obtain the required configuration parameters.

    ```bash
    export VEFAAS_FUNCTION_ID="<function-id>"
    export VEFAAS_FUNCTION_ROUTE="<function-route>"
    export VOLCE_ACCESS_KEY="<access-key>"
    export VOLCE_SECRET_KEY="<secret-key>"
    ```

    To spread load across several veFaaS functions, pass a comma-separated list
    to each variable; the i-th id pairs with the i-th route (so the two lists
    must have the same length), and each sandbox binds to one randomly chosen
    pair for its lifetime:

    ```bash
    export VEFAAS_FUNCTION_ID="<function-id-1>,<function-id-2>"
    export VEFAAS_FUNCTION_ROUTE="<function-route-1>,<function-route-2>"
    ```

    Create the sandbox configuration:

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(
        provider="vefaas",
        image="python:3.12",
        runtime_timeout=3600,
        sandbox_kwargs={"startup_timeout": 120},
    )
    ```

=== "Modal"

    **Remote cloud service.** [Modal](https://modal.com/) provides on-demand isolated sandboxes without requiring you to manage a cluster.

    Install and authenticate the Modal client:

    ```bash
    pip install modal
    modal token set
    ```

    Alternatively, you can provide the Modal credentials through environment variables:

    ```bash
    export MODAL_TOKEN_ID="<token-id>"
    export MODAL_TOKEN_SECRET="<token-secret>"
    ```

    Configure the image, lifecycle timeout, and optional Modal app name:

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(
        provider="modal",
        image="python:3.12",
        runtime_timeout=3600,
        image_mounts=[
            {"image": "<tool-image>", "mount_path": "/opt/tool"},
        ],
        executable_paths={"tool": "/opt/tool/bin/tool"},
        sandbox_kwargs={"app_name": "agent-sandbox"},
    )
    ```

    Modal builds each configured image and mounts it into the running
    Sandbox with `Sandbox.mount_image`. Note that Modal SDK 1.3.4 or newer is required when using `image_mounts`.

=== "E2B"

    **Remote cloud service.** [E2B](https://e2b.dev/) starts Firecracker-based
    sandboxes from pre-built templates.

    Install the SDK and configure its API key:

    ```bash
    pip install "e2b>=2.26,<3"
    export E2B_API_KEY="<e2b-api-key>"
    ```

    To use a template already provided by the service, pass its name or ID:

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(
        provider="e2b",
        runtime_timeout=3600,
        sandbox_kwargs={
            "template": "my-ready-template",
            "allow_internet_access": True,
            # Optional: proxy only E2B SDK traffic without setting a
            # process-wide HTTP_PROXY in the training worker.
            "proxy": "http://proxy.example:8080",
        },
    )
    ```

    Alternatively, pass an open-source image. The provider checks its
    deterministic template name and builds the template when missing:

    ```yaml
    sandbox:
      provider: e2b
      image: python:3.12
      sandbox_kwargs:
        cpu_count: 4
        memory_mb: 8192
    ```

    CPU and memory are part of the generated template name. Changing either
    value builds and uses a separate template.

    `sandbox_kwargs.proxy` is forwarded to E2B template operations, sandbox
    creation, and subsequent SDK requests. It does not set proxy variables
    inside the remote sandbox; use `sandbox_kwargs.envs` with `HTTP_PROXY` /
    `HTTPS_PROXY` when commands running in the sandbox also need a proxy.

    Commands and file operations run as `root` by default. Set
    `sandbox_kwargs.user: null` to use the template's default user instead.

    E2B does not provide OCI image mounts. Build a composite E2B template
    when the task needs a separate runtime image; configuring `image_mounts`
    is rejected explicitly. `executable_paths` remains available for binaries
    already present in the selected image or template.

    !!! warning "Gateway reachability"
        Host-side agents such as ReAct only use E2B for tools. Agents launched
        inside the sandbox, such as Claude Code, must be able to reach their
        model endpoint from E2B. Use a routable HTTPS Gateway address and an
        egress allowlist; a private worker address or `127.0.0.1` is not
        reachable from the E2B cloud.

=== "AgentKit"

    **Remote cloud service.** Create an [AgentKit sandbox template](https://docs.volcengine.com/docs/agentkit/tool-overview?lang=zh)
    and obtain its tool ID. AIO, Code, and Skills templates have been verified
    for command execution and file transfer. ArkClaw and Hermes do not expose
    the command endpoint used by this provider in the tested configurations.

    ```bash
    pip install 'agentkit-sdk-python>=0.9.2,<1'
    export VOLCENGINE_ACCESS_KEY="<access-key>"
    export VOLCENGINE_SECRET_KEY="<secret-key>"
    export AGENTKIT_TOOL_ID="<tool-id>"
    ```

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(provider="agentkit", runtime_timeout=3600)
    ```

    The region defaults to `cn-beijing`; set `AGENTKIT_REGION` or pass
    `sandbox_kwargs={"region": "cn-beijing", "tool_id": "<tool-id>"}` to override
    the region and tool selection. Use the start/stop example below to run a
    command. The template supplies the image and must include `bash`, `mktemp`,
    and `base64`. Omit `image`, or set `sandbox_kwargs.expected_image` to the
    template image when the task requires an `image`. Runtime image mounts and
    executable path overrides are not supported.

    Pass `timeout` to `sandbox.exec()` or `sandbox.exec_shell()` to set a
    per-command deadline. If omitted, the provider waits for the command to
    finish without a separate HTTP deadline; `runtime_timeout` still limits
    the session lifetime.

=== "OpenSandbox"

    **Remote or self-hosted service.** [OpenSandbox](https://github.com/alibaba/opensandbox)
    provides OS-level isolated sandboxes with a managed control plane.

    Install the SDK and configure the endpoint and API key through environment
    variables (or pass an `opensandbox.config.ConnectionConfig` via `sandbox_kwargs.connection_config`):

    ```bash
    pip install "opensandbox>=1.2"
    export OPEN_SANDBOX_DOMAIN="https://<management-endpoint>"
    export OPEN_SANDBOX_API_KEY="<api-key>"
    ```

    Use an `https://` endpoint: scheme-less or `http://` endpoints send the
    API key in cleartext, which is only appropriate for trusted local
    connections. The URL scheme covers the management API only -- command and
    filesystem traffic follows `ConnectionConfig.protocol` (default `http`).
    The full configuration below passes `ConnectionConfig(protocol="https")`
    to encrypt sandbox traffic as well.

    Start from an OCI image, or resume a previously created snapshot:

    ```python
    from opensandbox.config import ConnectionConfig

    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(
        provider="opensandbox",
        image="python:3.12",
        runtime_timeout=3600,
        sandbox_kwargs={
            "ready_timeout": 120,
            "cpu": 2,
            "memory_gb": 4,
            # Encrypt command and filesystem traffic, not just the management API.
            "connection_config": ConnectionConfig(protocol="https"),
            # Optional: cap outbound traffic without setting a process-wide
            # proxy in the training worker. Domain targets match every port;
            # a port restriction needs an IP/CIDR target (and opensandbox>=1.2).
            "network_policy": {
                "default_action": "deny",
                "egress": [{"action": "allow", "target": "pypi.org"}],
            },
        },
    )
    ```

    The instance lifetime is enforced server-side: `stop()` destroys the
    sandbox, and a worker that dies before `stop()` still gets the instance
    reclaimed at `runtime_timeout`. Commands run as native argv on the sandbox
    (no shell wrapping); a caller-set `timeout` is enforced by the server, and
    the deadline kill is reported as a command timeout. File operations use the
    SDK's filesystem API and create parent directories on write. Ports are
    exposed through the SDK's endpoint service; when an endpoint requires
    request headers, read them via `sandbox.get_port_endpoint(port)`. Image
    mounts are not supported -- bake tool images into the sandbox image or use
    SDK volumes instead.

=== "OpenYuanrong"

    **Remote or self-hosted service.** [OpenYuanrong](https://docs.openyuanrong.org/zh-cn/latest/index.html) provides elastic sandbox management for distributed agent workloads.

    Completed commands preserve their exit code, stdout, and stderr, including nonzero
    exits. These are command results; SDK exceptions still use the shared sandbox error policy.

    Install the sandbox SDK:

    ```bash
    pip install openyuanrong-sandbox
    ```

    Configure the service endpoint and credentials through environment variables:

    ```bash
    export OPENYUANRONG_SERVER_ADDRESS="<server-address>"
    export OPENYUANRONG_TOKEN="<token>"
    # Optional: TLS for the frontend (default "1"). Set to "0" for plain HTTP.
    export OPENYUANRONG_TLS="1"
    ```

    Configure the image, lifecycle timeout, and optional resource limits, mounts, and reverse tunnel:

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(
        provider="openyuanrong",
        image="python:3.12",
        runtime_timeout=3600,
        image_mounts=[
            {"image": "<tool-image>", "mount_path": "/opt/tool"},
        ],
        executable_paths={"tool": "/opt/tool/bin/tool"},
        sandbox_kwargs={
            "cpu": 1000,
            "memory": 2048,
            "cpu_limit": 4000,
            "mem_limit": 8192,
            "idle_timeout": 7200,
            # Reverse tunnel: let the sandbox reach a local gateway via 127.0.0.1:<proxy_port>.
            "upstream": "<gateway-host>:<gateway-port>",
            "proxy_port": 38197,
            # Forward sandbox ports to the host.
            "port_forwardings": [8080],
        },
    )
    ```

=== "OpenJiuwen agent-dx"

    **Self-hosted Environment service.** Install the verified agent-dx
    Environment SDK and configure authentication on each execution worker:

    ```bash
    pip install /path/to/agent-dx/platform/sdk/environment/python
    export ADX_SERVER_ADDRESS="<adx-api-host>:<port>"
    export ADX_TOKEN="<token>"
    export ADX_TLS="1"
    export ADX_TLS_VERIFY="1"
    ```

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(
        provider="agent_dx",
        image="python:3.12",
        runtime_timeout=3600,
        image_mounts=[
            {"image": "<tool-image>", "mount_path": "/opt/tool"},
        ],
        executable_paths={"tool": "/opt/tool/bin/tool"},
        sandbox_kwargs={
            "cpu": 1000,
            "memory": 2048,
            "cpu_limit": 4000,
            "mem_limit": 8192,
            "idle_timeout": 7200,
            # Reverse tunnel: let the sandbox reach a local gateway via 127.0.0.1:<proxy_port>.
            "upstream": "<gateway-host>:<gateway-port>",
            "proxy_port": 38197,
            # Forward sandbox ports to the host.
            "port_forwardings": [8080],
        },
    )
    ```

    For in-sandbox model calls, set `sandbox_kwargs.proxy_port: 38197` in a Task
    Config; `run_task` configures the reverse tunnel from the live Gateway Session.

=== "GKE Agent Sandbox"

    **Self-hosted on Kubernetes.** Each sandbox is a pod on a GKE cluster with the
    [Agent Sandbox](https://github.com/kubernetes-sigs/agent-sandbox) controller installed.
    Install the client packages listed in [Sandbox](../concepts/sandbox.md#gke-agent-sandbox-gke_agent_sandbox)
    and run with Kubernetes credentials for the namespace.

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(
        provider="gke_agent_sandbox",
        image="python:3.12",
        runtime_timeout=3600,
        sandbox_kwargs={
            "namespace": "default",
            # Optional: node labels the sandbox pods require.
            "node_selector": {"cloud.google.com/gke-nodepool": "sandbox-cpu-pool"},
            # Optional: sandboxes have no network access unless rules are given here.
            "network_policy": {"egress": [{}]},
        },
    )
    ```

=== "boxd"

    **Remote cloud service.** [boxd](https://boxd.sh?ref=uni-agent) runs each sandbox on its own
    microVM, a full Ubuntu machine with Docker. Install the SDK and set an API key; see
    [Sandbox](../concepts/sandbox.md#boxd-boxd) for all options.

    ```bash
    pip install "boxd>=0.3.2"
    export BOXD_API_KEY="<boxd-api-key>"
    ```

    ```python
    from uni_agent.sandbox import SandboxConfig

    config = SandboxConfig(
        provider="boxd",
        image="python:3.12",
        runtime_timeout=3600,
        sandbox_kwargs={
            # Optional: region ("fra" or "nyc") and machine size.
            "region": "nyc",
            "vcpu": 2,
            "memory": "8G",
        },
    )
    ```

`image_mounts` allows Uni-Agent to attach self-contained runtime images for black-box
agent harnesses to task sandboxes while keeping harness dependencies isolated
from task images; `executable_paths` exposes selected runtime commands.

### Start and Stop the Sandbox

Build the selected provider from its configuration:

```python
from uni_agent.sandbox import build_sandbox

sandbox = build_sandbox(config)
```

Entering the async context starts the selected backend. Exiting it releases remote resources:

```python
async with sandbox:
    result = await sandbox.exec_shell("...")
    ...
```

## Build a ReAct Toolbox

A ReAct agent interacts with the sandbox through tools. The demo binds a stateful shell and a file editor:

```python
from uni_agent.tools import Toolbox

tool_specs = [
    {"name": "stateful_shell", "command_timeout": 120},
    {"name": "str_replace_editor"},
]

toolbox = Toolbox.from_specs(tool_specs, sandbox=sandbox)
```

Enter the toolbox and export the model-facing tool schemas:

```python
async with toolbox.entered(retry=3, timeout=60):
    schemas = toolbox.schemas()
```

`stateful_shell` is exposed to the model as `shell`. Tools route their operations through the sandbox backend.

## Run Tool Calls

Use the shell tool to install dependencies and execute commands:

```python
result = await toolbox.call(
    "shell",
    {"command": "pip install -q numpy && echo installed"},
)
```

Use the editor to create a Python script inside the sandbox:

```python
script = "import numpy as np\nprint(int(np.array([1, 2, 4]).sum()))\n"

await toolbox.call(
    "str_replace_editor",
    {
        "command": "create",
        "path": "/tmp/demo.py",
        "file_text": script,
    },
)
```

The shell can immediately run the file created by the editor:

```python
result = await toolbox.call(
    "shell",
    {"command": "python3 /tmp/demo.py"},
)
print(result)
```

## Verify Persistence

All tools share the sandbox lifecycle and filesystem:

- Packages installed by one call remain available to later calls.
- Files written by the editor can be executed and read by the shell.
- The stateful shell preserves environment variables and its working directory.
- The editor is stateless; its files persist because they live in the shared sandbox.

For example, a later shell call still sees a previous `cd`:

```python
await toolbox.call("shell", {"command": "cd /tmp"})
result = await toolbox.call("shell", {"command": "pwd; python3 demo.py"})
```

Both `Sandbox` and `Toolbox` use async context managers, so tools are closed and remote resources are released even if a call fails.

## Run the Complete Demo

After configuring a supported backend above, run the complete connectivity and persistence check:

=== "Local"

    ```bash
    DEBUG_MODE=1 SANDBOX_PROVIDER=local python examples/quickstart/sandbox/demo.py
    ```

=== "Docker"

    ```bash
    DEBUG_MODE=1 SANDBOX_PROVIDER=docker python examples/quickstart/sandbox/demo.py
    ```

=== "veFaaS"

    ```bash
    DEBUG_MODE=1 SANDBOX_PROVIDER=vefaas python examples/quickstart/sandbox/demo.py
    ```

=== "Modal"

    ```bash
    DEBUG_MODE=1 SANDBOX_PROVIDER=modal python examples/quickstart/sandbox/demo.py
    ```

=== "E2B"

    ```bash
    DEBUG_MODE=1 SANDBOX_PROVIDER=e2b IMAGE=python:3.12 \
      python examples/quickstart/sandbox/demo.py
    ```

=== "OpenYuanrong"

    ```bash
    DEBUG_MODE=1 SANDBOX_PROVIDER=openyuanrong python examples/quickstart/sandbox/demo.py
    ```

=== "OpenJiuwen agent-dx"

    ```bash
    DEBUG_MODE=1 SANDBOX_PROVIDER=agent_dx IMAGE=python:3.12 \
      python examples/quickstart/sandbox/demo.py
    ```

=== "GKE Agent Sandbox"

    ```bash
    DEBUG_MODE=1 SANDBOX_PROVIDER=gke_agent_sandbox SANDBOX_NAMESPACE=<namespace> \
      python examples/quickstart/sandbox/demo.py
    ```

    Sandboxes have no network access by default, so the demo's `pip install numpy` step
    fails unless `IMAGE` already contains numpy.

=== "boxd"

    ```bash
    DEBUG_MODE=1 SANDBOX_PROVIDER=boxd IMAGE=python:3.12 \
      python examples/quickstart/sandbox/demo.py
    ```

Next, [verify task oracle solutions](oracle-verification.md) against the configured sandbox before running agent inference or training.

## Build a Tool Image (Sidecar)

You can ask an AI assistant to follow this section. Provide the tool's name, version, and any custom scripts or dependencies.

On Docker, Modal, OpenYuanRong, OpenJiuwen agent-dx, or boxd, use [`image_mounts`](../concepts/sandbox.md#runtime-images) to add a tool without rebuilding the task image.
Copy a Dockerfile and `build_tool.sh` into `examples/my_tool_swe_task/` from one of these examples:

| Runtime | Dockerfile | Build script |
| --- | --- | --- |
| Python | [Mini-SWE-Agent](https://github.com/verl-project/uni-agent/blob/main/examples/mini_swe_agent/Dockerfile.mini-swe-agent-tool) | [build_tool.sh](https://github.com/verl-project/uni-agent/blob/main/examples/mini_swe_agent/build_tool.sh) |
| Node.js | [OpenClaw](https://github.com/verl-project/uni-agent/blob/main/examples/blackbox_recipes/openclaw_swe_task/Dockerfile.openclaw-tool) | [build_tool.sh](https://github.com/verl-project/uni-agent/blob/main/examples/blackbox_recipes/openclaw_swe_task/build_tool.sh) |

Rename the Dockerfile to `Dockerfile.my-tool` and update its `-f` path in `build_tool.sh`.
Pin the tool and runtime versions and install them under `/opt/my-tool`.
You can also copy custom dependencies, configuration files, or agent startup scripts into this directory during the build.
Note any dependencies provided by the task image in Dockerfile comments.
Copy any local files referenced by `COPY` (such as `run_agent.py`) into the new recipe directory. Remove the launcher `COPY` line if you do not need it.

The final image should contain the tool directory's contents at its root:

```dockerfile
FROM scratch
COPY --from=builder /opt/my-tool/ /
```

Replace `builder` with your installation stage's name. You can replace `scratch` with another base image, but keep a separate final stage. Preserve this root layout so `bin/...` mounts as `/opt/my-tool/bin/...`.
Mounting does not apply the image's `ENV` settings or run its `ENTRYPOINT`.

In `build_tool.sh`, keep the script directory as the build context and add `--platform linux/amd64` to `docker build`.
If it uses `--target tool`, change `tool` to your final stage's name or remove the option.
Build with Docker and Bash; on ARM machines, enable amd64 emulation first.
If downloads are slow or fail, use an image or package mirror in China, or configure an HTTP/HTTPS proxy for Docker and the build tools.
Run from the repository root:

```bash
# Build and check the platform and size.
TOOL_IMAGE=my-tool TOOL_TAG=v1 bash examples/my_tool_swe_task/build_tool.sh
docker image inspect my-tool:v1 --format '{{.Os}}/{{.Architecture}} {{.Size}} bytes'

# Optional: build and push to a registry the sandbox can pull from.
docker login registry.example.com
TOOL_IMAGE=my-tool TOOL_TAG=v1 bash examples/my_tool_swe_task/build_tool.sh \
  --registry registry.example.com/team
```

In your [provider configuration](#choose-a-sandbox-backend), set `image_mounts[].image` to the published image and `mount_path` to `/opt/my-tool`.
Use `executable_paths` to run a tool by name. This replaces any existing command with the same name. If your image includes Python, run it directly using its full path, such as `/opt/my-tool/bin/python`, to avoid replacing the task's Python.

Edits inside a sandbox do not update the published sidecar image.
To publish changes, update the recipe files, rebuild the image, and push a new tag.
