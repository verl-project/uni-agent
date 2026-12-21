# Sandbox

A Sandbox is the execution boundary of an agent episode. It owns the runtime lifecycle and provides a common data plane for commands, files, uploads, downloads, and optional port exposure.

Tools depend on the narrow `SandboxBackend` protocol. Tasks and Agents receive the full `Sandbox` object, but the Task remains responsible for starting and stopping it.

## Built-in Providers

Providers are registered lazily in `uni_agent.sandbox.registry`. See [Launch a Sandbox](../quickstart/launch-sandbox.md) for setup guides per provider.

| Provider (`provider`) | Runtime Environment | `image_mounts` | Reverse Tunnel |
| --- | --- | :---: | :---: |
| `local` | Direct host process (not isolated; non-sandboxed tasks only) | No | No |
| `docker` | Local or remote Docker daemon container | Yes | No |
| `vefaas` | Volcengine FaaS serverless sandbox | No | No |
| `modal` | Modal serverless cloud container | Yes | No |
| `e2b` | E2B hosted or self-hosted cloud sandbox | No | No |
| `agentkit` | AgentKit cloud sandbox | No | No |
| `openyuanrong` | OpenYuanRong / AKernel cluster sandbox | Yes | Yes |
| `agent_dx` | OpenJiuwen Agent DX cluster sandbox | Yes | Yes |
| `gke_agent_sandbox` | Kubernetes / GKE `agent-sandbox` CRD pods | No | No |
| `boxd` | boxd microVM (optional nested Docker container) | Yes (with `image`) | No |

## Configuration

`SandboxConfig` selects the provider and carries common lifecycle settings:

```python
from uni_agent.sandbox import SandboxConfig, build_sandbox

config = SandboxConfig(
    provider="modal",
    image="python:3.12",
    runtime_timeout=3600,
    sandbox_kwargs={"app_name": "agent-sandbox"},
)

sandbox = build_sandbox(config)
```

The standard fields are:

- `provider`: registered backend name.
- `image`: container image used by image-backed providers such as Docker and Modal.
- `image_map`: optional rewrite from the dataset image name to the image your cluster can pull (see below).
- `image_mounts`: optional runtime images mounted into the task sandbox.
- `executable_paths`: command names mapped to executables supplied by the task or mounted images.
- `runtime_timeout`: maximum sandbox lifetime.
- `sandbox_kwargs`: provider-specific constructor arguments.

Unknown fields are rejected. Put provider-specific options inside `sandbox_kwargs`.

### `image_map`

SWE-Bench samples ship with public image names such as `swebench/sweb.eval.x86_64.astropy_1776_astropy-13033`. If your cluster cannot pull those names (private registry, mirror, or a local tag), add `image_map` under `sandbox` in Task Config. Do not edit the parquet.

```yaml
sandbox:
  provider: vefaas
  image_map:
    - from: "swebench/**:latest"
      to: "<your-registry>/swe-bench-verified/**:v2"
    - from: "swerebench/**:latest"
      to: "<your-registry>/swe-rebench/**:latest"
```

`**` copies the instance-specific path, so `swebench/sweb.eval.x86_64.astropy_1776_astropy-13033` becomes `<your-registry>/swe-bench-verified/sweb.eval.x86_64.astropy_1776_astropy-13033:v2`.

List as many rules as you need; the first matching `from` is used. Images that match none of the rules are left unchanged.

### Runtime images

Black-box agent harnesses can be packaged separately from task images and attached with:

```yaml
sandbox:
  provider: modal
  image: swebench/sweb.eval.x86_64.example
  image_mounts:
    - image: docker.io/example/claude-code-runtime:1.0
      mount_path: /opt/agent-runtime
  executable_paths:
    claude: /opt/agent-runtime/bin/claude
```

Docker, Modal, OpenJiuwen agent-dx, OpenYuanRong and boxd support `image_mounts`. `image_map` rewrites only the task `image`, so mounted image references must already be complete and pullable. `executable_paths` exposes selected mounted commands after startup; Local and veFaaS reject it, and boxd accepts it only with an `image`.

## Lifecycle

Use a Sandbox as an async context manager:

```python
async with sandbox:
    result = await sandbox.exec_shell("python --version")
```

Entering the context starts the backend with retry, timeout, and global startup-concurrency controls. Exiting the context calls `stop()` even when the episode raises.

The shared lifecycle uses:

- `SANDBOX_STARTUP_TIMEOUT`: startup timeout, 600 seconds by default.
- `SANDBOX_STARTUP_CONCURRENCY`: process-wide startup limit, 64 by default.
- `SANDBOX_STOP_TIMEOUT`: timeout for the cleanup `stop()` after a failed or cancelled start, 120 seconds by default. Cancellation waits for this cleanup, so the bound keeps a hung provider from blocking it forever.

Remote providers should implement `is_alive()` as a non-throwing health probe.

### Local command termination

LocalSandbox command execution requires POSIX process groups; other platforms
return an explicit unsupported-platform error before spawning a command.
The POSIX LocalSandbox starts each command in a new session with stdin connected
to `/dev/null`. Timeout and cancellation terminate the command's process group.
Cancellation while spawning uses the same cleanup after the process handle
becomes available. Abnormal exec callers wait for signals without waiting indefinitely for
inherited stdout or stderr pipes. The owning Sandbox retains a separate
transport drain for `stop()`.

Some harnesses, including OpenCode 1.19.3, create additional sessions for their
tools. Before terminating a still-active command, LocalSandbox takes a POSIX
`ps` snapshot and follows PPID ancestry to find those descendant groups. It
signals the original group and extra groups that still have an observed member.
Snapshot or signal failures produce warnings; a timeout result or propagated
cancellation alone is not proof that all descendants exited.

This is best-effort cleanup of an active process tree, not containment. A child
that was already reparented, a process created after the snapshot, a permission
failure, or PID/PGID reuse can defeat this mechanism. A normal shell background
job can be reparented after its shell exits; this limitation does not require
hostile daemonization. LocalSandbox does not provide container isolation.

The snapshot requires POSIX `ps`, adds a subprocess on abnormal termination, and
uses a one-second timeout. Snapshot and signalling run in the event loop's default
executor, so they do not block unrelated event-loop work. The caller waits for
cleanup even if cancelled again; cancellation received during timeout cleanup is
propagated after cleanup. Executor queueing adds to the snapshot timeout: this is
not a one-second end-to-end cancellation bound. Spawn-time cancellation still
returns before the handle exists; its later cleanup is retained and submitted
immediately when spawning completes. Owners must cancel/join their exec callers, then await `sandbox.stop()` (or exit
its async context) before closing the event loop. `stop()` waits for this
instance's cancelled spawns and transport drains, including through repeated
cancellation. It does not cancel unrelated active exec calls or wait for other
Sandbox instances. It is safe to call again after teardown.

Draining the default executor alone, including through `asyncio.run`, does not
wait for all subprocess pipe and child-exit callbacks. Once signals complete,
the transport drain reads remaining output and waits for EOF for up to one
second. If an escaped descendant holds a pipe, it logs a warning, closes local
transports through asyncio.Process's private transport (there is no public
Process.close API), and waits up to one further second for the leader's exit.
This releases local resources without claiming to terminate escaped processes.
The drain cannot bound unresolved spawning or a permanently saturated executor;
these must make progress. Abrupt process or custom event-loop shutdown cannot
guarantee cleanup. Normal completion keeps its
existing behavior, including redirected background jobs continuing to run. No
Python dependency or public configuration changes are required. This POSIX
mechanism does not implement Windows Job Object cleanup.

## Data Plane

`SandboxBackend` exposes:

```python
await sandbox.exec(argv, timeout=..., workdir=..., env=...)
await sandbox.exec_shell(script, timeout=..., workdir=..., env=...)
await sandbox.read_file(path)
await sandbox.write_file(path, content)
await sandbox.upload(local_path, remote_path)
await sandbox.download(remote_path, local_path)
await sandbox.expose_port(port)
```

The base class provides portable command, file, and directory-transfer implementations. Providers may override file methods when they have a native data plane. For example, Local uses the host filesystem directly, Docker uses `docker cp` for file upload/download and stdin for `write_file`, and Modal uses its filesystem API for absolute paths.

Docker `write_file` sends raw bytes through `docker exec -i`, avoiding host command-argument size limits. The task image needs `bash`, `mkdir`, `dirname`, and `cat`. Writes overwrite in place (including through symlinks), preserve existing file permissions, and are not atomic. If a write is cancelled, its Docker client is killed and reaped; the task owner must still call `stop()` to guarantee container-side cleanup. A cancelled or failed write may leave a partial file.

To run the focused real-Docker regressions on Linux with 4 KiB pages:

```bash
docker pull ubuntu:24.04
UNI_AGENT_DOCKER_WRITE_IMAGE=ubuntu:24.04 PYTHONPATH=. python -m pytest -q \
  tests/uni_agent/sandbox/test_docker_write_integration.py
```

These checks require the normal test dependencies, including `pytest`, `pydantic`, and `jsonschema`; they run containers with networking disabled and remove them on teardown.

## Error Policy

All providers share the public `Sandbox.exec()` error policy:

- A timeout becomes `ExecResult(exit_code=-1)`.
- A normal command/provider error while the sandbox is alive becomes `exit_code=127`.
- An infrastructure error after the sandbox has died is re-raised.
- A provider's `_is_fatal_exec_error()` hook can preserve infrastructure errors even while the runtime is alive. Agent DX uses this for unknown command outcomes, lost results, and truncated output.

This policy prevents one bad agent command from crashing an otherwise healthy episode while still surfacing backend failures.

!!! warning "Do not override `exec()`"
    Custom providers implement `_exec()`. The public `exec()` wrapper owns the cross-provider error policy and is enforced by tests.

## Gateway Reverse Tunnel

Some sandbox providers support a Gateway reverse tunnel and declare this with `supports_reverse_tunnel = True`. With `sandbox_kwargs.proxy_port`, the task runner supplies the Gateway Session's upstream and rewrites the model URL to the in-sandbox HTTP proxy, preserving the Session path. Providers without this capability reject the configuration. A provider class can be inspected without installing its SDK or creating a remote environment.

Each supporting provider owns its upstream format through the `Sandbox.tunnel_upstream(base_url)` classmethod. The default requires an explicit `host:port`; a provider can override it to preserve its required URL scheme, supply default ports, or handle IPv6 addresses. The task runner delegates this formatting to the selected provider.

## GKE Agent Sandbox (`gke_agent_sandbox`)

`gke_agent_sandbox` runs each sandbox as a pod on Google Kubernetes Engine, or on any Kubernetes cluster with the [`kubernetes-sigs/agent-sandbox`](https://github.com/kubernetes-sigs/agent-sandbox) controller and CRDs installed. Commands run through the Kubernetes `pods/exec` API, so the image needs `sh` and `timeout`.

```yaml
sandbox:
  provider: gke_agent_sandbox
  image: python:3.12
  runtime_timeout: 7200
  sandbox_kwargs:
    namespace: default
    node_selector:
      cloud.google.com/gke-nodepool: sandbox-cpu-pool
```

This provider needs Python 3.11 or 3.12, because both client packages below require Python 3.11 or newer.

Install the client dependencies (since `agent-sandbox-rl` is not on PyPI yet, install both client packages from `kubernetes-sigs/agent-sandbox`):

```bash
pip install -e '.[gke]'  # from a uni-agent checkout
pip install 'git+https://github.com/kubernetes-sigs/agent-sandbox.git@9afee7039342f18fa9ad402929cabf8b66eebaa7#subdirectory=clients/python/agentic-sandbox-client'
pip install 'git+https://github.com/kubernetes-sigs/agent-sandbox.git@9afee7039342f18fa9ad402929cabf8b66eebaa7#subdirectory=examples/agent-sandbox-rl'
```

The process needs Kubernetes credentials (in-cluster service account or kubeconfig) that may create `SandboxTemplate`, `SandboxWarmPool` and `SandboxClaim` objects and use `pods/exec` in the namespace.

Options under `sandbox_kwargs`:

| Option | Default | Meaning |
| --- | --- | --- |
| `namespace` | `SANDBOX_NAMESPACE`, then the process's own namespace, then `default` | Namespace the sandbox pods run in. |
| `run_id` | `SANDBOX_RUN_ID`, else a random ID per process | Sandboxes with the same run ID share warm pools across processes. |
| `node_selector` | `NODE_SELECTOR_KEY` / `NODE_SELECTOR_VAL` | Node labels the pods require. A matching `NoSchedule` toleration is added for each label, so a node pool tainted with its own label is usable. |
| `network_policy_management` | `Managed` | `Managed`: the controller creates a NetworkPolicy per image. `Unmanaged`: it creates none. |
| `network_policy` | deny all ingress and egress | The NetworkPolicy rules for `Managed` mode. |

The three environment fallbacks exist because those values change per run, which a Task Config file cannot express.

**Network isolation.** Sandboxes have no network access by default; only the pod's loopback and `pods/exec` work. To allow traffic, pass `network_policy` rules. `Unmanaged` mode is for clusters where one namespace-wide policy is preferable to one per image (large GKE Dataplane V2 clusters): the provider then refuses to start unless a NetworkPolicy in the namespace restricts egress for the sandbox pods (label `app=agent-sandbox-rl`).

**Lifetime.** A sandbox is stopped when `runtime_timeout` elapses, and the controller is asked to delete its claim at the same deadline in case the process has died.

**Shell.** The `stateful_shell` tool uses a built-in shell session that needs only `bash`, because an isolated sandbox cannot download tmux.

### Warm pools

A sandbox starts without any preparation: the first one for an image creates the pod on demand and waits for the image pull. To avoid that wait, keep sandboxes started ahead of time:

```python
from uni_agent.sandbox.gke import GKEAgentSandbox

# image -> number of ready sandboxes to keep; returns image -> ready
ready = GKEAgentSandbox.prewarm({"python:3.12": 16}, run_id="my-run", timeout=900)
...
GKEAgentSandbox.unwarm(["python:3.12"], run_id="my-run")
```

Both calls take the same `sandbox_kwargs` as the sandboxes that will use the pools, and both block. Sandboxes in other processes use the pools when they share the `run_id`.

### Cleanup

When a process exits it releases its sandboxes and deletes the pools it created. With a shared `run_id`, sandboxes and pools of the run's other processes are left behind, for example by a Ray worker that died. Once every sandbox of the run has stopped (for example when training ends), delete everything the run created from one process:

```python
counts = GKEAgentSandbox.cleanup_run(run_id="my-run")  # per-kind counts from the reaper
```

It deletes the run's claims, warm pools, Sandboxes and templates and force-deletes its pods, including pods left in Error or Terminating, and leaves other runs in the namespace alone. It requires a run ID (`run_id` or `SANDBOX_RUN_ID`). Force-deleting pods needs `deletecollection` on `pods`; when the ServiceAccount does not have it, that step is skipped with a warning and the counts report `skipped (no permission to delete pods)`. Deleting the claims and pools still removes their pods.

A run that is killed (its pods evicted when a reservation ends, preempted, or deleted) gets no chance to call it. For that case, name the run's head pod in `owner_pod` (or `SANDBOX_OWNER_POD`): it becomes the Kubernetes owner of the run's warm pools, templates and claims, so once that pod is gone the cluster deletes them and their sandbox pods. The pod must be in the sandbox namespace; the provider reads it back before using it and logs a warning and sets no owner when it cannot. Claims get the owner (and their shutdown time) in their create request; pools and templates get it with a patch. The ServiceAccount needs `get` on `pods` and `patch` on warm pools and templates.

To remove what a killed run left without an owner pod, use the reaper from `agent-sandbox-rl`, with `--in-cluster` when running inside the cluster:

```bash
python -m agent_sandbox_rl.reaper --namespace <namespace> --run-id <run_id>
```

## boxd (`boxd`)

`boxd` runs each sandbox on its own [boxd](https://boxd.sh?ref=uni-agent) machine: a microVM with a full Ubuntu system and a Docker daemon. With `image`, the task image runs as a container on the machine; commands run with `docker exec` and files move with `docker cp`. Without `image`, commands run on the machine itself as its default user, who has passwordless `sudo`.

```yaml
sandbox:
  provider: boxd
  image: python:3.12
  runtime_timeout: 3600
  sandbox_kwargs:
    region: nyc
    vcpu: 2
    memory: 8G
```

Install the client and set an API key (create one with `boxd auth keys create <name> --org <org>`):

```bash
pip install -e '.[boxd]'  # from a uni-agent checkout, or: pip install "boxd>=0.3.2"
export BOXD_API_KEY="<boxd-api-key>"
```

Options under `sandbox_kwargs`:

| Option | Default | Meaning |
| --- | --- | --- |
| `api_key` | `BOXD_API_KEY` | boxd API key. |
| `org` | the key's org | Org the machines are created in. |
| `region` | the account default | Region of the machines, `fra` or `nyc`. |
| `vcpu`, `memory` | the org default | Machine size, for example `2` and `"8G"`. |
| `from_snapshot` | none | Start each machine from a snapshot, for example one with the image already pulled. The machine keeps the snapshot's size, so leave out `vcpu` and `memory`. |
| `name_prefix` | `uni-agent` | Machine names are `<name_prefix>-<random>`. |
| `labels` | none | Extra labels on each machine; `app=uni-agent` is always set. |
| `auto_suspend_timeout` | `0` (off) | Seconds without network traffic before the machine goes to standby. Off by default, because a long command with no network traffic would otherwise put the machine to sleep. |
| `ready_timeout` | `180` | Seconds to wait for a new machine to become ready. |
| `pull_policy` | `missing` | `always`, `missing` or `never`, as in the Docker provider. |
| `pull_timeout` | `600` | Seconds allowed for each image pull. |
| `run_args` | none | Extra `docker run` arguments for the task container. |

**Images.** The provider pulls `image` with the machine's Docker daemon and starts it with `sleep` as the entrypoint, like the Docker provider. Task images need `sleep`, and `timeout` for commands run with a timeout. The daemon uses the containerd image store, so `image_mounts` work. `image_mounts` and `executable_paths` need an `image`.

**Isolation.** Each machine is created isolated: it does not join the org's private network and holds no boxd credentials. It has outbound internet access, so the demo's `pip install numpy` step works.

**Lifetime.** `stop()` deletes the machine. Each machine is also created with a delete-after timer of `runtime_timeout`, so boxd removes it even when a crashed process never calls `stop()`.

## Custom Backend

A minimal backend implements `start()`, `stop()`, and `_exec()`:

```python
from uni_agent.sandbox.base import ExecResult, Sandbox
from uni_agent.sandbox.registry import register_sandbox


@register_sandbox("my_backend")
class MySandbox(Sandbox):
    async def start(self) -> None:
        ...

    async def stop(self) -> None:
        ...

    async def _exec(
        self,
        argv: list[str],
        *,
        timeout: float | None = None,
        workdir: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        ...
```

If the backend needs custom configuration mapping, override `from_config()`:

```python
@classmethod
def from_config(cls, config: SandboxConfig):
    return cls(
        image=config.image,
        runtime_timeout=config.runtime_timeout,
        image_mounts=config.image_mounts,
        executable_paths=config.executable_paths,
        **config.sandbox_kwargs,
    )
```

Register the lazy module in `SANDBOX_MODULES`:

```python
SANDBOX_MODULES["my_backend"] = "my_package.sandbox"
```

The module is imported only when the provider is selected, so optional SDKs do not affect other backends.

## Implementation Rules

- Implement `_exec()`, not `exec()`.
- Make `start()` and `stop()` safe to call during partial failures.
- Override `is_alive()` for remote providers.
- Extend `_is_timeout_error()` when the provider SDK uses custom timeout exceptions.
- Preserve `stdout`, `stderr`, and exit codes in `ExecResult`.
- Prefer native file APIs when available; otherwise inherit the base transfer implementation.
- Add tests for lifecycle cleanup, timeout classification, dead-backend errors, environment forwarding, and binary file transfer.
