# Sandbox Demo

A minimal walkthrough of Uni-Agent's sandbox and tool stack. The demo creates a sandbox, binds a stateful shell and file editor to it, installs a dependency, writes and edits a Python script, and verifies that state persists across tool calls.

The Python driver always runs on the host. Commands and file operations are routed through the selected sandbox backend.

## Run Locally

The local provider requires no credentials, but runs commands directly on the host:

```bash
DEBUG_MODE=1 SANDBOX_PROVIDER=local python examples/quickstart/sandbox/demo.py
```

## Run with Docker

Docker provides a local isolated environment. Its daemon must be running; the image is pulled automatically when it is not already available locally:

```bash
DEBUG_MODE=1 SANDBOX_PROVIDER=docker IMAGE=python:3.12 python examples/quickstart/sandbox/demo.py
```

## Run with Modal

Install and authenticate Modal first:

```bash
pip install modal
modal token set
DEBUG_MODE=1 python examples/quickstart/sandbox/demo.py
```

The default image is `python:3.12`. Override it with:

```bash
DEBUG_MODE=1 IMAGE=python:3.11 python examples/quickstart/sandbox/demo.py
```

## Run with E2B

Install E2B and provide an API key. The provider builds the image-backed
template on first use when it is missing:

```bash
pip install "e2b>=2.26,<3"
export E2B_API_KEY="<e2b-api-key>"
DEBUG_MODE=1 SANDBOX_PROVIDER=e2b IMAGE=python:3.12 python examples/quickstart/sandbox/demo.py
```

## Run with boxd

Install the boxd SDK and provide an API key. Each run creates one isolated
machine, runs the image in it with Docker, and deletes the machine at the end:

```bash
pip install "boxd>=0.3.2"
export BOXD_API_KEY="<boxd-api-key>"
DEBUG_MODE=1 SANDBOX_PROVIDER=boxd IMAGE=python:3.12 python examples/quickstart/sandbox/demo.py
```

## Run with OpenSandbox

Install the SDK and point it at an OpenSandbox service:

```bash
pip install "opensandbox>=1.2"
export OPEN_SANDBOX_DOMAIN="https://<management-endpoint>"
export OPEN_SANDBOX_API_KEY="<api-key>"
DEBUG_MODE=1 SANDBOX_PROVIDER=opensandbox IMAGE=python:3.12 python examples/quickstart/sandbox/demo.py
```

The demo runs sandbox traffic over the SDK default `http` data plane. The
URL scheme above covers the management API only; to encrypt command and
filesystem traffic too, set `sandbox_kwargs.connection_config` with
`protocol="https"` in your own `SandboxConfig` (see the [Launch a Sandbox](../../../docs/source/quickstart/launch-sandbox.md) guide).

See the [Launch a Sandbox](../../../docs/source/quickstart/launch-sandbox.md) guide for a step-by-step explanation.
