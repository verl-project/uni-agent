"""Prepare the per-sandbox runtime GitChameleon needs when the provider has no host mounts.

GitChameleon's reward runs the hidden pytest suite inside a *version-locked* venv
(``.dataset_venvs/gcham_venv_<key>``). Two facts make that hard on a remote
sandbox provider:

1. the venv's interpreter is a *copied* pyenv build (``--copies``, see
   ``create_venvs.py``) that still needs its pyenv prefix (``/root/.pyenv/versions/<pyver>``)
   for ``libpython*.so`` and the stdlib -- the venv alone dies with
   ``error while loading shared libraries: libpython3.7m.so.1.0``;
2. this host's ``/mnt/sdc1/...`` is **not** visible from the ADX workers: they are
   gVisor (runsc) containers on a different cluster, so a ``host_path`` mount fails
   at create time with
   ``runsc create ... cannot read client sync file: waiting for sandbox to start``.

So instead of mounting, the task *uploads* the two trees the current sample needs,
straight from the host that runs the rollout:

    <data_root>/.dataset_venvs/gcham_venv_<key>  ->  <sandbox_venv_root>/gcham_venv_<key>
    <pyenv_versions_root>/<pyenv dir>            ->  <sandbox_pyenv_root>/<pyenv dir>

Measured on the ADX cluster (2026-11-24): 172 MB venv in ~3 s, 2 GB venv in
~20 s (~55 MB/s), pyenv runtime (~200 MB) in ~3 s -- once per sandbox, and the
venv is skipped when the image already ships it (e.g. ``provider: docker`` with
the ``gitchameleon/gcham_venv_<key>`` image, where the marker is present).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from uni_agent.sandbox import Sandbox

    from .task import GitChameleonTaskConfig

logger = logging.getLogger(__name__)

#: Max attempts for a single venv/pyenv/compat-lib upload (transient 5xx retried).
_UPLOAD_MAX_ATTEMPTS = 3


async def _exists(sandbox: Sandbox, path: str) -> bool:
    """Best-effort remote existence check (missing path / exec failure -> False)."""
    try:
        result = await sandbox.exec(["test", "-e", path], timeout=60)
    except Exception:  # noqa: BLE001 - a probe must never break the episode
        return False
    return result.exit_code == 0


def _is_transient_upload_error(exc: BaseException) -> bool:
    """True for infra hiccups worth retrying (ADX data-plane 5xx / proxy / timeout)."""
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "http 502",
        "http 503",
        "http 504",
        "502",
        "503",
        "504",
        "connection error",
        "connection reset",
        "connection refused",
        "timed out",
        "timeout",
        "proxyerror",
        "gateway time-out",
        "bad gateway",
    )
    return any(m in text for m in markers)


async def _upload(sandbox: Sandbox, local_path: str, remote_path: str, label: str) -> float:
    """Upload a file/dir, returning the elapsed seconds.

    Retries transient ADX data-plane failures (observed live: HTTP 502 on the
    venv upload, hitting every concurrent session at the same moment and killing
    the training step with "All rollouts failed"). A failed upload is retried
    with backoff; only persistent errors propagate.
    """
    last_exc: Exception | None = None
    delay = 5.0
    for attempt in range(1, _UPLOAD_MAX_ATTEMPTS + 1):
        t0 = time.time()
        try:
            logger.info(
                "gitchameleon bootstrap: uploading %s %s -> %s (attempt %d/%d)",
                label,
                local_path,
                remote_path,
                attempt,
                _UPLOAD_MAX_ATTEMPTS,
            )
            await sandbox.upload(local_path, remote_path)
            elapsed = time.time() - t0
            logger.info("gitchameleon bootstrap: %s ready in %.1fs", label, elapsed)
            return elapsed
        except Exception as exc:  # noqa: BLE001 - classified below
            last_exc = exc
            if attempt >= _UPLOAD_MAX_ATTEMPTS or not _is_transient_upload_error(exc):
                raise
            logger.warning(
                "gitchameleon bootstrap: %s upload attempt %d/%d failed (%s); retrying in %.0fs",
                label,
                attempt,
                _UPLOAD_MAX_ATTEMPTS,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise RuntimeError(f"upload of {local_path} failed: {last_exc}")  # pragma: no cover


async def ensure_runtime(
    sandbox: Sandbox,
    metadata: dict[str, Any],
    cfg: GitChameleonTaskConfig,
) -> dict[str, float]:
    """Make the sample's venv (and its pyenv runtime) present at the paths reward uses.

    Idempotent and non-fatal: if the local source is missing the episode still runs
    (the reward then reports "hidden test unavailable"/import errors instead of the
    whole rollout crashing), so a broken mount never blocks the batch.
    """
    timings: dict[str, float] = {}
    if not cfg.bootstrap_sandbox_runtime:
        return timings

    venv_key = str(metadata.get("venv_key") or "")
    python_version = str(metadata.get("python_version") or "")
    if not venv_key:
        logger.warning("gitchameleon bootstrap: sample has no venv_key; skipping")
        return timings

    await sandbox.exec_shell(f"mkdir -p {cfg.sandbox_venv_root} /app", timeout=120)

    # 1) the version-locked venv
    venv_name = f"gcham_venv_{venv_key}"
    remote_venv = f"{cfg.sandbox_venv_root}/{venv_name}"
    if await _exists(sandbox, f"{remote_venv}/bin/python"):
        logger.info("gitchameleon bootstrap: %s already present", remote_venv)
    elif not cfg.data_root:
        logger.warning("gitchameleon bootstrap: data_root is unset; %s will be missing", remote_venv)
    else:
        local_venv = os.path.join(cfg.data_root, ".dataset_venvs", venv_name)
        if not os.path.isdir(local_venv):
            logger.warning("gitchameleon bootstrap: local venv missing: %s", local_venv)
        else:
            timings["venv_seconds"] = await _upload(sandbox, local_venv, remote_venv, "venv")

    # 2) the pyenv prefix the venv interpreter links against
    pyenv_dir = cfg.pyenv_version_dirs.get(python_version)
    if not pyenv_dir:
        logger.warning(
            "gitchameleon bootstrap: no pyenv dir mapped for python %r (have %s)",
            python_version,
            sorted(cfg.pyenv_version_dirs),
        )
        return timings

    remote_pyenv = f"{cfg.sandbox_pyenv_root}/{pyenv_dir}"
    marker = f"{remote_pyenv}/lib/python{python_version}"
    if await _exists(sandbox, marker):
        logger.info("gitchameleon bootstrap: %s already present", remote_pyenv)
    elif not cfg.pyenv_versions_root:
        logger.warning("gitchameleon bootstrap: pyenv_versions_root is unset; %s will be missing", remote_pyenv)
    else:
        local_pyenv = os.path.join(cfg.pyenv_versions_root, pyenv_dir)
        if not os.path.isdir(local_pyenv):
            logger.warning("gitchameleon bootstrap: local pyenv runtime missing: %s", local_pyenv)
        else:
            await sandbox.exec_shell(f"mkdir -p {cfg.sandbox_pyenv_root}", timeout=120)
            timings["pyenv_seconds"] = await _upload(sandbox, local_pyenv, remote_pyenv, "pyenv runtime")

    # 3) Ubuntu-20.04 compat libs the pyenv interpreters need on a newer base
    #    image (swe-rebench / swe-bench-verified bases are Ubuntu 22.04, which
    #    ships libffi.so.8 and libssl.so.3; the venvs were built against
    #    libffi.so.7 / libssl.so.1.1 / libcrypto.so.1.1). ~3.5 MB, cheap.
    if cfg.compat_libs_local_dir:
        remote_compat = cfg.sandbox_compat_libs_root
        if await _exists(sandbox, f"{remote_compat}/libssl.so.1.1"):
            logger.info("gitchameleon bootstrap: compat libs already present at %s", remote_compat)
        elif not os.path.isdir(cfg.compat_libs_local_dir):
            logger.warning("gitchameleon bootstrap: local compat libs missing: %s", cfg.compat_libs_local_dir)
        else:
            await sandbox.exec_shell(f"mkdir -p {remote_compat}", timeout=120)
            timings["compat_libs_seconds"] = await _upload(
                sandbox, cfg.compat_libs_local_dir, remote_compat, "compat libs"
            )

    return timings
