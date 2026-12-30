"""Root-logger handlers: one dispatch handler that routes each record to its run's
file by log ID, plus a filtered stdout handler that stays readable next to a
progress bar."""

from __future__ import annotations

import atexit
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import TextIO

from .context import (
    _DATE_FORMAT,
    _FLUSH_EACH_LINE,
    _LOG_FORMAT,
    _NAME_WIDTH,
    _debug_enabled,
    _resolve_level,
    _resolve_log_id,
)
from .redaction import _redact_sensitive_text


class _AlignedFormatter(logging.Formatter):
    """Compact the logger name into a fixed-width ``shortname`` so the ``|`` columns line
    up: drop the ``uni_agent.`` prefix, and if still too long keep the (informative) tail
    behind an ellipsis."""

    def format(self, record: logging.LogRecord) -> str:
        name = record.name
        if name.startswith("uni_agent."):
            name = name[len("uni_agent.") :]
        if len(name) > _NAME_WIDTH:
            name = "…" + name[-(_NAME_WIDTH - 1) :]
        record.shortname = name
        return _redact_sensitive_text(super().format(record))


_formatter = _AlignedFormatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)


_FLUSH_INTERVAL = 5.0  # seconds between writer flushes; higher = fewer HDFS round-trips, staler on-disk logs
_QUEUE_MAX = 100_000  # slow sink backs up into dropped records rather than unbounded memory
# Buffered file objects a fork child inherited; never closed or flushed (see _reinit_after_fork).
_FORK_INHERITED_FILES: list[TextIO] = []
_STOP = object()


class _LogFileDispatch(logging.Handler):
    """Single mount-point handler: resolve each record's log ID and format it on the
    *calling* thread (cheap, and required while the ContextVar is visible), then
    enqueue all file I/O to a background writer thread. This keeps slow sinks (e.g. an HDFS
    FUSE mount, where every write is a network round-trip) off the asyncio event loop; the
    writer flushes on a fixed cadence (``_FLUSH_INTERVAL``s)."""

    def __init__(self) -> None:
        # No floor of its own: whether a record lands in the file is decided by its
        # logger's level (the mount point for uni_agent.*, root for anything else), so a
        # DEBUG-configured run really does get DEBUG lines instead of INFO-only files.
        super().__init__(level=logging.NOTSET)
        self.setFormatter(_formatter)
        self._log_ids: set[str] = set()
        self._lock = threading.Lock()
        self._root_windows = 0  # active file-logging runs borrowing root
        self._saved_root_level: int | None = None  # root's level before the first borrow
        self._applied_root_level: int | None = None  # level we set on root while borrowing
        self._dropped = 0
        self._dropped_reported = 0
        self._start()
        atexit.register(self._shutdown)

    def _start(self) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=_QUEUE_MAX)
        self._files: dict[str, TextIO] = {}  # writer-thread-owned
        self._dirty: set[TextIO] = set()
        self._thread = threading.Thread(target=self._run, name="uni-agent-log-writer", daemon=True)
        self._thread.start()

    def _reinit_after_fork(self) -> None:
        # The child inherited copies of the parent's buffered file objects. Closing them
        # normally would flush the copied buffers and duplicate pre-fork log lines, so
        # close only the raw descriptors. Never call close() on the wrappers: if the writer
        # thread held a wrapper's buffer lock at fork time (mid-write or mid-flush), the
        # child inherits that lock in the held state and close() waits on it forever.
        # Event loops that fork to spawn subprocesses (uvloop, the default for Ray async
        # actors) run this hook before exec. Keep a reference so garbage collection never
        # flushes a wrapper into a descriptor number the child has reused.
        for file_obj in list(self._files.values()):
            try:
                os.close(file_obj.fileno())
            except (OSError, ValueError):
                pass
            _FORK_INHERITED_FILES.append(file_obj)

        # The child lost the writer thread; start with independent routing state.
        self._log_ids = set()
        self._root_windows = 0
        self._release_root()  # the parent's runs are gone; root goes back to the host
        self._lock = threading.Lock()
        self._dropped = 0
        self._dropped_reported = 0
        self._start()

    # ----- caller thread: enqueue only, never blocks on I/O -----
    def register(self, log_id: str, path: Path) -> None:
        with self._lock:
            self._log_ids.add(log_id)
            self._root_windows += 1
            self._borrow_root()
        self._submit(("open", log_id, str(path)))

    def unregister(self, log_id: str) -> None:
        with self._lock:
            self._log_ids.discard(log_id)
            self._root_windows = max(0, self._root_windows - 1)  # an unpaired exit must not go negative
            if not self._root_windows:
                self._release_root()
        self._submit(("close", log_id, None))

    def _borrow_root(self) -> None:
        """Borrow the host's root logger for as long as a file-logging run is active: the
        router is attached there, so records from outside ``uni_agent.*`` land in the run's
        file too, and root's level becomes this run's resolved level, so their INFO/DEBUG
        records are not stopped by root's WARNING default. Records still need a LogContext
        to be routed anywhere, so nothing is written outside a run. Callers hold
        ``self._lock``."""
        root = logging.getLogger()
        if _dispatch not in root.handlers:
            root.addHandler(_dispatch)
        if self._saved_root_level is None:
            self._saved_root_level = root.level
        # Only ever loosen: a host already running root at DEBUG/INFO keeps its own
        # verbosity, the run just makes sure root is at least as open as its level.
        self._applied_root_level = min(root.level, self._mount_level())
        root.setLevel(self._applied_root_level)

    def _release_root(self) -> None:
        """Hand root back: drop the router and undo the level we set — but only if root
        still carries that level, so a host that reconfigured root mid-run keeps its own
        value. Callers hold ``self._lock`` (the fork path runs single-threaded)."""
        root = logging.getLogger()
        if _dispatch in root.handlers:
            root.removeHandler(_dispatch)
        if self._saved_root_level is not None and root.level == self._applied_root_level:
            root.setLevel(self._saved_root_level)
        self._saved_root_level = None
        self._applied_root_level = None

    def _mount_level(self) -> int:
        """The level a run's records are configured for: the mount point's, falling back
        to the resolved ``UNI_AGENT_LOG_LEVEL``/INFO when a host configured the mount
        without a level."""
        mount_level = _mount().level
        return _resolve_level() if mount_level == logging.NOTSET else mount_level

    def emit(self, record: logging.LogRecord) -> None:
        # The router is mounted on both the mount point and (during runs) root; a record
        # nudged down both paths must still be written once.
        if getattr(record, "_uni_agent_dispatched", False):
            return
        record._uni_agent_dispatched = True
        log_id = _resolve_log_id(record)
        if log_id is None:
            return
        with self._lock:
            registered = log_id in self._log_ids
        if not registered:
            return
        try:
            line = self.format(record) + "\n"
        except Exception:  # a bad format arg must never break the calling coroutine
            return
        self._submit(("write", log_id, line))

    def _submit(self, item: tuple) -> None:
        """Hand an op to the writer without blocking; drop (and count) if the queue is full."""
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._dropped += 1

    # ----- writer thread: owns every open/write/flush/close -----
    def _run(self) -> None:
        last_flush = time.monotonic()
        while True:
            timeout = max(0.0, _FLUSH_INTERVAL - (time.monotonic() - last_flush))
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                self._flush()
                last_flush = time.monotonic()
                continue
            if item is _STOP:
                self._drain()
                self._close_all()
                return
            self._apply(item)
            if time.monotonic() - last_flush >= _FLUSH_INTERVAL:
                self._flush()
                last_flush = time.monotonic()

    def _apply(self, item: tuple) -> None:
        op, log_id, arg = item
        if op == "write":
            file_obj = self._files.get(log_id)
            if file_obj is not None:
                try:
                    file_obj.write(arg)
                    if _FLUSH_EACH_LINE:
                        file_obj.flush()
                    else:
                        self._dirty.add(file_obj)
                except (ValueError, OSError):
                    pass
        elif op == "open":
            try:
                path = Path(arg)
                path.parent.mkdir(parents=True, exist_ok=True)
                previous = self._files.pop(log_id, None)
                if previous is not None:  # replaced an active log ID; close the old file
                    self._dirty.discard(previous)
                    try:
                        previous.close()
                    except OSError:
                        pass
                self._files[log_id] = open(path, "a", encoding="utf-8")
            except OSError:
                pass
        elif op == "close":
            file_obj = self._files.pop(log_id, None)
            if file_obj is not None:
                self._dirty.discard(file_obj)
                try:
                    file_obj.flush()
                    file_obj.close()
                except OSError:
                    pass

    def _flush(self) -> None:
        for file_obj in list(self._dirty):
            try:
                file_obj.flush()
            except OSError:
                pass
        self._dirty.clear()
        with self._lock:
            dropped = self._dropped
        if dropped != self._dropped_reported:  # surface drops (not via logging -> no recursion)
            print(
                f"[uni-agent logging] dropped {dropped} log records (writer/sink can't keep up)",
                file=sys.stderr,
                flush=True,
            )
            self._dropped_reported = dropped

    def _drain(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if item is not _STOP:
                self._apply(item)

    def _close_all(self) -> None:
        self._flush()
        for file_obj in list(self._files.values()):
            try:
                file_obj.close()
            except OSError:
                pass
        self._files.clear()
        self._dirty.clear()

    def _shutdown(self) -> None:
        """Best-effort drain+flush on normal process exit (daemon thread is killed abruptly otherwise)."""
        try:
            self._queue.put_nowait(_STOP)
        except queue.Full:
            pass
        self._thread.join(timeout=5.0)


_dispatch = _LogFileDispatch()

# A forked child (some Ray/multiprocessing start methods) loses the writer thread; restart it.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_dispatch._reinit_after_fork)


def _add_file_handler(file_path: Path | str, log_id: str) -> None:
    _dispatch.register(log_id, Path(file_path))


def _cleanup_handler(log_id: str) -> None:
    _dispatch.unregister(log_id)


class _ConsoleFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Records outside a LogContext always show; scoped records are WARNING+ only
        # (readable next to a progress bar), unless DEBUG_MODE also surfaces their INFO.
        if _resolve_log_id(record) is None:
            return True
        return _debug_enabled() or record.levelno >= logging.WARNING


_console_handler: logging.Handler | None = None

# Namespace mount point: all uni_agent.* loggers bubble here, and propagate=False
# keeps every record inside our namespace instead of reaching the host's root logger.
_MOUNT_NAME = "uni_agent"


def _mount() -> logging.Logger:
    return logging.getLogger(_MOUNT_NAME)


def _install_console_sink(level: int = logging.INFO) -> None:
    """Install the filtered console handler on the ``uni_agent`` mount point once
    per process."""
    global _console_handler
    mount = _mount()
    if _console_handler is not None and _console_handler in mount.handlers:
        _console_handler.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(_formatter)
    handler.addFilter(_ConsoleFilter())
    mount.addHandler(handler)
    _console_handler = handler
