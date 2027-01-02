"""The after-fork hook must not wait on log file locks copied from the parent."""

from __future__ import annotations

import os
import select
import signal
import threading
import time
import warnings
from contextlib import suppress

import pytest

from uni_agent.logging.handlers import _dispatch


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_fork_while_log_file_lock_is_held_does_not_hang_child():
    # A thread blocked inside write() holds the file's buffer lock. A fork at that moment copies
    # the lock in the held state; the child's after-fork hook must not close or flush that file.
    read_fd, write_fd = os.pipe()
    file_obj = open(write_fd, "w", encoding="utf-8")

    def fill_pipe():
        # Closing the read end during cleanup unblocks this write.
        with suppress(BrokenPipeError):
            file_obj.write("x" * (1 << 22))
            file_obj.flush()

    holder = threading.Thread(target=fill_pipe, daemon=True)
    log_id = "test-fork-held-lock"
    _dispatch._files[log_id] = file_obj
    try:
        holder.start()
        assert select.select([read_fd], [], [], 5)[0], "holder thread never started writing"
        assert holder.is_alive(), "write did not block on the pipe"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # multi-threaded fork (Python 3.12+)
            pid = os.fork()
        if pid == 0:
            os._exit(0)  # reached only if _reinit_after_fork returned
        deadline = time.monotonic() + 10
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            if time.monotonic() > deadline:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                pytest.fail("forked child hung in the after-fork hook on an inherited log file lock")
            time.sleep(0.05)
        assert os.waitstatus_to_exitcode(status) == 0
    finally:
        _dispatch._files.pop(log_id, None)
        os.close(read_fd)
        holder.join(timeout=5)
        assert not holder.is_alive(), "writer did not exit after the pipe was closed"
        with suppress(BrokenPipeError):
            file_obj.close()
