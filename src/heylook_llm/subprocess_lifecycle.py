# src/heylook_llm/subprocess_lifecycle.py
"""Small composable subprocess & cooperative socket-abort helpers.

Shared by ``LlamaServerProvider``, ``AudioRouter``, and ``CoreAIRouter`` so
process-group termination, zombie reaping on ``ProcessLookupError``, safe
cross-thread socket shutdown, and non-blocking event-loop callback dispatch
live in one place without forcing unrelated topologies into a mega superclass.
"""
from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def terminate_process_group(
    proc: Optional[subprocess.Popen],
    *,
    label: str,
    sigterm_timeout: float = 10.0,
    sigkill_timeout: float = 5.0,
    close_stdin: bool = False,
) -> None:
    """Signal a child process group with SIGTERM -> SIGKILL and always reap it."""
    if proc is None:
        return
    if close_stdin:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
    try:
        if proc.poll() is None:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            try:
                proc.wait(timeout=sigterm_timeout)
            except subprocess.TimeoutExpired:
                logger.warning("%s ignored SIGTERM; sending SIGKILL", label)
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=sigkill_timeout)
                except (subprocess.TimeoutExpired, OSError):
                    pass
            except BaseException:
                try:
                    if proc.poll() is None:
                        os.killpg(pgid, signal.SIGKILL)
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except (subprocess.TimeoutExpired, OSError):
                    pass
                raise
    except ProcessLookupError:
        # Process already exited before killpg -- still reap so it cannot stay a zombie.
        try:
            proc.wait(timeout=1.0)
        except (subprocess.TimeoutExpired, OSError):
            pass
    except Exception:
        logger.error("Error stopping %s", label, exc_info=True)


def close_socket_safely(target: Any) -> None:
    """Shut down and close a raw socket or ``HTTPConnection.sock`` without mutating ``conn.sock = None``.

    Closing the underlying OS socket unblocks a blocked ``connect``/``read``/``getresponse``
    immediately with ``OSError`` / ``HTTPException`` rather than racing ``conn.close()``
    and triggering ``AttributeError: 'NoneType' object has no attribute 'makefile'``.
    """
    sock = getattr(target, "sock", target)
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def fire_and_forget_daemon(fn: Callable[[], Any], *, name: str) -> None:
    """Run a short synchronous callback on a daemon thread so the event loop never blocks."""
    def _run() -> None:
        try:
            fn()
        except Exception:
            logger.debug("Background callback '%s' failed", name, exc_info=True)

    t = threading.Thread(target=_run, name=name, daemon=True)
    t.start()
