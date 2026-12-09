"""Bounded-window MLX Metal residency keep-alive.

On macOS 15+ Apple Silicon, an idle Metal command queue drops GPU clocks and
residency sets after ~1.5-3.0 seconds of inactivity, adding ~700-1,100 ms to
the next short conversational turn (observed across live voice turns whenever
a human speaks for a few seconds between LLM calls). ``llama.cpp`` avoids this
with ``GGML_METAL_RESIDENCY_KEEP_ALIVE_S``; MLX has no equivalent built in.

This helper maintains a single process-lifetime daemon thread (threads that
run MLX work must never exit while the process lives -- see
``streaming_utils._PinnedExecutorPool``) that submits a tiny ``16x16`` float16
add on ``generation_stream`` every ``interval_s`` (default ``0.4`` s) for up to
``keep_alive_s`` seconds (default ``120`` s, override via
``HEYLOOK_MLX_METAL_KEEP_ALIVE_S``, ``0`` disables) after the most recent MLX
load or generation completes.

Invariants:
- Never contends with real work: acquires ``GenerationGate.try_acquire()``
  non-blockingly and skips the tick whenever a generation is running or queued.
- Zero idle wakeups once the post-activity window expires or the last MLX
  model unloads (waits indefinitely on its ``Condition``).
- Never holds references to model weights or caches, and ``unregister_model``
  waits for any in-flight sub-millisecond pulse before model teardown.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Mapping, Optional

MLX_METAL_KEEP_ALIVE_ENV = "HEYLOOK_MLX_METAL_KEEP_ALIVE_S"
DEFAULT_MLX_METAL_KEEP_ALIVE_S = 120
DEFAULT_MLX_METAL_PULSE_INTERVAL_S = 0.4


def _default_metal_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def _make_default_pulse() -> Callable[[], None]:
    state: dict[str, Any] = {"buf": None, "stream": None}

    def _pulse() -> None:
        import mlx.core as mx

        stream = state["stream"]
        if stream is None:
            try:
                from mlx_vlm.generate.common import generation_stream

                stream = generation_stream
            except Exception:
                stream = mx.default_stream(mx.gpu)
            state["stream"] = stream
        with mx.stream(stream):
            buf = state["buf"]
            if buf is None:
                buf = mx.zeros((16, 16), dtype=mx.float16)
                state["buf"] = buf
            mx.eval(buf + 1.0)

    return _pulse


class MetalKeepAlive:
    """Process-scoped Metal residency heartbeat for active MLX conversations."""

    def __init__(
        self,
        *,
        interval_s: float = DEFAULT_MLX_METAL_PULSE_INTERVAL_S,
        pulse_fn: Optional[Callable[[], None]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
        metal_available_fn: Optional[Callable[[], bool]] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._interval_s = max(0.05, float(interval_s))
        self._pulse_fn = pulse_fn if pulse_fn is not None else _make_default_pulse()
        self._clock = clock_fn if clock_fn is not None else time.monotonic
        self._metal_available_fn = (
            metal_available_fn
            if metal_available_fn is not None
            else _default_metal_available
        )
        self._environ = environ

        self._cv = threading.Condition()
        self._active_models = 0
        self._deadline = 0.0
        self._gate: Any = None
        self._pulsing = False
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        self.pulses = 0
        self.skipped_busy = 0

    @classmethod
    def choice(
        cls, environ: Optional[Mapping[str, str]] = None
    ) -> tuple[str, str, bool]:
        """Return ``(value_str, reason, is_override)`` for the engine contract."""
        env = os.environ if environ is None else environ
        raw = env.get(MLX_METAL_KEEP_ALIVE_ENV)
        if raw is not None:
            cleaned = str(raw).strip()
            try:
                secs = int(cleaned)
            except ValueError:
                return (
                    str(DEFAULT_MLX_METAL_KEEP_ALIVE_S),
                    f"invalid {MLX_METAL_KEEP_ALIVE_ENV}={raw!r}; using default "
                    f"{DEFAULT_MLX_METAL_KEEP_ALIVE_S}s post-activity window",
                    False,
                )
            if secs <= 0:
                return (
                    "0",
                    f"{MLX_METAL_KEEP_ALIVE_ENV}={cleaned!r} disables the MLX Metal "
                    "residency keep-alive heartbeat",
                    True,
                )
            return (
                str(secs),
                f"{MLX_METAL_KEEP_ALIVE_ENV}={cleaned!r} keeps MLX Metal clocks "
                f"and residency warm for {secs}s after each request",
                True,
            )
        return (
            str(DEFAULT_MLX_METAL_KEEP_ALIVE_S),
            f"keeps MLX Metal clocks and residency warm for "
            f"{DEFAULT_MLX_METAL_KEEP_ALIVE_S}s after each request; idle beyond "
            "that pauses with zero wakeups",
            False,
        )

    def keep_alive_seconds(self) -> int:
        val, _, _ = self.choice(self._environ)
        return max(0, int(val))

    def register_model(self) -> None:
        with self._cv:
            self._active_models += 1

    def unregister_model(self, *, wait: bool = True) -> None:
        with self._cv:
            self._active_models = max(0, self._active_models - 1)
            if self._active_models == 0:
                self._deadline = 0.0
            self._cv.notify_all()
            if wait:
                while self._pulsing:
                    self._cv.wait(timeout=1.0)

    def touch(self, gate: Any) -> bool:
        """Extend the keep-alive window after an MLX load or generation."""
        secs = self.keep_alive_seconds()
        if secs <= 0:
            return False
        if not self._metal_available_fn():
            return False
        with self._cv:
            if self._active_models <= 0 or self._stop:
                return False
            self._gate = gate
            self._deadline = self._clock() + float(secs)
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run,
                    name="mlx-metal-keepalive",
                    daemon=True,
                )
                self._thread.start()
            self._cv.notify_all()
            return True

    def stop_for_tests(self) -> None:
        """Stop a test-owned instance (never called on the process singleton)."""
        with self._cv:
            self._stop = True
            self._deadline = 0.0
            self._cv.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and (
                    self._active_models <= 0 or self._clock() >= self._deadline
                ):
                    self._cv.wait()
                if self._stop:
                    return
                remaining = self._deadline - self._clock()
                wait_s = min(self._interval_s, remaining)
                if wait_s > 0:
                    self._cv.wait(timeout=wait_s)
                if self._stop:
                    return
                if self._active_models <= 0 or self._clock() >= self._deadline:
                    continue
                gate = self._gate
                if gate is None:
                    continue
                if not gate.try_acquire():
                    self.skipped_busy += 1
                    continue
                self._pulsing = True

            try:
                self._pulse_fn()
                with self._cv:
                    self.pulses += 1
            except Exception as exc:  # noqa: BLE001
                logging.debug("MLX Metal keep-alive pulse skipped: %s", exc)
            finally:
                try:
                    gate.release()
                finally:
                    with self._cv:
                        self._pulsing = False
                        self._cv.notify_all()


_PROCESS_KEEP_ALIVE: Optional[MetalKeepAlive] = None
_PROCESS_KEEP_ALIVE_LOCK = threading.Lock()


def get_process_metal_keep_alive() -> MetalKeepAlive:
    global _PROCESS_KEEP_ALIVE
    with _PROCESS_KEEP_ALIVE_LOCK:
        if _PROCESS_KEEP_ALIVE is None:
            _PROCESS_KEEP_ALIVE = MetalKeepAlive()
        return _PROCESS_KEEP_ALIVE
