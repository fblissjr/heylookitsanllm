# src/heylook_llm/providers/common/generation_gate.py
"""FIFO admission gate for model generation.

A single GPU with one loaded model (max_loaded_models=1) and a shared KV cache
means only one generation can run at a time. This gate serializes generations
**in arrival order** -- there is no preemption. Concurrent requests (the
batch-labeler client, multiple frontends) queue and each complete,
instead of the newest aborting the in-flight one.

Backpressure: ``check_capacity()`` lets an HTTP entry point reject early with
``ModelBusyError`` (-> 503) when too many requests are already queued, instead
of letting the queue grow without bound. An internal caller may skip the
capacity check and simply queue.

``acquire()`` / ``release()`` are a matched pair but need not run on the same
thread -- the streaming layer acquires on the thread that first drives the
generator and releases from the generator's ``finally`` on the pinned worker
thread. The implementation therefore does not rely on lock ownership.

A background holder (``acquire(on_wanted=...)``, a cache warm nobody is waiting
for) is the one exception to "no preemption": it takes the slot only when no
request wants it, and is asked to stop the moment one does.
"""
import collections
import threading
import time

__all__ = ["GenerationGate", "ModelBusyError", "GenerationCancelled", "get_process_gate",
           "CLEAR_CACHE_WAIT_S"]

# How long a prompt-cache clear waits for the gate before answering busy.
# Between requests the gate is held only for moments (a Metal keep-alive
# pulse, a snapshot export); a clear that arrived in such a gap used to answer
# 200 with nothing cleared (2026-12-21). A running generation is not waited
# for: it answers busy at once.
CLEAR_CACHE_WAIT_S = 2.0

# How long a background warm waits out a holder that is not a background one.
# The keep-alive pulse follows every request, so without the wait a warm sent
# right after a reply (or after the warm it replaces) found the gate "busy"
# with nothing running.
BACKGROUND_WAIT_S = 1.0

# ONE gate for the process -- one GPU. Every provider that generates shares
# it, so MLX chat and a llama-server subprocess never run
# concurrently and every one of them answers the same busy contract. It used
# to live in mlx_provider.py, which is how the gguf path came to have no gate
# at all: a request forwarded to a busy llama-server sat in that server's own
# queue until heylook's 120s read timeout fired and turned "busy" into a 500
# saying the model was broken (field-observed 2026-09-01, three requests in a
# row behind one abandoned run). The first caller's max_waiting wins, the way
# it always did.
_PROCESS_GATE = None
_PROCESS_GATE_LOCK = threading.Lock()


def get_process_gate(max_waiting: int) -> "GenerationGate":
    global _PROCESS_GATE
    with _PROCESS_GATE_LOCK:
        if _PROCESS_GATE is None:
            _PROCESS_GATE = GenerationGate(max_waiting=max_waiting)
        return _PROCESS_GATE


def reset_process_gate() -> None:
    """Drop the singleton. Tests only: the next provider created is the one
    whose max_queue_depth the gate takes, and a gate left over from another
    test carries that test's depth and possibly its held slot."""
    global _PROCESS_GATE
    with _PROCESS_GATE_LOCK:
        _PROCESS_GATE = None


class GenerationCancelled(Exception):
    """Raised inside ``acquire(cancel_check=...)`` when the caller's request was
    cancelled (e.g. client disconnected) before its FIFO turn arrived. The
    caller should abandon the generation; nothing was acquired."""


class ModelBusyError(RuntimeError):
    """Raised when the generation queue is full.

    Subclasses ``RuntimeError`` and embeds the literal ``MODEL_BUSY`` in its
    message. The API layer dispatches on the TYPE as of v1.79.57 -- there is an
    app-level ``exception_handler`` for this class in ``api.py``, so any route
    that lets it out answers 503 without doing anything. The substring is kept
    in the message because it is what a log reader greps for, and because the
    router raises this from a second site; nothing should key on it again.
    """


class GenerationGate:
    """Strict-FIFO, single-slot admission gate with bounded queue depth.

    Args:
        max_waiting: Maximum number of requests allowed to queue *behind* the
            one actively generating. ``check_capacity()`` raises once this many
            are already waiting. ``0`` means single-flight (reject any overlap).
            The blocking ``acquire()`` itself is unbounded -- the cap is only
            enforced at the ``check_capacity()`` admission point, so internal
            callers that skip it always queue rather than fail.
    """

    def __init__(self, max_waiting: int = 8):
        if max_waiting < 0:
            raise ValueError("max_waiting must be >= 0")
        self.max_waiting = max_waiting
        self._cv = threading.Condition()
        self._queue: collections.deque[int] = collections.deque()
        self._busy = False
        self._waiting = 0
        self._ticket_seq = 0
        # Set while a background holder has the slot: asks it to stop.
        self._on_wanted = None

    @property
    def waiting(self) -> int:
        """Number of callers currently blocked in ``acquire()`` (queued)."""
        with self._cv:
            return self._waiting

    @property
    def busy(self) -> bool:
        """True while a generation holds the slot."""
        with self._cv:
            return self._busy

    def snapshot(self) -> dict:
        """Return a consistent point-in-time view of the queue.

        Keys: ``active`` (0/1, one generation runs at a time), ``waiting``
        (queued behind it), ``max_waiting`` (depth cap), ``capacity``
        (``1 + max_waiting``, total requests the gate admits before 503).
        Used for backpressure headers and observability.
        """
        with self._cv:
            return {
                "active": 1 if self._busy else 0,
                "waiting": self._waiting,
                "max_waiting": self.max_waiting,
                "capacity": 1 + self.max_waiting,
            }

    def check_capacity(self) -> None:
        """Raise :class:`ModelBusyError` if the system is already full.

        Full means ``active + waiting >= 1 + max_waiting`` (one running plus
        ``max_waiting`` queued behind it). Accounting for the active holder is
        what makes ``max_waiting=0`` behave as single-flight: an *idle* gate
        (nothing active) still admits the first request, but a second request
        while one is running is rejected.

        Non-blocking and advisory: it reflects state at call time. A small
        overshoot is possible if several callers check simultaneously near the
        cap -- acceptable for a soft backpressure limit.
        """
        with self._cv:
            holding = self._busy and self._on_wanted is None
            in_system = (1 if holding else 0) + self._waiting
            if in_system >= 1 + self.max_waiting:
                raise ModelBusyError(
                    f"MODEL_BUSY: {self._waiting} request(s) queued behind an "
                    f"active generation (max_waiting={self.max_waiting})"
                )

    def try_acquire(self) -> bool:
        """Non-blocking acquire: takes the slot only when idle and unqueued."""
        with self._cv:
            if self._busy or self._queue:
                return False
            self._busy = True
            return True

    def ask_to_yield(self) -> bool:
        """Ask a background holder to stop. True when there was one: the slot
        frees shortly, so the caller may proceed as if nothing were running."""
        with self._cv:
            if self._on_wanted is None:
                return False
            self._on_wanted()
            return True

    def _acquire_background(self, cancel_check, on_wanted) -> None:
        with self._cv:
            patience = BACKGROUND_WAIT_S
            while self._busy:
                if self._queue or patience <= 0 or (cancel_check and cancel_check()):
                    raise GenerationCancelled()
                if self._on_wanted is not None:
                    self._on_wanted()  # a newer warm replaces an older one
                    self._cv.wait(timeout=0.25)
                else:
                    waited_from = time.monotonic()
                    self._cv.wait(timeout=min(0.25, patience))
                    patience -= time.monotonic() - waited_from
            if self._queue:
                raise GenerationCancelled()
            self._busy = True
            self._on_wanted = on_wanted

    def acquire(self, cancel_check=None, on_wanted=None) -> None:
        """Block until it is this caller's turn to generate (strict FIFO).

        If *cancel_check* is provided, it is polled while waiting; when it
        returns True the caller gives up its place in the queue and
        :class:`GenerationCancelled` is raised. This lets a request whose client
        has already disconnected leave the queue instead of waiting its turn to
        do (now-pointless) work. Without *cancel_check* the wait is unbounded
        (for an internal caller with no client to lose).

        *on_wanted* makes this a background holder: it never queues behind a
        request (:class:`GenerationCancelled` instead), and *on_wanted* is
        called, possibly more than once, when someone else wants the slot.
        """
        if on_wanted is not None:
            return self._acquire_background(cancel_check, on_wanted)
        with self._cv:
            ticket = self._ticket_seq
            self._ticket_seq += 1
            self._queue.append(ticket)
            self._waiting += 1
            try:
                while self._busy or self._queue[0] != ticket:
                    if cancel_check is not None and cancel_check():
                        raise GenerationCancelled()
                    if self._on_wanted is not None:
                        self._on_wanted()
                    # Poll when cancellable so the cancel_check is re-evaluated
                    # even without a release/notify; block otherwise.
                    self._cv.wait(timeout=0.25 if cancel_check is not None else None)
            except BaseException:
                # Don't poison the queue if waiting is interrupted/cancelled.
                self._waiting -= 1
                try:
                    self._queue.remove(ticket)
                except ValueError:
                    pass
                self._cv.notify_all()
                raise
            self._queue.popleft()
            self._busy = True
            self._waiting -= 1

    def acquire_within(self, timeout_s: float) -> bool:
        """Blocking FIFO acquire that gives up after ``timeout_s`` seconds.

        Returns True when the slot was taken (the caller must ``release()``),
        False when the wait ran out; a timed-out caller leaves the queue the
        same way a cancelled one does.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        try:
            self.acquire(cancel_check=lambda: time.monotonic() >= deadline)
        except GenerationCancelled:
            return False
        return True

    def release(self) -> None:
        """Release the slot and wake the next waiter. Safe from any thread."""
        with self._cv:
            self._busy = False
            self._on_wanted = None
            self._cv.notify_all()
