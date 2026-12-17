"""Weakly-bound instance method wrappers that break reference cycles.

Assigning ``obj.attr = types.MethodType(fn, obj)`` creates a direct 2-node
reference cycle (``obj.__dict__['attr'] -> bound_method -> obj``) that keeps
entire MLX models and Metal weight buffers alive until cyclic Gen-2 GC runs.
Similarly, capturing a bound method ``upstream = obj.attr`` inside a closure or
``_heylook_upstream`` attribute pins ``obj`` strongly.

``bind_weak_method(obj, fn)`` binds ``fn`` to ``obj`` via ``weakref.ref(obj)``
while preserving ``__func__``, ``__self__``, ``callable()``, and
``inspect.signature()`` parity with ``types.MethodType``. ``unwrap_upstream``
strips a bound method back to its unbound function when ``__self__ is obj``.
"""

from __future__ import annotations

import inspect
import types
import weakref
from typing import Any, Callable


class WeakBoundMethod:
    """Callable bound to an instance via weakref so instance assignment creates no cycle."""

    __slots__ = (
        "_ref",
        "__func__",
        "__name__",
        "__qualname__",
        "__signature__",
    )

    def __init__(self, obj: Any, func: Callable[..., Any]) -> None:
        self._ref = weakref.ref(obj)
        self.__func__ = func
        self.__name__ = getattr(func, "__name__", "<weak_method>")
        self.__qualname__ = getattr(func, "__qualname__", self.__name__)
        try:
            sig = inspect.signature(func)
            params = list(sig.parameters.values())
            if params:
                sig = sig.replace(parameters=params[1:])
            self.__signature__ = sig
        except (TypeError, ValueError):
            self.__signature__ = None

    @property
    def __doc__(self) -> Any:
        return getattr(self.__func__, "__doc__", None)

    @property
    def __self__(self) -> Any:
        return self._ref()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        obj = self._ref()
        if obj is None:
            raise ReferenceError(
                f"Weakly-bound method {self.__qualname__} called after target was collected"
            )
        return self.__func__(obj, *args, **kwargs)


def bind_weak_method(obj: Any, func: Callable[..., Any]) -> Callable[..., Any]:
    """Return a ``WeakBoundMethod`` for ``(obj, func)``, falling back only if non-weakrefable."""
    try:
        return WeakBoundMethod(obj, func)
    except TypeError:
        return types.MethodType(func, obj)


def unwrap_upstream(obj: Any, current: Any) -> tuple[Any, bool]:
    """Strip a bound method on ``obj`` back to its unbound function to avoid strong cycles.

    Returns ``(fn, needs_self)``:
    - ``(current.__func__, True)`` when ``current`` is bound to ``obj`` -> call ``fn(self, ...)``
    - ``(current, False)`` otherwise (plain function or stub) -> call ``fn(...)``
    """
    if getattr(current, "__self__", None) is obj:
        raw_fn = getattr(current, "__func__", None)
        if callable(raw_fn):
            return raw_fn, True
    return current, False
