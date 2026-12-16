"""Owned thread-local MLX generation stream and Metal wired-memory context."""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Iterator, Optional, Sequence

import mlx.core as mx

if hasattr(mx, "new_thread_local_stream"):
    generation_stream = mx.new_thread_local_stream(mx.default_device())
else:
    generation_stream = mx.default_stream(mx.default_device())


@contextlib.contextmanager
def wired_limit(
    model: Any,
    streams: Optional[Sequence[Any]] = None,
) -> Iterator[None]:
    """Temporarily raise Metal's wired memory limit during MLX execution."""
    if not mx.metal.is_available():
        yield
        return

    from mlx.utils import tree_reduce

    model_bytes = tree_reduce(
        lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
        model,
        0,
    )
    max_rec_size = mx.device_info()["max_recommended_working_set_size"]
    if model_bytes > 0.9 * max_rec_size:
        model_mb = model_bytes // (1 << 20)
        max_rec_mb = max_rec_size // (1 << 20)
        logging.warning(
            "Generating with a model that requires %d MB (close to %d MB working set)",
            model_mb,
            max_rec_mb,
        )
    old_limit = mx.set_wired_limit(max_rec_size)
    try:
        yield
    finally:
        if streams is not None:
            for stream in streams:
                mx.synchronize(stream)
        else:
            mx.synchronize()
        mx.set_wired_limit(old_limit)
