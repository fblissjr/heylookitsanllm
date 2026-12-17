"""Shared ``B=1`` cache classes and speculative cache transaction helpers."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

from heylook_llm.providers.common import mlx_vlm_adapter


def _append_indexer_positions(cached: Optional[Any], position_ids: Any) -> Any:
    import mlx.core as mx

    if cached is None:
        return position_ids
    if cached.ndim == 3 and position_ids.ndim == 2:
        position_ids = mx.broadcast_to(
            position_ids[None],
            (cached.shape[0], *position_ids.shape),
        )
    elif cached.ndim == 2 and position_ids.ndim == 3:
        cached = mx.broadcast_to(cached[None], (position_ids.shape[0], *cached.shape))
    elif cached.ndim != position_ids.ndim:
        raise ValueError(
            "QSA position IDs must be 2-D text positions or 3-D MRoPE positions, "
            f"got cached={cached.shape} and current={position_ids.shape}."
        )
    return mx.concatenate([cached, position_ids], axis=-1)


@lru_cache(maxsize=1)
def get_qsa_kv_cache_class() -> type:
    """Return Heylook's native ``B=1`` ``QSAKVCache`` subclass of ``KVCache``.

    ``trim()`` natively preserves already-pooled complete indexer blocks strictly
    below ``offset // index_block_ratio`` so partial speculative rejections never
    re-pool or re-RoPE historical blocks.
    """
    base_kv = mlx_vlm_adapter.kv_cache_class()

    class QSAKVCache(base_kv):  # type: ignore[valid-type, misc]
        """``B=1`` KV cache carrying raw QSA indexer keys and pooled summaries."""

        preserve_auxiliary_kv_state = True

        def __init__(self) -> None:
            super().__init__()
            self.index_keys = None
            self.index_position_ids = None
            self.index_block_keys = None
            self.index_block_ratio = None

        def update_indexer(self, keys: Any, position_ids: Any) -> tuple[Any, Any]:
            import mlx.core as mx

            if self.index_keys is None:
                self.index_keys = keys
                self.index_position_ids = position_ids
            else:
                self.index_keys = mx.concatenate([self.index_keys, keys], axis=1)
                self.index_position_ids = _append_indexer_positions(
                    self.index_position_ids, position_ids
                )
            return self.index_keys, self.index_position_ids

        @property
        def state(self):
            if self.keys is None:
                return (
                    None,
                    None,
                    self.index_keys,
                    self.index_position_ids,
                    self.index_block_keys,
                    self.index_block_ratio,
                )
            return (
                self.keys[..., : self.offset, :],
                self.values[..., : self.offset, :],
                self.index_keys,
                self.index_position_ids,
                self.index_block_keys,
                self.index_block_ratio,
            )

        @state.setter
        def state(self, value) -> None:
            if len(value) == 4:
                self.keys, self.values, self.index_keys, self.index_position_ids = value
                self.index_block_keys = None
                self.index_block_ratio = None
            else:
                (
                    self.keys,
                    self.values,
                    self.index_keys,
                    self.index_position_ids,
                    self.index_block_keys,
                    self.index_block_ratio,
                ) = value
            self.offset = 0 if self.keys is None else self.keys.shape[2]

        def clear_index_blocks(self) -> None:
            self.index_block_keys = None
            self.index_block_ratio = None

        def trim(self, n: int) -> int:
            prev_blocks = self.index_block_keys
            prev_ratio = self.index_block_ratio
            n = min(self.offset, n)
            super().trim(n)
            if self.index_keys is not None:
                self.index_keys = self.index_keys[:, : self.offset]
                self.index_position_ids = self.index_position_ids[..., : self.offset]
            self.clear_index_blocks()
            if (
                prev_blocks is not None
                and prev_ratio is not None
                and int(prev_ratio) > 0
                and self.index_keys is not None
            ):
                valid_blocks = int(self.offset) // int(prev_ratio)
                if 0 < valid_blocks <= prev_blocks.shape[2]:
                    self.index_block_keys = prev_blocks[:, :, :valid_blocks, :]
                    self.index_block_ratio = prev_ratio
            return n

        @property
        def nbytes(self) -> int:
            size = super().nbytes
            if self.index_keys is not None:
                size += self.index_keys.nbytes + self.index_position_ids.nbytes
            if self.index_block_keys is not None:
                size += self.index_block_keys.nbytes
            return size

    QSAKVCache.__module__ = __name__
    QSAKVCache.__qualname__ = "QSAKVCache"
    return QSAKVCache


def make_qsa_kv_cache() -> Any:
    return get_qsa_kv_cache_class()()


def make_kv_cache() -> Any:
    kv_cls, _, _, _, _ = mlx_vlm_adapter.cache_classes()
    return kv_cls()


def make_arrays_cache(size: int) -> Any:
    _, _, _, arr_cls, _ = mlx_vlm_adapter.cache_classes()
    return arr_cls(size=size)


def make_rotating_kv_cache(max_size: int, keep: int = 0) -> Any:
    _, rot_cls, _, _, _ = mlx_vlm_adapter.cache_classes()
    return rot_cls(max_size=max_size, keep=keep)


def make_buffered_rotating_kv_cache(max_size: int, buffer_size: int = 64) -> Any:
    _, _, brot_cls, _, _ = mlx_vlm_adapter.cache_classes()
    return brot_cls(max_size=max_size, buffer_size=buffer_size)


def create_attention_mask(
    h: Any, cache: Any, return_array: bool = False, window_size: Optional[int] = None
) -> Any:
    n = int(h.shape[1]) if hasattr(h, "shape") else int(h)
    return mlx_vlm_adapter.create_attention_mask(n, cache, return_array, window_size)


def create_causal_mask(
    length: int, offset: int = 0, window_size: Optional[int] = None
) -> Any:
    return mlx_vlm_adapter.create_causal_mask(
        length, offset=offset, window_size=window_size
    )


def start_speculative_cache(caches: Any, length: int) -> Any:
    return mlx_vlm_adapter.start_speculative_cache(caches, length)


def rollback_speculative_cache(
    caches: Any, transaction: Any, accepted: Any, block_size: int
) -> int:
    return int(
        mlx_vlm_adapter.rollback_speculative_cache(
            caches, transaction, accepted, block_size
        )
    )


def __getattr__(name: str) -> Any:
    if name == "QSAKVCache":
        return get_qsa_kv_cache_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
