"""Self-contained ``B=1`` cache classes and speculative cache transaction helpers.

Zero ``mlx_vlm`` or ``providers/`` imports. Provides native ``KVCache``,
``QuantizedKVCache``, ``RotatingKVCache``, ``BufferedRotatingKVCache``,
``ArraysCache``, ``CacheList``, and ``QSAKVCache``, plus speculative
transaction helpers that duck-type cleanly across both native and upstream
``mlx_vlm`` caches.
"""

from __future__ import annotations

from collections.abc import MutableSequence
from typing import Any, Iterable, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map, tree_reduce


def should_quantize_kv_layer(layer_idx: int, num_layers: int) -> bool:
    """Whether layer ``layer_idx`` should use a quantized KV cache."""
    if num_layers <= 2:
        return True
    return layer_idx < num_layers - 1


def create_causal_mask(
    length: int,
    offset: int = 0,
    window_size: Optional[int] = None,
    right_padding: Optional[mx.array] = None,
    left_padding: Optional[mx.array] = None,
) -> mx.array:
    rinds = mx.arange(offset + length)
    linds = mx.arange(offset, offset + length) if offset else rinds
    linds = linds[:, None]
    rinds = rinds[None]
    mask = linds >= rinds
    if window_size is not None:
        mask = mask & (linds < rinds + window_size)
    if right_padding is not None:
        mask = mask & (
            rinds < mx.expand_dims((offset + length) - right_padding, (1, 2, 3))
        )
    if left_padding is not None:
        mask = mask & (mx.expand_dims(left_padding, (1, 2, 3)) <= rinds)
    return mask


def _create_attention_mask_from_offset(
    n: int,
    offset: int,
    return_array: bool,
    window_size: Optional[int],
) -> Any:
    if window_size is not None:
        return create_causal_mask(n, offset, window_size=window_size)
    if n == 1:
        return None
    if return_array:
        return create_causal_mask(n, offset, window_size=window_size)
    return "causal"


def create_attention_mask(
    h: Any,
    cache: Any = None,
    return_array: bool = False,
    window_size: Optional[int] = None,
) -> Any:
    """Build an attention mask for sequence length ``h`` (tensor or int) and ``cache``."""
    n = int(h.shape[1]) if hasattr(h, "shape") else int(h)
    if isinstance(cache, (list, tuple)):
        cache = cache[0] if cache else None
    if cache is None:
        return _create_attention_mask_from_offset(n, 0, return_array, window_size)
    if isinstance(cache, int):
        return _create_attention_mask_from_offset(n, cache, return_array, window_size)
    make_mask = getattr(cache, "make_mask", None)
    if callable(make_mask):
        return make_mask(n, window_size=window_size, return_array=return_array)
    offset = int(getattr(cache, "offset", 0) or 0)
    return _create_attention_mask_from_offset(n, offset, return_array, window_size)


def _dequantize_uniform(
    keys_tuple: Any,
    values_tuple: Any,
    length: int,
    group_size: int,
    bits: int,
) -> tuple[Optional[mx.array], Optional[mx.array]]:
    if keys_tuple is None or values_tuple is None or length == 0:
        return None, None
    keys = mx.dequantize(
        mx.contiguous(keys_tuple[0][..., :length, :]),
        mx.contiguous(keys_tuple[1][..., :length, :]),
        mx.contiguous(keys_tuple[2][..., :length, :]),
        group_size=group_size,
        bits=bits,
    )
    values = mx.dequantize(
        mx.contiguous(values_tuple[0][..., :length, :]),
        mx.contiguous(values_tuple[1][..., :length, :]),
        mx.contiguous(values_tuple[2][..., :length, :]),
        group_size=group_size,
        bits=bits,
    )
    return keys, values


def _speculative_lengths(lengths: Any, batch_size: int, total: int) -> list[int]:
    if isinstance(lengths, int):
        values = [lengths] * batch_size
    elif isinstance(lengths, mx.array):
        values = [int(v) for v in lengths.reshape(-1).tolist()]
    else:
        values = [int(v) for v in lengths]
    if len(values) != batch_size:
        raise ValueError(
            f"Expected {batch_size} speculative commit length(s), got {len(values)}."
        )
    if any(v < 0 or v > total for v in values):
        raise ValueError(f"Speculative commit lengths must be between 0 and {total}.")
    return values


class _BaseCache:
    cache_kind: str = ""

    def is_recurrent_cache(self) -> bool:
        return False

    def is_rotating_cache(self) -> bool:
        return False

    def supports_prefix_snapshot(self) -> bool:
        return False

    def will_evict_on_append(self, incoming: int, target_len: int) -> Optional[int]:
        del incoming, target_len
        return None

    def to_buffered_rotating(self, buffer_size: int) -> Any:
        del buffer_size
        return self

    def min_rotating_window(self) -> Optional[int]:
        return None

    def leaf_offsets(self) -> tuple[int, ...]:
        off = getattr(self, "offset", None)
        return (int(off),) if isinstance(off, int) else ()

    @property
    def state(self) -> Any:
        return []

    @state.setter
    def state(self, v: Any) -> None:
        if v is not None and v:
            raise ValueError("This cache has no state but a state was set.")

    @property
    def meta_state(self) -> Any:
        return ""

    @meta_state.setter
    def meta_state(self, v: Any) -> None:
        if v is not None and v:
            raise ValueError("This cache has no meta_state but a meta_state was set.")

    def is_trimmable(self) -> bool:
        return False

    def size(self) -> int:
        return 0

    @property
    def nbytes(self) -> int:
        raise NotImplementedError("Cache sub-class must implement nbytes")

    def empty(self) -> bool:
        raise NotImplementedError("Cache sub-class must implement empty")

    @classmethod
    def from_state(cls, state: Any, meta_state: Any) -> "_BaseCache":
        obj = cls.__new__(cls)
        obj.state = state
        obj.meta_state = meta_state
        return obj

    def prefix_cache_snapshot(self) -> dict[str, Any]:
        return {"state": self.state, "meta_state": self.meta_state}

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        self.state = snapshot["state"]
        self.meta_state = snapshot["meta_state"]

    def prefix_cache_reserve(self, min_capacity_tokens: int) -> tuple[Any, ...]:
        del min_capacity_tokens
        return ()


class QuantizedKVCache(_BaseCache):
    cache_kind = "quantized_kv"
    step = 256

    def __init__(self, group_size: int = 64, bits: int = 8) -> None:
        self.keys: Any = None
        self.values: Any = None
        self.offset = 0
        self.group_size = group_size
        self.bits = bits

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[Any, Any]:
        batch, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        prev = self.offset

        if self.keys is None or (prev + num_steps) > self.keys[0].shape[-2]:
            new_steps = (self.step + num_steps - 1) // self.step * self.step
            shape = (batch, n_kv_heads, new_steps)

            def init_quant(dim: int):
                return (
                    mx.zeros((*shape, dim * self.bits // 32), dtype=mx.uint32),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                )

            def expand_quant(x: mx.array):
                new_x = mx.zeros((*shape, x.shape[-1]), dtype=x.dtype)
                return mx.concatenate([x, new_x], axis=-2)

            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys, self.values = tree_map(
                        lambda x: x[..., :prev, :], (self.keys, self.values)
                    )
                self.keys, self.values = tree_map(
                    expand_quant, (self.keys, self.values)
                )
            else:
                self.keys, self.values = init_quant(k_head_dim), init_quant(v_head_dim)

        self.offset += num_steps
        q_keys = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        q_values = mx.quantize(values, group_size=self.group_size, bits=self.bits)
        for i in range(len(self.keys)):
            self.keys[i][..., prev : self.offset, :] = q_keys[i]
            self.values[i][..., prev : self.offset, :] = q_values[i]
        return tree_map(lambda x: x[..., : self.offset, :], (self.keys, self.values))

    def size(self) -> int:
        return self.offset

    @property
    def state(self) -> tuple[Any, Any]:
        if self.keys is None or self.offset == self.keys[0].shape[2]:
            return self.keys, self.values
        return tree_map(lambda x: x[..., : self.offset, :], (self.keys, self.values))

    @state.setter
    def state(self, v: tuple[Any, Any]) -> None:
        self.keys, self.values = v

    @property
    def meta_state(self) -> tuple[str, ...]:
        return tuple(map(str, (self.offset, self.group_size, self.bits)))

    @meta_state.setter
    def meta_state(self, v: tuple[str, ...]) -> None:
        self.offset, self.group_size, self.bits = map(int, v)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, int(n))
        self.offset -= n
        return n

    def dequantize_for_apc(self) -> tuple[Optional[mx.array], Optional[mx.array]]:
        if self.keys is None or self.offset == 0:
            return None, None
        return _dequantize_uniform(
            self.keys, self.values, self.offset, self.group_size, self.bits
        )

    def prefix_cache_snapshot(self) -> dict[str, Any]:
        state = (None, None) if self.keys is None else self.state
        return {"state": state, "meta_state": self.meta_state}

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        self.__init__()
        self.state = snapshot["state"]
        self.meta_state = snapshot["meta_state"]

    def prefix_cache_reserve(self, min_capacity_tokens: int) -> tuple[Any, ...]:
        if self.keys is None or self.values is None:
            return ()
        needed = int(min_capacity_tokens)
        capacity = int(self.keys[0].shape[2])
        if needed <= capacity:
            return (self.keys, self.values)
        capacity = ((needed + self.step - 1) // self.step) * self.step
        pad_tokens = capacity - int(self.keys[0].shape[2])
        pad = [(0, 0), (0, 0), (0, pad_tokens), (0, 0)]
        self.keys = tuple(mx.pad(part, pad) for part in self.keys)
        self.values = tuple(mx.pad(part, pad) for part in self.values)
        return (self.keys, self.values)

    def make_mask(
        self, n: int, window_size: Optional[int] = None, return_array: bool = False
    ) -> Any:
        return _create_attention_mask_from_offset(
            n, self.offset, return_array, window_size
        )

    def empty(self) -> bool:
        return self.keys is None

    @property
    def nbytes(self) -> int:
        return int(tree_reduce(lambda a, x: a + x.nbytes, (self.keys, self.values), 0))


class KVCache(_BaseCache):
    cache_kind = "kv"
    step = 256

    def supports_prefix_snapshot(self) -> bool:
        return True

    def __init__(self) -> None:
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset = 0

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            batch, n_kv_heads, _, k_head_dim = keys.shape
            v_head_dim = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_shape = (batch, n_kv_heads, n_steps * self.step, k_head_dim)
            v_shape = (batch, n_kv_heads, n_steps * self.step, v_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v

        self.offset += keys.shape[2]
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def size(self) -> int:
        return self.offset

    @property
    def state(self) -> tuple[Optional[mx.array], Optional[mx.array]]:
        if self.keys is None or self.offset == self.keys.shape[2]:
            return self.keys, self.values
        return (
            self.keys[..., : self.offset, :],
            self.values[..., : self.offset, :],
        )

    @state.setter
    def state(self, v: tuple[Optional[mx.array], Optional[mx.array]]) -> None:
        self.keys, self.values = v
        self.offset = 0 if self.keys is None else int(self.keys.shape[2])

    def prefix_cache_reserve(self, min_capacity_tokens: int) -> tuple[Any, ...]:
        if self.keys is None or self.values is None:
            return ()
        capacity = max(self.offset, int(min_capacity_tokens))
        if self.step > 0:
            capacity = ((capacity + self.step - 1) // self.step) * self.step
        if capacity <= self.keys.shape[2]:
            return ()
        pad_tokens = capacity - self.keys.shape[2]
        self.keys = mx.concatenate(
            [
                self.keys,
                mx.zeros(
                    (*self.keys.shape[:2], pad_tokens, self.keys.shape[3]),
                    dtype=self.keys.dtype,
                ),
            ],
            axis=2,
        )
        self.values = mx.concatenate(
            [
                self.values,
                mx.zeros(
                    (*self.values.shape[:2], pad_tokens, self.values.shape[3]),
                    dtype=self.values.dtype,
                ),
            ],
            axis=2,
        )
        return (self.keys, self.values)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, int(n))
        self.offset -= n
        return n

    def extract(self, idx: int) -> "KVCache":
        if self.keys is None:
            if idx not in (0, -1):
                raise IndexError("KVCache row index out of range")
            return type(self).from_state((None, None), self.meta_state)
        batch_size = int(self.keys.shape[0])
        if idx < 0:
            idx += batch_size
        if idx < 0 or idx >= batch_size:
            raise IndexError(
                f"KVCache row index {idx} out of range for batch size {batch_size}"
            )
        keys, values = self.state
        return type(self).from_state(
            (mx.contiguous(keys[idx : idx + 1]), mx.contiguous(values[idx : idx + 1])),
            self.meta_state,
        )

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        quant_cache = QuantizedKVCache(group_size=group_size, bits=bits)
        quant_cache.offset = self.offset
        if self.keys is not None:
            quant_cache.keys = mx.quantize(self.keys, group_size=group_size, bits=bits)
            quant_cache.values = mx.quantize(
                self.values, group_size=group_size, bits=bits
            )
        return quant_cache

    def make_mask(
        self, n: int, window_size: Optional[int] = None, return_array: bool = False
    ) -> Any:
        return _create_attention_mask_from_offset(
            n, self.offset, return_array, window_size
        )

    def empty(self) -> bool:
        return self.keys is None

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)


class RotatingKVCache(_BaseCache):
    cache_kind = "rotating"
    step = 256

    def is_rotating_cache(self) -> bool:
        return True

    def supports_prefix_snapshot(self) -> bool:
        return int(getattr(self, "keep", 0) or 0) == 0 and int(
            getattr(self, "max_size", 0) or 0
        ) > 0

    def min_rotating_window(self) -> Optional[int]:
        return int(self.max_size) if int(self.max_size) > 0 else None

    def will_evict_on_append(self, incoming: int, target_len: int) -> Optional[int]:
        if self.keys is None or int(self.offset) < int(target_len):
            return None
        if int(self.offset) + int(incoming) > int(self.max_size):
            return int(self.offset) - int(target_len)
        return None

    def to_buffered_rotating(self, buffer_size: int) -> Any:
        if int(getattr(self, "keep", 0) or 0) != 0:
            return self
        if self.keys is None:
            return BufferedRotatingKVCache(
                self.max_size, keep=0, buffer_size=buffer_size
            )
        return BufferedRotatingKVCache.from_cache(self, buffer_size=buffer_size)

    def chronological_kv(
        self,
    ) -> tuple[Optional[mx.array], Optional[mx.array], int, int, bool]:
        if self.keys is None or self.values is None:
            return None, None, 0, 0, True
        ok = self._temporal_order(self.keys)
        ov = self._temporal_order(self.values)
        backing_len = max(int(self.keys.shape[2]), int(ok.shape[2]))
        return ok, ov, int(ok.shape[2]), backing_len, (ok is self.keys and ov is self.values)

    def restore_state(
        self,
        keys: Optional[mx.array],
        values: Optional[mx.array],
        *,
        offset: int,
        valid_len: int,
    ) -> None:
        self.keys = keys
        self.values = values
        self.offset = int(offset)
        self._idx = int(valid_len)

    def __init__(self, max_size: int, keep: int = 0) -> None:
        self.keep = int(keep)
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset = 0
        self.max_size = int(max_size)
        self._idx = 0

    def _trim(
        self, trim_size: int, v: mx.array, append: Optional[mx.array] = None
    ) -> mx.array:
        if trim_size > 0:
            to_cat = [v[..., : self.keep, :], v[..., trim_size + self.keep :, :]]
        else:
            to_cat = [v]
        if append is not None:
            to_cat.append(append)
        return mx.concatenate(to_cat, axis=2)

    def _temporal_order(self, v: mx.array) -> mx.array:
        if self._idx == v.shape[2]:
            return v
        if self._idx < self.offset:
            return mx.concatenate(
                [
                    v[..., : self.keep, :],
                    v[..., self._idx :, :],
                    v[..., self.keep : self._idx, :],
                ],
                axis=2,
            )
        return v[..., : self._idx, :]

    def _update_concat(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        if self.keys is None:
            self.keys = keys
            self.values = values
        else:
            self.keys = self._temporal_order(self.keys)
            self.values = self._temporal_order(self.values)
            self._idx = self.keys.shape[2]
            trim_size = self._idx - self.max_size + 1
            self.keys = self._trim(trim_size, self.keys, keys)
            self.values = self._trim(trim_size, self.values, values)
        self.offset += keys.shape[2]
        self._idx = self.keys.shape[2]
        return self.keys, self.values

    def _update_in_place(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        batch, n_kv_heads, seq_len, k_head_dim = keys.shape
        prev = self.offset
        if self.keys is None or (
            prev >= self.keys.shape[2] and self.keys.shape[2] < self.max_size
        ):
            v_head_dim = values.shape[3]
            new_size = min(self.step, self.max_size - prev)
            new_k = mx.zeros((batch, n_kv_heads, new_size, k_head_dim), keys.dtype)
            new_v = mx.zeros((batch, n_kv_heads, new_size, v_head_dim), values.dtype)
            if self.keys is not None:
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
            self._idx = prev

        trim_size = self.keys.shape[2] - self.max_size
        if trim_size > 0:
            self.keys = self._trim(trim_size, self.keys)
            self.values = self._trim(trim_size, self.values)
            self._idx = self.max_size

        if self._idx == self.max_size:
            self._idx = self.keep

        self.keys[..., self._idx : self._idx + seq_len, :] = keys
        self.values[..., self._idx : self._idx + seq_len, :] = values
        self.offset += seq_len
        self._idx += seq_len

        if self.offset < self.max_size:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        return self.keys, self.values

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        if keys.shape[2] == 1:
            return self._update_in_place(keys, values)
        return self._update_concat(keys, values)

    def size(self) -> int:
        return min(self.offset, self.max_size)

    @property
    def state(self) -> tuple[Optional[mx.array], Optional[mx.array]]:
        if self.keys is not None and self.offset < self.keys.shape[2]:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        return self.keys, self.values

    @state.setter
    def state(self, v: tuple[Optional[mx.array], Optional[mx.array]]) -> None:
        self.keys, self.values = v

    @property
    def meta_state(self) -> tuple[str, ...]:
        return tuple(map(str, (self.keep, self.max_size, self.offset, self._idx)))

    @meta_state.setter
    def meta_state(self, v: tuple[str, ...]) -> None:
        self.keep, self.max_size, self.offset, self._idx = map(int, v)

    def prefix_cache_snapshot(self) -> dict[str, Any]:
        return {"state": (self.keys, self.values), "meta_state": self.meta_state}

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        self.keys, self.values = snapshot["state"]
        self.meta_state = snapshot["meta_state"]

    def is_trimmable(self) -> bool:
        return self.offset < self.max_size

    def trim(self, n: int) -> int:
        n = min(self.offset, int(n))
        self.offset -= n
        self._idx -= n
        return n

    def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
        raise NotImplementedError("RotatingKVCache Quantization NYI")

    def make_mask(
        self, n: int, window_size: Optional[int] = None, return_array: bool = False
    ) -> Any:
        if n > 1:
            window_size = window_size or self.max_size
            offset = min(self.max_size - 1, self.offset)
            if offset + n > window_size or return_array:
                if self.keep == 0 or window_size != self.max_size:
                    return create_causal_mask(n, offset, window_size=window_size)
                rinds = mx.arange(offset + n)[None]
                linds = mx.arange(offset, offset + n)[:, None]
                return (linds >= rinds) & (
                    (rinds < self.keep) | (linds < rinds + window_size - self.keep)
                )
            return "causal"
        if window_size is None:
            return None
        if self.offset >= window_size and self.max_size > window_size:
            idx = self._idx
            if idx >= self.max_size:
                idx = 0
            mask_size = self.offset + 1 if self.offset < self.max_size else self.max_size
            mask = mx.arange(mask_size) >= (mask_size - window_size)
            return mx.roll(mask, shift=idx + 1)
        return None

    def empty(self) -> bool:
        return self.keys is None

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)


class BufferedRotatingKVCache(RotatingKVCache):
    """Temporal sliding-window cache with rollback slack for speculative blocks."""

    cache_kind = "buffered_rotating"

    def will_evict_on_append(self, incoming: int, target_len: int) -> Optional[int]:
        if self.keys is None or int(self.offset) < int(target_len):
            return None
        if int(self._planned_drop(int(incoming))) > 0:
            return int(self.offset) - int(target_len)
        return None

    def to_buffered_rotating(self, buffer_size: int) -> Any:
        self.buffer_size = max(int(self.buffer_size), int(buffer_size))
        return self

    def chronological_kv(
        self,
    ) -> tuple[Optional[mx.array], Optional[mx.array], int, int, bool]:
        if self.keys is None or self.values is None:
            return None, None, 0, 0, True
        return self.keys, self.values, int(self._idx), int(self.keys.shape[2]), True

    def restore_state(
        self,
        keys: Optional[mx.array],
        values: Optional[mx.array],
        *,
        offset: int,
        valid_len: int,
    ) -> None:
        self.keys = keys
        self.values = values
        self.offset = int(offset)
        self._idx = int(valid_len)
        self.start_position = max(0, self.offset - self._idx)

    def __init__(self, max_size: int, keep: int = 0, buffer_size: int = 64) -> None:
        super().__init__(max_size=max_size, keep=keep)
        self.buffer_size = max(0, int(buffer_size))
        self.start_position = 0

    @classmethod
    def from_cache(
        cls, other: Any, buffer_size: int = 64
    ) -> "BufferedRotatingKVCache":
        cache = cls(other.max_size, getattr(other, "keep", 0), buffer_size=buffer_size)
        cache.offset = int(other.offset)
        if other.keys is None:
            return cache

        keys = (
            other._temporal_order(other.keys)
            if hasattr(other, "_temporal_order")
            else other.keys
        )
        values = (
            other._temporal_order(other.values)
            if hasattr(other, "_temporal_order")
            else other.values
        )
        keep = min(int(keys.shape[2]), int(other.max_size))
        if keep < int(keys.shape[2]):
            keys = keys[..., -keep:, :]
            values = values[..., -keep:, :]

        cache.start_position = cache.offset - keep
        cache._idx = keep
        capacity = cache._capacity_for(keep)
        cache.keys = mx.zeros((*keys.shape[:2], capacity, keys.shape[-1]), dtype=keys.dtype)
        cache.values = mx.zeros(
            (*values.shape[:2], capacity, values.shape[-1]), dtype=values.dtype
        )
        cache.keys[..., :keep, :] = keys
        cache.values[..., :keep, :] = values
        return cache

    def _target_size(self, incoming: int = 0) -> int:
        return self.max_size + max(self.buffer_size, incoming)

    def _capacity_for(self, needed: int) -> int:
        target = max(needed, self._target_size())
        return ((target + self.step - 1) // self.step) * self.step

    def _planned_drop(self, incoming: int) -> int:
        needed = self._idx + incoming
        target_size = self._target_size(incoming)
        if needed <= target_size:
            return 0
        target_start = max(0, self.offset - self.max_size + 1)
        return min(max(0, target_start - self.start_position), self._idx)

    def _compact(self, drop: int) -> None:
        if drop <= 0:
            return
        keep = self._idx - drop
        keys = self.keys[..., drop : self._idx, :]
        values = self.values[..., drop : self._idx, :]
        capacity = self.keys.shape[2]
        new_keys = mx.zeros((*keys.shape[:2], capacity, keys.shape[-1]), keys.dtype)
        new_values = mx.zeros(
            (*values.shape[:2], capacity, values.shape[-1]), values.dtype
        )
        new_keys[..., :keep, :] = keys
        new_values[..., :keep, :] = values
        self.keys = new_keys
        self.values = new_values
        self.start_position += drop
        self._idx = keep

    def _ensure_capacity(self, keys: mx.array, values: mx.array, needed: int) -> None:
        if self.keys is not None and needed <= self.keys.shape[2]:
            return
        capacity = self._capacity_for(needed)
        new_keys = mx.zeros((*keys.shape[:2], capacity, keys.shape[-1]), dtype=keys.dtype)
        new_values = mx.zeros(
            (*values.shape[:2], capacity, values.shape[-1]), dtype=values.dtype
        )
        if self.keys is not None and self._idx > 0:
            new_keys[..., : self._idx, :] = self.keys[..., : self._idx, :]
            new_values[..., : self._idx, :] = self.values[..., : self._idx, :]
        self.keys = new_keys
        self.values = new_values

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        if self.keep:
            return super().update_and_fetch(keys, values)

        incoming = int(keys.shape[2])
        drop = self._planned_drop(incoming)
        self._compact(drop)
        needed = self._idx + incoming
        self._ensure_capacity(keys, values, needed)

        self.keys[..., self._idx : needed, :] = keys
        self.values[..., self._idx : needed, :] = values
        self._idx = needed
        self.offset += incoming
        return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

    def trim(self, n: int) -> int:
        n = min(int(n), self._idx, self.offset)
        self.offset -= n
        self._idx -= n
        return n

    def is_trimmable(self) -> bool:
        return True

    def make_mask(
        self, n: int, window_size: Optional[int] = None, return_array: bool = False
    ) -> Any:
        if self.keep:
            return super().make_mask(
                n, window_size=window_size, return_array=return_array
            )
        window_size = window_size or self.max_size
        drop = self._planned_drop(n)
        start = self.start_position + drop
        end = self.offset + n
        key_len = end - start
        if n == 1 and key_len <= window_size and not return_array:
            return None
        q_idx = mx.arange(self.offset, end)[:, None]
        k_idx = mx.arange(start, end)[None, :]
        mask = (q_idx >= k_idx) & (q_idx < k_idx + window_size)
        if n > 1 and key_len <= window_size and not return_array:
            return "causal"
        return mask

    @property
    def state(self) -> tuple[Optional[mx.array], Optional[mx.array]]:
        if self.keys is None:
            return None, None
        return self.keys[..., : self._idx, :], self.values[..., : self._idx, :]

    @state.setter
    def state(self, v: tuple[Optional[mx.array], Optional[mx.array]]) -> None:
        self.keys, self.values = v
        self._idx = 0 if self.keys is None else int(self.keys.shape[2])
        self.start_position = max(0, int(self.offset) - self._idx)

    @property
    def meta_state(self) -> tuple[str, ...]:
        return tuple(
            map(
                str,
                (
                    self.keep,
                    self.max_size,
                    self.offset,
                    self._idx,
                    self.start_position,
                    self.buffer_size,
                ),
            )
        )

    @meta_state.setter
    def meta_state(self, v: tuple[str, ...]) -> None:
        vals = list(map(int, v))
        self.keep, self.max_size, self.offset, self._idx = vals[:4]
        self.start_position = vals[4] if len(vals) > 4 else 0
        self.buffer_size = vals[5] if len(vals) > 5 else 64


class ArraysCache(_BaseCache):
    cache_kind = "arrays"

    def is_recurrent_cache(self) -> bool:
        return True

    def supports_prefix_snapshot(self) -> bool:
        return (
            not getattr(self, "is_speculating", False)
            and getattr(self, "_left_padding", None) is None
            and getattr(self, "_lengths", None) is None
            and int(getattr(self, "batch_size", 1)) == 1
        )
    def __new__(cls, *args: Any, **kwargs: Any):
        instance = super().__new__(cls)
        instance._left_padding = None
        instance._left_padding_advance = 0
        instance._lengths = None
        instance._lengths_advance = 0
        instance._speculation = None
        instance._speculation_generation = 0
        instance.metadata_revision = 0
        return instance

    def __init__(self, size: int, left_padding: Optional[list[int]] = None) -> None:
        self.cache: list[Optional[mx.array]] = [None] * size
        if left_padding:
            self.left_padding = mx.array(left_padding)

    @property
    def left_padding(self) -> Optional[mx.array]:
        if self._left_padding is None:
            return None
        if self._left_padding_advance == 0:
            return self._left_padding
        return self._left_padding - self._left_padding_advance

    @left_padding.setter
    def left_padding(self, value: Optional[mx.array]) -> None:
        self._left_padding = value
        self._left_padding_advance = 0

    @property
    def lengths(self) -> Optional[mx.array]:
        if self._lengths is None:
            return None
        if self._lengths_advance == 0:
            return self._lengths
        return self._lengths - self._lengths_advance

    @lengths.setter
    def lengths(self, value: Optional[mx.array]) -> None:
        self._lengths = value
        self._lengths_advance = 0

    @property
    def batch_size(self) -> int:
        for c in self.cache:
            if c is not None:
                return int(c.shape[0])
        if self._left_padding is not None:
            return int(self._left_padding.size)
        if self._lengths is not None:
            return int(self._lengths.size)
        return 1

    def __setitem__(self, idx: int, value: Optional[mx.array]) -> None:
        self.cache[idx] = value

    def __getitem__(self, idx: int) -> Optional[mx.array]:
        return self.cache[idx]

    @property
    def is_speculating(self) -> bool:
        return self._speculation is not None

    @property
    def history_capacity(self) -> int:
        return 0 if self._speculation is None else int(self._speculation["length"])

    def _recorded_length(self, index: int) -> int:
        record = self._speculation["records"].get(index)
        if record is None:
            return 0
        if record[0] == "window":
            return int(record[1].shape[1]) - int(record[2])
        return 1 if record[1] is None else int(record[1].shape[1]) + 1

    def update_recurrent(self, index: int, length: int, update: Any) -> tuple[Any, Any]:
        if length < 1:
            raise ValueError("Recurrent updates must contain at least one token.")
        if self.history_capacity:
            if self._recorded_length(index) + length > self.history_capacity:
                raise ValueError("Recurrent update exceeds the cache history capacity.")
            state_steps = length - 1 if length > 1 else None
        else:
            state_steps = None
        result = update(self.cache[index], state_steps)
        output, state = result[:2]
        if self.history_capacity:
            intermediate = result[2] if len(result) > 2 else None
            if (0 if intermediate is None else intermediate.shape[1]) != length - 1:
                raise ValueError(
                    "Recurrent update did not return the requested history."
                )
            self.record_speculative_states(index, intermediate, state)
        self.cache[index] = state
        return output, state

    def update_window(
        self,
        index: int,
        source: mx.array,
        width: int,
        *,
        lengths: Optional[mx.array] = None,
    ) -> mx.array:
        width = int(width)
        length = int(source.shape[1]) - width
        if width < 0 or length < 0:
            raise ValueError("Invalid causal cache window width.")
        if self.history_capacity:
            self.record_speculative_window(index, source, width)
        if lengths is None:
            state = mx.contiguous(source[:, length : length + width])
        else:
            positions = mx.clip(lengths, 0, length)[:, None] + mx.arange(width)
            positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
            state = mx.take_along_axis(source, positions, axis=1)
        self.cache[index] = state
        return state

    def start_speculation(self, length: int) -> int:
        length = int(length)
        if length < 1:
            raise ValueError("Speculative cache length must be positive.")
        self._speculation_generation += 1
        self._speculation = {
            "generation": self._speculation_generation,
            "length": length,
            "initial_state": list(self.cache),
            "initial_metadata": (
                self._left_padding,
                self._left_padding_advance,
                self._lengths,
                self._lengths_advance,
            ),
            "records": {},
        }
        return self._speculation_generation

    def record_speculative_states(
        self,
        index: int,
        intermediate_states: Optional[mx.array],
        final_state: mx.array,
    ) -> None:
        transaction = self._speculation
        if transaction is None:
            return
        index = int(index)
        length = 1 if intermediate_states is None else int(intermediate_states.shape[1]) + 1
        previous = transaction["records"].get(index)
        if self._recorded_length(index) + length > self.history_capacity:
            raise ValueError("Recurrent update exceeds the cache history capacity.")
        if previous is not None:
            if previous[0] != "states":
                raise ValueError("A cache slot cannot change its temporal state kind.")
            parts = [previous[1], previous[2][:, None], intermediate_states]
            intermediate_states = mx.concatenate(
                [part for part in parts if part is not None], axis=1
            )
        transaction["records"][index] = ("states", intermediate_states, final_state)

    def record_speculative_window(
        self, index: int, source: mx.array, width: int
    ) -> None:
        transaction = self._speculation
        if transaction is None:
            return
        width = int(width)
        if width < 0:
            raise ValueError("Speculative cache window width cannot be negative.")
        index = int(index)
        length = int(source.shape[1]) - width
        if length < 0 or self._recorded_length(index) + length > self.history_capacity:
            raise ValueError("Window update exceeds the cache history capacity.")
        previous = transaction["records"].get(index)
        if previous is not None:
            if previous[0] != "window" or previous[2] != width:
                raise ValueError("A cache slot cannot change its temporal window.")
            source = mx.concatenate([previous[1], source[:, width:]], axis=1)
        transaction["records"][index] = ("window", source, width)

    @staticmethod
    def _select_speculative_states(
        record: tuple[Any, ...],
        initial: Optional[mx.array],
        lengths: list[int],
        total: int,
    ) -> Optional[mx.array]:
        _, intermediate, final = record
        if len(set(lengths)) == 1:
            keep = lengths[0]
            if keep == 0:
                return initial
            if keep == total:
                return final
            return intermediate[:, keep - 1]

        keep_arr = mx.array(lengths, dtype=mx.int32)
        batch = len(lengths)
        if intermediate is None:
            selected = final
        else:
            indices = mx.clip(keep_arr - 1, 0, intermediate.shape[1] - 1)
            indices = indices.reshape(batch, 1, *([1] * (intermediate.ndim - 2)))
            selected = mx.take_along_axis(intermediate, indices, axis=1).squeeze(1)
            final_rows = (keep_arr == total).reshape(batch, *([1] * (final.ndim - 1)))
            selected = mx.where(final_rows, final, selected)
        if any(length == 0 for length in lengths):
            if initial is None:
                initial = mx.zeros_like(final)
            initial_rows = (keep_arr == 0).reshape(batch, *([1] * (final.ndim - 1)))
            selected = mx.where(initial_rows, initial, selected)
        return selected

    @staticmethod
    def _select_speculative_window(
        record: tuple[Any, ...], lengths: list[int]
    ) -> mx.array:
        _, source, width = record
        if len(set(lengths)) == 1:
            keep = lengths[0]
            return mx.contiguous(source[:, keep : keep + width])
        positions = mx.array(lengths, dtype=mx.int32)[:, None] + mx.arange(width)
        positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
        return mx.take_along_axis(source, positions, axis=1)

    def _invalidate_derived_metadata(self) -> None:
        self.metadata_revision += 1

    def _restore_speculative_metadata(
        self, lengths: list[int], initial_metadata: tuple[Any, ...]
    ) -> None:
        left_padding, left_advance, valid_lengths, lengths_advance = initial_metadata
        if len(set(lengths)) == 1:
            keep = lengths[0]
            self._left_padding = left_padding
            self._left_padding_advance = left_advance + (
                keep if left_padding is not None else 0
            )
            self._lengths = valid_lengths
            self._lengths_advance = lengths_advance + (
                keep if valid_lengths is not None else 0
            )
        else:
            keep_arr = mx.array(lengths, dtype=mx.int32)
            self._left_padding = (
                None if left_padding is None else left_padding - left_advance - keep_arr
            )
            self._left_padding_advance = 0
            self._lengths = (
                None
                if valid_lengths is None
                else valid_lengths - lengths_advance - keep_arr
            )
            self._lengths_advance = 0
        self._invalidate_derived_metadata()

    def validate_speculation(
        self, lengths: Any, generation: Optional[int] = None
    ) -> tuple[dict[str, Any], list[int]]:
        transaction = self._speculation
        if transaction is None:
            raise RuntimeError("No speculative cache transaction is active.")
        if generation is not None and generation != transaction["generation"]:
            raise RuntimeError("Attempted to commit a stale cache transaction.")
        total = int(transaction["length"])
        norm_lengths = _speculative_lengths(lengths, self.batch_size, total)
        records = transaction["records"]
        initial_state = transaction["initial_state"]
        missing = [
            index
            for index, (initial, current) in enumerate(zip(initial_state, self.cache))
            if initial is not current and index not in records
        ]
        if missing:
            raise RuntimeError(
                "Speculative cache state changed without temporal records for "
                f"slots {missing}."
            )
        if any(self._recorded_length(index) != total for index in records):
            raise RuntimeError("Temporal cache history does not cover the full window.")
        return transaction, norm_lengths

    def commit_speculation(
        self, lengths: Any, generation: Optional[int] = None
    ) -> None:
        transaction, norm_lengths = self.validate_speculation(lengths, generation)
        total = int(transaction["length"])
        initial_state = transaction["initial_state"]
        for index, record in transaction["records"].items():
            if record[0] == "states":
                self.cache[index] = self._select_speculative_states(
                    record, initial_state[index], norm_lengths, total
                )
            else:
                self.cache[index] = self._select_speculative_window(record, norm_lengths)
        self._restore_speculative_metadata(norm_lengths, transaction["initial_metadata"])
        self._speculation = None

    def abort_speculation(self, generation: Optional[int] = None) -> None:
        transaction = self._speculation
        if transaction is None:
            return
        if generation is not None and generation != transaction["generation"]:
            raise RuntimeError("Attempted to abort a stale cache transaction.")
        self.cache = transaction["initial_state"]
        (
            self._left_padding,
            self._left_padding_advance,
            self._lengths,
            self._lengths_advance,
        ) = transaction["initial_metadata"]
        self._invalidate_derived_metadata()
        self._speculation = None

    @property
    def state(self) -> list[Optional[mx.array]]:
        return self.cache

    @state.setter
    def state(self, v: list[Optional[mx.array]]) -> None:
        self.cache = v

    def prefix_cache_snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "meta_state": self.meta_state,
            "left_padding": self.left_padding,
            "lengths": self.lengths,
        }

    def prefix_cache_restore(self, snapshot: dict[str, Any]) -> None:
        super().prefix_cache_restore(snapshot)
        self.left_padding = snapshot.get("left_padding")
        self.lengths = snapshot.get("lengths")

    def prepare(self, lengths: Any = None, **kwargs: Any) -> None:
        del kwargs
        self.lengths = mx.array(lengths) if lengths is not None else None

    def finalize(self) -> None:
        self.lengths = None
        self.left_padding = None

    def advance(self, n: int) -> None:
        if self._lengths is not None:
            self._lengths_advance += n
        if self._left_padding is not None:
            self._left_padding_advance += n

    def make_mask(self, n: int) -> Optional[mx.array]:
        mask: Optional[mx.array] = None
        if self.left_padding is not None:
            pos = mx.arange(n)
            mask = pos >= self.left_padding[:, None]
        if self.lengths is not None:
            pos = mx.arange(n)
            in_length = pos < self.lengths[:, None]
            mask = in_length if mask is None else (mask & in_length)
        return mask

    def empty(self) -> bool:
        return all(state is None for state in self.cache)

    @property
    def nbytes(self) -> int:
        arrays = {id(c): c for c in self.cache if isinstance(c, mx.array)}
        if self._speculation is not None:
            for value in self._speculation["initial_state"]:
                if isinstance(value, mx.array):
                    arrays[id(value)] = value
            for record in self._speculation["records"].values():
                for value in record[1:]:
                    if isinstance(value, mx.array):
                        arrays[id(value)] = value
        return int(sum(array.nbytes for array in arrays.values()))


class CacheList(_BaseCache):
    cache_kind = "cache_list"

    def __init__(self, *caches: Any) -> None:
        self.caches = caches

    def is_recurrent_cache(self) -> bool:
        return any(
            bool(ch.is_recurrent_cache())
            if callable(getattr(ch, "is_recurrent_cache", None))
            else False
            for ch in self.caches
        )

    def is_rotating_cache(self) -> bool:
        return any(
            bool(ch.is_rotating_cache())
            if callable(getattr(ch, "is_rotating_cache", None))
            else False
            for ch in self.caches
        )

    def supports_prefix_snapshot(self) -> bool:
        return bool(self.caches) and all(
            bool(ch.supports_prefix_snapshot())
            if callable(getattr(ch, "supports_prefix_snapshot", None))
            else False
            for ch in self.caches
        )

    def will_evict_on_append(self, incoming: int, target_len: int) -> Optional[int]:
        for ch in self.caches:
            fn = getattr(ch, "will_evict_on_append", None)
            if callable(fn):
                drop = fn(incoming, target_len)
                if drop is not None:
                    return int(drop)
        return None

    def to_buffered_rotating(self, buffer_size: int) -> Any:
        self.caches = tuple(
            ch.to_buffered_rotating(buffer_size)
            if callable(getattr(ch, "to_buffered_rotating", None))
            else ch
            for ch in self.caches
        )
        return self

    def min_rotating_window(self) -> Optional[int]:
        smallest: Optional[int] = None
        for ch in self.caches:
            fn = getattr(ch, "min_rotating_window", None)
            ms = fn() if callable(fn) else getattr(ch, "max_size", None)
            if isinstance(ms, int) and ms > 0:
                smallest = ms if smallest is None else min(smallest, ms)
        return smallest

    def leaf_offsets(self) -> tuple[int, ...]:
        out: list[int] = []
        for ch in self.caches:
            fn = getattr(ch, "leaf_offsets", None)
            if callable(fn):
                out.extend(fn())
            else:
                off = getattr(ch, "offset", None)
                if isinstance(off, int):
                    out.append(off)
        return tuple(out)

    def __getitem__(self, idx: int) -> Any:
        return self.caches[idx]

    def is_trimmable(self) -> bool:
        return all(c.is_trimmable() for c in self.caches)

    def trim(self, n: int) -> int:
        m = 0
        for c in self.caches:
            m = c.trim(n)
        return m

    @property
    def state(self) -> list[Any]:
        return [c.state for c in self.caches]

    @state.setter
    def state(self, v: list[Any]) -> None:
        for c, s in zip(self.caches, v):
            c.state = s

    @property
    def meta_state(self) -> tuple[list[str], list[Any]]:
        return (
            [type(c).__name__ for c in self.caches],
            [c.meta_state for c in self.caches],
        )

    @meta_state.setter
    def meta_state(self, v: tuple[list[str], list[Any]]) -> None:
        for c, m in zip(self.caches, v[1]):
            c.meta_state = m

    def size(self) -> int:
        return max((c.size() for c in self.caches), default=0)

    def empty(self) -> bool:
        return not self.caches or self.caches[0].empty()

    @property
    def nbytes(self) -> int:
        return int(sum(c.nbytes for c in self.caches))

    @classmethod
    def from_state(cls, state: Any, meta_state: Any) -> "CacheList":
        obj = cls.__new__(cls)
        obj.caches = tuple(
            globals()[c_name].from_state(s, m)
            for s, c_name, m in zip(state, *meta_state)
        )
        return obj


def _append_indexer_positions(
    cached: Optional[mx.array], position_ids: mx.array
) -> mx.array:
    if cached is None:
        return position_ids
    if cached.ndim == 3 and position_ids.ndim == 2:
        position_ids = mx.broadcast_to(
            position_ids[None], (cached.shape[0], *position_ids.shape)
        )
    elif cached.ndim == 2 and position_ids.ndim == 3:
        cached = mx.broadcast_to(cached[None], (position_ids.shape[0], *cached.shape))
    elif cached.ndim != position_ids.ndim:
        raise ValueError(
            "QSA position IDs must be 2-D text positions or 3-D MRoPE positions, "
            f"got cached={cached.shape} and current={position_ids.shape}."
        )
    return mx.concatenate([cached, position_ids], axis=-1)


class QSAKVCache(KVCache):
    """``B=1`` KV cache carrying raw QSA indexer keys and pooled summaries.

    ``trim()`` natively preserves already-pooled complete indexer blocks strictly
    below ``offset // index_block_ratio`` so partial speculative rejections never
    re-pool or re-RoPE historical blocks.
    """

    cache_kind = "qsa_kv"
    preserve_auxiliary_kv_state = True

    def __init__(self) -> None:
        super().__init__()
        self.index_keys: Optional[mx.array] = None
        self.index_position_ids: Optional[mx.array] = None
        self.index_block_keys: Optional[mx.array] = None
        self.index_block_ratio: Optional[int] = None

    def update_indexer(
        self, keys: mx.array, position_ids: mx.array
    ) -> tuple[mx.array, mx.array]:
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
    def state(self) -> tuple[Any, ...]:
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
    def state(self, value: tuple[Any, ...]) -> None:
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
        self.offset = 0 if self.keys is None else int(self.keys.shape[2])

    def clear_index_blocks(self) -> None:
        self.index_block_keys = None
        self.index_block_ratio = None

    def trim(self, n: int) -> int:
        prev_blocks = self.index_block_keys
        prev_ratio = self.index_block_ratio
        n = min(self.offset, int(n))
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

    def to_quantized(
        self, group_size: int = 64, bits: int = 4
    ) -> "QSAQuantizedKVCache":
        quant_cache = QSAQuantizedKVCache(group_size=group_size, bits=bits)
        if self.keys is not None and self.values is not None and self.offset > 0:
            end = int(self.offset)
            quant_cache.keys = mx.quantize(
                self.keys[..., :end, :], group_size=group_size, bits=bits
            )
            quant_cache.values = mx.quantize(
                self.values[..., :end, :], group_size=group_size, bits=bits
            )
            quant_cache.offset = end
            if self.index_keys is not None:
                quant_cache.index_keys = self.index_keys[:, :end]
            if self.index_position_ids is not None:
                quant_cache.index_position_ids = self.index_position_ids[..., :end]
            if (
                self.index_block_keys is not None
                and self.index_block_ratio is not None
                and int(self.index_block_ratio) > 0
            ):
                valid_blocks = min(
                    int(self.index_block_keys.shape[2]),
                    end // int(self.index_block_ratio),
                )
                if valid_blocks > 0:
                    quant_cache.index_block_keys = self.index_block_keys[
                        :, :, :valid_blocks, :
                    ]
                    quant_cache.index_block_ratio = int(self.index_block_ratio)
        return quant_cache

    @property
    def nbytes(self) -> int:
        size = super().nbytes
        if self.index_keys is not None:
            size += int(self.index_keys.nbytes)
        if self.index_position_ids is not None:
            size += int(self.index_position_ids.nbytes)
        if self.index_block_keys is not None:
            size += int(self.index_block_keys.nbytes)
        return size


class QSAQuantizedKVCache(QuantizedKVCache):
    """``B=1`` affine-quantized QSA KV cache retaining float sparse-indexer state."""

    cache_kind = "qsa_kv"
    preserve_auxiliary_kv_state = True
    step = 1024

    def __init__(self, group_size: int = 64, bits: int = 8) -> None:
        super().__init__(group_size=group_size, bits=bits)
        self.index_keys: Optional[mx.array] = None
        self.index_position_ids: Optional[mx.array] = None
        self.index_block_keys: Optional[mx.array] = None
        self.index_block_ratio: Optional[int] = None

    def supports_prefix_snapshot(self) -> bool:
        return True

    def update_indexer(
        self, keys: mx.array, position_ids: mx.array
    ) -> tuple[mx.array, mx.array]:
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
    def state(self) -> tuple[Any, ...]:
        kv_k, kv_v = (None, None) if self.keys is None else super().state
        return (
            kv_k,
            kv_v,
            self.index_keys,
            self.index_position_ids,
            self.index_block_keys,
            self.index_block_ratio,
        )

    @state.setter
    def state(self, value: tuple[Any, ...]) -> None:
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
        self.offset = 0 if self.keys is None else int(self.keys[0].shape[2])

    def clear_index_blocks(self) -> None:
        self.index_block_keys = None
        self.index_block_ratio = None

    def trim(self, n: int) -> int:
        prev_blocks = self.index_block_keys
        prev_ratio = self.index_block_ratio
        n = super().trim(n)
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
            size += int(self.index_keys.nbytes)
        if self.index_position_ids is not None:
            size += int(self.index_position_ids.nbytes)
        if self.index_block_keys is not None:
            size += int(self.index_block_keys.nbytes)
        return size


def get_qsa_kv_cache_class() -> type:
    return QSAKVCache


def get_qsa_quantized_kv_cache_class() -> type:
    return QSAQuantizedKVCache


def cache_classes() -> tuple[type, type, type, type, type]:
    return KVCache, RotatingKVCache, BufferedRotatingKVCache, ArraysCache, CacheList


def cache_kind_of(cache: Any) -> Optional[str]:
    """Return declarative ``cache_kind`` for ``cache`` when exposed, else ``None``."""
    kind = getattr(cache, "cache_kind", None)
    return str(kind) if isinstance(kind, str) and kind else None


def min_rotating_window(prompt_cache: Iterable[Any]) -> Optional[int]:
    """Smallest rotating window ``max_size`` across ``prompt_cache``, or ``None``."""
    smallest: Optional[int] = None
    for entry in prompt_cache:
        if entry is None:
            continue
        fn = getattr(entry, "min_rotating_window", None)
        if callable(fn):
            ms = fn()
            if isinstance(ms, int) and ms > 0:
                smallest = ms if smallest is None else min(smallest, ms)
            continue
        sublayers = getattr(entry, "caches", None)
        leaves = sublayers if isinstance(sublayers, (list, tuple)) else (entry,)
        for leaf in leaves:
            ms = getattr(leaf, "max_size", None)
            if isinstance(ms, int) and ms > 0:
                smallest = ms if smallest is None else min(smallest, ms)
    return smallest


def uniform_cache_offset(prompt_cache: Iterable[Any]) -> Optional[int]:
    """Return the shared integer offset across all layers, or ``None`` on mismatch."""
    offsets: list[int] = []
    for entry in prompt_cache:
        if entry is None:
            continue
        fn = getattr(entry, "leaf_offsets", None)
        if callable(fn):
            offsets.extend(fn())
            continue
        sublayers = getattr(entry, "caches", None)
        if isinstance(sublayers, (list, tuple)):
            nested = uniform_cache_offset(sublayers)
            if nested is None:
                return None
            offsets.append(nested)
            continue
        off = getattr(entry, "offset", None)
        if isinstance(off, int):
            offsets.append(off)
    if not offsets:
        return None
    first = offsets[0]
    return first if all(o == first for o in offsets) else None


def ensure_buffered_rotating_caches(
    prompt_cache: list[Any],
    buffer_size: int,
    *,
    upstream_rotating_cls: Optional[type] = None,
    upstream_buffered_cls: Optional[type] = None,
    upstream_cache_list_cls: Optional[type] = None,
) -> None:
    """Convert zero-keep rotating caches in place to buffered rotating caches."""

    def _convert(entry: Any) -> Any:
        if entry is None:
            return entry
        fn = getattr(entry, "to_buffered_rotating", None)
        if callable(fn):
            return fn(buffer_size)
        t = type(entry)
        if upstream_cache_list_cls is not None and t is upstream_cache_list_cls:
            entry.caches = tuple(_convert(ch) for ch in entry.caches)
            return entry
        if upstream_buffered_cls is not None and t is upstream_buffered_cls:
            entry.buffer_size = max(int(entry.buffer_size), int(buffer_size))
            return entry
        if (
            upstream_rotating_cls is not None
            and t is upstream_rotating_cls
            and upstream_buffered_cls is not None
            and int(getattr(entry, "keep", 0) or 0) == 0
        ):
            if entry.keys is None:
                return upstream_buffered_cls(
                    entry.max_size, keep=0, buffer_size=buffer_size
                )
            return upstream_buffered_cls.from_cache(entry, buffer_size=buffer_size)
        return entry

    for idx, entry in enumerate(prompt_cache):
        prompt_cache[idx] = _convert(entry)


def make_kv_cache() -> KVCache:
    return KVCache()


def make_quantized_kv_cache(group_size: int = 64, bits: int = 8) -> QuantizedKVCache:
    return QuantizedKVCache(group_size=group_size, bits=bits)


def make_arrays_cache(size: int) -> ArraysCache:
    return ArraysCache(size=size)


def make_rotating_kv_cache(max_size: int, keep: int = 0) -> RotatingKVCache:
    return RotatingKVCache(max_size=max_size, keep=keep)


def make_buffered_rotating_kv_cache(
    max_size: int, buffer_size: int = 64
) -> BufferedRotatingKVCache:
    return BufferedRotatingKVCache(max_size=max_size, buffer_size=buffer_size)


def make_qsa_kv_cache(
    kv_bits: Optional[int] = None,
    kv_group_size: int = 64,
) -> QSAKVCache | QSAQuantizedKVCache:
    if kv_bits is not None:
        return QSAQuantizedKVCache(group_size=int(kv_group_size), bits=int(kv_bits))
    return QSAKVCache()


def make_prompt_cache(
    model: nn.Module, max_kv_size: Optional[int] = None
) -> list[Any]:
    if hasattr(model, "make_cache") and not (
        max_kv_size is not None
        and getattr(model, "supports_rotating_kv_cache", False) is True
    ):
        return list(model.make_cache())
    num_layers = len(model.layers)
    if max_kv_size is not None:
        if max_kv_size < 1:
            raise ValueError("max_kv_size must be positive")
        keep = min(4, max_kv_size - 1)
        return [
            RotatingKVCache(max_size=max_kv_size, keep=keep) for _ in range(num_layers)
        ]
    return [KVCache() for _ in range(num_layers)]


# ---------------------------------------------------------------------------
# Speculative cache transactions (native + upstream duck-typed)
# ---------------------------------------------------------------------------


def _is_cache_list(cache: Any) -> bool:
    return isinstance(cache, CacheList) or (
        type(cache).__name__ == "CacheList"
        and isinstance(getattr(cache, "caches", None), (list, tuple))
    )


def _is_rotating_cache(cache: Any) -> bool:
    if isinstance(cache, RotatingKVCache):
        return True
    return type(cache).__name__ in (
        "RotatingKVCache",
        "BufferedRotatingKVCache",
        "BatchRotatingKVCache",
    )


def _is_buffered_rotating_cache(cache: Any) -> bool:
    return isinstance(cache, BufferedRotatingKVCache) or (
        type(cache).__name__ == "BufferedRotatingKVCache"
    )


def iter_leaf_caches(caches: Iterable[Any]):
    """Yield non-container caches from a possibly nested cache sequence."""
    for cache in caches:
        if cache is None:
            continue
        if _is_cache_list(cache):
            yield from iter_leaf_caches(cache.caches)
        else:
            yield cache


class _RotatingCacheTransaction:
    """Record incoming KV while rotating caches keep their native layout.

    Fast-paths non-compacted ``BufferedRotatingKVCache`` commits with O(1)
    ``trim()``; falls back to full restore + prefix replay whenever compaction
    occurred or the cache rotated in place.
    """

    def __init__(self, cache: Any) -> None:
        self.cache = cache
        self.update = cache.update_and_fetch
        if isinstance(self.update, _RotatingCacheTransaction):
            raise RuntimeError("A rotating cache transaction is already active.")
        self.original = {
            name: mx.array(value) if isinstance(value, mx.array) else value
            for name, value in cache.__dict__.items()
        }
        self.updates: list[tuple[mx.array, mx.array]] = []
        cache.update_and_fetch = self

    def __call__(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        self.updates.append((mx.array(keys), mx.array(values)))
        return self.update(keys, values)

    def _restore_update_attr(self) -> None:
        if "update_and_fetch" in self.original:
            self.cache.update_and_fetch = self.original["update_and_fetch"]
        else:
            self.cache.__dict__.pop("update_and_fetch", None)

    def abort(self) -> None:
        self.cache.__dict__.clear()
        self.cache.__dict__.update(self.original)
        self.updates.clear()

    def validate(self, lengths: list[int]) -> None:
        if (
            len(set(lengths)) > 1
            and type(self.cache).__name__ != "BatchRotatingKVCache"
        ):
            raise RuntimeError("This rotating cache requires uniform acceptance.")

    def commit(self, lengths: list[int], length: int) -> None:
        cache = self.cache
        if all(value == length for value in lengths):
            self._restore_update_attr()
            self.updates.clear()
            return

        # O(1) trim fast path for uncompacted BufferedRotatingKVCache (B=1).
        if (
            len(set(lengths)) == 1
            and _is_buffered_rotating_cache(cache)
            and int(getattr(cache, "keep", 0) or 0) == 0
            and getattr(cache, "start_position", None)
            == self.original.get("start_position")
            and int(cache.offset) - int(self.original.get("offset", 0)) == length
        ):
            keep = int(lengths[0])
            drop = length - keep
            if drop > 0:
                cache.trim(drop)
            self._restore_update_attr()
            self.updates.clear()
            return

        updates = self.updates[:]
        self.abort()
        keep = max(lengths)
        ragged = len(set(lengths)) > 1
        if ragged:
            cache.prepare(
                lengths=lengths,
                right_padding=[keep - value for value in lengths],
            )
        for keys, values in updates:
            count = min(keep, int(keys.shape[2]))
            if count:
                cache.update_and_fetch(keys[..., :count, :], values[..., :count, :])
                keep -= count
            if not keep:
                break
        if ragged:
            cache.finalize()
        self.updates.clear()


def _cache_position_reader(cache: Any):
    for name in ("offset", "_offset", "_idx"):
        if isinstance(getattr(cache, name, None), int):
            return lambda name=name: getattr(cache, name)
    size = getattr(cache, "size", None)
    return size if callable(size) and isinstance(size(), int) else None


def _trim_append_caches(
    caches: Iterable[Any],
    retained: list[int],
    block_size: int,
    transaction: Optional["SpeculativeCacheTransaction"] = None,
) -> None:
    max_retained = max(retained)
    trim = int(block_size) - max_retained
    right_padding = [max_retained - value for value in retained]
    has_ragged_tail = any(right_padding)

    actions = []
    for cache in caches:
        if transaction is not None and id(cache) in transaction._rotating:
            continue
        if getattr(cache, "is_speculating", False):
            continue
        trim_cache = getattr(cache, "trim", None)
        if not callable(trim_cache):
            raise RuntimeError(
                f"{type(cache).__name__} cannot roll back a speculative block."
            )
        cache_trim = trim
        if isinstance(transaction, SpeculativeCacheTransaction):
            advance = transaction.cache_advance(cache)
            if advance is not None:
                if advance == 0:
                    continue
                cache_trim = max(0, advance - max_retained)
                if has_ragged_tail and advance != int(block_size):
                    raise RuntimeError(
                        f"{type(cache).__name__} advanced by {advance} tokens "
                        f"during a {block_size}-token speculative block."
                    )

        right_trimmed = False
        if has_ragged_tail:
            prepare = getattr(cache, "prepare", None)
            finalize = getattr(cache, "finalize", None)
            if callable(getattr(cache, "trim_right", None)) or (
                getattr(cache, "keys", None) is not None
                and callable(prepare)
                and callable(finalize)
            ):
                right_trimmed = True
        if (
            has_ragged_tail
            and not right_trimmed
            and hasattr(cache, "_idx")
            and getattr(cache, "keys", None) is not None
        ):
            raise RuntimeError(
                "Batched speculative rollback requires uniform acceptance or "
                "a cache with per-row tail trimming; got "
                f"{type(cache).__name__}."
            )
        actions.append((cache, trim_cache, cache_trim, right_trimmed))

    for cache, trim_cache, cache_trim, right_trimmed in actions:
        if cache_trim > 0:
            trim_cache(cache_trim)
        if right_trimmed:
            if callable(getattr(cache, "trim_right", None)):
                cache.trim_right(right_padding)
            else:
                cache.prepare(right_padding=right_padding)
                cache.finalize()


class SpeculativeCacheTransaction:
    """A bounded transaction over temporal and append-only caches."""

    def __init__(
        self,
        entries: list[tuple[Any, int]],
        positions: dict[int, tuple[Any, Any, int]],
        caches: tuple[Any, ...],
        length: int,
    ) -> None:
        self.caches = tuple(caches)
        self.length = int(length)
        self._entries = entries
        self._positions = positions
        self._rotating: dict[int, _RotatingCacheTransaction] = {}
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def validate(self, lengths: list[int]) -> None:
        if not self._active:
            raise RuntimeError("Speculative cache transaction is no longer active.")
        for cache, generation in self._entries:
            cache.validate_speculation(lengths, generation)
        for transaction in self._rotating.values():
            transaction.validate(lengths)

    def __enter__(self) -> "SpeculativeCacheTransaction":
        return self

    def __exit__(self, *_: Any) -> None:
        self.abort()

    def commit(self, lengths: Any) -> None:
        if isinstance(lengths, int):
            batch = next((c.batch_size for c, _ in self._entries), 1)
            lengths = [lengths] * batch
        elif isinstance(lengths, mx.array):
            lengths = lengths.reshape(-1).tolist()
        norm_lengths = [int(value) for value in lengths]
        if not norm_lengths or any(
            value < 0 or value > self.length for value in norm_lengths
        ):
            raise ValueError(f"Commit lengths must be between 0 and {self.length}.")
        self.validate(norm_lengths)
        _trim_append_caches(self.caches, norm_lengths, self.length, self)
        for cache, generation in self._entries:
            cache.commit_speculation(norm_lengths, generation)
        for transaction in self._rotating.values():
            transaction.commit(norm_lengths, self.length)
        self._rotating.clear()
        self._active = False

    def abort(self) -> None:
        if not self._active:
            return
        for cache, generation in self._entries:
            cache.abort_speculation(generation)
        for transaction in self._rotating.values():
            transaction.abort()
        self._rotating.clear()
        for cache, read_position, initial in self._positions.values():
            advance = read_position() - initial
            if advance > 0:
                cache.trim(advance)
        self._active = False

    def cache_advance(self, cache: Any) -> Optional[int]:
        entry = self._positions.get(id(cache))
        if entry is None:
            return None
        return int(entry[1]() - entry[2])


def start_speculative_cache(
    caches: Iterable[Any],
    length: int,
    cache_types: Optional[tuple[type, ...]] = None,
) -> SpeculativeCacheTransaction:
    """Track append positions and start each capable temporal cache."""
    leaves = tuple({id(c): c for c in iter_leaf_caches(caches)}.values())
    entries: list[tuple[Any, int]] = []
    positions: dict[int, tuple[Any, Any, int]] = {}
    transaction = SpeculativeCacheTransaction(entries, positions, leaves, length)
    try:
        for cache in leaves:
            start = getattr(cache, "start_speculation", None)
            if callable(start) and (
                cache_types is None or isinstance(cache, cache_types)
            ):
                entries.append((cache, start(length)))
            elif _is_rotating_cache(cache):
                transaction._rotating[id(cache)] = _RotatingCacheTransaction(cache)
            else:
                read_position = _cache_position_reader(cache)
                if read_position is not None and callable(getattr(cache, "trim", None)):
                    positions[id(cache)] = (cache, read_position, read_position())
    except BaseException:
        transaction.abort()
        raise
    return transaction


def _is_transaction_like(state: Any) -> bool:
    return (
        state is not None
        and callable(getattr(state, "commit", None))
        and callable(getattr(state, "abort", None))
        and hasattr(state, "active")
    )


def rollback_speculative_cache(
    caches: Iterable[Any],
    transaction: Any,
    accepted: Any,
    block_size: int,
) -> int:
    """Commit accepted prefixes and rewind ordinary append-only caches."""
    if isinstance(accepted, int):
        accepted_values = [int(accepted)]
    elif isinstance(accepted, mx.array):
        accepted_values = [int(value) for value in accepted.reshape(-1).tolist()]
    else:
        accepted_values = [int(value) for value in accepted]

    retained = [value + 1 for value in accepted_values]
    if _is_transaction_like(transaction):
        transaction.commit(retained)
    else:
        _trim_append_caches(iter_leaf_caches(caches), retained, block_size)
    return max(accepted_values)


def abort_speculative_round(state: Any) -> None:
    """Release and restore an unfinished transaction (native or upstream)."""
    if _is_transaction_like(state):
        state.abort()


def commit_speculative_round(
    model: Any,
    caches: Iterable[Any],
    state: Any,
    accepted: Any,
    block_size: int,
) -> None:
    """Translate accepted draft counts once at the target boundary."""
    if isinstance(accepted, int):
        values = [int(accepted)]
    elif isinstance(accepted, mx.array):
        values = [int(v) for v in accepted.reshape(-1).tolist()]
    else:
        values = [int(v) for v in accepted]
    if _is_transaction_like(state):
        state.commit([value + 1 for value in values])
    elif any(value < block_size - 1 for value in values):
        model.rollback_speculative_cache(caches, state, accepted, block_size)


def _clone_cache_entry(entry: Any) -> Any:
    import copy

    if entry is None:
        return None
    if isinstance(entry, CacheList):
        cloned = CacheList(*(_clone_cache_entry(sub) for sub in entry.caches))
        if hasattr(entry, "meta_state"):
            cloned.meta_state = entry.meta_state
        return cloned
    if isinstance(entry, QSAKVCache):
        cloned = QSAKVCache()
        cloned.step = entry.step
        cloned.keys = mx.array(entry.keys) if entry.keys is not None else None
        cloned.values = mx.array(entry.values) if entry.values is not None else None
        cloned.offset = entry.offset
        if getattr(entry, "index_keys", None) is not None:
            cloned.index_keys = mx.array(entry.index_keys)
        if getattr(entry, "index_position_ids", None) is not None:
            cloned.index_position_ids = mx.array(entry.index_position_ids)
        if getattr(entry, "index_block_keys", None) is not None:
            cloned.index_block_keys = mx.array(entry.index_block_keys)
        cloned.index_block_ratio = getattr(entry, "index_block_ratio", None)
        return cloned
    if isinstance(entry, BufferedRotatingKVCache):
        cloned = BufferedRotatingKVCache(
            max_size=entry.max_size,
            keep=entry.keep,
            buffer_size=getattr(entry, "buffer_size", 0),
        )
        cloned.keys = mx.array(entry.keys) if entry.keys is not None else None
        cloned.values = mx.array(entry.values) if entry.values is not None else None
        cloned.offset = entry.offset
        cloned._idx = entry._idx
        cloned.start_position = entry.start_position
        if hasattr(entry, "rotated"):
            cloned.rotated = entry.rotated
        return cloned
    if isinstance(entry, RotatingKVCache):
        cloned = RotatingKVCache(max_size=entry.max_size, keep=entry.keep)
        cloned.keys = mx.array(entry.keys) if entry.keys is not None else None
        cloned.values = mx.array(entry.values) if entry.values is not None else None
        cloned.offset = entry.offset
        cloned._idx = entry._idx
        if hasattr(entry, "rotated"):
            cloned.rotated = entry.rotated
        return cloned
    if isinstance(entry, KVCache):
        cloned = KVCache()
        cloned.keys = mx.array(entry.keys) if entry.keys is not None else None
        cloned.values = mx.array(entry.values) if entry.values is not None else None
        cloned.offset = entry.offset
        return cloned
    if isinstance(entry, QSAQuantizedKVCache):
        cloned = QSAQuantizedKVCache(group_size=entry.group_size, bits=entry.bits)
        cloned.step = entry.step
        cloned.keys = tree_map(mx.array, entry.keys) if entry.keys is not None else None
        cloned.values = (
            tree_map(mx.array, entry.values) if entry.values is not None else None
        )
        cloned.offset = entry.offset
        if getattr(entry, "index_keys", None) is not None:
            cloned.index_keys = mx.array(entry.index_keys)
        if getattr(entry, "index_position_ids", None) is not None:
            cloned.index_position_ids = mx.array(entry.index_position_ids)
        if getattr(entry, "index_block_keys", None) is not None:
            cloned.index_block_keys = mx.array(entry.index_block_keys)
        cloned.index_block_ratio = getattr(entry, "index_block_ratio", None)
        return cloned
    if isinstance(entry, QuantizedKVCache):
        cloned = QuantizedKVCache(group_size=entry.group_size, bits=entry.bits)
        cloned.keys = tree_map(mx.array, entry.keys) if entry.keys is not None else None
        cloned.values = (
            tree_map(mx.array, entry.values) if entry.values is not None else None
        )
        cloned.offset = entry.offset
        return cloned
    if isinstance(entry, ArraysCache):
        cloned = ArraysCache(len(entry.cache))
        cloned.cache = [mx.array(x) if x is not None else None for x in entry.cache]
        if hasattr(entry, "offset"):
            cloned.offset = entry.offset
        if getattr(entry, "left_padding", None) is not None:
            cloned.left_padding = (
                mx.array(entry.left_padding)
                if isinstance(entry.left_padding, mx.array)
                else copy.deepcopy(entry.left_padding)
            )
        if getattr(entry, "lengths", None) is not None:
            cloned.lengths = (
                mx.array(entry.lengths)
                if isinstance(entry.lengths, mx.array)
                else copy.deepcopy(entry.lengths)
            )
        return cloned
    if hasattr(entry, "state") and hasattr(entry, "meta_state"):
        cloned = copy.copy(entry)
        cloned.state = tree_map(
            lambda x: mx.array(x) if isinstance(x, mx.array) else x, entry.state
        )
        cloned.meta_state = entry.meta_state
        return cloned
    return copy.deepcopy(entry)


def clone_prompt_cache(cache: Iterable[Any]) -> list[Any]:
    """Deep-clone a per-layer prompt cache list for snapshot storage."""
    return [_clone_cache_entry(entry) for entry in cache]


def _tile_batch_array(arr: mx.array, batch_size: int, *, axis: int = 0) -> mx.array:
    if int(arr.shape[axis]) != 1:
        raise ValueError(
            f"fork_cache expects singleton batch axis={axis}, got shape {tuple(arr.shape)}."
        )
    if batch_size == 1:
        return mx.contiguous(arr)
    return mx.contiguous(mx.repeat(arr, batch_size, axis=axis))


def _collect_mx_arrays(value: Any, out: list[mx.array]) -> None:
    if isinstance(value, mx.array):
        out.append(value)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _collect_mx_arrays(item, out)


SHARED_PREFIX_MIN_SAVED_KV_TOKENS = 4096


class ForkedPrefixKVCache(_BaseCache):
    """Immutable ``[1, Hkv, P_eff, D]`` shared prefix plus mutable ``[B, Hkv, S, D]`` suffix."""

    cache_kind = "forked_prefix_kv"
    step = 64

    def __init__(
        self,
        prefix_keys: mx.array,
        prefix_values: mx.array,
        *,
        batch_size: int,
        offset: int,
        max_size: Optional[int] = None,
    ) -> None:
        self.prefix_keys: Optional[mx.array] = prefix_keys
        self.prefix_values: Optional[mx.array] = prefix_values
        self.batch_size: int = int(batch_size)
        self.offset: int = int(offset)
        self.max_size: Optional[int] = int(max_size) if max_size is not None else None
        self.suffix_keys: Optional[mx.array] = None
        self.suffix_values: Optional[mx.array] = None
        self.suffix_len: int = 0

    def is_rotating_cache(self) -> bool:
        return self.max_size is not None

    def min_rotating_window(self) -> Optional[int]:
        return self.max_size

    @property
    def state(self):
        return (
            self.prefix_keys,
            self.prefix_values,
            self.suffix_keys,
            self.suffix_values,
        )

    def size(self) -> int:
        pre = int(self.prefix_keys.shape[2]) if self.prefix_keys is not None else 0
        total = pre + self.suffix_len
        return min(total, self.max_size) if self.max_size is not None else total

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        from .kernels.prefix_sdpa import SharedPrefixKV

        b, n_kv_heads, n_new, k_dim = (int(x) for x in keys.shape)
        v_dim = int(values.shape[-1])
        prev = self.suffix_len
        if self.suffix_keys is None or (prev + n_new) > int(self.suffix_keys.shape[2]):
            new_steps = ((n_new + self.step - 1) // self.step) * self.step
            k_shape = (b, n_kv_heads, new_steps, k_dim)
            v_shape = (b, n_kv_heads, new_steps, v_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            new_v = mx.zeros(v_shape, values.dtype)
            if self.suffix_keys is not None and self.suffix_values is not None:
                self.suffix_keys = mx.concatenate([self.suffix_keys, new_k], axis=2)
                self.suffix_values = mx.concatenate([self.suffix_values, new_v], axis=2)
            else:
                self.suffix_keys = new_k
                self.suffix_values = new_v
        self.suffix_keys[..., prev : prev + n_new, :] = keys
        self.suffix_values[..., prev : prev + n_new, :] = values
        self.suffix_len = prev + n_new
        self.offset += n_new

        if self.max_size is not None:
            rem_pre = max(0, self.max_size - self.suffix_len)
            if rem_pre == 0 or self.prefix_keys is None or self.prefix_values is None:
                self.prefix_keys = None
                self.prefix_values = None
                if self.suffix_len > self.max_size + self.step:
                    keep = self.max_size
                    cap = ((keep + self.step - 1) // self.step) * self.step
                    new_k = mx.zeros((b, n_kv_heads, cap, k_dim), keys.dtype)
                    new_v = mx.zeros((b, n_kv_heads, cap, v_dim), values.dtype)
                    new_k[..., :keep, :] = self.suffix_keys[..., self.suffix_len - keep : self.suffix_len, :]
                    new_v[..., :keep, :] = self.suffix_values[..., self.suffix_len - keep : self.suffix_len, :]
                    self.suffix_keys = new_k
                    self.suffix_values = new_v
                    self.suffix_len = keep
                start = max(0, self.suffix_len - self.max_size)
                return (
                    self.suffix_keys[..., start : self.suffix_len, :],
                    self.suffix_values[..., start : self.suffix_len, :],
                )
            active_pk = self.prefix_keys[..., -rem_pre:, :]
            active_pv = self.prefix_values[..., -rem_pre:, :]
            suf_k = self.suffix_keys[..., : self.suffix_len, :]
            suf_v = self.suffix_values[..., : self.suffix_len, :]
            if n_new == 1:
                pre_cap = int(self.prefix_keys.shape[2])
                pre_start = max(0, pre_cap - rem_pre)
                return (
                    SharedPrefixKV(
                        active_pk,
                        suf_k,
                        prefix_buf=self.prefix_keys,
                        prefix_start=pre_start,
                        suffix_buf=self.suffix_keys,
                    ),
                    SharedPrefixKV(
                        active_pv,
                        suf_v,
                        prefix_buf=self.prefix_values,
                        prefix_start=pre_start,
                        suffix_buf=self.suffix_values,
                    ),
                )
            return (
                mx.concatenate([mx.broadcast_to(active_pk, (b, *active_pk.shape[1:])), suf_k], axis=2),
                mx.concatenate([mx.broadcast_to(active_pv, (b, *active_pv.shape[1:])), suf_v], axis=2),
            )

        suf_k = self.suffix_keys[..., : self.suffix_len, :]
        suf_v = self.suffix_values[..., : self.suffix_len, :]
        if self.prefix_keys is None or self.prefix_values is None:
            return suf_k, suf_v
        if n_new == 1:
            return (
                SharedPrefixKV(
                    self.prefix_keys,
                    suf_k,
                    prefix_buf=self.prefix_keys,
                    prefix_start=0,
                    suffix_buf=self.suffix_keys,
                ),
                SharedPrefixKV(
                    self.prefix_values,
                    suf_v,
                    prefix_buf=self.prefix_values,
                    prefix_start=0,
                    suffix_buf=self.suffix_values,
                ),
            )
        return (
            mx.concatenate(
                [mx.broadcast_to(self.prefix_keys, (b, *self.prefix_keys.shape[1:])), suf_k],
                axis=2,
            ),
            mx.concatenate(
                [mx.broadcast_to(self.prefix_values, (b, *self.prefix_values.shape[1:])), suf_v],
                axis=2,
            ),
        )


def _fork_cache_entry(
    entry: Any,
    batch_size: int,
    eval_buf: list[mx.array],
    *,
    shared_prefix: bool = False,
    min_saved_kv_tokens: int = SHARED_PREFIX_MIN_SAVED_KV_TOKENS,
) -> Any:
    if entry is None:
        return None
    if isinstance(entry, CacheList):
        cloned = CacheList(
            *(
                _fork_cache_entry(
                    sub,
                    batch_size,
                    eval_buf,
                    shared_prefix=shared_prefix,
                    min_saved_kv_tokens=min_saved_kv_tokens,
                )
                for sub in entry.caches
            )
        )
        return cloned
    if type(entry) is QSAKVCache:
        cloned = QSAKVCache()
        cloned.step = entry.step
        cloned.offset = entry.offset
        if entry.keys is not None:
            cloned.keys = _tile_batch_array(entry.keys, batch_size, axis=0)
            eval_buf.append(cloned.keys)
        if entry.values is not None:
            cloned.values = _tile_batch_array(entry.values, batch_size, axis=0)
            eval_buf.append(cloned.values)
        if entry.index_keys is not None:
            cloned.index_keys = _tile_batch_array(entry.index_keys, batch_size, axis=0)
            eval_buf.append(cloned.index_keys)
        if entry.index_position_ids is not None:
            pos_axis = 1 if entry.index_position_ids.ndim == 3 else 0
            cloned.index_position_ids = _tile_batch_array(
                entry.index_position_ids, batch_size, axis=pos_axis
            )
            eval_buf.append(cloned.index_position_ids)
        if entry.index_block_keys is not None:
            cloned.index_block_keys = _tile_batch_array(
                entry.index_block_keys, batch_size, axis=0
            )
            eval_buf.append(cloned.index_block_keys)
        cloned.index_block_ratio = entry.index_block_ratio
        return cloned
    if type(entry) is BufferedRotatingKVCache:
        if (
            shared_prefix
            and batch_size >= 2
            and int(getattr(entry, "keep", 0) or 0) == 0
            and entry.keys is not None
            and entry.values is not None
            and int(entry.offset) > 0
        ):
            ok, ov, valid_len, _, _ = entry.chronological_kv()
            if ok is not None and ov is not None and valid_len > 0:
                p_eff = min(valid_len, max(0, int(entry.max_size) - 1))
                if p_eff > 0 and (batch_size - 1) * p_eff >= min_saved_kv_tokens:
                    pk = mx.contiguous(ok[..., valid_len - p_eff : valid_len, :])
                    pv = mx.contiguous(ov[..., valid_len - p_eff : valid_len, :])
                    eval_buf.extend([pk, pv])
                    return ForkedPrefixKVCache(
                        pk,
                        pv,
                        batch_size=batch_size,
                        offset=int(entry.offset),
                        max_size=int(entry.max_size),
                    )
        cloned = BufferedRotatingKVCache(
            max_size=entry.max_size,
            keep=entry.keep,
            buffer_size=getattr(entry, "buffer_size", 0),
        )
        if entry.keys is not None:
            cloned.keys = _tile_batch_array(entry.keys, batch_size, axis=0)
            eval_buf.append(cloned.keys)
        if entry.values is not None:
            cloned.values = _tile_batch_array(entry.values, batch_size, axis=0)
            eval_buf.append(cloned.values)
        cloned.offset = entry.offset
        cloned._idx = entry._idx
        cloned.start_position = entry.start_position
        if hasattr(entry, "rotated"):
            cloned.rotated = entry.rotated
        return cloned
    if type(entry) is RotatingKVCache:
        if (
            shared_prefix
            and batch_size >= 2
            and int(getattr(entry, "keep", 0) or 0) == 0
            and entry.keys is not None
            and entry.values is not None
            and int(entry.offset) > 0
        ):
            ok, ov, valid_len, _, _ = entry.chronological_kv()
            if ok is not None and ov is not None and valid_len > 0:
                p_eff = min(valid_len, max(0, int(entry.max_size) - 1))
                if p_eff > 0 and (batch_size - 1) * p_eff >= min_saved_kv_tokens:
                    pk = mx.contiguous(ok[..., valid_len - p_eff : valid_len, :])
                    pv = mx.contiguous(ov[..., valid_len - p_eff : valid_len, :])
                    eval_buf.extend([pk, pv])
                    return ForkedPrefixKVCache(
                        pk,
                        pv,
                        batch_size=batch_size,
                        offset=int(entry.offset),
                        max_size=int(entry.max_size),
                    )
        cloned = RotatingKVCache(max_size=entry.max_size, keep=entry.keep)
        if entry.keys is not None:
            cloned.keys = _tile_batch_array(entry.keys, batch_size, axis=0)
            eval_buf.append(cloned.keys)
        if entry.values is not None:
            cloned.values = _tile_batch_array(entry.values, batch_size, axis=0)
            eval_buf.append(cloned.values)
        cloned.offset = entry.offset
        cloned._idx = entry._idx
        if hasattr(entry, "rotated"):
            cloned.rotated = entry.rotated
        return cloned
    if type(entry) is KVCache:
        if (
            shared_prefix
            and batch_size >= 2
            and entry.keys is not None
            and entry.values is not None
            and int(entry.offset) > 0
            and (batch_size - 1) * int(entry.offset) >= min_saved_kv_tokens
        ):
            off = int(entry.offset)
            pk = mx.contiguous(entry.keys[..., :off, :])
            pv = mx.contiguous(entry.values[..., :off, :])
            eval_buf.extend([pk, pv])
            return ForkedPrefixKVCache(
                pk,
                pv,
                batch_size=batch_size,
                offset=off,
                max_size=None,
            )
        cloned = KVCache()
        if entry.keys is not None:
            cloned.keys = _tile_batch_array(entry.keys, batch_size, axis=0)
            eval_buf.append(cloned.keys)
        if entry.values is not None:
            cloned.values = _tile_batch_array(entry.values, batch_size, axis=0)
            eval_buf.append(cloned.values)
        cloned.offset = entry.offset
        return cloned
    if type(entry) is QSAQuantizedKVCache:
        cloned = QSAQuantizedKVCache(group_size=entry.group_size, bits=entry.bits)
        cloned.step = entry.step
        cloned.offset = entry.offset
        if entry.keys is not None:
            cloned.keys = tree_map(
                lambda x: _tile_batch_array(x, batch_size, axis=0), entry.keys
            )
            _collect_mx_arrays(cloned.keys, eval_buf)
        if entry.values is not None:
            cloned.values = tree_map(
                lambda x: _tile_batch_array(x, batch_size, axis=0), entry.values
            )
            _collect_mx_arrays(cloned.values, eval_buf)
        if entry.index_keys is not None:
            cloned.index_keys = _tile_batch_array(entry.index_keys, batch_size, axis=0)
            eval_buf.append(cloned.index_keys)
        if entry.index_position_ids is not None:
            pos_axis = 1 if entry.index_position_ids.ndim == 3 else 0
            cloned.index_position_ids = _tile_batch_array(
                entry.index_position_ids, batch_size, axis=pos_axis
            )
            eval_buf.append(cloned.index_position_ids)
        if entry.index_block_keys is not None:
            cloned.index_block_keys = _tile_batch_array(
                entry.index_block_keys, batch_size, axis=0
            )
            eval_buf.append(cloned.index_block_keys)
        cloned.index_block_ratio = entry.index_block_ratio
        return cloned
    if type(entry) is QuantizedKVCache:
        cloned = QuantizedKVCache(group_size=entry.group_size, bits=entry.bits)
        if entry.keys is not None:
            cloned.keys = tree_map(
                lambda x: _tile_batch_array(x, batch_size, axis=0), entry.keys
            )
            _collect_mx_arrays(cloned.keys, eval_buf)
        if entry.values is not None:
            cloned.values = tree_map(
                lambda x: _tile_batch_array(x, batch_size, axis=0), entry.values
            )
            _collect_mx_arrays(cloned.values, eval_buf)
        cloned.offset = entry.offset
        return cloned
    if type(entry) is ArraysCache:
        if entry.is_speculating:
            raise ValueError(
                "fork_cache cannot fork an ArraysCache with an active speculative transaction."
            )
        cloned = ArraysCache(len(entry.cache))
        cloned.cache = [
            _tile_batch_array(x, batch_size, axis=0) if x is not None else None
            for x in entry.cache
        ]
        for x in cloned.cache:
            if x is not None:
                eval_buf.append(x)
        if hasattr(entry, "offset"):
            cloned.offset = entry.offset
        if getattr(entry, "left_padding", None) is not None:
            lp = entry.left_padding
            cloned.left_padding = (
                _tile_batch_array(lp, batch_size, axis=0)
                if isinstance(lp, mx.array)
                else ([lp[0]] * batch_size if len(lp) > 0 else [])
            )
            if isinstance(cloned.left_padding, mx.array):
                eval_buf.append(cloned.left_padding)
        if getattr(entry, "lengths", None) is not None:
            ln = entry.lengths
            cloned.lengths = (
                _tile_batch_array(ln, batch_size, axis=0)
                if isinstance(ln, mx.array)
                else ([ln[0]] * batch_size if len(ln) > 0 else [])
            )
            if isinstance(cloned.lengths, mx.array):
                eval_buf.append(cloned.lengths)
        return cloned
    raise TypeError(f"fork_cache does not support cache type {type(entry).__name__}.")


def _take_batch_array(arr: mx.array, idx_arr: mx.array, *, axis: int = 0) -> mx.array:
    return mx.contiguous(mx.take(arr, idx_arr, axis=axis))


def _select_cache_entry_rows(
    entry: Any,
    indices: list[int],
    idx_arr: mx.array,
    eval_buf: list[mx.array],
) -> Any:
    if entry is None:
        return None
    if type(entry) is CacheList:
        entry.caches = [
            _select_cache_entry_rows(sub, indices, idx_arr, eval_buf)
            for sub in entry.caches
        ]
        return entry
    if type(entry) is QSAKVCache:
        if entry.keys is not None:
            entry.keys = _take_batch_array(entry.keys, idx_arr, axis=0)
            eval_buf.append(entry.keys)
        if entry.values is not None:
            entry.values = _take_batch_array(entry.values, idx_arr, axis=0)
            eval_buf.append(entry.values)
        if entry.index_keys is not None:
            entry.index_keys = _take_batch_array(entry.index_keys, idx_arr, axis=0)
            eval_buf.append(entry.index_keys)
        if entry.index_position_ids is not None:
            pos_axis = 1 if entry.index_position_ids.ndim == 3 else 0
            entry.index_position_ids = _take_batch_array(
                entry.index_position_ids, idx_arr, axis=pos_axis
            )
            eval_buf.append(entry.index_position_ids)
        if entry.index_block_keys is not None:
            entry.index_block_keys = _take_batch_array(
                entry.index_block_keys, idx_arr, axis=0
            )
            eval_buf.append(entry.index_block_keys)
        return entry
    if type(entry) is ForkedPrefixKVCache:
        entry.batch_size = len(indices)
        if entry.suffix_keys is not None:
            entry.suffix_keys = _take_batch_array(entry.suffix_keys, idx_arr, axis=0)
            eval_buf.append(entry.suffix_keys)
        if entry.suffix_values is not None:
            entry.suffix_values = _take_batch_array(entry.suffix_values, idx_arr, axis=0)
            eval_buf.append(entry.suffix_values)
        return entry
    if type(entry) in (BufferedRotatingKVCache, RotatingKVCache, KVCache):
        if entry.keys is not None:
            entry.keys = _take_batch_array(entry.keys, idx_arr, axis=0)
            eval_buf.append(entry.keys)
        if entry.values is not None:
            entry.values = _take_batch_array(entry.values, idx_arr, axis=0)
            eval_buf.append(entry.values)
        return entry
    if type(entry) is QSAQuantizedKVCache:
        if entry.keys is not None:
            entry.keys = tree_map(
                lambda x: _take_batch_array(x, idx_arr, axis=0), entry.keys
            )
            _collect_mx_arrays(entry.keys, eval_buf)
        if entry.values is not None:
            entry.values = tree_map(
                lambda x: _take_batch_array(x, idx_arr, axis=0), entry.values
            )
            _collect_mx_arrays(entry.values, eval_buf)
        if entry.index_keys is not None:
            entry.index_keys = _take_batch_array(entry.index_keys, idx_arr, axis=0)
            eval_buf.append(entry.index_keys)
        if entry.index_position_ids is not None:
            pos_axis = 1 if entry.index_position_ids.ndim == 3 else 0
            entry.index_position_ids = _take_batch_array(
                entry.index_position_ids, idx_arr, axis=pos_axis
            )
            eval_buf.append(entry.index_position_ids)
        if entry.index_block_keys is not None:
            entry.index_block_keys = _take_batch_array(
                entry.index_block_keys, idx_arr, axis=0
            )
            eval_buf.append(entry.index_block_keys)
        return entry
    if type(entry) is QuantizedKVCache:
        if entry.keys is not None:
            entry.keys = tree_map(
                lambda x: _take_batch_array(x, idx_arr, axis=0), entry.keys
            )
            _collect_mx_arrays(entry.keys, eval_buf)
        if entry.values is not None:
            entry.values = tree_map(
                lambda x: _take_batch_array(x, idx_arr, axis=0), entry.values
            )
            _collect_mx_arrays(entry.values, eval_buf)
        return entry
    if type(entry) is ArraysCache:
        entry.cache = [
            _take_batch_array(x, idx_arr, axis=0) if x is not None else None
            for x in entry.cache
        ]
        for x in entry.cache:
            if x is not None:
                eval_buf.append(x)
        if getattr(entry, "left_padding", None) is not None:
            lp = entry.left_padding
            if isinstance(lp, mx.array):
                entry.left_padding = _take_batch_array(lp, idx_arr, axis=0)
                eval_buf.append(entry.left_padding)
            elif len(lp) > 0:
                entry.left_padding = [lp[i] for i in indices]
        if getattr(entry, "lengths", None) is not None:
            ln = entry.lengths
            if isinstance(ln, mx.array):
                entry.lengths = _take_batch_array(ln, idx_arr, axis=0)
                eval_buf.append(entry.lengths)
            elif len(ln) > 0:
                entry.lengths = [ln[i] for i in indices]
        return entry
    raise TypeError(
        f"select_cache_rows does not support cache type {type(entry).__name__}."
    )


def select_cache_rows(
    prompt_cache: Iterable[Any],
    active_indices: Sequence[int],
) -> list[Any]:
    """Compact a batched prompt cache in-place to ``active_indices``."""
    indices = [int(i) for i in active_indices]
    if not indices:
        raise ValueError("select_cache_rows requires non-empty active_indices.")
    out = list(prompt_cache)
    idx_arr = mx.array(indices, dtype=mx.int32)
    for entry in out:
        eval_buf: list[mx.array] = []
        _select_cache_entry_rows(entry, indices, idx_arr, eval_buf)
        if eval_buf:
            mx.eval(*eval_buf)
    return out


def fork_cache(
    prompt_cache: Iterable[Any],
    batch_size: int,
    *,
    consume_donor: bool = False,
    shared_prefix: bool = False,
    min_saved_kv_tokens: int = SHARED_PREFIX_MIN_SAVED_KV_TOKENS,
) -> list[Any]:
    """Fork a singleton (``B=1``) prompt cache into a contiguous ``B=batch_size`` cache.

    Evaluates each layer immediately so lazy concat/repeat graphs cannot spike peak
    memory. With ``consume_donor=True`` on a mutable sequence, drops each donor
    layer right after its forked tensors are materialized.
    """
    from .kernels.prefix_sdpa import shared_prefix_sdpa_enabled

    b = int(batch_size)
    if b < 1:
        raise ValueError(f"fork_cache requires batch_size >= 1, got {batch_size!r}.")
    use_shared = bool(shared_prefix and b >= 2 and shared_prefix_sdpa_enabled())
    is_mutable = isinstance(prompt_cache, MutableSequence)
    forked: list[Any] = []
    for idx, entry in enumerate(prompt_cache):
        eval_buf: list[mx.array] = []
        cloned = _fork_cache_entry(
            entry,
            b,
            eval_buf,
            shared_prefix=use_shared,
            min_saved_kv_tokens=int(min_saved_kv_tokens),
        )
        if eval_buf:
            mx.eval(*eval_buf)
        forked.append(cloned)
        if consume_donor and is_mutable:
            prompt_cache[idx] = None
    return forked


__all__ = [
    "ArraysCache",
    "BufferedRotatingKVCache",
    "CacheList",
    "ForkedPrefixKVCache",
    "KVCache",
    "QSAKVCache",
    "QSAQuantizedKVCache",
    "QuantizedKVCache",
    "RotatingKVCache",
    "SHARED_PREFIX_MIN_SAVED_KV_TOKENS",
    "SpeculativeCacheTransaction",
    "_BaseCache",
    "_RotatingCacheTransaction",
    "abort_speculative_round",
    "cache_classes",
    "cache_kind_of",
    "clone_prompt_cache",
    "commit_speculative_round",
    "create_attention_mask",
    "create_causal_mask",
    "ensure_buffered_rotating_caches",
    "fork_cache",
    "get_qsa_kv_cache_class",
    "get_qsa_quantized_kv_cache_class",
    "iter_leaf_caches",
    "make_arrays_cache",
    "make_buffered_rotating_kv_cache",
    "make_kv_cache",
    "make_prompt_cache",
    "make_qsa_kv_cache",
    "make_quantized_kv_cache",
    "make_rotating_kv_cache",
    "min_rotating_window",
    "rollback_speculative_cache",
    "select_cache_rows",
    "should_quantize_kv_layer",
    "start_speculative_cache",
    "uniform_cache_offset",
]
