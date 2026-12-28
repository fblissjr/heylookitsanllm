"""Heylook-owned Copy-on-Write single-row (B=1) MLX prefix cache.

Stores immutable MLX array slice views across standard KV, sliding-window
rotating KV, buffered rotating KV, and hybrid recurrent ``ArraysCache``
layers without synchronous ``mx.contiguous()`` copies or per-layer
``mx.eval()`` barriers on lookup or prefill store. Oversized rotating views
pinned by large prefill chunks are detached lazily after generation ends via
:meth:`PrefixCacheStore.compact_pending`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
from typing import Any, Callable, Optional, Sequence
import uuid
import weakref

import mlx.core as mx

PREFIX_SNAPSHOT_FORMAT = "heylook_prefix_snapshot_v1"


def _cache_classes():
    from heylook_llm.models._primitives.caches import cache_classes

    return cache_classes()


def _native_cache_classes():
    from heylook_llm.models._primitives.caches import cache_classes

    return cache_classes()


def _all_cache_class_sets() -> tuple[tuple[type, ...], ...]:
    sets: list[tuple[type, ...]] = [_native_cache_classes()]
    try:
        from mlx_lm.models.cache import (
            ArraysCache as _LMArraysCache,
            CacheList as _LMCacheList,
            KVCache as _LMKVCache,
            RotatingKVCache as _LMRotatingKVCache,
        )

        sets.append(
            (_LMKVCache, _LMRotatingKVCache, _LMRotatingKVCache, _LMArraysCache, _LMCacheList)
        )
    except ImportError:
        pass
    return tuple(sets)


def _qsa_kv_cache_class() -> Optional[type]:
    return _native_qsa_kv_cache_class()


def _native_qsa_kv_cache_class() -> Optional[type]:
    try:
        from heylook_llm.models._primitives.caches import get_qsa_kv_cache_class

        return get_qsa_kv_cache_class()
    except Exception:
        return None


def _native_qsa_quantized_kv_cache_class() -> Optional[type]:
    try:
        from heylook_llm.models._primitives.caches import (
            get_qsa_quantized_kv_cache_class,
        )

        return get_qsa_quantized_kv_cache_class()
    except Exception:
        return None


def _qsa_kv_cache_classes() -> tuple[type, ...]:
    out = []
    for cls in (_native_qsa_kv_cache_class(), _native_qsa_quantized_kv_cache_class()):
        if cls is not None:
            out.append(cls)
    return tuple(out)


def _offset_stub_cache_class() -> Optional[type]:
    try:
        from .mlx_pipeline import _OffsetStubCache

        return _OffsetStubCache
    except Exception:
        return None


def cache_layout_supported(caches: Sequence[Any]) -> bool:
    """True when every entry in ``caches`` uses supported B=1 CoW cache types."""
    if not caches:
        return False
    if all(callable(getattr(c, "supports_prefix_snapshot", None)) for c in caches):
        return all(bool(c.supports_prefix_snapshot()) for c in caches)
    class_sets = _all_cache_class_sets()
    kv_classes = tuple(s[0] for s in class_sets)
    rot_classes = tuple(s[1] for s in class_sets) + tuple(s[2] for s in class_sets)
    arr_classes = tuple(s[3] for s in class_sets)
    list_classes = tuple(s[4] for s in class_sets)
    qsa_classes = _qsa_kv_cache_classes()
    stub_cls = _offset_stub_cache_class()

    def _ok(c: Any) -> bool:
        supports = getattr(c, "supports_prefix_snapshot", None)
        if callable(supports):
            return bool(supports())
        t = type(c)
        if t in kv_classes:
            return True
        if t in qsa_classes:
            return True
        if stub_cls is not None and t is stub_cls:
            return True
        if t in rot_classes:
            return int(getattr(c, "keep", 0) or 0) == 0 and int(
                getattr(c, "max_size", 0) or 0
            ) > 0
        if t in arr_classes:
            return (
                not getattr(c, "is_speculating", False)
                and getattr(c, "_left_padding", None) is None
                and getattr(c, "_lengths", None) is None
                and int(getattr(c, "batch_size", 1)) == 1
            )
        if t in list_classes:
            children = getattr(c, "caches", ())
            return bool(children) and all(_ok(ch) for ch in children)
        return False

    return all(_ok(c) for c in caches)


def cache_has_recurrent(caches: Sequence[Any]) -> bool:
    """True when any leaf in ``caches`` is a non-trimmable ``ArraysCache``."""
    if all(callable(getattr(c, "is_recurrent_cache", None)) for c in caches):
        return any(bool(c.is_recurrent_cache()) for c in caches)
    class_sets = _all_cache_class_sets()
    arr_classes = tuple(s[3] for s in class_sets)
    list_classes = tuple(s[4] for s in class_sets)

    def _has(c: Any) -> bool:
        rec = getattr(c, "is_recurrent_cache", None)
        if callable(rec):
            return bool(rec())
        t = type(c)
        if t in arr_classes:
            return True
        if t in list_classes:
            return any(_has(ch) for ch in getattr(c, "caches", ()))
        return False

    return any(_has(c) for c in caches)


def _is_quant_kv_tuple(x: Any) -> bool:
    return (
        isinstance(x, tuple)
        and len(x) == 3
        and all(isinstance(p, mx.array) for p in x)
    )


def _kv_backing_len(k: Any) -> int:
    if _is_quant_kv_tuple(k):
        return int(k[0].shape[2]) if k[0].ndim >= 3 else 0
    if k is not None and getattr(k, "ndim", 0) >= 3:
        return int(k.shape[2])
    return 0


def _kv_slice(x: Any, end: int) -> Any:
    if _is_quant_kv_tuple(x):
        return tuple(p[..., :end, :] for p in x)
    return x[..., :end, :]


def _kv_view(x: Any) -> Any:
    if _is_quant_kv_tuple(x):
        return tuple(p[...] for p in x)
    return x[...]


def _kv_contiguous(x: Any) -> Any:
    if _is_quant_kv_tuple(x):
        return tuple(mx.contiguous(p) for p in x)
    return mx.contiguous(x)


def _array_view(x: Optional[mx.array]) -> Optional[mx.array]:
    if x is None:
        return None
    return x[...]


def _nbytes(arr: Any) -> int:
    if arr is None:
        return 0
    if isinstance(arr, tuple):
        return sum(int(p.nbytes) for p in arr if p is not None)
    return int(arr.nbytes)


def _collect_detach_arrays(item: Any, out: list[mx.array]) -> None:
    if item is None:
        return
    if isinstance(mx.array, type) and isinstance(item, mx.array):
        out.append(item)
        return
    if isinstance(item, _LayerSnapshot):
        _collect_detach_arrays(item.keys, out)
        _collect_detach_arrays(item.values, out)
        if item.index_keys is not None:
            out.append(item.index_keys)
        if item.index_position_ids is not None:
            out.append(item.index_position_ids)
        if item.index_block_keys is not None:
            out.append(item.index_block_keys)
        if item.arrays is not None:
            for arr in item.arrays:
                if arr is not None:
                    out.append(arr)
        if item.children is not None:
            for ch in item.children:
                _collect_detach_arrays(ch, out)
        return
    if isinstance(item, (list, tuple)):
        for sub in item:
            _collect_detach_arrays(sub, out)
        return
    if isinstance(item, dict):
        for sub in item.values():
            _collect_detach_arrays(sub, out)
        return
    if not isinstance(item, type):
        state = getattr(item, "state", None)
        if state is not None and state is not item:
            _collect_detach_arrays(state, out)


def detach_for_cache(*items: Any) -> None:
    """Materialize every lazy MLX view in ``items`` on the producer stream.

    Evaluates slice views before publishing them to any cross-request store or
    module attribute so lazy ``Slice``/weight graphs never remain bound to a
    worker's thread-local stream (zero extra GPU copy for slices).
    """
    to_eval: list[mx.array] = []
    for item in items:
        _collect_detach_arrays(item, to_eval)
    if to_eval:
        mx.eval(to_eval)


class _BackingTracker:
    """Track CoW backing-buffer identity across snapshots of the same live cache."""

    def __init__(self) -> None:
        self._by_cache: weakref.WeakKeyDictionary[Any, tuple[Any, Any, tuple, tuple, int, object]] = (
            weakref.WeakKeyDictionary()
        )

    def clear(self) -> None:
        self._by_cache.clear()

    def peek_token(
        self,
        cache_obj: Any,
        keys: Any,
        values: Any,
        *,
        offset: int,
    ) -> Optional[object]:
        if keys is None or values is None:
            return None
        k0 = keys[0] if _is_quant_kv_tuple(keys) else keys
        v0 = values[0] if _is_quant_kv_tuple(values) else values
        k_shape = tuple(getattr(k0, "shape", ()))
        v_shape = tuple(getattr(v0, "shape", ()))
        try:
            prev = self._by_cache.get(cache_obj)
        except TypeError:
            return None
        if (
            prev is not None
            and prev[0] is k0
            and prev[1] is v0
            and prev[2] == k_shape
            and prev[3] == v_shape
            and prev[4] == offset
        ):
            return prev[5]
        return None

    def commit(
        self,
        entries: Sequence[tuple[Any, Any, Any, int, object]],
    ) -> None:
        for cache_obj, keys, values, offset, tok in entries:
            if keys is None or values is None:
                continue
            k0 = keys[0] if _is_quant_kv_tuple(keys) else keys
            v0 = values[0] if _is_quant_kv_tuple(values) else values
            k_shape = tuple(getattr(k0, "shape", ()))
            v_shape = tuple(getattr(v0, "shape", ()))
            try:
                self._by_cache[cache_obj] = (k0, v0, k_shape, v_shape, offset, tok)
            except TypeError:
                pass

    def token_for(
        self,
        cache_obj: Any,
        keys: Any,
        values: Any,
        *,
        offset: int,
    ) -> Optional[object]:
        if keys is None or values is None:
            return None
        existing = self.peek_token(cache_obj, keys, values, offset=offset)
        if existing is not None:
            return existing
        tok = object()
        self.commit([(cache_obj, keys, values, offset, tok)])
        return tok


class _StagedBackingTracker:
    """Read-only proxy over ``_BackingTracker`` that defers writes until store acceptance."""

    def __init__(self, tracker: _BackingTracker, lock: threading.RLock) -> None:
        self._tracker = tracker
        self._lock = lock
        self.pending: list[tuple[Any, Any, Any, int, object]] = []
        self.existing_tokens: set[object] = set()
        self._local: dict[int, tuple[Any, Any, Any, tuple, tuple, int, object]] = {}

    def token_for(
        self,
        cache_obj: Any,
        keys: Any,
        values: Any,
        *,
        offset: int,
    ) -> Optional[object]:
        if keys is None or values is None:
            return None
        k0 = keys[0] if _is_quant_kv_tuple(keys) else keys
        v0 = values[0] if _is_quant_kv_tuple(values) else values
        k_shape = tuple(getattr(k0, "shape", ()))
        v_shape = tuple(getattr(v0, "shape", ()))
        cid = id(cache_obj)
        local = self._local.get(cid)
        if (
            local is not None
            and local[0] is cache_obj
            and local[1] is k0
            and local[2] is v0
            and local[3] == k_shape
            and local[4] == v_shape
            and local[5] == offset
        ):
            return local[6]
        with self._lock:
            existing = self._tracker.peek_token(cache_obj, keys, values, offset=offset)
        if existing is not None:
            self.existing_tokens.add(existing)
            self._local[cid] = (cache_obj, k0, v0, k_shape, v_shape, offset, existing)
            return existing
        tok = object()
        self._local[cid] = (cache_obj, k0, v0, k_shape, v_shape, offset, tok)
        self.pending.append((cache_obj, k0, v0, offset, tok))
        return tok


_ROTATING_SLACK_TOKENS = 16


@dataclass
class _LayerSnapshot:
    kind: str  # "kv", "qsa_kv", "rotating", "arrays", "cache_list"
    keys: Any = None
    values: Any = None
    index_keys: Optional[mx.array] = None
    index_position_ids: Optional[mx.array] = None
    index_block_keys: Optional[mx.array] = None
    index_block_ratio: Optional[int] = None
    kv_bits: Optional[int] = None
    kv_group_size: Optional[int] = None
    offset: int = 0
    idx: int = 0
    max_size: int = 0
    keep: int = 0
    min_offset: int = 0
    needs_compact: bool = False
    backing_token: Optional[object] = None
    backing_len: int = 0
    index_backing_len: int = 0
    index_block_backing_len: int = 0
    arrays: Optional[list[Optional[mx.array]]] = None
    children: Optional[tuple["_LayerSnapshot", ...]] = None
    cache_cls: Optional[type] = None

    @property
    def trimmable(self) -> bool:
        return self.min_offset == 0

    @property
    def logical_bytes(self) -> int:
        if self.kind in ("kv", "rotating"):
            return _nbytes(self.keys) + _nbytes(self.values)
        if self.kind == "qsa_kv":
            return (
                _nbytes(self.keys)
                + _nbytes(self.values)
                + _nbytes(self.index_keys)
                + _nbytes(self.index_position_ids)
                + _nbytes(self.index_block_keys)
            )
        if self.kind == "arrays" and self.arrays is not None:
            return sum(_nbytes(a) for a in self.arrays)
        if self.kind == "cache_list" and self.children is not None:
            return sum(ch.logical_bytes for ch in self.children)
        return 0


def _snapshot_rotating_slices(
    ok: Optional[mx.array],
    ov: Optional[mx.array],
    *,
    backing_len: int,
    valid: int,
    offset: int,
    max_size: int,
    keep: int,
    trim_tail: int,
    slack_cap: int = _ROTATING_SLACK_TOKENS,
    backing_token: Optional[object] = None,
    cache_cls: Optional[type] = None,
) -> Optional[_LayerSnapshot]:
    snap_off = offset - trim_tail
    if keep != 0 or max_size <= 0 or trim_tail < 0 or snap_off < 0:
        return None
    if ok is None or ov is None or valid == 0 or snap_off == 0:
        if snap_off != 0:
            return None
        return _LayerSnapshot(
            kind="rotating",
            keys=None,
            values=None,
            offset=0,
            idx=0,
            max_size=max_size,
            keep=0,
            min_offset=0,
            needs_compact=False,
            backing_token=None,
            backing_len=0,
            cache_cls=cache_cls,
        )

    end = valid - trim_tail
    if end <= 0:
        return None

    if snap_off <= max_size:
        if end < snap_off:
            return None
        start = end - snap_off
        k = ok[..., start:end, :]
        v = ov[..., start:end, :]
        snap_idx = snap_off
        min_offset = 0
    else:
        if end < max_size:
            return None
        take = min(end, max_size + max(0, int(slack_cap)))
        start = end - take
        k = ok[..., start:end, :]
        v = ov[..., start:end, :]
        snap_idx = take
        min_offset = snap_off - (take - max_size)

    return _LayerSnapshot(
        kind="rotating",
        keys=k,
        values=v,
        offset=snap_off,
        idx=snap_idx,
        max_size=max_size,
        keep=0,
        min_offset=min_offset,
        needs_compact=(k is not None and backing_len > snap_idx + 256),
        backing_token=backing_token,
        backing_len=backing_len,
        cache_cls=cache_cls,
    )


def _snapshot_kv(
    c: Any,
    *,
    trim_tail: int,
    target_len: int,
    slack_cap: int,
    allow_kv_compact: bool,
    backing_tracker: Optional[_BackingTracker],
) -> Optional[_LayerSnapshot]:
    del target_len, slack_cap
    off = int(c.offset)
    end = off - trim_tail
    if end < 0:
        return None
    if c.keys is None or c.values is None or end == 0:
        if end != 0:
            return None
        return _LayerSnapshot(
            kind="kv",
            keys=None,
            values=None,
            offset=0,
            idx=0,
            min_offset=0,
            needs_compact=False,
            backing_token=None,
            backing_len=0,
            cache_cls=type(c),
        )
    backing_len = int(c.keys.shape[2])
    if backing_len < end:
        return None
    token = (
        backing_tracker.token_for(c, c.keys, c.values, offset=off)
        if backing_tracker is not None
        else None
    )
    k = c.keys[..., :end, :]
    v = c.values[..., :end, :]
    return _LayerSnapshot(
        kind="kv",
        keys=k,
        values=v,
        offset=end,
        idx=end,
        min_offset=0,
        needs_compact=(allow_kv_compact and backing_len > end + 256),
        backing_token=token,
        backing_len=backing_len,
        cache_cls=type(c),
    )


def _snapshot_qsa_kv(
    c: Any,
    *,
    trim_tail: int,
    target_len: int,
    slack_cap: int,
    allow_kv_compact: bool,
    backing_tracker: Optional[_BackingTracker],
) -> Optional[_LayerSnapshot]:
    del target_len, slack_cap
    off = int(c.offset)
    end = off - trim_tail
    if end < 0:
        return None
    raw_bits = getattr(c, "bits", None)
    raw_gs = getattr(c, "group_size", None)
    kv_bits = int(raw_bits) if raw_bits is not None else None
    kv_gs = int(raw_gs) if (raw_bits is not None and raw_gs is not None) else None
    if c.keys is None or c.values is None or end == 0:
        if end != 0:
            return None
        return _LayerSnapshot(
            kind="qsa_kv",
            keys=None,
            values=None,
            index_keys=None,
            index_position_ids=None,
            kv_bits=kv_bits,
            kv_group_size=kv_gs,
            offset=0,
            idx=0,
            min_offset=0,
            cache_cls=type(c),
            needs_compact=False,
            backing_token=None,
            backing_len=0,
            index_backing_len=0,
        )
    backing_len = _kv_backing_len(c.keys)
    if backing_len < end:
        return None
    raw_ik = getattr(c, "index_keys", None)
    raw_ipos = getattr(c, "index_position_ids", None)
    if (raw_ik is None) != (raw_ipos is None):
        return None
    if raw_ik is not None:
        if raw_ik.ndim < 2 or int(raw_ik.shape[1]) < end:
            return None
        if raw_ipos.ndim < 2 or int(raw_ipos.shape[-1]) < end:
            return None
        ik = raw_ik[:, :end]
        ipos = raw_ipos[..., :end]
        ik_backing = int(raw_ik.shape[1])
    else:
        ik = None
        ipos = None
        ik_backing = 0
    raw_blk = getattr(c, "index_block_keys", None)
    raw_ratio = getattr(c, "index_block_ratio", None)
    iblk: Optional[mx.array] = None
    iblk_ratio: Optional[int] = None
    iblk_backing = 0
    if (
        ik is not None
        and isinstance(raw_blk, mx.array)
        and raw_blk.ndim == 4
        and isinstance(raw_ratio, int)
        and raw_ratio > 0
    ):
        valid_blocks = min(int(raw_blk.shape[2]), end // raw_ratio)
        if valid_blocks > 0:
            iblk = raw_blk[:, :, :valid_blocks, :]
            iblk_ratio = int(raw_ratio)
            iblk_backing = int(raw_blk.shape[2])
    token = (
        backing_tracker.token_for(c, c.keys, c.values, offset=off)
        if backing_tracker is not None
        else None
    )
    k = _kv_slice(c.keys, end)
    v = _kv_slice(c.values, end)
    return _LayerSnapshot(
        kind="qsa_kv",
        keys=k,
        values=v,
        index_keys=ik,
        index_position_ids=ipos,
        index_block_keys=iblk,
        index_block_ratio=iblk_ratio,
        kv_bits=kv_bits,
        kv_group_size=kv_gs,
        offset=end,
        idx=end,
        min_offset=0,
        needs_compact=(
            allow_kv_compact
            and (
                backing_len > end + 256
                or ik_backing > end + 256
                or (iblk is not None and iblk_backing > int(iblk.shape[2]) + 64)
            )
        ),
        backing_token=token,
        backing_len=backing_len,
        index_backing_len=ik_backing,
        index_block_backing_len=iblk_backing,
        cache_cls=type(c),
    )


def _snapshot_buffered_rotating(
    c: Any,
    *,
    trim_tail: int,
    target_len: int,
    slack_cap: int,
    allow_kv_compact: bool,
    backing_tracker: Optional[_BackingTracker],
) -> Optional[_LayerSnapshot]:
    del target_len, allow_kv_compact
    chrono_fn = getattr(c, "chronological_kv", None)
    if callable(chrono_fn):
        ok, ov, valid, backing_len, is_direct = chrono_fn()
        off = int(c.offset)
        token = (
            backing_tracker.token_for(c, ok, ov, offset=off)
            if backing_tracker is not None and ok is not None and ov is not None and is_direct
            else None
        )
        return _snapshot_rotating_slices(
            ok,
            ov,
            backing_len=backing_len,
            valid=valid,
            offset=off,
            max_size=int(c.max_size),
            keep=int(getattr(c, "keep", 0) or 0),
            trim_tail=trim_tail,
            slack_cap=slack_cap,
            backing_token=token,
            cache_cls=type(c),
        )
    if c.keys is None or c.values is None:
        return _snapshot_rotating_slices(
            None,
            None,
            backing_len=0,
            valid=0,
            offset=int(c.offset),
            max_size=int(c.max_size),
            keep=int(getattr(c, "keep", 0) or 0),
            trim_tail=trim_tail,
            slack_cap=slack_cap,
            cache_cls=type(c),
        )
    off = int(c.offset)
    token = (
        backing_tracker.token_for(c, c.keys, c.values, offset=off)
        if backing_tracker is not None
        else None
    )
    return _snapshot_rotating_slices(
        c.keys,
        c.values,
        backing_len=int(c.keys.shape[2]),
        valid=int(c._idx),
        offset=off,
        max_size=int(c.max_size),
        keep=int(getattr(c, "keep", 0) or 0),
        trim_tail=trim_tail,
        slack_cap=slack_cap,
        backing_token=token,
        cache_cls=type(c),
    )


def _snapshot_rotating(
    c: Any,
    *,
    trim_tail: int,
    target_len: int,
    slack_cap: int,
    allow_kv_compact: bool,
    backing_tracker: Optional[_BackingTracker],
) -> Optional[_LayerSnapshot]:
    del target_len, allow_kv_compact
    chrono_fn = getattr(c, "chronological_kv", None)
    if callable(chrono_fn):
        ok, ov, valid, backing_len, is_direct = chrono_fn()
        off = int(c.offset)
        token = (
            backing_tracker.token_for(c, ok, ov, offset=off)
            if backing_tracker is not None and ok is not None and ov is not None and is_direct
            else None
        )
        return _snapshot_rotating_slices(
            ok,
            ov,
            backing_len=backing_len,
            valid=valid,
            offset=off,
            max_size=int(c.max_size),
            keep=int(getattr(c, "keep", 0) or 0),
            trim_tail=trim_tail,
            slack_cap=slack_cap,
            backing_token=token,
            cache_cls=type(c),
        )
    if c.keys is None or c.values is None:
        return _snapshot_rotating_slices(
            None,
            None,
            backing_len=0,
            valid=0,
            offset=int(c.offset),
            max_size=int(c.max_size),
            keep=int(getattr(c, "keep", 0) or 0),
            trim_tail=trim_tail,
            slack_cap=slack_cap,
            cache_cls=type(c),
        )
    ok = c._temporal_order(c.keys)
    ov = c._temporal_order(c.values)
    off = int(c.offset)
    backing_len = max(int(c.keys.shape[2]), int(ok.shape[2]))
    token = (
        backing_tracker.token_for(c, ok, ov, offset=off)
        if backing_tracker is not None and ok is c.keys and ov is c.values
        else None
    )
    return _snapshot_rotating_slices(
        ok,
        ov,
        backing_len=backing_len,
        valid=int(ok.shape[2]),
        offset=off,
        max_size=int(c.max_size),
        keep=int(getattr(c, "keep", 0) or 0),
        trim_tail=trim_tail,
        slack_cap=slack_cap,
        backing_token=token,
        cache_cls=type(c),
    )


def _snapshot_arrays(
    c: Any,
    *,
    trim_tail: int,
    target_len: int,
    slack_cap: int,
    allow_kv_compact: bool,
    backing_tracker: Optional[_BackingTracker],
) -> Optional[_LayerSnapshot]:
    del slack_cap, allow_kv_compact, backing_tracker
    if trim_tail != 0:
        return None
    if (
        getattr(c, "is_speculating", False)
        or getattr(c, "_left_padding", None) is not None
        or getattr(c, "_lengths", None) is not None
        or int(getattr(c, "batch_size", 1)) != 1
    ):
        return None
    return _LayerSnapshot(
        kind="arrays",
        min_offset=int(target_len),
        needs_compact=False,
        arrays=[_array_view(a) for a in c.cache],
        cache_cls=type(c),
    )


def _snapshot_cache_list(
    c: Any,
    *,
    trim_tail: int,
    target_len: int,
    slack_cap: int,
    allow_kv_compact: bool,
    backing_tracker: Optional[_BackingTracker],
) -> Optional[_LayerSnapshot]:
    children = []
    for ch in c.caches:
        snap = _snapshot_layer(
            ch,
            trim_tail=trim_tail,
            target_len=target_len,
            slack_cap=slack_cap,
            allow_kv_compact=allow_kv_compact,
            backing_tracker=backing_tracker,
        )
        if snap is None:
            return None
        children.append(snap)
    return _LayerSnapshot(
        kind="cache_list",
        min_offset=max((ch.min_offset for ch in children), default=0),
        needs_compact=any(ch.needs_compact for ch in children),
        children=tuple(children),
        cache_cls=type(c),
    )


def _snapshot_offset_stub(
    c: Any,
    *,
    trim_tail: int,
    target_len: int,
    slack_cap: int,
    allow_kv_compact: bool,
    backing_tracker: Optional[_BackingTracker],
) -> Optional[_LayerSnapshot]:
    del target_len, slack_cap, allow_kv_compact, backing_tracker
    off = int(getattr(c, "offset", 0) or 0)
    end = off - trim_tail
    if end < 0:
        return None
    return _LayerSnapshot(
        kind="offset_stub",
        keys=None,
        values=None,
        offset=end,
        idx=end,
        min_offset=0,
        needs_compact=False,
        backing_token=None,
        backing_len=0,
    )


def _snapshot_handlers() -> dict[type, Callable[..., Optional[_LayerSnapshot]]]:
    handlers: dict[type, Callable[..., Optional[_LayerSnapshot]]] = {}
    for KVCache, RotatingKVCache, BufferedRotatingKVCache, ArraysCache, CacheList in (
        _all_cache_class_sets()
    ):
        handlers[KVCache] = _snapshot_kv
        handlers[BufferedRotatingKVCache] = _snapshot_buffered_rotating
        handlers[RotatingKVCache] = _snapshot_rotating
        handlers[ArraysCache] = _snapshot_arrays
        handlers[CacheList] = _snapshot_cache_list
    for qsa_cls in _qsa_kv_cache_classes():
        handlers[qsa_cls] = _snapshot_qsa_kv
    stub_cls = _offset_stub_cache_class()
    if stub_cls is not None:
        handlers[stub_cls] = _snapshot_offset_stub
    return handlers


_SNAPSHOT_HANDLERS_BY_KIND: dict[str, Callable[..., Optional[_LayerSnapshot]]] = {
    "kv": _snapshot_kv,
    "qsa_kv": _snapshot_qsa_kv,
    "buffered_rotating": _snapshot_buffered_rotating,
    "rotating": _snapshot_rotating,
    "arrays": _snapshot_arrays,
    "cache_list": _snapshot_cache_list,
    "offset_stub": _snapshot_offset_stub,
}


def _snapshot_layer(
    c: Any,
    *,
    trim_tail: int = 0,
    target_len: int = 0,
    slack_cap: int = _ROTATING_SLACK_TOKENS,
    allow_kv_compact: bool = True,
    backing_tracker: Optional[_BackingTracker] = None,
) -> Optional[_LayerSnapshot]:
    if trim_tail < 0:
        return None
    cache_kind = getattr(c, "cache_kind", None)
    handler = (
        _SNAPSHOT_HANDLERS_BY_KIND.get(cache_kind)
        if isinstance(cache_kind, str)
        else None
    )
    if handler is None:
        handler = _snapshot_handlers().get(type(c))
    if handler is None:
        return None
    return handler(
        c,
        trim_tail=trim_tail,
        target_len=target_len,
        slack_cap=slack_cap,
        allow_kv_compact=allow_kv_compact,
        backing_tracker=backing_tracker,
    )


def capture_rotating_fallbacks_before_evict(
    prompt_cache: Sequence[Any],
    *,
    target_len: int,
    incoming: int,
    captured: dict[int, _LayerSnapshot],
    slack_cap: int = _ROTATING_SLACK_TOKENS,
) -> bool:
    """Capture pre-compaction rotating snapshots right before decode evicts prompt tail.

    Returns ``True`` while at least one rotating layer in ``prompt_cache`` still
    needs monitoring, or ``False`` once every rotating layer has been captured.
    """
    all_native = all(
        callable(getattr(c, "is_rotating_cache", None)) for c in prompt_cache
    )
    if all_native:
        rot_classes: tuple[type, ...] = ()
        buf_classes: tuple[type, ...] = ()
        list_classes: tuple[type, ...] = ()
    else:
        class_sets = _all_cache_class_sets()
        rot_classes = tuple(s[1] for s in class_sets)
        buf_classes = tuple(s[2] for s in class_sets)
        list_classes = tuple(s[4] for s in class_sets)

    def _has_rotating(entry: Any) -> bool:
        rot_fn = getattr(entry, "is_rotating_cache", None)
        if callable(rot_fn):
            return bool(rot_fn())
        t = type(entry)
        if t in buf_classes or t in rot_classes:
            return True
        if t in list_classes:
            return any(_has_rotating(ch) for ch in entry.caches)
        return False

    def _needs_capture(entry: Any) -> tuple[bool, int]:
        if getattr(entry, "cache_kind", None) == "cache_list" or type(entry) in list_classes:
            for ch in entry.caches:
                should, tail = _needs_capture(ch)
                if should:
                    return True, tail
            return False, 0
        evict_fn = getattr(entry, "will_evict_on_append", None)
        if callable(evict_fn):
            drop = evict_fn(incoming, target_len)
            if drop is not None:
                return True, int(drop)
            return False, 0
        t = type(entry)
        if t in buf_classes:
            if entry.keys is None or int(entry.offset) < target_len:
                return False, 0
            if int(entry._planned_drop(incoming)) > 0:
                return True, int(entry.offset) - target_len
            return False, 0
        if t in rot_classes:
            if entry.keys is None or int(entry.offset) < target_len:
                return False, 0
            if int(entry.offset) + incoming > int(entry.max_size):
                return True, int(entry.offset) - target_len
            return False, 0
        return False, 0

    to_capture: list[tuple[int, Any, int]] = []
    any_uncaptured = False
    for idx, c in enumerate(prompt_cache):
        if idx in captured or not _has_rotating(c):
            continue
        any_uncaptured = True
        should, trim_tail = _needs_capture(c)
        if should:
            to_capture.append((idx, c, trim_tail))

    if to_capture:
        mx.eval([c.state for _, c, _ in to_capture])
        newly_captured: list[_LayerSnapshot] = []
        for idx, c, trim_tail in to_capture:
            snap = _snapshot_layer(
                c, trim_tail=trim_tail, target_len=target_len, slack_cap=slack_cap
            )
            if snap is not None:
                captured[idx] = snap
                newly_captured.append(snap)
        if newly_captured:
            detach_for_cache(newly_captured)
        any_uncaptured = any(
            idx not in captured and _has_rotating(c)
            for idx, c in enumerate(prompt_cache)
        )

    return any_uncaptured


def _restore_kv(
    snap: _LayerSnapshot,
    *,
    match_len: int,
    use_buffered_rotating: bool,
    buffer_size: int,
) -> Any:
    del use_buffered_rotating, buffer_size
    kv_cls = snap.cache_cls
    if kv_cls is None:
        KVCache, _, _, _, _ = _cache_classes()
        kv_cls = KVCache
    c = kv_cls()
    if snap.keys is not None and snap.values is not None and match_len > 0:
        if match_len < snap.offset:
            c.keys = snap.keys[..., :match_len, :]
            c.values = snap.values[..., :match_len, :]
        else:
            c.keys = snap.keys[...]
            c.values = snap.values[...]
        c.offset = match_len
    return c


def _restore_qsa_kv(
    snap: _LayerSnapshot,
    *,
    match_len: int,
    use_buffered_rotating: bool,
    buffer_size: int,
) -> Any:
    del use_buffered_rotating, buffer_size
    if snap.kv_bits is not None:
        qsa_cls = snap.cache_cls or _native_qsa_quantized_kv_cache_class()
        if qsa_cls is None:
            raise RuntimeError("QSAQuantizedKVCache unavailable")
        c = qsa_cls(group_size=int(snap.kv_group_size or 64), bits=int(snap.kv_bits))
    else:
        qsa_cls = snap.cache_cls or _native_qsa_kv_cache_class()
        if qsa_cls is None:
            raise RuntimeError("QSAKVCache unavailable")
        c = qsa_cls()
    if snap.keys is not None and snap.values is not None and match_len > 0:
        if match_len < snap.offset:
            c.keys = _kv_slice(snap.keys, match_len)
            c.values = _kv_slice(snap.values, match_len)
            c.index_keys = (
                snap.index_keys[:, :match_len]
                if snap.index_keys is not None
                else None
            )
            c.index_position_ids = (
                snap.index_position_ids[..., :match_len]
                if snap.index_position_ids is not None
                else None
            )
        else:
            c.keys = _kv_view(snap.keys)
            c.values = _kv_view(snap.values)
            c.index_keys = (
                snap.index_keys[...] if snap.index_keys is not None else None
            )
            c.index_position_ids = (
                snap.index_position_ids[...]
                if snap.index_position_ids is not None
                else None
            )
        c.offset = match_len
        if (
            snap.index_block_keys is not None
            and snap.index_block_ratio is not None
            and snap.index_block_ratio > 0
            and c.index_keys is not None
        ):
            valid_blocks = min(
                int(snap.index_block_keys.shape[2]),
                match_len // int(snap.index_block_ratio),
            )
            if valid_blocks > 0:
                if valid_blocks < int(snap.index_block_keys.shape[2]):
                    c.index_block_keys = snap.index_block_keys[:, :, :valid_blocks, :]
                else:
                    c.index_block_keys = snap.index_block_keys[...]
                c.index_block_ratio = int(snap.index_block_ratio)
            else:
                c.index_block_keys = None
                c.index_block_ratio = None
        else:
            c.index_block_keys = None
            c.index_block_ratio = None
    return c


def _restore_rotating(
    snap: _LayerSnapshot,
    *,
    match_len: int,
    use_buffered_rotating: bool,
    buffer_size: int,
) -> Any:
    _, NativeRotating, NativeBuffered, _, _ = _native_cache_classes()
    is_native = snap.cache_cls in (NativeRotating, NativeBuffered) or getattr(
        snap.cache_cls, "cache_kind", None
    ) in ("rotating", "buffered_rotating")
    if is_native:
        RotatingKVCache = NativeRotating
        BufferedRotatingKVCache = NativeBuffered
    else:
        _, RotatingKVCache, BufferedRotatingKVCache, _, _ = _cache_classes()
    drop_tail = snap.offset - match_len
    if drop_tail > 0:
        end = snap.idx - drop_tail
        take = min(end, snap.max_size)
        start = end - take
        k = (
            snap.keys[..., start:end, :]
            if snap.keys is not None and take > 0
            else None
        )
        v = (
            snap.values[..., start:end, :]
            if snap.values is not None and take > 0
            else None
        )
        off = match_len
        idx = take
    else:
        take = min(snap.idx, snap.max_size)
        start = snap.idx - take
        k = (
            snap.keys[..., start : snap.idx, :]
            if snap.keys is not None and take > 0
            else None
        )
        v = (
            snap.values[..., start : snap.idx, :]
            if snap.values is not None and take > 0
            else None
        )
        off = snap.offset
        idx = take
    if use_buffered_rotating:
        c = BufferedRotatingKVCache(
            snap.max_size, keep=snap.keep, buffer_size=buffer_size
        )
        if callable(getattr(c, "restore_state", None)):
            c.restore_state(k, v, offset=off, valid_len=idx)
        else:
            c.keys = k
            c.values = v
            c.offset = off
            c._idx = idx
            c.start_position = max(0, off - idx)
        return c
    c = RotatingKVCache(max_size=snap.max_size, keep=snap.keep)
    if callable(getattr(c, "restore_state", None)):
        c.restore_state(k, v, offset=off, valid_len=idx)
    else:
        c.keys = k
        c.values = v
        c.offset = off
        c._idx = idx
    return c


def _restore_arrays(
    snap: _LayerSnapshot,
    *,
    match_len: int,
    use_buffered_rotating: bool,
    buffer_size: int,
) -> Any:
    del match_len, use_buffered_rotating, buffer_size
    assert snap.arrays is not None
    arr_cls = snap.cache_cls
    if arr_cls is None:
        _, _, _, ArraysCache, _ = _cache_classes()
        arr_cls = ArraysCache
    c = arr_cls(len(snap.arrays))
    c.cache = [_array_view(a) for a in snap.arrays]
    return c


def _restore_cache_list(
    snap: _LayerSnapshot,
    *,
    match_len: int,
    use_buffered_rotating: bool,
    buffer_size: int,
) -> Any:
    assert snap.children is not None
    list_cls = snap.cache_cls
    if list_cls is None:
        _, _, _, _, CacheList = _cache_classes()
        list_cls = CacheList
    return list_cls(
        *[
            _restore_layer(
                ch,
                match_len=match_len,
                use_buffered_rotating=use_buffered_rotating,
                buffer_size=buffer_size,
            )
            for ch in snap.children
        ]
    )


def _restore_offset_stub(
    snap: _LayerSnapshot,
    *,
    match_len: int,
    use_buffered_rotating: bool,
    buffer_size: int = 64,
) -> Any:
    del use_buffered_rotating, buffer_size
    from .mlx_pipeline import _OffsetStubCache

    return _OffsetStubCache(offset=int(match_len))


_RESTORE_HANDLERS: dict[str, Callable[..., Any]] = {
    "kv": _restore_kv,
    "qsa_kv": _restore_qsa_kv,
    "rotating": _restore_rotating,
    "offset_stub": _restore_offset_stub,
    "arrays": _restore_arrays,
    "cache_list": _restore_cache_list,
}


def _restore_layer(
    snap: _LayerSnapshot,
    *,
    match_len: int,
    use_buffered_rotating: bool,
    buffer_size: int = 64,
) -> Any:
    handler = _RESTORE_HANDLERS.get(snap.kind)
    if handler is None:
        raise ValueError(f"Unsupported snapshot kind: {snap.kind!r}")
    return handler(
        snap,
        match_len=match_len,
        use_buffered_rotating=use_buffered_rotating,
        buffer_size=buffer_size,
    )


def _iter_leaf_snapshots(snaps: Sequence[_LayerSnapshot]) -> list[_LayerSnapshot]:
    out: list[_LayerSnapshot] = []

    def _walk(snap: _LayerSnapshot) -> None:
        if snap.kind == "cache_list" and snap.children is not None:
            for ch in snap.children:
                _walk(ch)
        else:
            out.append(snap)

    for s in snaps:
        _walk(s)
    return out


def _refresh_compact_flag(snap: _LayerSnapshot) -> bool:
    if snap.kind == "cache_list" and snap.children is not None:
        snap.needs_compact = any(_refresh_compact_flag(ch) for ch in snap.children)
    return snap.needs_compact


@dataclass
class CacheLookupResult:
    """Rich result returned by :meth:`PrefixCacheStore.lookup_full`."""

    layers: Optional[list[Any]]
    matched_tokens: int
    rope_deltas: Optional[mx.array]
    drafter_layers: Optional[list[Any]] = None
    drafter_last_hidden: Optional[mx.array] = None
    miss_reason: Optional[str] = None
    best_rejected_len: int = 0
    best_rejected_reason: Optional[str] = None


@dataclass
class _CacheEntry:
    extra_hash: int
    token_ids: tuple[int, ...]
    layers: list[_LayerSnapshot]
    min_match_len: int
    nbytes: int
    rope_deltas: Optional[mx.array] = None
    needs_compact: bool = field(default=False)
    drafter_layers: Optional[list[_LayerSnapshot]] = None
    drafter_token_len: int = 0
    drafter_last_hidden: Optional[mx.array] = None

    @property
    def trimmable_all(self) -> bool:
        return self.min_match_len == 0


def _leaf_kv_physical_bytes(leaf: _LayerSnapshot) -> int:
    """Physical bytes of a KV/rotating slab, scaling slice views by ``backing_len``."""
    if leaf.keys is None or leaf.values is None:
        return 0
    kv_bytes = _nbytes(leaf.keys) + _nbytes(leaf.values)
    slice_len = _kv_backing_len(leaf.keys)
    if leaf.backing_len > slice_len > 0:
        return (kv_bytes * int(leaf.backing_len)) // slice_len
    return kv_bytes


def _leaf_qsa_index_physical_bytes(leaf: _LayerSnapshot) -> int:
    """Physical bytes of QSA index tensors, scaling slice views by backing lengths."""
    total = 0
    if leaf.index_keys is not None:
        ik_bytes = _nbytes(leaf.index_keys) + _nbytes(leaf.index_position_ids)
        ik_len = int(leaf.index_keys.shape[1]) if getattr(leaf.index_keys, "ndim", 0) >= 2 else 0
        if leaf.index_backing_len > ik_len > 0:
            total += (ik_bytes * int(leaf.index_backing_len)) // ik_len
        else:
            total += ik_bytes
    if leaf.index_block_keys is not None:
        blk_bytes = _nbytes(leaf.index_block_keys)
        blk_len = (
            int(leaf.index_block_keys.shape[2])
            if getattr(leaf.index_block_keys, "ndim", 0) >= 3
            else 0
        )
        if leaf.index_block_backing_len > blk_len > 0:
            total += (blk_bytes * int(leaf.index_block_backing_len)) // blk_len
        else:
            total += blk_bytes
    return total


def _compute_entries_bytes(entries: Sequence[_CacheEntry]) -> int:
    """Compute physical memory across ``entries``, deduplicating CoW backing slabs."""
    max_kv_by_token: dict[object, int] = {}
    max_qsa_idx_by_token: dict[object, int] = {}
    unshared = 0
    for entry in entries:
        unshared += _nbytes(entry.rope_deltas)
        unshared += _nbytes(entry.drafter_last_hidden)
        all_snaps = list(entry.layers)
        if entry.drafter_layers:
            all_snaps.extend(entry.drafter_layers)
        for leaf in _iter_leaf_snapshots(all_snaps):
            if leaf.kind == "qsa_kv":
                kv_phys = _leaf_kv_physical_bytes(leaf)
                idx_phys = _leaf_qsa_index_physical_bytes(leaf)
                if leaf.backing_token is not None:
                    prev = max_kv_by_token.get(leaf.backing_token, 0)
                    if kv_phys > prev:
                        max_kv_by_token[leaf.backing_token] = kv_phys
                    prev_idx = max_qsa_idx_by_token.get(leaf.backing_token, 0)
                    if idx_phys > prev_idx:
                        max_qsa_idx_by_token[leaf.backing_token] = idx_phys
                else:
                    unshared += kv_phys + idx_phys
            elif leaf.kind in ("kv", "rotating"):
                kv_phys = _leaf_kv_physical_bytes(leaf)
                if leaf.backing_token is not None:
                    prev = max_kv_by_token.get(leaf.backing_token, 0)
                    if kv_phys > prev:
                        max_kv_by_token[leaf.backing_token] = kv_phys
                else:
                    unshared += kv_phys
            else:
                unshared += leaf.logical_bytes
    return unshared + sum(max_kv_by_token.values()) + sum(max_qsa_idx_by_token.values())


def _longest_common_prefix(a: tuple[int, ...], b: tuple[int, ...], limit: int) -> int:
    end = min(len(a), len(b), limit)
    n = 0
    while n < end and a[n] == b[n]:
        n += 1
    return n


def _metal_memory_headroom_bytes() -> Optional[int]:
    """Remaining bytes under Metal's max recommended working set, or None."""
    try:
        if not mx.metal.is_available():
            return None
        working_set = int(mx.device_info()["max_recommended_working_set_size"])
        active = int(mx.get_active_memory())
        return working_set - active
    except (AttributeError, RuntimeError, KeyError, TypeError, ValueError):
        return None


class PrefixCacheStore:
    """In-memory CoW prefix cache for single-row MLX inference."""

    def __init__(
        self,
        *,
        memory_max_bytes: int = 0,
        max_entries: int = 32,
        memory_reserve_bytes: int = 0,
        headroom_fn: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        self.memory_max_bytes = max(0, int(memory_max_bytes))
        self.max_entries = max(1, int(max_entries))
        self.memory_reserve_bytes = max(0, int(memory_reserve_bytes))
        self._headroom_fn = (
            _metal_memory_headroom_bytes if headroom_fn is None else headroom_fn
        )
        self._lock = threading.RLock()
        self._backing_tracker = _BackingTracker()
        self._entries: OrderedDict[tuple[int, tuple[int, ...]], _CacheEntry] = (
            OrderedDict()
        )
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0
        self.stored = 0
        self.memory_evictions = 0
        self.lru_evictions = 0

    def is_empty(self) -> bool:
        with self._lock:
            return not self._entries

    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._backing_tracker.clear()
            self._total_bytes = 0

    def memory_headroom_bytes(self) -> Optional[int]:
        """Remaining bytes under Metal working set, or None if unavailable."""
        return self._headroom_fn()

    def stats_snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "total_bytes": self._total_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "stored": self.stored,
                "memory_evictions": self.memory_evictions,
                "lru_evictions": self.lru_evictions,
            }

    def touch(
        self,
        token_ids: Sequence[int],
        boundaries: Sequence[int],
        *,
        extra_hash: int = 0,
        extra_hash_fn: Optional[Callable[[int], int]] = None,
    ) -> None:
        if not boundaries:
            return
        token_tuple = tuple(int(t) for t in token_ids)
        with self._lock:
            for n in boundaries:
                prefix_len = int(n)
                h = int(extra_hash_fn(prefix_len)) if extra_hash_fn is not None else extra_hash
                key = (h, token_tuple[:prefix_len])
                if key in self._entries:
                    self._entries.move_to_end(key)

    def _recompute_total_bytes_locked(self) -> None:
        self._total_bytes = _compute_entries_bytes(list(self._entries.values()))

    def _rearm_compaction_for_tokens_locked(self, tokens: set[object]) -> None:
        """Re-arm ``needs_compact`` on surviving siblings when a backing slab loses its widest owner."""
        if not tokens:
            return
        groups: dict[object, list[tuple[_CacheEntry, _LayerSnapshot]]] = {}
        for entry in self._entries.values():
            snaps = list(entry.layers)
            if entry.drafter_layers:
                snaps.extend(entry.drafter_layers)
            for leaf in _iter_leaf_snapshots(snaps):
                if leaf.kind in ("kv", "qsa_kv", "rotating") and leaf.backing_token in tokens:
                    groups.setdefault(leaf.backing_token, []).append((entry, leaf))
        for pairs in groups.values():
            _, widest = max(
                pairs,
                key=lambda pair: pair[1].idx if pair[1].kind == "rotating" else pair[1].offset,
            )
            widest_len = widest.idx if widest.kind == "rotating" else widest.offset
            if (
                widest.keys is not None
                and widest.values is not None
                and widest.backing_len > widest_len + 256
            ):
                for entry, leaf in pairs:
                    leaf.needs_compact = True
                    entry.needs_compact = True

    def rearm_compaction(self, token_ids: Sequence[int], *, extra_hash: int = 0) -> None:
        """Re-arm compaction for an existing entry's shared backing slabs (e.g. when post-gen store failed)."""
        key = (extra_hash, tuple(int(t) for t in token_ids))
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            snaps = list(entry.layers)
            if entry.drafter_layers:
                snaps.extend(entry.drafter_layers)
            tokens = {
                leaf.backing_token
                for leaf in _iter_leaf_snapshots(snaps)
                if leaf.backing_token is not None
            }
            self._rearm_compaction_for_tokens_locked(tokens)

    def _evict_key_locked(self, key: tuple[int, tuple[int, ...]]) -> Optional[_CacheEntry]:
        removed = self._entries.pop(key, None)
        if removed is not None:
            snaps = list(removed.layers)
            if removed.drafter_layers:
                snaps.extend(removed.drafter_layers)
            removed_tokens = {
                leaf.backing_token
                for leaf in _iter_leaf_snapshots(snaps)
                if leaf.backing_token is not None
            }
            self._rearm_compaction_for_tokens_locked(removed_tokens)
            self._recompute_total_bytes_locked()
        return removed

    def _make_room_locked(
        self, needed_bytes: int, candidate_entry: Optional[_CacheEntry] = None
    ) -> bool:
        entry_limit = (
            max(0, self.max_entries - 1) if candidate_entry is not None else self.max_entries
        )
        while len(self._entries) > entry_limit:
            oldest_key, _ = next(iter(self._entries.items()))
            self._evict_key_locked(oldest_key)
            self.lru_evictions += 1
        if self.memory_max_bytes > 0:
            while self._entries:
                projected = (
                    _compute_entries_bytes([*self._entries.values(), candidate_entry])
                    if candidate_entry is not None
                    else self._total_bytes + needed_bytes
                )
                if projected <= self.memory_max_bytes:
                    break
                oldest_key, _ = next(iter(self._entries.items()))
                self._evict_key_locked(oldest_key)
                self.memory_evictions += 1
            projected_after = (
                _compute_entries_bytes([*self._entries.values(), candidate_entry])
                if candidate_entry is not None
                else self._total_bytes + needed_bytes
            )
            if projected_after > self.memory_max_bytes:
                return False
        if self.memory_reserve_bytes > 0:
            headroom = self._headroom_fn()
            if headroom is not None:
                baseline_total = self._total_bytes
                # CoW views of prompt_cache are already live in active Metal memory;
                # only non-view copies (e.g. contiguous drafter_last_hidden) add new
                # active bytes, while evicting older entries frees their slabs.
                new_alloc_bytes = (
                    _nbytes(candidate_entry.drafter_last_hidden)
                    if candidate_entry is not None
                    else max(0, needed_bytes)
                )

                def _effective_headroom() -> int:
                    freed = max(0, baseline_total - self._total_bytes)
                    return int(headroom) + freed - new_alloc_bytes

                while self._entries and _effective_headroom() < self.memory_reserve_bytes:
                    oldest_key, _ = next(iter(self._entries.items()))
                    self._evict_key_locked(oldest_key)
                    self.memory_evictions += 1
                if _effective_headroom() < self.memory_reserve_bytes:
                    return False
        return True

    def lookup_full(
        self,
        token_ids: Sequence[int],
        *,
        extra_hash: int = 0,
        extra_hash_fn: Optional[Callable[[int], int]] = None,
        max_prefix_tokens: Optional[int] = None,
        min_prefix_tokens: int = 0,
        suffix_is_text_only: Optional[Callable[[int], bool]] = None,
        boundary_is_valid: Optional[Callable[[int], bool]] = None,
        use_buffered_rotating: bool = False,
        buffer_size: int = 64,
    ) -> CacheLookupResult:
        token_tuple = tuple(int(t) for t in token_ids)
        n = len(token_tuple)
        max_len = n - 1
        if max_prefix_tokens is not None and max_prefix_tokens > 0:
            max_len = min(max_len, int(max_prefix_tokens))
        if max_len <= max(0, int(min_prefix_tokens)):
            return CacheLookupResult(
                None, 0, None, None, miss_reason="prompt_too_short"
            )

        valid_hashes = (
            getattr(extra_hash_fn, "valid_hashes", None)
            if extra_hash_fn is not None
            else None
        )
        hash_bounds = (
            getattr(extra_hash_fn, "length_range_for_hash", None)
            if extra_hash_fn is not None
            else None
        )

        def _boundary_ok(cand_len: int) -> bool:
            if suffix_is_text_only is not None and not suffix_is_text_only(cand_len):
                return False
            if boundary_is_valid is not None and not boundary_is_valid(cand_len):
                return False
            return True

        def _is_bos_shifted(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
            if len(a) < 2 or len(b) < 2:
                return False
            cmp_len = min(4, len(a) - 1, len(b) - 1)
            if cmp_len > 0 and (
                a[1 : 1 + cmp_len] == b[:cmp_len]
                or b[1 : 1 + cmp_len] == a[:cmp_len]
            ):
                return True
            if a[0] == b[0] and len(a) >= 3 and len(b) >= 3:
                cmp2 = min(4, len(a) - 2, len(b) - 2)
                if cmp2 > 0 and (
                    (a[1] == a[0] and a[2 : 2 + cmp2] == b[1 : 1 + cmp2])
                    or (b[1] == b[0] and b[2 : 2 + cmp2] == a[1 : 1 + cmp2])
                ):
                    return True
            return False

        with self._lock:
            if not self._entries:
                self.misses += 1
                return CacheLookupResult(None, 0, None, None, miss_reason="empty")

            best_key: Optional[tuple[int, tuple[int, ...]]] = None
            best_entry: Optional[_CacheEntry] = None
            best_len = max(0, int(min_prefix_tokens))
            any_salt_matched = False
            best_rej_len = 0
            best_rej_reason: Optional[str] = None

            def _record_rejection(cand_len: int, reason: str) -> None:
                nonlocal best_rej_len, best_rej_reason
                if best_rej_reason is None or cand_len > best_rej_len or (
                    cand_len == best_rej_len
                    and best_rej_reason == "no_common_prefix"
                    and reason != "no_common_prefix"
                ):
                    best_rej_len = cand_len
                    best_rej_reason = reason

            for key, entry in self._entries.items():
                if extra_hash_fn is None:
                    if entry.extra_hash != extra_hash:
                        continue
                    entry_max = max_len
                    entry_min = entry.min_match_len
                else:
                    if valid_hashes is not None and entry.extra_hash not in valid_hashes:
                        continue
                    entry_max = max_len
                    entry_min = entry.min_match_len
                    if callable(hash_bounds):
                        bounds = hash_bounds(entry.extra_hash)
                        if bounds is None:
                            continue
                        lo, hi = bounds
                        if hi is not None:
                            entry_max = min(entry_max, int(hi))
                        entry_min = max(entry_min, int(lo))
                        if entry_max <= best_len or entry_max < entry_min:
                            if entry_max < entry_min:
                                _record_rejection(0, "salt_mismatch")
                            continue

                any_salt_matched = True
                stored = entry.token_ids
                if entry.min_match_len < len(stored):
                    raw_lcp = _longest_common_prefix(token_tuple, stored, entry_max)
                    if raw_lcp <= 0:
                        _record_rejection(
                            0,
                            "bos_mismatch"
                            if _is_bos_shifted(token_tuple, stored)
                            else "no_common_prefix",
                        )
                        continue
                    if raw_lcp < entry_min:
                        _record_rejection(
                            raw_lcp,
                            "rotating_min_match_len"
                            if entry.min_match_len > 0
                            else "salt_mismatch",
                        )
                        continue
                    if raw_lcp <= best_len:
                        if best_entry is None and _is_bos_shifted(token_tuple, stored):
                            _record_rejection(raw_lcp, "bos_mismatch")
                        continue
                    cand = raw_lcp
                    last_step_reason = "boundary_rejected"
                    while cand >= entry_min and cand > best_len:
                        b_ok = _boundary_ok(cand)
                        s_ok = (
                            extra_hash_fn is None
                            or entry.extra_hash == int(extra_hash_fn(cand))
                        )
                        if b_ok and s_ok:
                            break
                        last_step_reason = (
                            "boundary_rejected" if not b_ok else "salt_mismatch"
                        )
                        cand -= 1
                    if cand < entry_min or cand <= best_len:
                        _record_rejection(raw_lcp, last_step_reason)
                        continue
                else:
                    cand = len(stored)
                    raw_lcp = _longest_common_prefix(
                        token_tuple, stored, min(cand, entry_max)
                    )
                    if cand <= best_len:
                        continue
                    if cand > entry_max:
                        if raw_lcp > 0:
                            _record_rejection(raw_lcp, "recurrent_no_exact_match")
                        elif _is_bos_shifted(token_tuple, stored):
                            _record_rejection(0, "bos_mismatch")
                        else:
                            _record_rejection(0, "no_common_prefix")
                        continue
                    if cand < entry_min:
                        _record_rejection(raw_lcp, "salt_mismatch")
                        continue
                    if extra_hash_fn is not None and entry.extra_hash != int(
                        extra_hash_fn(cand)
                    ):
                        _record_rejection(raw_lcp, "salt_mismatch")
                        continue
                    if not _boundary_ok(cand):
                        _record_rejection(cand, "boundary_rejected")
                        continue
                    if token_tuple[:cand] != stored:
                        if raw_lcp > 0:
                            _record_rejection(raw_lcp, "recurrent_no_exact_match")
                        elif _is_bos_shifted(token_tuple, stored):
                            _record_rejection(0, "bos_mismatch")
                        else:
                            _record_rejection(0, "no_common_prefix")
                        continue
                best_key = key
                best_entry = entry
                best_len = cand

            if best_entry is None or best_key is None or best_len <= 0:
                self.misses += 1
                miss_reason = (
                    "salt_mismatch"
                    if not any_salt_matched
                    else (best_rej_reason or "no_common_prefix")
                )
                return CacheLookupResult(
                    None,
                    0,
                    None,
                    None,
                    miss_reason=miss_reason,
                    best_rejected_len=best_rej_len,
                    best_rejected_reason=best_rej_reason,
                )

            self._entries.move_to_end(best_key)
            self.hits += 1
            restored = [
                _restore_layer(
                    layer_snap,
                    match_len=best_len,
                    use_buffered_rotating=use_buffered_rotating,
                    buffer_size=buffer_size,
                )
                for layer_snap in best_entry.layers
            ]
            drafter_restored: Optional[list[Any]] = None
            if best_entry.drafter_layers is not None:
                if best_len == len(best_entry.token_ids):
                    d_match = best_entry.drafter_token_len
                else:
                    drop_tail = len(best_entry.token_ids) - best_len
                    d_match = best_entry.drafter_token_len - drop_tail
                    if d_match <= 0 or any(
                        not dl.trimmable for dl in best_entry.drafter_layers
                    ):
                        d_match = 0
                if d_match > 0:
                    drafter_restored = [
                        _restore_layer(
                            dl_snap,
                            match_len=(
                                min(d_match, dl_snap.offset)
                                if dl_snap.kind in ("kv", "qsa_kv", "rotating")
                                else d_match
                            ),
                            use_buffered_rotating=use_buffered_rotating,
                            buffer_size=buffer_size,
                        )
                        for dl_snap in best_entry.drafter_layers
                    ]
            drafter_last_hidden = (
                _array_view(best_entry.drafter_last_hidden)
                if drafter_restored is not None and best_len == len(best_entry.token_ids)
                else None
            )
            rd = _array_view(best_entry.rope_deltas)
            return CacheLookupResult(
                restored,
                best_len,
                rd,
                drafter_restored,
                drafter_last_hidden=drafter_last_hidden,
                best_rejected_len=best_rej_len if best_rej_len > best_len else 0,
                best_rejected_reason=(
                    best_rej_reason if best_rej_len > best_len else None
                ),
            )

    def has_exact(
        self,
        token_ids: Sequence[int],
        *,
        extra_hash: int = 0,
    ) -> bool:
        """True if ``token_ids`` (with ``extra_hash``) is already resident as an
        exact entry or as a prefix of a trimmable non-recurrent entry, touching
        its LRU recency. Used by `POST /v1/cache/warm` to skip redundant prefill."""
        token_tuple = tuple(int(t) for t in token_ids)
        n = len(token_tuple)
        if n <= 0:
            return False
        eh = int(extra_hash)
        key = (eh, token_tuple)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return True
            for cand_key, entry in self._entries.items():
                if entry.extra_hash != eh:
                    continue
                if entry.min_match_len < len(entry.token_ids) and len(entry.token_ids) >= n:
                    if entry.token_ids[:n] == token_tuple:
                        self._entries.move_to_end(cand_key)
                        return True
            return False

    def lookup(
        self,
        token_ids: Sequence[int],
        *,
        extra_hash: int = 0,
        extra_hash_fn: Optional[Callable[[int], int]] = None,
        max_prefix_tokens: Optional[int] = None,
        min_prefix_tokens: int = 0,
        suffix_is_text_only: Optional[Callable[[int], bool]] = None,
        boundary_is_valid: Optional[Callable[[int], bool]] = None,
        use_buffered_rotating: bool = False,
        buffer_size: int = 64,
    ) -> tuple[Optional[list[Any]], int, Optional[mx.array]]:
        res = self.lookup_full(
            token_ids,
            extra_hash=extra_hash,
            extra_hash_fn=extra_hash_fn,
            max_prefix_tokens=max_prefix_tokens,
            min_prefix_tokens=min_prefix_tokens,
            suffix_is_text_only=suffix_is_text_only,
            boundary_is_valid=boundary_is_valid,
            use_buffered_rotating=use_buffered_rotating,
            buffer_size=buffer_size,
        )
        return res.layers, res.matched_tokens, res.rope_deltas

    def store(
        self,
        token_ids: Sequence[int],
        prompt_cache: Sequence[Any],
        *,
        extra_hash: int = 0,
        trim_tail: int = 0,
        cache_trim_tail: Optional[int] = None,
        rope_deltas: Optional[mx.array] = None,
        layer_fallbacks: Optional[dict[int, _LayerSnapshot]] = None,
        allow_kv_compact: bool = True,
        drafter_cache: Optional[Sequence[Any]] = None,
        drafter_trim_tail: int = 0,
        drafter_target_len: Optional[int] = None,
        drafter_last_hidden: Optional[mx.array] = None,
    ) -> bool:
        target_len = len(token_ids) - int(trim_tail)
        kv_trim = int(trim_tail) if cache_trim_tail is None else int(cache_trim_tail)
        if target_len <= 0 or kv_trim < 0 or not prompt_cache:
            return False

        staged_tracker = _StagedBackingTracker(self._backing_tracker, self._lock)
        layers: list[_LayerSnapshot] = []
        for idx, c in enumerate(prompt_cache):
            snap = _snapshot_layer(
                c,
                trim_tail=kv_trim,
                target_len=target_len,
                allow_kv_compact=allow_kv_compact,
                backing_tracker=staged_tracker,
            )
            if snap is None and layer_fallbacks is not None:
                fb = layer_fallbacks.get(idx)
                if fb is not None and (fb.offset == target_len or fb.kind == "arrays"):
                    snap = fb
            if snap is None:
                return False
            layers.append(snap)

        drafter_layers: Optional[list[_LayerSnapshot]] = None
        d_target = 0
        if drafter_cache:
            d_raw_target = (
                target_len if drafter_target_len is None else int(drafter_target_len)
            )
            if int(drafter_trim_tail) >= 0 and d_raw_target > 0:
                d_snaps: list[_LayerSnapshot] = []
                d_ok = True
                for dc in drafter_cache:
                    d_snap = _snapshot_layer(
                        dc,
                        trim_tail=int(drafter_trim_tail),
                        target_len=d_raw_target,
                        allow_kv_compact=allow_kv_compact,
                        backing_tracker=staged_tracker,
                    )
                    if d_snap is None:
                        d_ok = False
                        break
                    d_snaps.append(d_snap)
                if d_ok and d_snaps:
                    drafter_layers = d_snaps
                    if drafter_target_len is None:
                        d_offsets = [
                            s.offset
                            for s in _iter_leaf_snapshots(d_snaps)
                            if s.kind in ("kv", "qsa_kv", "rotating")
                        ]
                        if d_offsets and len(set(d_offsets)) == 1:
                            d_target = d_offsets[0]
                        else:
                            d_target = d_raw_target
                    else:
                        d_target = d_raw_target

        rd_view = _array_view(rope_deltas)
        dh_view = (
            mx.contiguous(drafter_last_hidden)
            if drafter_layers is not None and drafter_last_hidden is not None
            else None
        )
        detach_for_cache(layers, drafter_layers, rd_view, dh_view)
        all_snaps = list(layers)
        if drafter_layers:
            all_snaps.extend(drafter_layers)

        key = (extra_hash, tuple(int(t) for t in token_ids[:target_len]))
        entry = _CacheEntry(
            extra_hash=extra_hash,
            token_ids=key[1],
            layers=layers,
            min_match_len=max((s.min_offset for s in layers), default=0),
            nbytes=0,
            rope_deltas=rd_view,
            needs_compact=any(s.needs_compact for s in all_snaps),
            drafter_layers=drafter_layers,
            drafter_token_len=d_target,
            drafter_last_hidden=dh_view,
        )
        entry.nbytes = _compute_entries_bytes([entry])

        with self._lock:
            if self.memory_max_bytes > 0 and entry.nbytes > self.memory_max_bytes:
                self._rearm_compaction_for_tokens_locked(staged_tracker.existing_tokens)
                return False
            self._evict_key_locked(key)
            projected = _compute_entries_bytes([*self._entries.values(), entry])
            needed_bytes = max(0, projected - self._total_bytes)
            if not self._make_room_locked(needed_bytes, candidate_entry=entry):
                self._rearm_compaction_for_tokens_locked(staged_tracker.existing_tokens)
                return False
            self._entries[key] = entry
            self._backing_tracker.commit(staged_tracker.pending)
            self._recompute_total_bytes_locked()
            self.stored += 1
            return True

    def compact_pending(self) -> int:
        """Detach oversized slice views post-generation without duplicating shared KV slabs."""
        with self._lock:
            if not any(e.needs_compact for e in self._entries.values()):
                return 0

            all_snaps: list[_LayerSnapshot] = []
            for entry in self._entries.values():
                all_snaps.extend(entry.layers)
                if entry.drafter_layers:
                    all_snaps.extend(entry.drafter_layers)

            kv_by_token: dict[object, list[_LayerSnapshot]] = {}
            kv_unshared: list[_LayerSnapshot] = []
            rotating_pending: list[tuple[_LayerSnapshot, mx.array, mx.array]] = []
            qsa_index_pending: list[
                tuple[
                    _LayerSnapshot,
                    Optional[mx.array],
                    Optional[mx.array],
                    Optional[mx.array],
                ]
            ] = []
            targets: list[mx.array] = []

            for leaf in _iter_leaf_snapshots(all_snaps):
                if leaf.kind in ("kv", "qsa_kv"):
                    if leaf.backing_token is not None:
                        kv_by_token.setdefault(leaf.backing_token, []).append(leaf)
                    elif leaf.needs_compact:
                        kv_unshared.append(leaf)
                    if leaf.kind == "qsa_kv":
                        need_ik = (
                            leaf.index_keys is not None
                            and leaf.index_backing_len > leaf.offset + 256
                        )
                        need_blk = (
                            leaf.index_block_keys is not None
                            and leaf.index_block_backing_len
                            > int(leaf.index_block_keys.shape[2]) + 64
                        )
                        if need_ik or need_blk:
                            ik_c: Optional[mx.array] = None
                            ipos_c: Optional[mx.array] = None
                            iblk_c: Optional[mx.array] = None
                            if need_ik and leaf.index_keys is not None:
                                ik_c = mx.contiguous(leaf.index_keys)
                                targets.append(ik_c)
                                if leaf.index_position_ids is not None:
                                    ipos_c = mx.contiguous(leaf.index_position_ids)
                                    targets.append(ipos_c)
                            if need_blk and leaf.index_block_keys is not None:
                                iblk_c = mx.contiguous(leaf.index_block_keys)
                                targets.append(iblk_c)
                            qsa_index_pending.append((leaf, ik_c, ipos_c, iblk_c))
                elif leaf.kind == "rotating" and leaf.needs_compact:
                    if leaf.keys is not None and leaf.values is not None:
                        kc = mx.contiguous(leaf.keys)
                        vc = mx.contiguous(leaf.values)
                        targets.extend((kc, vc))
                        rotating_pending.append((leaf, kc, vc))
                    else:
                        leaf.needs_compact = False

            qsa_index_ids = {id(s) for s, _, _, _ in qsa_index_pending}
            kv_groups: list[tuple[list[_LayerSnapshot], int, mx.array, mx.array]] = []
            for group in list(kv_by_token.values()) + [[s] for s in kv_unshared]:
                if not any(s.needs_compact for s in group):
                    continue
                widest = max(group, key=lambda s: s.offset)
                if (
                    widest.keys is None
                    or widest.values is None
                    or widest.backing_len <= widest.offset + 256
                ):
                    for s in group:
                        if id(s) not in qsa_index_ids:
                            s.needs_compact = False
                    continue
                kc = _kv_contiguous(widest.keys)
                vc = _kv_contiguous(widest.values)
                _collect_detach_arrays(kc, targets)
                _collect_detach_arrays(vc, targets)
                kv_groups.append((group, widest.offset, kc, vc))

            if not targets:
                for entry in self._entries.values():
                    e_snaps = list(entry.layers) + list(entry.drafter_layers or ())
                    entry.needs_compact = any(_refresh_compact_flag(s) for s in e_snaps)
                return 0

            detach_for_cache(targets)

            resliced: list[mx.array] = []
            for group, widest_off, kc, vc in kv_groups:
                new_tok = object()
                for s in group:
                    if s.offset == widest_off:
                        s.keys = kc
                        s.values = vc
                    else:
                        s.keys = _kv_slice(kc, s.offset)
                        s.values = _kv_slice(vc, s.offset)
                        _collect_detach_arrays(s.keys, resliced)
                        _collect_detach_arrays(s.values, resliced)
                    s.backing_token = new_tok
                    s.backing_len = widest_off
                    if id(s) not in qsa_index_ids:
                        s.needs_compact = False

            for s, ik_c, ipos_c, iblk_c in qsa_index_pending:
                if ik_c is not None:
                    s.index_keys = ik_c
                    s.index_position_ids = ipos_c
                    s.index_backing_len = s.offset
                if iblk_c is not None:
                    s.index_block_keys = iblk_c
                    s.index_block_backing_len = int(iblk_c.shape[2])
                s.needs_compact = False

            for s, kc, vc in rotating_pending:
                s.keys = kc
                s.values = vc
                s.backing_token = object()
                s.backing_len = s.idx
                s.needs_compact = False

            if resliced:
                detach_for_cache(resliced)

            for entry in self._entries.values():
                e_snaps = list(entry.layers) + list(entry.drafter_layers or ())
                entry.needs_compact = any(_refresh_compact_flag(s) for s in e_snaps)
                entry.nbytes = _compute_entries_bytes([entry])
            self._recompute_total_bytes_locked()
            return len(kv_groups) + len(rotating_pending) + len(qsa_index_pending)

    def export_snapshot(
        self,
        path: str | Path,
        *,
        token_ids: Optional[Sequence[int]] = None,
        extra_hash: int = 0,
        model_id: Optional[str] = None,
        model_type: Optional[str] = None,
        template_sha256: Optional[str] = None,
        config_sha256: Optional[str] = None,
        tokenizer_sha256: Optional[str] = None,
        adapter_sha256: Optional[str] = None,
        extra_manifest: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Serialize a cached prefix entry to a self-contained ``.safetensors`` file.

        If ``token_ids`` is provided, exports the exact matching entry; otherwise
        exports the most recently used entry in the store.
        """
        with self._lock:
            if token_ids is not None:
                key = (int(extra_hash), tuple(int(t) for t in token_ids))
                entry = self._entries.get(key)
                if entry is None:
                    raise KeyError(
                        f"prefix snapshot export: no entry for extra_hash={extra_hash} "
                        f"and {len(key[1])} tokens"
                    )
            else:
                if not self._entries:
                    raise KeyError("prefix snapshot export: cache store is empty")
                entry = next(reversed(self._entries.values()))

            tensors: dict[str, mx.array] = {}

            def _pack_layer(snap: _LayerSnapshot, prefix: str) -> dict[str, Any]:
                node: dict[str, Any] = {
                    "kind": snap.kind,
                    "offset": int(snap.offset),
                    "idx": int(snap.idx),
                    "max_size": int(snap.max_size),
                    "keep": int(snap.keep),
                    "min_offset": int(snap.min_offset),
                }
                if snap.kind in ("kv", "rotating"):
                    if snap.keys is not None and snap.values is not None:
                        k_name = f"{prefix}.k"
                        v_name = f"{prefix}.v"
                        tensors[k_name] = mx.contiguous(snap.keys)
                        tensors[v_name] = mx.contiguous(snap.values)
                        node["keys"] = k_name
                        node["values"] = v_name
                    else:
                        node["keys"] = None
                        node["values"] = None
                elif snap.kind == "qsa_kv":
                    if snap.kv_bits is not None:
                        node["kv_bits"] = int(snap.kv_bits)
                        node["kv_group_size"] = int(snap.kv_group_size or 64)
                    if snap.keys is not None and snap.values is not None:
                        if _is_quant_kv_tuple(snap.keys) and _is_quant_kv_tuple(snap.values):
                            k_names = [f"{prefix}.kw", f"{prefix}.ks", f"{prefix}.kb"]
                            v_names = [f"{prefix}.vw", f"{prefix}.vs", f"{prefix}.vb"]
                            for nm, part in zip(k_names, snap.keys):
                                tensors[nm] = mx.contiguous(part)
                            for nm, part in zip(v_names, snap.values):
                                tensors[nm] = mx.contiguous(part)
                            node["keys"] = k_names
                            node["values"] = v_names
                        else:
                            k_name = f"{prefix}.k"
                            v_name = f"{prefix}.v"
                            tensors[k_name] = mx.contiguous(snap.keys)
                            tensors[v_name] = mx.contiguous(snap.values)
                            node["keys"] = k_name
                            node["values"] = v_name
                    else:
                        node["keys"] = None
                        node["values"] = None
                    if snap.index_keys is not None:
                        ik_name = f"{prefix}.ik"
                        tensors[ik_name] = mx.contiguous(snap.index_keys)
                        node["index_keys"] = ik_name
                    else:
                        node["index_keys"] = None
                    if snap.index_position_ids is not None:
                        ipos_name = f"{prefix}.ipos"
                        tensors[ipos_name] = mx.contiguous(snap.index_position_ids)
                        node["index_position_ids"] = ipos_name
                    else:
                        node["index_position_ids"] = None
                    if snap.index_block_keys is not None and snap.index_block_ratio:
                        iblk_name = f"{prefix}.iblk"
                        tensors[iblk_name] = mx.contiguous(snap.index_block_keys)
                        node["index_block_keys"] = iblk_name
                        node["index_block_ratio"] = int(snap.index_block_ratio)
                    else:
                        node["index_block_keys"] = None
                        node["index_block_ratio"] = None
                elif snap.kind == "arrays":
                    slot_names: list[Optional[str]] = []
                    for j, arr in enumerate(snap.arrays or ()):
                        if arr is None:
                            slot_names.append(None)
                        else:
                            a_name = f"{prefix}.a.{j}"
                            tensors[a_name] = mx.contiguous(arr)
                            slot_names.append(a_name)
                    node["arrays"] = slot_names
                elif snap.kind == "cache_list":
                    node["children"] = [
                        _pack_layer(ch, f"{prefix}.c.{m}")
                        for m, ch in enumerate(snap.children or ())
                    ]
                else:
                    raise ValueError(f"Unsupported layer snapshot kind: {snap.kind!r}")
                return node

            layers_meta = [_pack_layer(s, f"l.{i}") for i, s in enumerate(entry.layers)]
            drafter_meta = (
                [_pack_layer(s, f"d.{i}") for i, s in enumerate(entry.drafter_layers)]
                if entry.drafter_layers is not None
                else None
            )
            has_rope_deltas = entry.rope_deltas is not None
            if has_rope_deltas and entry.rope_deltas is not None:
                tensors["rope_deltas"] = mx.contiguous(entry.rope_deltas)
            has_drafter_hidden = entry.drafter_last_hidden is not None
            if has_drafter_hidden and entry.drafter_last_hidden is not None:
                tensors["drafter_last_hidden"] = mx.contiguous(entry.drafter_last_hidden)

            manifest: dict[str, Any] = {
                "extra_hash": int(entry.extra_hash),
                "token_ids": [int(t) for t in entry.token_ids],
                "min_match_len": int(entry.min_match_len),
                "drafter_token_len": int(entry.drafter_token_len),
                "has_rope_deltas": has_rope_deltas,
                "has_drafter_last_hidden": has_drafter_hidden,
                "model_id": model_id,
                "model_type": model_type,
                "template_sha256": template_sha256,
                "config_sha256": config_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "adapter_sha256": adapter_sha256,
                "layers": layers_meta,
                "drafter_layers": drafter_meta,
            }
            if extra_manifest:
                for mk, mv in extra_manifest.items():
                    if mk not in manifest:
                        manifest[mk] = mv

        out_path = Path(str(path)).expanduser()
        if out_path.exists():
            from heylook_llm.preset_snapshots import read_safetensors_header_metadata

            existing_meta = read_safetensors_header_metadata(out_path)
            if not existing_meta or existing_meta.get("format") != PREFIX_SNAPSHOT_FORMAT:
                raise ValueError(
                    f"Refusing to overwrite non-snapshot safetensors file: {out_path.name}"
                )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if tensors:
            mx.eval(*tensors.values())
        tmp_path = out_path.with_name(
            f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.safetensors"
        )
        try:
            mx.save_safetensors(
                str(tmp_path),
                tensors,
                metadata={
                    "format": PREFIX_SNAPSHOT_FORMAT,
                    "manifest": json.dumps(manifest, separators=(",", ":")),
                },
            )
            os.replace(tmp_path, out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return {
            "filename": out_path.name,
            "tokens": len(manifest["token_ids"]),
            "layers": len(layers_meta),
            "has_drafter": drafter_meta is not None,
            "file_bytes": int(out_path.stat().st_size),
            "model_id": model_id,
            "model_type": model_type,
        }

    def import_snapshot(
        self,
        path: str | Path,
        *,
        expected_model_type: Optional[str] = None,
        expected_template_sha256: Optional[str] = None,
        expected_config_sha256: Optional[str] = None,
        expected_tokenizer_sha256: Optional[str] = None,
        expected_adapter_sha256: Optional[str] = None,
        expected_layer_count: Optional[int] = None,
        expected_kv_bits: Optional[int] = None,
        check_kv_bits: bool = False,
        qsa_cache_cls: Optional[type] = None,
    ) -> dict[str, Any]:
        """Load and insert a ``heylook_prefix_snapshot_v1`` ``.safetensors`` snapshot."""
        in_path = Path(str(path)).expanduser()
        if not in_path.is_file():
            raise FileNotFoundError(f"prefix snapshot not found: {in_path}")

        loaded = mx.load(str(in_path), return_metadata=True)
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise ValueError(f"prefix snapshot: expected safetensors with metadata at {in_path.name}")
        tensors, metadata = loaded
        meta = dict(metadata or {})
        fmt = meta.get("format")
        if fmt != PREFIX_SNAPSHOT_FORMAT:
            raise ValueError(
                f"prefix snapshot: unsupported format {fmt!r} in {in_path.name} "
                f"(expected {PREFIX_SNAPSHOT_FORMAT!r})"
            )
        raw_manifest = meta.get("manifest")
        if not raw_manifest:
            raise ValueError(f"prefix snapshot: missing manifest metadata in {in_path.name}")
        manifest = json.loads(raw_manifest)

        snap_mt = manifest.get("model_type")
        if expected_model_type and snap_mt and snap_mt != expected_model_type:
            raise ValueError(
                f"prefix snapshot: model_type mismatch ({snap_mt!r} != {expected_model_type!r})"
            )
        snap_tpl = manifest.get("template_sha256")
        if expected_template_sha256 and snap_tpl and snap_tpl != expected_template_sha256:
            raise ValueError(
                f"prefix snapshot: template_sha256 mismatch ({snap_tpl[:12]} != {expected_template_sha256[:12]})"
            )
        if expected_config_sha256:
            snap_cfg = manifest.get("config_sha256")
            if not snap_cfg:
                raise ValueError(
                    "prefix snapshot: missing config_sha256 (re-export snapshot for this checkpoint)"
                )
            if snap_cfg != expected_config_sha256:
                raise ValueError(
                    f"prefix snapshot: config_sha256 mismatch ({snap_cfg[:12]} != {expected_config_sha256[:12]})"
                )
        if expected_tokenizer_sha256:
            snap_tok = manifest.get("tokenizer_sha256")
            if not snap_tok:
                raise ValueError(
                    "prefix snapshot: missing tokenizer_sha256 (re-export snapshot for this checkpoint)"
                )
            if snap_tok != expected_tokenizer_sha256:
                raise ValueError(
                    f"prefix snapshot: tokenizer_sha256 mismatch ({snap_tok[:12]} != {expected_tokenizer_sha256[:12]})"
                )
        snap_adapter = manifest.get("adapter_sha256")
        if expected_adapter_sha256 is not None or snap_adapter is not None:
            if snap_adapter != expected_adapter_sha256:
                raise ValueError(
                    f"prefix snapshot: adapter_sha256 mismatch ({(snap_adapter or 'none')[:12]} != {(expected_adapter_sha256 or 'none')[:12]})"
                )
        layers_meta = manifest.get("layers")
        if not isinstance(layers_meta, list) or not layers_meta:
            raise ValueError(f"prefix snapshot: invalid or empty layers list in {in_path.name}")
        if expected_layer_count is not None and len(layers_meta) != int(expected_layer_count):
            raise ValueError(
                f"prefix snapshot: layer count mismatch ({len(layers_meta)} != {expected_layer_count})"
            )
        if check_kv_bits:
            snap_kv_bits = {
                int(n["kv_bits"]) if n.get("kv_bits") is not None else None
                for n in layers_meta
                if isinstance(n, dict) and n.get("kind") == "qsa_kv"
            }
            if snap_kv_bits:
                want = None if expected_kv_bits is None else int(expected_kv_bits)
                if snap_kv_bits != {want}:
                    raise ValueError(
                        f"prefix snapshot: kv_bits mismatch ({sorted(snap_kv_bits, key=lambda x: -1 if x is None else x)} != {want!r})"
                    )

        def _unpack_layer(node: dict[str, Any]) -> _LayerSnapshot:
            kind = str(node["kind"])
            if kind in ("kv", "rotating"):
                k_name = node.get("keys")
                v_name = node.get("values")
                k_arr = tensors[k_name] if k_name is not None else None
                v_arr = tensors[v_name] if v_name is not None else None
                backing_len = int(k_arr.shape[-2]) if k_arr is not None and k_arr.ndim >= 2 else 0
                return _LayerSnapshot(
                    kind=kind,
                    keys=k_arr,
                    values=v_arr,
                    offset=int(node.get("offset", 0)),
                    idx=int(node.get("idx", 0)),
                    max_size=int(node.get("max_size", 0)),
                    keep=int(node.get("keep", 0)),
                    min_offset=int(node.get("min_offset", 0)),
                    needs_compact=False,
                    backing_token=object() if k_arr is not None else None,
                    backing_len=backing_len,
                )
            if kind == "qsa_kv":
                k_name = node.get("keys")
                v_name = node.get("values")
                ik_name = node.get("index_keys")
                ipos_name = node.get("index_position_ids")
                iblk_name = node.get("index_block_keys")
                iblk_ratio_raw = node.get("index_block_ratio")
                raw_kv_bits = node.get("kv_bits")
                raw_kv_gs = node.get("kv_group_size")
                kv_bits = int(raw_kv_bits) if raw_kv_bits is not None else None
                kv_gs = int(raw_kv_gs) if (kv_bits is not None and raw_kv_gs is not None) else None
                if isinstance(k_name, list) and len(k_name) == 3:
                    k_arr = tuple(tensors[n] for n in k_name)
                else:
                    k_arr = tensors[k_name] if k_name is not None else None
                if isinstance(v_name, list) and len(v_name) == 3:
                    v_arr = tuple(tensors[n] for n in v_name)
                else:
                    v_arr = tensors[v_name] if v_name is not None else None
                ik_arr = tensors[ik_name] if ik_name is not None else None
                ipos_arr = tensors[ipos_name] if ipos_name is not None else None
                iblk_arr = tensors[iblk_name] if iblk_name is not None else None
                iblk_ratio = (
                    int(iblk_ratio_raw)
                    if iblk_arr is not None and iblk_ratio_raw is not None and int(iblk_ratio_raw) > 0
                    else None
                )
                backing_len = _kv_backing_len(k_arr)
                ik_backing_len = int(ik_arr.shape[1]) if ik_arr is not None and ik_arr.ndim >= 2 else 0
                iblk_backing_len = (
                    int(iblk_arr.shape[2]) if iblk_arr is not None and iblk_arr.ndim == 4 else 0
                )
                resolved_cls = (
                    _native_qsa_quantized_kv_cache_class()
                    if kv_bits is not None
                    else qsa_cache_cls
                )
                return _LayerSnapshot(
                    kind="qsa_kv",
                    keys=k_arr,
                    values=v_arr,
                    index_keys=ik_arr,
                    index_position_ids=ipos_arr,
                    index_block_keys=iblk_arr if iblk_ratio is not None else None,
                    index_block_ratio=iblk_ratio,
                    kv_bits=kv_bits,
                    kv_group_size=kv_gs,
                    offset=int(node.get("offset", 0)),
                    idx=int(node.get("idx", 0)),
                    max_size=int(node.get("max_size", 0)),
                    keep=int(node.get("keep", 0)),
                    min_offset=int(node.get("min_offset", 0)),
                    needs_compact=False,
                    backing_token=object() if k_arr is not None else None,
                    backing_len=backing_len,
                    index_backing_len=ik_backing_len,
                    index_block_backing_len=iblk_backing_len if iblk_ratio is not None else 0,
                    cache_cls=resolved_cls,
                )
            if kind == "arrays":
                slot_names = node.get("arrays") or []
                arrs = [tensors[n] if n is not None else None for n in slot_names]
                return _LayerSnapshot(
                    kind="arrays",
                    min_offset=int(node.get("min_offset", 0)),
                    needs_compact=False,
                    arrays=arrs,
                )
            if kind == "cache_list":
                children = tuple(_unpack_layer(ch) for ch in (node.get("children") or []))
                return _LayerSnapshot(
                    kind="cache_list",
                    min_offset=max((ch.min_offset for ch in children), default=0),
                    needs_compact=False,
                    children=children,
                )
            raise ValueError(f"prefix snapshot: unsupported layer kind {kind!r}")

        layers = [_unpack_layer(n) for n in layers_meta]
        drafter_meta = manifest.get("drafter_layers")
        drafter_layers = (
            [_unpack_layer(n) for n in drafter_meta]
            if isinstance(drafter_meta, list)
            else None
        )
        rope_deltas = tensors["rope_deltas"] if manifest.get("has_rope_deltas") else None
        drafter_last_hidden = (
            tensors["drafter_last_hidden"]
            if drafter_layers is not None and manifest.get("has_drafter_last_hidden")
            else None
        )
        detach_for_cache(layers, drafter_layers, rope_deltas, drafter_last_hidden)

        extra_hash = int(manifest.get("extra_hash", 0))
        token_ids = tuple(int(t) for t in manifest["token_ids"])
        key = (extra_hash, token_ids)
        entry = _CacheEntry(
            extra_hash=extra_hash,
            token_ids=token_ids,
            layers=layers,
            min_match_len=int(manifest.get("min_match_len", max((s.min_offset for s in layers), default=0))),
            nbytes=0,
            rope_deltas=rope_deltas,
            needs_compact=False,
            drafter_layers=drafter_layers,
            drafter_token_len=int(manifest.get("drafter_token_len", 0)),
            drafter_last_hidden=drafter_last_hidden,
        )
        entry.nbytes = _compute_entries_bytes([entry])
        if self.memory_max_bytes > 0 and entry.nbytes > self.memory_max_bytes:
            return {
                "filename": in_path.name,
                "tokens": len(token_ids),
                "layers": len(layers),
                "has_drafter": drafter_layers is not None,
                "nbytes": entry.nbytes,
                "stored": False,
            }

        with self._lock:
            self._evict_key_locked(key)
            projected = _compute_entries_bytes([*self._entries.values(), entry])
            needed_bytes = max(0, projected - self._total_bytes)
            if not self._make_room_locked(needed_bytes, candidate_entry=entry):
                return {
                    "filename": in_path.name,
                    "tokens": len(token_ids),
                    "layers": len(layers),
                    "has_drafter": drafter_layers is not None,
                    "nbytes": entry.nbytes,
                    "stored": False,
                    "backend": "cow_prefix",
                }
            if len(self._entries) >= self.max_entries:
                oldest_key, _ = next(iter(self._entries.items()))
                self._evict_key_locked(oldest_key)
            self._entries[key] = entry
            self._recompute_total_bytes_locked()
            self.stored += 1

        return {
            "filename": in_path.name,
            "tokens": len(token_ids),
            "layers": len(layers),
            "has_drafter": drafter_layers is not None,
            "nbytes": entry.nbytes,
            "stored": True,
            "backend": "cow_prefix",
        }
