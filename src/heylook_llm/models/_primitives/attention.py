"""Pure-MLX attention, KV-state inspection, and logit projection primitives.

Supports standard Metal SDPA (including native ``window_size`` and ``sinks``),
uniform quantized KV caches, and duck-typed TurboQuant KV caches with zero
``mlx_vlm`` imports.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import mlx.core as mx
from mlx.utils import tree_map

from .capabilities import (
    apple_gpu_generation,
    env_enabled,
    mlx_sdpa_supports_window_size,
)

# On Apple GPU gen 13/14, MLX's two-pass vector kernel is the fast and accurate
# route for short D=512 queries, but only while gqa * q_len <= 24: 32 spills
# (1024 threads/TG) and more has no kernel. MLX (#5205) sends q_len > 1 and
# short keys to unfused BF16 unless its MLX_SDPA_D512_MIN_KL cutoff is 0. Half
# precision only: the float32 kernel allows fewer threads and raises.
_D512_VERIFY_MAX_SIMDS = 24
_D512_VERIFY_MAX_Q = 8


def _d512_verify_chunk_size(
    queries: mx.array,
    keys: Any,
    values: Any,
    mask: Any,
    sinks: Optional[mx.array],
    window_size: Optional[int],
) -> Optional[int]:
    if (
        window_size is not None
        or sinks is not None
        or not hasattr(queries, "shape")
        or queries.ndim != 4
        or not hasattr(keys, "shape")
        or keys.ndim != 4
        or int(queries.shape[-1]) != 512
        or int(values.shape[-1]) != 512
        or queries.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    q_len = int(queries.shape[-2])
    k_len = int(keys.shape[-2])
    if not 1 <= q_len <= _D512_VERIFY_MAX_Q or q_len > k_len:
        return None
    # One query may attend to every key, so "no mask" means the same as causal.
    if not (isinstance(mask, str) and mask == "causal") and not (
        mask is None and q_len == 1
    ):
        return None
    hq, hkv = int(queries.shape[1]), int(keys.shape[1])
    if hkv <= 0 or hq % hkv != 0:
        return None
    gqa = hq // hkv
    if gqa > _D512_VERIFY_MAX_SIMDS:
        return None
    if not env_enabled("HEYLOOK_D512_VERIFY_CHUNK", default=True):
        return None
    if apple_gpu_generation() not in (13, 14):
        return None
    return _D512_VERIFY_MAX_SIMDS // gqa


def kv_sequence_length(keys: Any) -> int:
    """Return the sequence length of ``keys`` from ``cache.update_and_fetch``."""
    if isinstance(keys, mx.array) or hasattr(keys, "shape"):
        return int(keys.shape[-2])
    if type(keys) in (tuple, list):
        return int(keys[0].shape[-2])
    from .kernels.prefix_sdpa import SharedPrefixKV

    if isinstance(keys, SharedPrefixKV):
        suf_len = int(keys.suffix.shape[-2]) if keys.suffix is not None else 0
        return int(keys.prefix.shape[-2]) + suf_len
    # Duck-typed TurboQuant state tuple/NamedTuple.
    for attr in ("packed", "codes", "keys", "q"):
        part = getattr(keys, attr, None)
        if hasattr(part, "shape"):
            return int(part.shape[-2])
    if isinstance(keys, tuple) and keys and hasattr(keys[0], "shape"):
        return int(keys[0].shape[-2])
    raise TypeError(f"Cannot determine KV sequence length from {type(keys).__name__}")


def slice_kv_sequence(state: Any, end: int) -> Any:
    """Return the ``[:end]`` sequence prefix of an unquantized or quantized KV state."""
    if type(state) in (tuple, list):
        return tree_map(lambda x: x[:, :, :end, :], state)
    return state[:, :, :end, :]


def dequantize_kv_state(cache: Any, keys: Any, values: Any) -> tuple[mx.array, mx.array]:
    """Materialize plain ``[B, H, S, D]`` arrays from a cache's ``update_and_fetch`` return."""
    if isinstance(keys, mx.array) or hasattr(keys, "shape"):
        return keys, values
    if type(keys) in (tuple, list):
        return (
            mx.dequantize(
                *(mx.contiguous(x) for x in keys),
                group_size=cache.group_size,
                bits=cache.bits,
            ),
            mx.dequantize(
                *(mx.contiguous(x) for x in values),
                group_size=cache.group_size,
                bits=cache.bits,
            ),
        )
    return cache.dequantize(keys, values)


def cache_position_offset(cache: Any) -> int:
    """Processed prompt columns, independent of a cache's storage cursor."""
    if cache is None:
        return 0
    offset = getattr(cache, "offset", 0)
    if not isinstance(offset, mx.array):
        return int(offset)
    shared_offset = getattr(cache, "_offset", None)
    if shared_offset is None:
        shared_offset = getattr(cache, "_idx", None)
    if shared_offset is not None:
        return int(shared_offset)
    return int(offset.max().item()) if offset.size else 0


def align_attention_mask_to_scores(mask: Any, scores: mx.array) -> Any:
    """Broadcast an attention mask onto ``scores`` without mis-aligning batch vs heads."""
    if mask is None or isinstance(mask, str):
        return mask
    if (
        scores.ndim == 5
        and mask.ndim == 4
        and mask.shape[1] == scores.shape[1] * scores.shape[2]
    ):
        return mask.reshape(mask.shape[0], *scores.shape[1:3], *mask.shape[-2:])
    while mask.ndim < scores.ndim:
        insert_at = max(mask.ndim - 2, 0)
        mask = mx.expand_dims(mask, axis=insert_at)
    return mask


def _attention_sink_logits(sinks: mx.array, queries: mx.array) -> mx.array:
    if sinks.ndim == 1:
        sinks = sinks[None, :, None, None]
    return mx.broadcast_to(sinks, (*queries.shape[:-1], 1))


def quantized_scaled_dot_product_attention(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    scale: float,
    mask: Any,
    group_size: int = 64,
    bits: int = 8,
    sinks: Optional[mx.array] = None,
) -> mx.array:
    batch, n_q_heads, seq_len, head_dim = queries.shape
    n_kv_heads = q_keys[0].shape[-3]
    n_repeats = n_q_heads // n_kv_heads

    queries = queries * scale
    if n_repeats > 1:
        queries = mx.reshape(queries, (batch, n_kv_heads, n_repeats, seq_len, head_dim))
        q_keys = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_keys)
        q_values = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_values)

    scores = mx.quantized_matmul(
        queries, *q_keys, transpose=True, group_size=group_size, bits=bits
    )
    if mask is not None:
        if isinstance(mask, str):
            q_len, k_len = scores.shape[-2:]
            q_indices = mx.arange(k_len - q_len, k_len)
            k_indices = mx.arange(k_len)
            mask = q_indices[:, None] >= k_indices[None]
        mask = align_attention_mask_to_scores(mask, scores)
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    if sinks is not None:
        sink_logits = _attention_sink_logits(
            sinks, queries.reshape(batch, n_q_heads, seq_len, head_dim)
        )
        sink_logits = sink_logits.reshape(*scores.shape[:-1], 1)
        scores = mx.concatenate([scores, sink_logits.astype(scores.dtype)], axis=-1)
    scores = mx.softmax(scores, axis=-1, precise=True)
    if sinks is not None:
        scores = scores[..., :-1]
    out = mx.quantized_matmul(
        scores, *q_values, transpose=False, group_size=group_size, bits=bits
    )
    if n_repeats > 1:
        out = mx.reshape(out, (batch, n_q_heads, seq_len, head_dim))
    return out.astype(queries.dtype)


def _sdpa_sink_prefill_compatible(
    queries: mx.array, keys: Any, mask: Any, sinks: mx.array
) -> bool:
    if queries.shape[-2] == 1 or sinks.ndim != 1:
        return False
    if mx.result_type(sinks, queries) != queries.dtype:
        return False
    if isinstance(mask, mx.array):
        score_shape = (*queries.shape[:-1], kv_sequence_length(keys))
        return (
            mx.result_type(mask, queries) == queries.dtype
            and mask.ndim <= len(score_shape)
            and all(
                m == 1 or m == s
                for m, s in zip(mask.shape[::-1], score_shape[::-1])
            )
        )
    return True


def scaled_dot_product_attention(
    queries: mx.array,
    keys: Any,
    values: Any,
    cache: Any = None,
    scale: float = 1.0,
    mask: Any = None,
    sinks: Optional[mx.array] = None,
    window_size: Optional[int] = None,
) -> mx.array:
    """Unified SDPA supporting native ``window_size``, ``sinks``, uniform KV quant, and TurboQuant."""
    if type(keys) is not mx.array and type(values) is not mx.array:
        from .kernels.prefix_sdpa import SharedPrefixKV, shared_prefix_cascade_attention

        if isinstance(keys, SharedPrefixKV) and isinstance(values, SharedPrefixKV):
            return shared_prefix_cascade_attention(
                queries, keys, values, scale=scale, sinks=sinks
            )

    # Duck-typed TurboQuant cache dispatch.
    if cache is not None and callable(getattr(cache, "decode_attention", None)):
        if sinks is not None and not _sdpa_sink_prefill_compatible(
            queries, keys, mask, sinks
        ):
            return cache.quantized_attention(
                queries,
                keys_state=keys,
                values_state=values,
                scale=scale,
                mask=mask,
                sinks=sinks,
            )
        fused_ok = (
            getattr(cache, "fused_attention_eligible", True)
            if callable(getattr(cache, "is_single_row", None))
            and cache.is_single_row()
            else not callable(getattr(cache, "is_single_row", None))
        )
        if sinks is None and fused_ok:
            if queries.shape[-2] == 1:
                return cache.decode_attention(
                    queries,
                    keys_state=keys,
                    values_state=values,
                    scale=scale,
                    mask=mask,
                )
            prefill_fn = getattr(cache, "prefill_attention", None)
            if callable(prefill_fn):
                result = prefill_fn(
                    queries,
                    keys_state=keys,
                    values_state=values,
                    scale=scale,
                    mask=mask,
                )
                if result is not None:
                    return result
        deq_k, deq_v = cache.dequantize(keys, values)
        return mx.fast.scaled_dot_product_attention(
            queries,
            deq_k.astype(queries.dtype),
            deq_v.astype(queries.dtype),
            scale=scale,
            mask=mask,
            sinks=sinks,
        )

    if cache is not None and hasattr(cache, "bits"):
        return quantized_scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=mask,
            group_size=cache.group_size,
            bits=cache.bits,
            sinks=sinks,
        )

    if (
        window_size is not None
        and int(window_size) > 0
        and isinstance(mask, str)
        and mask == "causal"
        and mlx_sdpa_supports_window_size()
    ):
        return mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask="causal",
            sinks=sinks,
            window_size=int(window_size),
        )

    chunk = _d512_verify_chunk_size(queries, keys, values, mask, sinks, window_size)
    if chunk is not None:
        q_len = int(queries.shape[-2])
        k_len = int(keys.shape[-2])
        with mx.config.scoped_update(MLX_SDPA_D512_MIN_KL=0):
            if q_len <= chunk:
                return mx.fast.scaled_dot_product_attention(
                    queries, keys, values, scale=scale, mask=mask
                )
            steps = []
            for r0 in range(0, q_len, chunk):
                r1 = min(r0 + chunk, q_len)
                end = k_len - q_len + r1
                steps.append(
                    mx.fast.scaled_dot_product_attention(
                        queries[:, :, r0:r1, :],
                        keys[:, :, :end, :],
                        values[:, :, :end, :],
                        scale=scale,
                        mask="causal",
                    )
                )
        return mx.concatenate(steps, axis=2)

    return mx.fast.scaled_dot_product_attention(
        queries,
        keys,
        values,
        scale=scale,
        mask=mask,
        sinks=sinks,
    )


def ensure_fused_sdpa(
    q: mx.array, k: mx.array, v: mx.array, scale: float, mask: Any = None
) -> mx.array:
    """Pad non-power-of-two vision head dims (e.g. 72 -> 80) to hit MLX's fused SDPA kernel."""
    fused_dims = (64, 80, 128)
    d = q.shape[-1]
    target = next((t for t in fused_dims if d <= t), d)
    if target != d:
        pad = [(0, 0)] * (q.ndim - 1) + [(0, target - d)]
        q, k, v = mx.pad(q, pad), mx.pad(k, pad), mx.pad(v, pad)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)[
        ..., :d
    ]


def project_logits(
    hidden_states: mx.array,
    projection: Callable[[mx.array], mx.array],
    logits_to_keep: Optional[int] = 0,
) -> mx.array:
    """Project only requested trailing positions; zero/None keeps all logits."""
    if logits_to_keep:
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep must be nonnegative")
        hidden_states = hidden_states[:, -logits_to_keep:, :]
    return projection(hidden_states)


__all__ = [
    "align_attention_mask_to_scores",
    "cache_position_offset",
    "dequantize_kv_state",
    "ensure_fused_sdpa",
    "kv_sequence_length",
    "project_logits",
    "quantized_scaled_dot_product_attention",
    "scaled_dot_product_attention",
    "slice_kv_sequence",
]
