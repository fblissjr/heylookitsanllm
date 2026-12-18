"""Shared Dynamic Sparse Attention (DSA) Lightning Indexer and Sparse MQA primitives.

Zero ``mlx_vlm`` or ``providers/`` imports. Stores ``index_keys`` concatenated
alongside MQA keys inside standard ``KVCache`` so CoW prefix caching,
trimming, rollback, and quantization work automatically without a bespoke
cache class.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .caches import create_attention_mask


def round_fp8(
    x: mx.array, group_size: int = 32, scale: Optional[mx.array] = None
) -> mx.array:
    """E4M3 round-trip using a power-of-two scale per block."""
    blocks = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group_size)
    if scale is None:
        amax = mx.max(mx.abs(blocks), axis=-1)
        scale = mx.power(2.0, mx.ceil(mx.log2(mx.maximum(amax / 448.0, 2.0**-126))))
    scale = scale[..., None]
    values = mx.to_fp8(mx.clip(blocks / scale, -448.0, 448.0))
    return (mx.from_fp8(values, mx.float32) * scale).reshape(x.shape).astype(x.dtype)


class DSALightningIndexer(nn.Module):
    """Top-k token scorer for Dynamic Sparse Attention (DSA)."""

    def __init__(
        self,
        *,
        hidden_size: int,
        n_heads: int,
        head_dim: int,
        norm_eps: float = 1e-6,
        fp8_indexer: bool = False,
        linear_cls: type[nn.Linear] = nn.Linear,
    ) -> None:
        super().__init__()
        self.heads = int(n_heads)
        self.dim = int(head_dim)
        self.fp8 = bool(fp8_indexer)
        self.q_input_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        self.wq_b = linear_cls(hidden_size, self.heads * self.dim, bias=False)
        self.wk = linear_cls(hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=norm_eps)
        self.weights_proj = linear_cls(hidden_size, self.heads, bias=False)

    def keys(self, x: mx.array) -> mx.array:
        k = self.k_norm(self.wk(x))
        return round_fp8(k, self.dim) if self.fp8 else k

    def __call__(self, x: mx.array, keys: mx.array) -> mx.array:
        q = self.wq_b(self.q_input_norm(x)).reshape(*x.shape[:2], self.heads, self.dim)
        if self.fp8:
            q = round_fp8(q, self.dim)
        scores = nn.relu(q @ keys.swapaxes(-1, -2))
        weights = (
            self.weights_proj(x).astype(mx.float32) * ((self.dim * self.heads) ** -0.5)
        )
        return (scores * weights[..., None]).sum(axis=2)


def single_tile_mqa_attention(
    q: mx.array, k: mx.array, v: mx.array, mask: Any
) -> mx.array:
    """Match a single 64-key MQA tile, rounding probabilities before multiplying V."""
    _, n, _, d = q.shape
    length = int(k.shape[2])
    qf = q.swapaxes(1, 2).astype(mx.float32)
    scores = (qf @ k.astype(mx.float32).swapaxes(-1, -2)) * (
        (d**-0.5) * math.log2(math.e)
    )
    if isinstance(mask, str):
        mask = mx.arange(length) <= mx.arange(length - n, length)[:, None]
    if mask is not None:
        scores = (
            mx.where(mask, scores, -mx.inf)
            if mask.dtype == mx.bool_
            else scores + mask
        )
    maximum = scores.max(-1, keepdims=True)
    maximum = mx.where(mx.isfinite(maximum), maximum, 0)
    weights = mx.exp((scores - maximum) * math.log(2))
    values = weights.astype(q.dtype).astype(mx.float32) @ v.astype(mx.float32)
    denom = mx.maximum(1, weights.sum(-1, keepdims=True))
    return (values / denom).astype(q.dtype).swapaxes(1, 2)


class SparseMQAAttention(nn.Module):
    """NoPE Multi-Query Attention with DSA Lightning Indexer top-k selection."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        head_dim: int,
        dsa: dict[str, Any],
        linear_cls: type[nn.Linear] = nn.Linear,
    ) -> None:
        super().__init__()
        self.heads = int(num_attention_heads)
        self.dim = int(head_dim)
        self.topk = int(dsa["topk"])
        self.fp8 = bool(dsa.get("fp8_kv_cache", False))
        self.wq = linear_cls(hidden_size, self.heads * self.dim, bias=False)
        self.wk = linear_cls(hidden_size, self.dim, bias=False)
        self.wv = linear_cls(hidden_size, self.dim, bias=False)
        self.wo = linear_cls(self.heads * self.dim, hidden_size, bias=False)
        self.indexer = DSALightningIndexer(
            hidden_size=hidden_size,
            n_heads=int(dsa["n_heads"]),
            head_dim=int(dsa["head_dim"]),
            norm_eps=float(dsa.get("norm_eps", 1e-6)),
            fp8_indexer=bool(dsa.get("fp8_indexer", False)),
            linear_cls=linear_cls,
        )

    def __call__(self, x: mx.array, cache: Any = None) -> mx.array:
        b, n, _ = x.shape
        q = self.wq(x).reshape(b, n, self.heads, self.dim)
        k, v = self.wk(x), self.wv(x)
        if self.fp8:
            k, v = round_fp8(k, 128), round_fp8(v, 128)
        # Concatenate index keys alongside MQA keys so standard KVCache
        # CoW slicing, rollback, and prefix cache operations move both together.
        k = mx.concatenate([k, self.indexer.keys(x)], axis=-1)[:, None]
        v = v[:, None]
        mask = create_attention_mask(x, cache)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
            if not isinstance(k, mx.array):
                k, v = cache.dequantize_for_apc()
                k, v = k.astype(q.dtype), v.astype(q.dtype)
        k, index_k = mx.split(k, [self.dim], axis=-1)

        # Match single-token decode across short verification blocks, even when
        # a block crosses the dense-to-sparse cutoff.
        if 1 < n <= 8:
            offset = int(k.shape[2]) - n
            parts = []
            for i in range(n):
                end = offset + i + 1
                visible = (
                    mask[..., i : i + 1, :end] if isinstance(mask, mx.array) else None
                )
                parts.append(
                    self._attend(
                        x[:, i : i + 1],
                        q[:, i : i + 1],
                        k[:, :, :end],
                        v[:, :, :end],
                        index_k[:, :, :end],
                        visible,
                    )
                )
            y = mx.concatenate(parts, axis=1)
        else:
            y = self._attend(x, q, k, v, index_k, mask)
        return self.wo(y.reshape(b, n, -1))

    def _attend(
        self,
        x: mx.array,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        index_k: mx.array,
        mask: Any,
    ) -> mx.array:
        if int(k.shape[2]) <= self.topk:
            if int(q.shape[1]) > 8 and int(k.shape[2]) <= 64 and q.dtype == mx.bfloat16:
                return single_tile_mqa_attention(q, k, v, mask)
            return mx.fast.scaled_dot_product_attention(
                q.swapaxes(1, 2), k, v, scale=self.dim**-0.5, mask=mask
            ).swapaxes(1, 2)

        length = int(k.shape[2])
        offset = length - int(q.shape[1])
        parts = []
        for start in range(0, int(q.shape[1]), 32):
            end = min(start + 32, int(q.shape[1]))
            scores = self.indexer(x[:, start:end], index_k)
            if isinstance(mask, mx.array):
                visible = mask[:, 0, start:end] if mask.ndim == 4 else mask[start:end]
            else:
                visible = (
                    mx.arange(length)
                    <= mx.arange(offset + start, offset + end)[:, None]
                )
            scores = mx.where(visible, scores, -mx.inf)
            ids = mx.argpartition(-scores, self.topk - 1, axis=-1)[..., : self.topk]
            ids = mx.stop_gradient(ids)
            valid = mx.take_along_axis(scores, ids, axis=-1) != -mx.inf
            keys = mx.take_along_axis(k, ids[..., None], axis=2)
            values = mx.take_along_axis(v, ids[..., None], axis=2)
            parts.append(
                mx.fast.scaled_dot_product_attention(
                    q[:, start:end],
                    keys,
                    values,
                    scale=self.dim**-0.5,
                    mask=valid[:, :, None, :],
                )
            )
        return mx.concatenate(parts, axis=1)


__all__ = [
    "DSALightningIndexer",
    "SparseMQAAttention",
    "round_fp8",
    "single_tile_mqa_attention",
]
