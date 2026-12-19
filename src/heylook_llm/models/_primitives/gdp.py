"""Shared ``B=1`` Gated Delta Product (GDP) multi-step Householder primitives.

Zero ``mlx_vlm`` or ``providers/`` imports. Generalizes single-step Gated Delta
Net (``gated_delta.py``, ``num_householder=1``) to multi-step Householder
updates (``num_householder >= 1``, e.g. Mistral 5 Nano/Flash ``R=3``):
- Prefill (``n > 8``) processes 64 expanded Householder steps per tile using a
  fused FP32 unit lower-triangular inverse Metal kernel (off-switch:
  ``HEYLOOK_GDP_INVERSE_KERNEL=0``) with a portable MLX fallback.
- Decode and speculative verification (``n <= 8``) reuse
  ``gated_delta._make_gated_delta_kernel`` / ``_gated_delta_ops`` so every
  verification token matches single-token recurrence bit-for-bit.
- Stores conv history via ``mx.contiguous`` (``omlx#6605``) so prefix cache
  snapshots never retain chunk-sized prefill buffers.
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .capabilities import env_enabled
from .gated_delta import (
    _gated_delta_ops,
    _make_gated_delta_kernel,
    _make_gated_delta_with_states_kernel,
)


def gdp_inverse_kernel_enabled() -> bool:
    return env_enabled("HEYLOOK_GDP_INVERSE_KERNEL", default=True)


def gdp_snapshot_rollback_enabled() -> bool:
    return env_enabled("HEYLOOK_GDP_SNAPSHOT_ROLLBACK", default=True)


@lru_cache(maxsize=8)
def _compiled_causal_silu(kernel_width: int):
    """Shapeless-compiled FP32 depthwise causal conv + SiLU (slice-free graph)."""
    k = int(kernel_width)

    @partial(mx.compile, shapeless=True)
    def _run(*args: mx.array) -> mx.array:
        slices = args[:k]
        weights = args[k:]
        y = slices[0].astype(mx.float32) * weights[0].astype(mx.float32)
        for i in range(1, k):
            y = y + slices[i].astype(mx.float32) * weights[i].astype(mx.float32)
        return (y / (1.0 + mx.exp(-y))).astype(slices[0].dtype)

    return _run


def causal_silu(x: mx.array, weight: mx.array) -> mx.array:
    """Apply depthwise causal 1-D conv and SiLU in one FP32 accumulator."""
    k = int(weight.shape[1])
    n = int(x.shape[1]) - (k - 1)
    slices = tuple(x[:, i : i + n] for i in range(k))
    weights = tuple(weight[:, i, 0] for i in range(k))
    return _compiled_causal_silu(k)(*slices, *weights)


@partial(mx.compile, shapeless=True)
def unit_l2_norm(x: mx.array) -> mx.array:
    """L2-normalize ``x`` along its last dimension in FP32."""
    v = x.astype(mx.float32)
    return (v * mx.rsqrt((v * v).sum(axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)


def _portable_inverse(lower: mx.array) -> mx.array:
    """Invert ``I + L`` by joining adjacent diagonal blocks in FP32."""
    size = int(lower.shape[-1])
    batch = lower.shape[:-2]
    inv = mx.ones((*batch, size, 1, 1), dtype=mx.float32)
    width = 1
    while width < size:
        side = 2 * width
        blocks = size // side
        tiles = lower.reshape(*batch, blocks, side, blocks, side)
        cross = mx.diagonal(tiles, axis1=-4, axis2=-2)
        cross = mx.moveaxis(cross, -1, -3)[..., width:, :width]
        a, d = inv[..., ::2, :, :], inv[..., 1::2, :, :]
        left = -(d @ cross) @ a
        inv = mx.concatenate(
            [
                mx.concatenate([a, mx.zeros_like(a)], axis=-1),
                mx.concatenate([left, d], axis=-1),
            ],
            axis=-2,
        )
        width = side
    return inv.squeeze(-3)


def _make_inverse_kernel(name: str, source: str):
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name=name, input_names=["a"], output_names=["out"], source=source
    )


_DIRECT_INVERSE = _make_inverse_kernel(
    "heylook_gdp_direct_inverse",
    """
    uint lane = thread_index_in_simdgroup;
    uint offset = thread_position_in_grid.y * 4096;
    uint col = thread_position_in_grid.x / 4;
    uint part = lane % 4;
    float vec[16];
    for (ushort j = 0; j < 16; ++j) vec[j] = 0;
    for (ushort i = 0; i < 64; ++i) {
        float sum = 0;
        auto row = a + offset + i * 64;
        for (ushort j = 0; j < (i + 3) / 4; ++j)
            sum += row[j * 4 + part] * vec[j];
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        if (part == i % 4) {
            vec[i / 4] = float(i == col) - sum;
            out[offset + i * 64 + col] = vec[i / 4];
        }
    }
""",
)

_BLOCKED_INVERSE = _make_inverse_kernel(
    "heylook_gdp_block_inverse",
    """
    uint lane = thread_index_in_simdgroup;
    uint offset = thread_position_in_grid.y * 4096;
    uint col = thread_position_in_grid.x / 4;
    uint part = lane % 4;
    uint start = col / 16;
    threadgroup float diag[1024];
    float v[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            v[i][j] = 0;
    for (int i = 0; i < 16; i++) {
        float s = 0;
        auto row = a + offset + (start * 16 + i) * 64 + start * 16;
        for (int j = 0; j < 4; j++)
            s += row[4 * j + part] * v[start][j];
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 2);
        if (part == i % 4) {
            float x = float(i == col % 16) - s;
            v[start][i / 4] = x;
            diag[start * 256 + i * 16 + col % 16] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = start + 1; i < 4; i++) {
        float tmp[4];
        for (int r = 0; r < 4; r++) {
            auto row = a + offset + (i * 16 + r * 4 + part) * 64;
            float acc = 0;
            for (uint j = start; j < i; j++) {
                float s = 0;
                for (int l = 0; l < 4; l++) {
                    for (int t = 0; t < 4; t++)
                        s += row[j * 16 + 4 * l + t] *
                             simd_shuffle(v[j][l], ushort(lane / 4 * 4 + t));
                }
                acc += s;
            }
            tmp[r] = acc;
        }
        for (int r = 0; r < 4; r++) {
            float s = 0;
            for (int j = 0; j < 4; j++)
                for (int t = 0; t < 4; t++)
                    s += diag[i * 256 + (r * 4 + part) * 16 + j * 4 + t] *
                         simd_shuffle(tmp[j], ushort(lane / 4 * 4 + t));
            v[i][r] = -s;
        }
    }
    for (int i = 0; i < 4; i++)
        for (int r = 0; r < 4; r++)
            out[offset + (i * 16 + r * 4 + part) * 64 + col] = v[i][r];
""",
)


def unit_lower_inverse(lower: mx.array) -> mx.array:
    """Invert 64x64 unit lower-triangular FP32 matrices on Metal or portable MLX."""
    if not gdp_inverse_kernel_enabled() or mx.default_device() != mx.gpu:
        return _portable_inverse(lower)
    inverse = _DIRECT_INVERSE if int(lower.shape[-3]) == 24 else _BLOCKED_INVERSE
    if inverse is None or int(lower.shape[-1]) != 64:
        return _portable_inverse(lower)
    return inverse(
        inputs=[lower],
        grid=(256, lower.size // 4096, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[lower.shape],
        output_dtypes=[mx.float32],
    )[0]


@partial(mx.compile, shapeless=True)
def _gdp_tile_carry(
    state: mx.array,
    qf_i: mx.array,
    kf_i: mx.array,
    w_i: mx.array,
    u_i: mx.array,
    scores_i: mx.array,
    gain_i: mx.array,
    gain_last_i: mx.array,
    tail_i: mx.array,
    inv_sqrt_dk: mx.array,
) -> tuple[mx.array, mx.array]:
    dtype = w_i.dtype
    h = state.astype(dtype).astype(mx.float32).swapaxes(-1, -2)
    delta = u_i - w_i.astype(mx.float32) @ h
    current = scores_i.astype(mx.float32) @ delta.astype(dtype).astype(mx.float32)
    y = (qf_i @ h) * gain_i + current
    out_i = (y * inv_sqrt_dk).astype(dtype)
    weighted = (delta * tail_i).astype(dtype).astype(mx.float32)
    next_state = state * gain_last_i + weighted.swapaxes(-1, -2) @ kf_i
    return out_i, next_state


def grouped_gdp_update(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    """Process 64 expanded Householder steps per tile, carrying FP32 state."""
    b, length, heads, dk = k.shape
    block = 64
    pad = (-length) % block
    dtype = k.dtype
    if mask is not None:
        beta = mx.where(mask[..., None], beta, 0)
        log_decay = mx.where(mask[..., None], log_decay, 0)
        q = mx.where(mask[..., None, None], q, 0)

    def _tiles(x: mx.array) -> mx.array:
        if pad:
            x = mx.pad(x, [(0, 0), (0, pad), (0, 0), (0, 0)])
        return x.reshape(b, -1, block, heads, x.shape[-1]).transpose(1, 0, 3, 2, 4)

    q_t, k_t, v_t = _tiles(q), _tiles(k), _tiles(v)
    g = mx.cumsum(_tiles(log_decay[..., None]), axis=-2)
    beta_t = _tiles(beta[..., None])
    decay = mx.exp(mx.minimum(0, g - g.swapaxes(-1, -2)))
    gain = mx.exp(g)
    kf = k_t.astype(mx.float32)
    kt = kf.swapaxes(-1, -2)
    lower = mx.tril((kf @ kt) * decay * beta_t, k=-1)
    inv = unit_lower_inverse(lower).astype(dtype)
    w = inv @ (kf * beta_t * gain).astype(dtype)
    u = inv @ (v_t * beta_t).astype(dtype)
    qf = q_t.astype(mx.float32)
    scores = mx.tril((qf @ kt) * decay).astype(dtype)
    tail = mx.exp(g[..., -1:, :] - g)
    inv_sqrt_dk = mx.array(dk**-0.5, dtype=mx.float32)

    gain_last = gain[..., -1:, :]
    output = []
    for i in range(int(k_t.shape[0])):
        out_i, state = _gdp_tile_carry(
            state,
            qf[i],
            kf[i],
            w[i],
            u[i],
            scores[i],
            gain[i],
            gain_last[i],
            tail[i],
            inv_sqrt_dk,
        )
        output.append(out_i)
    out = mx.stack(output, axis=1).swapaxes(2, 3)
    return out.reshape(b, -1, heads, v.shape[-1])[:, :length], state


def step_gdp_update(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
    *,
    return_all_states: bool = False,
) -> tuple[Any, ...]:
    """Run exact token-by-token Gated Delta recurrence for decode and short verify.

    When ``return_all_states=True``, returns ``(y, final_state, all_states)``
    where ``all_states`` has shape ``(batch, seq_len, hv, dv, dk)`` so callers
    can slice rollback states directly without replaying the verify block
    (``omlx#6580``).
    """
    batch, seq_len, hk, dk = q.shape
    hv, dv = int(v.shape[-2]), int(v.shape[-1])
    can_metal = (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and dk % 32 == 0
        and dv % 4 == 0
    )
    if return_all_states:
        if can_metal and g.ndim == 3:
            kernel = _make_gated_delta_with_states_kernel(has_mask=mask is not None)
            if kernel is not None:
                inputs: list[Any] = [q, k, v, g, beta, state, seq_len]
                if mask is not None:
                    inputs.append(mask)
                return tuple(
                    kernel(
                        inputs=inputs,
                        template=[
                            ("InT", q.dtype),
                            ("StT", state.dtype),
                            ("Dk", dk),
                            ("Dv", dv),
                            ("Hk", hk),
                            ("Hv", hv),
                            ("StateT", seq_len),
                        ],
                        grid=(32, dv, batch * hv),
                        threadgroup=(32, 4, 1),
                        output_shapes=[
                            (batch, seq_len, hv, dv),
                            state.shape,
                            (batch, seq_len, hv, dv, dk),
                        ],
                        output_dtypes=[q.dtype, state.dtype, state.dtype],
                    )
                )
        return _gated_delta_ops(q, k, v, g, beta, state, mask, state_steps=seq_len)

    if can_metal:
        kernel = _make_gated_delta_kernel(has_mask=mask is not None, vectorized=g.ndim == 4)
        if kernel is not None:
            inputs = [q, k, v, g, beta, state, seq_len]
            if mask is not None:
                inputs.append(mask)
            return tuple(
                kernel(
                    inputs=inputs,
                    template=[
                        ("InT", q.dtype),
                        ("StT", state.dtype),
                        ("Dk", dk),
                        ("Dv", dv),
                        ("Hk", hk),
                        ("Hv", hv),
                    ],
                    grid=(32, dv, batch * hv),
                    threadgroup=(32, 4, 1),
                    output_shapes=[(batch, seq_len, hv, dv), state.shape],
                    output_dtypes=[q.dtype, state.dtype],
                )
            )
    return _gated_delta_ops(q, k, v, g, beta, state, mask, state_steps=None)


class GatedDeltaProduct(nn.Module):
    """Multi-step Householder Gated Delta Product linear-attention mixer.

    Each token decays the recurrent state once, applies ``R`` Householder
    rank-1 updates, and reads out with normalized ``Q``.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        n_qk_heads: int,
        qk_head_dim: int,
        v_head_dim: int,
        num_householder: int,
        conv_kernel_size: int,
        decay_lower_bound: Optional[float],
        rms_norm_eps: float,
        linear_cls: type[nn.Linear] = nn.Linear,
    ) -> None:
        super().__init__()
        self.h = int(n_qk_heads)
        self.dk = int(qk_head_dim)
        self.dv = int(v_head_dim)
        self.r = int(num_householder)
        self.width = int(conv_kernel_size)
        self.lower_bound = decay_lower_bound
        self.eps = float(rms_norm_eps)
        self.q_size = self.h * self.dk
        self.k_size = self.q_size * self.r
        out_dim = self.h * self.dv
        channels = self.q_size + self.k_size + out_dim * self.r
        self.qkv = linear_cls(hidden_size, channels, bias=False)
        self.conv = nn.Conv1d(
            channels, channels, self.width, groups=channels, bias=False
        )
        self.wo_gate = linear_cls(hidden_size, out_dim, bias=False)
        self.w_decay = linear_cls(hidden_size, self.h, bias=False)
        self.w_beta = linear_cls(hidden_size, self.h * self.r, bias=False)
        self.A_log = mx.zeros((self.h,))
        self.dt_bias = mx.zeros((self.h,))
        self.o_norm = mx.ones((out_dim,))
        self.wo = linear_cls(out_dim, hidden_size, bias=False)

    def __call__(
        self,
        x: mx.array,
        cache: Any = None,
        *,
        gdn_states: Optional[list[Any]] = None,
    ) -> mx.array:
        b, n, _ = x.shape
        mask = (
            cache.make_mask(n)
            if cache is not None and hasattr(cache, "make_mask")
            else None
        )
        qkv = self.qkv(x)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        pre_history, pre_state = cache.state if cache is not None else (None, None)
        history, state = pre_history, pre_state
        if history is None:
            history = mx.zeros((b, self.width - 1, qkv.shape[-1]), dtype=x.dtype)
        conv_input = mx.concatenate([history, qkv], axis=1)
        if cache is not None:
            if getattr(cache, "lengths", None) is None:
                # Materialize owned tail slice (omlx#6605) on prefills so
                # prefix-cache snapshots never retain full chunk buffers while
                # decode/verify steps skip the extra copy.
                conv_tail = conv_input[:, n:]
                cache[0] = mx.contiguous(conv_tail) if n > 8 else conv_tail
            else:
                end = mx.clip(cache.lengths, 0, n)
                idx = end[:, None] + mx.arange(self.width - 1)
                cache[0] = mx.take_along_axis(conv_input, idx[..., None], axis=1)
            cache.advance(n)

        q, k, v = mx.split(
            causal_silu(conv_input, self.conv.weight),
            [self.q_size, self.q_size + self.k_size],
            axis=-1,
        )
        q = q.reshape(b, n, self.h, self.dk)
        k = k.reshape(b, n, self.h, self.r, self.dk).swapaxes(2, 3).flatten(1, 2)
        v = v.reshape(b, n, self.h, self.r, self.dv).swapaxes(2, 3).flatten(1, 2)
        beta = (
            self.w_beta(x)
            .reshape(b, n, self.h, self.r)
            .swapaxes(2, 3)
            .flatten(1, 2)
        )
        beta = mx.sigmoid(beta.astype(mx.float32))
        dt = self.w_decay(x).astype(mx.float32) + self.dt_bias
        dt = mx.where(dt <= 20, mx.log(1 + mx.exp(dt)), dt)
        log_g = -mx.exp(self.A_log.astype(mx.float32)) * dt
        if self.lower_bound is not None:
            log_g = mx.maximum(log_g, self.lower_bound)
        if mask is not None:
            mask = mx.repeat(mask, self.r, axis=1)
        if state is None:
            state = mx.zeros((b, self.h, self.dv, self.dk), dtype=mx.float32)

        q = mx.repeat(unit_l2_norm(q), self.r, axis=1)
        k = unit_l2_norm(k)
        padding = [(0, 0), (0, 0), (0, self.r - 1), (0, 0)]
        capture_snapshot = (
            gdn_states is not None
            and cache is not None
            and n <= 8
            and gdp_snapshot_rollback_enabled()
            and getattr(cache, "lengths", None) is None
            and getattr(cache, "left_padding", None) is None
        )
        if n > 8:
            g = mx.pad(log_g[:, :, None], padding).flatten(1, 2)
            y, state = grouped_gdp_update(q, k, v, g, beta, state, mask)
            if gdn_states is not None:
                gdn_states.append(("recompute", pre_history, pre_state, x))
        elif capture_snapshot:
            g = mx.pad(
                mx.exp(log_g)[:, :, None], padding, constant_values=1
            ).flatten(1, 2)
            y, state, all_states = step_gdp_update(
                q * (self.dk**-0.5),
                k,
                v,
                g,
                beta,
                state,
                mask,
                return_all_states=True,
            )
            token_states = all_states[:, self.r - 1 :: self.r]
            gdn_states.append(("snapshot", token_states, conv_input, self.width))
        else:
            g = mx.pad(
                mx.exp(log_g)[:, :, None], padding, constant_values=1
            ).flatten(1, 2)
            y, state = step_gdp_update(
                q * (self.dk**-0.5), k, v, g, beta, state, mask
            )
            if gdn_states is not None:
                gdn_states.append(("recompute", pre_history, pre_state, x))
        if cache is not None:
            cache[1] = state
        y = y[:, self.r - 1 :: self.r].reshape(b, n, -1)
        # Gate before per-value-head RMSNorm (Mamba2 / GDP convention).
        gated = y.astype(mx.float32) * nn.silu(self.wo_gate(x).astype(mx.float32))
        normed = mx.fast.rms_norm(
            gated.reshape(b, n, self.h, self.dv), None, self.eps
        )
        return self.wo((normed.flatten(2) * self.o_norm).astype(x.dtype))


__all__ = [
    "GatedDeltaProduct",
    "causal_silu",
    "gdp_inverse_kernel_enabled",
    "gdp_snapshot_rollback_enabled",
    "grouped_gdp_update",
    "step_gdp_update",
    "unit_l2_norm",
    "unit_lower_inverse",
]
