"""Shared ``B=1`` Gated Delta Net primitives.

Routes GPU updates through ``mx.fast.gated_delta_update`` (with native NAX
chunked prefill, mask support, and ``intermediate_states`` rollback capture)
whenever enabled and supported, falling back to MLX Metal / reference ops
kernels otherwise. Zero ``mlx_vlm`` or ``providers/`` imports.
"""

from __future__ import annotations

from functools import lru_cache, partial
import os
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .capabilities import native_gdn_caps, native_gdn_enabled

ENV_GDN_FUSED_CONV = "HEYLOOK_GDN_FUSED_CONV"
_GDN_FUSED_CONV_MAX_T = 8
_GDN_FUSED_CONV_MAX_K = 8


def gdn_fused_conv_enabled() -> bool:
    """Whether the fused small-T GDN Conv1d+SiLU+state kernel is enabled (default True)."""
    raw = os.environ.get(ENV_GDN_FUSED_CONV)
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "off", "false", "no", "disabled")


@partial(mx.compile, shapeless=True)
def compute_g(a_log: mx.array, a: mx.array, dt_bias: mx.array) -> mx.array:
    return mx.exp(-mx.exp(a_log.astype(mx.float32)) * nn.softplus(a + dt_bias))


@partial(mx.compile, shapeless=True)
def compute_g_beta(
    a_log: mx.array, a: mx.array, b: mx.array, dt_bias: mx.array
) -> tuple[mx.array, mx.array]:
    return compute_g(a_log, a, dt_bias), mx.sigmoid(b)


@lru_cache(maxsize=4)
def _make_gated_delta_kernel(has_mask: bool = False, vectorized: bool = False):
    if not mx.metal.is_available():
        return None
    mask_source = "mask[b_idx * T + t]" if has_mask else "true"
    if vectorized:
        g_setup = "auto g_ = g + (b_idx * T * Hv + hv_idx) * Dk;"
        g_access = "g_[s_idx]"
        g_advance = "g_ += Hv * Dk;"
    else:
        g_setup = "auto g_ = g + b_idx * T * Hv;"
        g_access = "g_[hv_idx]"
        g_advance = "g_ += Hv;"
    source = f"""
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {{
          state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
        }}
        {g_setup}
        auto beta_ = beta + b_idx * T * Hv;
        for (int t = 0; t < T; ++t) {{
          if ({mask_source}) {{
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] * {g_access};
              kv_mem += state[i] * k_[s_idx];
            }}
            kv_mem = simd_sum(kv_mem);
            auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + k_[s_idx] * delta;
              out += state[i] * q_[s_idx];
            }}
            out = simd_sum(out);
            if (thread_index_in_simdgroup == 0) {{
              y[dv_idx] = static_cast<InT>(out);
            }}
          }} else {{
            y[dv_idx] = static_cast<InT>(0);
          }}
          q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv;
          {g_advance}
          beta_ += Hv;
        }}
        for (int i = 0; i < n_per_t; ++i) {{
          o_state[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
        }}
    """
    inputs = ["q", "k", "v", "g", "beta", "state_in", "T"]
    if has_mask:
        inputs.append("mask")
    suffix = ("_vec" if vectorized else "") + ("_mask" if has_mask else "")
    return mx.fast.metal_kernel(
        name=f"heylook_gated_delta_step{suffix}",
        input_names=inputs,
        output_names=["y", "state_out"],
        source=source,
    )


@lru_cache(maxsize=2)
def _make_gated_delta_with_states_kernel(has_mask: bool = False):
    if not mx.metal.is_available():
        return None
    mask_source = "mask[b_idx * T + t]" if has_mask else "true"
    source = f"""
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        states += ((b_idx * StateT * Hv + hv_idx) * Dv) * Dk;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        auto states_ = states + dv_idx * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {{
          state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
        }}
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;
        for (int t = 0; t < T; ++t) {{
          if ({mask_source}) {{
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] * g_[hv_idx];
              kv_mem += state[i] * k_[s_idx];
            }}
            kv_mem = simd_sum(kv_mem);
            auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + k_[s_idx] * delta;
              out += state[i] * q_[s_idx];
            }}
            out = simd_sum(out);
            if (thread_index_in_simdgroup == 0) {{
              y[dv_idx] = static_cast<InT>(out);
            }}
          }} else {{
            y[dv_idx] = static_cast<InT>(0);
          }}
          if (t < StateT) {{
            for (int i = 0; i < n_per_t; ++i) {{
              states_[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
            }}
          }}
          q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv;
          if (t < StateT) {{ states_ += Hv * Dv * Dk; }}
          g_ += Hv; beta_ += Hv;
        }}
        for (int i = 0; i < n_per_t; ++i) {{
          o_state[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
        }}
    """
    inputs = ["q", "k", "v", "g", "beta", "state_in", "T"]
    if has_mask:
        inputs.append("mask")
    suffix = "_mask" if has_mask else ""
    return mx.fast.metal_kernel(
        name=f"heylook_gated_delta_with_states{suffix}",
        input_names=inputs,
        output_names=["y", "state_out", "states"],
        source=source,
    )


def _gated_delta_ops(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
    state_steps: Optional[int] = None,
):
    b, seq_len, hk, _dk = q.shape
    hv = v.shape[-2]
    if (repeat := hv // hk) > 1:
        q = mx.repeat(q, repeat, -2)
        k = mx.repeat(k, repeat, -2)
    ys = []
    states = []
    for t in range(seq_len):
        old_state = state
        decay = g[:, t, :, None, None] if g.ndim == 3 else g[:, t, :, None, :]
        state = state * decay
        kv_mem = (state * k[:, t, :, None, :]).sum(axis=-1)
        delta = (v[:, t] - kv_mem) * beta[:, t, :, None]
        state = state + k[:, t, :, None, :] * delta[..., None]
        y = (state * q[:, t, :, None, :]).sum(axis=-1)
        if mask is not None:
            valid = mask[:, t]
            state = mx.where(valid[:, None, None, None], state, old_state)
            y = mx.where(valid[:, None, None], y, 0)
        ys.append(y.astype(q.dtype))
        if state_steps is not None and t < state_steps:
            states.append(state)
    y_out = mx.stack(ys, axis=1)
    if state_steps is None:
        return y_out, state
    stacked = (
        mx.stack(states, axis=1)
        if states
        else mx.zeros((b, 0, *state.shape[1:]), dtype=state.dtype)
    )
    return y_out, state, stacked


def run_native_gdn(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array],
    mask: Optional[mx.array] = None,
    state_steps: Optional[int] = None,
    *,
    caps: Optional[tuple[bool, bool, bool]] = None,
    enabled: Optional[bool] = None,
):
    """Run ``mx.fast.gated_delta_update`` when available, or return ``None`` to fall back."""
    if not (native_gdn_enabled() if enabled is None else enabled):
        return None
    if mx.default_device() != mx.gpu:
        return None
    fn = getattr(getattr(mx, "fast", None), "gated_delta_update", None)
    if not callable(fn):
        return None

    avail, has_mask, has_inter = native_gdn_caps() if caps is None else caps
    if not avail:
        return None
    if mask is not None and not has_mask:
        return None
    if state_steps is not None and state_steps > 0 and not has_inter:
        return None

    state_dtype = state.dtype if state is not None else mx.float32
    try:
        if state_steps is None:
            y, new_state = fn(q, k, v, g, beta, initial_state=state, mask=mask)
            if new_state.dtype != state_dtype:
                new_state = new_state.astype(state_dtype)
            return y, new_state
        if state_steps == 0:
            y, new_state = fn(q, k, v, g, beta, initial_state=state, mask=mask)
            if new_state.dtype != state_dtype:
                new_state = new_state.astype(state_dtype)
            empty = mx.zeros((q.shape[0], 0, *new_state.shape[1:]), dtype=state_dtype)
            return y, new_state, empty
        y, all_states = fn(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            mask=mask,
            intermediate_states=True,
        )
        final_state = all_states[-1]
        stacked = mx.swapaxes(all_states[:state_steps], 0, 1)
        if final_state.dtype != state_dtype:
            final_state = final_state.astype(state_dtype)
        if stacked.dtype != state_dtype:
            stacked = stacked.astype(state_dtype)
        return y, final_state, stacked
    except (TypeError, ValueError, RuntimeError):
        return None


def _try_native_gdn(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array],
    state_steps: Optional[int],
):
    return run_native_gdn(q, k, v, g, beta, state, mask=mask, state_steps=state_steps)


def gated_delta_update(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
    use_kernel: bool = True,
    state_steps: Optional[int] = None,
    cache: Any = None,
    cache_index: int = 1,
):
    if cache is not None:
        if state is not None or state_steps is not None:
            raise ValueError("The cache owns recurrent state and history retention.")
        return cache.update_recurrent(
            cache_index,
            q.shape[1],
            lambda initial, steps: gated_delta_update(
                q,
                k,
                v,
                a,
                b,
                a_log,
                dt_bias,
                state=(
                    initial
                    if initial is None or initial.shape[0] == q.shape[0]
                    else None
                ),
                mask=mask,
                use_kernel=use_kernel,
                state_steps=steps,
            ),
        )

    g, beta = compute_g_beta(a_log, a, b, dt_bias)
    batch, seq_len, hk, dk = q.shape
    hv, dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((batch, hv, dv, dk), dtype=mx.float32)

    if use_kernel and g.ndim == 3:
        native = _try_native_gdn(q, k, v, g, beta, state, mask, state_steps)
        if native is not None:
            return native

    if (
        not use_kernel
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or dk % 32 != 0
    ):
        return _gated_delta_ops(q, k, v, g, beta, state, mask, state_steps)

    if state_steps is not None:
        if g.ndim != 3:
            return _gated_delta_ops(q, k, v, g, beta, state, mask, state_steps)
        kernel = _make_gated_delta_with_states_kernel(mask is not None)
        if kernel is None:
            return _gated_delta_ops(q, k, v, g, beta, state, mask, state_steps)
        inputs = [q, k, v, g, beta, state, seq_len]
        if mask is not None:
            inputs.append(mask)
        return kernel(
            inputs=inputs,
            template=[
                ("InT", q.dtype),
                ("StT", state.dtype),
                ("Dk", dk),
                ("Dv", dv),
                ("Hk", hk),
                ("Hv", hv),
                ("StateT", int(state_steps)),
            ],
            grid=(32, dv, batch * hv),
            threadgroup=(32, 4, 1),
            output_shapes=[
                (batch, seq_len, hv, dv),
                state.shape,
                (batch, int(state_steps), hv, dv, dk),
            ],
            output_dtypes=[q.dtype, state.dtype, state.dtype],
        )

    kernel = _make_gated_delta_kernel(mask is not None, g.ndim == 4)
    if kernel is None:
        return _gated_delta_ops(q, k, v, g, beta, state, mask, None)
    inputs = [q, k, v, g, beta, state, seq_len]
    if mask is not None:
        inputs.append(mask)
    return kernel(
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


@partial(mx.compile, shapeless=True)
def precise_swiglu(h: mx.array, gate: mx.array, x: mx.array) -> mx.array:
    return (nn.silu(gate.astype(mx.float32)) * x.astype(mx.float32)).astype(h.dtype)


@partial(mx.compile, shapeless=True)
def decode_depthwise_conv(conv_input: mx.array, weight: mx.array) -> mx.array:
    out = mx.sum(conv_input.astype(mx.float32) * weight[None, :, :], axis=1)
    return out.astype(conv_input.dtype)[:, None, :]


@lru_cache(maxsize=64)
def _make_gdn_conv1d_silu_kernel(kernel_size: int, seq_len: int):
    if not mx.metal.is_available():
        return None
    k_minus_1 = int(kernel_size) - 1
    hist_len = k_minus_1 + int(seq_len)
    source = f"""
        uint c = thread_position_in_grid.x;
        if (c >= uint(C)) {{
          return;
        }}
        InT raw_hist[{hist_len}];
        float hist[{hist_len}];
        for (int i = 0; i < {k_minus_1}; ++i) {{
          InT v = conv_state[size_t(i) * size_t(C) + c];
          raw_hist[i] = v;
          hist[i] = static_cast<float>(v);
        }}
        for (int t = 0; t < {seq_len}; ++t) {{
          InT v = mixed_qkv[size_t(t) * size_t(C) + c];
          raw_hist[{k_minus_1} + t] = v;
          hist[{k_minus_1} + t] = static_cast<float>(v);
        }}
        float w[{kernel_size}];
        for (int k = 0; k < {kernel_size}; ++k) {{
          w[k] = weight[size_t(k) * size_t(C) + c];
        }}
        for (int t = 0; t < {seq_len}; ++t) {{
          float acc = 0.0f;
          for (int k = 0; k < {kernel_size}; ++k) {{
            acc += hist[t + k] * w[k];
          }}
          InT x = static_cast<InT>(acc);
          InT y = static_cast<InT>(1.0f) / (static_cast<InT>(1.0f) + static_cast<InT>(metal::precise::exp(metal::abs(static_cast<float>(x)))));
          InT sig = (x < static_cast<InT>(0.0f)) ? y : (static_cast<InT>(1.0f) - y);
          conv_out[size_t(t) * size_t(C) + c] = x * sig;
        }}
        for (int s = 0; s < {k_minus_1}; ++s) {{
          new_state[size_t(s) * size_t(C) + c] = raw_hist[{seq_len} + s];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"heylook_gdn_conv1d_silu_k{kernel_size}_t{seq_len}",
        input_names=["conv_state", "mixed_qkv", "weight"],
        output_names=["conv_out", "new_state"],
        source=source,
    )


def run_fused_gdn_conv1d_silu(
    conv_state: mx.array,
    mixed_qkv: mx.array,
    weight_kc: mx.array,
) -> Optional[tuple[mx.array, mx.array]]:
    """Run fused causal depthwise ``conv1d + SiLU + next conv_state`` for ``B=1, 1<=T<=8``.

    ``weight_kc`` has shape ``[K, C]`` in ``float32`` (unit-stride coalesced across ``C``).
    Returns ``(conv_out [1, T, C], new_conv_state [1, K-1, C])`` or ``None`` to fall back.
    """
    if (
        not gdn_fused_conv_enabled()
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    if (
        conv_state.ndim != 3
        or mixed_qkv.ndim != 3
        or weight_kc.ndim != 2
        or conv_state.shape[0] != 1
        or mixed_qkv.shape[0] != 1
    ):
        return None
    dtype = mixed_qkv.dtype
    if dtype not in (mx.bfloat16, mx.float16) or conv_state.dtype != dtype:
        return None
    seq_len = int(mixed_qkv.shape[1])
    kernel_size = int(weight_kc.shape[0])
    channels = int(mixed_qkv.shape[2])
    if (
        not (1 <= seq_len <= _GDN_FUSED_CONV_MAX_T)
        or not (2 <= kernel_size <= _GDN_FUSED_CONV_MAX_K)
        or int(conv_state.shape[1]) != kernel_size - 1
        or int(conv_state.shape[2]) != channels
        or int(weight_kc.shape[1]) != channels
        or channels <= 0
    ):
        return None
    kernel = _make_gdn_conv1d_silu_kernel(kernel_size, seq_len)
    if kernel is None:
        return None
    tg = min(256, channels)
    conv_out, new_state = kernel(
        inputs=[
            mx.contiguous(conv_state),
            mx.contiguous(mixed_qkv),
            weight_kc if weight_kc.dtype == mx.float32 else weight_kc.astype(mx.float32),
        ],
        template=[("InT", dtype), ("C", channels)],
        grid=(channels, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(1, seq_len, channels), (1, kernel_size - 1, channels)],
        output_dtypes=[dtype, dtype],
    )
    return conv_out, new_state


class RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones(hidden_size)

    def __call__(
        self, hidden_states: mx.array, gate: Optional[mx.array] = None
    ) -> mx.array:
        x = mx.fast.rms_norm(hidden_states, self.weight, self.eps)
        if gate is not None:
            return precise_swiglu(hidden_states, gate, x)
        return x.astype(hidden_states.dtype)


class GatedDeltaNetBase(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        if self.num_v_heads % self.num_k_heads != 0:
            raise ValueError(
                f"num_v_heads ({self.num_v_heads}) must be divisible by "
                f"num_k_heads ({self.num_k_heads})"
            )
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_norm_epsilon = config.rms_norm_eps
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.dt_bias = mx.ones(self.num_v_heads)
        self.A_log = mx.log(mx.random.uniform(low=0, high=16, shape=(self.num_v_heads,)))
        self.norm = RMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def _cached_conv_weight(self) -> mx.array:
        cached = getattr(self, "_heylook_decode_conv_weight", None)
        cache_key = id(self.conv1d.weight)
        if cached is None or cached[0] != cache_key:
            weight = mx.contiguous(self.conv1d.weight[:, :, 0].T.astype(mx.float32))
            mx.eval(weight)
            cached = (cache_key, weight)
            self._heylook_decode_conv_weight = cached
        return cached[1]

    def _causal_conv1d_decode(self, conv_input: mx.array) -> mx.array:
        return decode_depthwise_conv(conv_input, self._cached_conv_weight())

    def _normalize_qk(self, q: mx.array, k: mx.array) -> tuple[mx.array, mx.array]:
        inv_scale = k.shape[-1] ** -0.5
        eps = 1e-6 / k.shape[-1]
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, eps)
        k = inv_scale * mx.fast.rms_norm(k, None, eps)
        return q, k

    def _project_gates(self, inputs: mx.array) -> tuple[mx.array, mx.array]:
        return self.in_proj_b(inputs), self.in_proj_a(inputs)

    def _project_output(self, x: mx.array) -> mx.array:
        return self.out_proj(x)

    def _project_inputs(
        self, inputs: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        mixed_qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs)
        b, a = self._project_gates(inputs)
        return mixed_qkv, z, b, a

    def __call__(
        self,
        inputs: mx.array,
        mask: Optional[mx.array] = None,
        cache: Any = None,
    ) -> mx.array:
        batch, seq_len, _ = inputs.shape
        mixed_qkv, z_raw, b, a = self._project_inputs(inputs)
        z = z_raw.reshape(batch, seq_len, -1, self.head_v_dim)

        if cache is not None and cache[0] is not None and cache[0].shape[0] == batch:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
            )
        if mask is not None and mask.shape[0] == batch:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        else:
            mask = None

        conv_out: Optional[mx.array] = None
        if (
            mask is None
            and batch == 1
            and 1 <= seq_len <= _GDN_FUSED_CONV_MAX_T
            and not self.training
            and self.conv1d.weight.dtype in (mx.bfloat16, mx.float16)
            and conv_state.dtype == mixed_qkv.dtype
            and conv_state.dtype in (mx.bfloat16, mx.float16)
        ):
            fused = run_fused_gdn_conv1d_silu(
                conv_state, mixed_qkv, self._cached_conv_weight()
            )
            if fused is not None:
                conv_out, new_conv_state = fused
                if cache is not None:
                    if getattr(cache, "history_capacity", 0) or (
                        getattr(cache, "lengths", None) is not None
                    ):
                        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
                        cache.update_window(
                            0,
                            conv_input,
                            self.conv_kernel_size - 1,
                            lengths=cache.lengths,
                        )
                    else:
                        cache[0] = new_conv_state

        if conv_out is None:
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            if cache is not None:
                cache.update_window(
                    0, conv_input, self.conv_kernel_size - 1, lengths=cache.lengths
                )
            if (
                seq_len == 1
                and conv_input.shape[1] == self.conv_kernel_size
                and self.conv1d.weight.dtype in (mx.bfloat16, mx.float16)
            ):
                conv_out = nn.silu(self._causal_conv1d_decode(conv_input))
            else:
                conv_out = nn.silu(self.conv1d(conv_input))

        q_raw, k_raw, v_raw = mx.split(
            conv_out, [self.key_dim, 2 * self.key_dim], axis=-1
        )
        q = q_raw.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        k = k_raw.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        v = v_raw.reshape(batch, seq_len, self.num_v_heads, self.head_v_dim)
        q, k = self._normalize_qk(q, k)

        out, _ = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            mask=mask,
            use_kernel=not self.training,
            cache=cache,
        )
        if cache is not None and hasattr(cache, "advance"):
            cache.advance(seq_len)
        return self._project_output(self.norm(out, z).reshape(batch, seq_len, -1))
