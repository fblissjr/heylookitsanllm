"""Self-contained RoPE and interleaved M-RoPE primitives (with single-operand fused apply).

Zero ``mlx_vlm`` or ``providers/`` imports. Provides ``EagerRoPE``,
``SuScaledRoPE``, ``Llama3RoPE``, ``YarnRoPE``, ``ProportionalRoPE``,
``initialize_rope``, ``VisionRotaryEmbedding``, ``MRoPERotaryEmbedding``,
``build_mrope``, ``apply_mrope_single``, and ``apply_multimodal_rotary_pos_emb``.
"""

from __future__ import annotations

from functools import lru_cache, partial
from itertools import accumulate
import math
from typing import Any, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn

from .capabilities import env_enabled

_HAS_METAL = mx.metal.is_available()
_HALF_SPLIT = "half_split"
_EVEN_ODD = "even_odd"


def mrope_kernel_enabled() -> bool:
    return env_enabled("HEYLOOK_MROPE_KERNEL", default=True)


def rotate_half(x: mx.array) -> mx.array:
    mid = x.shape[-1] // 2
    return mx.concatenate([-x[..., mid:], x[..., :mid]], axis=-1)


def rotate_half_even_odd(x: mx.array) -> mx.array:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return mx.flatten(mx.stack([-x2, x1], axis=-1), start_axis=-2, end_axis=-1)


class VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta

    def __call__(self, seqlen: int) -> mx.array:
        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        seq = mx.arange(seqlen, dtype=inv_freq.dtype)
        return mx.outer(seq, inv_freq)


def _eager_rope_angles(
    x: mx.array,
    offset: mx.array,
    frequencies: mx.array,
    scale: mx.array,
    traditional: bool,
) -> mx.array:
    positions = mx.arange(x.shape[-2], dtype=mx.float32)[None, :] + offset[..., None]
    positions = positions * scale
    angles = positions[:, :, None] * frequencies[None, None]
    if traditional:
        return mx.repeat(angles, 2, axis=-1)
    return mx.concatenate([angles, angles], axis=-1)


def _eager_rope_apply(
    x: mx.array, cos: mx.array, sin: mx.array, dims: int, traditional: bool
) -> mx.array:
    x_rope = x[..., :dims]
    rotated = rotate_half_even_odd(x_rope) if traditional else rotate_half(x_rope)
    out = x_rope * cos + rotated * sin
    if dims < x.shape[-1]:
        out = mx.concatenate([out, x[..., dims:]], axis=-1)
    return out


@partial(mx.compile, shapeless=True)
def _rope_rotate_pointwise(
    x_rope: mx.array, rotated: mx.array, cos: mx.array, sin: mx.array
) -> mx.array:
    return ((x_rope * cos) + (rotated * sin)).astype(x_rope.dtype)


@lru_cache(maxsize=2)
def _compiled_eager_rope_fn(traditional: bool):
    def _apply(
        x: mx.array, offset: mx.array, frequencies: mx.array, scale: mx.array
    ) -> mx.array:
        dims = int(frequencies.shape[0]) * 2
        angles = _eager_rope_angles(x, offset, frequencies, scale, traditional)
        cos = mx.cos(angles).astype(x.dtype)[:, None]
        sin = mx.sin(angles).astype(x.dtype)[:, None]
        x_rope = x[..., :dims]
        rotated = rotate_half_even_odd(x_rope) if traditional else rotate_half(x_rope)
        out = _rope_rotate_pointwise(x_rope, rotated, cos, sin)
        if dims < x.shape[-1]:
            out = mx.concatenate([out, x[..., dims:]], axis=-1)
        return out

    return _apply


class EagerRoPE(nn.Module):
    """RoPE with explicit FP32 frequencies and activation-dtype cos/sin."""

    def __init__(
        self,
        dims: int,
        traditional: bool = False,
        base: float = 10000.0,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.traditional = traditional
        self.base = base
        self.scale = scale
        self._frequencies = 1.0 / (
            base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
        )
        self._scale = mx.array(scale, dtype=mx.float32)
        self.eval_cached_arrays()

    def eager_eval_arrays(self) -> list[mx.array]:
        return [self._frequencies, self._scale]

    def eval_cached_arrays(self) -> None:
        mx.eval(*self.eager_eval_arrays())

    def __call__(self, x: mx.array, offset: Union[int, mx.array] = 0) -> mx.array:
        return _compiled_eager_rope_fn(self.traditional)(
            x, mx.array(offset, dtype=mx.float32), self._frequencies, self._scale
        )


class SuScaledRoPE(nn.Module):
    def __init__(
        self,
        dims: int,
        base: float = 10000.0,
        max_position_embeddings: int = 131072,
        original_max_position_embeddings: int = 4096,
        short_factor: Union[list[float], float] = 1.0,
        long_factor: Union[list[float], float] = 1.0,
        short_mscale: Optional[float] = None,
        long_mscale: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.original_max_position_embeddings = original_max_position_embeddings
        self.dim = dims
        freqs = base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
        self._short_freqs = mx.array(short_factor, dtype=mx.float32) * freqs
        self._long_freqs = mx.array(long_factor, dtype=mx.float32) * freqs

        def default_scale(factor: float) -> float:
            return math.sqrt(
                1 + math.log(factor) / math.log(original_max_position_embeddings)
            )

        factor = max_position_embeddings / original_max_position_embeddings
        scale = 1.0 if factor <= 1.0 else default_scale(factor)
        self._short_scale = mx.array(
            scale if short_mscale is None else short_mscale, dtype=mx.float32
        )
        self._long_scale = mx.array(
            scale if long_mscale is None else long_mscale, dtype=mx.float32
        )
        self.eval_cached_arrays()

    def eager_eval_arrays(self) -> list[mx.array]:
        return [
            self._short_freqs,
            self._long_freqs,
            self._short_scale,
            self._long_scale,
        ]

    def eval_cached_arrays(self) -> None:
        mx.eval(*self.eager_eval_arrays())

    def __call__(self, x: mx.array, offset: Union[int, mx.array] = 0) -> mx.array:
        position_end = mx.max(mx.array(offset, dtype=mx.int32)) + x.shape[-2]
        use_long = position_end > self.original_max_position_embeddings
        freqs = mx.where(use_long, self._long_freqs, self._short_freqs)
        scale = mx.where(use_long, self._long_scale, self._short_scale)
        x_rope = scale.astype(x.dtype) * x[..., : self.dim]
        if self.dim < x.shape[-1]:
            x = mx.concatenate([x_rope, x[..., self.dim :]], axis=-1)
        else:
            x = x_rope
        return mx.fast.rope(
            x,
            self.dim,
            traditional=False,
            base=None,
            scale=1.0,
            offset=offset,
            freqs=freqs,
        )


class Llama3RoPE(nn.Module):
    def __init__(
        self,
        dims: int,
        max_position_embeddings: int = 2048,
        traditional: bool = False,
        base: float = 10000.0,
        scaling_config: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.max_position_embeddings = max_position_embeddings
        self.traditional = traditional
        scaling_config = scaling_config or {}
        factor = scaling_config["factor"]
        low_freq_factor = scaling_config.get("low_freq_factor", 1.0)
        high_freq_factor = scaling_config.get("high_freq_factor", 4.0)
        old_context_len = scaling_config.get("original_max_position_embeddings", 8192)
        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor

        freqs = base ** (mx.arange(0, dims, 2) / dims)
        wavelens = 2 * mx.pi * freqs
        freqs = mx.where(wavelens > low_freq_wavelen, freqs * factor, freqs)
        is_medium_freq = (wavelens > high_freq_wavelen) & (wavelens < low_freq_wavelen)
        smooth_factors = (old_context_len / wavelens - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smooth_freqs = freqs / ((1 - smooth_factors) / factor + smooth_factors)
        self._freqs = mx.where(is_medium_freq, smooth_freqs, freqs)
        self.eval_cached_arrays()

    def eager_eval_arrays(self) -> list[mx.array]:
        return [self._freqs]

    def eval_cached_arrays(self) -> None:
        mx.eval(*self.eager_eval_arrays())

    def __call__(self, x: mx.array, offset: Union[int, mx.array] = 0) -> mx.array:
        return mx.fast.rope(
            x,
            self.dims,
            traditional=self.traditional,
            base=None,
            scale=1.0,
            offset=offset,
            freqs=self._freqs,
        )


class YarnRoPE(nn.Module):
    def __init__(
        self,
        dims: int,
        traditional: bool = False,
        max_position_embeddings: int = 2048,
        base: float = 10000.0,
        scaling_factor: float = 1.0,
        original_max_position_embeddings: int = 4096,
        beta_fast: float = 32,
        beta_slow: float = 1,
        mscale: float = 1,
        mscale_all_dim: float = 0,
    ) -> None:
        super().__init__()
        del max_position_embeddings

        def yarn_find_correction_dim(num_rotations: float) -> float:
            return (
                dims
                * math.log(
                    original_max_position_embeddings / (num_rotations * 2 * math.pi)
                )
            ) / (2 * math.log(base))

        def yarn_get_mscale(scale: float = 1.0, mscale_val: float = 1.0) -> float:
            if scale <= 1:
                return 1.0
            return 0.1 * mscale_val * math.log(scale) + 1.0

        low = max(math.floor(yarn_find_correction_dim(beta_fast)), 0)
        high = min(math.ceil(yarn_find_correction_dim(beta_slow)), dims - 1)
        if low == high:
            high += 0.001

        self.mscale = yarn_get_mscale(scaling_factor, mscale) / yarn_get_mscale(
            scaling_factor, mscale_all_dim
        )
        freq_extra = base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
        freq_inter = scaling_factor * freq_extra
        ramp = mx.clip((mx.arange(dims // 2, dtype=mx.float32) - low) / (high - low), 0, 1)
        freq_mask = 1.0 - ramp
        self._freqs = (freq_inter * freq_extra) / (
            freq_inter * freq_mask + freq_extra * (1 - freq_mask)
        )
        self.dims = dims
        self.traditional = traditional
        self.eval_cached_arrays()

    def eager_eval_arrays(self) -> list[mx.array]:
        return [self._freqs]

    def eval_cached_arrays(self) -> None:
        mx.eval(*self.eager_eval_arrays())

    def __call__(self, x: mx.array, offset: Union[int, mx.array] = 0) -> mx.array:
        if self.mscale != 1.0:
            x = x[...]
            x[..., : self.dims] = self.mscale * x[..., : self.dims]
        return mx.fast.rope(
            x,
            self.dims,
            traditional=self.traditional,
            base=None,
            scale=1.0,
            offset=offset,
            freqs=self._freqs,
        )


class ProportionalRoPE(nn.Module):
    """Proportional partial-rotary RoPE (Gemma 4 full-attention layers)."""

    def __init__(
        self,
        dims: int,
        rotated_dims: Optional[int] = None,
        traditional: bool = False,
        base: float = 10000.0,
        factor: Optional[float] = None,
        scaling_config: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.traditional = traditional

        scaling_config = scaling_config or {}
        factor = scaling_config.get("factor", 1.0) if factor is None else factor
        if rotated_dims is None:
            partial_rotary_factor = scaling_config.get("partial_rotary_factor", 1.0)
            rotated_dims = 2 * int(partial_rotary_factor * dims // 2)
        if rotated_dims > dims:
            raise ValueError("rotated_dims should be smaller than dims")

        self.rope_angles = rotated_dims // 2
        nope_angles = dims // 2 - self.rope_angles
        if self.rope_angles > 0:
            exponents = mx.arange(0, 2 * self.rope_angles, 2, dtype=mx.float32) / dims
            freqs = factor * mx.power(base, exponents)
            if nope_angles > 0:
                freqs = mx.concatenate(
                    [freqs, mx.full((nope_angles,), mx.inf, dtype=mx.float32)]
                )
            self._freqs = freqs
        else:
            self._freqs = mx.full((dims // 2,), mx.inf, dtype=mx.float32)
        self.eval_cached_arrays()

    @property
    def freqs(self) -> mx.array:
        return self._freqs

    def eager_eval_arrays(self) -> list[mx.array]:
        return [self._freqs]

    def eval_cached_arrays(self) -> None:
        mx.eval(*self.eager_eval_arrays())

    def __call__(self, x: mx.array, offset: Union[int, mx.array] = 0) -> mx.array:
        if self.rope_angles <= 0:
            return x
        return mx.fast.rope(
            x,
            self.dims,
            traditional=self.traditional,
            base=None,
            scale=1.0,
            offset=offset,
            freqs=self._freqs,
        )


def initialize_rope(
    dims: int,
    base: float,
    traditional: bool,
    scaling_config: Optional[dict[str, Any]] = None,
    max_position_embeddings: Optional[int] = None,
    implementation: str = "fast",
    original_max_position_embeddings: Optional[int] = None,
) -> nn.Module:
    if scaling_config is not None:
        rope_type = scaling_config.get("type") or scaling_config.get(
            "rope_type", "default"
        )
    else:
        rope_type = "default"

    if implementation not in ("fast", "eager"):
        raise ValueError(f"Unsupported RoPE implementation {implementation}")

    if rope_type in ("default", "linear"):
        scale = 1 / scaling_config["factor"] if rope_type == "linear" else 1.0
        if implementation == "eager":
            return EagerRoPE(dims, traditional=traditional, base=base, scale=scale)
        return nn.RoPE(dims, traditional=traditional, base=base, scale=scale)

    if implementation != "fast":
        raise ValueError(
            f"RoPE implementation {implementation} does not support type {rope_type}"
        )

    if rope_type == "llama3":
        return Llama3RoPE(
            dims=dims,
            max_position_embeddings=max_position_embeddings or 2048,
            traditional=traditional,
            base=base,
            scaling_config=scaling_config,
        )

    if rope_type in ("yarn", "deepseek_yarn", "telechat3-yarn"):
        scaling_factor = scaling_config["factor"]
        rope_kwargs = {
            key: scaling_config[key]
            for key in (
                "original_max_position_embeddings",
                "beta_fast",
                "beta_slow",
                "mscale",
                "mscale_all_dim",
            )
            if key in scaling_config
        }
        return YarnRoPE(
            dims=dims,
            max_position_embeddings=max_position_embeddings or 2048,
            traditional=traditional,
            scaling_factor=scaling_factor,
            base=base,
            **rope_kwargs,
        )

    if rope_type == "longrope":
        orig_max = (
            original_max_position_embeddings
            if original_max_position_embeddings is not None
            else scaling_config.get("original_max_position_embeddings")
        )
        if orig_max is None or max_position_embeddings is None:
            raise ValueError(
                "LongRoPE requires original_max_position_embeddings and max_position_embeddings"
            )
        return SuScaledRoPE(
            dims=dims,
            base=base,
            max_position_embeddings=max_position_embeddings,
            original_max_position_embeddings=orig_max,
            short_factor=scaling_config["short_factor"],
            long_factor=scaling_config["long_factor"],
            short_mscale=scaling_config.get("short_mscale"),
            long_mscale=scaling_config.get("long_mscale"),
        )

    if rope_type == "proportional":
        return ProportionalRoPE(
            dims=dims,
            traditional=traditional,
            base=base,
            scaling_config=scaling_config,
        )

    if rope_type == "mrope":
        mrope_section = scaling_config.get("mrope_section", [])
        if len(mrope_section) != 3:
            raise ValueError(
                f"MRoPE currently only supports 3 sections, got {len(mrope_section)}."
            )
        return nn.RoPE(dims, traditional=traditional, base=base)

    raise ValueError(f"Unsupported RoPE type {rope_type}")


# ---------------------------------------------------------------------------
# Interleaved & chunked M-RoPE
# ---------------------------------------------------------------------------


def _cumulative_splits(lengths: Sequence[int]) -> list[int]:
    return list(accumulate(lengths))[:-1]


def _interleaved_position_selector(
    mrope_section: Sequence[int], freq_dim: int
) -> mx.array:
    selector = [0] * freq_dim
    for dim, offset in enumerate((1, 2), start=1):
        for idx in range(offset, min(mrope_section[dim] * 3, freq_dim), 3):
            selector[idx] = dim
    return mx.array(selector, dtype=mx.int32)


def _chunked_position_selector(
    mrope_section: Sequence[int], freq_dim: int
) -> mx.array:
    selector = [0] * freq_dim
    offset = mrope_section[0]
    for dim, length in enumerate(mrope_section[1:], start=1):
        for idx in range(offset, min(offset + length, freq_dim)):
            selector[idx] = dim
        offset += length
    return mx.array(selector, dtype=mx.int32)


def mrope_position_selector(
    style: str, mrope_section: Sequence[int], freq_dim: int
) -> mx.array:
    if style == "interleaved":
        return _interleaved_position_selector(mrope_section, freq_dim)
    return _chunked_position_selector(mrope_section, freq_dim)


def _selects_frequency_by_position(style: str) -> bool:
    return style in {"chunked", "interleaved", "split_select"}


def _is_sectioned_style(style: str) -> bool:
    return style in {"sectioned_half_split", "sectioned_even_odd"}


def _has_mrope_apply_selector(style: str) -> bool:
    return _selects_frequency_by_position(style) or _is_sectioned_style(style)


def _uses_even_odd_pairing(style: str) -> bool:
    return style in {"sectioned_even_odd", "split_select", "ernie_3d"}


def _needs_even_odd_layout(style: str) -> bool:
    return style in {"sectioned_even_odd", "split_select"}


def _pairing_for_style(style: str) -> str:
    return _EVEN_ODD if _uses_even_odd_pairing(style) else _HALF_SPLIT


def compute_inv_freq(dim: int, base: float) -> mx.array:
    return 1.0 / (base ** (mx.arange(0, dim, 2).astype(mx.float32) / dim))


def get_mrope_section(
    *,
    rope_scaling: Optional[dict[str, Any]] = None,
    rope_parameters: Optional[dict[str, Any]] = None,
    default: Sequence[int] = (24, 20, 20),
) -> list[int]:
    rope_scaling = rope_scaling or {}
    rope_parameters = rope_parameters or {}
    return list(
        rope_parameters.get("mrope_section")
        or rope_scaling.get("mrope_section")
        or default
    )


@partial(mx.compile, shapeless=True)
def _selected_mrope_freqs(
    position_ids: mx.array, inv_freq: mx.array, position_selector: mx.array
) -> mx.array:
    positions = mx.take(position_ids, position_selector, axis=0).transpose(1, 2, 0)
    return positions.astype(mx.float32) * inv_freq


@lru_cache(maxsize=None)
def _mrope_apply_kernel(rotary_dim: int, position_ndim: int, pairing: str):
    if not _HAS_METAL:
        return None
    if position_ndim == 2:
        position_expr = "position_ids[b * q_len + t]"
        selector_source = ""
    else:
        position_expr = "position_ids[(axis * q_bsz + b) * q_len + t]"
        selector_source = "int axis = int(position_selector[freq_idx]);"

    if pairing == _EVEN_ODD:
        pair_source = f"""
        int freq_idx = slot;
        int d = freq_idx * 2;
        int pair_d = d + 1;
        {selector_source}
        float pos = static_cast<float>({position_expr});
        float angle = pos * static_cast<float>(inv_freq[freq_idx]);
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        """
    else:
        pair_source = f"""
        int freq_idx = slot;
        int d = freq_idx;
        int pair_d = d + half_dim;
        {selector_source}
        float pos = static_cast<float>({position_expr});
        float angle = pos * static_cast<float>(inv_freq[freq_idx]);
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        """

    source = f"""
        uint elem = thread_position_in_grid.x;

        const int half_dim = {rotary_dim // 2};
        const int q_bsz = x_shape[0];
        const int q_heads = x_shape[1];
        const int q_len = x_shape[2];
        const int q_dim = x_shape[3];
        const int slots = half_dim + q_dim - {rotary_dim};
        const int work_size = q_bsz * q_heads * q_len * slots;

        if (elem >= uint(work_size)) {{
            return;
        }}

        int local = int(elem);
        int slot = local % slots;
        int tmp = local / slots;
        int t = tmp % q_len;
        tmp = tmp / q_len;
        int h = tmp % q_heads;
        int b = tmp / q_heads;
        int base = ((b * q_heads + h) * q_len + t) * q_dim;

        if (slot >= half_dim) {{
            int pass_d = {rotary_dim} + slot - half_dim;
            int pass_idx = base + pass_d;
            x_out[pass_idx] = x[pass_idx];
            return;
        }}

        {pair_source}

        int idx = base + d;
        float xv = static_cast<float>(x[idx]);
        float xp = static_cast<float>(x[base + pair_d]);
        x_out[idx] = static_cast<T>(xv * c - xp * s);
        x_out[base + pair_d] = static_cast<T>(xp * c + xv * s);
    """

    return mx.fast.metal_kernel(
        name=f"heylook_mrope_apply_{pairing}_{rotary_dim}_{position_ndim}d",
        input_names=["x", "position_ids", "inv_freq", "position_selector"],
        output_names=["x_out"],
        source=source,
    )


def _run_mrope_kernel(
    kernel: Any,
    x: mx.array,
    position_ids: mx.array,
    inv_freq: mx.array,
    position_selector: mx.array,
) -> mx.array:
    x = mx.contiguous(x)
    position_ids = mx.contiguous(position_ids)
    half_dim = inv_freq.shape[0]
    slots = half_dim + x.shape[-1] - half_dim * 2
    work_size = x.shape[0] * x.shape[1] * x.shape[2] * slots
    (out,) = kernel(
        inputs=[x, position_ids, inv_freq, position_selector],
        template=[("T", x.dtype)],
        grid=(work_size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


def compute_mrope_frequencies(
    position_ids: mx.array,
    inv_freq: mx.array,
    mrope_section: Sequence[int],
    *,
    style: str = "interleaved",
    position_selector: Optional[mx.array] = None,
) -> mx.array:
    if position_ids.ndim == 2:
        return position_ids.astype(mx.float32)[..., None] * inv_freq
    if _selects_frequency_by_position(style):
        if position_selector is None:
            position_selector = mrope_position_selector(
                style, mrope_section, inv_freq.shape[0]
            )
        return _selected_mrope_freqs(position_ids, inv_freq, position_selector)
    return position_ids.astype(mx.float32)[..., None] * inv_freq


def _apply_rotary_embedding(
    q: mx.array,
    k: mx.array,
    cos: mx.array,
    sin: mx.array,
    rotate_fn: Any,
    *,
    cast_output: bool = True,
    compute_dtype: Any = None,
) -> tuple[mx.array, mx.array]:
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    if compute_dtype is not None:
        q_rot = q_rot.astype(compute_dtype)
        k_rot = k_rot.astype(compute_dtype)
    q_embed = (q_rot * cos) + (rotate_fn(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_fn(k_rot) * sin)
    if cast_output:
        q_embed = q_embed.astype(q.dtype)
        k_embed = k_embed.astype(k.dtype)
    if q_pass.shape[-1] == 0 and k_pass.shape[-1] == 0:
        return q_embed, k_embed
    return (
        mx.concatenate([q_embed, q_pass], axis=-1),
        mx.concatenate([k_embed, k_pass], axis=-1),
    )


def _apply_interleaved_rotary_pos_emb_axis1(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> tuple[mx.array, mx.array]:
    cos_b = mx.expand_dims(cos, axis=1)
    sin_b = mx.expand_dims(sin, axis=1)
    rotary_dim = int(cos_b.shape[-1])
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = _rope_rotate_pointwise(q_rot, rotate_half(q_rot), cos_b, sin_b)
    k_embed = _rope_rotate_pointwise(k_rot, rotate_half(k_rot), cos_b, sin_b)
    if q_pass.shape[-1] == 0 and k_pass.shape[-1] == 0:
        return q_embed, k_embed
    return (
        mx.concatenate([q_embed, q_pass], axis=-1),
        mx.concatenate([k_embed, k_pass], axis=-1),
    )


def _section_frequency_layout(
    values: mx.array, mrope_section: Sequence[int]
) -> mx.array:
    if len(mrope_section) != 3:
        raise ValueError("sectioned MRoPE expects exactly 3 sections")
    split_indices = _cumulative_splits(list(mrope_section) * 2)
    return mx.concatenate(
        [m[i % 3] for i, m in enumerate(mx.split(values, split_indices, axis=-1))],
        axis=-1,
    )[:, None, :, :]


def apply_multimodal_rotary_pos_emb(
    q: mx.array,
    k: mx.array,
    cos: mx.array,
    sin: mx.array,
    *,
    mrope_section: Optional[Sequence[int]] = None,
    unsqueeze_dim: int = 1,
    style: str = "interleaved",
    cast_output: bool = True,
) -> tuple[mx.array, mx.array]:
    if style == "interleaved" and unsqueeze_dim == 1 and cast_output:
        return _apply_interleaved_rotary_pos_emb_axis1(q, k, cos, sin)
    if _is_sectioned_style(style):
        if mrope_section is None:
            raise ValueError("mrope_section is required for sectioned MRoPE")
        cos = _section_frequency_layout(cos, mrope_section)
        sin = _section_frequency_layout(sin, mrope_section)
    else:
        cos = mx.expand_dims(cos, axis=unsqueeze_dim)
        sin = mx.expand_dims(sin, axis=unsqueeze_dim)
    if _needs_even_odd_layout(style):
        cos = mx.repeat(cos[..., : cos.shape[-1] // 2], repeats=2, axis=-1)
        sin = mx.repeat(sin[..., : sin.shape[-1] // 2], repeats=2, axis=-1)
        rotate_fn = rotate_half_even_odd
    else:
        rotate_fn = rotate_half
    return _apply_rotary_embedding(
        q, k, cos, sin, rotate_fn, cast_output=cast_output
    )


class MRoPERotaryEmbedding(nn.Module):
    """Language-side rotary embedding for MRoPE models (Qwen3.5 / Qwen3.8 / Qwen4)."""

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 2048,
        base: float = 10000.0,
        *,
        rope_scaling: Optional[dict[str, Any]] = None,
        rope_parameters: Optional[dict[str, Any]] = None,
        mrope_section: Optional[Sequence[int]] = None,
        attention_scaling: float = 1.0,
        cast_output: bool = True,
        style: str = "interleaved",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.style = style
        self._inv_freq = compute_inv_freq(dim, base)
        self.attention_scaling = attention_scaling
        self.cast_output = cast_output
        self._mrope_section = list(
            mrope_section
            if mrope_section is not None
            else get_mrope_section(
                rope_scaling=rope_scaling, rope_parameters=rope_parameters
            )
        )
        if _has_mrope_apply_selector(style):
            self._position_selector = mrope_position_selector(
                style, self.mrope_section, self.inv_freq.shape[0]
            )
        else:
            self._position_selector = None
        self.pairing = _pairing_for_style(style)
        self.fused_apply = self.position_selector is not None and _HAS_METAL
        self.eval_cached_arrays()

    @property
    def mrope_section(self) -> list[int]:
        return self._mrope_section

    @property
    def inv_freq(self) -> mx.array:
        return self._inv_freq

    @property
    def position_selector(self) -> Optional[mx.array]:
        return self._position_selector

    def eager_eval_arrays(self) -> list[mx.array]:
        if self._position_selector is None:
            return [self._inv_freq]
        return [self._inv_freq, self._position_selector]

    def eval_cached_arrays(self) -> None:
        mx.eval(*self.eager_eval_arrays())

    def __call__(self, x: mx.array, position_ids: mx.array) -> tuple[mx.array, mx.array]:
        freqs = compute_mrope_frequencies(
            position_ids,
            self.inv_freq,
            self.mrope_section,
            style=self.style,
            position_selector=self.position_selector,
        )
        emb = mx.concatenate([freqs, freqs], axis=-1)
        cos = mx.cos(emb) * self.attention_scaling
        sin = mx.sin(emb) * self.attention_scaling
        if self.cast_output:
            return cos.astype(x.dtype), sin.astype(x.dtype)
        return cos, sin

    def apply_rotary(
        self,
        q: mx.array,
        k: mx.array,
        position_ids: mx.array,
        *,
        unsqueeze_dim: int = 1,
        cast_output: bool = True,
    ) -> tuple[mx.array, mx.array]:
        if (
            self.fused_apply
            and mrope_kernel_enabled()
            and unsqueeze_dim == 1
            and position_ids.ndim in (2, 3)
            and q.ndim == 4
            and k.ndim == 4
            and self.position_selector is not None
        ):
            kernel = _mrope_apply_kernel(self.dim, position_ids.ndim, self.pairing)
            if kernel is not None:
                return (
                    _run_mrope_kernel(
                        kernel, q, position_ids, self.inv_freq, self.position_selector
                    ),
                    _run_mrope_kernel(
                        kernel, k, position_ids, self.inv_freq, self.position_selector
                    ),
                )
        cos, sin = self(k, position_ids)
        return apply_multimodal_rotary_pos_emb(
            q,
            k,
            cos,
            sin,
            mrope_section=self.mrope_section,
            unsqueeze_dim=unsqueeze_dim,
            style=self.style,
            cast_output=cast_output,
        )


def _yarn_inv_freq(
    dim: int,
    base: float,
    rope_parameters: dict[str, Any],
    max_position_embeddings: int,
) -> tuple[mx.array, float]:
    factor = float(rope_parameters["factor"])
    original_max = rope_parameters.get(
        "original_max_position_embeddings", max_position_embeddings
    )
    beta_fast = rope_parameters.get("beta_fast") or 32
    beta_slow = rope_parameters.get("beta_slow") or 1

    def get_mscale(scale: float, mscale: float = 1.0) -> float:
        return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0

    attention_factor = rope_parameters.get("attention_factor")
    if attention_factor is None:
        mscale = rope_parameters.get("mscale")
        mscale_all_dim = rope_parameters.get("mscale_all_dim")
        if mscale and mscale_all_dim:
            attention_factor = get_mscale(factor, mscale) / get_mscale(
                factor, mscale_all_dim
            )
        else:
            attention_factor = get_mscale(factor)

    def correction_dim(num_rotations: float) -> float:
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low, high = correction_dim(beta_fast), correction_dim(beta_slow)
    if rope_parameters.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001
    ramp = mx.clip((mx.arange(dim // 2, dtype=mx.float32) - low) / (high - low), 0, 1)
    extrapolation = 1 - ramp
    pos_freqs = base ** (mx.arange(0, dim, 2).astype(mx.float32) / dim)
    inv_freq = (1.0 / (factor * pos_freqs)) * (1 - extrapolation) + (
        1.0 / pos_freqs
    ) * extrapolation
    return inv_freq, float(attention_factor)


def build_mrope(
    dim: int,
    *,
    max_position_embeddings: int = 2048,
    base: float = 10000.0,
    mrope_section: Sequence[int] = (11, 11, 10),
    rope_parameters: Optional[dict[str, Any]] = None,
) -> MRoPERotaryEmbedding:
    """Build an interleaved ``MRoPERotaryEmbedding`` with optional YaRN scaling."""
    rotary = MRoPERotaryEmbedding(
        dim,
        max_position_embeddings=max_position_embeddings,
        base=base,
        mrope_section=list(mrope_section),
        style="interleaved",
    )
    rope_type = (rope_parameters or {}).get("type") or (rope_parameters or {}).get(
        "rope_type"
    )
    if rope_type == "yarn" and rope_parameters is not None:
        rotary._inv_freq, rotary.attention_scaling = _yarn_inv_freq(
            dim, base, rope_parameters, max_position_embeddings
        )
        rotary.fused_apply = False
    mx.eval(rotary.inv_freq)
    return rotary


def apply_mrope_single(
    rotary_emb: Any, x: mx.array, position_ids: mx.array
) -> mx.array:
    """Apply M-RoPE to a single 4-D tensor without launching a throwaway second operand."""
    if (
        rotary_emb is not None
        and mrope_kernel_enabled()
        and getattr(rotary_emb, "fused_apply", False)
        and getattr(position_ids, "ndim", 0) in (2, 3)
        and getattr(x, "ndim", 0) == 4
        and getattr(rotary_emb, "position_selector", None) is not None
    ):
        kernel = _mrope_apply_kernel(
            rotary_emb.dim, position_ids.ndim, rotary_emb.pairing
        )
        if kernel is not None:
            return _run_mrope_kernel(
                kernel,
                x,
                position_ids,
                rotary_emb.inv_freq,
                rotary_emb.position_selector,
            )
    rotated, _ = rotary_emb.apply_rotary(x, x, position_ids, unsqueeze_dim=1)
    return rotated


__all__ = [
    "EagerRoPE",
    "Llama3RoPE",
    "MRoPERotaryEmbedding",
    "ProportionalRoPE",
    "SuScaledRoPE",
    "VisionRotaryEmbedding",
    "YarnRoPE",
    "apply_mrope_single",
    "apply_multimodal_rotary_pos_emb",
    "build_mrope",
    "compute_inv_freq",
    "compute_mrope_frequencies",
    "mrope_kernel_enabled",
    "get_mrope_section",
    "initialize_rope",
    "mrope_position_selector",
    "rotate_half",
    "rotate_half_even_odd",
]
