"""Pure-MLX Gemma 4 vision encoder.

Zero ``mlx_vlm`` or ``providers/`` imports. Incorporates:
- Row-gather 2D patch position embeddings (eliminating one-hot float32 matmul).
- Hoisted 2D multi-dimensional RoPE ``(cos, sin)`` computed once per image
  outside the 16/27-layer encoder loop.
- Maskless ``ensure_fused_sdpa`` when an image has no ``-1`` padding patches.
- O(L * D) scatter-add ``VisionPooler`` in FP32 + FP32 ``std_bias`` /
  ``std_scale`` standardization before casting back to compute dtype.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .._primitives.attention import ensure_fused_sdpa
from .._primitives.protocol import module_compute_dtype
from .._primitives.rope import rotate_half
from .config import Gemma4VisionConfig


class ClippableLinear(nn.Module):
    """Linear layer with optional input/output clamping (Gemma 4 vision/audio)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        use_clipping: bool = True,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.use_clipping = use_clipping
        if use_clipping:
            self.input_min = mx.array(float("-inf"))
            self.input_max = mx.array(float("inf"))
            self.output_min = mx.array(float("-inf"))
            self.output_max = mx.array(float("inf"))

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_clipping:
            x = mx.clip(x, self.input_min, self.input_max)
        x = self.linear(x)
        if self.use_clipping:
            x = mx.clip(x, self.output_min, self.output_max)
        return x


class VisionRMSNorm(nn.Module):
    """FP32 RMSNorm with learned scale matching PyTorch ``Gemma4RMSNorm``."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(
            x.astype(mx.float32), self.weight.astype(mx.float32), self.eps
        ).astype(x.dtype)


class VisionRMSNormNoScale(nn.Module):
    """Parameter-free FP32 RMSNorm matching PyTorch ``Gemma4RMSNorm(with_scale=False)``."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x.astype(mx.float32), None, self.eps).astype(x.dtype)


class Gemma4VisionLayerNorm(nn.Module):
    """Fast Gemma 4 RMSNorm (weight applied directly, no +1 shift)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


@partial(mx.compile, shapeless=True)
def _vision_rope_combine(
    x_part: mx.array, rotated: mx.array, cos_d: mx.array, sin_d: mx.array
) -> mx.array:
    return x_part * cos_d + rotated * sin_d


@partial(mx.compile, shapeless=True)
def _vision_geglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.gelu_approx(gate) * up


def precompute_multidimensional_rope(
    positions: mx.array,
    head_dim: int,
    base_frequency: float,
    dtype: mx.Dtype,
) -> tuple[int, list[tuple[mx.array, mx.array]]]:
    """Compute per-spatial-axis ``(cos, sin)`` tables once for the entire vision encoder."""
    if positions.ndim == 2:
        half = head_dim // 2
        freq_exponents = (2.0 / head_dim) * mx.arange(0, half, dtype=mx.float32)
        timescale = mx.power(base_frequency, freq_exponents)
        sinusoid_inp = positions[..., None].astype(mx.float32) / timescale
        cos_val = mx.cos(sinusoid_inp)
        sin_val = mx.sin(sinusoid_inp)
        cos_val = mx.expand_dims(
            mx.concatenate([cos_val, cos_val], axis=-1).astype(dtype), axis=2
        )
        sin_val = mx.expand_dims(
            mx.concatenate([sin_val, sin_val], axis=-1).astype(dtype), axis=2
        )
        return head_dim, [(cos_val, sin_val)]

    ndim = int(positions.shape[-1])
    channels_per_dim = 2 * (head_dim // (2 * ndim))
    half_per_dim = channels_per_dim // 2
    freq_exponents = (2.0 / channels_per_dim) * mx.arange(
        0, half_per_dim, dtype=mx.float32
    )
    timescale = mx.power(base_frequency, freq_exponents)
    pos_f32 = positions.astype(mx.float32)
    tables: list[tuple[mx.array, mx.array]] = []
    for d in range(ndim):
        sinusoid_inp = pos_f32[..., d : d + 1] / timescale
        cos_d = mx.cos(sinusoid_inp)
        sin_d = mx.sin(sinusoid_inp)
        cos_d = mx.expand_dims(
            mx.concatenate([cos_d, cos_d], axis=-1).astype(dtype), axis=2
        )
        sin_d = mx.expand_dims(
            mx.concatenate([sin_d, sin_d], axis=-1).astype(dtype), axis=2
        )
        tables.append((cos_d, sin_d))
    return channels_per_dim, tables


def apply_multidimensional_rope(
    inputs: mx.array,
    positions: mx.array,
    base_frequency: float = 100.0,
    *,
    precomputed: Optional[tuple[int, list[tuple[mx.array, mx.array]]]] = None,
) -> mx.array:
    """Apply multidimensional RoPE independently per spatial axis."""
    if precomputed is None:
        channels_per_dim, tables = precompute_multidimensional_rope(
            positions, int(inputs.shape[-1]), base_frequency, inputs.dtype
        )
    else:
        channels_per_dim, tables = precomputed

    if len(tables) == 1:
        cos_val, sin_val = tables[0]
        return _vision_rope_combine(inputs, rotate_half(inputs), cos_val, sin_val)

    result_parts = []
    for d, (cos_d, sin_d) in enumerate(tables):
        x_part = inputs[..., d * channels_per_dim : (d + 1) * channels_per_dim]
        result_parts.append(
            _vision_rope_combine(x_part, rotate_half(x_part), cos_d, sin_d)
        )
    return mx.concatenate(result_parts, axis=-1)


class VisionAttention(nn.Module):
    def __init__(self, config: Gemma4VisionConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.rope_base_frequency = float(config.rope_parameters["rope_theta"])

        clip = bool(getattr(config, "use_clipped_linears", False))
        self.q_proj = ClippableLinear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=False,
            use_clipping=clip,
        )
        self.k_proj = ClippableLinear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            use_clipping=clip,
        )
        self.v_proj = ClippableLinear(
            self.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
            use_clipping=clip,
        )
        self.o_proj = ClippableLinear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            use_clipping=clip,
        )
        self.q_norm = VisionRMSNorm(self.head_dim)
        self.k_norm = VisionRMSNorm(self.head_dim)
        self._v_norm = VisionRMSNormNoScale()

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        mask: Optional[mx.array] = None,
        rope_cos_sin: Optional[tuple[int, list[tuple[mx.array, mx.array]]]] = None,
    ) -> mx.array:
        b, seq_len, _ = x.shape

        q = self.q_proj(x).reshape(b, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(b, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(b, seq_len, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        v = self._v_norm(v)

        q = apply_multidimensional_rope(
            q, positions, self.rope_base_frequency, precomputed=rope_cos_sin
        )
        k = apply_multidimensional_rope(
            k, positions, self.rope_base_frequency, precomputed=rope_cos_sin
        )

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        attn_output = ensure_fused_sdpa(q, k, v, scale=1.0, mask=mask)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(b, seq_len, -1)
        return self.o_proj(attn_output)


class VisionMLP(nn.Module):
    def __init__(self, config: Gemma4VisionConfig) -> None:
        super().__init__()
        clip = bool(getattr(config, "use_clipped_linears", False))
        self.gate_proj = ClippableLinear(
            config.hidden_size, config.intermediate_size, bias=False, use_clipping=clip
        )
        self.up_proj = ClippableLinear(
            config.hidden_size, config.intermediate_size, bias=False, use_clipping=clip
        )
        self.down_proj = ClippableLinear(
            config.intermediate_size, config.hidden_size, bias=False, use_clipping=clip
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_vision_geglu(self.gate_proj(x), self.up_proj(x)))


class VisionTransformerBlock(nn.Module):
    def __init__(self, config: Gemma4VisionConfig) -> None:
        super().__init__()
        self.self_attn = VisionAttention(config)
        self.mlp = VisionMLP(config)
        self.input_layernorm = Gemma4VisionLayerNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Gemma4VisionLayerNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = Gemma4VisionLayerNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = Gemma4VisionLayerNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        mask: Optional[mx.array] = None,
        rope_cos_sin: Optional[tuple[int, list[tuple[mx.array, mx.array]]]] = None,
    ) -> mx.array:
        normed = self.input_layernorm(x)
        attn_out = self.self_attn(normed, positions, mask, rope_cos_sin=rope_cos_sin)
        h = x + self.post_attention_layernorm(attn_out)

        normed_h = self.pre_feedforward_layernorm(h)
        ffw_out = self.post_feedforward_layernorm(self.mlp(normed_h))
        return h + ffw_out


class VisionPatchEmbedder(nn.Module):
    def __init__(self, config: Gemma4VisionConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size
        self.position_embedding_size = config.position_embedding_size
        self.input_proj = nn.Linear(
            3 * self.patch_size**2, self.hidden_size, bias=False
        )
        self.position_embedding_table = mx.ones(
            (2, self.position_embedding_size, self.hidden_size)
        )

    def _position_embeddings(
        self, patch_positions: mx.array, padding_positions: mx.array
    ) -> mx.array:
        """Row-gather position embeddings (bit-identical to one-hot matmul, zero O(L*10240) peak)."""
        pos = mx.maximum(patch_positions, 0)
        table = self.position_embedding_table
        rows = table[0][pos[..., 0]] + table[1][pos[..., 1]]
        return mx.where(mx.expand_dims(padding_positions, -1), 0.0, rows)

    def _patchify(self, pixel_values: mx.array) -> mx.array:
        b, c, h, w = pixel_values.shape
        p = self.patch_size
        ph = h // p
        pw = w // p
        patches = pixel_values.reshape(b, c, ph, p, pw, p)
        patches = patches.transpose(0, 2, 4, 3, 5, 1)
        patches = patches.reshape(b, ph * pw, c * p * p)
        patches = 2.0 * (patches - 0.5)
        dtype = module_compute_dtype(self.input_proj, fallback=mx.bfloat16)
        return self.input_proj(patches.astype(dtype))

    def embed_patches(
        self,
        pixel_values: mx.array,
        patch_positions: mx.array,
        padding_positions: mx.array,
    ) -> mx.array:
        pixel_values = 2.0 * (pixel_values - 0.5)
        dtype = module_compute_dtype(self.input_proj, fallback=mx.bfloat16)
        hidden_states = self.input_proj(pixel_values.astype(dtype))
        return hidden_states + self._position_embeddings(
            patch_positions, padding_positions
        )

    def __call__(
        self,
        pixel_values: mx.array,
        patch_positions: mx.array,
        padding_positions: mx.array,
    ) -> mx.array:
        hidden_states = self._patchify(pixel_values)
        return hidden_states + self._position_embeddings(
            patch_positions, padding_positions
        )


class VisionPooler(nn.Module):
    """O(L * D) scatter-add spatial pooler kept in FP32 through ``* sqrt(hidden_size)``."""

    def __init__(self, config: Gemma4VisionConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.default_output_length = config.default_output_length
        self.root_hidden_size = float(self.hidden_size**0.5)

    def _avg_pool_by_positions(
        self,
        x: mx.array,
        patch_positions: mx.array,
        length: int,
    ) -> tuple[mx.array, mx.array]:
        b, input_seq_len, d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        k = int((input_seq_len // length) ** 0.5)
        inv_k_sq = 1.0 / float(k * k)

        clamped = mx.clip(patch_positions, 0, None)
        max_x = mx.max(clamped[..., 0], axis=-1, keepdims=True) + 1
        kernel_idxs = mx.floor(clamped.astype(mx.float32) / k).astype(mx.int32)
        kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]

        in_range = (kernel_idxs >= 0) & (kernel_idxs < length)
        safe_idx = mx.where(in_range, kernel_idxs, 0)
        x_f32 = mx.where(mx.expand_dims(in_range, -1), x.astype(mx.float32), 0.0)

        b_idx = mx.arange(b, dtype=mx.int32)[:, None]
        pooled = mx.zeros((b, length, d), dtype=mx.float32)
        pooled = pooled.at[b_idx, safe_idx].add(x_f32) * inv_k_sq

        counts = mx.zeros((b, length), dtype=mx.int32)
        counts = counts.at[b_idx, safe_idx].add(in_range.astype(mx.int32))
        mask = counts > 0
        return pooled, mask

    def __call__(
        self,
        hidden_states: mx.array,
        patch_positions: mx.array,
        padding_positions: mx.array,
        output_length: Optional[int] = None,
    ) -> tuple[mx.array, mx.array]:
        hidden_states = mx.where(
            mx.expand_dims(padding_positions, -1), 0.0, hidden_states
        )
        length = int(output_length or self.default_output_length)
        if int(hidden_states.shape[1]) == length:
            pooled = hidden_states.astype(mx.float32)
            valid_mask = ~padding_positions
        else:
            pooled, valid_mask = self._avg_pool_by_positions(
                hidden_states, patch_positions, length
            )
        pooled = pooled * self.root_hidden_size
        return pooled, valid_mask


class VisionTransformerModel(nn.Module):
    """Holds transformer encoder layers (checkpoint prefix ``vision_tower.encoder``)."""

    def __init__(self, config: Gemma4VisionConfig) -> None:
        super().__init__()
        self.layers = [
            VisionTransformerBlock(config) for _ in range(config.num_hidden_layers)
        ]

    def __call__(
        self,
        hidden_states: mx.array,
        positions: mx.array,
        mask: Optional[mx.array],
        rope_cos_sin: Optional[tuple[int, list[tuple[mx.array, mx.array]]]] = None,
    ) -> mx.array:
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions, mask, rope_cos_sin=rope_cos_sin
            )
        return hidden_states


class Gemma4VisionModel(nn.Module):
    """Native Gemma 4 vision encoder (checkpoint prefix ``vision_tower``)."""

    def __init__(self, config: Gemma4VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.patch_size = config.patch_size
        self.pooling_kernel_size = config.pooling_kernel_size
        self.default_output_length = config.default_output_length
        self.max_patches = self.default_output_length * self.pooling_kernel_size**2

        self.patch_embedder = VisionPatchEmbedder(config)
        self.encoder = VisionTransformerModel(config)
        self.pooler = VisionPooler(config)

        if config.standardize:
            self.std_bias = mx.zeros((config.hidden_size,))
            self.std_scale = mx.ones((config.hidden_size,))

    def _patch_positions_single(
        self, h: int, w: int, max_patches: Optional[int] = None
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if max_patches is None:
            max_patches = self.max_patches
        ph = h // self.patch_size
        pw = w // self.patch_size
        num_patches = ph * pw

        gx, gy = np.meshgrid(np.arange(pw), np.arange(ph), indexing="xy")
        real_positions = np.stack([gx.flatten(), gy.flatten()], axis=-1)

        num_padding = max_patches - num_patches
        if num_padding > 0:
            pad_positions = np.full((num_padding, 2), -1, dtype=np.int64)
            patch_positions = np.concatenate([real_positions, pad_positions], axis=0)
        else:
            patch_positions = real_positions[:max_patches]

        padding_mask = np.zeros(max_patches, dtype=bool)
        if num_padding > 0:
            padding_mask[num_patches:] = True
        return patch_positions.astype(np.int32), padding_mask, num_patches

    def __call__(
        self, pixel_values: Any, pixel_position_ids: Any = None
    ) -> mx.array:
        if isinstance(pixel_values, list):
            all_real = []
            position_items = (
                pixel_position_ids
                if isinstance(pixel_position_ids, list)
                else [None] * len(pixel_values)
            )
            for img, pos in zip(pixel_values, position_items):
                if not isinstance(img, mx.array):
                    img = mx.array(img)
                if pos is not None and not isinstance(pos, mx.array):
                    pos = mx.array(pos)
                if pos is None and img.ndim == 3:
                    img = img[None]
                result = self(img, pos)
                all_real.append(result[0])
            return mx.concatenate(all_real, axis=0)[None]

        if not isinstance(pixel_values, mx.array):
            pixel_values = mx.array(pixel_values)

        pool_sq = self.pooling_kernel_size**2
        output_length = self.default_output_length

        if pixel_position_ids is not None:
            if not isinstance(pixel_position_ids, mx.array):
                pixel_position_ids = mx.array(pixel_position_ids)
            if pixel_values.ndim == 2:
                pixel_values = pixel_values[None]
            if pixel_position_ids.ndim == 2:
                pixel_position_ids = pixel_position_ids[None]
            if pixel_values.ndim == 4:
                bsz, frames, seq_len, patch_dim = pixel_values.shape
                pixel_values = pixel_values.reshape(bsz * frames, seq_len, patch_dim)
                pixel_position_ids = pixel_position_ids.reshape(
                    bsz * frames, seq_len, 2
                )

            patch_positions = pixel_position_ids
            padding_positions = mx.all(patch_positions == -1, axis=-1)
            b = int(pixel_values.shape[0])
            output_length = int(pixel_values.shape[1]) // pool_sq
            inputs_embeds = self.patch_embedder.embed_patches(
                pixel_values, patch_positions, padding_positions
            )
        else:
            b, _c, h, w = pixel_values.shape
            num_real = (int(h) // self.patch_size) * (int(w) // self.patch_size)
            output_length = num_real // pool_sq
            positions, padding_mask, _ = self._patch_positions_single(
                int(h), int(w), max_patches=num_real
            )
            patch_positions = mx.array(np.tile(positions[None], (int(b), 1, 1)))
            padding_positions = mx.array(np.tile(padding_mask[None], (int(b), 1)))
            inputs_embeds = self.patch_embedder(
                pixel_values, patch_positions, padding_positions
            )

        has_padding = bool(mx.any(padding_positions).item())
        if has_padding:
            valid_mask = ~padding_positions
            attn_mask = mx.expand_dims(valid_mask, 1) * mx.expand_dims(valid_mask, 2)
            mask_fill = mx.array(-1e4, dtype=inputs_embeds.dtype)
            attn_mask = mx.where(
                attn_mask, mx.array(0.0, dtype=inputs_embeds.dtype), mask_fill
            )
            attn_mask = mx.expand_dims(attn_mask, 1)
        else:
            attn_mask = None

        rope_cos_sin = precompute_multidimensional_rope(
            patch_positions,
            self.config.head_dim,
            float(self.config.rope_parameters["rope_theta"]),
            inputs_embeds.dtype,
        )
        hidden_states = self.encoder(
            inputs_embeds, patch_positions, attn_mask, rope_cos_sin=rope_cos_sin
        )

        # Keep pooling + sqrt(hidden_size) + std_bias/std_scale in FP32 (HF parity).
        pooled, pool_valid_mask = self.pooler(
            hidden_states,
            patch_positions,
            padding_positions,
            output_length=output_length,
        )

        all_real = []
        for i in range(int(b)):
            n_valid = int(pool_valid_mask[i].astype(mx.int32).sum().item())
            all_real.append(pooled[i, :n_valid])
        hidden_states = mx.concatenate(all_real, axis=0)[None]

        if self.config.standardize:
            hidden_states = (
                hidden_states - self.std_bias.astype(mx.float32)
            ) * self.std_scale.astype(mx.float32)

        target_dtype = module_compute_dtype(
            self.patch_embedder.input_proj, fallback=mx.bfloat16
        )
        if hidden_states.dtype != target_dtype:
            hidden_states = hidden_states.astype(target_dtype)
        return hidden_states

    @staticmethod
    def sanitize(weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return dict(weights)


VisionModel = Gemma4VisionModel

__all__ = [
    "ClippableLinear",
    "Gemma4VisionModel",
    "VisionAttention",
    "VisionMLP",
    "VisionModel",
    "VisionPatchEmbedder",
    "VisionPooler",
    "VisionRMSNorm",
    "VisionRMSNormNoScale",
    "VisionTransformerBlock",
    "VisionTransformerModel",
    "apply_multidimensional_rope",
    "precompute_multidimensional_rope",
]
