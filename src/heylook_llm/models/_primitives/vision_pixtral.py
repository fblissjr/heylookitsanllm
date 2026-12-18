"""Shared Pixtral vision tower, patch merger, and adapter primitives.

Zero ``mlx_vlm`` or ``providers/`` imports. Reusable across Pixtral, Mistral 3,
Ministral 3, Mistral Large 4, and Mistral 5 (Nano & Flash).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from .protocol import BaseModelConfig, module_compute_dtype
from .rope import rotate_half


@dataclass
class PixtralVisionConfig(BaseModelConfig):
    model_type: str = "pixtral"
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    head_dim: int = 64
    num_hidden_layers: int = 24
    patch_size: int = 16
    image_size: int = 1024
    num_channels: int = 3
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    spatial_merge_size: int = 2
    image_token_id: int = 10
    skip_vision: bool = False

    def __post_init__(self) -> None:
        if not self.head_dim and self.num_attention_heads:
            self.head_dim = self.hidden_size // self.num_attention_heads


def _position_ids_in_meshgrid(
    patch_embeds_list: Sequence[mx.array], max_width: int
) -> mx.array:
    positions = []
    for patch in patch_embeds_list:
        height, width = int(patch.shape[0]), int(patch.shape[1])
        h_grid, v_grid = mx.meshgrid(
            mx.arange(height), mx.arange(width), indexing="ij"
        )
        ids = h_grid.reshape(-1, 1) * max_width + v_grid.reshape(-1, 1)
        positions.append(ids.flatten())
    return mx.concatenate(positions)


def _generate_block_attention_mask(
    patch_counts: Sequence[int], tensor: mx.array
) -> Optional[mx.array]:
    if len(patch_counts) <= 1:
        # A single image attends fully across its own patches: no mask needed.
        return None
    seq_len = int(tensor.shape[1])
    mask = mx.full((seq_len, seq_len), vals=-1e9, dtype=mx.float32)
    start = 0
    for count in patch_counts:
        end = start + int(count)
        mask[start:end, start:end] = 0.0
        start = end
    return mx.broadcast_to(
        mask[None, None, :, :], (int(tensor.shape[0]), 1, seq_len, seq_len)
    ).astype(tensor.dtype)


@partial(mx.compile, shapeless=True)
def _pixtral_rope_pointwise(
    q: mx.array,
    q_rot: mx.array,
    k: mx.array,
    k_rot: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> tuple[mx.array, mx.array]:
    cos_b = mx.expand_dims(cos, axis=0)
    sin_b = mx.expand_dims(sin, axis=0)
    return (q * cos_b) + (q_rot * sin_b), (k * cos_b) + (k_rot * sin_b)


def _apply_pixtral_rope(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> tuple[mx.array, mx.array]:
    return _pixtral_rope_pointwise(q, rotate_half(q), k, rotate_half(k), cos, sin)


class PixtralAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int) -> None:
        super().__init__()
        if dims % num_heads != 0:
            raise ValueError(
                f"Vision hidden_size ({dims}) must be divisible by num_heads ({num_heads})"
            )
        self.embed_dim = dims
        self.num_heads = num_heads
        self.head_dim = dims // num_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dims, dims, bias=False)
        self.k_proj = nn.Linear(dims, dims, bias=False)
        self.v_proj = nn.Linear(dims, dims, bias=False)
        self.o_proj = nn.Linear(dims, dims, bias=False)

    def __call__(
        self,
        x: mx.array,
        position_embeddings: tuple[mx.array, mx.array],
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(batch, seq_len, self.num_heads, -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(batch, seq_len, self.num_heads, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(batch, seq_len, self.num_heads, -1).transpose(0, 2, 1, 3)
        cos, sin = position_embeddings
        q, k = _apply_pixtral_rope(q, k, cos, sin)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1))


class PixtralMLP(nn.Module):
    def __init__(self, config: PixtralVisionConfig) -> None:
        super().__init__()
        dim = config.hidden_size
        hidden_dim = config.intermediate_size
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class PixtralEncoderLayer(nn.Module):
    def __init__(self, config: PixtralVisionConfig) -> None:
        super().__init__()
        self.attention = PixtralAttention(config.hidden_size, config.num_attention_heads)
        self.attention_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward = PixtralMLP(config)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        position_embeddings: tuple[mx.array, mx.array],
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        x = x + self.attention(self.attention_norm(x), position_embeddings, mask)
        return x + self.feed_forward(self.ffn_norm(x))


class PixtralEncoder(nn.Module):
    def __init__(self, config: PixtralVisionConfig) -> None:
        super().__init__()
        self.layers = [
            PixtralEncoderLayer(config) for _ in range(config.num_hidden_layers)
        ]


class PixtralRotaryEmbedding:
    def __init__(self, config: PixtralVisionConfig) -> None:
        self.dim = config.head_dim
        self.base = config.rope_theta
        max_patches_per_side = config.image_size // config.patch_size
        freqs = 1.0 / (
            self.base ** (mx.arange(0, self.dim, 2).astype(mx.float32) / self.dim)
        )
        h = mx.arange(max_patches_per_side)
        w = mx.arange(max_patches_per_side)
        freqs_h = mx.outer(h, freqs[::2]).astype(mx.float32)
        freqs_w = mx.outer(w, freqs[1::2]).astype(mx.float32)
        inv_freq = mx.concatenate(
            [
                mx.tile(freqs_h[:, None, :], (1, max_patches_per_side, 1)),
                mx.tile(freqs_w[None, :, :], (max_patches_per_side, 1, 1)),
            ],
            axis=-1,
        ).reshape(-1, self.dim // 2)
        self.inv_freq = mx.concatenate((inv_freq, inv_freq), axis=-1)
        # Materialize the static RoPE table eagerly so it never stays bound to
        # the model-loading thread's MLX stream when vision runs on another thread.
        mx.eval(self.inv_freq)

    def __call__(self, x: mx.array, position_ids: mx.array) -> tuple[mx.array, mx.array]:
        freqs = self.inv_freq[position_ids]
        return mx.cos(freqs).astype(x.dtype), mx.sin(freqs).astype(x.dtype)


class PixtralVisionModel(nn.Module):
    def __init__(self, config: PixtralVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.patch_conv = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.ln_pre = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.transformer = PixtralEncoder(config)
        self.patch_positional_embedding = PixtralRotaryEmbedding(config)

    def __call__(
        self,
        x: mx.array,
        output_hidden_states: Optional[bool] = None,
        image_sizes: Optional[Any] = None,
    ) -> tuple[mx.array, Optional[tuple[mx.array, ...]]]:
        compute_dtype = module_compute_dtype(self.patch_conv, fallback=x.dtype)
        if x.dtype != compute_dtype:
            x = x.astype(compute_dtype)

        if image_sizes is None:
            normalized_sizes = [(int(x.shape[1]), int(x.shape[2]))] * int(x.shape[0])
        else:
            normalized_sizes = []
            for image_size in image_sizes:
                size = (
                    image_size.tolist()
                    if hasattr(image_size, "tolist")
                    else image_size
                )
                normalized_sizes.append((int(size[0]), int(size[1])))

        if len(normalized_sizes) != int(x.shape[0]):
            raise ValueError(
                f"image_sizes length ({len(normalized_sizes)}) must match batch size ({x.shape[0]})"
            )

        patch_embeds = self.patch_conv(x)
        patch_embeds_list = [
            image_embed[
                : (image_size[0] // self.patch_size),
                : (image_size[1] // self.patch_size),
            ]
            for image_embed, image_size in zip(patch_embeds, normalized_sizes)
        ]
        patch_embeds = mx.concatenate(
            [patch.reshape(-1, patch.shape[-1]) for patch in patch_embeds_list], axis=0
        )[None, ...]
        patch_embeds = self.ln_pre(patch_embeds)

        position_ids = _position_ids_in_meshgrid(
            patch_embeds_list,
            max_width=self.config.image_size // self.config.patch_size,
        )
        position_embedding = self.patch_positional_embedding(patch_embeds, position_ids)
        mask = _generate_block_attention_mask(
            [int(p.shape[0]) * int(p.shape[1]) for p in patch_embeds_list], patch_embeds
        )

        encoder_states: Optional[tuple[mx.array, ...]] = (
            (patch_embeds,) if output_hidden_states else None
        )
        for layer in self.transformer.layers:
            patch_embeds = layer(
                patch_embeds, position_embeddings=position_embedding, mask=mask
            )
            if encoder_states is not None:
                encoder_states = encoder_states + (patch_embeds,)

        return patch_embeds, encoder_states


class PixtralVisionTower(nn.Module):
    """Wrapper matching HF/Mistral ``vision_tower.vision_model.*`` parameter paths."""

    def __init__(self, config: PixtralVisionConfig) -> None:
        super().__init__()
        self.model_type = config.model_type
        self.vision_model = PixtralVisionModel(config)

    def __call__(
        self,
        x: mx.array,
        output_hidden_states: Optional[bool] = None,
        image_sizes: Optional[Any] = None,
    ) -> tuple[mx.array, Optional[tuple[mx.array, ...]]]:
        return self.vision_model(
            x, output_hidden_states=output_hidden_states, image_sizes=image_sizes
        )


class PixtralPatchMerger(nn.Module):
    def __init__(
        self, hidden_size: int, patch_size: int, spatial_merge_size: int
    ) -> None:
        super().__init__()
        self.patch = patch_size
        self.merge = spatial_merge_size
        self.merging_layer = nn.Linear(
            hidden_size * (spatial_merge_size**2), hidden_size, bias=False
        )

    def __call__(
        self, features: mx.array, image_sizes: Sequence[Sequence[int]]
    ) -> mx.array:
        s = self.merge
        d = int(features.shape[-1])
        parts = []
        start = 0
        for height, width in image_sizes:
            h, w = int(height) // self.patch, int(width) // self.patch
            grid = features[0, start : start + h * w].reshape(h // s, s, w // s, s, d)
            parts.append(grid.transpose(0, 2, 4, 1, 3).reshape(-1, d * s * s))
            start += h * w
        return self.merging_layer(mx.concatenate(parts))


class PixtralMultiModalAdapter(nn.Module):
    def __init__(
        self, vision_hidden_size: int, text_hidden_size: int, bias: bool = False
    ) -> None:
        super().__init__()
        self.w_in = nn.Linear(vision_hidden_size, text_hidden_size, bias=bias)
        self.w_out = nn.Linear(text_hidden_size, text_hidden_size, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w_out(nn.gelu_approx(self.w_in(x)))


def sanitize_pixtral_vision_weight(
    key: str, value: mx.array, num_heads: int
) -> tuple[str, mx.array]:
    """Map raw Mistral ``vision_encoder.*`` weights to ``vision_tower.vision_model.*``."""
    name = key.replace("vision_encoder.", "vision_tower.vision_model.", 1)
    if name.endswith(("attention.wq.weight", "attention.wk.weight")):
        # Native Pixtral rotates adjacent pairs; PixtralVisionModel uses halves.
        value = (
            value.reshape(num_heads, -1, 2, value.shape[-1])
            .swapaxes(1, 2)
            .reshape(value.shape)
        )
    for src, dst in (
        ("wq", "q_proj"),
        ("wk", "k_proj"),
        ("wv", "v_proj"),
        ("wo", "o_proj"),
        ("w1", "gate_proj"),
        ("w2", "down_proj"),
        ("w3", "up_proj"),
    ):
        name = name.replace(f".{src}.", f".{dst}.")
    if name.endswith("patch_conv.weight") and value.ndim == 4:
        # PyTorch Conv2d is [out, in, kH, kW]; MLX Conv2d expects [out, kH, kW, in].
        if value.shape[1] < value.shape[-1] or value.shape[1] in (1, 3, 4):
            value = value.transpose(0, 2, 3, 1)
    return name, value


__all__ = [
    "PixtralAttention",
    "PixtralEncoder",
    "PixtralEncoderLayer",
    "PixtralMLP",
    "PixtralMultiModalAdapter",
    "PixtralPatchMerger",
    "PixtralRotaryEmbedding",
    "PixtralVisionConfig",
    "PixtralVisionModel",
    "PixtralVisionTower",
    "sanitize_pixtral_vision_weight",
]
