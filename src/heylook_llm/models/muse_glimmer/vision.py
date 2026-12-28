"""Pure-MLX Muse-Glimmer (1.0 & 1.5) perception encoder (ViT-G/14).

Supports both Muse 1.0's transposed ``xy`` position-embedding lookup
(``use_ij_pos_encoding=False``) and Muse 1.5's row-major ``ij`` lookup
(``use_ij_pos_encoding=True``), mixed quantized vision layers, and padded
fused Metal SDPA (``head_dim=96 -> 128``).

Zero ``mlx_vlm`` or ``providers/`` imports.
"""

from __future__ import annotations

from functools import partial
from typing import Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .._primitives.attention import ensure_fused_sdpa
from .._primitives.rope import rotate_half
from .config import MuseGlimmerVisionConfig, video_pool_factor


@partial(mx.compile, shapeless=True)
def _apply_rotary(
    q: mx.array,
    k: mx.array,
    rotated_q: mx.array,
    rotated_k: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> tuple[mx.array, mx.array]:
    cos = mx.expand_dims(cos, (0, 2)).astype(mx.float32)
    sin = mx.expand_dims(sin, (0, 2)).astype(mx.float32)
    q_dtype, k_dtype = q.dtype, k.dtype
    q = (q.astype(mx.float32) * cos + rotated_q.astype(mx.float32) * sin).astype(q_dtype)
    k = (k.astype(mx.float32) * cos + rotated_k.astype(mx.float32) * sin).astype(k_dtype)
    return q, k


def apply_rotary(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> tuple[mx.array, mx.array]:
    return _apply_rotary(q, k, rotate_half(q), rotate_half(k), cos, sin)


@partial(mx.compile, shapeless=True)
def gelu(x: mx.array) -> mx.array:
    return nn.gelu(x)


def _cu_seqlens(grid: Sequence[Sequence[int]]) -> list[int]:
    lengths: list[int] = []
    for temporal, height, width in grid:
        lengths.extend([int(height) * int(width)] * int(temporal))
    return [0] + np.cumsum(lengths).tolist()


def _window_index(
    grid: Sequence[Sequence[int]], window_size: int
) -> tuple[Optional[mx.array], list[int]]:
    indices = []
    cumulative = [0]
    offset = 0
    for temporal, height, width in grid:
        temporal, height, width = int(temporal), int(height), int(width)
        index = np.arange(temporal * height * width).reshape(temporal, height, width)
        pad_h = (-height) % window_size
        pad_w = (-width) % window_size
        n_h = (height + pad_h) // window_size
        n_w = (width + pad_w) // window_size
        padded = np.pad(
            index,
            ((0, 0), (0, pad_h), (0, pad_w)),
            constant_values=-100,
        )
        padded = padded.reshape(temporal, n_h, window_size, n_w, window_size).transpose(
            0, 1, 3, 2, 4
        )
        lengths = (padded != -100).sum(axis=(3, 4)).reshape(-1)
        flattened = padded.reshape(-1)
        indices.append(flattened[flattened != -100] + offset)
        for length in lengths:
            cumulative.append(cumulative[-1] + int(length))
        offset += temporal * height * width

    cumulative_arr = np.asarray(cumulative, dtype=np.int32)
    keep = np.concatenate(([True], cumulative_arr[1:] != cumulative_arr[:-1]))
    indices_arr = np.concatenate(indices).astype(np.int32, copy=False)
    identity = np.array_equal(indices_arr, np.arange(indices_arr.size, dtype=np.int32))
    window_index = None if identity else mx.array(indices_arr, dtype=mx.int32)
    return window_index, cumulative_arr[keep].tolist()


def _position_ids(grid: Sequence[Sequence[int]]) -> mx.array:
    result = []
    for temporal, height, width in grid:
        temporal, height, width = int(temporal), int(height), int(width)
        rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        coords = np.stack((cols.reshape(-1), rows.reshape(-1)), axis=-1) + 1
        result.append(np.tile(coords, (temporal, 1)))
    return mx.array(np.concatenate(result), dtype=mx.int32)


class PatchEmbedder(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig) -> None:
        super().__init__()
        patch_dim = config.patch_temporal * 3 * config.patch_size**2
        self.patch_embedding = nn.Linear(patch_dim, config.hidden_size, bias=False)
        self.position_embedding_table = nn.Embedding(
            config.pos_emb_height * config.pos_emb_width, config.hidden_size
        )
        self.num_grid_per_side = int(config.pos_emb_height)
        self.use_ij_pos_encoding = bool(getattr(config, "use_ij_pos_encoding", False))

    def _position_embeddings(self, grid: Sequence[Sequence[int]]) -> mx.array:
        side = self.num_grid_per_side
        all_indices: list[list[np.ndarray]] = [[] for _ in range(4)]
        all_weights: list[list[np.ndarray]] = [[] for _ in range(4)]

        for temporal, height, width in grid:
            # Muse 1.0 trained with transposed (xy) meshgrid roles; Muse 1.5 fixes
            # this to standard row-major (ij) order when use_ij_pos_encoding=True.
            if self.use_ij_pos_encoding:
                temporal, height, width = int(temporal), int(height), int(width)
            else:
                temporal, height, width = int(temporal), int(width), int(height)

            h_grid = (np.arange(height, dtype=np.float32) + 0.5) * (side / height) - 0.5
            w_grid = (np.arange(width, dtype=np.float32) + 0.5) * (side / width) - 0.5
            h0 = np.floor(h_grid).astype(np.int32)
            w0 = np.floor(w_grid).astype(np.int32)
            h1, w1 = h0 + 1, w0 + 1
            dh, dw = h_grid - h0, w_grid - w0
            vh0, vh1 = (h0 >= 0) & (h0 < side), (h1 >= 0) & (h1 < side)
            vw0, vw1 = (w0 >= 0) & (w0 < side), (w1 >= 0) & (w1 < side)
            h0, h1 = np.clip(h0, 0, side - 1), np.clip(h1, 0, side - 1)
            w0, w1 = np.clip(w0, 0, side - 1), np.clip(w1, 0, side - 1)

            indices = [
                (h0[:, None] * side + w0[None, :]).reshape(-1),
                (h0[:, None] * side + w1[None, :]).reshape(-1),
                (h1[:, None] * side + w0[None, :]).reshape(-1),
                (h1[:, None] * side + w1[None, :]).reshape(-1),
            ]
            weights = [
                ((1 - dh)[:, None] * (1 - dw)[None, :] * (vh0[:, None] & vw0[None, :])).reshape(-1),
                ((1 - dh)[:, None] * dw[None, :] * (vh0[:, None] & vw1[None, :])).reshape(-1),
                (dh[:, None] * (1 - dw)[None, :] * (vh1[:, None] & vw0[None, :])).reshape(-1),
                (dh[:, None] * dw[None, :] * (vh1[:, None] & vw1[None, :])).reshape(-1),
            ]
            for idx in range(4):
                all_indices[idx].append(np.tile(indices[idx], temporal))
                all_weights[idx].append(np.tile(weights[idx], temporal))

        indices_mx = mx.array(
            np.stack([np.concatenate(part) for part in all_indices]),
            dtype=mx.int32,
        )
        weights_mx = mx.array(
            np.stack([np.concatenate(part) for part in all_weights]),
            dtype=mx.float32,
        )
        table = self.position_embedding_table(indices_mx)
        return mx.sum(table * weights_mx[..., None], axis=0)

    def __call__(
        self, pixel_values: mx.array, grid: Sequence[Sequence[int]]
    ) -> mx.array:
        embeddings = self.patch_embedding(pixel_values)
        positions = self._position_embeddings(grid).astype(embeddings.dtype)
        return embeddings + positions


class VisionAttention(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def __call__(
        self,
        hidden_states: mx.array,
        split_points: list[int],
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        length = int(hidden_states.shape[0])
        q = self.q_proj(hidden_states).reshape(1, length, self.num_heads, -1)
        k = self.k_proj(hidden_states).reshape(1, length, self.num_heads, -1)
        v = self.v_proj(hidden_states).reshape(1, length, self.num_heads, -1)
        q, k = apply_rotary(q, k, cos, sin)
        q, k, v = (tensor.transpose(0, 2, 1, 3) for tensor in (q, k, v))

        if split_points:
            chunks = [mx.split(tensor, split_points, axis=2) for tensor in (q, k, v)]
            output = mx.concatenate(
                [
                    ensure_fused_sdpa(q_chunk, k_chunk, v_chunk, self.scale)
                    for q_chunk, k_chunk, v_chunk in zip(*chunks)
                ],
                axis=2,
            )
        else:
            output = ensure_fused_sdpa(q, k, v, self.scale)
        output = output.transpose(0, 2, 1, 3).reshape(length, -1)
        return self.proj(output)


class VisionMLP(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(gelu(self.fc1(x)))


class VisionBlock(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = VisionAttention(config)
        self.mlp = VisionMLP(config)

    def __call__(
        self,
        x: mx.array,
        split_points: list[int],
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        x = x + self.attn(self.norm1(x), split_points, cos, sin)
        return x + self.mlp(self.norm2(x))


class VisionModel(nn.Module):
    def __init__(self, config: MuseGlimmerVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.video_pool_factor = video_pool_factor(config.video_compression_ratio)
        self.patch_embedder = PatchEmbedder(config)
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = [VisionBlock(config) for _ in range(config.num_hidden_layers)]
        self.ln_post = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        head_dim = config.hidden_size // config.num_attention_heads
        spatial_dim = head_dim // 2
        rope_theta = float((config.rope_parameters or {}).get("rope_theta", 10000.0))
        self.rope_theta = rope_theta
        self.rope_spatial_dim = spatial_dim
        self._inv_freq = 1.0 / (
            rope_theta
            ** (mx.arange(0, spatial_dim, 2, dtype=mx.float32) / spatial_dim)
        )
        mx.eval(self._inv_freq)

    def _rotary(self, position_ids: mx.array) -> tuple[mx.array, mx.array]:
        width = position_ids[:, 0].astype(mx.float32)
        height = position_ids[:, 1].astype(mx.float32)
        freq_w = width[:, None] * self._inv_freq[None, :]
        freq_h = height[:, None] * self._inv_freq[None, :]
        freqs = mx.concatenate((freq_w, freq_h, freq_w, freq_h), axis=-1)
        return mx.cos(freqs), mx.sin(freqs)

    def _pixel_shuffle(
        self,
        hidden_states: mx.array,
        grid: Sequence[Sequence[int]],
        pool_factor: int = 1,
    ) -> mx.array:
        merge = self.config.merge_size
        dim = int(hidden_states.shape[-1])
        outputs = []
        offset = 0
        for temporal, height, width in grid:
            temporal, height, width = int(temporal), int(height), int(width)
            count = temporal * height * width
            chunk = hidden_states[offset : offset + count]
            if height % (merge * pool_factor) or width % (merge * pool_factor):
                raise ValueError(
                    "Patch grid must be divisible by the pooling and merge factors."
                )
            if pool_factor > 1:
                height //= pool_factor
                width //= pool_factor
                chunk = chunk.reshape(
                    temporal, height, pool_factor, width, pool_factor, dim
                )
                chunk = (
                    chunk.astype(mx.float32)
                    .mean(axis=(2, 4))
                    .astype(hidden_states.dtype)
                )
            else:
                chunk = chunk.reshape(temporal, height, width, dim)
            chunk = chunk.reshape(
                temporal,
                height // merge,
                merge,
                width // merge,
                merge,
                dim,
            ).transpose(0, 1, 3, 5, 2, 4)
            outputs.append(chunk.reshape(-1, dim * merge * merge))
            offset += count
        return mx.concatenate(outputs, axis=0)

    def _encode(
        self,
        pixel_values: mx.array,
        grid: Sequence[Sequence[int]],
        pool_factor: int,
    ) -> mx.array:
        full_split_points = _cu_seqlens(grid)[1:-1]
        window_side = self.config.pos_emb_height
        window_index, window_cu = _window_index(grid, window_side)
        window_split_points = window_cu[1:-1]

        hidden_states = self.ln_pre(self.patch_embedder(pixel_values, grid))
        positions = _position_ids(grid)
        if window_index is not None:
            hidden_states = hidden_states[window_index]
            positions = positions[window_index]
        cos, sin = self._rotary(positions)

        layer_types = self.config.layer_types or ()
        for idx, block in enumerate(self.layers):
            split_points = (
                full_split_points
                if layer_types[idx] == "full_attention"
                else window_split_points
            )
            hidden_states = block(hidden_states, split_points, cos, sin)

        if window_index is not None:
            hidden_states = hidden_states[mx.argsort(window_index)]
        hidden_states = self.ln_post(hidden_states)
        return self._pixel_shuffle(hidden_states, grid, pool_factor)

    def __call__(
        self,
        pixel_values: mx.array,
        grid_thw: mx.array,
        *,
        is_video: bool = False,
    ) -> mx.array:
        grid = grid_thw.tolist()
        pool = self.video_pool_factor if is_video else 1
        # Temporal groups attend independently; bound ViT working set for long clips.
        max_patches = 16384
        if int(pixel_values.shape[0]) <= max_patches:
            return self._encode(pixel_values, grid, pool)

        outputs = []
        offset = 0
        for temporal, height, width in grid:
            temporal, height, width = int(temporal), int(height), int(width)
            step = max(1, max_patches // (height * width))
            for start in range(0, temporal, step):
                groups = min(step, temporal - start)
                end = offset + groups * height * width
                features = self._encode(
                    pixel_values[offset:end], [(groups, height, width)], pool
                )
                mx.eval(features)
                outputs.append(features)
                offset = end
        return mx.concatenate(outputs, axis=0)


__all__ = [
    "PatchEmbedder",
    "VisionAttention",
    "VisionBlock",
    "VisionMLP",
    "VisionModel",
    "apply_rotary",
    "gelu",
]
