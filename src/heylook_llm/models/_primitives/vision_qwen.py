"""Shared Qwen3-VL / Qwen3.5 / Qwen4 vision tower with sync-free GPU fast paths.

Hoists rotary ``cos``/``sin`` and ``cu_seqlens`` splits outside the block loop,
avoids ``mx.split``/``mx.concatenate`` on single-frame inputs, and performs
bilinear position-embedding interpolation on GPU without ``.tolist()`` round-trips.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .attention import ensure_fused_sdpa
from .protocol import BaseModelConfig
from .rope import VisionRotaryEmbedding, rotate_half


@dataclass
class QwenVisionConfig(BaseModelConfig):
    model_type: str = "qwen4_moe_vision"
    depth: int = 27
    hidden_size: int = 1152
    out_hidden_size: int = 2048
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: list[int] = field(default_factory=list)
    hidden_act: str = "gelu_pytorch_tanh"
    initializer_range: float = 0.02
    skip_vision: bool = False


def check_patch_embed_shape(arr: mx.array) -> bool:
    shape = arr.shape
    if len(shape) != 5:
        return False
    _, out_channels, kh, kw, t = shape
    if t == 3:
        return True
    return out_channels >= kh and out_channels >= kw and kh == kw


@partial(mx.compile, shapeless=True)
def _apply_rotary_pointwise(
    tensor: mx.array, rotated: mx.array, cos: mx.array, sin: mx.array
) -> mx.array:
    orig_dtype = tensor.dtype
    return ((tensor * cos) + (rotated * sin)).astype(orig_dtype)


def apply_rotary_pos_emb_vision_cos_sin(
    tensor: mx.array, cos: mx.array, sin: mx.array
) -> mx.array:
    return _apply_rotary_pointwise(tensor, rotate_half(tensor), cos, sin)


class PatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 16,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        hidden_size: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(
            in_channels,
            hidden_size,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def __call__(self, hidden_states: mx.array) -> mx.array:
        weight = self.proj.weight.moveaxis(4, 1).reshape(self.hidden_size, -1)
        return hidden_states.reshape(-1, weight.shape[1]) @ weight.T + self.proj.bias


class PatchMerger(nn.Module):
    def __init__(
        self, config: QwenVisionConfig, use_postshuffle_norm: bool = False
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(
            x.reshape(-1, self.hidden_size) if self.use_postshuffle_norm else x
        ).reshape(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class VisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def __call__(
        self,
        x: mx.array,
        split_indices: list[int],
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        seq_length = x.shape[0]
        qkv = (
            self.qkv(x).reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        )
        q, k, v = mx.split(qkv, 3)

        q = apply_rotary_pos_emb_vision_cos_sin(q, cos, sin)
        k = apply_rotary_pos_emb_vision_cos_sin(k, cos, sin)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if not split_indices:
            output = ensure_fused_sdpa(q, k, v, self.scale)
        else:
            qs = mx.split(q, split_indices, axis=2)
            ks = mx.split(k, split_indices, axis=2)
            vs = mx.split(v, split_indices, axis=2)
            output = mx.concatenate(
                [
                    ensure_fused_sdpa(qi, ki, vi, self.scale)
                    for qi, ki, vi in zip(qs, ks, vs)
                ],
                axis=2,
            )

        output = output.transpose(0, 2, 1, 3).reshape(seq_length, -1)
        return self.proj(output)


class VisionMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.linear_fc2 = nn.Linear(hidden_dim, dim, bias=True)
        self.act_fn = nn.GELU(approx="tanh")

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class VisionBlock(nn.Module):
    def __init__(self, config: QwenVisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = VisionAttention(dim=config.hidden_size, num_heads=config.num_heads)
        self.mlp = VisionMLP(
            dim=config.hidden_size, hidden_dim=config.intermediate_size
        )

    def __call__(
        self,
        hidden_states: mx.array,
        split_indices: list[int],
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), split_indices, cos, sin
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class QwenVisionModel(nn.Module):
    """Sync-free Qwen3-VL / Qwen3.5 / Qwen4 vision encoder."""

    def __init__(self, config: QwenVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = PatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            hidden_size=config.hidden_size,
        )
        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = VisionRotaryEmbedding(head_dim // 2)
        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.blocks = [VisionBlock(config) for _ in range(config.depth)]
        self.merger = PatchMerger(config=config, use_postshuffle_norm=False)
        self.deepstack_visual_indexes = list(config.deepstack_visual_indexes)
        self.deepstack_merger_list = [
            PatchMerger(config=config, use_postshuffle_norm=True)
            for _ in range(len(self.deepstack_visual_indexes))
        ]

    def _rot_pos_emb(self, grid_list: list[list[int]]) -> mx.array:
        merge_size = self.spatial_merge_size
        max_hw = max(max(int(h), int(w)) for _, h, w in grid_list)
        freq_table = self.rotary_pos_emb(max_hw)
        pos_ids = []
        for num_frames, height, width in grid_list:
            num_frames, height, width = int(num_frames), int(height), int(width)
            merged_h, merged_w = height // merge_size, width // merge_size
            block_rows = mx.arange(merged_h)
            block_cols = mx.arange(merged_w)
            intra_row = mx.arange(merge_size)
            intra_col = mx.arange(merge_size)
            row_idx = (
                block_rows[:, None, None, None] * merge_size
                + intra_row[None, None, :, None]
            )
            col_idx = (
                block_cols[None, :, None, None] * merge_size
                + intra_col[None, None, None, :]
            )
            row_idx = mx.broadcast_to(
                row_idx, (merged_h, merged_w, merge_size, merge_size)
            ).reshape(-1)
            col_idx = mx.broadcast_to(
                col_idx, (merged_h, merged_w, merge_size, merge_size)
            ).reshape(-1)
            coords = mx.stack([row_idx, col_idx], axis=-1)
            if num_frames > 1:
                coords = mx.tile(coords, (num_frames, 1))
            pos_ids.append(coords)
        all_coords = pos_ids[0] if len(pos_ids) == 1 else mx.concatenate(pos_ids, axis=0)
        return mx.concatenate(
            [freq_table[all_coords[:, 0]], freq_table[all_coords[:, 1]]], axis=-1
        )

    def _fast_pos_embed_interpolate(self, grid_list: list[list[int]]) -> mx.array:
        idx_chunks: list[list[mx.array]] = [[] for _ in range(4)]
        wt_chunks: list[list[mx.array]] = [[] for _ in range(4)]
        grid_side = self.num_grid_per_side
        for _, h, w in grid_list:
            h, w = int(h), int(w)
            h_idxs = mx.linspace(0, grid_side - 1, h)
            w_idxs = mx.linspace(0, grid_side - 1, w)
            h_floor = h_idxs.astype(mx.int32)
            w_floor = w_idxs.astype(mx.int32)
            h_ceil = mx.minimum(h_floor + 1, grid_side - 1)
            w_ceil = mx.minimum(w_floor + 1, grid_side - 1)
            dh = h_idxs - h_floor.astype(mx.float32)
            dw = w_idxs - w_floor.astype(mx.float32)
            base_h = h_floor * grid_side
            base_hc = h_ceil * grid_side
            idx_chunks[0].append((base_h[:, None] + w_floor[None, :]).reshape(-1))
            idx_chunks[1].append((base_h[:, None] + w_ceil[None, :]).reshape(-1))
            idx_chunks[2].append((base_hc[:, None] + w_floor[None, :]).reshape(-1))
            idx_chunks[3].append((base_hc[:, None] + w_ceil[None, :]).reshape(-1))
            wt_chunks[0].append(((1 - dh)[:, None] * (1 - dw)[None, :]).reshape(-1))
            wt_chunks[1].append(((1 - dh)[:, None] * dw[None, :]).reshape(-1))
            wt_chunks[2].append((dh[:, None] * (1 - dw)[None, :]).reshape(-1))
            wt_chunks[3].append((dh[:, None] * dw[None, :]).reshape(-1))

        idx_tensor = mx.stack(
            [c[0] if len(c) == 1 else mx.concatenate(c, axis=0) for c in idx_chunks],
            axis=0,
        )
        pos_embeds = self.pos_embed(idx_tensor)
        weight_tensor = mx.stack(
            [c[0] if len(c) == 1 else mx.concatenate(c, axis=0) for c in wt_chunks],
            axis=0,
        ).astype(pos_embeds.dtype)
        pos_embeds = pos_embeds * weight_tensor[:, :, None]
        patch_pos = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        merge_size = self.spatial_merge_size
        permuted = []
        offset = 0
        for t, h, w in grid_list:
            t, h, w = int(t), int(h), int(w)
            n = h * w
            chunk = patch_pos[offset : offset + n]
            offset += n
            feat_dim = chunk.shape[-1]
            if t > 1:
                chunk = mx.tile(chunk, (t, 1))
            chunk = (
                chunk.reshape(
                    t,
                    h // merge_size,
                    merge_size,
                    w // merge_size,
                    merge_size,
                    feat_dim,
                )
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(-1, feat_dim)
            )
            permuted.append(chunk)
        return permuted[0] if len(permuted) == 1 else mx.concatenate(permuted, axis=0)

    def __call__(
        self, hidden_states: mx.array, grid_thw: mx.array, **kwargs: Any
    ) -> tuple[mx.array, list[mx.array]]:
        del kwargs
        grid_list = grid_thw.tolist()
        hidden_states = self.patch_embed(hidden_states)
        hidden_states = hidden_states + self._fast_pos_embed_interpolate(grid_list)
        freqs = self._rot_pos_emb(grid_list).reshape(hidden_states.shape[0], -1)
        hidden_states = hidden_states.reshape(hidden_states.shape[0], -1)

        cos = mx.expand_dims(mx.tile(mx.expand_dims(mx.cos(freqs), axis=1), (1, 1, 2)), axis=0)
        sin = mx.expand_dims(mx.tile(mx.expand_dims(mx.sin(freqs), axis=1), (1, 1, 2)), axis=0)

        split_indices: list[int] = []
        running = 0
        for t, h, w in grid_list:
            frame_tokens = int(h) * int(w)
            for _ in range(int(t)):
                running += frame_tokens
                split_indices.append(running)
        if split_indices:
            split_indices.pop()

        deepstack_features: list[mx.array] = []
        ds_index_map = {idx: pos for pos, idx in enumerate(self.deepstack_visual_indexes)}
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states, split_indices, cos, sin)
            if layer_num in ds_index_map:
                deepstack_features.append(
                    self.deepstack_merger_list[ds_index_map[layer_num]](hidden_states)
                )

        return self.merger(hidden_states), deepstack_features

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        sanitized: dict[str, mx.array] = {}
        for k, v in weights.items():
            if "position_ids" in k:
                continue
            if "patch_embed.proj.weight" in k:
                if v.ndim == 2:
                    c = self.config
                    sanitized[k] = v.reshape(
                        c.hidden_size,
                        c.in_channels,
                        c.temporal_patch_size,
                        c.patch_size,
                        c.patch_size,
                    ).transpose(0, 2, 3, 4, 1)
                elif check_patch_embed_shape(v):
                    sanitized[k] = v
                else:
                    sanitized[k] = v.transpose(0, 2, 3, 4, 1)
            else:
                sanitized[k] = v
        return sanitized
