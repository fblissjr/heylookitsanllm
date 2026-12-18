"""Pure-MLX Gemma 4 Conformer audio encoder (for unified E2B / E4B checkpoints)."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from .._primitives.protocol import module_compute_dtype
from .config import Gemma4AudioConfig
from .vision import ClippableLinear


class AudioRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class SSCPConvBlock(nn.Module):
    def __init__(self, config: Gemma4AudioConfig, idx: int) -> None:
        super().__init__()
        in_channels = 1 if idx == 0 else config.subsampling_conv_channels[idx - 1]
        out_channels = config.subsampling_conv_channels[idx]
        self.time_stride = 2
        self.padding = (1, 1, 1, 1)
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=0,
            bias=False,
        )
        self.norm = nn.LayerNorm(out_channels, eps=config.rms_norm_eps, bias=False)

    def __call__(self, x: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
        x = mx.where(mask[:, :, None, None], 0.0, x)
        pad_t_top, pad_t_bottom, pad_f_left, pad_f_right = self.padding
        x = mx.pad(
            x,
            [(0, 0), (pad_t_top, pad_t_bottom), (pad_f_left, pad_f_right), (0, 0)],
        )
        x = self.conv(x)
        t_out = x.shape[1]
        output_mask = mask[:, :: self.time_stride][:, :t_out]
        x = nn.relu(self.norm(x))
        return x, output_mask


class SubSampleConvProjection(nn.Module):
    INPUT_FEAT_SIZE = 128

    def __init__(self, config: Gemma4AudioConfig) -> None:
        super().__init__()
        self.layer0 = SSCPConvBlock(config, idx=0)
        self.layer1 = SSCPConvBlock(config, idx=1)
        freq = self.INPUT_FEAT_SIZE
        for _ in range(2):
            freq = (freq + 2 - 3) // 2 + 1
        proj_input_dim = freq * config.subsampling_conv_channels[-1]
        self.input_proj_linear = nn.Linear(
            proj_input_dim, config.hidden_size, bias=False
        )

    def __call__(
        self, audio_mel: mx.array, mask: mx.array
    ) -> tuple[mx.array, mx.array]:
        x = mx.expand_dims(audio_mel, -1)
        x, mask = self.layer0(x, mask)
        x, mask = self.layer1(x, mask)
        b, t, f, c = x.shape
        x = self.input_proj_linear(x.reshape(b, t, f * c))
        return x, mask


class ConformerFeedForward(nn.Module):
    def __init__(self, config: Gemma4AudioConfig) -> None:
        super().__init__()
        self.gradient_clipping = config.gradient_clipping
        self.residual_weight = config.residual_weight
        self.pre_layer_norm = AudioRMSNorm(config.hidden_size)
        self.ffw_layer_1 = ClippableLinear(
            config.hidden_size, config.hidden_size * 4, bias=False
        )
        self.ffw_layer_2 = ClippableLinear(
            config.hidden_size * 4, config.hidden_size, bias=False
        )
        self.post_layer_norm = AudioRMSNorm(config.hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        residual = x
        x = mx.clip(x, -self.gradient_clipping, self.gradient_clipping)
        x = self.pre_layer_norm(x)
        x = self.ffw_layer_2(nn.silu(self.ffw_layer_1(x)))
        x = mx.clip(x, -self.gradient_clipping, self.gradient_clipping)
        x = self.post_layer_norm(x)
        return residual + x * self.residual_weight


class AudioRelativePositionEmbedding(nn.Module):
    def __init__(self, config: Gemma4AudioConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.channels = config.hidden_size
        self.head_dim = self.channels // self.num_heads
        self.max_backward = max(0, config.attention_context_left - 1)
        self.max_forward = config.attention_context_right
        self.pos_proj = nn.Linear(
            self.channels, self.num_heads * self.head_dim, bias=False
        )
        num_timescales = self.channels // 2
        log_inc = math.log(10000.0) / max(num_timescales - 1, 1)
        inv_timescales = mx.exp(mx.arange(num_timescales) * -log_inc)
        self._inv_timescales = inv_timescales.reshape(1, 1, num_timescales)

    def _get_timing_signal(self, position: mx.array, dtype: mx.Dtype) -> mx.array:
        scaled_time = position.astype(mx.float32)[..., None] * self._inv_timescales
        return mx.concatenate([mx.sin(scaled_time), mx.cos(scaled_time)], axis=-1).astype(
            dtype
        )

    def _relative_shift(
        self,
        term_bd: mx.array,
        batch_size: int,
        num_heads: int,
        num_blocks: int,
        block_size: int,
        context_size: int,
        max_span_plus_1: int,
    ) -> mx.array:
        pad_amount = (context_size + 1) - max_span_plus_1
        term_bd = mx.pad(term_bd, [(0, 0), (0, 0), (0, 0), (0, 0), (0, pad_amount)])
        term_bd = term_bd.reshape(
            batch_size, num_heads, num_blocks, block_size * (context_size + 1)
        )
        term_bd = term_bd[:, :, :, : block_size * context_size]
        return term_bd.reshape(
            batch_size, num_heads, num_blocks, block_size, context_size
        )

    def __call__(self, queries: mx.array, keys: mx.array) -> mx.array:
        b, u, w, n, h = queries.shape
        c = keys.shape[2]
        pos_indices = mx.arange(self.max_backward, -self.max_forward - 1, -1)[None]
        max_span_plus_1 = pos_indices.shape[1]

        proj_dtype = module_compute_dtype(self.pos_proj, fallback=queries.dtype)
        sin_emb = self._get_timing_signal(pos_indices, proj_dtype)
        sin_emb = self.pos_proj(sin_emb).reshape(
            max_span_plus_1, self.num_heads, self.head_dim
        )
        sin_emb = sin_emb.astype(queries.dtype)

        queries_p = queries.transpose(0, 3, 1, 2, 4)
        keys_p = keys.transpose(0, 3, 1, 4, 2)
        term_ac = queries_p @ keys_p

        sin_emb_t = sin_emb.transpose(1, 2, 0)
        q_reshaped = queries_p.reshape(b, n, u * w, h)
        term_bd = (q_reshaped @ sin_emb_t).reshape(b, n, u, w, max_span_plus_1)
        term_bd = self._relative_shift(term_bd, b, n, u, w, c, max_span_plus_1)
        return term_ac + term_bd


class AudioAttention(nn.Module):
    def __init__(self, config: Gemma4AudioConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_heads
        self.chunk_size = config.attention_chunk_size
        self.max_future_horizon = config.attention_context_right
        self.max_past_horizon = max(0, config.attention_context_left - 1)
        self.context_size = (
            self.chunk_size + self.max_past_horizon + self.max_future_horizon
        )
        self.invalid_logits_value = config.attention_invalid_logits_value
        self.softcap = config.attention_logit_cap

        self.relative_k_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.per_dim_scale = mx.zeros((self.head_dim,))
        self.q_proj = ClippableLinear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = ClippableLinear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.v_proj = ClippableLinear(
            self.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.post = ClippableLinear(self.hidden_size, self.hidden_size, bias=False)
        self.q_scale = (self.head_dim**-0.5) / math.log(2)
        self.k_scale = math.log(1 + math.e) / math.log(2)

        self._rel_pos = AudioRelativePositionEmbedding.__new__(
            AudioRelativePositionEmbedding
        )
        self._rel_pos.num_heads = self.num_heads
        self._rel_pos.channels = self.hidden_size
        self._rel_pos.head_dim = self.head_dim
        self._rel_pos.max_backward = self.max_past_horizon
        self._rel_pos.max_forward = self.max_future_horizon
        num_timescales = self.hidden_size // 2
        log_inc = math.log(10000.0) / max(num_timescales - 1, 1)
        inv_timescales = mx.exp(mx.arange(num_timescales) * -log_inc)
        self._rel_pos._inv_timescales = inv_timescales.reshape(1, 1, num_timescales)
        self._rel_pos.pos_proj = self.relative_k_proj

    def _pad_dim1(self, x: mx.array, pad_left: int, pad_right: int) -> mx.array:
        pads = [(0, 0)] * x.ndim
        pads[1] = (pad_left, pad_right)
        return mx.pad(x, pads)

    def _convert_to_block(self, x: mx.array) -> mx.array:
        b, t = x.shape[0], x.shape[1]
        rest = x.shape[2:]
        num_blocks = (t + self.chunk_size - 1) // self.chunk_size
        pad_len = num_blocks * self.chunk_size - t
        if pad_len > 0:
            x = self._pad_dim1(x, 0, pad_len)
        return x.reshape(b, num_blocks, self.chunk_size, *rest)

    def _extract_block_context(self, x: mx.array) -> mx.array:
        pad_left = self.max_past_horizon
        pad_right = self.max_future_horizon + self.chunk_size - 1
        x = self._pad_dim1(x, pad_left, pad_right)
        t_padded = x.shape[1]
        num_blocks = (t_padded - self.context_size) // self.chunk_size + 1
        starts = mx.arange(num_blocks) * self.chunk_size
        offsets = mx.arange(self.context_size)
        return x[:, starts[:, None] + offsets[None, :]]

    def __call__(
        self, hidden_states: mx.array, mask: mx.array, causal_valid_mask: mx.array
    ) -> mx.array:
        b, t = hidden_states.shape[:2]
        qkv_shape = (b, t, self.num_heads, self.head_dim)
        q = self.q_proj(hidden_states).astype(mx.float32).reshape(qkv_shape)
        k = self.k_proj(hidden_states).astype(mx.float32).reshape(qkv_shape)
        v = self.v_proj(hidden_states).astype(mx.float32).reshape(qkv_shape)

        q = q * (self.q_scale * nn.softplus(self.per_dim_scale))
        k = k * self.k_scale

        query_blocks = self._convert_to_block(q)
        key_blocks = self._extract_block_context(k)
        value_blocks = self._extract_block_context(v)
        u = query_blocks.shape[1]

        extracted_valid = self._extract_block_context(~mask)
        condition = (
            extracted_valid[:, None, :, None, :]
            & causal_valid_mask[None, None, None, :, :]
        )
        logits = self._rel_pos(query_blocks, key_blocks)
        logits = mx.tanh(logits / self.softcap) * self.softcap
        logits = mx.where(condition, logits, self.invalid_logits_value)

        probs = mx.softmax(logits, axis=-1)
        context = mx.einsum("bnuwc,bucnh->buwnh", probs, value_blocks)
        context = context.reshape(b, u * self.chunk_size, self.num_heads, self.head_dim)
        context = context[:, :t]
        b_out, t_out, n, h = context.shape
        return self.post(context.reshape(b_out, t_out, n * h))


class ConformerLightConv1d(nn.Module):
    def __init__(self, config: Gemma4AudioConfig) -> None:
        super().__init__()
        self.gradient_clipping = config.gradient_clipping
        self.causal_padding = config.conv_kernel_size - 1
        self.pre_layer_norm = AudioRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_start = ClippableLinear(
            config.hidden_size, config.hidden_size * 2, bias=False
        )
        self.depthwise_conv1d = nn.Conv1d(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size,
            kernel_size=config.conv_kernel_size,
            stride=1,
            padding=0,
            bias=False,
        )
        self.depthwise_conv1d.weight = mx.zeros(
            (config.hidden_size, config.conv_kernel_size, 1)
        )
        self.conv_norm = AudioRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_end = ClippableLinear(
            config.hidden_size, config.hidden_size, bias=False
        )

    def __call__(self, x: mx.array) -> mx.array:
        residual = x
        x = self.linear_start(self.pre_layer_norm(x))
        x1, x2 = mx.split(x, 2, axis=-1)
        x = x1 * mx.sigmoid(x2)
        x = mx.pad(x, [(0, 0), (self.causal_padding, 0), (0, 0)])
        x = mx.conv_general(
            x,
            self.depthwise_conv1d.weight,
            stride=1,
            padding=0,
            groups=x.shape[-1],
        )
        x = mx.clip(x, -self.gradient_clipping, self.gradient_clipping)
        x = self.linear_end(nn.silu(self.conv_norm(x)))
        return x + residual


class ConformerBlock(nn.Module):
    def __init__(self, config: Gemma4AudioConfig) -> None:
        super().__init__()
        self.gradient_clipping = config.gradient_clipping
        self.feed_forward1 = ConformerFeedForward(config)
        self.self_attn = AudioAttention(config)
        self.lconv1d = ConformerLightConv1d(config)
        self.feed_forward2 = ConformerFeedForward(config)
        self.norm_pre_attn = AudioRMSNorm(config.hidden_size)
        self.norm_post_attn = AudioRMSNorm(config.hidden_size)
        self.norm_out = AudioRMSNorm(config.hidden_size)

    def __call__(
        self, x: mx.array, mask: mx.array, causal_valid_mask: mx.array
    ) -> mx.array:
        x = self.feed_forward1(x)
        residual = x
        x = mx.clip(x, -self.gradient_clipping, self.gradient_clipping)
        x = self.self_attn(self.norm_pre_attn(x), mask, causal_valid_mask)
        x = mx.clip(x, -self.gradient_clipping, self.gradient_clipping)
        x = residual + self.norm_post_attn(x)
        x = x * (~mask)[:, :, None].astype(x.dtype)
        x = self.feed_forward2(self.lconv1d(x))
        x = mx.clip(x, -self.gradient_clipping, self.gradient_clipping)
        return self.norm_out(x)


class AudioEncoder(nn.Module):
    def __init__(self, config: Gemma4AudioConfig) -> None:
        super().__init__()
        self.config = config
        self.subsample_conv_projection = SubSampleConvProjection(config)
        self.layers = [ConformerBlock(config) for _ in range(config.num_hidden_layers)]
        self.output_proj = (
            nn.Linear(config.hidden_size, config.output_proj_dims, bias=True)
            if config.output_proj_dims is not None
            else None
        )

    def _build_causal_valid_mask(self) -> mx.array:
        chunk_size = self.config.attention_chunk_size
        max_future_horizon = self.config.attention_context_right
        max_past_horizon = max(0, self.config.attention_context_left - 1)
        context_size = chunk_size + max_past_horizon + max_future_horizon
        query = mx.arange(chunk_size)[:, None]
        context = mx.arange(context_size)[None, :]
        dist = query + max_past_horizon - context
        past_valid = (dist >= 0) & (dist < max_past_horizon)
        future_valid = (dist < 0) & (-dist < max_future_horizon)
        return (past_valid | future_valid).astype(mx.bool_)

    def __call__(
        self, audio_mel: mx.array, audio_mel_mask: mx.array
    ) -> tuple[mx.array, mx.array]:
        audio_encodings, current_mask = self.subsample_conv_projection(
            audio_mel, audio_mel_mask
        )
        causal_valid_mask = self._build_causal_valid_mask()
        for block in self.layers:
            audio_encodings = block(audio_encodings, current_mask, causal_valid_mask)
        if self.output_proj is not None:
            audio_encodings = self.output_proj(audio_encodings)
        if current_mask.shape[1] != audio_encodings.shape[1]:
            current_mask = current_mask[:, : audio_encodings.shape[1]]
        audio_encodings = mx.where(current_mask[:, :, None], 0.0, audio_encodings)
        return audio_encodings, current_mask


__all__ = [
    "AudioAttention",
    "AudioEncoder",
    "AudioRMSNorm",
    "AudioRelativePositionEmbedding",
    "ConformerBlock",
    "ConformerFeedForward",
    "ConformerLightConv1d",
    "SSCPConvBlock",
    "SubSampleConvProjection",
]
