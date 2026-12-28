"""Shared ``B=1`` DFlash and DFlash2 drafter primitives.

Unlike upstream ``mlx-vlm``'s ``DFlash2Config.validate()`` (which rejects
``is_causal=True``), ``DFlash2Config`` here natively permits ``is_causal=True``
when every layer uses ``sliding_attention``, matching causal sliding-window
DFlash2 checkpoints (e.g. Qwen4-35B-A3B) and defaulting ``runtime_block_size``
to ``min(4, max(2, int(trained)))`` when unset.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import os
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .caches import (
    create_causal_mask,
    make_buffered_rotating_kv_cache,
    make_kv_cache,
)
from .kernels.linear_kernels import FusedQuantizedLinears, fuse_quantized_linears
from .moe import swiglu
from .protocol import BaseModelConfig, config_kwargs
from .rope import initialize_rope


def _config_value(config: Any, name: str) -> Any:
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def validate_dflash_target(config: Any, target_model: Any, algorithm: str) -> None:
    """Validate that a DFlash/DFlash2/DSpark drafter matches ``target_model``."""
    language_model = getattr(target_model, "language_model", target_model)
    outer_config = getattr(language_model, "config", None)
    target_config = _config_value(outer_config, "text_config") or outer_config
    if target_config is None:
        target_config = getattr(language_model, "args", None)
    inner = getattr(language_model, "model", language_model)
    layers = getattr(inner, "layers", None)

    hidden_size = _config_value(target_config, "hidden_size")
    if hidden_size != config.hidden_size:
        raise ValueError(
            f"{algorithm} target hidden-size mismatch: "
            f"draft={config.hidden_size}, target={hidden_size}."
        )
    layer_count = (
        len(layers)
        if layers is not None
        else _config_value(target_config, "num_hidden_layers")
    )
    if config.num_target_layers is not None and layer_count != config.num_target_layers:
        raise ValueError(
            f"{algorithm} target layer-count mismatch: "
            f"draft={config.num_target_layers}, target={layer_count}."
        )
    if layer_count is None or any(i >= layer_count for i in config.target_layer_ids):
        raise ValueError(f"{algorithm} target layer indices exceed the target depth.")
    vocab_size = _config_value(target_config, "vocab_size")
    if vocab_size != config.vocab_size:
        raise ValueError(
            f"{algorithm} target vocabulary mismatch: "
            f"draft={config.vocab_size}, target={vocab_size}."
        )
    if not hasattr(language_model, "rollback_speculative_cache"):
        raise ValueError(
            f"{algorithm} target {type(language_model).__name__} does not expose "
            "speculative cache rollback support."
        )


def _is_strictly_increasing_ints(values: list[int]) -> bool:
    return all(
        isinstance(value, int) and (idx == 0 or values[idx - 1] < value)
        for idx, value in enumerate(values)
    )


@dataclass
class DFlashConfig(BaseModelConfig):
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    rope_theta: float = 10000000.0
    rope_scaling: Optional[dict[str, Any]] = None
    attention_bias: bool = False
    tie_word_embeddings: bool = True
    block_size: int = 16
    mask_token_id: int = 248070
    target_layer_ids: list[int] = field(default_factory=lambda: [1, 8, 15, 22, 29])
    num_target_layers: int = 32
    layer_types: list[str] = field(default_factory=list)
    sliding_window: Optional[int] = None
    final_logit_softcapping: Optional[float] = None
    runtime_block_size: Optional[int] = None
    draft_window_size: Optional[int] = None
    is_causal: bool = False
    attention_sink_bias: bool = False
    quantization: Optional[dict[str, Any]] = None

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "DFlashConfig":
        flat = dict(params)
        dflash_cfg = flat.pop("dflash_config", None) or {}
        for key in (
            "mask_token_id",
            "num_target_layers",
            "runtime_block_size",
            "draft_window_size",
        ):
            if key in dflash_cfg:
                flat[key] = dflash_cfg[key]
        if "target_layer_ids" in dflash_cfg:
            flat["target_layer_ids"] = list(dflash_cfg["target_layer_ids"])
        if "causal" in dflash_cfg:
            flat["is_causal"] = bool(dflash_cfg["causal"])
        elif "dflash_query_causal" in flat:
            flat["is_causal"] = bool(flat.pop("dflash_query_causal"))
        if "attention_sink_bias" in dflash_cfg:
            flat["attention_sink_bias"] = bool(dflash_cfg["attention_sink_bias"])
        if "num_target_layers" not in flat and flat.get("target_layer_ids"):
            flat["num_target_layers"] = max(flat["target_layer_ids"]) + 1
        rope_parameters = flat.pop("rope_parameters", None)
        if isinstance(rope_parameters, Mapping):
            rp = dict(rope_parameters)
            if "rope_theta" in rp:
                flat["rope_theta"] = rp.pop("rope_theta")
            flat["rope_scaling"] = rp
        return cls(**config_kwargs(cls, flat))

    from_hf_dict = from_dict


@dataclass
class DFlash2Config(DFlashConfig):
    model_type: str = "dflash2"
    backbone_model_type: str = "qwen3"
    architectures: list[str] = field(default_factory=list)
    hidden_act: str = "silu"
    rope_is_neox_style: bool = True
    input_embedding_scale: float = 1.0
    output_multiplier: float = 1.0
    conv_kernel_size: int = 0
    conv_group_size: int = 0
    selector_rank: int = 0
    selector_top_k: int = 0
    is_causal: bool = False
    no_rope_layers: list[int] = field(default_factory=list)
    num_target_layers: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        self.validate()

    def validate(self) -> None:
        positive_fields = (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "max_position_embeddings",
            "block_size",
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
        )
        for key in positive_fields:
            value = getattr(self, key)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"DFlash2 requires a positive integer {key}.")
        if self.num_target_layers is not None and (
            not isinstance(self.num_target_layers, int) or self.num_target_layers <= 0
        ):
            raise ValueError("DFlash2 requires a positive integer num_target_layers.")
        if self.model_type != "dflash2":
            raise ValueError(
                f"DFlash2 requires normalized model_type='dflash2', got {self.model_type!r}."
            )
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("DFlash2 attention heads must be divisible by KV heads.")
        if self.hidden_size % self.conv_group_size:
            raise ValueError("DFlash2 hidden_size must be divisible by conv_group_size.")
        if self.hidden_act != "silu":
            raise ValueError("DFlash2 currently supports only hidden_act='silu'.")
        if not 0 < self.selector_top_k <= self.vocab_size:
            raise ValueError("DFlash2 selector_top_k must fit inside the vocabulary.")
        if not 0 <= self.mask_token_id < self.vocab_size:
            raise ValueError("DFlash2 mask_token_id must be inside the vocabulary.")
        if len(self.layer_types) != self.num_hidden_layers or any(
            lt not in {"full_attention", "sliding_attention"} for lt in self.layer_types
        ):
            raise ValueError(
                "DFlash2 requires one supported attention type per draft layer."
            )
        if "sliding_attention" in self.layer_types and self.sliding_window is None:
            raise ValueError(
                "DFlash2 requires sliding_window for sliding_attention layers."
            )
        if (
            not self.target_layer_ids
            or not _is_strictly_increasing_ints(self.target_layer_ids)
            or any(
                lid < 0
                or (self.num_target_layers is not None and lid >= self.num_target_layers)
                for lid in self.target_layer_ids
            )
        ):
            raise ValueError(
                "DFlash2 target_layer_ids must be unique, increasing indices "
                "inside the target layer range."
            )
        if self.runtime_block_size is not None and (
            not isinstance(self.runtime_block_size, int)
            or not 2 <= self.runtime_block_size <= self.block_size
        ):
            raise ValueError(
                "DFlash2 runtime_block_size must be between 2 and block_size."
            )
        if self.is_causal and set(self.layer_types) != {"sliding_attention"}:
            raise ValueError(
                "DFlash2 causal draft blocks are only supported when all layers "
                "use sliding_attention."
            )

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "DFlash2Config":
        flat = dict(params)
        dflash = flat.pop("dflash_config", None)
        if not isinstance(dflash, Mapping):
            raise TypeError("DFlash2 requires a dflash_config object.")
        flat["backbone_model_type"] = str(flat.pop("model_type", "qwen3"))
        flat["model_type"] = "dflash2"
        for key in (
            "block_size",
            "mask_token_id",
            "target_layer_ids",
            "runtime_block_size",
            "draft_window_size",
            "final_logit_softcapping",
            "input_embedding_scale",
            "output_multiplier",
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
        ):
            if key in dflash:
                flat[key] = dflash[key]
        if "is_causal" not in flat:
            if "is_causal" in dflash:
                flat["is_causal"] = bool(dflash["is_causal"])
            elif "causal" in dflash:
                flat["is_causal"] = bool(dflash["causal"])
        if "target_layer_ids" in flat:
            flat["target_layer_ids"] = list(flat["target_layer_ids"])
        if dflash.get("num_target_layers") is not None:
            flat["num_target_layers"] = dflash["num_target_layers"]
        if dflash.get("use_swa"):
            if not flat.get("layer_types"):
                num_layers = flat.get("num_hidden_layers", cls.num_hidden_layers)
                flat["layer_types"] = ["sliding_attention"] * num_layers
            if flat.get("sliding_window") is None:
                flat["sliding_window"] = dflash.get("swa_window_size")
        rope_parameters = flat.pop("rope_parameters", None)
        if isinstance(rope_parameters, Mapping):
            rp = dict(rope_parameters)
            if "rope_theta" in rp:
                flat["rope_theta"] = rp.pop("rope_theta")
            flat["rope_scaling"] = rp
        if "runtime_block_size" not in flat:
            trained = int(flat["block_size"])
            if flat.get("is_causal"):
                flat["runtime_block_size"] = min(4, max(2, trained))
            else:
                # Non-causal DFlash2 (e.g. Muse-Glimmer 1.5) stays bandwidth-bound
                # through T=8 on MLX quantized matmul before stepping down at T>8.
                flat["runtime_block_size"] = min(8, max(2, trained))
        return cls(**config_kwargs(cls, flat))

    from_hf_dict = from_dict


def _build_rope(config: DFlashConfig) -> Any:
    traditional = not bool(getattr(config, "rope_is_neox_style", True))
    return initialize_rope(
        dims=config.head_dim,
        base=config.rope_theta,
        traditional=traditional,
        scaling_config=config.rope_scaling,
        max_position_embeddings=config.max_position_embeddings,
    )


def _no_rope(x: mx.array, offset: int = 0) -> mx.array:
    del offset
    return x


class DFlashAttention(nn.Module):
    def __init__(self, config: DFlashConfig, layer_idx: int) -> None:
        super().__init__()
        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        layer_types = config.layer_types or ["full_attention"] * config.num_hidden_layers
        self.is_sliding = layer_types[layer_idx] == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.is_causal = bool(getattr(config, "is_causal", False))
        self.attention_sink_bias = (
            mx.zeros((self.n_heads,))
            if getattr(config, "attention_sink_bias", False)
            else None
        )
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self._fused_qkv: Optional[FusedQuantizedLinears] = None

    def try_fuse_qkv(self) -> bool:
        if not (hasattr(self, "q_proj") and hasattr(self, "k_proj") and hasattr(self, "v_proj")):
            return False
        fused = fuse_quantized_linears(
            (self.q_proj, self.k_proj, self.v_proj), rebind_slices=True
        )
        self._fused_qkv = fused
        return fused is not None

    def _project_kv(self, x: mx.array) -> tuple[mx.array, mx.array]:
        return self.k_proj(x), self.v_proj(x)

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: Any,
        cache: Any,
        projected_context: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        b, seq_len, _ = x.shape
        ctx_len = x_ctx.shape[1]
        if self.is_sliding:
            if self.sliding_window is None:
                raise ValueError("sliding_window is required for sliding layers.")
            keep_ctx = self.sliding_window - 1 if self.is_causal else self.sliding_window
            if ctx_len > keep_ctx:
                skip = ctx_len - keep_ctx
                x_ctx = x_ctx[:, skip:]
                if projected_context is not None:
                    projected_context = tuple(v[:, skip:] for v in projected_context)  # type: ignore[assignment]
                ctx_len = x_ctx.shape[1]
                cache.offset += skip

        if self._fused_qkv is not None:
            queries, prop_k, prop_v = self._fused_qkv.project(x)
        else:
            queries = self.q_proj(x)
            prop_k, prop_v = self._project_kv(x)
        ctx_k, ctx_v = (
            self._project_kv(x_ctx) if projected_context is None else projected_context
        )
        queries = self.q_norm(queries.reshape(b, seq_len, self.n_heads, -1)).transpose(
            0, 2, 1, 3
        )
        ctx_k = self.k_norm(ctx_k.reshape(b, ctx_len, self.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        ctx_v = ctx_v.reshape(b, ctx_len, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        prop_k = self.k_norm(prop_k.reshape(b, seq_len, self.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        prop_v = prop_v.reshape(b, seq_len, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = rope(queries, offset=cache.offset + ctx_len)
        ctx_k = rope(ctx_k, offset=cache.offset)
        prop_k = rope(prop_k, offset=cache.offset + ctx_len)
        keys, values = cache.update_and_fetch(ctx_k, ctx_v)
        keys = mx.concatenate([keys, prop_k], axis=2)
        values = mx.concatenate([values, prop_v], axis=2)
        if self.is_causal:
            mask: Any = create_causal_mask(
                seq_len,
                offset=keys.shape[2] - seq_len,
                window_size=self.sliding_window,
            )
        elif (
            self.is_sliding
            and self.sliding_window is not None
            and int(keys.shape[2]) > int(self.sliding_window) + 1
        ):
            total_k = int(keys.shape[2])
            q_start = total_k - seq_len
            q_pos = mx.arange(q_start, total_k)[:, None]
            k_pos = mx.arange(0, total_k)[None, :]
            mask = mx.abs(q_pos - k_pos) <= int(self.sliding_window)
        else:
            mask = None
        out = mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=self.scale,
            mask=mask,
            sinks=self.attention_sink_bias,
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, seq_len, -1))


class DFlashMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self._fused_gate_up: Optional[FusedQuantizedLinears] = None

    def try_fuse_gate_up(self) -> bool:
        fused = fuse_quantized_linears(
            (self.gate_proj, self.up_proj), rebind_slices=True
        )
        self._fused_gate_up = fused
        return fused is not None

    def __call__(self, x: mx.array) -> mx.array:
        if self._fused_gate_up is not None:
            gate, up = self._fused_gate_up.project(x)
            return self.down_proj(swiglu(gate, up))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


def dflash_conv_kernel_enabled() -> bool:
    """Whether DFlash2 fused grouped dynamic causal conv Metal kernel is active."""
    raw = os.environ.get("HEYLOOK_DFLASH_CONV_KERNEL")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "off", "false", "no")


_DFLASH2_CONV_SOURCE = r"""
    uint e = thread_position_in_grid.x;
    uint c = e % H;
    uint t = (e / H) % L;
    uint bl = e / H;
    uint g = c / GS;
    T acc = T(0);
    for (int o = 0; o < KS; ++o) {
        T xv = int(t) >= o ? x[e - uint(o) * H] : T(0);
        T k = static_cast<T>(
            float(base[(SET * KS + o) * H + c])
            + float(dyn[((bl * 2 + SET) * KS + o) * G + g])
        );
        T prod = static_cast<T>(float(k) * float(xv));
        acc = static_cast<T>(float(acc) + float(prod));
    }
    out[e] = acc;
"""
_DFLASH2_CONV_KERNEL: Any = None


def _get_dflash2_conv_kernel():
    global _DFLASH2_CONV_KERNEL
    if _DFLASH2_CONV_KERNEL is None:
        _DFLASH2_CONV_KERNEL = mx.fast.metal_kernel(
            name="heylook_dflash2_conv",
            input_names=["x", "dyn", "base"],
            output_names=["out"],
            source=_DFLASH2_CONV_SOURCE,
        )
    return _DFLASH2_CONV_KERNEL


def _dflash2_conv_run(
    conv: Any, hidden: mx.array, dynamic: mx.array, which: int
) -> mx.array:
    _, length, width = hidden.shape
    (out,) = _get_dflash2_conv_kernel()(
        inputs=[mx.contiguous(hidden), mx.contiguous(dynamic), conv.base_kernel],
        template=[
            ("T", hidden.dtype),
            ("H", int(width)),
            ("L", int(length)),
            ("GS", int(conv.group_size)),
            ("G", int(width) // int(conv.group_size)),
            ("KS", int(conv.kernel_size)),
            ("SET", int(which)),
        ],
        grid=(int(hidden.size), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[hidden.shape],
        output_dtypes=[hidden.dtype],
    )
    return out


def dflash2_conv_prepare(
    conv: Any, hidden: mx.array, *, use_kernel: bool
) -> tuple[mx.array, mx.array]:
    if not use_kernel or not mx.metal.is_available():
        return conv.prepare(hidden)
    groups = int(hidden.shape[-1]) // int(conv.group_size)
    dynamic = conv.kernel_projection(hidden).reshape(
        *hidden.shape[:-1], 2, int(conv.kernel_size), groups
    )
    return _dflash2_conv_run(conv, hidden, dynamic, 0), dynamic


def dflash2_conv_finish(
    conv: Any, hidden: mx.array, dynamic: mx.array, *, use_kernel: bool
) -> mx.array:
    if not use_kernel or not mx.metal.is_available():
        return conv.finish(hidden, dynamic)
    return _dflash2_conv_run(conv, hidden, dynamic, 1)


def dflash_cached_layer_attend(
    layer: Any,
    x: mx.array,
    rope: Any,
    cache: Any,
) -> mx.array:
    """Attend block queries ``x`` (1, L, H) over already-ingested context KV + block."""
    attn = layer.self_attn
    batch, length, _ = x.shape
    fused_qkv = getattr(attn, "_fused_qkv", None)
    if fused_qkv is not None:
        queries, prop_k, prop_v = fused_qkv.project(x)
    else:
        queries = attn.q_proj(x)
        prop_k, prop_v = attn._project_kv(x)
    queries = attn.q_norm(
        queries.reshape(batch, length, attn.n_heads, attn.head_dim)
    ).transpose(0, 2, 1, 3)
    prop_k = attn.k_norm(
        prop_k.reshape(batch, length, attn.n_kv_heads, attn.head_dim)
    ).transpose(0, 2, 1, 3)
    prop_v = prop_v.reshape(batch, length, attn.n_kv_heads, attn.head_dim).transpose(
        0, 2, 1, 3
    )

    if getattr(layer, "use_rope", True):
        queries = rope(queries, offset=cache.offset)
        prop_k = rope(prop_k, offset=cache.offset)

    ctx_k = None
    ctx_v = None
    if getattr(cache, "keys", None) is not None:
        valid = int(getattr(cache, "_idx", cache.keys.shape[2]))
        if valid > 0:
            if attn.is_sliding and attn.sliding_window is not None:
                keep_cap = (
                    int(attn.sliding_window) - 1
                    if attn.is_causal
                    else int(attn.sliding_window)
                )
                keep = min(valid, keep_cap)
                ctx_k = cache.keys[..., valid - keep : valid, :]
                ctx_v = cache.values[..., valid - keep : valid, :]
            else:
                ctx_k = cache.keys[..., :valid, :]
                ctx_v = cache.values[..., :valid, :]

    if ctx_k is not None:
        keys = mx.concatenate([ctx_k, prop_k], axis=2)
        values = mx.concatenate([ctx_v, prop_v], axis=2)
        ctx_len = int(ctx_k.shape[2])
    else:
        keys, values = prop_k, prop_v
        ctx_len = 0

    if attn.is_causal:
        window = attn.sliding_window if attn.is_sliding else None
        if window is None or (ctx_len + length) <= int(window):
            mask: Any = "causal"
        else:
            mask = create_causal_mask(
                length, offset=ctx_len, window_size=int(window)
            )
    elif (
        attn.is_sliding
        and attn.sliding_window is not None
        and (ctx_len + length) > (int(attn.sliding_window) + 1)
    ):
        total_k = ctx_len + length
        q_pos = mx.arange(ctx_len, total_k)[:, None]
        k_pos = mx.arange(0, total_k)[None, :]
        mask = mx.abs(q_pos - k_pos) <= int(attn.sliding_window)
    else:
        mask = None

    out = mx.fast.scaled_dot_product_attention(
        queries,
        keys,
        values,
        scale=attn.scale,
        mask=mask,
        sinks=getattr(attn, "attention_sink_bias", None),
    )
    return attn.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, -1))


class DFlashDecoderLayer(nn.Module):
    def __init__(self, config: DFlashConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = DFlashAttention(config, layer_idx)
        self.mlp = DFlashMLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: Any,
        cache: Any,
        projected_context: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        h = x + self.self_attn(
            self.input_layernorm(x), x_ctx, rope, cache, projected_context
        )
        return h + self.mlp(self.post_attention_layernorm(h))

    def forward_cached_block(
        self,
        x: mx.array,
        rope: Any,
        cache: Any,
        *,
        use_conv_kernel: bool = True,
    ) -> mx.array:
        del use_conv_kernel
        h = x + dflash_cached_layer_attend(self, self.input_layernorm(x), rope, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class DFlashDraftModel(nn.Module):
    is_native_drafter = True
    layer_class: type = DFlashDecoderLayer

    def __init__(self, config: DFlashConfig) -> None:
        super().__init__()
        self.config = config
        if not self.config.layer_types:
            self.config.layer_types = ["full_attention"] * self.config.num_hidden_layers
        concat_dim = len(config.target_layer_ids) * config.hidden_size
        self.fc = nn.Linear(concat_dim, config.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [
            self.layer_class(config, i) for i in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rope = _build_rope(config)
        self.embed_tokens: Any = None
        self.embed_scale = 1.0
        self.lm_head: Any = None
        self.argmax_from_hidden: Any = None
        self._fused_context_kv_weight: Optional[mx.array] = None
        self._fused_context_kv: Optional[FusedQuantizedLinears] = None
        self.accept_lens: list[int] = []
        self.draft_lens: list[int] = []

    def bind_runtime_optimizations(self) -> bool:
        bound = False
        for layer in self.layers:
            if hasattr(layer.self_attn, "try_fuse_qkv") and layer.self_attn.try_fuse_qkv():
                bound = True
            if hasattr(layer.mlp, "try_fuse_gate_up") and layer.mlp.try_fuse_gate_up():
                bound = True
        if all(
            not getattr(layer.self_attn, "use_k_eq_v", False)
            and hasattr(layer.self_attn, "k_proj")
            and hasattr(layer.self_attn, "v_proj")
            for layer in self.layers
        ):
            projs = [
                proj
                for layer in self.layers
                for proj in (layer.self_attn.k_proj, layer.self_attn.v_proj)
            ]
            fused_q = fuse_quantized_linears(projs, rebind_slices=False)
            if fused_q is not None:
                self._fused_context_kv = fused_q
                self._fused_context_kv_weight = None
                bound = True
            elif projs and all(isinstance(p, nn.Linear) for p in projs):
                fused = mx.concatenate([p.weight for p in projs], axis=0)
                mx.eval(fused)
                self._fused_context_kv_weight = fused
                self._fused_context_kv = None
                bound = True
        if bound:
            mx.clear_cache()
        return bound

    def bind(self, target_model: Any) -> "DFlashDraftModel":
        if self.embed_tokens is None:
            if hasattr(target_model, "embed_tokens"):
                inner = target_model
            elif hasattr(target_model, "model") and hasattr(
                target_model.model, "embed_tokens"
            ):
                inner = target_model.model
            elif (
                hasattr(target_model, "language_model")
                and hasattr(target_model.language_model, "model")
                and hasattr(target_model.language_model.model, "embed_tokens")
            ):
                inner = target_model.language_model.model
            else:
                raise AttributeError(
                    f"Cannot find embed_tokens in {type(target_model).__name__}"
                )
            self.embed_tokens = inner.embed_tokens
            self.embed_scale = getattr(
                self.embed_tokens, "embed_scale", getattr(inner, "embed_scale", 1.0)
            )
        lm = getattr(target_model, "language_model", target_model)
        self.lm_head = (
            getattr(target_model, "lm_head", None)
            or getattr(lm, "lm_head", None)
            or self.embed_tokens.as_linear
        )
        self.argmax_from_hidden = getattr(lm, "speculative_argmax_from_hidden", None)
        return self

    def make_cache(self) -> list[Any]:
        window = getattr(self.config, "draft_window_size", None)
        if window is not None and int(window) > 0:
            return [
                make_buffered_rotating_kv_cache(
                    max_size=max(1, int(window) - 1), buffer_size=64
                )
                for _ in self.layers
            ]
        caches = []
        for lt in self.config.layer_types:
            if lt == "sliding_attention":
                if self.config.sliding_window is None:
                    raise ValueError("sliding_window required for sliding layers.")
                cap = (
                    self.config.sliding_window - 1
                    if bool(getattr(self.config, "is_causal", False))
                    else self.config.sliding_window
                )
                caches.append(
                    make_buffered_rotating_kv_cache(max_size=int(cap), buffer_size=64)
                )
            else:
                caches.append(make_kv_cache())
        return caches

    def make_chronological_cache(self, *, buffer_size: int = 64) -> list[Any]:
        """Create per-layer caches preserving chronological order for SWA DFlash."""
        cfg = self.config
        explicit_window = getattr(cfg, "draft_window_size", None)
        if explicit_window is not None and int(explicit_window) > 0:
            return [
                make_buffered_rotating_kv_cache(
                    max_size=max(1, int(explicit_window) - 1),
                    buffer_size=buffer_size,
                )
                for _ in self.layers
            ]
        layer_types = getattr(cfg, "layer_types", None) or [
            "full_attention"
        ] * len(self.layers)
        is_causal = bool(getattr(cfg, "is_causal", False))
        caches: list[Any] = []
        for layer_type in layer_types:
            if layer_type == "sliding_attention":
                window = getattr(cfg, "sliding_window", None)
                if window is None or int(window) <= 1:
                    raise ValueError(
                        "DFlash sliding_attention layer requires sliding_window > 1."
                    )
                cap = int(window) - 1 if is_causal else int(window)
                caches.append(
                    make_buffered_rotating_kv_cache(
                        max_size=cap,
                        buffer_size=buffer_size,
                    )
                )
            else:
                caches.append(make_kv_cache())
        return caches

    def project_context(self, captured: Sequence[mx.array]) -> mx.array:
        cat = (
            captured[0]
            if len(captured) == 1
            else mx.concatenate(list(captured), axis=-1)
        )
        return self.hidden_norm(self.fc(cat))

    def draft_block_hidden(
        self,
        inputs: mx.array,
        draft_cache: list[Any],
        *,
        use_conv_kernel: Optional[bool] = None,
        skip_anchor_norm: bool = False,
    ) -> mx.array:
        conv_fast = (
            dflash_conv_kernel_enabled()
            if use_conv_kernel is None
            else bool(use_conv_kernel)
        )
        h = self._embed_input_tokens(inputs)
        for layer, c in zip(self.layers, draft_cache):
            h = layer.forward_cached_block(
                h, self.rope, c, use_conv_kernel=conv_fast
            )
        if skip_anchor_norm:
            h = h[:, 1:]
        return self.norm(h)

    def reset(self, target_model: Any) -> list[Any]:
        self.bind(target_model)
        self.accept_lens = []
        self.draft_lens = []
        return self.make_cache()

    def _project_context_kv(self, hidden: mx.array) -> Any:
        if any(
            getattr(layer.self_attn, "use_k_eq_v", False)
            or not hasattr(layer.self_attn, "v_proj")
            for layer in self.layers
        ):
            return None
        if self._fused_context_kv is not None:
            chunks = self._fused_context_kv.project(hidden)
            return list(zip(chunks[::2], chunks[1::2]))
        projections = [
            proj
            for layer in self.layers
            for proj in (layer.self_attn.k_proj, layer.self_attn.v_proj)
        ]
        if not all(isinstance(p, nn.Linear) for p in projections):
            return None
        if self._fused_context_kv_weight is None:
            self._fused_context_kv_weight = mx.concatenate(
                [p.weight for p in projections], axis=0
            )
        projected = hidden @ self._fused_context_kv_weight.T
        chunks = mx.split(projected, len(projections), axis=-1)
        return list(zip(chunks[::2], chunks[1::2]))

    def _embed_input_tokens(self, inputs: mx.array) -> mx.array:
        return self.embed_tokens(inputs) * self.embed_scale

    def _logits(self, hidden: mx.array) -> mx.array:
        logits = self.lm_head(hidden)
        if self.config.final_logit_softcapping is not None:
            softcap = self.config.final_logit_softcapping
            logits = mx.tanh(logits / softcap) * softcap
        return logits

    def _hidden(
        self,
        inputs: mx.array,
        target_hidden: mx.array,
        cache: list[Any],
        *,
        skip_anchor_norm: bool = False,
    ) -> mx.array:
        h = self._embed_input_tokens(inputs)
        h_ctx = self.hidden_norm(self.fc(target_hidden))
        projected_context = self._project_context_kv(h_ctx)
        for idx, (layer, c) in enumerate(zip(self.layers, cache)):
            layer_ctx = None if projected_context is None else projected_context[idx]
            h = layer(h, h_ctx, self.rope, c, layer_ctx)
        if skip_anchor_norm:
            h = h[:, 1:]
        return self.norm(h)

    def __call__(
        self, inputs: mx.array, target_hidden: mx.array, cache: list[Any]
    ) -> mx.array:
        return self._logits(self._hidden(inputs, target_hidden, cache))

    def draft_block(
        self,
        last_bonus: Any,
        hidden: mx.array,
        cache: list[Any],
        block_size: int,
        sampler: Callable[[mx.array], mx.array],
        token_dtype: mx.Dtype = mx.int32,
    ) -> mx.array:
        mask_id = int(self.config.mask_token_id)
        if isinstance(last_bonus, int):
            block = mx.array([[last_bonus] + [mask_id] * (block_size - 1)], dtype=token_dtype)
        else:
            b = last_bonus.shape[0]
            masks = mx.full((b, block_size - 1), mask_id, dtype=token_dtype)
            block = mx.concatenate([last_bonus[:, None].astype(token_dtype), masks], axis=1)
        draft_hidden = self._hidden(block, hidden, cache, skip_anchor_norm=True)
        return sampler(self._logits(draft_hidden))


def _grouped_dynamic_convolve(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    group_size: int,
) -> mx.array:
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.reshape(batch, length, groups, group_size)
    dynamic = dynamic.reshape(batch, length, base.shape[0], groups, 1)
    output = mx.zeros_like(blocks)
    for offset in range(base.shape[0]):
        values = (
            blocks
            if offset == 0
            else mx.concatenate(
                [mx.zeros_like(blocks[:, :offset]), blocks[:, :-offset]], axis=1
            )
        )
        kernel = base[offset].reshape(1, 1, groups, group_size).astype(hidden.dtype)
        output = output + (kernel + dynamic[:, :, offset]) * values
    return output.reshape(hidden.shape)


class GroupedDynamicCausalConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, group_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * kernel_size * groups, bias=False
        )

    def prepare(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        groups = hidden.shape[-1] // self.group_size
        dynamic = self.kernel_projection(hidden).reshape(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        prepared = _grouped_dynamic_convolve(
            hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size
        )
        return prepared, dynamic[..., 1, :, :]

    def finish(self, hidden: mx.array, dynamic: mx.array) -> mx.array:
        return _grouped_dynamic_convolve(
            hidden, dynamic, self.base_kernel[1], self.group_size
        )


class DFlash2DecoderLayer(DFlashDecoderLayer):
    def __init__(self, config: DFlash2Config, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.use_rope = layer_idx not in config.no_rope_layers
        self.attention_conv = GroupedDynamicCausalConv(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )
        self.mlp_conv = GroupedDynamicCausalConv(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: Any,
        cache: Any,
        projected_context: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        if not self.use_rope:
            rope = _no_rope
        residual = x
        x_prep, kernel = self.attention_conv.prepare(self.input_layernorm(x))
        x = residual + self.attention_conv.finish(
            self.self_attn(x_prep, x_ctx, rope, cache, projected_context), kernel
        )
        residual = x
        x_prep, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return residual + self.mlp_conv.finish(self.mlp(x_prep), kernel)

    def forward_cached_block(
        self,
        x: mx.array,
        rope: Any,
        cache: Any,
        *,
        use_conv_kernel: bool = True,
    ) -> mx.array:
        residual = x
        x_prep, kernel = dflash2_conv_prepare(
            self.attention_conv, self.input_layernorm(x), use_kernel=use_conv_kernel
        )
        attended = dflash_cached_layer_attend(self, x_prep, rope, cache)
        h = residual + dflash2_conv_finish(
            self.attention_conv, attended, kernel, use_kernel=use_conv_kernel
        )
        residual = h
        x_prep, kernel = dflash2_conv_prepare(
            self.mlp_conv, self.post_attention_layernorm(h), use_kernel=use_conv_kernel
        )
        return residual + dflash2_conv_finish(
            self.mlp_conv, self.mlp(x_prep), kernel, use_kernel=use_conv_kernel
        )


class CandidateSelector(nn.Module):
    def __init__(self, config: DFlash2Config) -> None:
        super().__init__()
        self.top_k = config.selector_top_k
        self.predecessor_codebook = nn.Embedding(config.vocab_size, config.selector_rank)
        self.successor_codebook = nn.Embedding(config.vocab_size, config.selector_rank)
        self.hidden_projection = nn.Linear(
            config.hidden_size, config.selector_rank, bias=False
        )

    def select(
        self,
        hidden: mx.array,
        logits: mx.array,
        anchor_ids: mx.array,
        sampler: Callable[[mx.array], mx.array],
    ) -> mx.array:
        candidates = mx.argpartition(logits, -self.top_k, axis=-1)[..., -self.top_k :]
        unary = mx.take_along_axis(logits, candidates, axis=-1)
        hidden = self.hidden_projection(hidden)
        predecessor = anchor_ids.reshape(-1)
        path = []
        sample_proposal = getattr(sampler, "sample_proposal", None)
        for pos in range(hidden.shape[1]):
            edges = mx.sum(
                self.predecessor_codebook(predecessor)[:, None]
                * hidden[:, pos, None]
                * self.successor_codebook(candidates[:, pos]),
                axis=-1,
            )
            scores = unary[:, pos] + edges
            selected = (
                sample_proposal(scores)
                if callable(sample_proposal)
                else mx.argmax(scores, axis=-1)
            ).reshape(-1)
            predecessor = mx.take_along_axis(
                candidates[:, pos], selected[:, None], axis=-1
            )[:, 0]
            path.append(predecessor)
        return mx.stack(path, axis=1)


class DFlash2DraftModel(DFlashDraftModel):
    layer_class = DFlash2DecoderLayer
    prefer_requested_block_size = False
    dflash_initial_block_size = 3
    dflash_min_block_size = 3

    def __init__(self, config: DFlash2Config) -> None:
        super().__init__(config)
        self.candidate_selector = CandidateSelector(config)

    def validate_target_compatibility(self, target_model: Any) -> None:
        validate_dflash_target(self.config, target_model, "DFlash2")

    def bind(self, target_model: Any) -> "DFlash2DraftModel":
        self.validate_target_compatibility(target_model)
        super().bind(target_model)
        return self

    def _embed_input_tokens(self, inputs: mx.array) -> mx.array:
        return (
            self.embed_tokens(inputs)
            * self.embed_scale
            * self.config.input_embedding_scale
        )

    def _logits(self, hidden: mx.array) -> mx.array:
        logits = self.lm_head(hidden) * self.config.output_multiplier
        if self.config.final_logit_softcapping is not None:
            softcap = self.config.final_logit_softcapping
            logits = mx.tanh(logits / softcap) * softcap
        return logits

    def draft_block(
        self,
        last_bonus: Any,
        hidden: mx.array,
        cache: list[Any],
        block_size: int,
        sampler: Callable[[mx.array], mx.array],
        token_dtype: mx.Dtype = mx.int32,
    ) -> mx.array:
        proposal_length = int(block_size) - 1
        if proposal_length <= 0:
            batch = 1 if isinstance(last_bonus, int) else int(last_bonus.shape[0])
            return mx.zeros((batch, 0), dtype=token_dtype)
        anchor = (
            mx.array([last_bonus], dtype=token_dtype)
            if isinstance(last_bonus, int)
            else last_bonus.reshape(-1).astype(token_dtype)
        )
        masks = mx.full(
            (anchor.shape[0], proposal_length),
            int(self.config.mask_token_id),
            dtype=token_dtype,
        )
        draft_inputs = mx.concatenate([anchor[:, None], masks], axis=1)
        draft_hidden = self._hidden(
            draft_inputs, hidden, cache, skip_anchor_norm=True
        )
        return self.candidate_selector.select(
            draft_hidden, self._logits(draft_hidden), anchor, sampler
        ).astype(token_dtype)

    def sanitize(self, weights: Mapping[str, mx.array]) -> dict[str, mx.array]:
        normalized: dict[str, mx.array] = {}
        codebooks = {
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        }
        for key, value in weights.items():
            key = key.removeprefix("model.")
            if key in codebooks:
                key = f"{key}.weight"
            if key in normalized:
                raise ValueError(
                    f"Duplicate DFlash2 weight key after sanitization: {key}"
                )
            normalized[key] = value
        return normalized
