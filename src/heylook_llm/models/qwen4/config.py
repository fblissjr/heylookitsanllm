"""Native ``B=1`` configuration classes for the Qwen4 model family.

Covers ``qwen4_exp``, ``qwen4_moe``, ``qwen4_moe_text``, ``qwen4``, and
``qwen4_text`` (with ``qwen4_exp_text`` aliased to ``qwen4_moe_text`` in the
registry).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional, Union

from .._primitives.protocol import (
    BaseModelConfig,
    config_kwargs,
    maybe_deserialize_config,
)
from .._primitives.vision_qwen import QwenVisionConfig

QWEN_CHAT_EOS_TOKEN_ID = 248046
QWEN4_MOE_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")
QWEN4_DENSE_MODEL_TYPES = ("qwen4", "qwen4_text")


def sanitize_qwen_key(key: str) -> str:
    if key.startswith("model.language_model.visual"):
        return key.replace("model.language_model.visual", "vision_tower", 1)
    if key.startswith("model.language_model"):
        return key.replace("model.language_model", "language_model.model", 1)
    if key.startswith("model.visual"):
        return key.replace("model.visual", "vision_tower", 1)
    if key.startswith("lm_head"):
        return key.replace("lm_head", "language_model.lm_head", 1)
    return key


def sanitize_quantization_config(quantization: Any) -> Any:
    if not isinstance(quantization, dict):
        return quantization
    return {sanitize_qwen_key(k): v for k, v in quantization.items()}


def resolve_qwen_eos_token_id(eos_token_id: Any, text_config: Any) -> Any:
    if eos_token_id is not None:
        return eos_token_id
    text_eos = (
        text_config.get("eos_token_id")
        if isinstance(text_config, dict)
        else getattr(text_config, "eos_token_id", None)
    )
    if text_eos is None:
        return None
    eos_values = (
        [int(t) for t in text_eos] if isinstance(text_eos, list) else [int(text_eos)]
    )
    if QWEN_CHAT_EOS_TOKEN_ID not in eos_values:
        eos_values.append(QWEN_CHAT_EOS_TOKEN_ID)
    return eos_values


def normalize_rope_parameters(parameters: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    out = dict(parameters or {})
    if "type" not in out:
        out["type"] = out.pop("rope_type", "default")
    else:
        out.pop("rope_type", None)
    out.setdefault("rope_theta", 10_000_000.0)
    out.setdefault("partial_rotary_factor", 0.25)
    out.setdefault("mrope_section", [11, 11, 10])
    return out


@dataclass
class Qwen4VisionConfig(QwenVisionConfig):
    model_type: str = "qwen4_moe_vision"

    def __post_init__(self) -> None:
        if self.deepstack_visual_indexes:
            raise ValueError(
                "Qwen4 does not use deepstack visual features, got "
                f"deepstack_visual_indexes={self.deepstack_visual_indexes}."
            )
        self.deepstack_visual_indexes = []


@dataclass
class Qwen4TextConfig(BaseModelConfig):
    """Unified text configuration for MoE (``qwen4_exp``/``qwen4_moe``) and dense ``qwen4``."""

    model_type: str = "qwen4_moe_text"
    hidden_size: int = 2048
    intermediate_size: int = 12288
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: Optional[int] = 256
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_experts: int = 0
    num_experts_per_tok: int = 0
    shared_expert_intermediate_size: int = 0
    moe_intermediate_size: int = 0
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 32768
    hc_count: int = 4
    hc_lowrank: int = 320
    layer_types: Optional[list[str]] = None
    full_attention_interval: int = 4
    ple_layer_ids: list[int] = field(default_factory=list)
    ple_embed_dim: Optional[int] = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 512
    seed: int = 1234
    ple_storage: Optional[dict[str, Any]] = None
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 256
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    output_gate_type: Optional[str] = None
    hidden_act: str = "silu"
    norm_topk_prob: bool = True
    mtp_num_hidden_layers: int = 1
    mtp_num_experts: Optional[int] = None
    mtp_num_experts_per_tok: Optional[int] = None
    mtp_use_dedicated_embeddings: bool = False
    mtp: Optional[dict[str, Any]] = None
    eos_token_id: Optional[Union[int, list[int]]] = None
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    rope_parameters: Optional[dict[str, Any]] = None
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None
    model_path: Optional[str] = None

    @property
    def is_dense(self) -> bool:
        return self.num_experts <= 0 or self.model_type in QWEN4_DENSE_MODEL_TYPES

    def __post_init__(self) -> None:
        if self.model_type in ("qwen4_exp", "qwen4_exp_text"):
            if self.output_gate_type is None:
                self.output_gate_type = "sigmoid"
            if self.indexer_head_dim == 256 and self.head_dim != 256:
                self.indexer_head_dim = 128
        else:
            if self.output_gate_type is None:
                self.output_gate_type = self.hidden_act

        if self.num_hidden_layers <= 0:
            raise ValueError(
                f"Qwen4 requires num_hidden_layers > 0, got {self.num_hidden_layers}"
            )
        if self.num_attention_heads <= 0:
            raise ValueError(
                f"Qwen4 requires num_attention_heads > 0, got {self.num_attention_heads}"
            )
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size
        self.ple_layer_ids = [] if self.is_dense else sorted(set(self.ple_layer_ids or []))

        if self.layer_types is None:
            if self.full_attention_interval <= 0:
                raise ValueError(
                    "Qwen4 requires full_attention_interval > 0 when layer_types is omitted, "
                    f"got {self.full_attention_interval}"
                )
            self.layer_types = [
                (
                    "linear_attention"
                    if (i + 1) % self.full_attention_interval
                    else "qwen_sparse_attention"
                )
                for i in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = [
                (
                    "qwen_sparse_attention"
                    if kind in {"full_attention", "indexed_attention"}
                    else kind
                )
                for kind in self.layer_types
            ]

        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length {len(self.layer_types)} != "
                f"num_hidden_layers {self.num_hidden_layers}"
            )
        unsupported = set(self.layer_types) - {
            "linear_attention",
            "qwen_sparse_attention",
        }
        if unsupported:
            raise ValueError(f"Unsupported Qwen4 layer types: {unsupported}")
        if self.hc_count <= 1:
            raise ValueError("Qwen4 requires hc_count > 1")
        if self.output_gate_type not in {"sigmoid", "silu"}:
            raise ValueError("Qwen4 output_gate_type must be 'sigmoid' or 'silu'")
        if self.indexer_kv_heads != 1:
            raise ValueError("Qwen4 QSA requires indexer_kv_heads=1")
        if self.indexer_compress_ratio <= 0:
            raise ValueError(
                "Qwen4 requires indexer_compress_ratio > 0, "
                f"got {self.indexer_compress_ratio}"
            )
        if self.indexer_budget <= 0 or self.indexer_budget % self.indexer_compress_ratio:
            raise ValueError("indexer_budget must be a positive multiple of indexer_compress_ratio")
        ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ple_layer_ids:
            if ngram_heads <= 0 or self.ple_embed_dim % ngram_heads:
                raise ValueError(
                    "ple_embed_dim must be divisible by total n-gram heads"
                )
            for layer_id in self.ple_layer_ids:
                if layer_id < 1 or layer_id > self.num_hidden_layers:
                    raise ValueError(f"Invalid one-indexed PLE layer: {layer_id}")
                if self.layer_types[layer_id - 1] != "linear_attention":
                    raise ValueError(
                        f"PLE is only supported on linear-attention layers, got {layer_id}"
                    )
            if self.eos_token_id is None:
                raise ValueError("eos_token_id is required when PLE is enabled")

        default_theta = 10000.0 if self.model_type in QWEN4_DENSE_MODEL_TYPES else 10_000_000.0
        default_prf = 1.0 if self.model_type in QWEN4_DENSE_MODEL_TYPES else 0.25
        rp = dict(self.rope_parameters or {})
        rp.setdefault("rope_theta", default_theta)
        rp.setdefault("partial_rotary_factor", default_prf)
        self.rope_parameters = normalize_rope_parameters(rp)

        q = self.quantization
        self.quantization = sanitize_quantization_config(q)
        if self.quantization_config == q:
            self.quantization_config = self.quantization
        else:
            self.quantization_config = sanitize_quantization_config(
                self.quantization_config
            )

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Qwen4TextConfig":
        raw = dict(params)
        mt = str(raw.get("model_type") or "qwen4_moe_text")
        if mt in ("qwen4_exp", "qwen4_exp_text"):
            raw.setdefault("split_ngram_parts", 128)
            raw.setdefault("indexer_head_dim", 128)
        elif mt in QWEN4_DENSE_MODEL_TYPES:
            raw.setdefault("indexer_n_heads", 16)
            raw.setdefault("indexer_head_dim", 256)
            raw.setdefault("num_experts", 0)
            raw.setdefault("num_experts_per_tok", 0)
        return cls(**config_kwargs(cls, raw))


@dataclass
class Qwen4ModelConfig(BaseModelConfig):
    text_config: Qwen4TextConfig = field(default_factory=Qwen4TextConfig)
    vision_config: Qwen4VisionConfig = field(default_factory=Qwen4VisionConfig)
    model_type: str = "qwen4_moe"
    ignore_index: int = -100
    image_token_id: int = 248056
    video_token_id: int = 248057
    image_token_index: Optional[int] = None
    video_token_index: Optional[int] = None
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    vocab_size: int = 248320
    eos_token_id: Optional[Union[int, list[int]]] = None
    tie_word_embeddings: Optional[bool] = None
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None
    model_path: Optional[str] = None

    text_config_class: ClassVar[type] = Qwen4TextConfig
    vision_config_class: ClassVar[type] = Qwen4VisionConfig

    def __post_init__(self) -> None:
        if self.image_token_index is None:
            self.image_token_index = self.image_token_id
        if self.video_token_index is None:
            self.video_token_index = self.video_token_id
        if self.tie_word_embeddings is not None:
            self.text_config.tie_word_embeddings = bool(self.tie_word_embeddings)
        else:
            self.tie_word_embeddings = bool(self.text_config.tie_word_embeddings)
        self.eos_token_id = resolve_qwen_eos_token_id(
            self.eos_token_id, self.text_config
        )
        q = self.quantization
        self.quantization = sanitize_quantization_config(q)
        if self.quantization_config == q:
            self.quantization_config = self.quantization
        else:
            self.quantization_config = sanitize_quantization_config(
                self.quantization_config
            )

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Qwen4ModelConfig":
        raw = dict(params)
        raw["vision_config"] = maybe_deserialize_config(
            Qwen4VisionConfig, raw.get("vision_config")
        )
        raw_text = dict(raw.get("text_config") or {})
        raw_mt = str(raw.get("model_type") or "qwen4_moe")
        if "model_type" not in raw_text:
            raw_text["model_type"] = (
                "qwen4_text"
                if raw_mt == "qwen4"
                else ("qwen4_exp" if raw_mt == "qwen4_exp" else "qwen4_moe_text")
            )
        if raw_text.get("eos_token_id") is None and raw.get("eos_token_id") is not None:
            raw_text["eos_token_id"] = raw["eos_token_id"]
        raw["text_config"] = Qwen4TextConfig.from_dict(raw_text)
        return cls(**config_kwargs(cls, raw))
