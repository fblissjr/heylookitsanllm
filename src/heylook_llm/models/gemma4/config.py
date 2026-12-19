"""Pure-MLX configuration dataclasses for native ``B=1`` Gemma 4 models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from .._primitives.protocol import BaseModelConfig, config_kwargs


@dataclass
class Gemma4AudioConfig(BaseModelConfig):
    model_type: str = "gemma4_audio"
    hidden_size: int = 1024
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    attention_chunk_size: int = 12
    attention_context_left: int = 13
    attention_context_right: int = 0
    attention_logit_cap: float = 50.0
    attention_invalid_logits_value: float = -1e9
    conv_kernel_size: int = 5
    subsampling_conv_channels: list[int] = field(default_factory=lambda: [128, 32])
    residual_weight: float = 0.5
    gradient_clipping: float = 10000000000.0
    rms_norm_eps: float = 1e-6
    output_proj_dims: Optional[int] = 1536
    use_clipped_linears: bool = True


@dataclass
class Gemma4VisionConfig(BaseModelConfig):
    model_type: str = "gemma4_vision"
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 16
    num_attention_heads: int = 12
    num_key_value_heads: int = 12
    head_dim: int = 64
    patch_size: int = 16
    pooling_kernel_size: int = 3
    position_embedding_size: int = 10240
    default_output_length: int = 280
    rms_norm_eps: float = 1e-6
    standardize: bool = False
    use_clipped_linears: bool = False
    rope_parameters: Optional[dict[str, Any]] = field(
        default_factory=lambda: {"rope_theta": 100.0, "rope_type": "default"}
    )

    def __post_init__(self) -> None:
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_theta": 100.0, "rope_type": "default"}


@dataclass
class Gemma4TextConfig(BaseModelConfig):
    model_type: str = "gemma4_text"
    hidden_size: int = 1536
    num_hidden_layers: int = 35
    intermediate_size: int = 6144
    num_attention_heads: int = 8
    head_dim: int = 256
    global_head_dim: int = 512
    rms_norm_eps: float = 1e-6
    vocab_size: int = 262144
    vocab_size_per_layer_input: int = 262144
    num_key_value_heads: int = 1
    num_global_key_value_heads: Optional[int] = None
    num_kv_shared_layers: int = 20
    pad_token_id: int = 0
    hidden_size_per_layer_input: int = 256
    rope_traditional: bool = False
    rope_parameters: Optional[dict[str, Any]] = None
    sliding_window: int = 512
    sliding_window_pattern: int = 5
    max_position_embeddings: int = 131072
    attention_k_eq_v: bool = False
    final_logit_softcapping: Optional[float] = 30.0
    use_double_wide_mlp: bool = True
    enable_moe_block: bool = False
    num_experts: Optional[int] = None
    top_k_experts: Optional[int] = None
    moe_intermediate_size: Optional[int] = None
    layer_types: Optional[list[str]] = None
    use_bidirectional_attention: Optional[str] = None
    tie_word_embeddings: bool = True
    exact_speculative_verify: bool = False
    per_layer_config: Optional[dict[str, dict[str, Any]] | list[dict[str, Any]]] = None
    eos_token_id: Any = None
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.layer_types is None:
            self.layer_types = [
                (
                    "full_attention"
                    if (i + 1) % self.sliding_window_pattern == 0
                    else "sliding_attention"
                )
                for i in range(self.num_hidden_layers)
            ]
        if self.rope_parameters is None:
            self.rope_parameters = {
                "full_attention": {
                    "partial_rotary_factor": 1.0,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "partial_rotary_factor": 1.0,
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            }
        apply_per_layer_config(self)

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Gemma4TextConfig":
        flat = dict(params)
        if (
            flat.get("moe_intermediate_size") is None
            and flat.get("expert_intermediate_size") is not None
        ):
            flat["moe_intermediate_size"] = flat["expert_intermediate_size"]
        return cls(**config_kwargs(cls, flat))


def global_attention_from_per_layer_config(
    per_layer_config: Optional[Mapping[str, Mapping[str, Any]]],
    layer_types: list[str],
    head_dim: int,
    num_key_value_heads: int,
) -> tuple[Optional[int], Optional[int]]:
    """Resolve full-attention ``head_dim`` and KV heads from dict-format ``per_layer_config``.

    ``transformers >= 5.15`` emits ``{layer_index: {"head_dim": ..., "num_key_value_heads": ...}}``
    for full-attention layers instead of top-level ``global_head_dim`` /
    ``num_global_key_value_heads``. Missing layers/fields inherit the base values.
    """
    if per_layer_config is None:
        return None, None
    layer_overrides: dict[int, Mapping[str, Any]] = {}
    for index, overrides in per_layer_config.items():
        layer = int(index)
        if not 0 <= layer < len(layer_types) or layer_types[layer] != "full_attention":
            raise ValueError(
                f"per_layer_config overrides layer {layer}, which is not a "
                "full-attention layer; this is not supported"
            )
        unknown = set(overrides) - {"head_dim", "num_key_value_heads"}
        if unknown:
            raise ValueError(f"per_layer_config has unsupported keys {sorted(unknown)}")
        layer_overrides[layer] = overrides
    head_dims: set[int] = set()
    kv_heads: set[int] = set()
    for layer, layer_type in enumerate(layer_types):
        if layer_type != "full_attention":
            continue
        overrides = layer_overrides.get(layer, {})
        head_dims.add(int(overrides.get("head_dim", head_dim)))
        kv_heads.add(int(overrides.get("num_key_value_heads", num_key_value_heads)))
    if len(head_dims) > 1 or len(kv_heads) > 1:
        raise ValueError(
            "per_layer_config gives full-attention layers different shapes; "
            "this is not supported"
        )
    return next(iter(head_dims), None), next(iter(kv_heads), None)


def apply_per_layer_config(config: Gemma4TextConfig) -> None:
    """Apply ``per_layer_config`` overrides (dict or legacy list format)."""
    if not config.per_layer_config:
        return
    if isinstance(config.per_layer_config, Mapping):
        head_dim, kv_heads = global_attention_from_per_layer_config(
            config.per_layer_config,
            config.layer_types or [],
            config.head_dim,
            config.num_key_value_heads,
        )
        if head_dim is not None:
            config.global_head_dim = head_dim
        if kv_heads is not None:
            config.num_global_key_value_heads = kv_heads
        return
    for layer_cfg in config.per_layer_config:
        if layer_cfg.get("layer_type") == "full_attention":
            if "head_dim" in layer_cfg:
                config.global_head_dim = layer_cfg["head_dim"]
            if "num_key_value_heads" in layer_cfg:
                config.num_global_key_value_heads = layer_cfg["num_key_value_heads"]
            break


@dataclass
class Gemma4ModelConfig(BaseModelConfig):
    text_config: Gemma4TextConfig = field(default_factory=Gemma4TextConfig)
    vision_config: Optional[Gemma4VisionConfig] = None
    audio_config: Optional[Gemma4AudioConfig] = None
    model_type: str = "gemma4"
    vocab_size: int = 262144
    ignore_index: int = -100
    image_token_index: int = 258880
    image_token_id: int = 258880
    video_token_index: int = 258884
    video_token_id: int = 258884
    boi_token_id: int = 255999
    eoi_token_id: int = 258882
    audio_token_id: int = 258881
    boa_token_id: int = 256000
    eoa_token_id: int = 258883
    hidden_size: int = 1536
    pad_token_id: int = 0
    vision_soft_tokens_per_image: int = 280
    audio_ms_per_token: int = 40
    eos_token_id: Optional[list[int]] = None
    tie_word_embeddings: bool = True
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None
    model_path: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.text_config, Mapping):
            self.text_config = Gemma4TextConfig.from_dict(self.text_config)
        if isinstance(self.vision_config, Mapping):
            self.vision_config = (
                Gemma4VisionConfig.from_dict(self.vision_config)
                if self.vision_config
                else None
            )
        if isinstance(self.audio_config, Mapping):
            self.audio_config = (
                Gemma4AudioConfig.from_dict(self.audio_config)
                if self.audio_config
                else None
            )
        self.image_token_index = int(self.image_token_id or self.image_token_index)
        self.image_token_id = self.image_token_index
        self.video_token_index = int(self.video_token_id or self.video_token_index)
        self.video_token_id = self.video_token_index
        if self.text_config is not None:
            self.hidden_size = self.text_config.hidden_size
            self.vocab_size = self.text_config.vocab_size
            if self.eos_token_id is not None and self.text_config.eos_token_id is None:
                self.text_config.eos_token_id = self.eos_token_id
            if not self.tie_word_embeddings:
                self.text_config.tie_word_embeddings = False

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Gemma4ModelConfig":
        flat = dict(params)
        if "image_token_id" in flat and "image_token_index" not in flat:
            flat["image_token_index"] = flat["image_token_id"]
        if "video_token_id" in flat and "video_token_index" not in flat:
            flat["video_token_index"] = flat["video_token_id"]
        return cls(**config_kwargs(cls, flat))


AudioConfig = Gemma4AudioConfig
VisionConfig = Gemma4VisionConfig
TextConfig = Gemma4TextConfig
ModelConfig = Gemma4ModelConfig

__all__ = [
    "AudioConfig",
    "Gemma4AudioConfig",
    "Gemma4ModelConfig",
    "Gemma4TextConfig",
    "Gemma4VisionConfig",
    "ModelConfig",
    "TextConfig",
    "VisionConfig",
    "apply_per_layer_config",
]
