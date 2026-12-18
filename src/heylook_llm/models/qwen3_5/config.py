"""Configuration dataclasses for native ``B=1`` Qwen 3.5 / Qwen 3.8 models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from .._primitives.protocol import (
    BaseModelConfig,
    config_kwargs,
    maybe_deserialize_config,
)
from .._primitives.vision_qwen import QwenVisionConfig

QWEN_CHAT_EOS_TOKEN_ID = 248046

_DEFAULT_ROPE_PARAMETERS: dict[str, Any] = {
    "type": "default",
    "mrope_section": [11, 11, 10],
    "rope_theta": 100000,
    "partial_rotary_factor": 0.25,
}


def sanitize_qwen3_5_key(key: str) -> str:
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
    return {sanitize_qwen3_5_key(k): v for k, v in quantization.items()}


def resolve_qwen_eos_token_id(
    eos_token_id: Optional[Union[int, list[int]]], text_config: Any
) -> Optional[Union[int, list[int]]]:
    if eos_token_id is not None:
        return eos_token_id

    if isinstance(text_config, Mapping):
        text_eos = text_config.get("eos_token_id")
    else:
        text_eos = getattr(text_config, "eos_token_id", None)

    if text_eos is None:
        return None

    if isinstance(text_eos, list):
        eos_values = [int(token_id) for token_id in text_eos]
    else:
        eos_values = [int(text_eos)]

    if QWEN_CHAT_EOS_TOKEN_ID not in eos_values:
        eos_values.append(QWEN_CHAT_EOS_TOKEN_ID)
    return eos_values


@dataclass
class Qwen3_5VisionConfig(QwenVisionConfig):
    model_type: str = "qwen3_5"

    def __post_init__(self) -> None:
        if (
            self.deepstack_visual_indexes is not None
            and len(self.deepstack_visual_indexes) > 0
        ):
            raise ValueError(
                "deepstack is disabled for qwen3.5 temporally, "
                f"but it is set to {self.deepstack_visual_indexes}"
            )
        self.deepstack_visual_indexes = []


@dataclass
class Qwen3_5TextConfig(BaseModelConfig):
    """Unified dense and MoE text configuration for Qwen 3.5 / Qwen 3.8."""

    model_type: str = "qwen3_5_text"
    hidden_size: int = 5120
    num_hidden_layers: int = 64
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    linear_num_value_heads: int = 48
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    intermediate_size: Optional[int] = None
    # MoE parameters (zero on dense models)
    num_experts: int = 0
    num_experts_per_tok: int = 0
    shared_expert_intermediate_size: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = True
    # Shared optional parameters
    eos_token_id: Optional[Union[int, list[int]]] = None
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    head_dim: Optional[int] = None
    rope_parameters: Optional[dict[str, Any]] = field(
        default_factory=lambda: dict(_DEFAULT_ROPE_PARAMETERS)
    )
    full_attention_interval: int = 4
    mtp_num_hidden_layers: int = 1
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None
    model_path: Optional[str] = None

    @property
    def is_moe(self) -> bool:
        return int(self.num_experts or 0) > 0

    def __post_init__(self) -> None:
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.rope_parameters is None:
            self.rope_parameters = dict(_DEFAULT_ROPE_PARAMETERS)
        else:
            rp = dict(self.rope_parameters)
            if "type" not in rp and "rope_type" in rp:
                rp["type"] = rp.pop("rope_type")
            for k, v in _DEFAULT_ROPE_PARAMETERS.items():
                rp.setdefault(k, list(v) if isinstance(v, list) else v)
            self.rope_parameters = rp
        if not self.is_moe and self.intermediate_size is None:
            self.intermediate_size = self.hidden_size * 4


@dataclass
class Qwen3_5ModelConfig(BaseModelConfig):
    text_config: Qwen3_5TextConfig = field(default_factory=Qwen3_5TextConfig)
    vision_config: Qwen3_5VisionConfig = field(default_factory=Qwen3_5VisionConfig)
    model_type: str = "qwen3_5"
    ignore_index: int = -100
    image_token_id: int = 248056
    video_token_id: int = 248057
    image_token_index: Optional[int] = None
    video_token_index: Optional[int] = None
    vision_start_token_id: int = 248045
    vision_end_token_id: int = 248046
    vocab_size: int = 248320
    eos_token_id: Optional[Union[int, list[int]]] = None
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None
    model_path: Optional[str] = None

    def __post_init__(self) -> None:
        if self.image_token_index is None:
            self.image_token_index = self.image_token_id
        if self.video_token_index is None:
            self.video_token_index = self.video_token_id
        self.eos_token_id = resolve_qwen_eos_token_id(
            self.eos_token_id, self.text_config
        )
        quantization = self.quantization
        self.quantization = sanitize_quantization_config(quantization)
        if self.quantization_config == quantization:
            self.quantization_config = self.quantization
        else:
            self.quantization_config = sanitize_quantization_config(
                self.quantization_config
            )

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Qwen3_5ModelConfig":
        flat = dict(params)
        flat["vision_config"] = maybe_deserialize_config(
            Qwen3_5VisionConfig, flat.get("vision_config")
        )
        flat["text_config"] = maybe_deserialize_config(
            Qwen3_5TextConfig, flat.get("text_config")
        )
        return cls(**config_kwargs(cls, flat))

    from_hf_dict = from_dict
