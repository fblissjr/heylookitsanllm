"""Pure-MLX Muse-Glimmer (1.0 & 1.5) model configuration dataclasses.

Zero ``mlx_vlm`` or ``providers/`` imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any, Optional, Union

from .._primitives.protocol import BaseModelConfig, config_kwargs


def video_pool_factor(ratio: int) -> int:
    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, int)
        or ratio < 1
        or math.isqrt(ratio) ** 2 != ratio
    ):
        raise ValueError("video_compression_ratio must be a positive perfect square.")
    return math.isqrt(ratio)


@dataclass
class MuseGlimmerVisionConfig(BaseModelConfig):
    model_type: str = "muse_glimmer_vision"
    patch_size: int = 14
    patch_temporal: int = 2
    merge_size: int = 2
    pos_emb_height: int = 32
    pos_emb_width: int = 32
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_attention_heads: int = 16
    num_hidden_layers: int = 50
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    max_position_embeddings: int = 1024
    rope_parameters: Optional[dict[str, Any]] = None
    layer_types: Optional[list[str]] = None
    use_ij_pos_encoding: bool = False
    video_compression_ratio: int = 1

    def __post_init__(self) -> None:
        video_pool_factor(self.video_compression_ratio)
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_theta": 10000.0, "rope_type": "default"}
        if self.layer_types is None:
            self.layer_types = [
                (
                    "full_attention"
                    if (idx + 1) % 4 == 0 or idx == self.num_hidden_layers - 1
                    else "window_attention"
                )
                for idx in range(self.num_hidden_layers)
            ]

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "MuseGlimmerVisionConfig":
        return cls(**config_kwargs(cls, dict(params)))


@dataclass
class MuseGlimmerTextConfig(BaseModelConfig):
    model_type: str = "muse_glimmer_text"
    vocab_size: int = 202048
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    hidden_activation: str = "silu"
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    attention_bias: bool = False
    attention_dropout: float = 0.0
    sliding_window: int = 2048
    rope_parameters: Optional[dict[str, Any]] = None
    layer_types: Optional[list[str]] = None
    layer_rope_theta: Optional[list[Union[int, float]]] = None
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: Optional[float] = 20.0
    tie_word_embeddings: bool = False
    bos_token_id: Optional[int] = 200000
    eos_token_id: Optional[Union[int, list[int]]] = None
    pad_token_id: Optional[int] = None
    quantization: Optional[dict[str, Any]] = None
    model_path: Optional[str] = None

    def __post_init__(self) -> None:
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_theta": 500000.0, "rope_type": "default"}
        if self.layer_types is None:
            self.layer_types = [
                (
                    "full_attention"
                    if (self.num_hidden_layers - 1 - idx) % 4 == 0
                    else "sliding_attention"
                )
                for idx in range(self.num_hidden_layers)
            ]
        if self.layer_rope_theta is None:
            theta = self.rope_parameters.get("rope_theta", 500000.0)
            self.layer_rope_theta = [
                0 if layer_type == "full_attention" else theta
                for layer_type in self.layer_types
            ]
        if self.eos_token_id is None:
            self.eos_token_id = 200001

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "MuseGlimmerTextConfig":
        return cls(**config_kwargs(cls, dict(params)))


@dataclass
class MuseGlimmerModelConfig(BaseModelConfig):
    text_config: MuseGlimmerTextConfig = field(default_factory=MuseGlimmerTextConfig)
    vision_config: MuseGlimmerVisionConfig = field(default_factory=MuseGlimmerVisionConfig)
    model_type: str = "muse_glimmer"
    image_token_id: int = 200092
    video_token_id: int = 200091
    out_hidden_size: int = 6144
    projector_hidden_size: int = 4096
    projector_hidden_act: str = "gelu"
    eos_token_id: Optional[Union[int, list[int]]] = None
    vocab_size: int = 202048
    thinking_start_token: str = "to=self<|message|>"
    thinking_end_token: str = "<|eom|>"
    quantization: Optional[dict[str, Any]] = None
    model_path: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.text_config, Mapping):
            self.text_config = MuseGlimmerTextConfig.from_dict(self.text_config)
        if isinstance(self.vision_config, Mapping):
            self.vision_config = MuseGlimmerVisionConfig.from_dict(self.vision_config)
        if self.eos_token_id is None:
            self.eos_token_id = self.text_config.eos_token_id
        self.vocab_size = self.text_config.vocab_size

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "MuseGlimmerModelConfig":
        flat = dict(params)
        text_raw = flat.get("text_config")
        if isinstance(text_raw, Mapping):
            text_dict = dict(text_raw)
            if text_dict.get("eos_token_id") is None and flat.get("eos_token_id") is not None:
                text_dict["eos_token_id"] = flat["eos_token_id"]
            if text_dict.get("quantization") is None and flat.get("quantization") is not None:
                text_dict["quantization"] = flat["quantization"]
            flat["text_config"] = MuseGlimmerTextConfig.from_dict(text_dict)
        vision_raw = flat.get("vision_config")
        if isinstance(vision_raw, Mapping):
            flat["vision_config"] = MuseGlimmerVisionConfig.from_dict(vision_raw)
        return cls(**config_kwargs(cls, flat))


__all__ = [
    "MuseGlimmerModelConfig",
    "MuseGlimmerTextConfig",
    "MuseGlimmerVisionConfig",
    "video_pool_factor",
]
