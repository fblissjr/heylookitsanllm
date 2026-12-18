"""Configuration dataclasses and raw ``params.json`` adapter for native Mistral 5.

Zero ``mlx_vlm`` or ``providers/`` imports. Accepts both official consolidated
Mistral ``params.json`` snapshots (Nano 95B-A7B and Flash 422B-A24B) and
pre-normalized HF/MLX ``config.json`` layouts.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from heylook_llm.modality_detect import (
    is_mistral5_params,
    normalize_mistral5_params,
)

from .._primitives.protocol import BaseModelConfig, config_kwargs
from .._primitives.vision_pixtral import PixtralVisionConfig


def expert_partitions(moe: Mapping[str, Any]) -> int:
    """Number of independent BF16 intermediate partitions per routed FFN.

    Flash (``expert_hidden_dim == 7168``) sums four BF16 partial projections
    across the intermediate dimension; Nano (``4096``) uses a single projection.
    """
    return 4 if int(moe["expert_hidden_dim"]) == 7168 else 1


@dataclass
class Mistral5TextConfig(BaseModelConfig):
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    head_dim: int
    hybrid_layer_pattern: str
    gdp: dict[str, Any]
    dsa: dict[str, Any]
    moe: dict[str, Any]
    num_residuals: int
    max_forget: float
    rms_norm_eps: float = 1e-5
    squared_relu_tanh_clamp_scale: float = 16.0
    max_position_embeddings: int = 1048576
    model_type: str = "mistral5"
    num_key_value_heads: int = 1
    mtp: Optional[dict[str, Any]] = None
    eos_token_id: int = 2
    tie_word_embeddings: bool = False
    model_path: Optional[str] = None

    def __post_init__(self) -> None:
        if (
            int(self.num_key_value_heads) != 1
            or int(self.gdp["n_v_heads"]) != int(self.gdp["n_qk_heads"])
        ):
            raise ValueError("Mistral 5 requires MQA and matching GDP head counts")
        if self.moe.get("router_bias_space") not in ("logit", "score"):
            raise ValueError(
                f"Unknown Mistral 5 router bias space: {self.moe.get('router_bias_space')!r}"
            )

    @property
    def blocks(self) -> Iterator[tuple[int, str, Optional[str]]]:
        """Yield ``(raw_slot_idx, mixer_kind, ffn_kind_or_none)`` per logical layer.

        Mistral checkpoints number individual mixer and FFN sublayer slots.
        Each mixer (``'M'`` GDP or ``'*'`` sparse attention) owns one cache
        entry even when the next slot is another mixer.
        """
        pattern = self.hybrid_layer_pattern
        i = 0
        while i < len(pattern):
            if pattern[i] not in "M*":
                raise ValueError(f"Expected a mixer at position {i} in {pattern!r}")
            has_ffn = i + 1 < len(pattern) and pattern[i + 1] in "-E"
            yield i, pattern[i], pattern[i + 1] if has_ffn else None
            i += 1 + int(has_ffn)

    @property
    def num_hidden_layers(self) -> int:
        return sum(1 for _ in self.blocks)

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Mistral5TextConfig":
        data = dict(params)
        if is_mistral5_params(data):
            data = from_consolidated(data)["text_config"]
        elif isinstance(data.get("text_config"), Mapping) and "hidden_size" not in data:
            nested = dict(data["text_config"])
            for key in ("eos_token_id", "tie_word_embeddings", "model_path"):
                if nested.get(key) is None and data.get(key) is not None:
                    nested[key] = data[key]
            data = nested
        return cls(**config_kwargs(cls, data))


@dataclass
class Mistral5ModelConfig(BaseModelConfig):
    text_config: Mistral5TextConfig
    vision_config: Optional[PixtralVisionConfig] = None
    model_type: str = "mistral5"
    image_token_id: int = 10
    spatial_merge_size: int = 2
    eos_token_id: int = 2
    model_path: Optional[str] = None

    @property
    def image_token_index(self) -> int:
        return self.image_token_id

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Mistral5ModelConfig":
        data = dict(params)
        if is_mistral5_params(data):
            data = from_consolidated(data)
        config = cls(**config_kwargs(cls, data))
        if isinstance(config.text_config, Mapping):
            config.text_config = Mistral5TextConfig.from_dict(config.text_config)
        if isinstance(config.vision_config, Mapping):
            config.vision_config = (
                PixtralVisionConfig.from_dict(config.vision_config)
                if config.vision_config
                else None
            )
        return config


def from_consolidated(params: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt native Mistral 5 ``params.json`` without mutating the snapshot."""
    if int(params["n_layers"]) != len(params["hybrid_layer_pattern"]):
        raise ValueError("Mistral 5 layer count does not match hybrid_layer_pattern")
    normalized = normalize_mistral5_params(dict(params))
    # Validate text fields immediately through Mistral5TextConfig.
    text = Mistral5TextConfig.from_dict(normalized["text_config"])
    normalized["text_config"] = text.to_dict()
    return normalized


__all__ = [
    "Mistral5ModelConfig",
    "Mistral5TextConfig",
    "expert_partitions",
    "from_consolidated",
]
