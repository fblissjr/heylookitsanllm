"""Native pure-MLX ``B=1`` Qwen 3.5 / Qwen 3.8 models and MTP drafter."""

from .config import (
    QWEN_CHAT_EOS_TOKEN_ID,
    Qwen3_5ModelConfig,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
    resolve_qwen_eos_token_id,
    sanitize_quantization_config,
    sanitize_qwen3_5_key,
)
from .language import (
    Qwen3_5Attention,
    Qwen3_5DecoderLayer,
    Qwen3_5GatedDeltaNet,
    Qwen3_5LanguageModel,
    Qwen3_5MLP,
    Qwen3_5Model,
    Qwen3_5SparseMoeBlock,
)
from .model import (
    NORM_WEIGHT_SUFFIXES,
    Qwen3_5ModelWrapper,
    Qwen3_5TextModelWrapper,
    should_offset_norm_weight,
    should_shift_norm_weights,
)
from .mtp import (
    Qwen3_5MTPConfig,
    Qwen3_5MTPDraftModel,
    has_bundled_qwen3_5_mtp,
    load_bundled_qwen3_5_mtp,
)

__all__ = [
    "NORM_WEIGHT_SUFFIXES",
    "QWEN_CHAT_EOS_TOKEN_ID",
    "Qwen3_5Attention",
    "Qwen3_5DecoderLayer",
    "Qwen3_5GatedDeltaNet",
    "Qwen3_5LanguageModel",
    "Qwen3_5MLP",
    "Qwen3_5MTPConfig",
    "Qwen3_5MTPDraftModel",
    "Qwen3_5Model",
    "Qwen3_5ModelConfig",
    "Qwen3_5ModelWrapper",
    "Qwen3_5SparseMoeBlock",
    "Qwen3_5TextConfig",
    "Qwen3_5TextModelWrapper",
    "Qwen3_5VisionConfig",
    "has_bundled_qwen3_5_mtp",
    "load_bundled_qwen3_5_mtp",
    "resolve_qwen_eos_token_id",
    "sanitize_quantization_config",
    "sanitize_qwen3_5_key",
    "should_offset_norm_weight",
    "should_shift_norm_weights",
]
