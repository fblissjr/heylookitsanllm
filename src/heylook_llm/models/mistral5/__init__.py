"""Native ``B=1`` Mistral 5 (NemoChonk Nano & Flash) model family package."""

from __future__ import annotations

from .config import (
    Mistral5ModelConfig,
    Mistral5TextConfig,
    expert_partitions,
    from_consolidated,
)
from .language import (
    Mistral5DecoderLayer,
    Mistral5FeedForward,
    Mistral5LanguageModel,
    Mistral5Model,
    Mistral5RMSNorm,
    PackedMXFP4Experts,
    ShortcutLatentMoE,
    WideRead,
    WideResidualConnection,
)
from .model import (
    Mistral5ModelWrapper,
    Mistral5TextModelWrapper,
    sanitize_mistral5_weights,
)
from .mtp import (
    Mistral5MTPBlock,
    Mistral5MTPConfig,
    Mistral5MTPDraftModel,
    has_bundled_mistral5_mtp,
    load_bundled_mistral5_mtp,
    sanitize_mistral5_mtp_weights,
)
from .template import MISTRAL5_CHAT_TEMPLATE

__all__ = [
    "MISTRAL5_CHAT_TEMPLATE",
    "Mistral5DecoderLayer",
    "Mistral5FeedForward",
    "Mistral5LanguageModel",
    "Mistral5MTPBlock",
    "Mistral5MTPConfig",
    "Mistral5MTPDraftModel",
    "Mistral5Model",
    "Mistral5ModelConfig",
    "Mistral5ModelWrapper",
    "Mistral5RMSNorm",
    "Mistral5TextConfig",
    "Mistral5TextModelWrapper",
    "PackedMXFP4Experts",
    "ShortcutLatentMoE",
    "WideRead",
    "WideResidualConnection",
    "expert_partitions",
    "from_consolidated",
    "has_bundled_mistral5_mtp",
    "load_bundled_mistral5_mtp",
    "sanitize_mistral5_mtp_weights",
    "sanitize_mistral5_weights",
]
