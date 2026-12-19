"""Native ``B=1`` Mistral 5 (NemoChonk Nano & Flash) model family package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .template import MISTRAL5_CHAT_TEMPLATE

if TYPE_CHECKING:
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

_LAZY_EXPORTS: dict[str, str] = {
    "Mistral5ModelConfig": ".config",
    "Mistral5TextConfig": ".config",
    "expert_partitions": ".config",
    "from_consolidated": ".config",
    "Mistral5DecoderLayer": ".language",
    "Mistral5FeedForward": ".language",
    "Mistral5LanguageModel": ".language",
    "Mistral5Model": ".language",
    "Mistral5RMSNorm": ".language",
    "PackedMXFP4Experts": ".language",
    "ShortcutLatentMoE": ".language",
    "WideRead": ".language",
    "WideResidualConnection": ".language",
    "Mistral5ModelWrapper": ".model",
    "Mistral5TextModelWrapper": ".model",
    "sanitize_mistral5_weights": ".model",
    "Mistral5MTPBlock": ".mtp",
    "Mistral5MTPConfig": ".mtp",
    "Mistral5MTPDraftModel": ".mtp",
    "has_bundled_mistral5_mtp": ".mtp",
    "load_bundled_mistral5_mtp": ".mtp",
    "sanitize_mistral5_mtp_weights": ".mtp",
}


def __getattr__(name: str) -> Any:
    mod_rel = _LAZY_EXPORTS.get(name)
    if mod_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(mod_rel, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value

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
