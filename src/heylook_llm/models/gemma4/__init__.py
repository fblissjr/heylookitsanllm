"""Native ``B=1`` Gemma 4 family (VLM, text-only, Assistant MTP, and DSpark)."""

from __future__ import annotations

from .assistant import (
    Gemma4AssistantConfig,
    Gemma4AssistantDraftModel,
    MaskedEmbedder,
    make_drafter_masks,
)
from .audio import AudioEncoder
from .config import (
    Gemma4AudioConfig,
    Gemma4ModelConfig,
    Gemma4TextConfig,
    Gemma4VisionConfig,
    apply_per_layer_config,
)
from .dspark import (
    Gemma4DSparkAttention,
    Gemma4DSparkConfig,
    Gemma4DSparkDecoderLayer,
    Gemma4DSparkDraftModel,
)
from .language import (
    Gemma4Attention,
    Gemma4DecoderLayer,
    Gemma4Experts,
    Gemma4LanguageModel,
    Gemma4MLP,
    Gemma4Router,
    Gemma4TextModel,
    RMSNormNoScale,
    RMSNormZeroShift,
    geglu,
    logit_softcap,
)
from .model import (
    Gemma4ModelWrapper,
    Gemma4MultimodalEmbedder,
    Gemma4TextModelWrapper,
)
from .vision import (
    ClippableLinear,
    Gemma4VisionModel,
    VisionAttention,
    VisionMLP,
    VisionPatchEmbedder,
    VisionPooler,
    apply_multidimensional_rope,
    precompute_multidimensional_rope,
)

__all__ = [
    "AudioEncoder",
    "ClippableLinear",
    "Gemma4AssistantConfig",
    "Gemma4AssistantDraftModel",
    "Gemma4Attention",
    "Gemma4AudioConfig",
    "Gemma4DSparkAttention",
    "Gemma4DSparkConfig",
    "Gemma4DSparkDecoderLayer",
    "Gemma4DSparkDraftModel",
    "Gemma4DecoderLayer",
    "Gemma4Experts",
    "Gemma4LanguageModel",
    "Gemma4MLP",
    "Gemma4ModelConfig",
    "Gemma4ModelWrapper",
    "Gemma4MultimodalEmbedder",
    "Gemma4Router",
    "Gemma4TextConfig",
    "Gemma4TextModel",
    "Gemma4TextModelWrapper",
    "Gemma4VisionConfig",
    "Gemma4VisionModel",
    "MaskedEmbedder",
    "RMSNormNoScale",
    "RMSNormZeroShift",
    "VisionAttention",
    "VisionMLP",
    "VisionPatchEmbedder",
    "VisionPooler",
    "apply_multidimensional_rope",
    "apply_per_layer_config",
    "geglu",
    "logit_softcap",
    "make_drafter_masks",
    "precompute_multidimensional_rope",
]
