"""Single canonical adapter boundary for generic ``mlx_vlm`` imports.

All generic Heylook runtime modules route model/drafter loading, cache-class
resolution, diffusion denoising, tool-parser loading, and upstream speculative
cache transactions through this module so ``mlx_vlm`` upgrades and future
model-family ownership stay isolated to one place.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Model & processor loading / registry
# ---------------------------------------------------------------------------


def load_model_and_processor(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.utils import load

    return load(*args, **kwargs)


def get_model_path(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.utils import get_model_path as _get_model_path

    return _get_model_path(*args, **kwargs)


def load_weights_only(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.utils import load_model

    return load_model(*args, **kwargs)


def prepare_inputs(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.utils import prepare_inputs as _prepare_inputs

    return _prepare_inputs(*args, **kwargs)


def apply_chat_template(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.prompt_utils import apply_chat_template as _apply_chat_template

    return _apply_chat_template(*args, **kwargs)


def model_remapping() -> dict[str, str]:
    from mlx_vlm.utils import MODEL_REMAPPING  # type: ignore[import-not-found]

    return MODEL_REMAPPING


def import_model_module(model_type: str) -> Any:
    return importlib.import_module(f"mlx_vlm.models.{model_type}")


def embedding_gemma2_processor_class() -> type:
    from mlx_vlm.models.embedding_gemma2.processing_embedding_gemma2 import (
        EmbeddingGemma2Processor,
    )

    return EmbeddingGemma2Processor


def language_model_output_class() -> type:
    from mlx_vlm.models.base import LanguageModelOutput

    return LanguageModelOutput


# ---------------------------------------------------------------------------
# Drafter loading & registry
# ---------------------------------------------------------------------------


def load_drafter(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.drafters import load_drafter as _load_drafter

    return _load_drafter(*args, **kwargs)


def validate_drafter_compatibility(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.drafters import (
        validate_drafter_compatibility as _validate,
    )

    return _validate(*args, **kwargs)


def drafter_kind_by_model_type() -> dict[str, str]:
    from mlx_vlm.speculative.drafters import DRAFTER_KIND_BY_MODEL_TYPE

    return DRAFTER_KIND_BY_MODEL_TYPE


def get_mtp_splitter(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.drafters.mtp_split import (
        get_mtp_splitter as _get_mtp_splitter,
    )

    return _get_mtp_splitter(*args, **kwargs)


# ---------------------------------------------------------------------------
# Cache classes & mask builders (preserve upstream class identities)
# ---------------------------------------------------------------------------


def cache_classes() -> tuple[type, type, type, type, type]:
    from mlx_vlm.models.cache import (
        ArraysCache,
        BufferedRotatingKVCache,
        CacheList,
        KVCache,
        RotatingKVCache,
    )

    return KVCache, RotatingKVCache, BufferedRotatingKVCache, ArraysCache, CacheList


def kv_cache_class() -> type:
    from mlx_vlm.models.cache import KVCache

    return KVCache


def attention_sink_kv_cache_class() -> Optional[type]:
    try:
        from mlx_vlm.models.cache import AttentionSinkKVCache

        return AttentionSinkKVCache
    except Exception:
        return None


def qsa_kv_cache_class() -> Optional[type]:
    try:
        from mlx_vlm.models.qwen4_exp.language import QSAKVCache

        return QSAKVCache
    except Exception:
        return None


def create_attention_mask(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.cache import create_attention_mask as _fn

    return _fn(*args, **kwargs)


def create_causal_mask(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.cache import create_causal_mask as _fn

    return _fn(*args, **kwargs)


def clone_prompt_cache(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.apc import _clone_prompt_cache_for_apc

    return _clone_prompt_cache_for_apc(*args, **kwargs)


# ---------------------------------------------------------------------------
# Diffusion denoising (keeps upstream diffusion stream intact)
# ---------------------------------------------------------------------------


def is_diffusion_model(model: Any) -> bool:
    from mlx_vlm.generate.diffusion import is_diffusion_model as _is_diff

    return bool(_is_diff(model))


def stream_diffusion_generate(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.generate.diffusion import stream_diffusion_generate as _stream_diff

    return _stream_diff(*args, **kwargs)


def diffusion_generation_stream() -> Any:
    from mlx_vlm.generate.common import generation_stream

    return generation_stream


def diffusion_wired_limit(model: Any, streams: Any = None) -> Any:
    from mlx_vlm.generate import wired_limit

    return wired_limit(model, streams)


# ---------------------------------------------------------------------------
# Tool parsers
# ---------------------------------------------------------------------------


def load_tool_module(parser_name: str) -> Any:
    from mlx_vlm.tools.registry import load_tool_module as _load_tool_module

    return _load_tool_module(parser_name)


def process_tool_calls(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.tools.extractor import process_tool_calls as _process_tool_calls

    return _process_tool_calls(*args, **kwargs)


# ---------------------------------------------------------------------------
# Speculative runtime primitives (upstream cache transactions & helpers)
# ---------------------------------------------------------------------------


def start_speculative_cache(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.cache_state import (
        start_speculative_cache as _start_speculative_cache,
    )

    return _start_speculative_cache(*args, **kwargs)


def verify_forward(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.common import verify_forward as _verify_forward

    return _verify_forward(*args, **kwargs)


def speculative_hidden_state(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative import utils as spec_utils

    return spec_utils.speculative_hidden_state(*args, **kwargs)


def speculative_prefill_kwargs(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative import utils as spec_utils

    return spec_utils.speculative_prefill_kwargs(*args, **kwargs)


def dflash_block_total(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.common import _dflash_block_total

    return _dflash_block_total(*args, **kwargs)


def dflash_verify(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.dflash import _dflash_verify

    return _dflash_verify(*args, **kwargs)


def mtp_module() -> Any:
    from mlx_vlm.speculative import mtp

    return mtp
