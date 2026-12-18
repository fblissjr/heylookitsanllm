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
    from mlx_vlm import prompt_utils
    from mlx_vlm.prompt_utils import MessageFormat

    prompt_utils.MODEL_CONFIG.setdefault("mistral5", MessageFormat.LIST_WITH_IMAGE_FIRST)
    prompt_utils.MODEL_CONFIG.setdefault("mistral5_text", MessageFormat.TEXT_ONLY)
    return prompt_utils.apply_chat_template(*args, **kwargs)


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


def rollback_speculative_cache(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.cache_state import (
        rollback_speculative_cache as _rollback,
    )

    return _rollback(*args, **kwargs)


def validate_dflash_target(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.drafters.compatibility import (
        validate_dflash_target as _validate,
    )

    return _validate(*args, **kwargs)


# ---------------------------------------------------------------------------
# LoRA, processor, attention, RoPE & row-invariant verifier primitives
# (consumed by src/heylook_llm/models/** without direct mlx_vlm imports)
# ---------------------------------------------------------------------------


def apply_lora_layers(model: Any, adapter_path: str) -> Any:
    from mlx_vlm.utils import apply_lora_layers as _apply_lora

    return _apply_lora(model, adapter_path)


def load_processor_for_checkpoint(
    model_path: Any,
    *,
    model_type: Optional[str] = None,
    eos_token_ids: Any = None,
    **kwargs: Any,
) -> Any:
    """Load the HF/mlx-vlm processor and optional image processor for a checkpoint.

    Best-effort imports ``mlx_vlm.models.<model_type>`` first so architectures
    that register a custom ``AutoProcessor`` patch (e.g. ``Qwen4Processor`` with
    its ``tokenizer-compat`` template fallback) resolve without loading the
    upstream model weights.
    """
    from mlx_vlm.utils import load_image_processor, load_processor

    if model_type:
        mt = model_remapping().get(model_type.lower(), model_type.lower())
        try:
            import_model_module(mt)
        except Exception:
            pass

    image_processor = load_image_processor(model_path, **kwargs)
    processor = load_processor(model_path, True, eos_token_ids=eos_token_ids, **kwargs)
    if image_processor is not None:
        processor.image_processor = image_processor
    return processor


def attach_processor_detokenizer(
    processor: Any,
    model_path: Any,
    *,
    eos_token_ids: Any = None,
) -> Any:
    """Attach streaming ``detokenizer`` and ``StoppingCriteria`` to a native processor."""
    import json
    from pathlib import Path
    from mlx_vlm.tokenizer_utils import (
        BPEStreamingDetokenizer,
        NaiveStreamingDetokenizer,
        SPMStreamingDetokenizer,
        _is_bpe_decoder,
        _is_spm_decoder,
        _is_spm_decoder_no_space,
        load_tokenizer,
    )
    from mlx_vlm.utils import StoppingCriteria

    path = Path(model_path)
    tokenizer_obj = (
        processor.tokenizer if hasattr(processor, "tokenizer") else processor
    )
    detokenizer_class: Any = None
    if (path / "tokenizer.json").is_file():
        detokenizer_class = load_tokenizer(path, return_tokenizer=False)
    else:
        backend = getattr(tokenizer_obj, "backend_tokenizer", None)
        if backend is not None and callable(getattr(backend, "to_str", None)):
            try:
                decoder = json.loads(backend.to_str()).get("decoder")
                if _is_bpe_decoder(decoder):
                    detokenizer_class = BPEStreamingDetokenizer
                elif _is_spm_decoder(decoder):
                    detokenizer_class = SPMStreamingDetokenizer
                elif _is_spm_decoder_no_space(decoder):
                    from functools import partial

                    detokenizer_class = partial(
                        SPMStreamingDetokenizer, trim_space=False
                    )
            except Exception:
                detokenizer_class = None
    if detokenizer_class is None:
        detokenizer_class = NaiveStreamingDetokenizer

    try:
        processor.detokenizer = detokenizer_class(tokenizer_obj)
    except AttributeError:
        return processor

    criteria = StoppingCriteria(
        eos_token_ids,
        tokenizer_obj,
        additional_eos_token_ids=getattr(processor, "additional_eos_token_ids", ()),
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.stopping_criteria = criteria
    else:
        processor.stopping_criteria = criteria
    return processor


def scaled_dot_product_attention(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.base import scaled_dot_product_attention as _sdpa

    return _sdpa(*args, **kwargs)


def ensure_fused_sdpa(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.base import ensure_fused_sdpa as _ensure

    return _ensure(*args, **kwargs)


def kv_sequence_length(*args: Any, **kwargs: Any) -> int:
    from mlx_vlm.models.base import kv_sequence_length as _kv_len

    return _kv_len(*args, **kwargs)


def cache_position_offset(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.base import cache_position_offset as _offset

    return _offset(*args, **kwargs)


def slice_kv_sequence(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.base import slice_kv_sequence as _slice_kv

    return _slice_kv(*args, **kwargs)


def project_logits(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.base import project_logits as _project

    return _project(*args, **kwargs)


def mrope_rotary_embedding_class() -> type:
    from mlx_vlm.models.rope_utils import MRoPERotaryEmbedding

    return MRoPERotaryEmbedding


def mrope_apply_kernel_fn() -> Any:
    from mlx_vlm.models.rope_utils import _mrope_apply_kernel

    return _mrope_apply_kernel


def apply_multimodal_rotary_pos_emb(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.rope_utils import apply_multimodal_rotary_pos_emb as _apply

    return _apply(*args, **kwargs)


def initialize_rope(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.rope_utils import initialize_rope as _init_rope

    return _init_rope(*args, **kwargs)


def singleton_quantized_linear(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.quantized_verifier import singleton_quantized_linear as _fn

    return _fn(*args, **kwargs)


def supports_optimized_affine_head(*args: Any, **kwargs: Any) -> bool:
    from mlx_vlm.models.quantized_verifier import supports_optimized_affine_head as _fn

    return bool(_fn(*args, **kwargs))


def pad_verify_token_mask(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.models.quantized_verifier import pad_token_mask as _fn

    return _fn(*args, **kwargs)


def target_verify_linear(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.ops.linear import _target_verify_linear as _fn

    return _fn(*args, **kwargs)


def target_verify_linears(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.ops.linear import _target_verify_linears as _fn

    return _fn(*args, **kwargs)


def target_verify_embedding_as_linear(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.ops.linear import (
        _target_verify_embedding_as_linear as _fn,
    )

    return _fn(*args, **kwargs)


def target_verify_quantized_linear(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.ops.linear import _target_verify_quantized_linear as _fn

    return _fn(*args, **kwargs)


def target_verify_quantized_argmax(*args: Any, **kwargs: Any) -> Any:
    from mlx_vlm.speculative.ops.linear import _target_verify_quantized_argmax as _fn

    return _fn(*args, **kwargs)
