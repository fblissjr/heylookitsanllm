"""Row-invariant speculative verification linear & argmax helpers.

Thin facade over ``mlx_vlm_adapter`` so ``src/heylook_llm/models/**`` never
imports ``mlx_vlm`` directly while reusing the exact singleton/affine verifier
kernels that guarantee ``T > 1`` verify matches ``T = 1`` decode.
"""

from __future__ import annotations

from typing import Any

from heylook_llm.providers.common import mlx_vlm_adapter


def singleton_quantized_linear(*args: Any, **kwargs: Any) -> Any:
    return mlx_vlm_adapter.singleton_quantized_linear(*args, **kwargs)


def supports_optimized_affine_head(*args: Any, **kwargs: Any) -> bool:
    return mlx_vlm_adapter.supports_optimized_affine_head(*args, **kwargs)


def pad_verify_token_mask(*args: Any, **kwargs: Any) -> Any:
    return mlx_vlm_adapter.pad_verify_token_mask(*args, **kwargs)


def target_verify_linear(*args: Any, **kwargs: Any) -> Any:
    return mlx_vlm_adapter.target_verify_linear(*args, **kwargs)


def target_verify_linears(*args: Any, **kwargs: Any) -> Any:
    return mlx_vlm_adapter.target_verify_linears(*args, **kwargs)


def target_verify_embedding_as_linear(*args: Any, **kwargs: Any) -> Any:
    return mlx_vlm_adapter.target_verify_embedding_as_linear(*args, **kwargs)


def target_verify_quantized_linear(*args: Any, **kwargs: Any) -> Any:
    return mlx_vlm_adapter.target_verify_quantized_linear(*args, **kwargs)


def target_verify_quantized_argmax(*args: Any, **kwargs: Any) -> Any:
    return mlx_vlm_adapter.target_verify_quantized_argmax(*args, **kwargs)
