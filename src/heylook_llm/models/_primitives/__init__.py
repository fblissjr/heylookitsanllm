"""Reusable ``B=1`` MLX model primitives shared across native model families.

Every module in this package avoids direct ``mlx_vlm`` imports; any upstream
kernel, cache-class, processor, or verifier op is resolved through
``heylook_llm.providers.common.mlx_vlm_adapter``.
"""
