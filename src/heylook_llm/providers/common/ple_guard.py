# src/heylook_llm/providers/common/ple_guard.py
"""Fail-loud load guard for Qwen4-exp PLE n-gram hash constants.

Thin compatibility re-export over the canonical implementation in
``heylook_llm.models._primitives.ple``.
"""

from __future__ import annotations

from heylook_llm.models._primitives.ple import (
    _MASK64,
    _PRIME_1,
    _SPLITMIX_GAMMA,
    _SPLITMIX_M1,
    _SPLITMIX_M2,
    _find_nth_prime_after,
    _is_prime,
    _splitmix64,
    rebuild_layer_multipliers,
    rebuild_ngram_head_layout,
    verify_qwen4_ple_constants,
)

__all__ = [
    "_MASK64",
    "_PRIME_1",
    "_SPLITMIX_GAMMA",
    "_SPLITMIX_M1",
    "_SPLITMIX_M2",
    "_find_nth_prime_after",
    "_is_prime",
    "_splitmix64",
    "rebuild_layer_multipliers",
    "rebuild_ngram_head_layout",
    "verify_qwen4_ple_constants",
]
