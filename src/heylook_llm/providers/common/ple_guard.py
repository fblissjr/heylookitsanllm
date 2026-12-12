# src/heylook_llm/providers/common/ple_guard.py
"""Fail-loud load guard for Qwen4-exp PLE n-gram hash constants.

Adapted from ``mlx_lm/models/qwen4_exp/checkpoint.py`` (``_check_ngram_constant``).

In Qwen3.8-Flash-Next / ``qwen4_exp`` checkpoints, the n-gram hash seed (default 1234)
determines ``layer_multipliers``, ``ngram_heads_vocab_sizes``, and
``ngram_heads_offsets``. If a repack or config edit ships mismatched hash constants
relative to the model config, ``mlx-vlm`` silently overwrites the runtime buffers at
load and reads the wrong PLE embedding rows without raising.

Calling ``verify_qwen4_ple_constants(model)`` right after load checks every
``ple_embedding`` module on the loaded language model against the config-derived
constants and raises ``ValueError`` on any mismatch.
"""
from __future__ import annotations

import math
from typing import Any

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def rebuild_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> list[int]:
    """Deterministically rebuild Qwen4-exp PLE ``layer_multipliers`` from config."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(int(unigram_vocab_size), 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = int(seed) + _PRIME_1 * int(ple_layer_index)
    out: list[int] = []
    for index in range(int(ngram_size)):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        out.append(2 * (_splitmix64(value) % half_bound) + 1)
    return out


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = int(start)
    for _ in range(int(count)):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def rebuild_ngram_head_layout(
    ngram_vocab_size_base: int, ngram_heads: int, ple_layer_index: int
) -> tuple[list[int], list[int]]:
    """Rebuild ``(ngram_heads_vocab_sizes, ngram_heads_offsets)`` from config."""
    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    for head_idx in range(int(ngram_heads)):
        global_head_idx = int(ple_layer_index) * int(ngram_heads) + head_idx
        size = _find_nth_prime_after(int(ngram_vocab_size_base) - 1, global_head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    return sizes, offsets


def _as_int_list(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        raw = value.tolist()
    else:
        raw = list(value)
    return [int(x) for x in raw]


def _resolve_inner_layers(model: Any) -> list[Any]:
    lm = getattr(model, "language_model", None) or model
    inner = getattr(lm, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return list(inner.layers)
    if hasattr(lm, "layers"):
        return list(lm.layers)
    return []


def _resolve_text_config(model: Any) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is None:
        lm = getattr(model, "language_model", None)
        cfg = getattr(lm, "args", None) or getattr(lm, "config", None)
    return getattr(cfg, "text_config", cfg)


def verify_qwen4_ple_constants(model: Any) -> int:
    """Verify loaded PLE n-gram hash constants match config-derived values.

    Returns the number of verified PLE layers (0 for non-PLE models).
    Raises ``ValueError`` if any loaded constant diverges from the config rebuild.
    """
    layers = _resolve_inner_layers(model)
    if not layers:
        return 0
    text_cfg = _resolve_text_config(model)
    vocab_base = getattr(text_cfg, "ngram_vocab_size_base", None)

    verified = 0
    for idx, layer in enumerate(layers):
        ple = getattr(layer, "ple", None)
        emb = getattr(ple, "ple_embedding", None) if ple is not None else None
        if emb is None:
            continue
        if not all(
            hasattr(emb, attr)
            for attr in (
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
                "unigram_vocab_size",
                "ngram_size",
                "ple_layer_index",
                "seed",
                "ngram_heads",
            )
        ):
            continue

        expected_mults = rebuild_layer_multipliers(
            emb.unigram_vocab_size,
            emb.ngram_size,
            emb.ple_layer_index,
            emb.seed,
        )
        loaded_mults = _as_int_list(emb.layer_multipliers)
        if loaded_mults != expected_mults:
            raise ValueError(
                f"layers.{idx}.ple.ple_embedding.layer_multipliers: "
                f"config-rebuilt hash constants ({expected_mults}) do not match "
                f"loaded checkpoint ({loaded_mults}); check `seed` ({emb.seed}) "
                f"and PLE hash parameters"
            )

        if vocab_base is not None:
            expected_sizes, expected_offsets = rebuild_ngram_head_layout(
                vocab_base, emb.ngram_heads, emb.ple_layer_index
            )
            loaded_sizes = _as_int_list(emb.ngram_heads_vocab_sizes)
            if loaded_sizes != expected_sizes:
                raise ValueError(
                    f"layers.{idx}.ple.ple_embedding.ngram_heads_vocab_sizes: "
                    f"config-rebuilt values ({expected_sizes}) do not match "
                    f"loaded checkpoint ({loaded_sizes}); check `ngram_vocab_size_base`"
                )
            loaded_offsets = _as_int_list(emb.ngram_heads_offsets)
            if loaded_offsets != expected_offsets:
                raise ValueError(
                    f"layers.{idx}.ple.ple_embedding.ngram_heads_offsets: "
                    f"config-rebuilt values ({expected_offsets}) do not match "
                    f"loaded checkpoint ({loaded_offsets}); check `ngram_vocab_size_base`"
                )

        verified += 1
    return verified
