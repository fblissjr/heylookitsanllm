# tests/unit/test_ple_guard.py
"""Unit tests for Qwen4-exp PLE n-gram hash constants load guard."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from heylook_llm.providers.common.ple_guard import (
    rebuild_layer_multipliers,
    rebuild_ngram_head_layout,
    verify_qwen4_ple_constants,
)


def _fake_qwen4_model(
    *,
    seed: int = 1234,
    vocab_size: int = 248077,
    ngram_size: int = 3,
    ngram_heads: int = 4,
    vocab_base: int = 1009,
    override_mults=None,
    override_sizes=None,
    override_offsets=None,
):
    mults = rebuild_layer_multipliers(vocab_size, ngram_size, 0, seed)
    sizes, offsets = rebuild_ngram_head_layout(vocab_base, ngram_heads, 0)
    emb = SimpleNamespace(
        unigram_vocab_size=vocab_size,
        ngram_size=ngram_size,
        ple_layer_index=0,
        seed=seed,
        ngram_heads=ngram_heads,
        layer_multipliers=override_mults if override_mults is not None else mults,
        ngram_heads_vocab_sizes=override_sizes if override_sizes is not None else sizes,
        ngram_heads_offsets=override_offsets if override_offsets is not None else offsets,
    )
    ple_layer = SimpleNamespace(ple=SimpleNamespace(ple_embedding=emb))
    plain_layer = SimpleNamespace(ple=None)
    return SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(ngram_vocab_size_base=vocab_base)
        ),
        language_model=SimpleNamespace(
            model=SimpleNamespace(layers=[ple_layer, plain_layer])
        ),
    )


@pytest.mark.unit
class TestQwen4PLEGuard:
    def test_matching_ple_constants_pass(self):
        model = _fake_qwen4_model()
        assert verify_qwen4_ple_constants(model) == 1

    def test_non_ple_model_returns_zero(self):
        model = SimpleNamespace(
            config=SimpleNamespace(),
            language_model=SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace()])),
        )
        assert verify_qwen4_ple_constants(model) == 0

    def test_wrong_seed_multipliers_raises_loudly(self):
        wrong_mults = rebuild_layer_multipliers(248077, 3, 0, seed=0)
        model = _fake_qwen4_model(seed=1234, override_mults=wrong_mults)
        with pytest.raises(ValueError, match="layer_multipliers"):
            verify_qwen4_ple_constants(model)

    def test_mismatched_head_sizes_or_offsets_raises_loudly(self):
        model_bad_sizes = _fake_qwen4_model(override_sizes=[1, 2, 3, 4])
        with pytest.raises(ValueError, match="ngram_heads_vocab_sizes"):
            verify_qwen4_ple_constants(model_bad_sizes)

        model_bad_offsets = _fake_qwen4_model(override_offsets=[0, 1, 2, 3])
        with pytest.raises(ValueError, match="ngram_heads_offsets"):
            verify_qwen4_ple_constants(model_bad_offsets)
