# tests/unit/test_samplers.py
"""Tests for pure-MLX sampler utilities.

Covers the presence penalty processor.
"""

import mlx.core as mx
import pytest

from heylook_llm.providers.common.samplers import make_presence_penalty_processor


class TestPresencePenaltyProcessor:
    """make_presence_penalty_processor correctness."""

    @pytest.mark.parametrize(
        "penalty, tokens, vocab, base",
        [
            (0.0, [1, 2, 3], 100, 1.0),
            (1.5, [], 100, 1.0),
            (1.0, [5, 10, 15], 20, 0.0),
            # presence penalty = fixed per token, regardless of count
            # (token 5 lowered by 2.0, not 10.0)
            (2.0, [5, 5, 5, 5, 5], 20, 0.0),
            (0.5, [3], 10, 0.0),
        ],
        ids=["zero-penalty-is-noop", "empty-tokens-is-noop", "applied-to-seen-tokens",
             "duplicates-penalized-once", "value-scales"],
    )
    def test_each_seen_id_is_lowered_by_exactly_the_penalty(self, penalty, tokens, vocab, base):
        """1-D logits: every distinct seen id drops by the penalty, every other
        id is untouched; zero penalty or no tokens is the identity."""
        proc = make_presence_penalty_processor(penalty)
        result = proc(mx.array(tokens, dtype=mx.int32), mx.full(vocab, base)).tolist()
        seen = set(tokens)
        for i, value in enumerate(result):
            assert value == pytest.approx(base - penalty if i in seen else base), i

    def test_mlx_lm_logits_shape_is_penalized_on_the_vocab_axis(self):
        """mlx-lm hands processors ``logits[:, -1, :]`` -- shape (1, vocab).
        The scatter used to run along axis 0 (size 1), so every token id past
        0 was an out-of-bounds GPU write: memory corruption, then a Metal
        fault mid-generation, then a poisoned process (gemma-4-26B, 2026-09-04).
        The 1-D tests above never saw it. Pin the real shape."""
        proc = make_presence_penalty_processor(1.0)
        tokens = mx.array([5, 10])
        logits = mx.zeros((1, 20))
        result = proc(tokens, logits)
        assert result.shape == (1, 20)
        row = result.tolist()[0]
        assert row[5] == pytest.approx(-1.0) and row[10] == pytest.approx(-1.0)
        assert row[0] == pytest.approx(0.0) and row[19] == pytest.approx(0.0)
        # and the dtype the model produces survives the penalty
        half = proc(tokens, mx.zeros((1, 20), dtype=mx.float16))
        assert half.dtype == mx.float16


def test_knobs_off_build_no_processors():
    """Every OFF knob builds nothing: any logits processor makes the engine
    read the previous tokens back before each forward (a GPU sync that costs
    decode rate), so an identity processor is pure cost. The floor's values
    are the ones every request without an opinion carries."""
    from heylook_llm.providers.common.samplers import build
    from heylook_llm.samplers import GLOBAL_SAMPLER_FLOOR

    _, processors = build(dict(GLOBAL_SAMPLER_FLOOR))
    assert processors == []
    _, processors = build({**GLOBAL_SAMPLER_FLOOR, "repetition_penalty": 1.1})
    assert len(processors) == 1


class TestTemperatureBeforeTruncation:
    """Temperature scales logits before top_p / min_p / top_k truncation."""

    def test_high_temperature_opens_top_p_nucleus_on_peaked_logits(self):
        """At T=1.0 token 0 holds >0.95 mass, so truncating before temperature
        would collapse T=2.0 to argmax. Scaling first keeps the tail alive."""
        from heylook_llm.providers.common.samplers import build

        logits = mx.array([[4.5, 0.5, 0.0, -0.5]], dtype=mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        s_t1, _ = build({"temperature": 1.0, "top_p": 0.95, "min_p": 0.0, "top_k": 0})
        p_t1, _ = s_t1._heylook_spec_probs(lp, already_logprobs=True)
        assert p_t1[0, 0].item() == pytest.approx(1.0)
        assert p_t1[0, 1].item() == pytest.approx(0.0)

        s_t2, _ = build({"temperature": 2.0, "top_p": 0.95, "min_p": 0.0, "top_k": 0, "seed": 7})
        p_t2, _ = s_t2._heylook_spec_probs(lp, already_logprobs=True)
        probs = p_t2[0].tolist()
        assert sum(probs) == pytest.approx(1.0, abs=1e-5)
        assert probs[0] < 0.80
        assert probs[1] > 0.05

        draws = [int(s_t2(lp).item()) for _ in range(80)]
        assert any(tok != 0 for tok in draws)

    def test_low_temperature_sharpens_before_top_p_truncation(self):
        """Low temperature shrinks the nucleus rather than keeping T=1.0 tail tokens."""
        from heylook_llm.providers.common.samplers import build

        logits = mx.array([[2.0, 1.5, 1.0, 0.0]], dtype=mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        s_low, _ = build({"temperature": 0.3, "top_p": 0.95, "min_p": 0.0, "top_k": 0})
        p_low, _ = s_low._heylook_spec_probs(lp, already_logprobs=True)
        probs = p_low[0].tolist()
        assert probs[0] > 0.75
        assert probs[1] > 0.10
        assert probs[3] == pytest.approx(0.0)

    def test_temperature_scales_before_min_p(self):
        """Raising temperature rescues tokens that fall below min_p at T=1.0."""
        from heylook_llm.providers.common.samplers import build

        logits = mx.array([[4.0, 0.0, -1.0]], dtype=mx.float32)

        s_t1, _ = build({"temperature": 1.0, "top_p": 1.0, "min_p": 0.05, "top_k": 0})
        p_t1, _ = s_t1._heylook_spec_probs(logits, already_logprobs=False)
        assert p_t1[0, 1].item() == pytest.approx(0.0)

        s_t2, _ = build({"temperature": 2.0, "top_p": 1.0, "min_p": 0.05, "top_k": 0})
        p_t2, _ = s_t2._heylook_spec_probs(logits, already_logprobs=False)
        assert p_t2[0, 1].item() > 0.05

    @pytest.mark.parametrize("top_p", [0.95, 1.0], ids=["with-top-p", "untruncated"])
    def test_raw_logits_and_logprobs_are_shift_invariant_for_coupled_drafting(self, top_p):
        """DSpark passes raw logits while target verification passes logprobs;
        both must yield identical probabilities and identical seeded draws, even
        when raw logits exceed float32 exp() overflow."""
        from heylook_llm.providers.common.samplers import build

        raw = mx.array([[122.0, 121.0, 120.0, 118.5]], dtype=mx.float32)
        lp = raw - mx.logsumexp(raw, axis=-1, keepdims=True)

        sampler, _ = build({"temperature": 1.5, "top_p": top_p, "min_p": 0.0, "top_k": 0})
        p_raw, _ = sampler._heylook_spec_probs(raw, already_logprobs=False)
        p_lp, _ = sampler._heylook_spec_probs(lp, already_logprobs=True)
        assert p_raw[0].tolist() == pytest.approx(p_lp[0].tolist(), abs=1e-5)

        mx.random.seed(42)
        draws_raw = [int(sampler(raw).item()) for _ in range(32)]
        mx.random.seed(42)
        draws_lp = [int(sampler(lp).item()) for _ in range(32)]
        assert draws_raw == draws_lp

    def test_greedy_and_open_sampling_edges(self):
        """Greedy keeps _heylook_greedy without _heylook_spec_probs; top_k >= vocab
        is a no-op; open sampling (top_p=1, min_p=0, top_k=0) keeps all tokens."""
        from heylook_llm.providers.common.samplers import build

        logits = mx.array([[1.0, 3.0, 2.0, 0.5]], dtype=mx.float32)
        greedy, _ = build({"temperature": 0.0, "top_p": 0.95, "min_p": 0.1, "top_k": 1})
        assert greedy._heylook_greedy is True
        assert not hasattr(greedy, "_heylook_spec_probs")
        assert int(greedy(logits).item()) == 1

        open_s, _ = build({"temperature": 1.0, "top_p": 1.0, "min_p": 0.0, "top_k": 50})
        p_open, _ = open_s._heylook_spec_probs(logits, already_logprobs=False)
        assert all(v > 0.0 for v in p_open[0].tolist())
