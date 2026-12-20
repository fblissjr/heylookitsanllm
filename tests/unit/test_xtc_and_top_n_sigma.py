"""Unit tests for SS_XTC, Top-NSigma, per-row Metal top-k, RNG splits, 2D penalties, and GGUF mapping."""

from __future__ import annotations

import math

import pytest

mx = pytest.importorskip("mlx.core")


@pytest.mark.unit
class TestTopNSigma:
    def test_shift_and_positive_scale_invariance(self):
        from heylook_llm.providers.common.fast_sampling import apply_top_n_sigma

        base = mx.array([[4.0, 3.0, 2.0, 0.0, -5.0, -6.0]], dtype=mx.float32)
        shifted = base + 100.0
        scaled = base * 3.5 - 12.0

        m_base = mx.isfinite(apply_top_n_sigma(base, 1.0)).tolist()[0]
        m_shift = mx.isfinite(apply_top_n_sigma(shifted, 1.0)).tolist()[0]
        m_scale = mx.isfinite(apply_top_n_sigma(scaled, 1.0)).tolist()[0]
        assert m_base == m_shift == m_scale
        assert any(not keep for keep in m_base)
        assert m_base[0] is True

    def test_disabled_when_nonpositive_or_fewer_than_two_finite(self):
        from heylook_llm.providers.common.fast_sampling import apply_top_n_sigma

        logits = mx.array([[1.0, 2.0, 3.0], [5.0, -mx.inf, -mx.inf]], dtype=mx.float32)
        assert mx.array_equal(apply_top_n_sigma(logits, 0.0), logits)
        assert mx.array_equal(apply_top_n_sigma(logits, -1.0), logits)

        out = apply_top_n_sigma(logits, 0.5)
        assert mx.isfinite(out[1, 0]).item() is True
        assert mx.isinf(out[1, 1]).item() is True


@pytest.mark.unit
class TestSSXTC:
    def test_exact_closed_form_and_retains_least_likely_qualifying(self):
        from heylook_llm.providers.common.fast_sampling import apply_ss_xtc_logprobs

        probs = [0.50, 0.30, 0.15, 0.05]
        lp = mx.array([[math.log(p) for p in probs]], dtype=mx.float32)
        p_xtc = 0.6
        t_xtc = 0.10
        # Qualifying (>= 0.10): idx 0, 1, 2. Least likely retained: idx 2 (0.15).
        # Excluded: idx 0 (0.50) and idx 1 (0.30) -> m = 0.80.
        m = 0.80
        scale = ((1.0 - p_xtc) * (1.0 - m)) / (1.0 - m * (1.0 - p_xtc))
        want = [probs[0] * scale, probs[1] * scale, probs[2], probs[3]]
        z = sum(want)
        want = [w / z for w in want]

        out_lp = apply_ss_xtc_logprobs(lp, None, xtc_prob=p_xtc, xtc_threshold=t_xtc)
        got = mx.exp(out_lp).tolist()[0]
        assert got == pytest.approx(want, rel=1e-5, abs=1e-6)
        assert sum(got) == pytest.approx(1.0, abs=1e-5)

    def test_p_one_zero_and_all_neg_inf_produce_no_nan(self):
        from heylook_llm.providers.common.fast_sampling import apply_ss_xtc_logprobs

        lp = mx.array([[math.log(0.55), math.log(0.30), math.log(0.15)]], dtype=mx.float32)
        out = apply_ss_xtc_logprobs(lp, None, xtc_prob=1.0, xtc_threshold=0.1)
        probs = mx.exp(out).tolist()[0]
        assert all(math.isfinite(x) for x in probs)
        assert probs[0] == pytest.approx(0.0, abs=1e-6)
        assert probs[1] == pytest.approx(0.0, abs=1e-6)
        assert probs[2] == pytest.approx(1.0, abs=1e-5)

        dead = mx.array([[-mx.inf, -mx.inf, -mx.inf]], dtype=mx.float32)
        dead_out = apply_ss_xtc_logprobs(dead, None, xtc_prob=0.8, xtc_threshold=0.1)
        assert not any(math.isnan(x) for x in dead_out.tolist()[0])

    def test_protected_mask_and_reduced_vocab_shape_guard(self):
        from heylook_llm.providers.common.fast_sampling import (
            apply_ss_xtc_logprobs,
            build_xtc_protected_mask,
        )

        class _FakeTok:
            def get_vocab(self):
                return {"a": 0, "\n": 1, "b": 2, "c": 3, "</s>": 4}

            def encode(self, text, add_special_tokens=False):
                return [1] if "\n" in text else []

            eos_token_id = 4

        mask = build_xtc_protected_mask(_FakeTok(), object(), 5)
        assert mask.tolist()[1] is True
        assert mask.tolist()[0] is False

        lp = mx.array([[math.log(0.45), math.log(0.35), math.log(0.15), math.log(0.05), -20.0]], dtype=mx.float32)
        # idx 1 is protected, so only idx 0 and idx 2 qualify; idx 2 is least likely retained -> only idx 0 downweighted.
        out = mx.exp(apply_ss_xtc_logprobs(lp, None, xtc_prob=1.0, xtc_threshold=0.1, protected_mask=mask)).tolist()[0]
        assert out[0] == pytest.approx(0.0, abs=1e-6)
        assert out[1] > 0.6

        # DFlash2 CandidateSelector passes reduced (1, top_k) logits with token_ids=None and full-vocab mask.
        reduced = mx.array([[math.log(0.5), math.log(0.3), math.log(0.2)]], dtype=mx.float32)
        reduced_out = apply_ss_xtc_logprobs(reduced, None, xtc_prob=0.6, xtc_threshold=0.1, protected_mask=mask)
        assert reduced_out.shape == (1, 3)
        assert all(math.isfinite(x) for x in mx.exp(reduced_out).tolist()[0])

    def test_reply_row_mask_bypasses_thinking_and_matches_verify_paths(self):
        from heylook_llm.providers.common.samplers import build

        vocab = 1280
        row_think = mx.full((vocab,), -10.0, dtype=mx.float32)
        row_reply = mx.full((vocab,), -10.0, dtype=mx.float32)
        head = mx.array([math.log(0.5), math.log(0.3), math.log(0.15), math.log(0.05)], dtype=mx.float32)
        row_think = row_think.at[:4].add(head - (-10.0))
        row_reply = row_reply.at[:4].add(head - (-10.0))
        logits = mx.stack([row_think, row_reply], axis=0)
        reply_mask = mx.array([False, True], dtype=mx.bool_)

        # Check all three paths: _sparse_top_k (top_k > 0), nucleus_support (top_k=0, top_p<1), dense (top_k=0, top_p=1).
        for cfg in (
            {"temperature": 1.0, "top_k": 8, "top_p": 1.0, "xtc_probability": 0.9, "xtc_threshold": 0.1},
            {"temperature": 1.0, "top_k": 0, "top_p": 0.99, "xtc_probability": 0.9, "xtc_threshold": 0.1},
            {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "xtc_probability": 0.9, "xtc_threshold": 0.1},
        ):
            sampler, _ = build(cfg)
            assert sampler._heylook_uses_xtc is True
            sampler._heylook_reply_row_mask = reply_mask
            if hasattr(sampler, "_heylook_sparse_spec_probs_checked"):
                res = sampler._heylook_sparse_spec_probs_checked(logits)
                assert res is not None
                ids, probs, _, _ = res
                p_think = {int(i): float(p) for i, p in zip(ids[0].tolist(), probs[0].tolist()) if i < 4}
                p_reply = {int(i): float(p) for i, p in zip(ids[1].tolist(), probs[1].tolist()) if i < 4}
            else:
                probs, _ = sampler._heylook_spec_probs(logits)
                p_think = {i: float(probs[0, i].item()) for i in range(4)}
                p_reply = {i: float(probs[1, i].item()) for i in range(4)}
            # Thinking row preserves original top-token ordering; reply row sharply suppresses idx 0 & 1.
            assert p_think[0] > p_think[2]
            assert p_reply[2] > p_reply[0]


@pytest.mark.unit
class TestBatchMetalTopKAndPenalties:
    def test_per_row_inv_temp_metal_topk_parity(self, monkeypatch):
        from heylook_llm.providers.common.fast_sampling import fused_topk_logprobs

        mx.random.seed(7)
        logits = mx.random.normal((4, 2048)).astype(mx.float32)
        inv_temps = mx.array([0.5, 1.0, 1.4, 0.8], dtype=mx.float32)

        monkeypatch.setenv("HEYLOOK_FAST_TOPK", "1")
        ids_metal, vals_metal = fused_topk_logprobs(logits, 16, normalize=True, inv_temp=inv_temps)

        monkeypatch.setenv("HEYLOOK_FAST_TOPK", "0")
        ids_ref, vals_ref = fused_topk_logprobs(logits, 16, normalize=True, inv_temp=inv_temps)

        assert mx.array_equal(ids_metal, ids_ref).item() is True
        assert mx.allclose(vals_metal, vals_ref, rtol=1e-4, atol=1e-4).item() is True

    def test_request_rng_next_keys(self):
        from heylook_llm.providers.common.fast_sampling import RequestRNG

        r1 = RequestRNG(42)
        r2 = RequestRNG(42)
        assert r1.next_keys(0) == []
        assert mx.array_equal(r1.next_keys(1)[0], r2.next_key()).item() is True
        keys = r1.next_keys(3)
        assert len(keys) == 3
        assert not mx.array_equal(keys[0], keys[1]).item()
        assert not mx.array_equal(keys[1], keys[2]).item()

    def test_batch_penalties_bounds_safe(self):
        from heylook_llm.providers.common.samplers import (
            apply_presence_penalty_batch,
            apply_repetition_penalty_batch,
        )

        logits = mx.array([[2.0, -2.0, 1.0, 0.0], [2.0, -2.0, 1.0, 0.0]], dtype=mx.float32)
        pres = apply_presence_penalty_batch(
            logits,
            [[0, 99, -1], []],
            [0.5, 1.5],
            [8, 8],
        )
        assert pres.tolist()[0] == pytest.approx([1.5, -2.0, 1.0, 0.0])
        assert pres.tolist()[1] == pytest.approx([2.0, -2.0, 1.0, 0.0])

        rep = apply_repetition_penalty_batch(
            logits,
            [[0, 1, 99], [2]],
            [2.0, 1.0],
            [8, 8],
        )
        assert rep.tolist()[0] == pytest.approx([1.0, -4.0, 1.0, 0.0])
        assert rep.tolist()[1] == pytest.approx([2.0, -2.0, 1.0, 0.0])

    def test_gguf_payload_key_map_includes_new_samplers(self):
        from heylook_llm.providers.llama_server_provider import _PAYLOAD_KEY_MAP

        mapped = dict(_PAYLOAD_KEY_MAP)
        assert mapped["top_n_sigma"] == "top_n_sigma"
        assert mapped["xtc_probability"] == "xtc_probability"
        assert mapped["xtc_threshold"] == "xtc_threshold"
