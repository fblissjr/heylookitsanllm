# tests/unit/test_speculative_adaptive.py
"""Unit tests for MTPBlockSizer, block_size=1 plain-decode fallback, and Sun et al. block verification."""

from __future__ import annotations

import pytest


@pytest.mark.unit
class TestMTPBlockSizer:
    def test_starts_at_ceiling_ignores_single_cold_sample_and_adapts(self):
        from heylook_llm.providers.common.speculative_session import MTPBlockSizer

        sizer = MTPBlockSizer(4)
        assert sizer.block_size == 4

        # One cold JIT sample at d=3 is not enough to price it; stays at ceiling.
        sizer.record(drafted=3, accepted=2, duration=0.500)
        assert sizer.block_size == 4

        # Second sample prices d=3 (lower median = 0.030s); d=0 is unpriced -> probes bs=1.
        sizer.record(drafted=3, accepted=2, duration=0.030)
        assert sizer.block_size == 1

        # Price d=0 at 0.024s (2 samples).
        sizer.record(drafted=0, accepted=0, duration=0.025)
        assert sizer.block_size == 1
        sizer.record(drafted=0, accepted=0, duration=0.024)
        # With high acceptance (~0.8) and 0.024s vs 0.030s, drafting beats bs=1.
        assert sizer.block_size >= 2

        # Sustained rejections collapse acceptance -> backs off to bs=1 when plain decode is cheaper.
        for _ in range(30):
            sizer.record(drafted=1, accepted=0, duration=0.027)
        for _ in range(30):
            sizer.record(drafted=2, accepted=0, duration=0.029)
        for _ in range(30):
            sizer.record(drafted=3, accepted=0, duration=0.031)
        assert sizer.block_size == 1

        # After plain decoding lets rejection history fade, optimism recovers drafting.
        for _ in range(250):
            sizer.record(drafted=0, accepted=0, duration=0.024)
        assert sizer.block_size >= 2

    def test_lower_median_resists_single_stall(self):
        from heylook_llm.providers.common.speculative_session import MTPBlockSizer

        sizer = MTPBlockSizer(3)
        sizer.record(drafted=2, accepted=2, duration=0.030)
        sizer.record(drafted=2, accepted=2, duration=0.031)
        sizer.record(drafted=2, accepted=2, duration=0.900)  # stall outlier
        # Lower median of [0.030, 0.031, 0.900] is 0.031, not 0.900.
        assert sizer._lower_median(sizer._round_times[2]) == pytest.approx(0.031)


@pytest.mark.unit
class TestBlockVerification:
    def test_block_verify_dense_and_sparse_match_target_distribution_and_beat_leviathan(self):
        """Monte Carlo exactness proof for Sun et al. Algorithm 2 (arXiv:2403.10444).

        Constructs a 2-step draft where pos 0 has p0(d0)/q0(d0) < 1 (dip) and
        pos 1 has p1(d1)/q1(d1) > 1 (recovery). Block verification must:
        1. Match exact target marginal P(t0, t1) within Monte Carlo tolerance.
        2. Strictly exceed token-wise Leviathan mean accepted length.
        3. Match between dense and sparse (top-K) implementations.
        """
        import mlx.core as mx
        from heylook_llm.providers.common.samplers import (
            SparseDraftProbs,
            block_verify_dense,
            block_verify_sparse,
            leviathan_verify_sparse,
        )

        # Vocab size 4, 2 draft positions + 1 bonus position.
        # Pos 0: q0 over-predicts token 0 (0.7 vs p0=0.4) -> dip p0/q0 = 0.571.
        # Pos 1: q1 under-predicts token 1 (0.2 vs p1=0.7) -> recovery p1/q1 = 3.5.
        p = mx.array(
            [
                [0.40, 0.30, 0.20, 0.10],
                [0.10, 0.70, 0.10, 0.10],
                [0.25, 0.25, 0.25, 0.25],
            ],
            dtype=mx.float32,
        )
        q = mx.array(
            [
                [0.70, 0.10, 0.10, 0.10],
                [0.60, 0.20, 0.10, 0.10],
            ],
            dtype=mx.float32,
        )
        all_idx = mx.broadcast_to(mx.arange(4, dtype=mx.int32)[None, :], (3, 4))
        q_sparse = SparseDraftProbs(all_idx[:2], q, 4)

        log_q = mx.log(q)
        n_trials = 6000
        mx.random.seed(20261212)

        dense_counts_t0 = [0, 0, 0, 0]
        dense_counts_t1_given_t0_0 = [0, 0, 0, 0]
        dense_acc_total = 0
        sparse_acc_total = 0
        lev_acc_total = 0

        # Draw all draft pairs in one batch on GPU for fast unit test (<1s).
        d0_all = mx.random.categorical(mx.broadcast_to(log_q[0:1], (n_trials, 4)))
        d1_all = mx.random.categorical(mx.broadcast_to(log_q[1:2], (n_trials, 4)))
        mx.eval(d0_all, d1_all)
        d0_list = d0_all.tolist()
        d1_list = d1_all.tolist()

        # Run dense block verify over 2000 trials (fast vectorized checks).
        m = 2000
        for i in range(m):
            prop = mx.array([d0_list[i], d1_list[i]], dtype=mx.int32)
            acc, bonus = block_verify_dense(prop, p, q)
            acc_s, bonus_s = block_verify_sparse(prop, all_idx, p, q_sparse)
            acc_l, _ = leviathan_verify_sparse(prop, all_idx, p, q_sparse)
            mx.eval(acc, bonus, acc_s, bonus_s, acc_l)

            a_d = int(acc.item())
            b_d = int(bonus.item())
            dense_acc_total += a_d
            sparse_acc_total += int(acc_s.item())
            lev_acc_total += int(acc_l.item())

            tok0 = d0_list[i] if a_d >= 1 else b_d
            dense_counts_t0[tok0] += 1
            if a_d >= 1 and tok0 == 0:
                tok1 = d1_list[i] if a_d >= 2 else b_d
                dense_counts_t1_given_t0_0[tok1] += 1

        # 1. Exact marginal P(t0) matches p[0] = [0.4, 0.3, 0.2, 0.1] (within 3.5 sigma).
        expected_p0 = [0.40, 0.30, 0.20, 0.10]
        for tok, exp in enumerate(expected_p0):
            obs = dense_counts_t0[tok] / m
            assert abs(obs - exp) < 0.04, f"t0={tok}: obs={obs:.3f} vs exp={exp:.3f}"

        # 2. Conditional P(t1 | t0=0 and accepted>=1) matches p[1] = [0.1, 0.7, 0.1, 0.1]
        #    Wait: when t0=0 is emitted via bonus (acc==0), t0=0 is impossible since p0(0)<q0(0)!
        #    So EVERY t0=0 emission comes from acc>=1, hence its next token must match p[1]!
        tot_t0_0 = sum(dense_counts_t1_given_t0_0)
        assert tot_t0_0 == dense_counts_t0[0] and tot_t0_0 > 500
        expected_p1 = [0.10, 0.70, 0.10, 0.10]
        for tok, exp in enumerate(expected_p1):
            obs = dense_counts_t1_given_t0_0[tok] / tot_t0_0
            assert abs(obs - exp) < 0.05, f"t1|t0=0 tok={tok}: obs={obs:.3f} vs exp={exp:.3f}"

        # 3. Block verification strictly improves mean accepted length over token-wise Leviathan.
        mean_dense = dense_acc_total / m
        mean_sparse = sparse_acc_total / m
        mean_lev = lev_acc_total / m
        assert mean_dense > mean_lev + 0.03, (
            f"Expected block verify ({mean_dense:.3f}) > Leviathan ({mean_lev:.3f})"
        )
        assert abs(mean_dense - mean_sparse) < 0.06, (
            f"Dense ({mean_dense:.3f}) and sparse ({mean_sparse:.3f}) diverged"
        )

    def test_speculative_session_block_size_one_plain_decode_keeps_stateful_drafter_aligned(
        self, monkeypatch
    ):
        """When MTPBlockSizer picks block_size=1, SpeculativeSession runs 0 drafts cleanly
        and keeps both target and stateful drafter caches aligned for subsequent rounds."""
        import importlib.util
        from pathlib import Path
        import mlx.core as mx
        from heylook_llm.providers.common.speculative_session import (
            SpeculativeSession,
            StatefulDrafterPrefiller,
            _SessionSamplerProxy,
        )

        monkeypatch.setenv("HEYLOOK_MTP_ADAPTIVE_BLOCK", "on")

        spec = importlib.util.spec_from_file_location(
            "_b1_test_helpers",
            Path(__file__).with_name("test_prefix_cache_and_b1_runner.py"),
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _make_toy_stateful_mtp_pair = mod._make_toy_stateful_mtp_pair

        outer, drafter = _make_toy_stateful_mtp_pair(vocab_size=32, hidden_dim=8)
        lm = outer.language_model
        prompt = [1, 2, 3, 4]
        prompt_ids = mx.array([prompt], dtype=mx.int32)
        cache = lm.make_cache()
        out = lm(prompt_ids, cache=cache, return_hidden=True)
        first_tok = 10

        prefiller = StatefulDrafterPrefiller(
            outer,
            drafter,
            token_dtype=mx.int32,
            greedy=True,
            proxy_sampler=_SessionSamplerProxy(None, greedy=True),
            cached_len=0,
        )
        prefiller.feed_chunk(prompt_ids, out.hidden_states[-1])

        session = SpeculativeSession(
            outer,
            drafter,
            cache,
            out.hidden_states[-1],
            first_tok,
            4,
            None,
            mx.int32,
            True,
            prompt_tokens=prompt_ids,
            prefiller=prefiller,
        )
        assert session._block_sizer is not None

        # Force block_size=1 on round 1 -> 0 drafts, 1 emitted token, drafter cache advances cleanly.
        session._block_sizer.block_size = 1
        lm.planned_targets = [[11]]
        res1 = session.step(16, 1, stop_tokens={31})
        assert res1.drafted_count == 0
        assert res1.accepted_count == 0
        assert res1.emitted_tokens == [11]
        assert res1.committed_tokens == [first_tok]
        assert session.position == len(prompt) + 1
        assert cache[0].offset == len(prompt) + 1
        assert session.draft._cache[0].offset == len(prompt) + 1

        # Next round returns to block_size=3 -> drafts 2 tokens normally.
        session._block_sizer.block_size = 3
        session.draft.planned_drafts = [[12, 13]]
        lm.planned_targets = [[12, 13, 14]]
        res2 = session.step(15, 2, stop_tokens={31})
        assert res2.drafted_count == 2
        assert res2.accepted_count == 2
        assert res2.emitted_tokens == [12, 13, 14]
        assert session.position == len(prompt) + 4
        assert cache[0].offset == len(prompt) + 4
        assert session.draft._cache[0].offset == len(prompt) + 4
