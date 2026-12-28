"""Unit tests for stateless speculative draft sampling and verification walk."""
from __future__ import annotations

import pytest


@pytest.mark.unit
def test_sample_draft_from_logits_is_seeded_and_prefers_sparse_checked():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common import samplers
    from heylook_llm.providers.common.speculative_verify import sample_draft_from_logits

    logits = mx.array([[0.1, 1.5, 0.8, 2.0, -0.5, 1.1, 0.2, 1.7]], dtype=mx.float32)

    # Identical RequestRNG seeds produce identical tokens across independent runs.
    s1, _ = samplers.build({"temperature": 0.9, "top_k": 4, "seed": 42})
    s2, _ = samplers.build({"temperature": 0.9, "top_k": 4, "seed": 42})
    t1, q1 = sample_draft_from_logits(logits[:, None, :], sampler=s1, token_dtype=mx.int32)
    t2, q2 = sample_draft_from_logits(logits[:, None, :], sampler=s2, token_dtype=mx.int32)
    mx.eval(t1, t2)
    assert t1.shape == (1, 1)
    assert mx.array_equal(t1, t2).item()
    assert q1 is not None and q2 is not None

    # Sparse-checked hook is preferred over bare sparse_spec_probs when present.
    called = {"checked": 0}
    orig_checked = s1._heylook_sparse_spec_probs_checked

    def _wrapped_checked(*args, **kwargs):
        called["checked"] += 1
        return orig_checked(*args, **kwargs)

    s1._heylook_sparse_spec_probs_checked = _wrapped_checked
    t3, _ = sample_draft_from_logits(logits, sampler=s1)
    mx.eval(t3)
    assert called["checked"] == 1
    assert t3.shape == (1,)


@pytest.mark.unit
def test_verify_speculative_round_greedy_leviathan_penalties_and_block_verify():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common import samplers
    from heylook_llm.providers.common.speculative_verify import (
        sample_draft_from_logits,
        verify_speculative_round,
    )

    # 1. Greedy fast path accepts matching drafts and emits bonus token.
    logits = mx.array(
        [
            [0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ],
        dtype=mx.float32,
    )
    proposals = mx.array([[1, 2]], dtype=mx.int32)
    s_greedy, _ = samplers.build({"temperature": 0.0})
    acc, toks = verify_speculative_round(
        logits,
        proposals,
        None,
        sampler=s_greedy,
        proxy_sampler=s_greedy,
        greedy=True,
        penalty_processors=[],
        gen_history=[],
        positioned=False,
        use_block_verify=False,
        budget=5,
        base_position=0,
    )
    assert acc == 2
    assert toks == [1, 2, 3]

    # 2. Seeded Leviathan + block_verify are deterministic and honor RequestRNG.
    s_a, _ = samplers.build({"temperature": 0.8, "top_p": 0.9, "seed": 77})
    s_b, _ = samplers.build({"temperature": 0.8, "top_p": 0.9, "seed": 77})
    d_toks_a, q_a = sample_draft_from_logits(logits[:2], sampler=s_a, token_dtype=mx.int32)
    d_toks_b, q_b = sample_draft_from_logits(logits[:2], sampler=s_b, token_dtype=mx.int32)
    res_a = verify_speculative_round(
        logits,
        d_toks_a[None],
        q_a,
        sampler=s_a,
        proxy_sampler=s_a,
        greedy=False,
        penalty_processors=[],
        gen_history=[],
        positioned=False,
        use_block_verify=True,
        budget=5,
        base_position=0,
    )
    res_b = verify_speculative_round(
        logits,
        d_toks_b[None],
        q_b,
        sampler=s_b,
        proxy_sampler=s_b,
        greedy=False,
        penalty_processors=[],
        gen_history=[],
        positioned=False,
        use_block_verify=True,
        budget=5,
        base_position=0,
    )
    assert res_a == res_b

    # 3. Per-position penalty processor suppresses repeated token in greedy mode.
    def _suppress_tok1(tok_arr, row):
        if 1 in tok_arr.tolist():
            return row - mx.array([[0.0, 20.0, 0.0, 0.0]], dtype=row.dtype)
        return row

    acc_p, toks_p = verify_speculative_round(
        logits,
        proposals,
        None,
        sampler=s_greedy,
        proxy_sampler=s_greedy,
        greedy=True,
        penalty_processors=[_suppress_tok1],
        gen_history=[1],
        positioned=False,
        use_block_verify=False,
        budget=5,
        base_position=0,
    )
    assert acc_p == 0
    assert toks_p[0] != 1

    # 4. penalty_processors with gen_history=None skips penalties cleanly instead of crashing.
    acc_none, toks_none = verify_speculative_round(
        logits,
        proposals,
        None,
        sampler=s_greedy,
        proxy_sampler=s_greedy,
        greedy=True,
        penalty_processors=[_suppress_tok1],
        gen_history=None,
        positioned=False,
        use_block_verify=False,
        budget=5,
        base_position=0,
    )
    assert acc_none == 2
    assert toks_none == [1, 2, 3]


@pytest.mark.unit
def test_dflash_session_seeded_draft_and_penalty_walk(monkeypatch):
    """DFlashSession._draft_block and _walk route through speculative_verify
    with seeded RequestRNG repeatability and gen_history=None penalty safety."""
    from types import SimpleNamespace
    import mlx.core as mx
    from heylook_llm.models._primitives.caches import KVCache
    from heylook_llm.providers.common import dflash_runtime, samplers

    fixed_draft_logits = mx.array(
        [
            [
                [1.8, 1.5, 0.9, 0.2, -0.5, -1.0, -1.5, -2.0],
                [0.4, 2.0, 1.6, 0.3, -0.4, -0.9, -1.4, -2.0],
                [0.1, 0.5, 2.1, 1.7, -0.2, -0.8, -1.3, -2.0],
            ]
        ],
        dtype=mx.float32,
    )

    class _FakeDFlash:
        config = SimpleNamespace(block_size=4, mask_token_id=0)
        candidate_selector = None

        def _logits(self, h):
            return fixed_draft_logits[:, : int(h.shape[1]), :]

    monkeypatch.setattr(
        dflash_runtime,
        "_dflash_draft_hidden",
        lambda draft, inputs, draft_cache, use_conv_kernel=True: mx.zeros(
            (1, int(inputs.shape[1]), 4), dtype=mx.float32
        ),
    )

    def _make_session(sampler, *, greedy=False, penalty_processors=None, gen_history=None):
        cache = [KVCache()]
        cache[0].offset = 4
        draft = _FakeDFlash()
        prefiller = SimpleNamespace(draft=draft, draft_cache=[], target_layer_ids=[0])
        return dflash_runtime.DFlashSession(
            model=SimpleNamespace(),
            draft=draft,
            prefiller=prefiller,
            prompt_cache=cache,
            first_token=1,
            sampler=sampler,
            token_dtype=mx.int32,
            block_size=4,
            greedy=greedy,
            penalty_processors=penalty_processors,
            gen_history=gen_history,
        )

    # 1. Seeded RequestRNG draft sampling is byte-identical across two sessions.
    s1, _ = samplers.build({"temperature": 0.9, "top_p": 0.9, "top_k": 4, "seed": 77})
    s2, _ = samplers.build({"temperature": 0.9, "top_p": 0.9, "top_k": 4, "seed": 77})
    sess1 = _make_session(s1, greedy=False)
    sess2 = _make_session(s2, greedy=False)
    toks1, q1 = sess1._draft_block(1, 4)
    toks2, q2 = sess2._draft_block(1, 4)
    mx.eval(toks1, toks2)
    assert mx.array_equal(toks1, toks2).item()
    assert tuple(toks1.shape) == (1, 3)
    assert q1 is not None and q2 is not None

    # 2. _walk applies stateless penalties with gen_history and skips cleanly on gen_history=None.
    target_logits = mx.array(
        [
            [[-5.0, 5.0, 4.2, -5.0, -5.0, -5.0, -5.0, -5.0]],
            [[-5.0, -5.0, 5.0, 4.2, -5.0, -5.0, -5.0, -5.0]],
            [[-5.0, -5.0, -5.0, 5.0, 4.2, -5.0, -5.0, -5.0]],
            [[-5.0, -5.0, -5.0, -5.0, 5.0, 1.0, -5.0, -5.0]],
        ],
        dtype=mx.float32,
    ).reshape(1, 4, 8)
    proposals = mx.array([[2, 3, 0]], dtype=mx.int32)
    s_pen, procs = samplers.build({"temperature": 0.0, "presence_penalty": 2.0})
    sess_pen = _make_session(s_pen, greedy=True, penalty_processors=procs, gen_history=[1])
    assert sess_pen._walk(target_logits, None, proposals, None, budget=8, base_position=4) == (
        2,
        [2, 3, 4],
    )
    sess_none = _make_session(s_pen, greedy=True, penalty_processors=procs, gen_history=None)
    assert sess_none._walk(target_logits, None, proposals, None, budget=8, base_position=4) == (
        0,
        [1],
    )


@pytest.mark.unit
def test_block_verify_dense_and_sparse_match_target_distribution_and_beat_leviathan():
    """Monte Carlo exactness proof for Sun et al. Algorithm 2 (arXiv:2403.10444)."""
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.samplers import (
        SparseDraftProbs,
        block_verify_dense,
        block_verify_sparse,
        leviathan_verify_sparse,
    )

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

    d0_all = mx.random.categorical(mx.broadcast_to(log_q[0:1], (n_trials, 4)))
    d1_all = mx.random.categorical(mx.broadcast_to(log_q[1:2], (n_trials, 4)))
    mx.eval(d0_all, d1_all)
    d0_list = d0_all.tolist()
    d1_list = d1_all.tolist()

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

    expected_p0 = [0.40, 0.30, 0.20, 0.10]
    for tok, exp in enumerate(expected_p0):
        obs = dense_counts_t0[tok] / m
        assert abs(obs - exp) < 0.04, f"t0={tok}: obs={obs:.3f} vs exp={exp:.3f}"

    tot_t0_0 = sum(dense_counts_t1_given_t0_0)
    assert tot_t0_0 == dense_counts_t0[0] and tot_t0_0 > 500
    expected_p1 = [0.10, 0.70, 0.10, 0.10]
    for tok, exp in enumerate(expected_p1):
        obs = dense_counts_t1_given_t0_0[tok] / tot_t0_0
        assert abs(obs - exp) < 0.05, f"t1|t0=0 tok={tok}: obs={obs:.3f} vs exp={exp:.3f}"

    mean_dense = dense_acc_total / m
    mean_sparse = sparse_acc_total / m
    mean_lev = lev_acc_total / m
    assert mean_dense > mean_lev + 0.03
    assert abs(mean_dense - mean_sparse) < 0.06


@pytest.mark.unit
def test_leviathan_rejection_sampling_and_non_greedy_walk():
    import mlx.core as mx
    from heylook_llm.providers.common import samplers, speculative_verify

    mx.random.seed(123)
    greedy_s, _ = samplers.build({"temperature": 0.0, "top_p": 1.0, "top_k": 0})
    assert getattr(greedy_s, "_heylook_greedy", None) is True
    assert not hasattr(greedy_s, "_heylook_spec_probs")

    sampler, _ = samplers.build(
        {"temperature": 1.0, "top_p": 0.9, "top_k": 5, "min_p": 0.0}
    )
    assert getattr(sampler, "_heylook_greedy", None) is False
    spec_probs = getattr(sampler, "_heylook_spec_probs", None)
    assert callable(spec_probs)

    target_logits = mx.array(
        [
            [2.4, 2.0, 1.4, 0.8, 0.2, -0.5, -1.2, -2.0],
            [1.5, 2.1, 1.2, 0.4, -0.1, -0.8, -1.5, -2.5],
            [0.9, 1.8, 2.0, 1.1, 0.3, -0.4, -1.0, -2.0],
            [2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0],
        ],
        dtype=mx.float32,
    )
    draft_logits = mx.array(
        [
            [2.1, 2.2, 1.3, 0.7, 0.1, -0.6, -1.1, -2.1],
            [1.3, 2.0, 1.4, 0.5, 0.0, -0.7, -1.4, -2.4],
            [1.0, 1.6, 1.9, 1.2, 0.2, -0.3, -1.1, -2.2],
        ],
        dtype=mx.float32,
    )
    lp_t = target_logits - mx.logsumexp(target_logits, axis=-1, keepdims=True)
    p_true, _ = spec_probs(lp_t, already_logprobs=True)
    q_true, q_scaled = spec_probs(draft_logits, already_logprobs=False)
    mx.eval(p_true, q_true, q_scaled)
    p0 = p_true[0].tolist()
    expected_accept0 = sum(min(a, b) for a, b in zip(p0, q_true[0].tolist()))
    independent_match0 = sum(a * b for a, b in zip(p0, q_true[0].tolist()))
    assert expected_accept0 > independent_match0 + 0.35

    n_rounds = 4000
    counts0 = [0] * 8
    step0_accepts = 0
    for _ in range(n_rounds):
        drafts = mx.random.categorical(q_scaled)[None, :].astype(mx.int32)
        mx.eval(drafts)
        acc, toks = speculative_verify.verify_speculative_round(
            target_logits,
            drafts,
            q_true,
            sampler=sampler,
            proxy_sampler=sampler,
            greedy=False,
            penalty_processors=[],
            gen_history=[],
            positioned=False,
            use_block_verify=False,
            budget=4,
            base_position=0,
        )
        counts0[toks[0]] += 1
        if acc >= 1:
            step0_accepts += 1

    empirical0 = [c / n_rounds for c in counts0]
    assert max(abs(a - b) for a, b in zip(empirical0, p0)) < 0.03
    assert abs((step0_accepts / n_rounds) - expected_accept0) < 0.035

    sample_shapes = []

    def non_greedy_no_spec(lp):
        sample_shapes.append(tuple(lp.shape))
        return mx.array([0] if len(sample_shapes) == 1 else [7])

    non_greedy_no_spec._heylook_greedy = False
    acc_fb, toks_fb = speculative_verify.verify_speculative_round(
        target_logits,
        mx.array([[0, 1, 2]]),
        None,
        sampler=non_greedy_no_spec,
        proxy_sampler=non_greedy_no_spec,
        greedy=False,
        penalty_processors=[],
        gen_history=[],
        positioned=False,
        use_block_verify=False,
        budget=4,
        base_position=0,
    )
    assert sample_shapes == [(1, 8), (1, 8)]
    assert (acc_fb, toks_fb) == (1, [0, 7])


@pytest.mark.unit
def test_mtp_walk_applies_penalties_per_position_greedy_and_stochastic():
    import mlx.core as mx
    from heylook_llm.providers.common import samplers, speculative_verify

    target_logits = mx.array(
        [
            [-5.0, 5.0, 4.2, -5.0, -5.0, -5.0],
            [-5.0, -5.0, 5.0, 4.2, -5.0, -5.0],
            [-5.0, -5.0, -5.0, 5.0, 4.2, -5.0],
            [-5.0, -5.0, -5.0, -5.0, 5.0, 1.0],
        ],
        dtype=mx.float32,
    )

    sampler, procs = samplers.build(
        {"temperature": 0.0, "presence_penalty": 2.0, "repetition_penalty": 1.5}
    )
    acc, toks = speculative_verify.verify_speculative_round(
        target_logits,
        mx.array([[2, 3, 0]], dtype=mx.int32),
        None,
        sampler=sampler,
        proxy_sampler=sampler,
        greedy=True,
        penalty_processors=procs,
        gen_history=[1],
        positioned=False,
        use_block_verify=False,
        budget=8,
        base_position=0,
    )
    assert (acc, toks) == (2, [2, 3, 4])

    st_sampler, st_procs = samplers.build(
        {"temperature": 0.05, "presence_penalty": 2.0, "repetition_penalty": 1.5}
    )
    q_probs = mx.array(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=mx.float32,
    )
    acc_s, toks_s = speculative_verify.verify_speculative_round(
        target_logits,
        mx.array([[2, 3, 0]], dtype=mx.int32),
        q_probs,
        sampler=st_sampler,
        proxy_sampler=st_sampler,
        greedy=False,
        penalty_processors=st_procs,
        gen_history=[1],
        positioned=False,
        use_block_verify=False,
        budget=8,
        base_position=0,
    )
    assert (acc_s, toks_s) == (2, [2, 3, 4])


@pytest.mark.unit
def test_nan_draft_probabilities_always_reject_and_resample_from_target():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common import samplers, speculative_verify
    from heylook_llm.providers.common.samplers import (
        SparseDraftProbs,
        block_verify_dense,
        block_verify_sparse,
        leviathan_verify_sparse,
    )

    nan = float("nan")
    # Target distribution puts 100% support on tokens {2, 3}, 0% on tokens {0, 1}.
    p_probs = mx.array(
        [
            [0.0, 0.0, 0.75, 0.25],
            [0.0, 0.0, 0.25, 0.75],
            [0.0, 0.0, 0.50, 0.50],
        ],
        dtype=mx.float32,
    )
    p_idx = mx.broadcast_to(mx.arange(4, dtype=mx.int32)[None, :], (3, 4))
    proposals = mx.array([2, 3], dtype=mx.int32)

    # Case A: NaN directly on proposed draft token -> must reject at pos 0 and draw in {2, 3}.
    # Case B: NaN on a non-proposed column of row 0 -> distribution-level reject & target fallback.
    for q_bad in (
        mx.array([[nan, 0.0, nan, 0.0], [0.0, 0.0, 0.25, 0.75]], dtype=mx.float32),
        mx.array([[nan, 0.0, 0.75, 0.25], [0.0, 0.0, 0.25, 0.75]], dtype=mx.float32),
    ):
        q_sp = SparseDraftProbs(p_idx[:2], q_bad, 4)
        for fn in (
            lambda: block_verify_dense(proposals, p_probs, q_bad),
            lambda: block_verify_sparse(proposals, p_idx, p_probs, q_sp),
            lambda: leviathan_verify_sparse(proposals, p_idx, p_probs, q_sp),
        ):
            acc, bonus = fn()
            mx.eval(acc, bonus)
            assert int(acc.item()) == 0
            assert int(bonus.item()) in (2, 3)

        # Full verify_speculative_round dense & sparse paths (block_verify False & True).
        logits_2d = mx.array(
            [
                [-1e9, -1e9, 1.0986, 0.0],
                [-1e9, -1e9, 0.0, 1.0986],
                [-1e9, -1e9, 0.0, 0.0],
            ],
            dtype=mx.float32,
        )
        st_sampler, _ = samplers.build({"temperature": 1.0, "seed": 123})
        for use_bv in (False, True):
            for q_arg in (q_bad, q_sp):
                acc_r, toks_r = speculative_verify.verify_speculative_round(
                    logits_2d,
                    proposals[None, :],
                    q_arg,
                    sampler=st_sampler,
                    proxy_sampler=st_sampler,
                    greedy=False,
                    penalty_processors=[],
                    gen_history=[],
                    positioned=False,
                    use_block_verify=use_bv,
                    budget=4,
                    base_position=0,
                )
                assert acc_r == 0
                assert len(toks_r) == 1 and toks_r[0] in (2, 3)


@pytest.mark.unit
def test_nonfinite_and_negative_draft_probabilities_reject_cleanly():
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common import samplers, speculative_verify
    from heylook_llm.providers.common.samplers import (
        SparseDraftProbs,
        _block_prefix_ratios,
        block_verify_dense,
        block_verify_sparse,
        leviathan_verify_sparse,
    )

    p_probs = mx.array(
        [
            [0.0, 0.0, 0.75, 0.25],
            [0.0, 0.0, 0.25, 0.75],
            [0.0, 0.0, 0.50, 0.50],
        ],
        dtype=mx.float32,
    )
    p_idx = mx.broadcast_to(mx.arange(4, dtype=mx.int32)[None, :], (3, 4))
    proposals = mx.array([2, 3], dtype=mx.int32)
    logits_2d = mx.array(
        [
            [-1e9, -1e9, 1.0986, 0.0],
            [-1e9, -1e9, 0.0, 1.0986],
            [-1e9, -1e9, 0.0, 0.0],
        ],
        dtype=mx.float32,
    )

    for bad_val in (float("inf"), float("-inf"), -0.25):
        for q_bad in (
            mx.array([[bad_val, 0.0, 0.75, 0.25], [0.0, 0.0, 0.25, 0.75]], dtype=mx.float32),
            mx.array([[0.0, 0.0, bad_val, 0.25], [0.0, 0.0, 0.25, 0.75]], dtype=mx.float32),
        ):
            q_sp = SparseDraftProbs(p_idx[:2], q_bad, 4)
            for fn in (
                lambda: block_verify_dense(proposals, p_probs, q_bad),
                lambda: block_verify_sparse(proposals, p_idx, p_probs, q_sp),
                lambda: leviathan_verify_sparse(proposals, p_idx, p_probs, q_sp),
            ):
                acc, bonus = fn()
                mx.eval(acc, bonus)
                assert int(acc.item()) == 0
                assert int(bonus.item()) in (2, 3)

            st_sampler, _ = samplers.build({"temperature": 1.0, "seed": 321})
            for use_bv in (False, True):
                for q_arg in (q_bad, q_sp):
                    acc_r, toks_r = speculative_verify.verify_speculative_round(
                        logits_2d,
                        proposals[None, :],
                        q_arg,
                        sampler=st_sampler,
                        proxy_sampler=st_sampler,
                        greedy=False,
                        penalty_processors=[],
                        gen_history=[],
                        positioned=False,
                        use_block_verify=use_bv,
                        budget=4,
                        base_position=0,
                    )
                    assert acc_r == 0
                    assert len(toks_r) == 1 and toks_r[0] in (2, 3)

    # _block_prefix_ratios rejects p_sel = +inf and negative p_sel cleanly.
    r_inf = _block_prefix_ratios(
        mx.array([float("inf"), 0.5], dtype=mx.float32),
        mx.array([0.5, 0.5], dtype=mx.float32),
        2,
    )
    r_neg = _block_prefix_ratios(
        mx.array([-0.1, 0.5], dtype=mx.float32),
        mx.array([0.5, 0.5], dtype=mx.float32),
        2,
    )
    mx.eval(r_inf, r_neg)
    assert r_inf.tolist() == [0.0, 0.0]
    assert r_neg.tolist() == [0.0, 0.0]
