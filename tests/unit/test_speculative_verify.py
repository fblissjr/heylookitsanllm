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
