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
    from mlx_vlm.models.cache import KVCache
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
