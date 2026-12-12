# tests/unit/test_fast_sampling.py
"""Unit tests for fast_sampling.py: 2-stage Metal top-k, top-512 nucleus, min_p, and stateless RNG.

Enforces the 4-bar kernel rule (.claude/rules/mlx.md):
- Launch count assertion proving the custom 2-stage Metal top-k kernel actually ran.
- ULP-relative parity comparison against pure-MLX float32 reference (never a loose abs-only check).
- HEYLOOK_FAST_TOPK=off off-switch disables the Metal kernel and matches parity.
"""
from __future__ import annotations

import math

import mlx.core as mx
import pytest

from heylook_llm.providers.common.fast_sampling import (
    NUCLEUS_CANDIDATES,
    RequestRNG,
    apply_min_p_logspace,
    apply_top_p_dense,
    fast_top_k_indices,
    fast_topk_enabled,
    fused_topk_logprobs,
    metal_topk_launch_count,
    native_sampling_key,
    nucleus_support,
    nucleus_support_eligible,
    reset_metal_topk_launch_count,
)


def _reference_topk(logits: mx.array, k: int, *, normalize: bool, inv_temp: float):
    scaled = logits.astype(mx.float32)
    if inv_temp != 1.0:
        scaled = mx.where(scaled > -mx.inf, scaled * float(inv_temp), scaled)
    if normalize:
        scaled = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
    order = mx.argsort(-scaled, axis=-1)[..., :k].astype(mx.int32)
    vals = mx.take_along_axis(scaled, order, axis=-1)
    return order, vals


def _max_ulp_diff(a: list[float], b: list[float]) -> int:
    max_ulps = 0
    for x, y in zip(a, b):
        if x == y:
            continue
        if math.isinf(x) and math.isinf(y) and (x > 0) == (y > 0):
            continue
        # Count float32 ULPs using math.ulp on the larger magnitude
        ref_ulp = math.ulp(float(max(abs(x), abs(y), 1e-30)))
        # Convert float64 ulp to float32 ulp scale (2^29 factor)
        f32_ulp = max(ref_ulp * (2**29), 1.1920929e-7 * max(abs(x), abs(y), 1.0))
        ulps = int(round(abs(x - y) / f32_ulp))
        max_ulps = max(max_ulps, ulps)
    return max_ulps


@pytest.mark.unit
class TestFusedTopKMetalKernel:
    @pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
    @pytest.mark.parametrize("k", [1, 16, 40, 64])
    @pytest.mark.parametrize("inv_temp", [1.0, 0.5, 2.5])
    def test_metal_topk_launches_and_matches_reference_within_ulp(
        self, monkeypatch, dtype, k, inv_temp
    ):
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            pytest.skip("Metal GPU required")
        monkeypatch.delenv("HEYLOOK_FAST_TOPK", raising=False)
        reset_metal_topk_launch_count()

        key = mx.random.key(42 + k)
        logits = mx.random.normal((3, 4096), key=key).astype(dtype)
        ids, vals = fused_topk_logprobs(logits, k, normalize=True, inv_temp=inv_temp)
        mx.eval(ids, vals)

        assert metal_topk_launch_count() == 1
        assert ids.shape == (3, k)
        assert vals.shape == (3, k)

        ref_ids, ref_vals = _reference_topk(logits, k, normalize=True, inv_temp=inv_temp)
        mx.eval(ref_ids, ref_vals)

        for r in range(3):
            got_v = vals[r].tolist()
            exp_v = ref_vals[r].tolist()
            assert _max_ulp_diff(got_v, exp_v) <= 8
            # Descending order invariant
            assert all(got_v[i] >= got_v[i + 1] - 1e-6 for i in range(k - 1))
            # Check top-1 ID matches (ties at fp16/bf16 may swap equal-value indices)
            got_top_val = float(logits[r, int(ids[r, 0].item())].item())
            exp_top_val = float(logits[r, int(ref_ids[r, 0].item())].item())
            assert got_top_val == exp_top_val

    def test_off_switch_disables_metal_kernel_and_preserves_output(self, monkeypatch):
        key = mx.random.key(99)
        logits = mx.random.normal((2, 2048), key=key).astype(mx.float32)

        monkeypatch.setenv("HEYLOOK_FAST_TOPK", "off")
        assert fast_topk_enabled() is False
        reset_metal_topk_launch_count()
        ids_off, vals_off = fused_topk_logprobs(logits, 20, normalize=True, inv_temp=1.25)
        mx.eval(ids_off, vals_off)
        assert metal_topk_launch_count() == 0

        ref_ids, ref_vals = _reference_topk(logits, 20, normalize=True, inv_temp=1.25)
        mx.eval(ref_ids, ref_vals)
        assert ids_off.tolist() == ref_ids.tolist()
        for r in range(2):
            assert _max_ulp_diff(vals_off[r].tolist(), ref_vals[r].tolist()) <= 4

    def test_fast_top_k_indices_matches_exact_top_set(self, monkeypatch):
        monkeypatch.delenv("HEYLOOK_FAST_TOPK", raising=False)
        key = mx.random.key(123)
        logits = mx.random.normal((1, 5, 8192), key=key).astype(mx.bfloat16)
        idx = fast_top_k_indices(logits, 16)
        mx.eval(idx)
        assert idx.shape == (1, 5, 16)
        ref_idx, _ = _reference_topk(logits, 16, normalize=False, inv_temp=1.0)
        mx.eval(ref_idx)
        for pos in range(5):
            got_vals = sorted(
                float(logits[0, pos, i].item()) for i in idx[0, pos].tolist()
            )
            exp_vals = sorted(
                float(logits[0, pos, i].item()) for i in ref_idx[0, pos].tolist()
            )
            assert got_vals == exp_vals


@pytest.mark.unit
class TestNucleusSupportAndCompileFreeFilters:
    def test_nucleus_support_exact_matches_dense_top_p(self):
        vocab = 4096
        assert nucleus_support_eligible(vocab, top_k=0, top_p=0.95)
        assert not nucleus_support_eligible(vocab, top_k=20, top_p=0.95)
        assert not nucleus_support_eligible(512, top_k=0, top_p=0.95)

        key = mx.random.key(7)
        # Peaked distribution: nucleus easily fits inside top 512
        logits = mx.random.normal((2, vocab), key=key) * 2.5
        ids, probs, _, exact = nucleus_support(logits, top_p=0.95, inv_temp=1.0 / 0.8)
        mx.eval(ids, probs, exact)
        assert bool(exact.item()) is True
        assert ids.shape == (2, NUCLEUS_CANDIDATES)

        scaled = logits.astype(mx.float32) * (1.0 / 0.8)
        dense_lp = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
        dense_probs = mx.softmax(apply_top_p_dense(dense_lp, 0.95), axis=-1)
        mx.eval(dense_probs)

        reconstructed = mx.zeros((2, vocab), dtype=mx.float32)
        reconstructed = mx.put_along_axis(reconstructed, ids, probs, axis=-1)
        mx.eval(reconstructed)
        diff = mx.max(mx.abs(reconstructed - dense_probs)).item()
        assert diff < 1e-5

    def test_nucleus_support_flags_flat_tail_as_inexact(self):
        vocab = 4096
        # Uniform logits: 0.95 nucleus requires ~3891 tokens > 512 -> exact must be False
        logits = mx.zeros((1, vocab), dtype=mx.float32)
        _, _, _, exact = nucleus_support(logits, top_p=0.95, inv_temp=1.0)
        mx.eval(exact)
        assert bool(exact.item()) is False

    def test_apply_min_p_logspace_keeps_argmax_and_masks_below_threshold(self):
        logits = mx.array([[4.0, 2.0, 0.0, -5.0]], dtype=mx.float32)
        # min_p = 0.05 -> log(0.05) ~= -2.9957 -> threshold ~= 1.0043
        out = apply_min_p_logspace(logits, 0.05)
        mx.eval(out)
        row = out[0].tolist()
        assert row[0] == pytest.approx(4.0)
        assert row[1] == pytest.approx(2.0)
        assert math.isinf(row[2]) and row[2] < 0
        assert math.isinf(row[3]) and row[3] < 0


@pytest.mark.unit
class TestStatelessRequestRNG:
    def test_same_seed_reproduces_identical_sequence_without_mutating_global_rng(self):
        mx.random.seed(12345)
        global_before = mx.random.uniform(shape=(4,)).tolist()

        mx.random.seed(12345)
        r1 = RequestRNG(77)
        r2 = RequestRNG(77)
        logits = mx.array([[0.2, 0.5, 0.3, -0.1, 0.4]], dtype=mx.float32)
        draws1 = [int(mx.random.categorical(logits, key=r1.next_key()).item()) for _ in range(12)]
        draws2 = [int(mx.random.categorical(logits, key=r2.next_key()).item()) for _ in range(12)]
        global_after = mx.random.uniform(shape=(4,)).tolist()

        assert draws1 == draws2
        assert global_after == global_before

    def test_distinct_steps_and_domains_produce_distinct_keys(self):
        k0 = native_sampling_key(42, 0, domain="seed").tolist()
        k1 = native_sampling_key(42, 1, domain="seed").tolist()
        kd = native_sampling_key(42, 0, domain="verify").tolist()
        assert k0 != k1
        assert k0 != kd

    def test_samplers_build_seeded_does_not_mutate_global_rng_and_exposes_nucleus_checked(self):
        from heylook_llm.providers.common.samplers import SparseDraftProbs, build

        mx.random.seed(54321)
        expected_global = mx.random.uniform(shape=(4,)).tolist()

        mx.random.seed(54321)
        s1, _ = build({"temperature": 0.8, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "seed": 11})
        s2, _ = build({"temperature": 0.8, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "seed": 11})
        assert getattr(s1, "_heylook_rng", None) is not None
        assert callable(getattr(s1, "_heylook_sparse_spec_probs_checked", None))
        assert getattr(s1, "_heylook_sparse_spec_probs", None) is None

        logits = mx.random.normal((1, 4096), key=mx.random.key(3)) * 2.5
        s1._heylook_captured_q = []
        s2._heylook_captured_q = []
        t1 = [int(s1(logits).item()) for _ in range(6)]
        t2 = [int(s2(logits).item()) for _ in range(6)]
        assert t1 == t2
        assert all(isinstance(q, SparseDraftProbs) for q in s1._heylook_captured_q)

        # Global RNG stream remained completely untouched by seeded build() and draws
        assert mx.random.uniform(shape=(4,)).tolist() == expected_global
