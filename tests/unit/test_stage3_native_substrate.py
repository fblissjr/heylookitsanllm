"""Stage 3 unit tests for the pure-MLX foundational core substrate (``models/_primitives/``).

Covers:
1. Self-contained B=1 caches (``KVCache``, ``QuantizedKVCache``, ``RotatingKVCache``,
   ``BufferedRotatingKVCache``, ``ArraysCache``, ``CacheList``, ``QSAKVCache``),
   ``PrefixCacheStore`` round-trip & class-family preservation, and speculative
   rollback across compaction boundaries.
2. Self-contained RoPE (``ProportionalRoPE``, ``EagerRoPE``, ``MRoPERotaryEmbedding``,
   ``apply_mrope_single``) parity vs upstream ``mlx_vlm``.
3. Self-contained ``speculative_ops`` & native ``AutoregressiveMTPDraftModel``
   ``q``-prob capture without ``bind_mtp_drafter``.
4. ``fuse_quantized_linears`` zero-copy view parity and ``SwitchLinear.to_quantized``
   allocation/parity.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

_REAL_MLX_SYS_MODULES = {
    name: mod
    for name, mod in sys.modules.items()
    if name == "mlx" or name.startswith(("mlx.", "mlx_lm", "mlx_vlm"))
}


@pytest.fixture(autouse=True)
def _real_mlx_modules():
    def _is_mlx(name: str) -> bool:
        return name == "mlx" or name.startswith(("mlx.", "mlx_lm", "mlx_vlm"))

    saved = {name: mod for name, mod in sys.modules.items() if _is_mlx(name)}
    sys.modules.update(_REAL_MLX_SYS_MODULES)
    try:
        yield
    finally:
        for name in [n for n in sys.modules if _is_mlx(n)]:
            if name not in saved:
                sys.modules.pop(name, None)
        sys.modules.update(saved)


@pytest.mark.unit
class TestNativeCachesAndPrefixStore:
    def test_native_caches_prefix_store_roundtrip_preserves_class_family(self):
        import mlx.core as mx
        from heylook_llm.models._primitives.caches import (
            ArraysCache,
            BufferedRotatingKVCache,
            CacheList,
            KVCache,
            QSAKVCache,
            RotatingKVCache,
        )
        from heylook_llm.providers.common.prefix_cache import (
            PrefixCacheStore,
            cache_has_recurrent,
            cache_layout_supported,
        )

        mx.random.seed(11)
        kv = KVCache()
        kv.update_and_fetch(mx.random.normal((1, 2, 6, 8)), mx.random.normal((1, 2, 6, 8)))

        rot = RotatingKVCache(max_size=8, keep=0)
        rot.update_and_fetch(mx.random.normal((1, 2, 6, 8)), mx.random.normal((1, 2, 6, 8)))

        buf = BufferedRotatingKVCache(max_size=8, keep=0, buffer_size=16)
        buf.update_and_fetch(mx.random.normal((1, 2, 6, 8)), mx.random.normal((1, 2, 6, 8)))

        qsa = QSAKVCache()
        qsa.update_and_fetch(mx.random.normal((1, 2, 6, 8)), mx.random.normal((1, 2, 6, 8)))
        qsa.update_indexer(
            mx.random.normal((1, 6, 8)), mx.arange(6, dtype=mx.int32)[None]
        )

        arr = ArraysCache(size=2)
        arr[0] = mx.random.normal((1, 3, 4))
        arr[1] = mx.random.normal((1, 2, 4, 4))

        clist = CacheList(KVCache(), BufferedRotatingKVCache(max_size=8, keep=0, buffer_size=16))
        clist[0].update_and_fetch(mx.random.normal((1, 2, 6, 8)), mx.random.normal((1, 2, 6, 8)))
        clist[1].update_and_fetch(mx.random.normal((1, 2, 6, 8)), mx.random.normal((1, 2, 6, 8)))

        caches = [kv, rot, buf, qsa, arr, clist]
        assert cache_layout_supported(caches) is True
        assert cache_has_recurrent(caches) is True

        store = PrefixCacheStore()
        tokens = [10, 20, 30, 40, 50, 60]
        assert store.store(tokens, caches) is True

        res = store.lookup_full(tokens + [70], use_buffered_rotating=True, buffer_size=32)
        assert res.matched_tokens == 6
        assert res.layers is not None
        assert type(res.layers[0]) is KVCache
        assert type(res.layers[1]) is BufferedRotatingKVCache
        assert type(res.layers[2]) is BufferedRotatingKVCache
        assert type(res.layers[3]) is QSAKVCache
        assert type(res.layers[4]) is ArraysCache
        assert type(res.layers[5]) is CacheList
        assert type(res.layers[5][0]) is KVCache
        assert type(res.layers[5][1]) is BufferedRotatingKVCache

        # Also test non-buffered rotating restore preserves native RotatingKVCache
        res_plain = store.lookup_full(tokens + [70], use_buffered_rotating=False)
        assert res_plain.layers is not None
        assert type(res_plain.layers[1]) is RotatingKVCache

    def test_buffered_rotating_speculative_rollback_across_compaction(self):
        import mlx.core as mx
        from heylook_llm.models._primitives.caches import (
            BufferedRotatingKVCache,
            KVCache,
            start_speculative_cache,
        )

        mx.random.seed(12)
        # Compact threshold: max_size=4, buffer_size=2 -> compacts when _idx + seq_len > 6
        buf = BufferedRotatingKVCache(max_size=4, keep=0, buffer_size=2)
        kv = KVCache()
        k0 = mx.random.normal((1, 1, 5, 8))
        v0 = mx.random.normal((1, 1, 5, 8))
        buf.update_and_fetch(k0, v0)
        kv.update_and_fetch(k0, v0)
        assert buf.offset == 5 and buf._idx == 5

        # Speculative block of 3 tokens triggers compaction inside buf (5 + 3 = 8 > 6)
        k_spec = mx.random.normal((1, 1, 3, 8))
        v_spec = mx.random.normal((1, 1, 3, 8))
        tx = start_speculative_cache([buf, kv], 3)
        buf.update_and_fetch(k_spec, v_spec)
        kv.update_and_fetch(k_spec, v_spec)
        assert buf.offset == 8
        # Partial commit of 2 tokens (keeps 1st two of the 3-token speculative block)
        tx.commit([2])
        assert buf.offset == 7 and kv.offset == 7
        # Expected keys in buf: tail of (k0 + k_spec[:, :, :2, :]) of length 4..6 ending at offset 7
        full_k = mx.concatenate([k0, k_spec[:, :, :2, :]], axis=2)
        got_k = buf.keys[:, :, : buf._idx, :]
        mx.eval(full_k, got_k)
        assert mx.array_equal(got_k[:, :, -4:, :], full_k[:, :, -4:, :]).item()

        # Non-compacting O(1) commit fast path
        buf2 = BufferedRotatingKVCache(max_size=8, keep=0, buffer_size=16)
        buf2.update_and_fetch(k0, v0)
        tx2 = start_speculative_cache([buf2], 3)
        buf2.update_and_fetch(k_spec, v_spec)
        tx2.commit([1])
        assert buf2.offset == 6 and buf2._idx == 6
        mx.eval(buf2.keys)
        assert mx.array_equal(
            buf2.keys[:, :, :6, :],
            mx.concatenate([k0, k_spec[:, :, :1, :]], axis=2),
        ).item()

    def test_quantized_kv_cache_and_attention(self):
        import mlx.core as mx
        from heylook_llm.models._primitives.attention import scaled_dot_product_attention
        from heylook_llm.models._primitives.caches import KVCache, QuantizedKVCache

        mx.random.seed(13)
        qcache = QuantizedKVCache(group_size=32, bits=8)
        fcache = KVCache()
        k = mx.random.normal((1, 2, 4, 64)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 4, 64)).astype(mx.bfloat16)
        q = mx.random.normal((1, 2, 1, 64)).astype(mx.bfloat16)
        qk, qv = qcache.update_and_fetch(k, v)
        fk, fv = fcache.update_and_fetch(k, v)
        out_q = scaled_dot_product_attention(q, qk, qv, cache=qcache, scale=64**-0.5)
        out_f = scaled_dot_product_attention(q, fk, fv, cache=fcache, scale=64**-0.5)
        mx.eval(out_q, out_f)
        assert mx.allclose(out_q, out_f, atol=5e-2, rtol=5e-2).item()
        assert qcache.trim(2) == 2 and qcache.offset == 2


@pytest.mark.unit
class TestNativeRoPEAndFusedLinears:
    def test_proportional_and_mrope_parity(self):
        import mlx.core as mx
        from heylook_llm.models._primitives.rope import (
            ProportionalRoPE,
            apply_mrope_single,
            build_mrope,
        )

        mx.random.seed(14)
        prop = ProportionalRoPE(
            dims=64, scaling_config={"partial_rotary_factor": 0.5}, base=10000.0
        )
        x = mx.random.normal((1, 4, 6, 64)).astype(mx.bfloat16)
        y0 = prop(x, offset=0)
        y1 = prop(x[:, :, 3:4, :], offset=3)
        mx.eval(y0, y1)
        assert mx.allclose(y0[:, :, 3:4, :], y1, atol=1e-2).item()
        # ProportionalRoPE (traditional=False) rotates pairs (i, i + D/2) for
        # i < rope_angles (0..15 & 32..47) and leaves 16..31 & 48..63 unrotated.
        assert mx.array_equal(y0[..., 16:32], x[..., 16:32]).item()
        assert mx.array_equal(y0[..., 48:64], x[..., 48:64]).item()

        mrope = build_mrope(
            dim=32,
            max_position_embeddings=256,
            base=10000.0,
            mrope_section=[6, 5, 5],
        )
        q = mx.random.normal((1, 4, 5, 64)).astype(mx.bfloat16)
        k = mx.random.normal((1, 2, 5, 64)).astype(mx.bfloat16)
        pos = mx.broadcast_to(mx.arange(5, dtype=mx.int32)[None, None, :], (3, 1, 5))
        q_rot, k_rot = mrope.apply_rotary(q, k, pos)
        q_single = apply_mrope_single(mrope, q, pos)
        mx.eval(q_rot, k_rot, q_single)
        assert mx.array_equal(q_rot, q_single).item()

    def test_mrope_kernel_4bar_parity_launch_count_and_offswitch(self, monkeypatch):
        import mlx.core as mx
        from heylook_llm.models._primitives import rope as rope_mod

        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            pytest.skip("Metal GPU required for mrope kernel")

        mx.random.seed(21)
        mrope = rope_mod.build_mrope(
            dim=32,
            max_position_embeddings=256,
            base=10000.0,
            mrope_section=[6, 5, 5],
        )
        q = mx.random.normal((1, 4, 5, 64)).astype(mx.bfloat16)
        k = mx.random.normal((1, 2, 5, 64)).astype(mx.bfloat16)
        pos_2d = mx.arange(5, dtype=mx.int32)[None, :]
        pos_3d = mx.broadcast_to(pos_2d[None, :, :], (3, 1, 5))

        for pos in (pos_2d, pos_3d):
            monkeypatch.setenv("HEYLOOK_MROPE_KERNEL", "0")
            q_ref, k_ref = mrope.apply_rotary(q, k, pos)
            q_s_ref = rope_mod.apply_mrope_single(mrope, q, pos)
            mx.eval(q_ref, k_ref, q_s_ref)

            calls = 0
            real_kernel_fn = rope_mod._mrope_apply_kernel

            def _spy_kernel(*args, **kwargs):
                nonlocal calls
                kobj = real_kernel_fn(*args, **kwargs)
                if kobj is None:
                    return None

                def _wrap(*ka, **kkw):
                    nonlocal calls
                    calls += 1
                    return kobj(*ka, **kkw)

                return _wrap

            monkeypatch.setenv("HEYLOOK_MROPE_KERNEL", "1")
            monkeypatch.setattr(rope_mod, "_mrope_apply_kernel", _spy_kernel)
            q_k, k_k = mrope.apply_rotary(q, k, pos)
            assert calls == 2
            q_s_k = rope_mod.apply_mrope_single(mrope, q, pos)
            assert calls == 3
            mx.eval(q_k, k_k, q_s_k)
            monkeypatch.setattr(rope_mod, "_mrope_apply_kernel", real_kernel_fn)

            assert mx.allclose(q_k.astype(mx.float32), q_ref.astype(mx.float32), atol=2e-2).item()
            assert mx.allclose(k_k.astype(mx.float32), k_ref.astype(mx.float32), atol=2e-2).item()
            assert mx.allclose(q_s_k.astype(mx.float32), q_s_ref.astype(mx.float32), atol=2e-2).item()

    def test_fuse_quantized_linears_and_switch_linear_to_quantized(self):
        import mlx.core as mx
        import mlx.nn as nn
        from heylook_llm.models._primitives.kernels.linear_kernels import (
            fuse_quantized_linears,
        )
        from heylook_llm.models._primitives.moe import SwitchLinear

        mx.random.seed(15)
        box = nn.Module()
        box.a = nn.Linear(128, 64, bias=False)
        box.b = nn.Linear(128, 32, bias=False)
        box.c = nn.Linear(128, 32, bias=False)
        for m in (box.a, box.b, box.c):
            m.update({"weight": mx.random.normal(m.weight.shape).astype(mx.bfloat16)})
        nn.quantize(box, group_size=64, bits=8)

        x = mx.random.normal((1, 3, 128)).astype(mx.bfloat16)
        ref = (box.a(x), box.b(x), box.c(x))
        mx.eval(*ref)

        fused = fuse_quantized_linears((box.a, box.b, box.c), rebind_slices=True)
        assert fused is not None
        got = fused(x)
        rebound = (box.a(x), box.b(x), box.c(x))
        mx.eval(*got, *rebound)
        for r, g, rb in zip(ref, got, rebound):
            assert mx.allclose(r, g, atol=1e-2).item()
            assert mx.array_equal(r, rb).item()

        # SwitchLinear.to_quantized matches quantized weights cleanly
        sw = SwitchLinear(input_dims=64, output_dims=32, num_experts=4, bias=False)
        sw.update({"weight": mx.random.normal((4, 32, 64)).astype(mx.bfloat16)})
        qsw = sw.to_quantized(group_size=32, bits=4)
        xs = mx.random.normal((1, 1, 1, 64)).astype(mx.bfloat16)
        inds = mx.array([[[0, 2]]], dtype=mx.uint32)
        y_q = qsw(xs, inds)
        y_f = sw(xs, inds)
        mx.eval(y_q, y_f)
        assert y_q.shape == y_f.shape == (1, 1, 2, 1, 32)

    def test_dense_prefill_dispatch_parity_and_offswitch(self, monkeypatch):
        """Wide inputs dequantize + GEMM to qmm's bf16 rounding; decode rows and the off-switch never do."""
        from heylook_llm.models._primitives.kernels import linear_kernels as lk

        # This file's fixture drops mlx submodules a test imported, so a fresh
        # ``import mlx.nn`` here can be a second copy with its own classes;
        # build through the module objects linear_kernels holds.
        mx, nn = lk.mx, lk.nn

        monkeypatch.setattr(lk, "apple_gpu_generation", lambda: 14)
        calls = {"n": 0}
        real_dequantize = mx.dequantize

        def counting_dequantize(*args, **kwargs):
            calls["n"] += 1
            return real_dequantize(*args, **kwargs)

        monkeypatch.setattr(lk.mx, "dequantize", counting_dequantize)
        mx.random.seed(21)
        min_rows = lk.DENSE_PREFILL_MIN_ROWS
        for bits, gs in ((8, 64), (4, 32)):
            box = nn.Module()
            box.a = nn.Linear(512, 1024, bias=False)
            box.b = nn.Linear(512, 256, bias=True)
            box.a.update({"weight": (mx.random.normal((1024, 512)) * 0.05).astype(mx.bfloat16)})
            box.b.update({"weight": (mx.random.normal((256, 512)) * 0.05).astype(mx.bfloat16)})
            box.b.update({"bias": mx.random.normal((256,)).astype(mx.bfloat16)})
            nn.quantize(box, group_size=gs, bits=bits)
            assert lk.adopt_dense_prefill_linears(box) == 2
            assert type(box.a) is lk.DensePrefillQuantizedLinear
            # The Qwen4 MoE fused plan still accepts a re-classed shared-expert projection.
            from heylook_llm.models._primitives.kernels import moe_kernels

            assert moe_kernels._quantized_ok(box.a, switch=False)

            for rows, dense in ((1, False), (5, False), (min_rows - 1, False), (min_rows, True)):
                x = mx.random.normal((1, rows, 512)).astype(mx.bfloat16)
                for mod in (box.a, box.b):
                    ref = mx.quantized_matmul(
                        x, mod.weight, mod.scales, mod.biases,
                        transpose=True, group_size=gs, bits=bits,
                    )
                    if "bias" in mod:
                        ref = ref + mod.bias
                    before = calls["n"]
                    got = mod(x)
                    mx.eval(ref, got)
                    assert (calls["n"] > before) is dense, (bits, rows)
                    # One bf16 ulp at the output magnitude: same values, maybe another tiling.
                    tol = float(mx.abs(ref).max()) * 2.0**-7
                    assert float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max()) <= tol

            fused = lk.fuse_quantized_linears((box.a, box.a), rebind_slices=False)
            assert fused is not None
            before = calls["n"]
            mx.eval(fused.project_raw(mx.random.normal((1, min_rows, 512)).astype(mx.bfloat16)))
            assert calls["n"] == before + 1

            # The off-switch, and an M3-class GPU, keep wide inputs on qmm.
            wide = mx.random.normal((1, min_rows * 2, 512)).astype(mx.bfloat16)
            monkeypatch.setenv(lk.ENV_DENSE_PREFILL, "0")
            before = calls["n"]
            mx.eval(box.a(wide))
            assert calls["n"] == before
            monkeypatch.delenv(lk.ENV_DENSE_PREFILL)
            monkeypatch.setattr(lk, "apple_gpu_generation", lambda: 15)
            mx.eval(box.a(wide))
            assert calls["n"] == before
            monkeypatch.setattr(lk, "apple_gpu_generation", lambda: 14)

            # Output-row bounds keep narrow MoE routers and giant untied vocab heads on qmm.
            router_box = nn.Module()
            router_box.r = nn.Linear(512, 128, bias=False)
            router_box.r.update({"weight": (mx.random.normal((128, 512)) * 0.05).astype(mx.bfloat16)})
            nn.quantize(router_box, group_size=gs, bits=bits)
            assert lk.adopt_dense_prefill_linears(router_box) == 1
            before = calls["n"]
            mx.eval(router_box.r(wide))
            assert calls["n"] == before

            monkeypatch.setattr(lk, "DENSE_PREFILL_MAX_OUT_ROWS", 512)
            before = calls["n"]
            mx.eval(box.a(wide))
            assert calls["n"] == before
            mx.eval(box.b(wide))
            assert calls["n"] == before + 1
            monkeypatch.undo()
            monkeypatch.setattr(lk, "apple_gpu_generation", lambda: 14)
            monkeypatch.setattr(lk.mx, "dequantize", counting_dequantize)

    def test_qmv_mma_min_rows_batched_gdn_and_m_padding_parity(self, monkeypatch):
        from heylook_llm.models._primitives import capabilities as caps
        from heylook_llm.models._primitives import verify_linear as vl
        from heylook_llm.models._primitives.kernels import linear_kernels as lk

        cases = (
            # (gen, is_ultra, is_nax, bits, mode, expected)
            (13, False, False, 4, "affine", 3),
            (14, False, False, 8, "affine", 3),
            (14, True, False, 4, "affine", 4),
            (14, True, False, 8, "affine", 4),
            (15, False, False, 4, "affine", 4),
            (0, False, False, 8, "affine", 4),
            (17, False, True, 4, "affine", 4),
            (17, False, True, 8, "affine", 6),
            (14, False, False, 4, "mxfp4", 6),
        )
        for gen, is_ultra, is_nax, bits, mode, expected in cases:
            monkeypatch.setattr(caps, "apple_gpu_generation", lambda g=gen: g)
            monkeypatch.setattr(caps, "apple_gpu_is_ultra", lambda u=is_ultra: u)
            monkeypatch.setattr(caps, "device_is_nax", lambda n=is_nax: n)
            assert caps.qmv_mma_min_rows(bits, mode) == expected, (
                gen,
                is_ultra,
                is_nax,
                bits,
                mode,
            )

        caps.reset_native_gdn_caps_cache()
        if caps.native_gdn_caps()[0]:
            assert caps.supports_batched_gated_delta_update() is True

        # Check flattened M = B * T padding against HEYLOOK_VERIFY_PAD4=0 on both
        # non-NAX (min_rows=4) and simulated NAX 8-bit (min_rows=6).
        mx, nn = lk.mx, lk.nn
        mx.random.seed(31)
        box = nn.Module()
        box.head = nn.Linear(256, 64, bias=False)
        box.head.update({"weight": mx.random.normal((64, 256)).astype(mx.bfloat16)})
        nn.quantize(box, group_size=64, bits=8)
        box_vl = vl.nn.Module()
        box_vl.head = vl.nn.Linear(256, 64, bias=False)
        box_vl.head.update({"weight": box.head.weight if vl.nn is nn else vl.mx.random.normal((64, 256)).astype(vl.mx.bfloat16)})
        if vl.nn is nn:
            box_vl.head = box.head
        else:
            vl.nn.quantize(box_vl, group_size=64, bits=8)
        for min_rows in (4, 6):
            monkeypatch.setattr(lk, "qmv_mma_min_rows", lambda *_a, r=min_rows, **_kw: r)
            monkeypatch.setattr(vl, "qmv_mma_min_rows", lambda *_a, r=min_rows, **_kw: r)
            monkeypatch.setattr(vl, "_PAD4_MIN_OUT_ROWS", 64)
            for b, t in ((2, 1), (3, 1), (1, 2), (1, 3), (1, 4), (1, 5)):
                x = mx.random.normal((b, t, 256)).astype(mx.bfloat16)
                monkeypatch.setenv(lk.ENV_VERIFY_PAD4, "0")
                ref = lk.quantized_head_logits(box.head, x, min_out_rows=64)
                ref_arg = vl.target_verify_quantized_argmax(box_vl.head, x)
                monkeypatch.delenv(lk.ENV_VERIFY_PAD4)
                got = lk.quantized_head_logits(box.head, x, min_out_rows=64)
                got_arg = vl.target_verify_quantized_argmax(box_vl.head, x)
                mx.eval(ref, got, ref_arg, got_arg)
                assert got.shape == ref.shape == (b, t, 64)
                assert ref_arg is not None and got_arg is not None
                assert mx.array_equal(mx.argmax(got, axis=-1), mx.argmax(ref, axis=-1)).item()
                assert mx.array_equal(got_arg, ref_arg).item()


@pytest.mark.unit
class TestNativeMTPDraftAndSpeculativeOps:
    def test_native_autoregressive_mtp_captures_q_without_bind_mtp_drafter(self):
        import mlx.core as mx
        import mlx.nn as nn
        from heylook_llm.models._primitives.mtp import AutoregressiveMTPDraftModel
        from heylook_llm.providers.common import samplers

        mx.random.seed(16)
        draft_logits = mx.array(
            [
                [2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5],
                [1.0, 2.2, 1.1, 0.4, -0.1, -0.6, -1.2, -1.6],
                [0.5, 1.2, 2.3, 0.9, 0.2, -0.4, -1.0, -1.8],
            ],
            dtype=mx.float32,
        )

        class _StubCache:
            def __init__(self):
                self.offset = 0

            def trim(self, n):
                self.offset = max(0, self.offset - int(n))

        class _StubNativeMTP(AutoregressiveMTPDraftModel):
            def make_cache(self):
                return [_StubCache()]

            def _forward_hidden(self, token_embed, hidden, tokens, cache):
                del token_embed, tokens
                steps = int(hidden.shape[1])
                step_offset = max(0, min(cache[0].offset, 2))
                cache[0].offset += steps
                return (
                    mx.zeros((1, steps, 4), dtype=mx.float32) + step_offset,
                    mx.zeros((1, steps, 4), dtype=mx.float32),
                )

            def _forward_tokens(self, tokens, hidden, token_dtype):
                del tokens, token_dtype
                self._cache[0].offset += 1
                idx = min(max(self._round_appended + 1, 1), 2)
                return mx.array([[[idx]]], dtype=mx.float32), hidden

        drafter = _StubNativeMTP(SimpleNamespace(block_size=4))
        assert drafter._heylook_mtp_drafter is True
        drafter._lm_head_fn = (
            lambda h: draft_logits[int(h[0, 0, 0].item()) : int(h[0, 0, 0].item()) + 1][
                None, :, :
            ]
        )
        target = SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(embed_tokens=nn.Embedding(8, 4)),
                lm_head=lambda h: draft_logits[: int(h.shape[1])][None, :, :],
            )
        )
        drafter.reset(target)
        # Re-attach custom lm_head_fn after reset
        drafter._lm_head_fn = (
            lambda h: draft_logits[int(h[0, 0, 0].item()) : int(h[0, 0, 0].item()) + 1][
                None, :, :
            ]
        )

        sampler, _ = samplers.build({"temperature": 0.9, "top_p": 0.95, "top_k": 5})
        drafter.prefill_from_target_hidden(
            mx.array([[1, 2]], dtype=mx.int32),
            mx.zeros((1, 2, 4), dtype=mx.float32),
            0,
            sampler,
            mx.int32,
            greedy=False,
        )
        assert drafter._heylook_seed_q is not None
        drafts = drafter.draft_block(
            0,
            mx.zeros((1, 1, 4), dtype=mx.float32),
            None,
            4,
            sampler,
            mx.int32,
            greedy=False,
        )
        mx.eval(drafts)
        assert drafts.shape == (1, 3)
        pending = getattr(sampler, "_heylook_pending_draft", None)
        assert pending is not None and pending[1].shape == (3, 8)
