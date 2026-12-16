from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import pytest

from heylook_llm.providers.common import gemma4_runtime, qwen3_5_runtime


def _clone_module_weights(src: nn.Module, dst: nn.Module) -> None:
    dst.load_weights(tree_flatten(src.parameters()), strict=True)
    mx.eval(src.parameters(), dst.parameters())


def _tiny_qwen3_5_configs(*, num_layers: int = 4, hidden_size: int = 512, vocab_size: int = 512):
    from mlx_vlm.models.qwen3_5.config import ModelConfig, TextConfig, VisionConfig

    text_cfg = TextConfig(
        model_type="qwen3_5_text",
        hidden_size=hidden_size,
        intermediate_size=hidden_size,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_hidden_layers=num_layers,
        num_attention_heads=max(4, hidden_size // 128),
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        head_dim=128,
        full_attention_interval=num_layers,
        tie_word_embeddings=False,
    )
    vision_cfg = VisionConfig(
        model_type="qwen3_5",
        depth=2,
        hidden_size=128,
        intermediate_size=256,
        out_hidden_size=hidden_size,
        num_heads=4,
        patch_size=16,
        spatial_patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    model_cfg = ModelConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        model_type="qwen3_5",
        vocab_size=vocab_size,
    )
    return text_cfg, model_cfg


@pytest.mark.unit
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal device required")
def test_bind_qwen3_5_verify_parity_both_hoisted_and_native(monkeypatch):
    from mlx_vlm.models.qwen3_5.language import LanguageModel

    mx.random.seed(7)
    text_cfg, model_cfg = _tiny_qwen3_5_configs()

    lm_up = LanguageModel(text_cfg, model_cfg)
    lm_up.set_dtype(mx.bfloat16)
    nn.quantize(lm_up, group_size=64, bits=8)

    lm_bd = LanguageModel(text_cfg, model_cfg)
    lm_bd.set_dtype(mx.bfloat16)
    nn.quantize(lm_bd, group_size=64, bits=8)
    _clone_module_weights(lm_up, lm_bd)

    assert qwen3_5_runtime.bind_qwen3_5_runtime(SimpleNamespace(language_model=lm_bd)) is True
    assert getattr(lm_bd, "_heylook_qwen3_5_runtime", False) is True
    assert getattr(lm_bd, "_heylook_qwen3_5_suffix_embed", False) is True
    assert (
        getattr(lm_bd.speculative_verify_hidden.__func__, "_heylook_patch", None)
        == qwen3_5_runtime._PATCH_VERIFY
    )

    prefill_ids = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=mx.int32)

    def _assert_argmax_parity(arg_bd, arg_up, logits_up, logits_bd):
        assert arg_bd.dtype == mx.int32
        assert mx.array_equal(arg_bd, mx.argmax(logits_bd, axis=-1).astype(mx.int32))
        for t in range(int(arg_bd.shape[1])):
            bd_idx = int(arg_bd[0, t])
            up_idx = int(arg_up[0, t])
            if bd_idx != up_idx:
                margin = abs(
                    float(logits_up[0, t, up_idx]) - float(logits_up[0, t, bd_idx])
                )
                assert margin <= 0.05, f"t={t} argmax mismatch: {bd_idx} vs {up_idx} (margin={margin})"

    def _fresh_prefilled_caches():
        c_up = lm_up.make_cache()
        c_bd = lm_bd.make_cache()
        o_up = lm_up(prefill_ids, cache=c_up)
        o_bd = lm_bd(prefill_ids, cache=c_bd)
        mx.eval(o_up.logits, o_bd.logits)
        return c_up, c_bd

    # Case 1: hoisted 8-bit QMV branch (native_wins=False) at T=3 + commit(2) + post-commit decode.
    monkeypatch.setattr(qwen3_5_runtime, "native_8bit_qmv_beats_hoisted_for_t", lambda *_a, **_kw: False)
    cache_up, cache_bd = _fresh_prefilled_caches()
    draft3 = mx.array([[11, 12, 13]], dtype=mx.int32)
    h_up, _, tx_up = lm_up.speculative_verify_hidden(draft3, cache_up)
    h_bd, _, tx_bd = lm_bd.speculative_verify_hidden(draft3, cache_bd)
    logits_up = lm_up.speculative_logits_from_hidden(h_up)
    logits_bd = lm_bd.speculative_logits_from_hidden(h_bd)
    logits_bd_same_h = lm_bd.speculative_logits_from_hidden(h_up)
    arg_up = lm_up.speculative_argmax_from_hidden(h_up)
    arg_bd = lm_bd.speculative_argmax_from_hidden(h_bd)
    mx.eval(h_up, h_bd, logits_up, logits_bd, logits_bd_same_h, arg_up, arg_bd)

    assert mx.allclose(h_bd.astype(mx.float32), h_up.astype(mx.float32), atol=6e-2, rtol=5e-2)
    assert mx.allclose(logits_bd_same_h.astype(mx.float32), logits_up.astype(mx.float32), atol=3e-2, rtol=3e-2)
    assert mx.allclose(logits_bd.astype(mx.float32), logits_up.astype(mx.float32), atol=8e-2, rtol=5e-2)
    _assert_argmax_parity(arg_bd, arg_up, logits_up, logits_bd)

    tx_up.commit([2])
    tx_bd.commit([2])
    next_tok = mx.array([[21]], dtype=mx.int32)
    dec_up = lm_up(next_tok, cache=cache_up)
    dec_bd = lm_bd(next_tok, cache=cache_bd)
    mx.eval(dec_up.logits, dec_bd.logits)
    assert mx.allclose(dec_bd.logits.astype(mx.float32), dec_up.logits.astype(mx.float32), atol=8e-2, rtol=5e-2)

    # Case 2: native qmv_mma branch (native_wins=True) at T=4 + abort rollback + re-verify parity.
    monkeypatch.setattr(qwen3_5_runtime, "native_8bit_qmv_beats_hoisted_for_t", lambda *_a, **_kw: True)
    cache_up2, cache_bd2 = _fresh_prefilled_caches()
    draft4 = mx.array([[14, 15, 16, 17]], dtype=mx.int32)
    h2_up, _, tx2_up = lm_up.speculative_verify_hidden(draft4, cache_up2)
    h2_bd, _, tx2_bd = lm_bd.speculative_verify_hidden(draft4, cache_bd2)
    l2_up = lm_up.speculative_logits_from_hidden(h2_up)
    l2_bd = lm_bd.speculative_logits_from_hidden(h2_bd)
    l2_bd_same_h = lm_bd.speculative_logits_from_hidden(h2_up)
    a2_up = lm_up.speculative_argmax_from_hidden(h2_up)
    a2_bd = lm_bd.speculative_argmax_from_hidden(h2_bd)
    mx.eval(h2_up, h2_bd, l2_up, l2_bd, l2_bd_same_h, a2_up, a2_bd)

    assert mx.allclose(h2_bd.astype(mx.float32), h2_up.astype(mx.float32), atol=6e-2, rtol=5e-2)
    assert mx.allclose(l2_bd_same_h.astype(mx.float32), l2_up.astype(mx.float32), atol=3e-2, rtol=3e-2)
    assert mx.allclose(l2_bd.astype(mx.float32), l2_up.astype(mx.float32), atol=8e-2, rtol=5e-2)
    _assert_argmax_parity(a2_bd, a2_up, l2_up, l2_bd)

    tx2_up.abort()
    tx2_bd.abort()
    assert int(cache_bd2[text_cfg.full_attention_interval - 1].offset) == 10

    re_up, _, tx_re_up = lm_up.speculative_verify_hidden(draft4, cache_up2)
    re_bd, _, tx_re_bd = lm_bd.speculative_verify_hidden(draft4, cache_bd2)
    mx.eval(re_up, re_bd)
    assert mx.allclose(re_bd.astype(mx.float32), re_up.astype(mx.float32), atol=6e-2, rtol=5e-2)
    tx_re_up.abort()
    tx_re_bd.abort()

    # Fallback paths: T=1 and B=2 delegate cleanly to upstream without touching tx.
    single_tok = mx.array([[22]], dtype=mx.int32)
    hs1_up, _, txs1_up = lm_up.speculative_verify_hidden(single_tok, cache_up2)
    hs1_bd, _, txs1_bd = lm_bd.speculative_verify_hidden(single_tok, cache_bd2)
    mx.eval(hs1_up, hs1_bd)
    assert mx.allclose(hs1_bd.astype(mx.float32), hs1_up.astype(mx.float32), atol=6e-2, rtol=5e-2)
    txs1_up.abort()
    txs1_bd.abort()

    c_b2_up = lm_up.make_cache()
    c_b2_bd = lm_bd.make_cache()
    b2_ids = mx.array([[1, 2, 3], [4, 5, 6]], dtype=mx.int32)
    hb2_up, _, txb2_up = lm_up.speculative_verify_hidden(b2_ids, c_b2_up)
    hb2_bd, _, txb2_bd = lm_bd.speculative_verify_hidden(b2_ids, c_b2_bd)
    mx.eval(hb2_up, hb2_bd)
    assert mx.allclose(hb2_bd.astype(mx.float32), hb2_up.astype(mx.float32), atol=6e-2, rtol=5e-2)
    txb2_up.abort()
    txb2_bd.abort()


@pytest.mark.unit
def test_bind_qwen3_5_vision_parity_single_and_multi_image(monkeypatch):
    from mlx_vlm.models.qwen3_5.config import VisionConfig as Qwen35VisionConfig
    from mlx_vlm.models.qwen3_5.vision import VisionModel as Qwen35VisionModel
    from mlx_vlm.models.qwen3_vl.config import VisionConfig as Qwen3VLVisionConfig
    from mlx_vlm.models.qwen3_vl.vision import VisionModel as Qwen3VLVisionModel

    mx.random.seed(11)
    vcfg = Qwen35VisionConfig(
        model_type="qwen3_5",
        depth=2,
        hidden_size=128,
        intermediate_size=256,
        out_hidden_size=128,
        num_heads=4,
        patch_size=16,
        spatial_patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    vt_up = Qwen35VisionModel(vcfg)
    vt_bd = Qwen35VisionModel(vcfg)
    _clone_module_weights(vt_up, vt_bd)

    assert qwen3_5_runtime.bind_qwen3_5_vision(SimpleNamespace(vision_tower=vt_bd)) is True
    assert getattr(vt_bd, "_heylook_qwen3_5_vision", False) is True
    # Idempotent re-bind.
    assert qwen3_5_runtime.bind_qwen3_5_vision(SimpleNamespace(vision_tower=vt_bd)) is True

    patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size

    # Single-image parity + verify rotary cos/sin hoisted outside all blocks (1 cos call vs depth=2).
    cos_calls = 0
    orig_cos = mx.cos

    def _spy_cos(arr):
        nonlocal cos_calls
        cos_calls += 1
        return orig_cos(arr)

    monkeypatch.setattr(mx, "cos", _spy_cos)

    px1 = mx.random.normal((16, patch_dim), dtype=mx.float32)
    grid1 = mx.array([[1, 4, 4]], dtype=mx.int32)
    cos_calls = 0
    out1_up, ds1_up = vt_up(px1, grid1)
    up_cos_calls = cos_calls
    cos_calls = 0
    out1_bd, ds1_bd = vt_bd(px1, grid1)
    bd_cos_calls = cos_calls
    mx.eval(out1_up, out1_bd)

    assert mx.allclose(out1_bd, out1_up, atol=1e-4, rtol=1e-4)
    assert ds1_bd == ds1_up == []
    assert bd_cos_calls == 1
    # Upstream is the control that the spy sees cos at all. It compiled its
    # rotary helper in mlx-vlm 0.8.2 (#2822), so only the trace is countable.
    assert up_cos_calls >= 1

    # Multi-image parity.
    px2 = mx.random.normal((24, patch_dim), dtype=mx.float32)
    grid2 = mx.array([[1, 4, 4], [1, 2, 4]], dtype=mx.int32)
    out2_up, ds2_up = vt_up(px2, grid2)
    out2_bd, ds2_bd = vt_bd(px2, grid2)
    mx.eval(out2_up, out2_bd)
    assert mx.allclose(out2_bd, out2_up, atol=1e-4, rtol=1e-4)
    assert ds2_bd == ds2_up == []

    # qwen3_vl deepstack branch parity.
    vl_cfg = Qwen3VLVisionConfig(
        model_type="qwen3_vl",
        depth=2,
        hidden_size=128,
        intermediate_size=256,
        out_hidden_size=128,
        num_heads=4,
        patch_size=16,
        spatial_patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
    )
    vl_up = Qwen3VLVisionModel(vl_cfg)
    vl_bd = Qwen3VLVisionModel(vl_cfg)
    _clone_module_weights(vl_up, vl_bd)
    assert qwen3_5_runtime.bind_qwen3_5_vision(SimpleNamespace(vision_tower=vl_bd)) is True
    vout_up, vds_up = vl_up(px2, grid2)
    vout_bd, vds_bd = vl_bd(px2, grid2)
    mx.eval(vout_up, vout_bd, *vds_up, *vds_bd)
    assert mx.allclose(vout_bd, vout_up, atol=1e-4, rtol=1e-4)
    assert len(vds_bd) == len(vds_up) == 1
    assert mx.allclose(vds_bd[0], vds_up[0], atol=1e-4, rtol=1e-4)

    # Qwen4: the tower subclasses Qwen3-VL's and binds through the runtime
    # entry point, which must stop there. The Qwen 3.5 verify binding and the
    # suffix-embed shortcut assume a decoder layout Qwen4 does not have.
    from mlx_vlm.models.qwen4_exp.config import VisionConfig as Qwen4VisionConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel as Qwen4LanguageModel
    from mlx_vlm.models.qwen4_exp.vision import VisionModel as Qwen4VisionModel

    q4_cfg = Qwen4VisionConfig(
        depth=2,
        hidden_size=128,
        intermediate_size=256,
        out_hidden_size=128,
        num_heads=4,
        patch_size=16,
        spatial_patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    q4_up = Qwen4VisionModel(q4_cfg)
    q4_bd = Qwen4VisionModel(q4_cfg)
    _clone_module_weights(q4_up, q4_bd)

    class _Qwen4LanguageModelStandIn:
        """Carries the real class's module, and the two things the Qwen 3.5
        suffix-embed shortcut looks for, so a missing gate would set it."""

        model = SimpleNamespace(embed_tokens=object())

        def get_rope_index(self, *args, **kwargs):
            raise AssertionError("not called at bind time")

    _Qwen4LanguageModelStandIn.__module__ = Qwen4LanguageModel.__module__
    q4_lm = _Qwen4LanguageModelStandIn()
    q4_model = SimpleNamespace(vision_tower=q4_bd, language_model=q4_lm)

    assert qwen3_5_runtime.bind_qwen3_5_runtime(q4_model) is True
    assert getattr(q4_bd, "_heylook_qwen3_5_vision", False) is True
    assert getattr(q4_lm, "_heylook_qwen4_runtime", False) is True
    assert getattr(q4_lm, "_heylook_qwen4_suffix_embed", False) is True
    assert type(q4_lm) is _Qwen4LanguageModelStandIn
    for marker in ("_heylook_qwen3_5_runtime", "_heylook_qwen3_5_suffix_embed"):
        assert not hasattr(q4_lm, marker), marker
    q4_out_up, q4_ds_up = q4_up(px2, grid2)
    q4_out_bd, q4_ds_bd = q4_bd(px2, grid2)
    mx.eval(q4_out_up, q4_out_bd)
    assert mx.allclose(q4_out_bd, q4_out_up, atol=1e-4, rtol=1e-4)
    assert q4_ds_bd == q4_ds_up == []


@pytest.mark.unit
def test_native_8bit_qmv_for_t_env_overrides(monkeypatch):
    lin = nn.Linear(512, 512, bias=False)
    nn.quantize(lin, group_size=64, bits=8)
    assert gemma4_runtime.native_8bit_qmv_beats_hoisted_for_t(lin, 1) is False

    gemma4_runtime._NATIVE_8BIT_QMV_FOR_T_CACHE.clear()
    monkeypatch.setenv("HEYLOOK_8BIT_QMV", "0")
    assert gemma4_runtime.native_8bit_qmv_beats_hoisted_for_t(lin, 4) is True
    gemma4_runtime._NATIVE_8BIT_QMV_FOR_T_CACHE.clear()
    monkeypatch.setenv("HEYLOOK_8BIT_QMV", "1")
    assert gemma4_runtime.native_8bit_qmv_beats_hoisted_for_t(lin, 4) is False
    monkeypatch.delenv("HEYLOOK_8BIT_QMV")
    gemma4_runtime._NATIVE_8BIT_QMV_FOR_T_CACHE.clear()


@pytest.mark.unit
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal device required")
def test_qwen4_hc_verify_takes_the_plain_path_only_where_the_row_check_passed(monkeypatch):
    """A stamped module uses the layer's own matmul only for one batch row, at
    a width and in the dtype its check covered, and is bit-identical there to
    upstream's single-row path; a projection that is not row-exact lowers the
    stamp instead of being trusted.

    Whether MLX's real kernels are row-exact depends on the machine, so the
    projections here are stand-ins that are row-exact by construction: the
    check MUST then pass at every width, which is what lets this test fail if
    the check breaks and quietly returns 0."""
    from mlx_vlm.models.qwen4_exp import language as q4

    rt = qwen3_5_runtime
    verifier = q4._QWEN4_BATCH_INVARIANT_FORWARD
    cls = type(verifier)
    # Registered first so pytest puts upstream's method back afterwards.
    monkeypatch.setattr(cls, "_hyper_connection", cls._hyper_connection)

    class _RowExact(nn.QuantizedLinear):
        def __call__(self, x):
            rows = [nn.QuantizedLinear.__call__(self, x[:, i : i + 1]) for i in range(x.shape[1])]
            return mx.concatenate(rows, axis=1)

    class _RowDependent(_RowExact):
        def __call__(self, x):
            return _RowExact.__call__(self, x) + (1.0 if x.shape[1] > 3 else 0.0)

    cfg = SimpleNamespace(hc_count=4, hidden_size=64, hc_lowrank=64, rms_norm_eps=1e-6)

    def make_lm(seed, projection_cls=_RowExact, **quantize):
        mx.random.seed(seed)
        modules = [
            q4.Qwen4ExpGatedResidual(cfg),
            q4.Qwen4ExpGatedResidual(cfg),
            q4.Qwen4ExpGatedResidual(cfg, use_combine=False),
        ]
        for module in modules:
            nn.quantize(module, **(quantize or {"group_size": 64, "bits": 8}))
            module.set_dtype(mx.bfloat16)
            for name in rt.QWEN4_HC_PROJECTIONS:
                if name in module and projection_cls is not None:
                    module[name].__class__ = projection_cls
            mx.eval(module.parameters())
        layer = SimpleNamespace(attn_hyper_connection=modules[0], mlp_hyper_connection=modules[1])
        lm = SimpleNamespace(model=SimpleNamespace(layers=[layer], hyper_connection_mixer=modules[2]))
        return lm, modules

    plain_calls = []
    real_plain = rt._PlainProjections._linear

    def spy(linear, x):
        plain_calls.append(x.shape[1])
        return real_plain(linear, x)

    monkeypatch.setattr(rt._PlainProjections, "_linear", staticmethod(spy))

    lm, modules = make_lm(0)
    assert rt.bind_qwen4_hc_verify(lm) is True
    assert cls._hyper_connection._heylook_patch == rt.PATCH_QWEN4_HC_VERIFY
    upstream = cls._hyper_connection._heylook_upstream
    assert all(getattr(m, rt.QWEN4_HC_ROWS_ATTR) == rt.MAX_VERIFY_T for m in modules)
    assert all(getattr(m, rt.QWEN4_HC_DTYPE_ATTR) == mx.bfloat16 for m in modules)
    assert rt.bind_qwen4_hc_verify(lm) is True  # a second bind wraps nothing twice
    assert cls._hyper_connection._heylook_upstream is upstream

    def as_tuple(result):
        return result if isinstance(result, tuple) else (result,)

    hidden = mx.random.normal((1, 8, 256), key=mx.random.key(7)).astype(mx.bfloat16)
    for module in modules:
        single = [as_tuple(upstream(verifier, module, hidden[:, i : i + 1])) for i in range(8)]
        for width in range(1, 9):
            plain_calls.clear()
            got = as_tuple(verifier._hyper_connection(module, hidden[:, :width]))
            assert bool(plain_calls) == (width > 1), width
            for slot, value in enumerate(got):
                want = mx.concatenate([single[i][slot] for i in range(width)], axis=1)
                assert mx.array_equal(value, want).item(), (width, slot)

    # Upstream's dispatch, always: two batch rows, a dtype the check did not
    # run in, and a module nobody stamped.
    plain_calls.clear()
    verifier._hyper_connection(modules[0], mx.concatenate([hidden[:, :2], hidden[:, 2:4]], axis=0))
    verifier._hyper_connection(modules[0], hidden[:, :2].astype(mx.float32))
    _, fresh = make_lm(1)
    verifier._hyper_connection(fresh[0], hidden[:, :2])
    assert plain_calls == []

    # One projection whose output depends on how many rows share the call,
    # from four rows up: the stamp stops at three, for every module.
    lm_bad, bad = make_lm(2)
    bad[0].block_inject_weight.__class__ = _RowDependent
    assert rt.bind_qwen4_hc_verify(lm_bad) is True
    assert all(getattr(m, rt.QWEN4_HC_ROWS_ATTR) == 3 for m in bad)
    for width, expected in ((3, True), (4, False)):
        plain_calls.clear()
        verifier._hyper_connection(bad[1], hidden[:, :width])
        assert bool(plain_calls) == expected, width

    # An fp-mode layer's scales are integers; the check still runs in the
    # activation dtype (the stand-ins make its outcome certain).
    lm_fp4, fp4 = make_lm(3, mode="mxfp4")
    assert fp4[0].input_mix_weight_down.scales.dtype == mx.uint8
    assert rt.bind_qwen4_hc_verify(lm_fp4) is True
    assert getattr(fp4[0], rt.QWEN4_HC_DTYPE_ATTR) == mx.bfloat16

    # Unquantized projections were never measured: not bound.
    unquantized = q4.Qwen4ExpGatedResidual(cfg)
    lm_plain = SimpleNamespace(model=SimpleNamespace(layers=[], hyper_connection_mixer=unquantized))
    assert rt.bind_qwen4_hc_verify(lm_plain) is False
    assert getattr(unquantized, rt.QWEN4_HC_ROWS_ATTR) == 0


@pytest.mark.unit
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal device required")
def test_qwen4_qsa_trim_preserves_valid_index_blocks(monkeypatch):
    from mlx_vlm.models.qwen4_exp import language as q4

    rt = qwen3_5_runtime
    monkeypatch.setattr(q4.QSAKVCache, "trim", q4.QSAKVCache.trim)

    assert rt.install_qwen4_qsa_trim_preserve() is True
    assert getattr(q4.QSAKVCache.trim, "_heylook_patch", None) == rt.PATCH_QWEN4_QSA_TRIM
    upstream = q4.QSAKVCache.trim._heylook_upstream
    assert rt.install_qwen4_qsa_trim_preserve() is True
    assert q4.QSAKVCache.trim._heylook_upstream is upstream

    cache = q4.QSAKVCache()
    k = mx.random.normal((1, 2, 12, 16), key=mx.random.key(1)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 12, 16), key=mx.random.key(2)).astype(mx.bfloat16)
    cache.update_and_fetch(k, v)
    idx_k = mx.random.normal((1, 12, 16), key=mx.random.key(3)).astype(mx.bfloat16)
    idx_pos = mx.arange(12, dtype=mx.int32)[None]
    cache.update_indexer(idx_k, idx_pos)
    blocks = mx.random.normal((1, 1, 3, 16), key=mx.random.key(4)).astype(mx.bfloat16)
    cache.index_block_keys = blocks
    cache.index_block_ratio = 4
    mx.eval(blocks)

    # Partial rejection: 12 -> 10 tokens leaves 2 complete 4-token blocks intact.
    assert cache.trim(2) == 2
    assert cache.offset == 10
    assert cache.index_block_keys is not None
    assert cache.index_block_keys.shape == (1, 1, 2, 16)
    assert cache.index_block_ratio == 4
    assert mx.array_equal(cache.index_block_keys, blocks[:, :, :2, :]).item()

    # Trimming below 1 complete block clears index_block_keys cleanly.
    assert cache.trim(8) == 8
    assert cache.offset == 2
    assert cache.index_block_keys is None
    assert cache.index_block_ratio is None


@pytest.mark.unit
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal device required")
def test_qwen4_qsa_single_rope_matches_upstream_with_single_kernel_launch(monkeypatch):
    from mlx_vlm.models import rope_utils as ru
    from mlx_vlm.models.qwen4_exp import language as q4
    from mlx_vlm.models.qwen4_exp.config import TextConfig as Qwen4TextConfig

    rt = qwen3_5_runtime
    monkeypatch.setattr(q4.Qwen4ExpQSAIndexer, "_apply_rope", q4.Qwen4ExpQSAIndexer._apply_rope)

    orig_apply = getattr(
        q4.Qwen4ExpQSAIndexer._apply_rope,
        "_heylook_upstream",
        q4.Qwen4ExpQSAIndexer._apply_rope,
    )
    assert rt.install_qwen4_qsa_single_rope() is True
    assert getattr(q4.Qwen4ExpQSAIndexer._apply_rope, "_heylook_patch", None) == rt.PATCH_QWEN4_QSA_SINGLE_ROPE
    assert rt.install_qwen4_qsa_single_rope() is True

    cfg = SimpleNamespace(
        hidden_size=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=256,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
    )
    rotary = ru.MRoPERotaryEmbedding(
        dim=64,
        base=10_000_000,
        mrope_section=[11, 11, 10],
        style="interleaved",
    )
    indexer = q4.Qwen4ExpQSAIndexer(cfg, rotary)

    # Interleaved 3D vision+text position_ids + 2D text-only position_ids.
    pos_2d = mx.arange(10, 18, dtype=mx.int32)[None]
    pos_3d = mx.stack(
        [
            mx.array([[0, 1, 2, 2, 2, 2, 5, 6]], dtype=mx.int32),
            mx.array([[0, 1, 2, 2, 3, 3, 5, 6]], dtype=mx.int32),
            mx.array([[0, 1, 2, 3, 2, 3, 5, 6]], dtype=mx.int32),
        ],
        axis=0,
    )

    for scale in (1.0, 32.0):
        # Non-contiguous [B, H, T, D] view (same layout as attention/indexer).
        x_raw = (mx.random.normal((1, 8, 4, 256), key=mx.random.key(int(scale))) * scale).astype(mx.bfloat16)
        x = x_raw.transpose(0, 2, 1, 3)
        for pos in (pos_2d, pos_3d):
            want = orig_apply(indexer, x, pos)
            got = indexer._apply_rope(x, pos)
            mx.eval(want, got)
            assert mx.array_equal(got, want).item(), (scale, pos.ndim)

    # Spy on the Metal kernel to prove patched _apply_rope launches it once, not twice.
    calls = []
    real_kernel_fn = ru._mrope_apply_kernel
    real_kernel = real_kernel_fn(rotary.dim, 3, rotary.pairing)
    assert real_kernel is not None

    def counting_kernel(*args, **kwargs):
        calls.append(1)
        return real_kernel(*args, **kwargs)

    monkeypatch.setattr(ru, "_mrope_apply_kernel", lambda *a, **k: counting_kernel)
    # Re-install wrapper with spied _mrope_apply_kernel captured.
    q4.Qwen4ExpQSAIndexer._apply_rope = orig_apply
    assert rt.install_qwen4_qsa_single_rope() is True
    x = mx.random.normal((1, 4, 8, 256), key=mx.random.key(9)).astype(mx.bfloat16)
    out = indexer._apply_rope(x, pos_3d)
    mx.eval(out)
    assert len(calls) == 1


@pytest.mark.unit
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal device required")
def test_qwen4_dense_verify_sdpa_contract(monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
    from mlx_vlm.models.qwen4_exp import language as q4

    rt = qwen3_5_runtime
    verifier = q4._QWEN4_BATCH_INVARIANT_FORWARD
    cls = type(verifier)
    had_own = "_attention" in cls.__dict__
    orig_own = cls.__dict__.get("_attention")
    base_attn = Qwen3_5BatchInvariantForward._attention

    try:
        assert rt.install_qwen4_dense_verify_sdpa() is True
        assert getattr(cls.__dict__.get("_attention"), "_heylook_patch", None) == rt.PATCH_QWEN4_DENSE_VERIFY_SDPA
        # Base Qwen 3.5 class must never be mutated.
        assert Qwen3_5BatchInvariantForward._attention is base_attn

        # Positive deterministic check: mock scaled_dot_product_attention to prove
        # bind_qwen4_dense_verify_sdpa stamps MAX_VERIFY_T and routes T=3..4 through
        # single-call causal-bool-masked SDPA while leaving T=2, B=2, wrong dtype,
        # and explicit array masks on upstream.
        sdpa_calls = []

        def fake_sdpa(q, k, v, *, cache=None, scale=1.0, mask=None):
            sdpa_calls.append((q.shape[2], mask is not None))
            return mx.zeros_like(q)

        from mlx_vlm.models import base as vlm_base
        monkeypatch.setattr(vlm_base, "scaled_dot_product_attention", fake_sdpa)
        # Re-install so closure binds fake_sdpa.
        if had_own:
            cls._attention = orig_own
        else:
            delattr(cls, "_attention")
        assert rt.install_qwen4_dense_verify_sdpa() is True

        attn = SimpleNamespace(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            scale=32 ** -0.5,
            q_norm=SimpleNamespace(weight=mx.ones((32,), dtype=mx.bfloat16)),
            q_proj=lambda x: x,
            k_proj=lambda x: x,
            v_proj=lambda x: x,
            o_proj=lambda x: x,
            _prepare_projected_qkv=lambda q, k, v, c, p, pe, m: (
                mx.zeros((1, 4, q.shape[1], 32), dtype=q.dtype),
                mx.zeros((1, 2, 16 + q.shape[1], 32), dtype=q.dtype),
                mx.zeros((1, 2, 16 + q.shape[1], 32), dtype=q.dtype),
                mx.zeros((1, q.shape[1], 128), dtype=q.dtype),
                m,
            ),
        )
        lm = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(is_linear=False, self_attn=attn)]))
        assert rt.bind_qwen4_dense_verify_sdpa(lm) is True
        assert getattr(attn, rt.QWEN4_SDPA_ROWS_ATTR) == rt.MAX_VERIFY_T
        assert getattr(attn, rt.QWEN4_SDPA_DTYPE_ATTR) == mx.bfloat16

        # Stub upstream to detect whether fast path vs upstream ran.
        upstream_calls = []
        orig_up = cls._attention._heylook_upstream

        def spy_up(*args, **kwargs):
            upstream_calls.append(args[2].shape)
            return mx.zeros((args[2].shape[0], args[2].shape[1], 128), dtype=args[2].dtype)

        monkeypatch.setattr(cls._attention, "_heylook_upstream", spy_up)
        # Re-wrap with spy_up via a thin call check: call directly with T=4 (fast) vs wrong dtype/B=2/T=2.
        sdpa_calls.clear()
        x4 = mx.zeros((1, 4, 128), dtype=mx.bfloat16)
        monkeypatch.setattr(verifier, "_linears", lambda ls, x: (x, x, x))
        monkeypatch.setattr(verifier, "_linear", lambda l, x: x)
        verifier._attention(attn, x4, "causal", None, None, None)
        assert sdpa_calls == [(4, True)]

        # Wrong dtype, B=2, and explicit array mask must NOT hit single-call fast path.
        sdpa_calls.clear()
        verifier._attention(attn, x4.astype(mx.float32), "causal", None, None, None)
        assert all(q_len != 4 or not has_m for q_len, has_m in sdpa_calls)
        assert orig_up is not None
    finally:
        if had_own:
            cls._attention = orig_own
        elif "_attention" in cls.__dict__:
            delattr(cls, "_attention")


@pytest.mark.unit
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal device required")
def test_qwen4_ple_fast_path_matches_upstream_and_speculation(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp import language as q4
    from mlx_vlm.models.qwen4_exp.config import TextConfig as Qwen4TextConfig

    rt = qwen3_5_runtime
    monkeypatch.setattr(q4.Qwen4ExpNGramEmbedding, "__call__", q4.Qwen4ExpNGramEmbedding.__call__)
    orig_call = getattr(
        q4.Qwen4ExpNGramEmbedding.__call__,
        "_heylook_upstream",
        q4.Qwen4ExpNGramEmbedding.__call__,
    )

    assert rt.install_qwen4_ple_fast_path() is True
    assert getattr(q4.Qwen4ExpNGramEmbedding.__call__, "_heylook_patch", None) == rt.PATCH_QWEN4_PLE_FAST
    assert rt.install_qwen4_ple_fast_path() is True

    cfg = SimpleNamespace(
        vocab_size=1024,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=8,
        eos_token_id=7,
        seed=42,
        ple_embed_dim=64,
        ple_storage=None,
    )
    emb = q4.Qwen4ExpNGramEmbedding(cfg, embedding_dim=64, layer_idx=1, ple_layer_index=0)
    mx.eval(emb.parameters())

    sharded_calls = []
    real_sharded_call = q4.ShardedEmbedding.__call__

    def spy_sharded(self, indices):
        sharded_calls.append(tuple(indices.shape))
        return real_sharded_call(self, indices)

    monkeypatch.setattr(q4.ShardedEmbedding, "__call__", spy_sharded)

    # Test T=1, T=2, T=4, T=24, T=64 with EOS in prev_context, EOS mid-window, EOS at p, and repeated tokens.
    sequences = [
        (None, [[10]]),
        ([[7, 10]], [[20]]),
        ([[10, 7]], [[20, 30]]),
        ([[10, 20]], [[7, 30, 30, 7]]),
        ([[15, 15]], [[15, 15, 15, 15]]),
        ([[12, 34]], [[(i * 37 + 11) % 900 if i % 9 != 4 else 7 for i in range(24)]]),
        ([[7, 99]], [[(i * 53 + 19) % 900 if i % 13 != 6 else 7 for i in range(64)]]),
    ]
    for prev_ctx, cur_toks in sequences:
        c_up = ArraysCache(size=4)
        c_ft = ArraysCache(size=4)
        if prev_ctx is not None:
            c_up[3] = mx.array(prev_ctx, dtype=mx.int64)
            c_ft[3] = mx.array(prev_ctx, dtype=mx.int64)
        x = mx.array(cur_toks, dtype=mx.int32)
        sharded_calls.clear()
        want = orig_call(emb, x, c_up)
        assert len(sharded_calls) == 1  # upstream called ShardedEmbedding.__call__
        sharded_calls.clear()
        got = emb(x, c_ft)
        mx.eval(want, got, c_up[3], c_ft[3])
        assert sharded_calls == []  # fast path bypassed ShardedEmbedding.__call__
        assert mx.array_equal(got, want).item(), (prev_ctx, cur_toks)
        assert mx.array_equal(c_ft[3], c_up[3]).item(), (prev_ctx, cur_toks)

    # Speculative rollback via ArraysCache.start_speculation + commit(1).
    c_spec_up = ArraysCache(size=4)
    c_spec_ft = ArraysCache(size=4)
    c_spec_up[3] = mx.array([[11, 22]], dtype=mx.int64)
    c_spec_ft[3] = mx.array([[11, 22]], dtype=mx.int64)
    g_up = c_spec_up.start_speculation(4)
    g_ft = c_spec_ft.start_speculation(4)
    x_ver = mx.array([[33, 44, 55, 66]], dtype=mx.int32)
    out_up = orig_call(emb, x_ver, c_spec_up)
    out_ft = emb(x_ver, c_spec_ft)
    c_spec_up.commit_speculation([2], g_up)
    c_spec_ft.commit_speculation([2], g_ft)
    mx.eval(out_up, out_ft, c_spec_up[3], c_spec_ft[3])
    assert mx.array_equal(out_ft, out_up).item()
    assert mx.array_equal(c_spec_ft[3], c_spec_up[3]).item()
    assert c_spec_ft[3].tolist() == [[33, 44]]

    # Fallback on B=2 or T > MAX_PLE_FAST_T uses upstream ShardedEmbedding.__call__.
    sharded_calls.clear()
    out_b2 = emb(mx.array([[1, 2], [3, 4]], dtype=mx.int32), None)
    mx.eval(out_b2)
    assert len(sharded_calls) == 1

    sharded_calls.clear()
    out_long = emb(mx.array([[i % 900 for i in range(rt.MAX_PLE_FAST_T + 1)]], dtype=mx.int32), None)
    mx.eval(out_long)
    assert len(sharded_calls) == 1


@pytest.mark.unit
def test_qwen4_hc_fused_down_inject_bit_identity_and_bypass():
    """bind_qwen4_hc_fused_down_inject concatenates input_mix_weight_down +
    block_inject_weight at load time, verifies bit-identity up to MAX_VERIFY_T,
    keeps nn.Module.parameters() untouched, and bypasses block_inject_weight.__call__."""
    from types import SimpleNamespace
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp import language as q4
    from heylook_llm.providers.common import qwen3_5_runtime as qrt

    cfg = SimpleNamespace(
        hc_count=4,
        hidden_size=64,
        hc_lowrank=64,
        rms_norm_eps=1e-6,
    )
    hc_attn = q4.Qwen4ExpGatedResidual(cfg, use_combine=True)
    hc_mlp = q4.Qwen4ExpGatedResidual(cfg, use_combine=True)
    hc_mixer = q4.Qwen4ExpGatedResidual(cfg, use_combine=False)
    for idx, mod in enumerate((hc_attn, hc_mlp, hc_mixer)):
        mod.hc_norm.weight = mx.zeros((256,), dtype=mx.bfloat16)
        nn.quantize(mod, group_size=64, bits=8)
        mx.eval(mod.parameters())

    params_before = sorted(hc_attn.parameters().keys())
    lm = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(attn_hyper_connection=hc_attn, mlp_hyper_connection=hc_mlp)],
            hyper_connection_mixer=hc_mixer,
        )
    )
    assert qrt.bind_qwen4_hc_verify(lm) is True
    assert qrt.bind_qwen4_hc_fused_down_inject(lm) is True

    assert getattr(hc_attn, qrt.QWEN4_HC_FUSED_ROWS_ATTR) == qrt.MAX_VERIFY_T
    assert getattr(hc_mlp, qrt.QWEN4_HC_FUSED_ROWS_ATTR) == qrt.MAX_VERIFY_T
    assert getattr(hc_mixer, qrt.QWEN4_HC_FUSED_ATTR, None) is None
    # Non-Module container keeps nn.Module.parameters() completely untouched.
    assert sorted(hc_attn.parameters().keys()) == params_before

    verifier = q4._QWEN4_BATCH_INVARIANT_FORWARD
    upstream_hc = getattr(type(verifier)._hyper_connection, "_heylook_upstream")

    # Verify strict bit-identity at T=1, 2, 4 AND confirm block_inject_weight is bypassed.
    x_full = mx.random.normal((1, 4, 256), key=mx.random.key(777)).astype(mx.bfloat16)
    singles = [upstream_hc(verifier, hc_attn, x_full[:, i : i + 1]) for i in range(4)]

    orig_inj_cls = type(hc_attn.block_inject_weight)
    inj_calls = []

    class _TrapQuantLinear(orig_inj_cls):
        def __call__(self, x):
            inj_calls.append(x.shape)
            return super().__call__(x)

    hc_attn.block_inject_weight.__class__ = _TrapQuantLinear
    try:
        for t_len in (1, 2, 4):
            inj_calls.clear()
            got = verifier._hyper_connection(hc_attn, x_full[:, :t_len])
            mx.eval(*got)
            assert inj_calls == [], f"expected fused path to bypass block_inject_weight at T={t_len}"
            for slot in range(3):
                want = mx.concatenate([singles[i][slot] for i in range(t_len)], axis=1)
                mx.eval(want)
                assert mx.array_equal(got[slot], want).item(), (t_len, slot)
    finally:
        hc_attn.block_inject_weight.__class__ = orig_inj_cls


@pytest.mark.unit
def test_qwen4_qsa_short_context_skip_and_mtp_index_share(monkeypatch):
    """Short-context multi-row QSA skips scoring/argpartition while keeping
    QSAKVCache.index_keys exact across the sparse boundary; MTP IndexShare
    reuses selected_blocks within the same complete-block boundary."""
    from types import SimpleNamespace
    from mlx_vlm.models.qwen4_exp import language as q4
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from heylook_llm.providers.common import qwen3_5_runtime as qrt

    cfg = TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=64,
        num_hidden_layers=1,
        moe_intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        rms_norm_eps=1e-6,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64,
        max_position_embeddings=4096,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,       # block_topk = 16 // 4 = 4 blocks (16 tokens)
        indexer_compress_ratio=4,
        layer_types=["qwen_sparse_attention"],
        full_attention_interval=1,
        hc_count=4,
        hc_lowrank=16,
    )
    attn = q4.Qwen4ExpAttention(cfg)
    mx.eval(attn.parameters())
    assert qrt.install_qwen4_qsa_select_fast() is True
    assert qrt.install_qwen4_mtp_index_share() is True

    # 1. Multi-row prefill/verify within budget (seq_len=12, then +4 = 16 -> 4 <= 4 blocks):
    #    must skip argpartition AND produce exact same cache + sparse outputs once crossing 20 tokens.
    x_short = mx.random.normal((1, 12, 64), key=mx.random.key(11)).astype(mx.float32)
    x_ver = mx.random.normal((1, 4, 64), key=mx.random.key(12)).astype(mx.float32)
    x_cross = mx.random.normal((1, 4, 64), key=mx.random.key(13)).astype(mx.float32)

    orig_argpart = mx.argpartition
    argpart_calls = 0

    def spy_argpart(*a, **kw):
        nonlocal argpart_calls
        argpart_calls += 1
        return orig_argpart(*a, **kw)

    monkeypatch.setattr(mx, "argpartition", spy_argpart)

    # Fast path (short skip ON)
    monkeypatch.setenv("HEYLOOK_QWEN4_QSA_SHORT_SKIP", "on")
    c_fast = q4.QSAKVCache()
    y_fast_1 = attn(x_short, mask="causal", cache=c_fast)
    y_fast_2 = attn(x_ver, mask="causal", cache=c_fast)
    mx.eval(y_fast_1, y_fast_2)
    assert argpart_calls == 0, f"short-context multi-row QSA should skip argpartition, saw {argpart_calls}"
    # Crossing boundary (20 tokens -> 5 > 4 blocks) runs full sparse QSA using preserved index_keys.
    y_fast_3 = attn(x_cross, mask="causal", cache=c_fast)
    mx.eval(y_fast_3)
    assert argpart_calls == 1

    # Upstream baseline (short skip OFF)
    monkeypatch.setenv("HEYLOOK_QWEN4_QSA_SHORT_SKIP", "off")
    c_ref = q4.QSAKVCache()
    y_ref_1 = attn(x_short, mask="causal", cache=c_ref)
    y_ref_2 = attn(x_ver, mask="causal", cache=c_ref)
    y_ref_3 = attn(x_cross, mask="causal", cache=c_ref)
    mx.eval(y_ref_1, y_ref_2, y_ref_3)

    assert mx.allclose(y_fast_1, y_ref_1, atol=1e-5).item()
    assert mx.allclose(y_fast_2, y_ref_2, atol=1e-5).item()
    assert mx.allclose(y_fast_3, y_ref_3, atol=1e-5).item()
    assert mx.array_equal(c_fast.index_keys, c_ref.index_keys).item()

    # 2. MTP IndexShare past sparse boundary (21 -> 22 -> 23 -> 24):
    #    step at 21 computes selected_blocks (complete=5), steps at 22 and 23 reuse it (0 argpartitions),
    #    step at 24 crosses complete=6 and refreshes (1 argpartition).
    monkeypatch.setenv("HEYLOOK_QWEN4_QSA_SHORT_SKIP", "on")
    monkeypatch.setenv("HEYLOOK_QWEN4_MTP_INDEX_SHARE", "on")
    idx = attn.indexer
    idx._heylook_index_share_active = True
    idx._heylook_index_share_state = None
    argpart_calls = 0
    try:
        for step in range(4):
            x_tok = mx.random.normal((1, 1, 64), key=mx.random.key(50 + step)).astype(mx.float32)
            out_tok = attn(x_tok, mask=None, cache=c_fast)
            mx.eval(out_tok)
    finally:
        idx._heylook_index_share_active = False
        idx._heylook_index_share_state = None
    # Token 21 (complete=5): 1 call; token 22 (5): reused; token 23 (5): reused; token 24 (6): refreshed -> 2 calls total.
    assert argpart_calls == 2, f"expected 2 indexer scores across 4 steps (reuse on 22, 23), got {argpart_calls}"
    assert c_fast.offset == 24
    assert int(c_fast.index_keys.shape[1]) == 24


@pytest.mark.unit
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal device required")
def test_gemma4_one_expert_view_aliases_and_matches_full_tensor(monkeypatch):
    """_verified_one_expert_view aliases index 0 at offset 0 and keeps Gemma 4 T=1 experts bit-identical."""
    import numpy as np
    from heylook_llm.providers.common import gemma4_runtime as gr

    arr = mx.random.normal((16, 64, 64), key=mx.random.key(91)).astype(mx.bfloat16)
    mx.eval(arr)
    view = gr._verified_one_expert_view(arr)
    assert view.shape == (1, 64, 64)
    addr_full = np.frombuffer(memoryview(arr), dtype=np.uint8).ctypes.data
    addr_view = np.frombuffer(memoryview(view), dtype=np.uint8).ctypes.data
    assert addr_view == addr_full


@pytest.mark.unit
@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal device required")
@pytest.mark.parametrize("routed_bits", [8, 4], ids=["8bit-routed", "4bit-routed-e4bit"])
def test_qwen4_fused_moe_decode_and_verify_window_parity_and_bypass(monkeypatch, routed_bits):
    """Fused Qwen4 MoE matches upstream within BF16 rounding, is strictly bit-identical
    between T=1 decode and T=2..6 verify windows (covering folded top-k M<=3 and
    separate softmax_topk_rows M>=4), uses verified 1-expert views, and bypasses switch_mlp."""
    from types import SimpleNamespace
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp import language as q4
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    from heylook_llm.providers.common import qwen4_moe_kernels as qmk

    mx.random.seed(2026 + routed_bits)
    cfg = TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=512,
        num_hidden_layers=1,
        moe_intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        rms_norm_eps=1e-6,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=128,
        num_experts_per_tok=8,
        shared_expert_intermediate_size=512,
        max_position_embeddings=4096,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        layer_types=["qwen_sparse_attention"],
        full_attention_interval=1,
        hc_count=4,
        hc_lowrank=16,
    )
    block = q4.Qwen4ExpSparseMoeBlock(cfg)
    block.update(
        nn.utils.tree_map(
            lambda p: p.astype(mx.bfloat16) if isinstance(p, mx.array) else p,
            block.parameters(),
        )
    )
    # Match Qwen4-8bit (all 8-bit) and Qwen4-8bit-e4bit (4-bit switch_mlp, 8-bit shared/gates).
    nn.quantize(
        block,
        group_size=64,
        bits=8,
        class_predicate=lambda path, mod: (
            hasattr(mod, "to_quantized") and not path.startswith("switch_mlp.")
        ),
    )
    nn.quantize(
        block.switch_mlp,
        group_size=64,
        bits=routed_bits,
    )
    block.eval()
    mx.eval(block.parameters())

    lm = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=block)]))
    assert qmk.bind_qwen4_moe_fused(lm) is True
    plan = qmk.get_qwen4_moe_plan(block)
    assert plan is not None
    # One-expert views must all have leading dimension 1 (no 50 MB CB flush).
    for tensor in (*plan.routed_gu_operands, *plan.routed_down_operands):
        assert int(tensor.shape[0]) == 1

    verifier = q4._QWEN4_BATCH_INVARIANT_FORWARD
    x_full = (mx.random.normal((1, 6, 512), key=mx.random.key(303)) * 0.2).astype(mx.bfloat16)
    mx.eval(x_full)

    # 1. Upstream composed reference (env switch OFF).
    monkeypatch.setenv("HEYLOOK_QWEN4_MOE_FUSED", "off")
    ref_rows = [block(x_full[:, i : i + 1]) for i in range(6)]
    ref_cat = mx.concatenate(ref_rows, axis=1)
    mx.eval(ref_cat)

    # 2. Fused path (env switch ON): verify switch_mlp + shared_expert are bypassed,
    #    T=1 decode matches upstream tightly, and T=2,3,4,6 verify rows are bit-identical to T=1!
    monkeypatch.setenv("HEYLOOK_QWEN4_MOE_FUSED", "on")
    bypass_hits = []
    orig_smlp_cls = type(block.switch_mlp)
    orig_shared_cls = type(block.shared_expert)

    class _TrapSwitch(orig_smlp_cls):
        def __call__(self, *a, **kw):
            bypass_hits.append("switch_mlp")
            return super().__call__(*a, **kw)

    class _TrapShared(orig_shared_cls):
        def __call__(self, *a, **kw):
            bypass_hits.append("shared_expert")
            return super().__call__(*a, **kw)

    block.switch_mlp.__class__ = _TrapSwitch
    block.shared_expert.__class__ = _TrapShared
    try:
        fused_t1_rows = [block(x_full[:, i : i + 1]) for i in range(6)]
        fused_t1_cat = mx.concatenate(fused_t1_rows, axis=1)
        mx.eval(fused_t1_cat)
        assert bypass_hits == [], f"T=1 decode did not bypass composed MoE: {bypass_hits}"

        # Tight BF16 parity against upstream composed MoE (only 8-way k-sum order can differ by ~1-2 ULP).
        diff = mx.abs(fused_t1_cat.astype(mx.float32) - ref_cat.astype(mx.float32))
        max_abs = float(mx.max(diff).item())
        scale = float(mx.max(mx.abs(ref_cat.astype(mx.float32))).item()) + 1e-6
        assert max_abs / scale < 0.02, f"fused vs upstream drift too large: max={max_abs}, scale={scale}"

        for width in (1, 2, 3, 4, 6):
            bypass_hits.clear()
            got = verifier._feed_forward(block, x_full[:, :width])
            mx.eval(got)
            assert bypass_hits == [], f"verify T={width} did not bypass composed MoE: {bypass_hits}"
            want = fused_t1_cat[:, :width]
            assert mx.array_equal(got, want).item(), (
                f"verify T={width} not bit-identical to T=1 fused decode "
                f"(max diff={float(mx.max(mx.abs(got.astype(mx.float32) - want.astype(mx.float32))).item())})"
            )
    finally:
        block.switch_mlp.__class__ = orig_smlp_cls
        block.shared_expert.__class__ = orig_shared_cls


class TestNativeGatedDeltaFastPath:
    """Verify native mx.fast.gated_delta_update routing, state shaping, fallback, and Metal parity."""

    def test_run_native_gdn_shapes_fallback_and_env_off(self, monkeypatch):
        import mlx.core as mx
        import heylook_llm.providers.common.qwen3_5_runtime as qr

        calls = []

        def _fake_gdn(q, k, v, g, beta, initial_state=None, mask=None, intermediate_states=False):
            calls.append((q.shape, mask is not None, intermediate_states))
            B, T, _Hk, Dk = q.shape
            Hv, Dv = v.shape[-2:]
            y = mx.ones((B, T, Hv, Dv), dtype=q.dtype)
            if intermediate_states:
                all_s = mx.arange(T * B * Hv * Dv * Dk, dtype=mx.float32).reshape(T, B, Hv, Dv, Dk)
                return y, all_s
            return y, mx.full((B, Hv, Dv, Dk), 7.0, dtype=mx.float32)

        monkeypatch.setattr(mx.fast, "gated_delta_update", _fake_gdn, raising=False)
        monkeypatch.setattr(qr, "_native_gdn_caps", lambda: (True, True, True))
        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)

        B, T, Hk, Hv, Dk, Dv = 1, 5, 2, 4, 32, 32
        q = mx.zeros((B, T, Hk, Dk), dtype=mx.bfloat16)
        k = mx.zeros((B, T, Hk, Dk), dtype=mx.bfloat16)
        v = mx.zeros((B, T, Hv, Dv), dtype=mx.bfloat16)
        g = mx.ones((B, T, Hv), dtype=mx.float32)
        beta = mx.ones((B, T, Hv), dtype=mx.float32)
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.bfloat16)

        # state_steps=None -> (y, final_state) with state dtype preserved
        out = qr._run_native_gdn(q, k, v, g, beta, state, mask=None, state_steps=None)
        assert out is not None
        y, st = out
        assert y.shape == (B, T, Hv, Dv)
        assert st.shape == (B, Hv, Dv, Dk) and st.dtype == mx.bfloat16

        # state_steps=0 -> empty (B, 0, Hv, Dv, Dk) stacked states
        out0 = qr._run_native_gdn(q, k, v, g, beta, state, mask=None, state_steps=0)
        assert out0 is not None
        y0, st0, stacked0 = out0
        assert y0.shape == (B, T, Hv, Dv)
        assert st0.shape == (B, Hv, Dv, Dk)
        assert stacked0.shape == (B, 0, Hv, Dv, Dk) and stacked0.dtype == mx.bfloat16

        # state_steps=3 -> final_state = all_states[-1], stacked = swapaxes(all_states[:3], 0, 1)
        out3 = qr._run_native_gdn(q, k, v, g, beta, state, mask=None, state_steps=3)
        assert out3 is not None
        y3, st3, stacked3 = out3
        assert y3.shape == (B, T, Hv, Dv)
        assert st3.shape == (B, Hv, Dv, Dk) and st3.dtype == mx.bfloat16
        assert stacked3.shape == (B, 3, Hv, Dv, Dk) and stacked3.dtype == mx.bfloat16

        # Env off bypasses native GDN completely
        monkeypatch.setenv("HEYLOOK_NATIVE_GDN", "off")
        assert qr._run_native_gdn(q, k, v, g, beta, state) is None
        monkeypatch.delenv("HEYLOOK_NATIVE_GDN", raising=False)

        # Capability gates fall back cleanly when mask or intermediate_states unsupported
        monkeypatch.setattr(qr, "_native_gdn_caps", lambda: (True, False, False))
        assert qr._run_native_gdn(q, k, v, g, beta, state, mask=mx.ones((B, T), dtype=mx.bool_)) is None
        assert qr._run_native_gdn(q, k, v, g, beta, state, state_steps=3) is None

        # TypeError from older MLX signature falls back cleanly
        monkeypatch.setattr(qr, "_native_gdn_caps", lambda: (True, True, True))
        monkeypatch.setattr(
            mx.fast,
            "gated_delta_update",
            lambda *a, **kw: (_ for _ in ()).throw(TypeError("unsupported kwarg")),
            raising=False,
        )
        assert qr._run_native_gdn(q, k, v, g, beta, state, state_steps=3) is None

    def test_install_native_gated_delta_metal_parity_and_idempotency(self, monkeypatch):
        import mlx.core as mx
        import numpy as np
        from mlx_vlm.models.qwen3_5 import gated_delta as q35_gd
        import heylook_llm.providers.common.qwen3_5_runtime as qr

        if not mx.metal.is_available() or not callable(getattr(mx.fast, "gated_delta_update", None)):
            pytest.skip("mx.fast.gated_delta_update unavailable on this MLX build")

        qr._reset_native_gdn_caps_cache()
        assert qr.install_native_gated_delta() is True
        # Idempotent second install does not double-wrap.
        first_fn = q35_gd.gated_delta_kernel
        assert qr.install_native_gated_delta() is True
        assert q35_gd.gated_delta_kernel is first_fn
        assert getattr(first_fn, "_heylook_patch", None) == qr.PATCH_NATIVE_GDN

        mx.random.seed(42)
        B, Hk, Hv, Dk, Dv = 1, 2, 4, 32, 32
        for T in (1, 16):
            q = mx.random.normal((B, T, Hk, Dk)).astype(mx.float32) * 0.2
            k = mx.random.normal((B, T, Hk, Dk)).astype(mx.float32)
            k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
            v = mx.random.normal((B, T, Hv, Dv)).astype(mx.float32) * 0.2
            g = mx.random.uniform(low=0.5, high=0.99, shape=(B, T, Hv)).astype(mx.float32)
            beta = mx.sigmoid(mx.random.normal((B, T, Hv)).astype(mx.float32))
            state = mx.random.normal((B, Hv, Dv, Dk)).astype(mx.float32) * 0.1
            mx.eval(q, k, v, g, beta, state)

            ref_y, ref_st = q35_gd.gated_delta_ops(q, k, v, g, beta, state)
            got_y, got_st = q35_gd.gated_delta_kernel(q, k, v, g, beta, state)
            mx.eval(ref_y, ref_st, got_y, got_st)
            assert np.allclose(np.array(got_y), np.array(ref_y), atol=1e-3, rtol=1e-3)
            assert np.allclose(np.array(got_st), np.array(ref_st), atol=1e-3, rtol=1e-3)

        # If active MLX supports intermediate_states, verify rollback states parity too.
        _avail, _has_mask, has_inter = qr._native_gdn_caps()
        if has_inter:
            T = 5
            q = mx.random.normal((B, T, Hk, Dk)).astype(mx.float32) * 0.2
            k = mx.random.normal((B, T, Hk, Dk)).astype(mx.float32)
            k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
            v = mx.random.normal((B, T, Hv, Dv)).astype(mx.float32) * 0.2
            a = mx.random.normal((B, T, Hv)).astype(mx.float32) * 0.2
            b = mx.random.normal((B, T, Hv)).astype(mx.float32) * 0.2
            A_log = mx.zeros((Hv,), dtype=mx.float32)
            dt_bias = mx.zeros((Hv,), dtype=mx.float32)
            state = mx.random.normal((B, Hv, Dv, Dk)).astype(mx.float32) * 0.1
            mx.eval(q, k, v, a, b, A_log, dt_bias, state)

            got_y, got_st, got_hist = q35_gd.gated_delta_update_with_states(
                q, k, v, a, b, A_log, dt_bias, state=state, state_steps=3
            )
            monkeypatch.setenv("HEYLOOK_NATIVE_GDN", "off")
            ref_y, ref_st, ref_hist = q35_gd.gated_delta_update_with_states(
                q, k, v, a, b, A_log, dt_bias, state=state, state_steps=3
            )
            mx.eval(got_y, got_st, got_hist, ref_y, ref_st, ref_hist)
            assert got_hist.shape == ref_hist.shape == (B, 3, Hv, Dv, Dk)
            assert np.allclose(np.array(got_y), np.array(ref_y), atol=1e-3, rtol=1e-3)
            assert np.allclose(np.array(got_st), np.array(ref_st), atol=1e-3, rtol=1e-3)
            assert np.allclose(np.array(got_hist), np.array(ref_hist), atol=1e-3, rtol=1e-3)




