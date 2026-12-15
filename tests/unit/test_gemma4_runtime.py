# tests/unit/test_gemma4_runtime.py
#
# Unit tests for heylook's owned Gemma 4 runtime bindings (affine QMV kernels,
# scalar RoPE offsets, Router norm caching, unpadded B=1 shared KV views,
# hoisted drafter masks, and single-shot B=1 MTP verification).
#
# Moved out of tests/contract/test_mlxvlm_surface.py (Pass 2): these pin
# heylook's own runtime kernels, not upstream mlx-vlm surface contracts.

import sys

import pytest

# Eagerly import real mlx / mlx_vlm.models.gemma4 at collection time and guard
# sys.modules against contract-suite mlx_mocks contamination.
pytest.importorskip("mlx.core")
import mlx_vlm.models.gemma4.config  # noqa: F401,E402
from mlx_vlm.speculative import mtp as _gemma4_mtp  # noqa: E402

_ORIG_MTP_LEFT_PADDING = getattr(
    _gemma4_mtp._batch_cache_left_padding,
    "_heylook_upstream",
    _gemma4_mtp._batch_cache_left_padding,
)
_ORIG_MTP_WALK = getattr(
    _gemma4_mtp._speculative_walk_batch_deferred_greedy,
    "_heylook_upstream",
    _gemma4_mtp._speculative_walk_batch_deferred_greedy,
)

_REAL_MLX_SYS_MODULES = {
    name: mod for name, mod in sys.modules.items()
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
        _gemma4_mtp._batch_cache_left_padding = _ORIG_MTP_LEFT_PADDING
        _gemma4_mtp._speculative_walk_batch_deferred_greedy = _ORIG_MTP_WALK
        for name in [n for n in sys.modules if _is_mlx(n)]:
            if name not in saved:
                sys.modules.pop(name, None)
        sys.modules.update(saved)


@pytest.mark.unit
class TestOwnedGemma4Runtime:
    """heylook binds affine QMV kernels, scalar RoPE offsets, Router norm
    caching, unpadded B=1 shared KV views, hoisted drafter masks, and single-
    shot B=1 MTP verification onto Gemma 4 instances."""

    @staticmethod
    def _tiny_config(**overrides):
        from mlx_vlm.models.gemma4.config import TextConfig

        defaults = dict(
            hidden_size=256,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=64,
            global_head_dim=64,
            vocab_size=64,
            hidden_size_per_layer_input=0,
            sliding_window=8,
            sliding_window_pattern=2,
            num_kv_shared_layers=0,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0},
                "full_attention": {"rope_theta": 10000.0},
            },
            final_logit_softcapping=30.0,
        )
        defaults.update(overrides)
        return TextConfig(**defaults)

    @pytest.mark.parametrize("bits", [8, 4])
    def test_qmv_multi_matches_t1_qmv_and_stands_down(self, bits):
        import mlx.core as mx
        import mlx.nn as nn
        from heylook_llm.providers.common.gemma4_runtime import gemma4_qmv_multi

        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            pytest.skip("Metal GPU required for affine QMV kernel")

        mx.random.seed(0)
        k_dim = 256 if bits == 8 else 512
        box = nn.Module()
        box.lin = nn.Linear(k_dim, 64, bias=False)
        box.lin.update({"weight": mx.random.normal((64, k_dim)).astype(mx.bfloat16)})
        box.emb = nn.Embedding(64, k_dim)
        box.emb.update({"weight": mx.random.normal((64, k_dim)).astype(mx.bfloat16)})
        nn.quantize(box, group_size=64, bits=bits)
        lin, emb = box.lin, box.emb
        x = mx.random.normal((1, 5, k_dim)).astype(mx.bfloat16)

        ref_lin = mx.concatenate([lin(x[:, t : t + 1, :]) for t in range(5)], axis=1)
        got_lin = gemma4_qmv_multi(lin, x, min_out_rows=64)
        mx.eval(ref_lin, got_lin)
        assert got_lin is not None and mx.array_equal(got_lin, ref_lin).item()

        ref_emb = mx.concatenate(
            [emb.as_linear(x[:, t : t + 1, :]) for t in range(5)], axis=1
        )
        got_emb = gemma4_qmv_multi(emb, x, min_out_rows=64)
        mx.eval(ref_emb, got_emb)
        assert got_emb is not None and mx.array_equal(got_emb, ref_emb).item()

        biased_box = nn.Module()
        biased_box.lin = nn.Linear(k_dim, 64, bias=True)
        biased_box.lin.update(
            {
                "weight": mx.random.normal((64, k_dim)).astype(mx.bfloat16),
                "bias": mx.random.normal((64,)).astype(mx.bfloat16),
            }
        )
        nn.quantize(biased_box, group_size=64, bits=bits)
        b_lin = biased_box.lin
        ref_biased = mx.concatenate([b_lin(x[:, t : t + 1, :]) for t in range(5)], axis=1)
        got_biased = gemma4_qmv_multi(b_lin, x, min_out_rows=64)
        mx.eval(ref_biased, got_biased)
        assert got_biased is not None and mx.array_equal(got_biased, ref_biased).item()

        # Default threshold stands down on narrow matrices, unaligned 4-bit K, and float32 scales.
        assert gemma4_qmv_multi(lin, x) is None
        if bits == 4:
            short_box = nn.Module()
            short_box.lin = nn.Linear(256, 64, bias=False)
            short_box.lin.update({"weight": mx.random.normal((64, 256)).astype(mx.bfloat16)})
            nn.quantize(short_box, group_size=64, bits=4)
            assert gemma4_qmv_multi(short_box.lin, x[:, :, :256], min_out_rows=64) is None
        f32_lin = nn.QuantizedLinear(k_dim, 64, group_size=64, bits=bits, bias=False)
        assert gemma4_qmv_multi(f32_lin, x, min_out_rows=64) is None

    def test_qmv_fused_and_mlp_dynamic_subclass(self):
        import copy
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models.gemma4.language import MLP
        from heylook_llm.providers.common.gemma4_runtime import (
            _bind_mlp_subclass,
            gemma4_qmv_fused,
        )

        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            pytest.skip("Metal GPU required for fused affine QMV kernel")

        mx.random.seed(1)
        cfg = self._tiny_config(hidden_size=256, intermediate_size=64)
        mlp_up = MLP(cfg)
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(mlp_up, name)
            proj.update(
                {"weight": mx.random.normal(proj.weight.shape).astype(mx.bfloat16)}
            )
        nn.quantize(mlp_up, group_size=64, bits=8)
        mlp_bd = copy.deepcopy(mlp_up)
        assert _bind_mlp_subclass(mlp_bd, min_out_rows=128) is True

        x = mx.random.normal((1, 5, 256)).astype(mx.bfloat16)
        fg, fu = gemma4_qmv_fused((mlp_up.gate_proj, mlp_up.up_proj), x, min_out_rows=128)
        rg = mx.concatenate([mlp_up.gate_proj(x[:, t : t + 1, :]) for t in range(5)], axis=1)
        ru = mx.concatenate([mlp_up.up_proj(x[:, t : t + 1, :]) for t in range(5)], axis=1)
        mx.eval(fg, fu, rg, ru)
        assert mx.array_equal(fg, rg).item() and mx.array_equal(fu, ru).item()

        # Verify nn.Module __call__ special-method dispatch hits the subclass on mlp(x).
        from mlx_vlm.models.gemma4.language import geglu

        out_bd = mlp_bd(x)
        ref_out = mlp_up.down_proj(geglu(rg, ru))
        mx.eval(out_bd, ref_out)
        assert mx.array_equal(out_bd, ref_out).item()

    def test_attention_scalar_rope_offset_and_cache_lifecycle(self):
        import copy
        import mlx.core as mx
        from mlx_vlm.models.cache import BatchKVCache, BatchRotatingKVCache, KVCache, RotatingKVCache
        from mlx_vlm.models.gemma4.language import Attention
        from mlx_vlm.speculative.cache_state import start_speculative_cache
        from heylook_llm.providers.common.gemma4_runtime import _bind_attention_subclass

        mx.random.seed(2)
        cfg = self._tiny_config(hidden_size=128, num_attention_heads=2, num_key_value_heads=1, head_dim=64)
        attn_up = Attention(cfg, layer_idx=0)
        attn_bd = copy.deepcopy(attn_up)
        assert _bind_attention_subclass(attn_bd) is True

        # 1. KVCache & BatchKVCache([0])
        for make_c in (lambda: KVCache(), lambda: BatchKVCache([0])):
            cu, cb = make_c(), make_c()
            x_pre = mx.random.normal((1, 4, 128))
            y_u, _, off_u = attn_up(x_pre, cache=cu)
            y_b, _, off_b = attn_bd(x_pre, cache=cb)
            assert isinstance(off_b, int) and off_b == 0
            x_dec = mx.random.normal((1, 1, 128))
            y_u2, _, _ = attn_up(x_dec, cache=cu)
            y_b2, _, off_b2 = attn_bd(x_dec, cache=cb)
            assert isinstance(off_b2, int) and off_b2 == 4
            mx.eval(y_u, y_b, y_u2, y_b2)
            assert mx.array_equal(y_u, y_b).item()
            assert mx.array_equal(y_u2, y_b2).item()

        # 2. BatchRotatingKVCache across rotation + _RotatingCacheTransaction rollback
        ru = BatchRotatingKVCache(8, [0])
        rb = BatchRotatingKVCache(8, [0])
        x_fill = mx.random.normal((1, 10, 128))
        attn_up(x_fill, cache=ru)
        attn_bd(x_fill, cache=rb)
        # Trigger partial speculative rollback (abort clones left_padding array id!)
        tu = start_speculative_cache([ru], 4)
        tb = start_speculative_cache([rb], 4)
        x_spec = mx.random.normal((1, 4, 128))
        attn_up(x_spec, cache=ru)
        attn_bd(x_spec, cache=rb)
        tu.commit([2])
        tb.commit([2])
        x_after = mx.random.normal((1, 1, 128))
        yu, _, offu = attn_up(x_after, cache=ru)
        yb, _, offb = attn_bd(x_after, cache=rb)
        mx.eval(yu, yb, offu)
        assert isinstance(offb, int) and offb == int(offu.item()) == 12
        assert mx.array_equal(yu, yb).item()

        # 3. Merged rotated BatchRotatingKVCache where offset (25) > max_size (8)
        rc = RotatingKVCache(8)
        rc.update_and_fetch(mx.ones((1, 1, 25, 64)), mx.ones((1, 1, 25, 64)))
        mu = BatchRotatingKVCache.merge([copy.deepcopy(rc)])
        mb = BatchRotatingKVCache.merge([copy.deepcopy(rc)])
        yu_m, _, offu_m = attn_up(x_after, cache=mu)
        yb_m, _, offb_m = attn_bd(x_after, cache=mb)
        mx.eval(yu_m, yb_m, offu_m)
        assert isinstance(offb_m, int) and offb_m == int(offu_m.item()) == 25
        assert mx.array_equal(yu_m, yb_m).item()
        _, _, offb_m2 = attn_bd(x_after, cache=mb)
        assert isinstance(offb_m2, int) and offb_m2 == 26

        # 4. Padded multi-row batch falls back to mx.array offset cleanly
        pu, pb = BatchKVCache([2, 0]), BatchKVCache([2, 0])
        x2 = mx.random.normal((2, 3, 128))
        yu2, _, _ = attn_up(x2, cache=pu)
        yb2, _, off2 = attn_bd(x2, cache=pb)
        mx.eval(yu2, yb2)
        assert isinstance(off2, mx.array) and mx.array_equal(yu2, yb2).item()

    def test_router_and_shared_kv_from_cache_match_upstream(self):
        import copy
        import mlx.core as mx
        from mlx_vlm.models.cache import BatchKVCache, BatchRotatingKVCache
        from mlx_vlm.models.gemma4.language import LanguageModel, Router
        from heylook_llm.providers.common.gemma4_runtime import (
            _bind_router_subclass,
            bind_gemma4_runtime,
        )

        mx.random.seed(3)
        cfg = self._tiny_config(
            hidden_size=64,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=32,
            global_head_dim=32,
            vocab_size=64,
            num_experts=8,
            top_k_experts=2,
            moe_intermediate_size=32,
            enable_moe_block=True,
        )
        r_up = Router(cfg)
        r_bd = copy.deepcopy(r_up)
        assert _bind_router_subclass(r_bd) is True
        xr = mx.random.normal((1, 4, 64))
        iu, wu = r_up(xr)
        ib, wb = r_bd(xr)
        first_id = id(r_bd._heylook_scaled_norm_weight)
        ib2, wb2 = r_bd(xr)
        assert id(r_bd._heylook_scaled_norm_weight) == first_id
        mx.eval(iu, wu, ib, wb, ib2, wb2)
        assert mx.array_equal(iu, ib).item() and mx.array_equal(wu, wb).item()

        lm_up = LanguageModel(cfg)
        lm_bd = copy.deepcopy(lm_up)
        wrapper = type("M", (), {"language_model": lm_bd})()
        assert bind_gemma4_runtime(wrapper) is True

        # Both unrotated and rotated BatchRotatingKVCache + BatchKVCache
        for step_len in (4, 11):
            c0 = BatchRotatingKVCache(6, [0])
            c1 = BatchKVCache([0])
            c0.update_and_fetch(
                mx.random.normal((1, 1, step_len, 32)),
                mx.random.normal((1, 1, step_len, 32)),
            )
            c1.update_and_fetch(
                mx.random.normal((1, 1, step_len, 32)),
                mx.random.normal((1, 1, step_len, 32)),
            )
            su = lm_up.shared_kv_from_cache([c0, c1])
            sb = lm_bd.shared_kv_from_cache([c0, c1])
            assert set(su) == set(sb)
            for k in su:
                assert mx.array_equal(su[k][0], sb[k][0]).item()
                assert mx.array_equal(su[k][1], sb[k][1]).item()

        # Multi-row padded fallback matches upstream
        p0, p1 = BatchRotatingKVCache(6, [1, 0]), BatchKVCache([1, 0])
        p0.update_and_fetch(mx.random.normal((2, 1, 4, 32)), mx.random.normal((2, 1, 4, 32)))
        p1.update_and_fetch(mx.random.normal((2, 1, 4, 32)), mx.random.normal((2, 1, 4, 32)))
        su_p = lm_up.shared_kv_from_cache([p0, p1])
        sb_p = lm_bd.shared_kv_from_cache([p0, p1])
        for k in su_p:
            assert mx.array_equal(su_p[k][0], sb_p[k][0]).item()
            assert mx.array_equal(su_p[k][1], sb_p[k][1]).item()

    def test_bind_gemma4_drafter_survives_copy_and_hoists_masks(self, monkeypatch):
        import copy
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.speculative.drafters.gemma4_assistant.config import (
            Gemma4AssistantConfig,
        )
        from mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant import (
            Gemma4AssistantDraftModel,
        )
        from mlx_vlm.speculative.drafters.gemma4_assistant import masks as drafter_masks
        from heylook_llm.providers.common.gemma4_runtime import bind_gemma4_drafter

        mx.random.seed(4)
        text_cfg = self._tiny_config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=8,
            global_head_dim=8,
            sliding_window=8,
            vocab_size=32,
            num_kv_shared_layers=2,
            tie_word_embeddings=True,
        )
        d_cfg = Gemma4AssistantConfig(
            backbone_hidden_size=16,
            text_config=text_cfg,
            tie_word_embeddings=True,
            use_ordered_embeddings=False,
        )
        target_embed = nn.Embedding(32, 16)
        target = type(
            "Target",
            (),
            {
                "language_model": type(
                    "LM",
                    (),
                    {
                        "config": text_cfg,
                        "model": type(
                            "M", (), {"embed_tokens": target_embed, "embed_scale": 1.0}
                        )(),
                    },
                )()
            },
        )()

        d_up = Gemma4AssistantDraftModel(d_cfg).bind(target)
        d_bd = copy.deepcopy(d_up)
        assert bind_gemma4_drafter(d_bd) is True

        d_copy = copy.copy(d_bd)
        d_copy.reset(target)
        shared_kv = {
            "sliding_attention": (mx.random.normal((1, 1, 6, 8)), mx.random.normal((1, 1, 6, 8))),
            "full_attention": (mx.random.normal((1, 1, 6, 8)), mx.random.normal((1, 1, 6, 8))),
        }
        d_up.set_shared_kv(shared_kv, kv_offset=6, position=5, kv_valid_len=6)
        d_copy.set_shared_kv(shared_kv, kv_offset=6, position=5, kv_valid_len=6)

        hidden = mx.random.normal((1, 1, 16))
        sampler = lambda logits: mx.argmax(logits, axis=-1)
        toks_up = d_up.draft_block(3, hidden, None, 5, sampler, greedy=False)

        calls = 0
        orig_make_masks = drafter_masks.make_drafter_masks

        def counting_make_masks(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_make_masks(*args, **kwargs)

        monkeypatch.setattr(drafter_masks, "make_drafter_masks", counting_make_masks)
        toks_bd = d_copy.draft_block(3, hidden, None, 5, sampler, greedy=False)
        mx.eval(toks_up, toks_bd)
        assert calls == 1
        assert mx.array_equal(toks_up, toks_bd).item()

    def test_install_mtp_single_row_fast_paths_matches_upstream(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import BatchKVCache
        from mlx_vlm.speculative import mtp
        from heylook_llm.providers.common import mlx_vlm_patches

        mx.random.seed(5)
        orig_walk = getattr(
            mtp._speculative_walk_batch_deferred_greedy,
            "_heylook_upstream",
            mtp._speculative_walk_batch_deferred_greedy,
        )
        orig_pad = getattr(
            mtp._batch_cache_left_padding,
            "_heylook_upstream",
            mtp._batch_cache_left_padding,
        )
        try:
            mtp._speculative_walk_batch_deferred_greedy = orig_walk
            mtp._batch_cache_left_padding = orig_pad

            calls = []

            class FakeLM:
                _heylook_gemma4_runtime = True

                def speculative_logits_from_hidden(self, h):
                    calls.append(int(h.shape[1]))
                    # Encode deterministic preferred token per time step.
                    B, T, _ = h.shape
                    vocab = mx.zeros((B, T, 16))
                    # Position values from h[:, :, 0] pick argmax token index.
                    idx = h[0, :, 0].astype(mx.int32).tolist()
                    rows = []
                    for tok in idx:
                        row = [0.0] * 16
                        row[tok % 16] = 10.0
                        rows.append(row)
                    return mx.array(rows)[None, :, :]

            lm = FakeLM()
            draft_tokens = mx.array([[2, 4, 6, 8]])
            # Expect accept pos 0 (2), pos 1 (4), reject pos 2 (got 7 != 6) -> 2 accepted, [2, 4, 7]
            hidden = mx.array([[[2.0], [4.0], [7.0], [8.0], [1.0]]])
            greedy = lambda lp: mx.argmax(lp, axis=-1)

            up_acc, up_toks = orig_walk(lm, hidden, draft_tokens, greedy, [10])
            assert calls == [1, 1, 1]

            calls.clear()
            assert mlx_vlm_patches.install_mtp_single_row_fast_paths()
            assert mlx_vlm_patches.install_mtp_single_row_fast_paths()

            bd_acc, bd_toks = mtp._speculative_walk_batch_deferred_greedy(
                lm, hidden, draft_tokens, greedy, [10]
            )
            assert calls == [5]
            assert (bd_acc, bd_toks) == (up_acc, up_toks) == ([2], [[2, 4, 7]])

            # Positioned sampler parity (row_ids / positions recorded identically).
            class PositionedSampler:
                def __init__(self):
                    self.seen = []

                def sample_target(self, lp, *, row_ids, positions):
                    self.seen.append((list(row_ids), list(positions)))
                    return mx.argmax(lp, axis=-1)

            ps_up = PositionedSampler()
            up_p = orig_walk(lm, hidden, draft_tokens, ps_up, [2], row_ids=[3], base_positions=[10])
            ps_bd = PositionedSampler()
            bd_p = mtp._speculative_walk_batch_deferred_greedy(
                lm, hidden, draft_tokens, ps_bd, [2], row_ids=[3], base_positions=[10]
            )
            assert bd_p == up_p == ([2], [[2, 4]])
            assert ps_bd.seen == [([3, 3, 3, 3, 3], [10, 11, 12, 13, 14])]

            # Unpadded B=1 BatchKVCache skips left_padding array extraction; B=2 falls back.
            assert mtp._batch_cache_left_padding([BatchKVCache([0])]) is None
            pad_b2 = mtp._batch_cache_left_padding([BatchKVCache([2, 0])])
            assert pad_b2 is not None and pad_b2.tolist() == [2, 0]

            # A hybrid model's ArraysCache carries left_padding as well and has
            # no ``keys``. Asked again after the array was rebound (what a
            # speculative rollback does), the fast path must still answer.
            from mlx_vlm.models.cache import ArraysCache

            arrays = ArraysCache(2, left_padding=[0])
            hybrid = [arrays, BatchKVCache([0])]
            assert mtp._batch_cache_left_padding(hybrid) is None
            arrays.left_padding = mx.array(arrays.left_padding.tolist())
            assert mtp._batch_cache_left_padding(hybrid) is None
        finally:
            mtp._speculative_walk_batch_deferred_greedy = orig_walk
            mtp._batch_cache_left_padding = orig_pad

    def test_fast_b1_rotating_transaction_matches_upstream(self):
        import copy
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_vlm.models.cache import BatchKVCache, BatchRotatingKVCache
        from mlx_vlm.models.gemma4.language import LanguageModel
        from heylook_llm.providers.common.gemma4_runtime import (
            _PATCH_VERIFY_HIDDEN,
            bind_gemma4_runtime,
        )

        mx.random.seed(19)
        cfg = self._tiny_config(
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=32,
            global_head_dim=32,
            sliding_window=8,
            vocab_size=32,
        )
        lm_up = LanguageModel(cfg)
        lm_bd = copy.deepcopy(lm_up)
        lm_bd.load_weights(tree_flatten(lm_up.parameters()))
        assert bind_gemma4_runtime(type("M", (), {"language_model": lm_bd})()) is True
        assert (
            getattr(lm_bd.speculative_verify_hidden.__func__, "_heylook_patch", None)
            == _PATCH_VERIFY_HIDDEN
        )

        def make_caches(pad):
            return [BatchRotatingKVCache(8, list(pad)), BatchKVCache(list(pad))]

        verify_in = mx.array([[3, 7, 11, 15]])
        followup_in = mx.array([[19, 23]])
        for init_len in (0, 5, 7, 8, 13):
            for keep in (0, 1, 2, 3, 4):
                cu, cb = make_caches([0]), make_caches([0])
                if init_len > 0:
                    p = mx.arange(1, init_len + 1, dtype=mx.int32)[None, :] % 30
                    lm_up(p, cache=cu)
                    lm_bd(p, cache=cb)
                    if init_len >= 8:
                        step = mx.array([[5]])
                        lm_up(step, cache=cu)
                        lm_bd(step, cache=cb)
                hu, _, tu = lm_up.speculative_verify_hidden(verify_in, cu)
                hb, _, tb = lm_bd.speculative_verify_hidden(verify_in, cb)
                mx.eval(hu, hb)
                assert mx.array_equal(hu, hb).item()
                if keep == 0:
                    tu.abort()
                    tb.abort()
                else:
                    tu.commit([keep])
                    tb.commit([keep])
                lu = lm_up.logits_from_hidden(lm_up.model(followup_in, cache=cu))
                lb = lm_bd.logits_from_hidden(lm_bd.model(followup_in, cache=cb))
                mx.eval(lu, lb, cu[0].offset, cb[0].offset)
                assert int(cu[0].offset[0].item()) == int(cb[0].offset[0].item())
                assert mx.allclose(lu, lb, atol=1e-4).item()

        # Padded B=2 falls back cleanly to upstream transaction without failing.
        cu2, cb2 = make_caches([2, 0]), make_caches([2, 0])
        v2 = mx.array([[1, 2, 3], [4, 5, 6]])
        h2u, _, t2u = lm_up.speculative_verify_hidden(v2, cu2)
        h2b, _, t2b = lm_bd.speculative_verify_hidden(v2, cb2)
        mx.eval(h2u, h2b)
        assert mx.array_equal(h2u, h2b).item()
        t2u.commit([2, 1])
        t2b.commit([2, 1])

    def test_leviathan_rejection_sampling_and_non_greedy_walk(self):
        import mlx.core as mx
        from mlx_vlm.speculative import mtp
        from heylook_llm.providers.common import mlx_vlm_patches, samplers

        mx.random.seed(123)
        orig_walk = getattr(
            mtp._speculative_walk_batch_deferred_greedy,
            "_heylook_upstream",
            mtp._speculative_walk_batch_deferred_greedy,
        )
        try:
            mtp._speculative_walk_batch_deferred_greedy = orig_walk
            assert mlx_vlm_patches.install_mtp_single_row_fast_paths()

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

            class FixedLM:
                _heylook_gemma4_runtime = True

                def speculative_logits_from_hidden(self, h):
                    del h
                    return target_logits[None, :, :]

            lm = FixedLM()
            n_rounds = 4000
            counts0 = [0] * 8
            step0_accepts = 0
            for _ in range(n_rounds):
                drafts = mx.random.categorical(q_scaled)[None, :].astype(mx.int32)
                mx.eval(drafts)
                sampler._heylook_pending_draft = (drafts, q_true)
                acc, toks = mtp._speculative_walk_batch_deferred_greedy(
                    lm, mx.zeros((1, 4, 4)), drafts, sampler, [4]
                )
                assert sampler._heylook_pending_draft is None
                counts0[toks[0][0]] += 1
                if acc[0] >= 1:
                    step0_accepts += 1

            empirical0 = [c / n_rounds for c in counts0]
            max_abs_err = max(abs(a - b) for a, b in zip(empirical0, p0))
            accept_rate0 = step0_accepts / n_rounds
            assert max_abs_err < 0.03, (empirical0, p0)
            assert abs(accept_rate0 - expected_accept0) < 0.035, (
                accept_rate0,
                expected_accept0,
            )

            # Fallback non-greedy sampler without _heylook_pending_draft must project logits once
            # and evaluate sampler sequentially per position until rejection.
            proj_calls = []

            class CountingLM:
                _heylook_gemma4_runtime = True

                def speculative_logits_from_hidden(self, h):
                    proj_calls.append(int(h.shape[1]))
                    return target_logits[None, : h.shape[1], :]

            sample_shapes = []

            def non_greedy_no_spec(lp):
                sample_shapes.append(tuple(lp.shape))
                return mx.array([0] if len(sample_shapes) == 1 else [7])

            non_greedy_no_spec._heylook_greedy = False
            acc_fb, toks_fb = mtp._speculative_walk_batch_deferred_greedy(
                CountingLM(),
                mx.zeros((1, 4, 4)),
                mx.array([[0, 1, 2]]),
                non_greedy_no_spec,
                [4],
            )
            assert proj_calls == [4]
            assert sample_shapes == [(1, 8), (1, 8)]
            assert (acc_fb, toks_fb) == ([1], [[0, 7]])
        finally:
            mtp._speculative_walk_batch_deferred_greedy = orig_walk

    def test_bind_mtp_drafter_and_non_gemma_leviathan_walk(self):
        import copy
        from types import SimpleNamespace

        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.speculative import mtp
        from mlx_vlm.speculative.drafters.mtp_base import AutoregressiveMTPDraftModel
        from heylook_llm.providers.common import mlx_vlm_patches, samplers

        mx.random.seed(7)
        target_logits = mx.array(
            [
                [2.3, 1.9, 1.3, 0.7, 0.1, -0.6, -1.2, -2.0],
                [1.4, 2.0, 1.1, 0.4, -0.2, -0.8, -1.5, -2.4],
                [0.9, 1.7, 2.1, 1.0, 0.2, -0.4, -1.0, -2.0],
                [1.8, 1.4, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0],
            ],
            dtype=mx.float32,
        )
        draft_logits = mx.array(
            [
                [2.0, 2.1, 1.2, 0.6, 0.0, -0.7, -1.1, -2.1],
                [1.2, 1.9, 1.3, 0.5, 0.1, -0.7, -1.4, -2.3],
                [1.0, 1.5, 1.8, 1.1, 0.2, -0.3, -1.1, -2.2],
            ],
            dtype=mx.float32,
        )

        class _FakeMTPCache:
            def __init__(self):
                self.offset = 0

            def trim(self, n):
                self.offset = max(0, self.offset - int(n))

        class _FakeAutoregressiveMTP(AutoregressiveMTPDraftModel):
            def make_cache(self):
                return [_FakeMTPCache()]

            def _forward_hidden(self, token_embed, hidden, tokens, caches):
                del token_embed, tokens
                steps = int(hidden.shape[1])
                step_offset = max(0, min(caches[0].offset, 2))
                caches[0].offset += steps
                return (
                    mx.zeros((1, steps, 4), dtype=mx.float32) + step_offset,
                    mx.zeros((1, steps, 4), dtype=mx.float32),
                )

            def _set_seed_from_hidden(self, hidden, sampler, greedy):
                logits = draft_logits[0:1][None, :, :]
                self._seed_token = (
                    mx.argmax(logits, axis=-1) if greedy else sampler(logits)
                )
                self._seed_hidden = hidden

            def _forward_tokens(self, tokens, hidden, token_dtype):
                del tokens
                caches = self._cache
                caches[0].offset += 1
                idx = min(max(self._round_appended + 1, 1), 2)
                return mx.array([[[idx]]], dtype=mx.float32), hidden

        drafter = _FakeAutoregressiveMTP(SimpleNamespace(block_size=4))
        drafter._lm_head_fn = (
            lambda h: draft_logits[int(h[0, 0, 0].item()) : int(h[0, 0, 0].item()) + 1][
                None, :, :
            ]
        )
        target = SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(embed_tokens=nn.Embedding(8, 4)),
                lm_head=lambda h: target_logits[: int(h.shape[1])][None, :, :],
            )
        )

        assert mlx_vlm_patches.bind_mtp_drafter(drafter)
        copied = copy.copy(drafter)
        copied.reset(target)
        assert getattr(copied, "_heylook_mtp_drafter", False)

        orig_walk = getattr(
            mtp._speculative_walk_batch_deferred_greedy,
            "_heylook_upstream",
            mtp._speculative_walk_batch_deferred_greedy,
        )
        try:
            mtp._speculative_walk_batch_deferred_greedy = orig_walk
            assert mlx_vlm_patches.install_mtp_single_row_fast_paths()

            sampler, _ = samplers.build(
                {"temperature": 0.9, "top_p": 0.95, "top_k": 5, "min_p": 0.0}
            )
            spec_probs = sampler._heylook_spec_probs
            lp_t = target_logits - mx.logsumexp(target_logits, axis=-1, keepdims=True)
            p_true, _ = spec_probs(lp_t, already_logprobs=True)
            mx.eval(p_true)
            p0 = p_true[0].tolist()

            # Deliberately plain LM without _heylook_gemma4_runtime
            plain_lm = SimpleNamespace(
                speculative_logits_from_hidden=lambda h: target_logits[: int(h.shape[1])][
                    None, :, :
                ]
            )

            # Prefill sets _seed_token + _heylook_seed_q (used as slot 0 of round 1)
            copied.prefill_from_target_hidden(
                mx.array([[1, 2]], dtype=mx.int32),
                mx.zeros((1, 2, 4), dtype=mx.float32),
                0,
                sampler,
                mx.int32,
                greedy=False,
            )
            assert copied._heylook_seed_q is not None
            assert getattr(sampler, "_heylook_captured_q", None) is None

            n_rounds = 3000
            counts0 = [0] * 8
            for _ in range(n_rounds):
                drafts = copied.draft_block(
                    0,
                    mx.zeros((1, 1, 4), dtype=mx.float32),
                    None,
                    4,
                    sampler,
                    mx.int32,
                    greedy=False,
                )
                assert getattr(sampler, "_heylook_captured_q", None) is None
                pending = getattr(sampler, "_heylook_pending_draft", None)
                assert pending is not None and pending[1].shape == (3, 8)
                acc, toks = mtp._speculative_walk_batch_deferred_greedy(
                    plain_lm, mx.zeros((1, 4, 4)), drafts, sampler, [4]
                )
                assert sampler._heylook_pending_draft is None
                counts0[toks[0][0]] += 1
                copied.accept_verified_tokens(
                    mx.zeros((1, 4, 4), dtype=mx.float32),
                    drafts,
                    acc[0],
                    toks[0],
                    sampler,
                    mx.int32,
                    greedy=False,
                )

            empirical0 = [c / n_rounds for c in counts0]
            assert max(abs(a - b) for a, b in zip(empirical0, p0)) < 0.035, (
                empirical0,
                p0,
            )
        finally:
            mtp._speculative_walk_batch_deferred_greedy = orig_walk

    def test_mtp_walk_applies_penalties_per_position_greedy_and_stochastic(self):
        import mlx.core as mx
        from mlx_vlm.speculative import mtp
        from heylook_llm.providers.common import mlx_vlm_patches, samplers

        orig_walk = getattr(
            mtp._speculative_walk_batch_deferred_greedy,
            "_heylook_upstream",
            mtp._speculative_walk_batch_deferred_greedy,
        )
        try:
            mtp._speculative_walk_batch_deferred_greedy = orig_walk
            assert mlx_vlm_patches.install_mtp_single_row_fast_paths()

            # Unpenalized argmax at pos 0, 1, 2, 3 would pick [1, 2, 3, 4].
            # gen_history=[1], draft=[2, 3, 0].
            # With strong penalties:
            # - pos 0 sees hist=[1] -> token 1 penalized -> argmax shifts to 2 (matches draft[0]=2)
            # - pos 1 sees hist=[1, 2] -> token 2 penalized -> argmax shifts to 3 (matches draft[1]=3)
            # - pos 2 sees hist=[1, 2, 3] -> token 3 penalized -> argmax shifts to 4 (rejects draft[2]=0)
            target_logits = mx.array(
                [
                    [-5.0, 5.0, 4.2, -5.0, -5.0, -5.0],
                    [-5.0, -5.0, 5.0, 4.2, -5.0, -5.0],
                    [-5.0, -5.0, -5.0, 5.0, 4.2, -5.0],
                    [-5.0, -5.0, -5.0, -5.0, 5.0, 1.0],
                ],
                dtype=mx.float32,
            )

            class PenLM:
                def speculative_logits_from_hidden(self, h):
                    del h
                    return target_logits[None, :, :]

            sampler, procs = samplers.build(
                {"temperature": 0.0, "presence_penalty": 2.0, "repetition_penalty": 1.5}
            )
            sampler._heylook_mtp_penalties = (procs, [1])
            acc, toks = mtp._speculative_walk_batch_deferred_greedy(
                PenLM(),
                mx.zeros((1, 4, 4)),
                mx.array([[2, 3, 0]], dtype=mx.int32),
                sampler,
                [8],
            )
            assert (acc, toks) == ([2], [[2, 3, 4]])

            # Stochastic path (Leviathan): same penalties block token 1 at pos 0.
            st_sampler, st_procs = samplers.build(
                {"temperature": 0.05, "presence_penalty": 2.0, "repetition_penalty": 1.5}
            )
            st_sampler._heylook_mtp_penalties = (st_procs, [1])
            q_probs = mx.array(
                [
                    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ],
                dtype=mx.float32,
            )
            st_sampler._heylook_pending_draft = (
                mx.array([[2, 3, 0]], dtype=mx.int32),
                q_probs,
            )
            acc_s, toks_s = mtp._speculative_walk_batch_deferred_greedy(
                PenLM(),
                mx.zeros((1, 4, 4)),
                mx.array([[2, 3, 0]], dtype=mx.int32),
                st_sampler,
                [8],
            )
            assert (acc_s, toks_s) == ([2], [[2, 3, 4]])
        finally:
            mtp._speculative_walk_batch_deferred_greedy = orig_walk

    def test_native_window_size_sdpa_matches_upstream_4d_mask(self, monkeypatch):
        import copy
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_vlm.models.cache import (
            BatchKVCache,
            BatchRotatingKVCache,
            KVCache,
            RotatingKVCache,
        )
        from mlx_vlm.models.gemma4.language import LanguageModel
        from heylook_llm.providers.common import gemma4_runtime, gemma4_vision

        mx.random.seed(23)
        cfg = self._tiny_config(
            hidden_size=128,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=64,
            global_head_dim=64,
            sliding_window=8,
            vocab_size=64,
            use_bidirectional_attention="vision",
            exact_speculative_verify=False,
        )
        lm_up = LanguageModel(cfg)
        lm_bd = copy.deepcopy(lm_up)
        lm_bd.load_weights(tree_flatten(lm_up.parameters()))
        assert (
            gemma4_runtime.bind_gemma4_runtime(type("M", (), {"language_model": lm_bd})())
            is True
        )
        assert lm_bd.model.layers[0].self_attn._heylook_sdpa_window_size == 8
        assert lm_bd.model.layers[1].self_attn._heylook_sdpa_window_size == 0

        native_ws = gemma4_vision.mlx_sdpa_supports_window_size()

        for expected_ndim, make_caches in (
            (4, lambda: [BatchRotatingKVCache(8, [0]), BatchKVCache([0])]),
            (2, lambda: [RotatingKVCache(8, keep=0), KVCache()]),
        ):
            cu, cb = make_caches(), make_caches()

            # 1. Cold prefill inside sliding_window=8.
            p1 = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
            out_up = lm_up(p1, cache=cu).logits
            out_bd = lm_bd(p1, cache=cb).logits
            mx.eval(out_up, out_bd)
            assert mx.allclose(out_up, out_bd, atol=1e-5).item()

            # 2. Suffix prefill crossing window_size=8 (5 -> 11 tokens).
            p2 = mx.array([[6, 7, 8, 9, 10, 11]], dtype=mx.int32)
            h_p2 = mx.random.normal((1, 6, 128))
            masks_suf = lm_bd.model._make_masks(h_p2, cb, None)
            if native_ws:
                assert masks_suf == ["causal", "causal"]
            else:
                assert isinstance(masks_suf[0], mx.array) and masks_suf[0].ndim == expected_ndim
            out_up = lm_up(p2, cache=cu).logits
            out_bd = lm_bd(p2, cache=cb).logits
            mx.eval(out_up, out_bd)
            assert mx.allclose(out_up, out_bd, atol=1e-5).item()

            # 3. Single-token decodes rotate/wrap the sliding cache buffer.
            for tok in (12, 13, 14):
                step = mx.array([[tok]], dtype=mx.int32)
                out_up = lm_up(step, cache=cu).logits
                out_bd = lm_bd(step, cache=cb).logits
                mx.eval(out_up, out_bd)
                assert mx.allclose(out_up, out_bd, atol=1e-5).item()

            # 4. N=3 multi-token verification AFTER rotation matches 4D masks.
            h_ver = mx.random.normal((1, 3, 128))
            masks_ver = lm_bd.model._make_masks(h_ver, cb, None)
            if native_ws:
                assert masks_ver == ["causal", "causal"]
            else:
                assert isinstance(masks_ver[0], mx.array) and masks_ver[0].ndim == expected_ndim
            ver = mx.array([[15, 16, 17]], dtype=mx.int32)
            out_up = lm_up(ver, cache=cu).logits
            out_bd = lm_bd(ver, cache=cb).logits
            mx.eval(out_up, out_bd)
            assert mx.allclose(out_up, out_bd, atol=1e-5).item()

        # Vision bidirectional overlay and padded B=2 always fall back to 4D array masks.
        mm_vis = mx.array([[0, 1, 1, 0, 0]], dtype=mx.int32)
        h_vis = mx.random.normal((1, 5, 128))
        c_vis = [BatchRotatingKVCache(8, [0]), BatchKVCache([0])]
        for m in lm_bd.model._make_masks(h_vis, c_vis, mm_vis):
            assert isinstance(m, mx.array) and m.ndim == 4
        h_pad = mx.random.normal((2, 4, 128))
        c_pad = [BatchRotatingKVCache(8, [0, 2]), BatchKVCache([0, 2])]
        for m in lm_bd.model._make_masks(h_pad, c_pad, None):
            assert isinstance(m, mx.array) and m.ndim == 4

        # Verify capability gate forwarding directly (covers both 0.32.4 & 0.32.5+ logic).
        recorded_ws = []
        orig_sdpa = mx.fast.scaled_dot_product_attention

        def spy_sdpa(q, k, v, *, scale, mask=None, sinks=None, window_size=-1):
            recorded_ws.append(window_size)
            return mx.zeros_like(q)

        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", spy_sdpa)
        # Re-bind once against spy signature so closure resolves updated gate cleanly.
        assert gemma4_vision.mlx_sdpa_supports_window_size() is True

        attn_slide = lm_bd.model.layers[0].self_attn
        x_in = mx.random.normal((1, 3, 128))

        # Unquantized sliding cache with mask="causal" forwards window_size=8.
        attn_slide(x_in, mask="causal", cache=RotatingKVCache(8, keep=0))
        assert recorded_ws[-1] == 8

        # Quantized cache must NOT forward window_size to raw mx.fast SDPA.
        class _FakeQuantCache:
            offset = 0
            bits = 4
            group_size = 64

            def update_and_fetch(self, k, v):
                return k, v

        from mlx_vlm.models import base as mlx_vlm_base

        base_calls = []
        monkeypatch.setattr(
            mlx_vlm_base,
            "scaled_dot_product_attention",
            lambda q, k, v, *, cache=None, scale=1.0, mask=None: (
                base_calls.append(type(cache).__name__) or orig_sdpa(q, k, v, scale=scale)
            ),
        )
        attn_slide(x_in, mask="causal", cache=_FakeQuantCache())
        assert base_calls[-1] == "_FakeQuantCache"

        # Disabled capability gate stands down cleanly without passing window_size.
        monkeypatch.setattr(gemma4_vision, "mlx_sdpa_supports_window_size", lambda: False)
        monkeypatch.setattr(gemma4_runtime, "mlx_sdpa_supports_window_size", lambda: False)
        c_rot_past = RotatingKVCache(8, keep=0)
        c_rot_past.update_and_fetch(mx.zeros((1, 2, 10, 64)), mx.zeros((1, 2, 10, 64)))
        masks_off = lm_bd.model._make_masks(x_in, [c_rot_past, KVCache()], None)
        assert isinstance(masks_off[0], mx.array) and masks_off[0].ndim == 2
        attn_slide(x_in, mask="causal", cache=RotatingKVCache(8, keep=0))
        assert len(base_calls) == 2

    def test_adaptive_8bit_qmv_stands_down_when_native_probe_wins(self, monkeypatch):
        import copy
        import mlx.nn as nn
        from mlx_vlm.models.gemma4.language import LanguageModel
        from heylook_llm.providers.common import gemma4_runtime

        cfg = self._tiny_config(
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=32,
            global_head_dim=32,
            vocab_size=64,
        )
        base_lm = LanguageModel(cfg)
        nn.quantize(base_lm, group_size=64, bits=8)

        monkeypatch.setattr(gemma4_runtime, "MIN_QMV_OUT_ROWS", 64)

        # Native probe wins -> skip 8-bit MLP & LM head hoisted kernels while keeping
        # attention/shared_kv/verify_hidden/masks and _heylook_gemma4_runtime=True.
        lm_native = copy.deepcopy(base_lm)
        monkeypatch.setattr(gemma4_runtime, "_native_8bit_qmv_beats_hoisted", lambda embed=None: True)
        assert (
            gemma4_runtime.bind_gemma4_runtime(
                type("M", (), {"language_model": lm_native})(),
                min_out_rows=64,
            )
            is True
        )
        assert lm_native._heylook_gemma4_runtime is True
        assert getattr(lm_native.model.layers[0].self_attn, "_heylook_gemma4_attn", False) is True
        assert getattr(lm_native.model.layers[0].mlp, "_heylook_gemma4_mlp", False) is False
        assert (
            getattr(
                getattr(lm_native.logits_from_hidden, "__func__", None),
                "_heylook_patch",
                None,
            )
            is None
        )

        # Native probe slower -> bind hoisted 8-bit MLP & LM head kernels as usual.
        lm_hoisted = copy.deepcopy(base_lm)
        monkeypatch.setattr(gemma4_runtime, "_native_8bit_qmv_beats_hoisted", lambda embed=None: False)
        assert (
            gemma4_runtime.bind_gemma4_runtime(
                type("M", (), {"language_model": lm_hoisted})(),
                min_out_rows=64,
            )
            is True
        )
        assert lm_hoisted._heylook_gemma4_runtime is True
        assert getattr(lm_hoisted.model.layers[0].mlp, "_heylook_gemma4_mlp", False) is True
        assert (
            getattr(
                getattr(lm_hoisted.logits_from_hidden, "__func__", None),
                "_heylook_patch",
                None,
            )
            == gemma4_runtime._PATCH_LOGITS
        )

    def test_buffered_and_rotated_sliding_masks(self, monkeypatch):
        import copy
        import mlx.core as mx
        from mlx_vlm.models.cache import (
            BatchKVCache,
            BatchRotatingKVCache,
            BufferedRotatingKVCache,
            KVCache,
            RotatingKVCache,
        )
        from mlx_vlm.models.gemma4.language import LanguageModel
        from heylook_llm.providers.common import gemma4_runtime, gemma4_vision

        cfg = self._tiny_config(
            hidden_size=128,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            head_dim=32,
            global_head_dim=32,
            sliding_window=8,
            vocab_size=64,
        )
        lm_up = LanguageModel(cfg)
        lm_bd = copy.deepcopy(lm_up)
        gemma4_runtime.bind_gemma4_runtime(type("M", (), {"language_model": lm_bd})())

        cu = [BufferedRotatingKVCache(8, keep=0, buffer_size=16), KVCache()]
        cb = [BufferedRotatingKVCache(8, keep=0, buffer_size=16), KVCache()]
        prefix = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], dtype=mx.int32)
        out_u0 = lm_up(prefix, cache=cu).logits
        out_b0 = lm_bd(prefix, cache=cb).logits
        mx.eval(out_u0, out_b0)
        assert mx.allclose(out_u0, out_b0, atol=1e-5).item()

        # Check n=1 and n=5 past sliding_window=8 both with native window_size=False and real probe.
        for gate_val in (False, gemma4_vision.mlx_sdpa_supports_window_size()):
            monkeypatch.setattr(gemma4_vision, "mlx_sdpa_supports_window_size", lambda g=gate_val: g)
            monkeypatch.setattr(gemma4_runtime, "mlx_sdpa_supports_window_size", lambda g=gate_val: g)

            cu_s = copy.deepcopy(cu)
            cb_s = copy.deepcopy(cb)
            step1 = mx.array([[11]], dtype=mx.int32)
            m1 = lm_bd.model._make_masks(mx.zeros((1, 1, 128)), cb_s, None)
            if gate_val:
                assert m1 == ["causal", None]
            else:
                assert isinstance(m1[0], mx.array) and m1[0].ndim == 2
            lu1 = lm_up(step1, cache=cu_s).logits
            lb1 = lm_bd(step1, cache=cb_s).logits
            mx.eval(lu1, lb1)
            assert mx.allclose(lu1, lb1, atol=1e-5).item()

            step5 = mx.array([[12, 13, 14, 15, 16]], dtype=mx.int32)
            m5 = lm_bd.model._make_masks(mx.zeros((1, 5, 128)), cb_s, None)
            if gate_val:
                assert m5 == ["causal", "causal"]
            else:
                assert isinstance(m5[0], mx.array) and m5[0].ndim == 2
            lu5 = lm_up(step5, cache=cu_s).logits
            lb5 = lm_bd(step5, cache=cb_s).logits
            mx.eval(lu5, lb5)
            assert mx.allclose(lu5, lb5, atol=1e-5).item()

        # Verify rotated BatchRotatingKVCache / RotatingKVCache (n > 1):
        # without native window_size= they fall back to array masks; with native window_size= they use "causal".
        rot_batch = BatchRotatingKVCache(8, [0])
        rot_batch.update_and_fetch(mx.zeros((1, 2, 8, 32)), mx.zeros((1, 2, 8, 32)))
        rot_batch.update_and_fetch(mx.zeros((1, 2, 1, 32)), mx.zeros((1, 2, 1, 32)))
        assert rot_batch.rotated is True

        rot_plain = RotatingKVCache(8, keep=0)
        rot_plain.update_and_fetch(mx.zeros((1, 2, 8, 32)), mx.zeros((1, 2, 8, 32)))
        rot_plain.update_and_fetch(mx.zeros((1, 2, 1, 32)), mx.zeros((1, 2, 1, 32)))
        assert rot_plain.offset == 9 and rot_plain._idx < rot_plain.offset

        monkeypatch.setattr(gemma4_vision, "mlx_sdpa_supports_window_size", lambda: False)
        monkeypatch.setattr(gemma4_runtime, "mlx_sdpa_supports_window_size", lambda: False)
        masks_rot_off = lm_bd.model._make_masks(
            mx.zeros((1, 3, 128)), [rot_batch, BatchKVCache([0])], None
        )
        assert isinstance(masks_rot_off[0], mx.array) and masks_rot_off[0].ndim == 4
        masks_plain_off = lm_bd.model._make_masks(
            mx.zeros((1, 3, 128)), [rot_plain, KVCache()], None
        )
        assert isinstance(masks_plain_off[0], mx.array) and masks_plain_off[0].ndim == 2

        monkeypatch.setattr(gemma4_vision, "mlx_sdpa_supports_window_size", lambda: True)
        monkeypatch.setattr(gemma4_runtime, "mlx_sdpa_supports_window_size", lambda: True)
        assert lm_bd.model._make_masks(
            mx.zeros((1, 3, 128)), [rot_batch, BatchKVCache([0])], None
        ) == ["causal", "causal"]
        assert lm_bd.model._make_masks(
            mx.zeros((1, 3, 128)), [rot_plain, KVCache()], None
        ) == ["causal", "causal"]
