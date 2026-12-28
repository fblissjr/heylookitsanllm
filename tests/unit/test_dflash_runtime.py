"""Unit tests for B=1 DFlash / DFlash2 runtime, Qwen4 capture hooks, and lossless verification."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _require_mlx_metal() -> None:
    from helpers.metal import require_metal

    require_metal("MLX Metal device unavailable")


def _tiny_qwen4_text_config():
    from heylook_llm.models.qwen4.config import Qwen4TextConfig as TextConfig

    return TextConfig(
        model_type="qwen4_moe_text",
        hidden_size=32,
        num_hidden_layers=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        num_experts=4,
        num_experts_per_tok=2,
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=128,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        ple_conv_kernel_size=2,
        linear_conv_kernel_dim=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        full_attention_interval=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=4,
        eos_token_id=63,
        tie_word_embeddings=False,
        rope_parameters={
            "type": "default",
            "mrope_section": [1, 1, 2],
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
        },
    )


def _tiny_qwen4_outer_config(tcfg):
    return SimpleNamespace(
        text_config=tcfg,
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
    )


def _tiny_dflash2_params(
    *,
    hidden_size: int = 32,
    vocab_size: int = 64,
    target_layer_ids: list[int] | None = None,
    sliding_window: int = 4,
    is_causal: bool = True,
    block_size: int = 4,
) -> dict:
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 2,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden_size // 4,
        "vocab_size": vocab_size,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "is_causal": is_causal,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": sliding_window,
        "num_target_layers": None,
        "dflash_config": {
            "block_size": block_size,
            "target_layer_ids": target_layer_ids if target_layer_ids is not None else [0, 2],
            "num_target_layers": None,
            "mask_token_id": 63,
            "conv_kernel_size": 2,
            "conv_group_size": 8,
            "selector_rank": 16,
            "selector_top_k": 8,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }


class TestDFlash2ConfigCompat:
    def test_causal_sliding_window_config_loads(self):
        from heylook_llm.models._primitives.dflash import DFlash2Config

        cfg = DFlash2Config.from_dict(_tiny_dflash2_params(is_causal=True))
        assert cfg.is_causal is True
        assert cfg.layer_types == ["sliding_attention", "sliding_attention"]
        assert cfg.target_layer_ids == [0, 2]
        assert cfg.block_size == 4

    def test_causal_non_sliding_config_rejected(self):
        from heylook_llm.models._primitives.dflash import DFlash2Config

        params = _tiny_dflash2_params(is_causal=True)
        params["layer_types"] = ["full_attention", "full_attention"]
        with pytest.raises(ValueError, match="sliding_attention"):
            DFlash2Config.from_dict(params)

    def test_causal_default_runtime_block_size_and_quantize_switch(self, monkeypatch):
        import mlx.core as mx
        import mlx.nn as nn
        from heylook_llm.models._primitives.dflash import DFlash2Config, DFlash2DraftModel
        from heylook_llm.providers.common.dflash_runtime import (
            maybe_quantize_dflash_drafter,
        )

        cfg_default = DFlash2Config.from_dict(_tiny_dflash2_params(is_causal=True, block_size=8))
        assert cfg_default.runtime_block_size == 4

        params_explicit = _tiny_dflash2_params(is_causal=True, block_size=8)
        params_explicit["dflash_config"]["runtime_block_size"] = 5
        cfg_explicit = DFlash2Config.from_dict(params_explicit)
        assert cfg_explicit.runtime_block_size == 5

        dcfg = DFlash2Config.from_dict(_tiny_dflash2_params(hidden_size=64, is_causal=True))
        drafter_off = DFlash2DraftModel(dcfg)
        monkeypatch.setenv("HEYLOOK_DFLASH_QUANT", "off")
        assert maybe_quantize_dflash_drafter(drafter_off) == 0
        assert isinstance(drafter_off.fc, nn.Linear)

        drafter_q4 = DFlash2DraftModel(dcfg)
        monkeypatch.delenv("HEYLOOK_DFLASH_QUANT", raising=False)
        assert maybe_quantize_dflash_drafter(drafter_q4) > 0
        assert isinstance(drafter_q4.fc, nn.QuantizedLinear)
        assert isinstance(drafter_q4.candidate_selector.predecessor_codebook, nn.Embedding)
        mx.eval(drafter_q4.parameters())


class TestQwen4DFlashCaptureAndVerify:
    def test_prefill_one_token_tail_and_verify_capture_next_attn_input(self, monkeypatch):
        import mlx.core as mx
        from heylook_llm.models.qwen4 import language as q4
        from heylook_llm.models._primitives.dflash import DFlash2Config, DFlash2DraftModel
        from heylook_llm.providers.common.dflash_runtime import (
            bind_dflash_target,
        )

        mx.random.seed(11)
        tcfg = _tiny_qwen4_text_config()
        lm = q4.Qwen4LanguageModel(tcfg)
        lm.eval()
        wrapper = SimpleNamespace(language_model=lm)

        dcfg = DFlash2Config.from_dict(_tiny_dflash2_params(target_layer_ids=[0, 2]))
        drafter = DFlash2DraftModel(dcfg)
        drafter.bind(wrapper)
        drafter.eval()
        mx.eval(lm.parameters(), drafter.parameters())

        assert bind_dflash_target(wrapper, drafter, "dflash") is True

        # Record the exact mixed input passed into layers 1 (linear+PLE) and 3 (full attn).
        recorded_attn_inputs: dict[int, list[mx.array]] = {1: [], 3: []}
        orig_gdn_call = q4.Qwen4GatedDeltaNet.__call__
        orig_attn_call = q4.Qwen4Attention.__call__

        def _spy_gdn(self_gdn, x, *args, **kwargs):
            if lm.model.layers[1].linear_attn is self_gdn:
                recorded_attn_inputs[1].append(x)
            return orig_gdn_call(self_gdn, x, *args, **kwargs)

        def _spy_attn(self_attn, x, *args, **kwargs):
            if lm.model.layers[3].self_attn is self_attn:
                recorded_attn_inputs[3].append(x)
            return orig_attn_call(self_attn, x, *args, **kwargs)

        monkeypatch.setattr(q4.Qwen4GatedDeltaNet, "__call__", _spy_gdn)
        monkeypatch.setattr(q4.Qwen4Attention, "__call__", _spy_attn)

        cache = lm.make_cache()
        # 1. Multi-token prefill
        prefill_ids = mx.array([[1, 2, 3]], dtype=mx.int32)
        out = lm(prefill_ids, cache=cache, capture_layer_ids=[0, 2])
        assert out.hidden_states is not None and len(out.hidden_states) == 2
        mx.eval(out.hidden_states)
        assert mx.allclose(out.hidden_states[0], recorded_attn_inputs[1][-1], atol=1e-5).item()
        assert mx.allclose(out.hidden_states[1], recorded_attn_inputs[3][-1], atol=1e-5).item()

        # 2. 1-token prefill tail (must not drop capture_layer_ids via _batch_invariant_decode)
        tail_ids = mx.array([[4]], dtype=mx.int32)
        tail_out = lm(tail_ids, cache=cache, capture_layer_ids=[0, 2])
        assert tail_out.hidden_states is not None and len(tail_out.hidden_states) == 2
        assert tail_out.hidden_states[0].shape == (1, 1, 32)
        assert tail_out.hidden_states[1].shape == (1, 1, 32)
        mx.eval(tail_out.hidden_states)
        assert mx.allclose(tail_out.hidden_states[0], recorded_attn_inputs[1][-1], atol=1e-5).item()
        assert mx.allclose(tail_out.hidden_states[1], recorded_attn_inputs[3][-1], atol=1e-5).item()

        # 3. Verify forward captures exact same next-layer mixed input and rolls back cleanly
        replay = lm.make_cache()
        lm(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=replay)

        captured, logits_hidden, logits, tx = lm._heylook_verify_dflash(
            mx.array([[5, 6, 7]], dtype=mx.int32),
            cache,
            [0, 2],
            skip_logits=False,
        )
        assert len(captured) == 2
        assert captured[0].shape == (1, 3, 32)
        assert logits.shape == (1, 3, 64)
        mx.eval(captured, logits)

        # Roll back to accept=0 (commit token 5 only) and compare against serial replay.
        lm.rollback_speculative_cache(cache, tx, accepted=0, block_size=3)
        serial_5 = lm(mx.array([[5]], dtype=mx.int32), cache=replay, capture_layer_ids=[0, 2])
        mx.eval(serial_5.hidden_states, serial_5.logits)
        assert mx.allclose(captured[0][:, :1], serial_5.hidden_states[0], atol=1e-3).item()
        assert mx.allclose(captured[1][:, :1], serial_5.hidden_states[1], atol=1e-3).item()

        got_next = lm(mx.array([[8]], dtype=mx.int32), cache=cache)
        want_next = lm(mx.array([[8]], dtype=mx.int32), cache=replay)
        mx.eval(got_next.logits, want_next.logits)
        assert mx.allclose(got_next.logits, want_next.logits, rtol=1e-3, atol=1e-3).item()


class TestDFlashSessionAndSlidingMask:
    def test_causal_sliding_window_mask_matches_exact_positions_after_wrap(self, monkeypatch):
        import mlx.core as mx
        from heylook_llm.models.qwen4 import language as q4
        from heylook_llm.models._primitives.dflash import DFlash2Config, DFlash2DraftModel
        from heylook_llm.providers.common.dflash_runtime import (
            DFlashPrefiller,
            _dflash_draft_hidden,
        )

        mx.random.seed(19)
        tcfg = _tiny_qwen4_text_config()
        lm = q4.Qwen4LanguageModel(tcfg)
        wrapper = SimpleNamespace(language_model=lm)
        dcfg = DFlash2Config.from_dict(
            _tiny_dflash2_params(target_layer_ids=[0, 2], sliding_window=4, is_causal=True)
        )
        drafter = DFlash2DraftModel(dcfg)
        drafter.bind(wrapper)
        mx.eval(drafter.parameters())

        prefiller = DFlashPrefiller(wrapper, drafter, cached_len=0)
        # Ingest 6 tokens in two chunks (> sliding_window=4) so cache wraps/compacts.
        prefiller.feed_chunk([mx.random.normal((1, 4, 32)), mx.random.normal((1, 4, 32))])
        prefiller.feed_chunk([mx.random.normal((1, 2, 32)), mx.random.normal((1, 2, 32))])
        assert all(c.offset == 6 for c in prefiller.draft_cache)

        recorded_masks = []
        real_sdpa = mx.fast.scaled_dot_product_attention

        def _spy_sdpa(q, k, v, *, scale, mask=None, sinks=None):
            recorded_masks.append((int(k.shape[2]), mask))
            return real_sdpa(q, k, v, scale=scale, mask=mask, sinks=sinks)

        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _spy_sdpa)
        # Block length L=4 with window=4 -> keeps 3 context tokens + 4 block tokens = 7 keys.
        # Query j in 0..3 attends keys [j .. j+3] (exact window of 4!).
        out = _dflash_draft_hidden(
            prefiller.draft, mx.array([[5, 63, 63, 63]], dtype=mx.int32), prefiller.draft_cache
        )
        mx.eval(out)
        key_len, mask = recorded_masks[0]
        assert key_len == 7
        assert isinstance(mask, mx.array)
        visible = [[i for i, v in enumerate(row) if v] for row in mask.tolist()]
        assert visible == [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            [2, 3, 4, 5],
            [3, 4, 5, 6],
        ]

    def test_dflash_session_greedy_matches_serial_and_nongreedy_runs_block_verify(self, monkeypatch):
        import mlx.core as mx
        from heylook_llm.models.qwen4 import language as q4
        from heylook_llm.models._primitives.dflash import DFlash2Config, DFlash2DraftModel
        from heylook_llm.providers.common import samplers as hl_samplers
        from heylook_llm.providers.common.dflash_runtime import (
            DFlashPrefiller,
            DFlashSession,
            bind_dflash_target,
        )

        mx.random.seed(23)
        tcfg = _tiny_qwen4_text_config()
        lm = q4.Qwen4LanguageModel(tcfg)
        lm.eval()
        wrapper = SimpleNamespace(language_model=lm)
        dcfg = DFlash2Config.from_dict(
            _tiny_dflash2_params(target_layer_ids=[0, 2], sliding_window=16, is_causal=True)
        )
        drafter = DFlash2DraftModel(dcfg)
        drafter.bind(wrapper)
        drafter.eval()
        mx.eval(lm.parameters(), drafter.parameters())
        bind_dflash_target(wrapper, drafter, "dflash")

        prompt = mx.array([[1, 2, 3, 4]], dtype=mx.int32)

        # Reference serial greedy output (10 tokens)
        ref_cache = lm.make_cache()
        ref_out = lm(prompt, cache=ref_cache)
        tok = int(mx.argmax(ref_out.logits[:, -1, :], axis=-1).item())
        ref_tokens = [tok]
        for _ in range(9):
            step = lm(mx.array([[tok]], dtype=mx.int32), cache=ref_cache)
            tok = int(mx.argmax(step.logits[:, -1, :], axis=-1).item())
            ref_tokens.append(tok)

        # DFlashSession greedy output must match serial token-for-token!
        cache = lm.make_cache()
        prefiller = DFlashPrefiller(wrapper, drafter, cached_len=0)
        p_out = lm(prompt, cache=cache, capture_layer_ids=[0, 2])
        prefiller.feed_chunk(p_out.hidden_states)
        first_tok = int(mx.argmax(p_out.logits[:, -1, :], axis=-1).item())
        greedy_sampler, _ = hl_samplers.build({"temperature": 0.0})

        session = DFlashSession(
            wrapper,
            drafter,
            cache,
            first_tok,
            4,
            greedy_sampler,
            mx.int32,
            True,
            prefiller=prefiller,
        )
        got_tokens = [first_tok]
        while len(got_tokens) < 10:
            res = session.step(10 - len(got_tokens), len(got_tokens), stop_tokens=set())
            got_tokens.extend(res.emitted_tokens)
        assert got_tokens == ref_tokens
        assert all(c.offset == session.position for c in session.draft_cache)

        # Non-greedy with SparseDraftProbs + block_verify must also complete cleanly.
        cache_ng = lm.make_cache()
        prefiller_ng = DFlashPrefiller(wrapper, drafter, cached_len=0)
        p_out_ng = lm(prompt, cache=cache_ng, capture_layer_ids=[0, 2])
        prefiller_ng.feed_chunk(p_out_ng.hidden_states)
        ng_sampler, _ = hl_samplers.build(
            {"temperature": 1.0, "top_p": 0.95, "top_k": 10, "min_p": 0.05}
        )
        session_ng = DFlashSession(
            wrapper,
            drafter,
            cache_ng,
            first_tok,
            4,
            ng_sampler,
            mx.int32,
            False,
            prefiller=prefiller_ng,
        )
        emitted_ng = [first_tok]
        while len(emitted_ng) < 8:
            res = session_ng.step(8 - len(emitted_ng), len(emitted_ng), stop_tokens=set())
            emitted_ng.extend(res.emitted_tokens)
        assert len(emitted_ng) == 8
        assert all(c.offset == session_ng.position for c in session_ng.draft_cache)

        # Drafter cache snapshot round-trips through PrefixCacheStore.
        from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

        store = PrefixCacheStore(memory_max_bytes=0, max_entries=4)
        snap_kw = session_ng.drafter_cache_for_store(session_ng.position)
        assert snap_kw.get("drafter_target_len") == session_ng.position
        tokens_stored = list(range(session_ng.position))
        mx.eval([c.state for c in cache_ng], [c.state for c in session_ng.draft_cache])
        assert store.store(tokens_stored, cache_ng, **snap_kw) is True
        restored = store.lookup_full(tokens_stored + [99], use_buffered_rotating=True)
        assert restored.matched_tokens == session_ng.position
        assert restored.drafter_layers is not None
        assert len(restored.drafter_layers) == 2
        assert all(int(c.offset) == session_ng.position for c in restored.drafter_layers)

        # dflash_b1_supported accepts real DFlash2 drafters on rollback-capable targets.
        from heylook_llm.providers.common.dflash_runtime import dflash_b1_supported

        assert dflash_b1_supported(wrapper, drafter) is True

    def test_dflash2_conv_metal_kernel_matches_upstream_and_respects_env_off(self, monkeypatch):
        import mlx.core as mx
        from heylook_llm.models._primitives.dflash import GroupedDynamicCausalConv
        from heylook_llm.providers.common.dflash_runtime import (
            _dflash2_conv_finish,
            _dflash2_conv_prepare,
        )

        mx.random.seed(31)
        conv = GroupedDynamicCausalConv(hidden_size=64, kernel_size=2, group_size=16)
        conv.base_kernel = mx.random.normal(conv.base_kernel.shape).astype(mx.bfloat16)
        conv.kernel_projection.weight = conv.kernel_projection.weight.astype(mx.bfloat16)
        x = mx.random.normal((1, 5, 64)).astype(mx.bfloat16)
        y = mx.random.normal((1, 5, 64)).astype(mx.bfloat16)
        mx.eval(conv.parameters(), x, y)

        ref_prep, ref_k = conv.prepare(x)
        ref_fin = conv.finish(y, ref_k)
        got_prep, got_k = _dflash2_conv_prepare(conv, x, use_kernel=True)
        got_fin = _dflash2_conv_finish(conv, y, got_k, use_kernel=True)
        mx.eval(ref_prep, ref_fin, got_prep, got_fin)
        assert mx.array_equal(got_prep, ref_prep).item()
        assert mx.array_equal(got_fin, ref_fin).item()

        # Verify use_kernel=False bypasses Metal kernel and calls conv.prepare/finish.
        calls = []
        orig_prep = conv.prepare
        monkeypatch.setattr(conv, "prepare", lambda h: (calls.append("prep"), orig_prep(h))[1])
        _dflash2_conv_prepare(conv, x, use_kernel=False)
        assert calls == ["prep"]

    def test_detach_drafter_target_refs_and_mlx_provider_unload(self):
        from heylook_llm.providers.common.dflash_runtime import detach_drafter_target_refs
        from heylook_llm.providers.mlx_provider import MLXProvider

        # No-op on None
        detach_drafter_target_refs(None)

        inner = SimpleNamespace(embed_tokens=object(), lm_head=object())
        drafter = SimpleNamespace(
            embed_tokens=object(),
            lm_head=object(),
            argmax_from_hidden=lambda h: h,
            _input_embed=object(),
            _lm_head_fn=object(),
            _fused_context_kv_weight=object(),
            model=inner,
        )
        detach_drafter_target_refs((drafter, "dflash"))
        for attr in (
            "embed_tokens",
            "lm_head",
            "argmax_from_hidden",
            "_input_embed",
            "_lm_head_fn",
            "_fused_context_kv_weight",
        ):
            assert getattr(drafter, attr) is None
        assert inner.embed_tokens is None and inner.lm_head is None

        # End-to-end through MLXProvider.unload(drain=False)
        import threading

        p = MLXProvider.__new__(MLXProvider)
        p.model_id = "test-dflash-unload"
        p._active_lock = threading.Lock()
        p._active_generations = 0
        p._strategies = {}
        p._apc = None
        drafter2 = SimpleNamespace(embed_tokens=object(), lm_head=object())
        p._draft = (drafter2, "dflash")
        p._prefix_snapshot_report = None
        lm = SimpleNamespace(_heylook_verify_dflash=lambda *a: None)
        p.model = SimpleNamespace(language_model=lm)

        p.unload(drain=False)
        assert p._draft is None
        assert drafter2.embed_tokens is None and drafter2.lm_head is None
        assert not hasattr(lm, "_heylook_verify_dflash")


@pytest.mark.unit
def test_dflash_b1_supported_and_load_drafter_fail_closed(monkeypatch):
    """dflash_b1_supported rejects targets lacking rollback_speculative_cache or d2t drafters,
    and MLXProvider._load_drafter fails closed with drafter_skipped on unsupported drafters."""
    from types import SimpleNamespace
    from heylook_llm.providers.common import dflash_runtime, mlx_loader
    from heylook_llm.providers.mlx_provider import MLXProvider

    def _make_attn(*, with_project_kv: bool = True, is_sliding: bool = False, is_causal: bool = False, sliding_window=None):
        attrs = dict(
            q_proj=lambda x: x,
            o_proj=lambda x: x,
            q_norm=lambda x: x,
            k_norm=lambda x: x,
            is_sliding=is_sliding,
            is_causal=is_causal,
            sliding_window=sliding_window,
            scale=0.125,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
        )
        if with_project_kv:
            attrs["_project_kv"] = lambda x: (x, x)
        return SimpleNamespace(**attrs)

    def _make_layer(attn):
        return SimpleNamespace(
            input_layernorm=lambda x: x,
            post_attention_layernorm=lambda x: x,
            mlp=lambda x: x,
            self_attn=attn,
        )

    good_lm = SimpleNamespace(rollback_speculative_cache=lambda *a, **k: None)
    good_model = SimpleNamespace(language_model=good_lm)
    good_drafter = SimpleNamespace(
        config=SimpleNamespace(target_layer_ids=[0, 2], mask_token_id=0),
        _embed_input_tokens=lambda x: x,
        _logits=lambda x: x,
        reset=lambda *a, **k: [],
        layers=[_make_layer(_make_attn())],
        norm=lambda x: x,
        rope=lambda x, offset=0: x,
        fc=lambda x: x,
        hidden_norm=lambda x: x,
    )
    assert dflash_runtime.dflash_b1_supported(good_model, good_drafter) is True

    # Attention missing _project_kv (e.g. MuseGlimmerAssistantAttention) -> False
    no_proj_kv = SimpleNamespace(**{**vars(good_drafter), "layers": [_make_layer(_make_attn(with_project_kv=False))]})
    assert dflash_runtime.dflash_b1_supported(good_model, no_proj_kv) is False

    # Sliding non-causal attention (e.g. Muse-Glimmer 1.5 DFlash-2) -> True
    non_causal_swa = SimpleNamespace(
        **{**vars(good_drafter), "layers": [_make_layer(_make_attn(is_sliding=True, is_causal=False, sliding_window=64))]}
    )
    assert dflash_runtime.dflash_b1_supported(good_model, non_causal_swa) is True

    # Sliding attention with invalid window <= 1 -> False
    bad_swa_win = SimpleNamespace(
        **{**vars(good_drafter), "layers": [_make_layer(_make_attn(is_sliding=True, is_causal=False, sliding_window=1))]}
    )
    assert dflash_runtime.dflash_b1_supported(good_model, bad_swa_win) is False

    # Target without rollback_speculative_cache -> False
    no_rollback = SimpleNamespace(language_model=SimpleNamespace())
    assert dflash_runtime.dflash_b1_supported(no_rollback, good_drafter) is False

    # Reduced-vocab d2t drafter -> False
    d2t_drafter = SimpleNamespace(**vars(good_drafter), d2t=object())
    assert dflash_runtime.dflash_b1_supported(good_model, d2t_drafter) is False

    # MLXProvider._load_drafter fails closed on unknown kind and unsupported dflash target
    # BEFORE invoking maybe_quantize_dflash_drafter or bind_dflash_target.
    monkeypatch.setattr(mlx_loader, "_registry_validate_drafter", lambda *a, **k: None)

    p_unknown = MLXProvider("test-model", {"draft_model_path": "/tmp/fake-eagle"}, verbose=False)
    p_unknown.model = good_model
    p_unknown.drafter_skipped = None
    monkeypatch.setattr(mlx_loader, "_registry_load_drafter", lambda _p: (object(), "eagle3"))
    assert p_unknown._load_drafter() is None
    assert p_unknown.drafter_skipped and "not supported by b1_runner" in p_unknown.drafter_skipped

    quant_or_bind_called = []
    monkeypatch.setattr(dflash_runtime, "maybe_quantize_dflash_drafter", lambda _d: quant_or_bind_called.append("quant"))
    monkeypatch.setattr(dflash_runtime, "bind_dflash_target", lambda *a, **k: quant_or_bind_called.append("bind"))

    p_dflash = MLXProvider("test-inkling", {"draft_model_path": "/tmp/fake-dflash"}, verbose=False)
    p_dflash.model = good_model
    p_dflash.drafter_skipped = None
    monkeypatch.setattr(mlx_loader, "_registry_load_drafter", lambda _p: (no_proj_kv, "dflash"))
    assert p_dflash._load_drafter() is None
    assert p_dflash.drafter_skipped and "not supported by b1_runner" in p_dflash.drafter_skipped
    assert quant_or_bind_called == []


def test_dflash_skips_anchor_norm_before_lm_head(monkeypatch):
    import mlx.core as mx
    from heylook_llm.models.qwen4 import language as q4
    from heylook_llm.models._primitives.dflash import DFlash2Config, DFlash2DraftModel
    from heylook_llm.providers.common import samplers as hl_samplers
    from heylook_llm.providers.common.dflash_runtime import (
        DFlashPrefiller,
        DFlashSession,
        _dflash_draft_hidden,
        bind_dflash_target,
    )

    mx.random.seed(41)
    tcfg = _tiny_qwen4_text_config()
    lm = q4.Qwen4LanguageModel(tcfg)
    wrapper = SimpleNamespace(language_model=lm)
    dcfg = DFlash2Config.from_dict(
        _tiny_dflash2_params(target_layer_ids=[0, 2], sliding_window=16, is_causal=True, block_size=4)
    )
    drafter = DFlash2DraftModel(dcfg)
    drafter.bind(wrapper)
    mx.eval(lm.parameters(), drafter.parameters())
    bind_dflash_target(wrapper, drafter, "dflash")

    prompt = mx.array([[1, 2, 3]], dtype=mx.int32)
    cache = lm.make_cache()
    prefiller = DFlashPrefiller(wrapper, drafter, cached_len=0)
    p_out = lm(prompt, cache=cache, capture_layer_ids=[0, 2])
    prefiller.feed_chunk(p_out.hidden_states)

    norm_shapes: list[tuple[int, ...]] = []
    real_norm = prefiller.draft.norm

    def _spy_norm(h):
        norm_shapes.append(tuple(int(d) for d in h.shape))
        return real_norm(h)

    monkeypatch.setattr(prefiller.draft, "norm", _spy_norm)

    # Full block vs skip_anchor_norm=True must match bit-identically on drafted rows 1..3.
    block_in = mx.array([[4, 63, 63, 63]], dtype=mx.int32)
    c_full = prefiller.draft.make_cache()
    c_skip = prefiller.draft.make_cache()
    for cf, cs, src in zip(c_full, c_skip, prefiller.draft_cache):
        cf.keys, cf.values, cf.offset = mx.array(src.keys), mx.array(src.values), int(src.offset)
        if hasattr(src, "_idx"):
            cf._idx = int(src._idx)
        cs.keys, cs.values, cs.offset = mx.array(src.keys), mx.array(src.values), int(src.offset)
        if hasattr(src, "_idx"):
            cs._idx = int(src._idx)

    full_h = _dflash_draft_hidden(prefiller.draft, block_in, c_full, skip_anchor_norm=False)
    skip_h = _dflash_draft_hidden(prefiller.draft, block_in, c_skip, skip_anchor_norm=True)
    mx.eval(full_h, skip_h)
    assert norm_shapes == [(1, 4, 32), (1, 3, 32)]
    assert mx.array_equal(full_h[:, 1:], skip_h).item()

    # DFlashSession._draft_block normalizes only the 3 drafted rows, not the anchor row.
    norm_shapes.clear()
    greedy_sampler, _ = hl_samplers.build({"temperature": 0.0})
    session = DFlashSession(
        wrapper, drafter, cache, 4, 4, greedy_sampler, mx.int32, True, prefiller=prefiller
    )
    proposals, _ = session._draft_block(4, 4)
    mx.eval(proposals)
    assert proposals.shape == (1, 3)
    assert norm_shapes == [(1, 3, 32)]
