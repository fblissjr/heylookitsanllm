"""Unit tests for native Muse-Glimmer (1.0 & 1.5) and Stage 1 engine fixes."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from heylook_llm.model_importer import checkpoint_health_warnings
from heylook_llm.models._primitives.caches import BufferedRotatingKVCache
from heylook_llm.models._primitives.dflash import DFlash2Config, DFlash2DraftModel
from heylook_llm.models.muse_glimmer import (
    CenteredRMSNorm,
    MuseGlimmerAttention,
    MuseGlimmerLanguageModel,
    MuseGlimmerMLP,
    MuseGlimmerModelConfig,
    MuseGlimmerModelWrapper,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
    PatchEmbedder,
)
from heylook_llm.models.registry import canonical_native_model_type, native_models_enabled
from heylook_llm.providers.common import dflash_runtime, vlm_engine
from heylook_llm.providers.common.vision_feature_cache import (
    VisionFeatureCache,
    prepare_per_image_vision_features,
)
from heylook_llm.providers.mlx_provider import MLXProvider
from heylook_llm.tool_calling import AtemToolStreamFilter, parse_atem_tool_calls


def _tiny_text_cfg(**overrides) -> MuseGlimmerTextConfig:
    defaults = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        sliding_window=8,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.2,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        eos_token_id=[200001, 200008],
    )
    defaults.update(overrides)
    return MuseGlimmerTextConfig(**defaults)


def _tiny_vision_cfg(**overrides) -> MuseGlimmerVisionConfig:
    defaults = dict(
        patch_size=2,
        patch_temporal=1,
        merge_size=2,
        pos_emb_height=4,
        pos_emb_width=4,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_hidden_layers=2,
        max_position_embeddings=16,
        use_ij_pos_encoding=True,
    )
    defaults.update(overrides)
    return MuseGlimmerVisionConfig(**defaults)


def _tiny_vlm_cfg(**overrides) -> MuseGlimmerModelConfig:
    defaults = dict(
        text_config=_tiny_text_cfg(),
        vision_config=_tiny_vision_cfg(),
        image_token_id=200,
        video_token_id=201,
        out_hidden_size=128,
        projector_hidden_size=64,
    )
    defaults.update(overrides)
    return MuseGlimmerModelConfig(**defaults)


def test_registry_recognizes_muse_glimmer():
    assert native_models_enabled() is True
    assert canonical_native_model_type("muse_glimmer") == "muse_glimmer"
    assert canonical_native_model_type("muse_glimmer_text") == "muse_glimmer_text"


def test_config_1_0_vs_1_5_defaults():
    cfg_10 = MuseGlimmerModelConfig.from_dict(
        {
            "model_type": "muse_glimmer",
            "text_config": {"max_position_embeddings": 131072, "eos_token_id": 200001},
            "vision_config": {"use_ij_pos_encoding": False},
        }
    )
    assert cfg_10.vision_config.use_ij_pos_encoding is False
    assert cfg_10.text_config.max_position_embeddings == 131072
    assert cfg_10.eos_token_id == 200001

    cfg_15 = MuseGlimmerModelConfig.from_dict(
        {
            "model_type": "muse_glimmer",
            "text_config": {
                "max_position_embeddings": 1048576,
                "eos_token_id": [200001, 200008],
            },
            "vision_config": {"use_ij_pos_encoding": True, "video_compression_ratio": 4},
        }
    )
    assert cfg_15.vision_config.use_ij_pos_encoding is True
    assert cfg_15.vision_config.video_compression_ratio == 4
    assert cfg_15.text_config.max_position_embeddings == 1048576
    assert cfg_15.eos_token_id == [200001, 200008]


def test_patch_embedder_ij_vs_xy_non_square():
    mx.random.seed(0)
    pe_ij = PatchEmbedder(_tiny_vision_cfg(use_ij_pos_encoding=True))
    pe_xy = PatchEmbedder(_tiny_vision_cfg(use_ij_pos_encoding=False))
    # Share identical embedding table weights
    table = mx.random.normal((16, 32))
    pe_ij.position_embedding_table.weight = table
    pe_xy.position_embedding_table.weight = table

    # Non-square grid (t=1, h=2, w=6) must differ; square (1, 4, 4) must match.
    out_ij_rect = pe_ij._position_embeddings([[1, 2, 6]])
    out_xy_rect = pe_xy._position_embeddings([[1, 2, 6]])
    mx.eval(out_ij_rect, out_xy_rect)
    assert out_ij_rect.shape == (12, 32)
    assert float(mx.max(mx.abs(out_ij_rect - out_xy_rect)).item()) > 1e-3

    out_ij_sq = pe_ij._position_embeddings([[1, 4, 4]])
    out_xy_sq = pe_xy._position_embeddings([[1, 4, 4]])
    mx.eval(out_ij_sq, out_xy_sq)
    assert float(mx.max(mx.abs(out_ij_sq - out_xy_sq)).item()) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("bits", [4, 8])
def test_fused_qkv_gate_and_mlp_parity(bits: int):
    mx.random.seed(42)
    cfg = _tiny_text_cfg(hidden_size=128, intermediate_size=256, head_dim=32)
    attn_ref = MuseGlimmerAttention(cfg, layer_idx=0)
    attn_fused = MuseGlimmerAttention(cfg, layer_idx=0)
    mlp_ref = MuseGlimmerMLP(cfg)
    mlp_fused = MuseGlimmerMLP(cfg)

    nn.quantize(attn_ref, group_size=64, bits=bits)
    nn.quantize(mlp_ref, group_size=64, bits=bits)
    nn.quantize(attn_fused, group_size=64, bits=bits)
    nn.quantize(mlp_fused, group_size=64, bits=bits)

    attn_fused.update(attn_ref.parameters())
    mlp_fused.update(mlp_ref.parameters())
    mx.eval(attn_ref.parameters(), attn_fused.parameters(), mlp_ref.parameters(), mlp_fused.parameters())

    assert attn_fused.try_fuse_qkv_gate() is True
    assert mlp_fused.try_fuse_gate_up() is True

    for seq_len in (1, 4, 10):
        x = mx.random.normal((1, seq_len, 128)).astype(mx.bfloat16)
        a_ref = attn_ref(x, mask="causal")
        a_fus = attn_fused(x, mask="causal")
        m_ref = mlp_ref(x)
        m_fus = mlp_fused(x)
        mx.eval(a_ref, a_fus, m_ref, m_fus)
        assert float(mx.max(mx.abs(a_ref.astype(mx.float32) - a_fus.astype(mx.float32))).item()) < 2e-2
        assert float(mx.max(mx.abs(m_ref.astype(mx.float32) - m_fus.astype(mx.float32))).item()) < 2e-2


def test_centered_rms_norm_logits_to_keep_and_speculative_argmax():
    mx.random.seed(7)
    norm = CenteredRMSNorm(64, eps=1e-5)
    norm.weight = mx.random.normal((64,)) * 0.1
    x = mx.random.normal((1, 5, 64)).astype(mx.bfloat16)
    y = norm(x)
    x_f32 = x.astype(mx.float32)
    ref = (
        x_f32
        * mx.rsqrt(mx.mean(mx.square(x_f32), axis=-1, keepdims=True) + 1e-5)
        * (1.0 + norm.weight.astype(mx.float32))
    ).astype(mx.bfloat16)
    mx.eval(y, ref)
    assert float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0

    cfg = _tiny_text_cfg(hidden_size=128, intermediate_size=256, head_dim=32, vocab_size=512)
    lm = MuseGlimmerLanguageModel(cfg)
    nn.quantize(lm, group_size=64, bits=4, class_predicate=lambda _p, m: isinstance(m, nn.Linear))
    lm.bind_runtime_optimizations()
    assert "fused_qkv_gate" in lm.observed_kernels()

    ids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    full = lm(ids).logits
    kept = lm(ids, logits_to_keep=2).logits
    mx.eval(full, kept)
    assert kept.shape == (1, 2, 512)
    assert float(mx.max(mx.abs(full[:, -2:, :] - kept)).item()) < 1e-2

    h = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    fast_toks = lm.speculative_argmax_from_hidden(h)
    ref_toks = mx.argmax(lm.logits_from_hidden(h), axis=-1).astype(mx.int32)
    mx.eval(fast_toks, ref_toks)
    assert fast_toks.tolist() == ref_toks.tolist()


def test_buffered_rotating_swa_matches_full_sliding_mask():
    mx.random.seed(11)
    cfg = _tiny_text_cfg(sliding_window=8, num_hidden_layers=4)
    lm = MuseGlimmerLanguageModel(cfg)
    tokens = mx.random.randint(0, 200, (1, 14), dtype=mx.int32)

    # Full forward prefill crossing sliding window (8)
    cache_chunk = lm.make_cache()
    assert isinstance(cache_chunk[0], BufferedRotatingKVCache)
    out_all = lm(tokens, cache=lm.make_cache()).logits
    # Prefill first 10 tokens, then decode 4 tokens one by one
    lm(tokens[:, :10], cache=cache_chunk)
    step_logits = []
    for i in range(10, 14):
        step_logits.append(lm(tokens[:, i : i + 1], cache=cache_chunk).logits)
    out_step = mx.concatenate(step_logits, axis=1)
    mx.eval(out_all, out_step)
    assert float(mx.max(mx.abs(out_all[:, 10:, :] - out_step)).item()) < 1e-2


def test_grid_encode_image_vision_feature_cache():
    mx.random.seed(3)
    cfg = _tiny_vlm_cfg()
    model = MuseGlimmerModelWrapper(cfg)
    pv = mx.random.normal((16, 12))  # 1 image of 1x4x4 = 16 patches -> 4 merged tokens
    grid = mx.array([[1, 4, 4]], dtype=mx.int32)
    raw_inputs = {"pixel_values": pv, "image_grid_thw": grid}

    vc = VisionFeatureCache(max_bytes=1 << 20)
    calls = 0
    orig_encode = model.encode_image

    def _counting_encode(pixels, image_grid_thw=None):
        nonlocal calls
        calls += 1
        return orig_encode(pixels, image_grid_thw=image_grid_thw)

    model.encode_image = _counting_encode  # type: ignore[method-assign]

    b1: dict[str, int] = {}
    feats1, hits1, total1 = prepare_per_image_vision_features(
        model, raw_inputs, vision_cache=vc, per_image_keys=["imgA"], cached_prefix_len=0, image_spans=[(1, 5)], breakdown=b1
    )
    assert feats1 is not None and feats1.shape == (4, 64)
    assert (hits1, total1, calls) == (0, 1, 1)

    b2: dict[str, int] = {}
    feats2, hits2, total2 = prepare_per_image_vision_features(
        model, raw_inputs, vision_cache=vc, per_image_keys=["imgA"], cached_prefix_len=0, image_spans=[(1, 5)], breakdown=b2
    )
    assert (hits2, total2, calls) == (1, 1, 1)
    assert b2["feature_hits"] == 1
    assert float(mx.max(mx.abs(feats1 - feats2)).item()) == 0.0

    # Prefix skip on miss when span falls strictly inside restored cached prefix
    b3: dict[str, int] = {}
    feats3, hits3, total3 = prepare_per_image_vision_features(
        model, raw_inputs, vision_cache=vc, per_image_keys=["imgB"], cached_prefix_len=5, image_spans=[(1, 5)], breakdown=b3
    )
    assert feats3 is not None and feats3.shape == (4, 64)
    assert (hits3, total3, calls) == (1, 1, 1)
    assert b3["prefix_skipped"] == 1


def test_bidirectional_swa_dflash2_attend_and_session():
    mx.random.seed(19)
    target_cfg = _tiny_text_cfg(hidden_size=128, intermediate_size=256, head_dim=32, num_hidden_layers=4)
    target = MuseGlimmerLanguageModel(target_cfg)
    nn.quantize(target, group_size=64, bits=4, class_predicate=lambda _p, m: isinstance(m, nn.Linear))
    target.bind_runtime_optimizations()

    dcfg = DFlash2Config.from_dict(
        {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 256,
            "max_position_embeddings": 2048,
            "is_causal": False,
            "num_target_layers": 4,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "dflash_config": {
                "block_size": 6,
                "mask_token_id": 250,
                "target_layer_ids": [0, 2],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 16,
                "selector_top_k": 4,
            },
        }
    )
    draft = DFlash2DraftModel(dcfg)
    assert dflash_runtime.dflash_b1_supported(target, draft) is True

    # Verify bidirectional SWA draft caches hold full window W (not W - 1)
    caches = dflash_runtime._make_chronological_dflash_cache(draft)
    assert all(c.max_size == 8 for c in caches)

    # Numeric check: _dflash_layer_attend with ctx_len=8, L=4 matches abs(q - k) <= 8
    layer = draft.layers[0]
    c = caches[0]
    ctx_k = mx.random.normal((1, 2, 8, 32))
    ctx_v = mx.random.normal((1, 2, 8, 32))
    c.update_and_fetch(ctx_k, ctx_v)
    x = mx.random.normal((1, 4, 128))
    out = dflash_runtime._dflash_layer_attend(layer, x, draft.rope, c)
    # Manual reference
    q = layer.self_attn.q_norm(layer.self_attn.q_proj(x).reshape(1, 4, 4, 32)).transpose(0, 2, 1, 3)
    pk = layer.self_attn.k_norm(layer.self_attn.k_proj(x).reshape(1, 4, 2, 32)).transpose(0, 2, 1, 3)
    pv = layer.self_attn.v_proj(x).reshape(1, 4, 2, 32).transpose(0, 2, 1, 3)
    q = draft.rope(q, offset=8)
    pk = draft.rope(pk, offset=8)
    keys = mx.concatenate([ctx_k, pk], axis=2)
    vals = mx.concatenate([ctx_v, pv], axis=2)
    q_pos = mx.arange(8, 12)[:, None]
    k_pos = mx.arange(0, 12)[None, :]
    ref_mask = mx.abs(q_pos - k_pos) <= 8
    ref_out = layer.self_attn.o_proj(
        mx.fast.scaled_dot_product_attention(
            q, keys, vals, scale=layer.self_attn.scale, mask=ref_mask
        ).transpose(0, 2, 1, 3).reshape(1, 4, 128)
    )
    mx.eval(out, ref_out)
    assert float(mx.max(mx.abs(out - ref_out)).item()) < 1e-4

    # End-to-end quantized drafter fusion + DFlashSession step with _heylook_verify_dflash
    dflash_runtime.maybe_quantize_dflash_drafter(draft)
    assert dflash_runtime.bind_dflash_target(target, draft, "dflash") is True
    assert draft.layers[0].self_attn._fused_qkv is not None
    assert draft.layers[0].mlp._fused_gate_up is not None
    assert draft._fused_context_kv is not None

    prompt_cache = target.make_cache()
    prefiller = dflash_runtime.DFlashPrefiller(target, draft, cached_len=0)
    out_pf = target(
        mx.array([[1, 2, 3, 4]], dtype=mx.int32),
        cache=prompt_cache,
        capture_layer_ids=[0, 2],
    )
    prefiller.feed_chunk(out_pf.hidden_states)
    first_tok = int(mx.argmax(out_pf.logits[:, -1, :], axis=-1).item())
    sess = dflash_runtime.DFlashSession(
        target,
        draft,
        prompt_cache,
        first_tok,
        block_size=4,
        sampler=lambda l: mx.argmax(l, axis=-1),
        token_dtype=mx.int32,
        greedy=True,
        prefiller=prefiller,
    )
    res = sess.step(budget=10, position=4, stop_tokens=set())
    assert len(res.emitted_tokens) >= 1
    assert res.drafted_count == 3


def test_atem_schema_aware_tool_parser():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "ticket_id": {"type": "string"},
                        "flag": {"type": "string"},
                        "count": {"type": "integer"},
                        "enabled": {"type": "boolean"},
                    },
                },
            },
        }
    ]
    raw = (
        'Let me write it.\n'
        '<atem:function_calls>\n'
        '<atem:invoke name="write_file">\n'
        '<atem:parameter name="path">src/a&amp;b.py</atem:parameter>\n'
        '<atem:parameter name="ticket_id">12345</atem:parameter>\n'
        '<atem:parameter name="flag">true</atem:parameter>\n'
        '<atem:parameter name="count">7</atem:parameter>\n'
        '<atem:parameter name="enabled">false</atem:parameter>\n'
        '</atem:invoke>\n'
        '</atem:function_calls>\nDone.'
    )
    calls, rem = parse_atem_tool_calls(raw, tools)
    assert len(calls) == 1
    assert calls[0]["name"] == "write_file"
    args = calls[0]["arguments"]
    assert args["path"] == "src/a&amp;b.py"
    # Attribute entity unescaping on invoke/parameter names
    ent_calls, _ = parse_atem_tool_calls(
        '<atem:function_calls><atem:invoke name="tool&amp;1">'
        '<atem:parameter name="a&amp;b">val</atem:parameter>'
        '</atem:invoke></atem:function_calls>',
        [],
    )
    assert ent_calls == [{"name": "tool&1", "arguments": {"a&b": "val"}}]
    assert args["ticket_id"] == "12345" and isinstance(args["ticket_id"], str)
    assert args["flag"] == "true" and isinstance(args["flag"], str)
    assert args["count"] == 7 and isinstance(args["count"], int)
    assert args["enabled"] is False
    assert "Let me write it." in rem and "Done." in rem

    # Streaming filter chunk invariance
    flt = AtemToolStreamFilter(tools)
    out_text = []
    out_calls = []
    for i in range(0, len(raw), 5):
        t, c = flt.feed(raw[i : i + 5])
        out_text.append(t)
        out_calls.extend(c)
    t, c = flt.flush()
    out_text.append(t)
    out_calls.extend(c)
    assert len(out_calls) == 1
    assert out_calls[0]["function"]["name"] == "write_file"
    assert "Let me write it." in "".join(out_text)


def test_stage1_engine_fixes(tmp_path):
    # 1. model_importer._HIGH_EFFORT_RE matches Jinja default('xhigh', true)
    tpl = "{%- set effort = reasoning_effort | default('xhigh', true) -%}"
    warns = checkpoint_health_warnings(tmp_path, config_data={}, chat_template=tpl)
    codes = {w["code"] for w in warns}
    assert "high_default_reasoning_effort" in codes
    assert "'xhigh'" in next(w["message"] for w in warns if w["code"] == "high_default_reasoning_effort")

    # 2. vlm_engine.media_delimiter_token_ids string-token fallback
    class _Tok:
        unk_token_id = 0

        @staticmethod
        def convert_tokens_to_ids(tok: str) -> int:
            return {"<|image_start|>": 200090, "<|image_end|>": 200093}.get(tok, 0)

    proc = SimpleNamespace(
        image_start_token="<|image_start|>",
        image_end_token="<|image_end|>",
        tokenizer=_Tok(),
    )
    starts, ends = vlm_engine.media_delimiter_token_ids(None, proc)
    assert 200090 in starts and 200093 in ends

    # 3. Non-native model with is_sliding=True does NOT falsely report sdpa_window_size
    fake_lm = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(is_sliding=True)]))
    provider = MLXProvider("fake-upstream", {"model_path": str(tmp_path)}, verbose=False)
    provider.model = SimpleNamespace(language_model=fake_lm)
    provider.is_vlm = False
    provider._apc = None
    provider._strategies = {}
    obs = provider.describe_observed()
    assert "sdpa_window_size" not in obs.decoding["kernels"].value


def test_wrapper_and_language_forward_capture_skip_return_hidden():
    from heylook_llm.providers.common.layer_cd import model_supports_layer_contrast

    cfg = MuseGlimmerModelConfig.from_dict(
        {
            "model_type": "muse_glimmer",
            "text_config": {
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 128,
                "sliding_window": 8,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            },
            "vision_config": {
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "patch_size": 14,
                "temporal_patch_size": 1,
                "in_channels": 3,
                "use_ij_pos_encoding": True,
            },
        }
    )
    wrapper = MuseGlimmerModelWrapper(cfg)
    mx.eval(wrapper.parameters())
    assert model_supports_layer_contrast(wrapper) is True

    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    lm_skip = wrapper.language_model(ids, skip_logits=True, return_hidden=True)
    assert lm_skip.logits is None
    assert lm_skip.hidden_states is not None
    assert tuple(lm_skip.hidden_states.shape) == (1, 4, 64)

    lm_cap = wrapper.language_model(ids, capture_layer_ids=[0], skip_logits=True)
    assert lm_cap.logits is None
    assert isinstance(lm_cap.hidden_states, list) and len(lm_cap.hidden_states) == 1
    assert tuple(lm_cap.hidden_states[0].shape) == (1, 4, 64)

    w_skip = wrapper(ids, skip_logits=True, return_hidden=True)
    assert w_skip.logits is None
    assert tuple(w_skip.hidden_states.shape) == (1, 4, 64)

    w_cap = wrapper(ids, capture_layer_ids=[0], logits_to_keep=2)
    assert tuple(w_cap.logits.shape) == (1, 2, 128)
    assert isinstance(w_cap.hidden_states, list) and len(w_cap.hidden_states) == 1
    assert tuple(w_cap.hidden_states[0].shape) == (1, 4, 64)


def test_muse_fused_norm_kernel_reach_ulp_parity_and_env_off(monkeypatch):
    from heylook_llm.models.muse_glimmer import norm_kernels
    from heylook_llm.models.muse_glimmer.language import (
        _centered_rms_norm,
        _finish_mlp,
        _prepare_mlp_input,
    )

    mx.random.seed(101)
    # Test both tiny unit-test width (64) and wide >1024-cell width (6656, real Glimmer 1.5).
    for dim in (64, 6656):
        n1 = CenteredRMSNorm(dim, eps=1e-5)
        n2 = CenteredRMSNorm(dim, eps=1e-8)
        n1.weight = (mx.random.normal((dim,)) * 0.1).astype(mx.bfloat16)
        n2.weight = (mx.random.normal((dim,)) * 0.1).astype(mx.bfloat16)
        r = mx.random.normal((1, 5, dim)).astype(mx.bfloat16)
        y = mx.random.normal((1, 5, dim)).astype(mx.bfloat16)
        mx.eval(n1.weight, n2.weight, r, y)

        assert norm_kernels.fits(y) is True
        single_got = norm_kernels.norm_add_norm(None, y, n1)
        single_ref = _centered_rms_norm(y, n1.weight, n1.eps)
        pair_h, pair_n = norm_kernels.norm_add_norm(r, y, n1, n2)
        ref_h, ref_n = _prepare_mlp_input(r, y, n1.weight, n2.weight, n1.eps, n2.eps)
        fin_got = norm_kernels.norm_add_norm(r, y, n2)
        fin_ref = _finish_mlp(r, y, n2.weight, n2.eps)
        mx.eval(single_got, single_ref, pair_h, pair_n, ref_h, ref_n, fin_got, fin_ref)

        for got, ref in ((single_got, single_ref), (pair_h, ref_h), (pair_n, ref_n), (fin_got, fin_ref)):
            tol = float(mx.abs(ref.astype(mx.float32)).max().item()) * (2.0**-7)
            assert float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item()) <= max(tol, 1e-5)

    # Real model forward reaches norm_add_norm and respects HEYLOOK_MUSE_NORM_KERNEL=0.
    cfg = _tiny_text_cfg(hidden_size=128, intermediate_size=256, head_dim=32, num_hidden_layers=2)
    lm = MuseGlimmerLanguageModel(cfg)
    mx.eval(lm.parameters())
    assert "muse_fused_norm" in lm.observed_kernels()

    launches = {"n": 0}
    real_nan = norm_kernels.norm_add_norm

    def _spy_nan(*args, **kwargs):
        launches["n"] += 1
        return real_nan(*args, **kwargs)

    monkeypatch.setattr(norm_kernels, "norm_add_norm", _spy_nan)
    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    out_on = lm(ids).logits
    mx.eval(out_on)
    # Per layer: input_layernorm (1) + post_attn/pre_ffn pair (1) + post_ffn (1) = 3 launches * 2 layers = 6
    assert launches["n"] == 6

    launches["n"] = 0
    monkeypatch.setenv("HEYLOOK_MUSE_NORM_KERNEL", "0")
    assert "muse_fused_norm" not in lm.observed_kernels()
    out_off = lm(ids).logits
    mx.eval(out_off)
    assert launches["n"] == 0
    assert float(mx.max(mx.abs(out_on.astype(mx.float32) - out_off.astype(mx.float32))).item()) < 2e-2


def test_muse_glimmer_1_5_video_pooling_processor_cache_and_capability_gate(tmp_path):
    import json
    import numpy as np
    from PIL import Image
    from heylook_llm.models.muse_glimmer.config import video_pool_factor
    from heylook_llm.models.muse_glimmer.processor import (
        MuseGlimmerImageProcessor,
        MuseGlimmerProcessor,
        MuseGlimmerVideoProcessor,
    )
    from heylook_llm.providers.common.loader_routing import serves_video_for_config

    assert video_pool_factor(1) == 1
    assert video_pool_factor(4) == 2
    with pytest.raises(ValueError, match="perfect square"):
        video_pool_factor(3)

    # 1. Capability gate: Glimmer 1.5 (video_compression_ratio=4 or video_processor) -> True; Glimmer 1.0 -> False.
    d15 = tmp_path / "glimmer15"
    d15.mkdir()
    (d15 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "muse_glimmer",
                "image_token_id": 200092,
                "video_token_id": 200091,
                "vision_config": {"use_ij_pos_encoding": True, "video_compression_ratio": 4},
                "text_config": {"hidden_size": 64},
            }
        ),
        encoding="utf-8",
    )
    d10 = tmp_path / "glimmer10"
    d10.mkdir()
    (d10 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "muse_glimmer",
                "image_token_id": 200092,
                "vision_config": {"use_ij_pos_encoding": False},
                "text_config": {"hidden_size": 64},
            }
        ),
        encoding="utf-8",
    )
    assert serves_video_for_config("mlx", {"model_path": str(d15), "modalities": ["text", "vision"]}) is True
    assert serves_video_for_config("mlx", {"model_path": str(d10), "modalities": ["text", "vision"]}) is False

    # 2. VisionModel video pooling (ratio=4 -> pool_factor=2, merge_size=2 -> 16x reduction per group)
    #    plus max_patches=16384 temporal chunking equivalence.
    mx.random.seed(55)
    vcfg = _tiny_vision_cfg(
        patch_size=2, patch_temporal=2, merge_size=2, video_compression_ratio=4
    )
    model = MuseGlimmerModelWrapper(
        _tiny_vlm_cfg(vision_config=vcfg, out_hidden_size=128, projector_hidden_size=64)
    )
    mx.eval(model.parameters())

    # Grid [2, 8, 8] -> 128 patches -> image (pool=1, merge=2) = 2 * 16 = 32 tokens;
    # video (pool=2, merge=2) = 2 * 4 = 8 tokens!
    pv_vid = mx.random.normal((128, 2 * 3 * 2 * 2)).astype(mx.bfloat16)
    vid_grid = mx.array([[2, 8, 8]], dtype=mx.int32)
    img_like = model.encode_image(pv_vid, image_grid_thw=vid_grid)
    vid_feats = model.encode_video(pv_vid, video_grid_thw=vid_grid)
    mx.eval(img_like, vid_feats)
    assert img_like.shape == (32, 64)
    assert vid_feats.shape == (8, 64)

    # Verify temporal chunking across >16384 patches matches direct _encode per group.
    # 3 temporal groups of 80x80 = 6400 patches each -> 19200 > 16384 (step = 2, so chunks 2 + 1).
    big_patches = mx.random.normal((3 * 64 * 64 * 5, 2 * 3 * 2 * 2)).astype(mx.bfloat16)
    # Use grid [5, 64, 64] -> 5 * 4096 = 20480 > 16384 (step = 4, chunks 4 + 1).
    big_patches = big_patches[:20480]
    big_grid = mx.array([[5, 64, 64]], dtype=mx.int32)
    chunked_out = model.vision_tower(big_patches, big_grid, is_video=True)
    direct_out = model.vision_tower._encode(big_patches, [[5, 64, 64]], pool_factor=2)
    mx.eval(chunked_out, direct_out)
    assert chunked_out.shape == (5 * (64 // 4) * (64 // 4), 128)
    assert mx.allclose(chunked_out, direct_out, atol=1e-4).item()

    # 3. MuseGlimmerVideoProcessor + MuseGlimmerProcessor timestamped prompt expansion
    class _StubTokenizer:
        model_input_names = ["input_ids", "attention_mask"]
        pad_token = "<pad>"
        eos_token = "<eos>"
        chat_template = None

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<|patch|>": 200, "<|video|>": 201}.get(tok, 1)

        def __call__(self, texts, add_special_tokens=False, **kwargs):
            # Tokenize <|patch|>, <|video|>, and structural delimiters deterministically
            ids_batch = []
            for txt in texts:
                row = []
                i = 0
                while i < len(txt):
                    if txt.startswith("<|patch|>", i):
                        row.append(200)
                        i += len("<|patch|>")
                    elif txt.startswith("<|video|>", i):
                        row.append(201)
                        i += len("<|video|>")
                    elif txt.startswith("<|vid_frame_separator|>", i):
                        row.append(202)
                        i += len("<|vid_frame_separator|>")
                    else:
                        row.append(10 + (ord(txt[i]) % 50))
                        i += 1
                ids_batch.append(row)
            max_l = max(len(r) for r in ids_batch)
            padded = [r + [0] * (max_l - len(r)) for r in ids_batch]
            return {"input_ids": np.asarray(padded, dtype=np.int32), "attention_mask": np.ones_like(padded)}

    img_proc = MuseGlimmerImageProcessor(patch_size=2, temporal_patch_size=2, merge_size=2, max_image_tokens=16)
    vid_proc = MuseGlimmerVideoProcessor(
        patch_size=2,
        temporal_patch_size=2,
        merge_size=2,
        max_video_frame_tokens=16,
        fps=2.0,
        video_compression_ratio=4,
    )
    proc = MuseGlimmerProcessor(
        image_processor=img_proc,
        video_processor=vid_proc,
        tokenizer=_StubTokenizer(),
    )
    frames = [np.full((16, 16, 3), fill_value=20 * k, dtype=np.uint8) for k in range(4)]
    img_pil = Image.fromarray(np.full((8, 8, 3), 128, dtype=np.uint8))
    batch = proc(
        images=[img_pil],
        videos=[frames],
        video_metadata=[{"frames_indices": [0, 1, 2, 3], "fps": 2.0}],
        text="Img: <|patch|> Vid: <|video|>?",
    )
    input_ids = batch["input_ids"]
    assert "pixel_values" in batch and "pixel_values_videos" in batch
    assert tuple(batch["video_grid_thw"].tolist()) == ([2, 8, 8],)
    # 16x16 image with patch=2, merge=2 (resized to <=16 tokens -> 8x8 -> grid [1, 4, 4] -> 4 <|patch|> tokens)
    # 4-frame video with temporal=2 -> 2 groups of [8, 8] / (4 * 4) -> 2 * 4 = 8 <|video|> tokens (split by separator 202!)
    flat_ids = input_ids[0].tolist()
    assert flat_ids.count(200) == 4
    assert flat_ids.count(201) == 8
    assert 202 in flat_ids

    # 4. Mixed image + video forward AND VisionFeatureCache hit + prefix-skip parity
    out_uncached = model(
        input_ids,
        pixel_values=batch["pixel_values"],
        image_grid_thw=batch["image_grid_thw"],
        pixel_values_videos=batch["pixel_values_videos"],
        video_grid_thw=batch["video_grid_thw"],
    ).logits
    vc = VisionFeatureCache(max_bytes=1 << 20)
    img_spans = vlm_engine.find_media_spans(flat_ids, {200})
    vid_spans = vlm_engine.find_logical_video_spans(flat_ids, {201}, batch["video_grid_thw"])
    assert img_spans is not None and len(img_spans) == 1
    assert vid_spans is not None and len(vid_spans) == 1

    raw_mm = {
        "pixel_values": batch["pixel_values"],
        "image_grid_thw": batch["image_grid_thw"],
        "pixel_values_videos": batch["pixel_values_videos"],
        "video_grid_thw": batch["video_grid_thw"],
    }
    cached_feats, hits0, tot0 = prepare_per_image_vision_features(
        model,
        raw_mm,
        vision_cache=vc,
        per_image_keys=["im0"],
        per_video_keys=["vid0"],
        image_spans=img_spans,
        video_spans=vid_spans,
    )
    assert (hits0, tot0) == (0, 2)
    assert cached_feats is not None and cached_feats.shape == (12, 64)
    out_cached = model(
        input_ids,
        cached_image_features=cached_feats,
        **raw_mm,
    ).logits
    mx.eval(out_uncached, out_cached)
    assert mx.allclose(out_uncached, out_cached, atol=1e-4).item()

    # Second call hits VisionFeatureCache for both image and video!
    _, hits1, tot1 = prepare_per_image_vision_features(
        model,
        raw_mm,
        vision_cache=vc,
        per_image_keys=["im0"],
        per_video_keys=["vid0"],
        image_spans=img_spans,
        video_spans=vid_spans,
    )
    assert (hits1, tot1) == (2, 2)


def test_muse_fused_norm_validates_residual_and_weight_dtypes_and_shapes():
    from heylook_llm.models.muse_glimmer import norm_kernels

    dim = 64
    n1 = CenteredRMSNorm(dim, eps=1e-5)
    n2 = CenteredRMSNorm(dim, eps=1e-8)
    n1.weight = (mx.random.normal((dim,)) * 0.1).astype(mx.bfloat16)
    n2.weight = (mx.random.normal((dim,)) * 0.1).astype(mx.float32)
    y = mx.random.normal((1, 3, dim)).astype(mx.bfloat16)
    r_bad_dtype = mx.random.normal((1, 3, dim)).astype(mx.float16)
    r_bad_shape = mx.random.normal((1, 4, dim)).astype(mx.bfloat16)
    r_ok = mx.random.normal((1, 3, dim)).astype(mx.bfloat16)
    mx.eval(n1.weight, n2.weight, y, r_bad_dtype, r_bad_shape, r_ok)

    assert norm_kernels.fits(y, residual=r_ok, first=n1) is True
    assert norm_kernels.fits(y, residual=r_bad_dtype, first=n1) is False
    assert norm_kernels.fits(y, residual=r_bad_shape, first=n1) is False
    assert norm_kernels.fits(y, residual=r_ok, first=n1, second=n2) is False

    with pytest.raises(ValueError, match="incompatible shape, dtype, or device"):
        norm_kernels.norm_add_norm(r_bad_dtype, y, n1)
    with pytest.raises(ValueError, match="incompatible shape, dtype, or device"):
        norm_kernels.norm_add_norm(r_bad_shape, y, n1)
    with pytest.raises(ValueError, match="incompatible shape, dtype, or device"):
        norm_kernels.norm_add_norm(r_ok, y, n1, n2)

    # Decoder layer falls back cleanly when second.weight dtype differs from first.weight dtype.
    cfg = _tiny_text_cfg(hidden_size=64, intermediate_size=128, head_dim=16, num_hidden_layers=1)
    lm = MuseGlimmerLanguageModel(cfg)
    lm.layers[0].post_attention_layernorm.weight = lm.layers[0].post_attention_layernorm.weight.astype(mx.bfloat16)
    lm.layers[0].pre_feedforward_layernorm.weight = lm.layers[0].pre_feedforward_layernorm.weight.astype(mx.float32)
    x = mx.random.normal((1, 3, 64)).astype(mx.bfloat16)
    mx.eval(lm.parameters(), x)
    out = lm.layers[0](x)
    mx.eval(out)
    assert out.shape == (1, 3, 64)
    assert bool(mx.all(mx.isfinite(out)).item()) is True
