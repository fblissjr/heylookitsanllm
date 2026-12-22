"""Parity, fused Metal kernel, vision accuracy, drafter, and cache tests for native Gemma 4."""

from __future__ import annotations

import os
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from heylook_llm.models.gemma4 import (
    Gemma4AssistantConfig,
    Gemma4AssistantDraftModel,
    Gemma4DSparkConfig,
    Gemma4DSparkDraftModel,
    Gemma4LanguageModel,
    Gemma4ModelConfig,
    Gemma4ModelWrapper,
    Gemma4TextConfig,
    Gemma4VisionConfig,
    Gemma4VisionModel,
    apply_multidimensional_rope,
    precompute_multidimensional_rope,
)
from heylook_llm.models._primitives.caches import (
    BufferedRotatingKVCache,
    KVCache,
    commit_speculative_round,
)
from heylook_llm.models._primitives.kernels.moe_kernels import (
    get_gemma4_moe_plan,
    run_fused_gemma4_moe,
)
from heylook_llm.models._primitives.speculative_ops import mtp_next_block_size
from heylook_llm.models.registry import (
    GEMMA4_BLOCK_TOTAL_BY_TARGET_WIDTH,
    canonical_native_model_type,
    match_native_drafter_spec,
    resolve_loader_backend,
)
from heylook_llm.providers.common.prompt_pass import _plan_chunk_stops
from heylook_llm.providers.common.dflash_runtime import (
    DFlashPrefiller,
    DFlashSession,
    bind_dflash_target,
    dflash_b1_supported,
)
from heylook_llm.providers.common.loader_routing import mlx_drafter_kind
from heylook_llm.providers.common.prefix_cache import PrefixCacheStore
from heylook_llm.providers.common.samplers import build as build_sampler
from heylook_llm.providers.common.speculative_session import SpeculativeSession
from heylook_llm.providers.common.vlm_engine import adjust_prefix_outside_media_spans


def _copy_weights(src: nn.Module, dst: nn.Module) -> None:
    from mlx.utils import tree_flatten

    weights = dict(tree_flatten(src.parameters()))
    dst.load_weights(list(weights.items()), strict=True)
    mx.eval(dst.parameters())


def _dense_text_cfg(*, num_layers: int = 2) -> dict:
    return {
        "model_type": "gemma4_text",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "head_dim": 64,
        "global_head_dim": 128,
        "attention_k_eq_v": True,
        "num_kv_shared_layers": 0,
        "use_double_wide_mlp": False,
        "enable_moe_block": False,
        "hidden_size_per_layer_input": 0,
        "sliding_window": 16,
        "vocab_size": 256,
        "final_logit_softcapping": 30.0,
        "layer_types": ["sliding_attention", "full_attention"][:num_layers],
        "use_bidirectional_attention": "vision",
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
        },
    }


def _moe_text_cfg(*, hidden: int = 256, inter: int = 128, num_experts: int = 16, top_k: int = 4) -> dict:
    cfg = _dense_text_cfg(num_layers=2)
    cfg.update(
        {
            "hidden_size": hidden,
            "intermediate_size": 256,
            "enable_moe_block": True,
            "num_experts": num_experts,
            "top_k_experts": top_k,
            "moe_intermediate_size": inter,
        }
    )
    return cfg


def test_registry_routes_gemma4_and_drafters(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "gemma4"}')
    monkeypatch.delenv("HEYLOOK_NATIVE_MODELS", raising=False)
    assert canonical_native_model_type("gemma4") == "gemma4"
    assert canonical_native_model_type("gemma4_text") == "gemma4_text"
    assert resolve_loader_backend(tmp_path) == ("native", "gemma4")

    monkeypatch.setenv("HEYLOOK_NATIVE_MODELS", "0")
    assert resolve_loader_backend(tmp_path) == ("native", "gemma4")
    monkeypatch.delenv("HEYLOOK_NATIVE_MODELS", raising=False)

    assert mlx_drafter_kind({"model_type": "gemma4_assistant"}) == "mtp"
    assert mlx_drafter_kind({"model_type": "gemma4_dspark"}) == "dflash"
    assert (
        mlx_drafter_kind(
            {"model_type": "gemma4_text", "architectures": ["Gemma4DSparkModel"]}
        )
        == "dflash"
    )


def test_dense_gemma4_native_fusion_and_buffered_cache():
    raw = _dense_text_cfg(num_layers=2)
    mx.random.seed(7)
    ref_lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))
    ref_lm.set_dtype(mx.bfloat16)
    nn.quantize(ref_lm, group_size=64, bits=8)
    mx.eval(ref_lm.parameters())

    nat_lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))
    nat_lm.set_dtype(mx.bfloat16)
    nn.quantize(nat_lm, group_size=64, bits=8)
    _copy_weights(ref_lm, nat_lm)

    assert nat_lm.bind_runtime_optimizations()
    assert nat_lm.model.layers[0].self_attn._fused_qkv is not None
    assert nat_lm.model.layers[0].mlp._fused_gate_up is not None

    prompt = mx.array([[1, 7, 13, 21, 5, 9, 42, 3]], dtype=mx.int32)
    ref_cache = ref_lm.make_cache()
    nat_cache = nat_lm.make_cache()
    assert isinstance(nat_cache[0], BufferedRotatingKVCache)
    assert isinstance(nat_cache[1], KVCache)

    ref_out = ref_lm(prompt, cache=ref_cache).logits
    nat_out = nat_lm(prompt, cache=nat_cache).logits
    mx.eval(ref_out, nat_out)
    assert mx.allclose(nat_out.astype(mx.float32), ref_out.astype(mx.float32), atol=0.15, rtol=2e-2)

    tok1 = mx.array([[11]], dtype=mx.int32)
    ref_d1 = ref_lm(tok1, cache=ref_cache).logits
    nat_d1 = nat_lm(tok1, cache=nat_cache).logits
    mx.eval(ref_d1, nat_d1)
    assert mx.allclose(nat_d1.astype(mx.float32), ref_d1.astype(mx.float32), atol=0.15, rtol=2e-2)

    tok4 = mx.array([[12, 13, 14, 15]], dtype=mx.int32)
    ref_d4 = ref_lm(tok4, cache=ref_cache).logits
    nat_d4 = nat_lm(tok4, cache=nat_cache).logits
    mx.eval(ref_d4, nat_d4)
    assert mx.allclose(nat_d4.astype(mx.float32), ref_d4.astype(mx.float32), atol=0.15, rtol=2e-2)


@pytest.mark.parametrize(
    "bits,group_size,hidden,inter,top_k",
    [
        (8, 64, 256, 128, 4),
        (4, 32, 256, 128, 4),
        # Real Gemma 4 26B-A4B geometry (inter=704 is non-512-aligned -> FAST=0 tail!).
        (8, 64, 512, 704, 8),
        (4, 32, 512, 704, 8),
    ],
)
def test_gemma4_fused_moe_kernel_parity_and_launch_count(
    monkeypatch, bits, group_size, hidden, inter, top_k
):
    if not mx.metal.is_available():
        pytest.skip("Metal GPU required")
    mx.random.seed(19)
    raw = _moe_text_cfg(hidden=hidden, inter=inter, num_experts=16, top_k=top_k)
    lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))
    lm.set_dtype(mx.bfloat16)
    nn.quantize(lm, group_size=group_size, bits=bits, class_predicate=lm.quant_predicate)
    lm.eval()
    mx.eval(lm.parameters())
    assert lm.bind_runtime_optimizations()

    experts = lm.model.layers[0].experts
    plan = get_gemma4_moe_plan(experts)
    assert plan is not None

    # Track exact Metal kernel launches on fused call (must be exactly 2: gate_up + down).
    launches = []
    orig_gu = plan.gate_up_kernel
    orig_dn = plan.down_kernel

    def _wrapped_gu(*args, **kwargs):
        launches.append("gate_up")
        return orig_gu(*args, **kwargs)

    def _wrapped_dn(*args, **kwargs):
        launches.append("down")
        return orig_dn(*args, **kwargs)

    patched_plan = plan._replace(gate_up_kernel=_wrapped_gu, down_kernel=_wrapped_dn)
    experts._heylook_gemma4_moe_plan = (experts._heylook_gemma4_moe_plan[0], patched_plan)

    for rows in (1, 4, 5):
        x = mx.random.normal((1, rows, hidden)).astype(mx.bfloat16) * 0.25
        idx = mx.random.randint(0, 16, shape=(1, rows, top_k), dtype=mx.int32)
        weights = mx.softmax(
            mx.random.normal((1, rows, top_k)), axis=-1, precise=True
        ).astype(mx.bfloat16)
        mx.eval(x, idx, weights)

        launches.clear()
        monkeypatch.setenv("HEYLOOK_GEMMA4_MOE_FUSED", "1")
        fused_out = experts(x, idx, weights)
        mx.eval(fused_out)
        assert launches == ["gate_up", "down"]

        monkeypatch.setenv("HEYLOOK_GEMMA4_MOE_FUSED", "0")
        assert run_fused_gemma4_moe(experts, x, idx, weights) is None
        ref_out = experts(x, idx, weights)
        mx.eval(ref_out)

        diff = mx.abs(fused_out.astype(mx.float32) - ref_out.astype(mx.float32))
        max_diff = float(diff.max().item())
        scale = float(mx.abs(ref_out.astype(mx.float32)).max().item()) + 1e-6
        assert max_diff <= max(0.05, 0.02 * scale), (
            f"bits={bits} g={group_size} rows={rows}: max_diff={max_diff} scale={scale}"
        )


def test_e2b_ple_and_kv_shared_layers_native():
    raw = {
        "model_type": "gemma4_text",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "head_dim": 64,
        "global_head_dim": 128,
        "attention_k_eq_v": True,
        "num_kv_shared_layers": 2,
        "use_double_wide_mlp": True,
        "enable_moe_block": False,
        "hidden_size_per_layer_input": 32,
        "vocab_size": 256,
        "vocab_size_per_layer_input": 256,
        "sliding_window": 16,
        "final_logit_softcapping": 30.0,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
    }
    mx.random.seed(23)
    nat_lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))
    mx.eval(nat_lm.parameters())

    prompt = mx.array([[2, 5, 9, 14, 21]], dtype=mx.int32)
    nat_cache = nat_lm.make_cache()
    assert len(nat_cache) == 2

    nat_out = nat_lm(prompt, cache=nat_cache, logits_to_keep=1).logits
    c_rep = nat_lm.make_cache()
    rep_out = nat_lm(prompt, cache=c_rep, logits_to_keep=1).logits
    mx.eval(nat_out, rep_out)
    assert mx.isfinite(nat_out).all().item()
    assert mx.allclose(nat_out, rep_out, atol=1e-5, rtol=1e-5)


def test_vision_encoder_hoisted_rope_scatter_pooler_and_fp32_std_bias():
    raw_v = {
        "model_type": "gemma4_vision",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "position_embedding_size": 64,
        "default_output_length": 4,
        "standardize": True,
        "use_clipped_linears": False,
        "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
    }
    mx.random.seed(31)
    nat_v = Gemma4VisionModel(Gemma4VisionConfig.from_dict(raw_v))
    fp32_oracle = Gemma4VisionModel(Gemma4VisionConfig.from_dict(raw_v))
    nat_v.std_bias = mx.full((128,), 53760.0, dtype=mx.float32)
    nat_v.std_scale = mx.full((128,), 0.01, dtype=mx.float32)
    _copy_weights(nat_v, fp32_oracle)

    x_rope = mx.random.normal((1, 36, 2, 64)).astype(mx.bfloat16)
    gx = mx.repeat(mx.arange(6, dtype=mx.int32)[None, :], 6, axis=0).reshape(-1)
    gy = mx.repeat(mx.arange(6, dtype=mx.int32)[:, None], 6, axis=1).reshape(-1)
    pos = mx.stack([gx, gy], axis=-1)[None]
    pre = precompute_multidimensional_rope(pos, 64, 100.0, mx.bfloat16)
    got_rope = apply_multidimensional_rope(x_rope, pos, 100.0, precomputed=pre)
    ref_rope = apply_multidimensional_rope(x_rope, pos, 100.0)
    mx.eval(got_rope, ref_rope)
    assert mx.array_equal(got_rope, ref_rope)

    pad_mask = mx.zeros((1, 36), dtype=mx.bool_)
    got_pe = nat_v.patch_embedder._position_embeddings(pos, pad_mask)
    mx.eval(got_pe)
    assert tuple(got_pe.shape) == (1, 36, 128)
    assert mx.isfinite(got_pe).all().item()

    nat_v.set_dtype(mx.bfloat16)
    fp32_oracle.set_dtype(mx.float32)
    mx.eval(nat_v.parameters(), fp32_oracle.parameters())

    img = mx.random.uniform(shape=(1, 3, 96, 96)).astype(mx.float32)
    nat_out = nat_v(img)
    oracle_out = fp32_oracle(img)
    mx.eval(nat_out, oracle_out)
    assert nat_out.dtype == mx.bfloat16
    assert nat_out.shape == (1, 4, 128)
    assert mx.allclose(
        nat_out.astype(mx.float32), oracle_out, atol=0.35, rtol=5e-2
    )


def test_gemma4_swa_only_vision_mask_and_span_safe_chunked_prefill():
    raw = _dense_text_cfg(num_layers=2)
    raw["sliding_window"] = 8
    mx.random.seed(41)
    lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))
    mx.eval(lm.parameters())

    # Prompt: [text(3), img0(4), text(3), img1(4), text(2)] -> total 16 tokens.
    prompt = mx.array([[1, 2, 3, 90, 90, 90, 90, 4, 5, 6, 91, 91, 91, 91, 7, 8]], dtype=mx.int32)
    mm_types = mx.array([[0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0]], dtype=mx.int32)

    # Policy refuses chunking without span-safe guarantee, allows it with guarantee.
    assert not lm.chunked_prefill_policy(
        prefill_kwargs={"mm_token_type_ids": mm_types}
    )
    assert lm.chunked_prefill_policy(
        prefill_kwargs={
            "mm_token_type_ids": mm_types,
            "_heylook_span_safe_chunking": True,
        }
    )

    # Verify _plan_chunk_stops never splits inside a span, even if wider than step_size.
    spans = ((3, 7), (10, 14))
    adj = lambda m: adjust_prefix_outside_media_spans(m, spans, max_prefix_tokens=15)
    stops, _ = _plan_chunk_stops(
        cached=0, total_len=16, step_size=5, boundaries=(), adjust_fn=adj
    )
    assert stops
    for st in stops:
        assert not any(s < st < e for s, e in spans)

    # Giant span wider than step_size must not produce a mid-span stop.
    giant_spans = ((0, 16),)
    giant_adj = lambda m: adjust_prefix_outside_media_spans(
        m, giant_spans, max_prefix_tokens=15
    )
    giant_stops, _ = _plan_chunk_stops(
        cached=0, total_len=16, step_size=5, boundaries=(), adjust_fn=giant_adj
    )
    assert giant_stops == []

    # Check masks: full_attention stays strictly "causal"; sliding_attention has blockwise vision.
    h_dummy = mx.zeros((1, 16, 128))
    masks = lm.model._make_masks(h_dummy, [None, None], mm_types)
    assert masks[1] == "causal"
    assert isinstance(masks[0], mx.array)
    # Inside img0 (indices 3..6), token 3 can see token 6 (bidirectional); across img0->img1 cannot.
    m0 = masks[0]
    assert bool(m0[3, 6].item()) is True
    assert bool(m0[3, 10].item()) is False

    # Unchunked single-shot vs span-safe chunked prefill must produce identical final logits.
    c_full = lm.make_cache()
    out_full = lm(prompt, cache=c_full, mm_token_type_ids=mm_types).logits[:, -1:, :]

    c_chunk = lm.make_cache()
    pos = 0
    for st in [*stops, 16]:
        out_chunk = lm(
            prompt[:, pos:st],
            cache=c_chunk,
            mm_token_type_ids=mm_types[:, pos:st],
        ).logits
        pos = st
    mx.eval(out_full, out_chunk)
    assert mx.allclose(out_chunk[:, -1:, :], out_full, atol=1e-4, rtol=1e-4)


def test_native_gemma4_assistant_drafter_and_speculative_session():
    target_raw = _dense_text_cfg(num_layers=2)
    draft_raw = {
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 128,
        "tie_word_embeddings": True,
        "use_ordered_embeddings": False,
        "generation_config": {"num_assistant_tokens": 6},
        "text_config": {
            **_dense_text_cfg(num_layers=2),
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_kv_shared_layers": 2,
            "final_logit_softcapping": None,
        },
    }
    mx.random.seed(53)
    target = Gemma4ModelWrapper(
        Gemma4ModelConfig.from_dict({"model_type": "gemma4", "text_config": target_raw})
    )
    nat_cfg = Gemma4AssistantConfig.from_dict(draft_raw)
    assert nat_cfg.block_size == 7
    nat_draft = Gemma4AssistantDraftModel(nat_cfg)
    assert nat_draft.default_runtime_block_size == 5
    # The Models page (registry spec) and the loaded drafter agree per target.
    spec = match_native_drafter_spec(draft_raw)
    for width, total in GEMMA4_BLOCK_TOTAL_BY_TARGET_WIDTH.items():
        cfg = Gemma4AssistantConfig.from_dict({**draft_raw, "backbone_hidden_size": width})
        drafter = Gemma4AssistantDraftModel(cfg)
        assert drafter.default_runtime_block_size == total
        assert spec.block_total({**draft_raw, "backbone_hidden_size": width}) == total
        assert mtp_next_block_size(drafter, total, cfg.block_size, 100) == total
    nn.quantize(nat_draft, group_size=64, bits=8)
    mx.eval(target.parameters(), nat_draft.parameters())
    assert nat_draft.bind_runtime_optimizations()

    cache = target.make_cache()
    prompt = mx.array([[1, 4, 7, 11, 15]], dtype=mx.int32)
    out = target.language_model(
        prompt, cache=cache, return_hidden=True, return_shared_kv=True
    )
    mx.eval(out.logits, out.hidden_states[-1])
    h_draft = target.language_model.speculative_draft_hidden(out.hidden_states[-1][:, -1:])
    shared = target.language_model.shared_kv_from_cache(cache)

    nat_draft.reset(target)
    nat_draft.set_shared_kv(shared, kv_offset=5, position=4, kv_valid_len=5)
    greedy_sampler = lambda logits: mx.argmax(logits, axis=-1)
    nat_toks = nat_draft.draft_block(
        3, h_draft, None, block_size=5, sampler=greedy_sampler, greedy=True
    )
    mx.eval(nat_toks)
    assert tuple(nat_toks.shape) == (1, 4)

    # End-to-end non-greedy SpeculativeSession round with PrefixCacheStore round-trip!
    stochastic_sampler, _ = build_sampler(
        {"temperature": 0.8, "top_p": 0.95, "top_k": 32}
    )
    session = SpeculativeSession(
        target,
        nat_draft,
        cache,
        out.hidden_states[-1],
        first_token=3,
        block_size=5,
        sampler=stochastic_sampler,
        token_dtype=mx.int32,
        greedy=False,
        shared_kv_states=shared,
    )
    res = session.step(budget=10, position=5, stop_tokens={1})
    assert len(res.emitted_tokens) >= 1
    assert res.drafted_count == 4
    expected_offset = 5 + res.accepted_count + 1
    assert all(c.offset == expected_offset for c in cache)

    # Verify PrefixCacheStore snapshot & restore on native Gemma 4 caches.
    store = PrefixCacheStore(memory_max_bytes=64 * 1024 * 1024)
    tokens_saved = [1, 4, 7, 11, 15, *res.committed_tokens]
    store.store(tokens_saved, cache)
    lookup = store.lookup_full(tokens_saved + [99], use_buffered_rotating=True)
    assert lookup.matched_tokens == len(tokens_saved)
    assert lookup.layers is not None
    assert isinstance(lookup.layers[0], BufferedRotatingKVCache)
    assert isinstance(lookup.layers[1], KVCache)


def test_native_gemma4_dspark_drafter_b1_session():
    target_raw = _dense_text_cfg(num_layers=2)
    dspark_raw = {
        "model_type": "gemma4_text",
        "architectures": ["Gemma4DSparkModel"],
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "head_dim": 64,
        "global_head_dim": 128,
        "attention_k_eq_v": True,
        "vocab_size": 256,
        "max_position_embeddings": 1024,
        "block_size": 4,
        "mask_token_id": 0,
        "target_layer_ids": [0, 1],
        "num_target_layers": 2,
        "markov_rank": 32,
        "layer_types": ["full_attention", "full_attention"],
        "rope_parameters": target_raw["rope_parameters"],
    }
    mx.random.seed(67)
    target = Gemma4ModelWrapper(
        Gemma4ModelConfig.from_dict({"model_type": "gemma4", "text_config": target_raw})
    )
    dspark = Gemma4DSparkDraftModel(Gemma4DSparkConfig.from_dict(dspark_raw))
    mx.eval(target.parameters(), dspark.parameters())

    # use_k_eq_v=True (no v_proj) must pass dflash_b1_supported and bind_dflash_target!
    assert dspark.layers[0].self_attn.use_k_eq_v is True
    assert not hasattr(dspark.layers[0].self_attn, "v_proj")
    assert dflash_b1_supported(target, dspark) is True
    bind_dflash_target(target, dspark, "dflash")

    cache = target.make_cache()
    prompt = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    prefiller = DFlashPrefiller(target, dspark, cached_len=0)
    out = target.language_model(
        prompt, cache=cache, capture_layer_ids=prefiller.target_layer_ids
    )
    prefiller.feed_chunk(out.hidden_states)

    # Greedy and non-greedy DFlashSession steps both run cleanly and commit cache.
    for greedy in (True, False):
        c_copy = target.make_cache()
        p_run = DFlashPrefiller(target, dspark, cached_len=0)
        o_run = target.language_model(
            prompt, cache=c_copy, capture_layer_ids=p_run.target_layer_ids
        )
        p_run.feed_chunk(o_run.hidden_states)
        sampler = (
            (lambda logits: mx.argmax(logits, axis=-1))
            if greedy
            else build_sampler({"temperature": 0.7, "top_p": 0.95, "top_k": 32})[0]
        )
        session = DFlashSession(
            target,
            dspark,
            c_copy,
            first_token=6,
            block_size=4,
            sampler=sampler,
            token_dtype=mx.int32,
            greedy=greedy,
            prefiller=p_run,
        )
        step = session.step(budget=8, position=5, stop_tokens={1})
        assert len(step.emitted_tokens) >= 1
        assert all(c.offset == 5 + step.accepted_count + 1 for c in c_copy)


def test_gemma4_speculative_verify_rollback_clean():
    raw = _dense_text_cfg(num_layers=2)
    lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))
    mx.eval(lm.parameters())

    cache = lm.make_cache()
    lm(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=cache)
    assert all(c.offset == 4 for c in cache)

    hidden, shared_kv, tx = lm.speculative_verify_hidden(
        mx.array([[5, 6, 7, 8]], dtype=mx.int32), cache
    )
    mx.eval(hidden)
    assert all(c.offset == 8 for c in cache)
    assert "sliding_attention" in shared_kv and "full_attention" in shared_kv

    # Commit 1 accepted draft (+ 1 bonus = 2 tokens kept -> offset 6).
    commit_speculative_round(lm, cache, tx, [1], block_size=4)
    assert all(c.offset == 6 for c in cache)


def test_gemma4_ignores_2d_padding_attention_mask():
    """2D (B, L) processor padding attention_mask must not bypass causal _make_masks()."""
    mx.random.seed(71)
    raw = _dense_text_cfg(num_layers=2)
    wrapper = Gemma4ModelWrapper(
        Gemma4ModelConfig.from_dict({"model_type": "gemma4", "text_config": raw})
    )
    mx.eval(wrapper.parameters())

    input_ids = mx.array([[1, 5, 9, 13, 17, 21, 25, 29]], dtype=mx.int32)
    padding_mask = mx.ones_like(input_ids)

    out_none = wrapper(input_ids, pixel_values=None, cache=wrapper.make_cache()).logits
    out_2d = wrapper(
        input_ids, pixel_values=None, mask=padding_mask, cache=wrapper.make_cache()
    ).logits
    lm_none = wrapper.language_model(
        input_ids, cache=wrapper.language_model.make_cache()
    ).logits
    lm_2d = wrapper.language_model(
        input_ids, mask=padding_mask, cache=wrapper.language_model.make_cache()
    ).logits
    mx.eval(out_none, out_2d, lm_none, lm_2d)

    assert mx.array_equal(out_none, out_2d)
    assert mx.array_equal(lm_none, lm_2d)
    assert mx.array_equal(out_none, lm_none)


@pytest.mark.parametrize("bits", [8, 4])
def test_quantized_head_logits_pad4_matches_t1_and_ref(bits):
    from heylook_llm.models._primitives.kernels.linear_kernels import (
        quantized_head_logits,
    )

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required for quantized head parity")

    mx.random.seed(0)
    k_dim = 256 if bits == 8 else 512
    box = nn.Module()
    box.lin = nn.Linear(k_dim, 64, bias=False)
    box.lin.update({"weight": mx.random.normal((64, k_dim)).astype(mx.bfloat16)})
    box.emb = nn.Embedding(64, k_dim)
    box.emb.update({"weight": mx.random.normal((64, k_dim)).astype(mx.bfloat16)})
    nn.quantize(box, group_size=64, bits=bits)
    lin, emb = box.lin, box.emb

    for t in (1, 2, 3, 5):
        x = mx.random.normal((1, t, k_dim)).astype(mx.bfloat16)
        ref_lin = lin(x)
        got_lin = quantized_head_logits(lin, x, min_out_rows=64)
        ref_emb = emb.as_linear(x)
        got_emb = quantized_head_logits(emb, x, min_out_rows=64)
        mx.eval(ref_lin, got_lin, ref_emb, got_emb)
        assert got_lin.shape == ref_lin.shape == (1, t, 64)
        assert got_emb.shape == ref_emb.shape == (1, t, 64)
        assert mx.array_equal(
            mx.argmax(got_lin, axis=-1), mx.argmax(ref_lin, axis=-1)
        ).item()
        assert mx.array_equal(
            mx.argmax(got_emb, axis=-1), mx.argmax(ref_emb, axis=-1)
        ).item()


def test_fused_quantized_linears_pad4_parity():
    from heylook_llm.models._primitives.kernels.linear_kernels import (
        fuse_quantized_linears,
    )

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required for fused quantized linears")

    mx.random.seed(1)
    box = nn.Module()
    box.gate_proj = nn.Linear(256, 64, bias=False)
    box.up_proj = nn.Linear(256, 64, bias=False)
    box.gate_proj.update({"weight": mx.random.normal((64, 256)).astype(mx.bfloat16)})
    box.up_proj.update({"weight": mx.random.normal((64, 256)).astype(mx.bfloat16)})
    nn.quantize(box, group_size=64, bits=8)
    fused = fuse_quantized_linears((box.gate_proj, box.up_proj), rebind_slices=False)
    assert fused is not None
    for t in (2, 3, 4):
        x = mx.random.normal((1, t, 256)).astype(mx.bfloat16)
        fg, fu = fused.project(x)
        rg, ru = box.gate_proj(x), box.up_proj(x)
        mx.eval(fg, fu, rg, ru)
        assert mx.allclose(fg.astype(mx.float32), rg.astype(mx.float32), atol=2e-2).item()
        assert mx.allclose(fu.astype(mx.float32), ru.astype(mx.float32), atol=2e-2).item()


@pytest.mark.unit
def test_gemma4_bidirectional_vision_overlay_matches_hf_sliding_window():
    from heylook_llm.models._primitives.caches import create_causal_mask

    raw = _dense_text_cfg(num_layers=2)
    raw["sliding_window"] = 4
    lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))

    # Matches HF masking_utils.sliding_window_overlay (kv_idx > q_idx - window):
    # backward beyond window is masked; forward inside the same vision block is allowed.
    mm_types = mx.array([[1, 1, 1, 1, 1, 1]], dtype=mx.int32)
    base = create_causal_mask(6, window_size=4)
    overlaid = lm.model._apply_bidirectional_vision_overlay(base, mm_types)
    mx.eval(overlaid)
    grid = overlaid.tolist()

    assert grid[0][3] is True
    assert grid[3][0] is True
    assert grid[0][4] is True
    assert grid[0][5] is True
    assert grid[4][0] is False
    assert grid[5][0] is False


@pytest.mark.unit
def test_gemma4_drafter_swa_mask_and_slice_keep_full_window():
    from heylook_llm.models.gemma4.assistant import (
        bidirectional_swa_mask,
        make_drafter_masks,
    )
    from heylook_llm.models._primitives.speculative_ops import slice_sliding_shared_kv

    window = 8
    # Oversized bank trims to `window` (not `window - 1`).
    k_over = mx.zeros((1, 2, 10, 4), dtype=mx.float32)
    v_over = mx.zeros((1, 2, 10, 4), dtype=mx.float32)
    trimmed = slice_sliding_shared_kv(
        {"sliding_attention": (k_over, v_over)}, position=12, window=window
    )
    assert int(trimmed["sliding_attention"][0].shape[2]) == window

    # Exact window bank stays intact past ctx > window.
    k_win = mx.zeros((1, 2, window, 4), dtype=mx.float32)
    v_win = mx.zeros((1, 2, window, 4), dtype=mx.float32)
    kept = slice_sliding_shared_kv(
        {"sliding_attention": (k_win, v_win)}, position=window + 1, window=window
    )
    assert int(kept["sliding_attention"][0].shape[2]) == window

    # At position = window + 1 (9), keys hold absolute positions [1..8] and
    # query_offset = 8: every key has distance in [0, 7] < 8, so mask is None.
    masks = make_drafter_masks(
        kept,
        query_len=1,
        query_offset=window,
        sliding_window=window,
        dtype=mx.float32,
        kv_valid_len=window + 1,
    )
    assert masks["sliding_attention"] is None

    # When query_offset == kv_valid_len == window + 1 (9), key at pos 1 has
    # distance == 8 and must be masked out while keys [2..8] stay valid.
    masks_ahead = make_drafter_masks(
        kept,
        query_len=1,
        query_offset=window + 1,
        sliding_window=window,
        dtype=mx.float32,
        kv_valid_len=window + 1,
    )
    assert isinstance(masks_ahead["sliding_attention"], mx.array)
    row = masks_ahead["sliding_attention"][0, 0, 0].tolist()
    assert row[0] == float("-inf")
    assert all(val == 0.0 for val in row[1:])

    # Multi-query fast-return must not skip masking when the tail query exceeds window.
    mask_q2 = bidirectional_swa_mask(
        query_len=2,
        query_offset=window,
        kv_len=window,
        window=window,
        kv_valid_len=window + 1,
        key_offset=1,
        dtype=mx.float32,
    )
    assert isinstance(mask_q2, mx.array)
    grid = mask_q2[0, 0].tolist()
    assert all(val == 0.0 for val in grid[0])
    assert grid[1][0] == float("-inf")
    assert all(val == 0.0 for val in grid[1][1:])

    # Multi-query fast-return must not skip masking when k_max - q_min >= window.
    mask_q3 = bidirectional_swa_mask(
        query_len=3,
        query_offset=0,
        kv_len=window,
        window=window,
        kv_valid_len=window + 1,
        key_offset=1,
        dtype=mx.float32,
    )
    assert isinstance(mask_q3, mx.array)
    grid_q3 = mask_q3[0, 0].tolist()
    assert grid_q3[0][-1] == float("-inf")
    assert all(val == 0.0 for val in grid_q3[0][:-1])
    assert all(val == 0.0 for val in grid_q3[1])
    assert all(val == 0.0 for val in grid_q3[2])

    # Invalid tail entries (kv_valid_len < key_offset + kv_len) must not fast-return None.
    mask_tail = bidirectional_swa_mask(
        query_len=1,
        query_offset=4,
        kv_len=6,
        window=window,
        kv_valid_len=5,
        key_offset=0,
        dtype=mx.float32,
    )
    assert isinstance(mask_tail, mx.array)
    assert mask_tail[0, 0, 0, 5].item() == float("-inf")
    assert mask_tail[0, 0, 0, 4].item() == 0.0


def test_d512_verify_chunk_parity_and_offswitch(monkeypatch):
    from heylook_llm.models._primitives import attention as attn_mod

    if not mx.metal.is_available():
        pytest.skip("Metal required")
    monkeypatch.setattr(attn_mod, "apple_gpu_generation", lambda: 14)

    mx.random.seed(0)
    k = mx.random.normal((1, 4, 256, 512), dtype=mx.bfloat16)
    v = mx.random.normal((1, 4, 256, 512), dtype=mx.bfloat16)
    for q_len in (1, 2, 3, 4, 5, 6, 7):
        monkeypatch.delenv("HEYLOOK_D512_VERIFY_CHUNK", raising=False)
        q = mx.random.normal((1, 32, q_len, 512), dtype=mx.bfloat16)
        assert attn_mod._d512_verify_chunk_size(q, k, v, "causal", None, None) == 3
        assert (
            attn_mod._d512_verify_chunk_size(q, k, v, "causal", None, 1024) is None
        )

        qf = q.astype(mx.float32).reshape(1, 4, 8, q_len, 512)
        kf = k.astype(mx.float32)[:, :, None, :, :]
        vf = v.astype(mx.float32)[:, :, None, :, :]
        scores = mx.matmul(qf, kf.transpose(0, 1, 2, 4, 3))
        qi = mx.arange(256 - q_len, 256)[:, None]
        ki = mx.arange(256)[None, :]
        scores = mx.where((ki <= qi)[None, None, None, :, :], scores, -1e9)
        ref = mx.matmul(mx.softmax(scores, axis=-1), vf).reshape(1, 32, q_len, 512)

        monkeypatch.delenv("HEYLOOK_D512_VERIFY_CHUNK", raising=False)
        out_chunked = attn_mod.scaled_dot_product_attention(
            q, k, v, scale=1.0, mask="causal"
        ).astype(mx.float32)
        out_f32 = attn_mod.scaled_dot_product_attention(
            q.astype(mx.float32),
            k.astype(mx.float32),
            v.astype(mx.float32),
            scale=1.0,
            mask="causal",
        )
        assert float(mx.max(mx.abs(out_f32 - ref)).item()) < 1e-3, f"L={q_len} f32 mismatch"
        max_err = float(mx.max(mx.abs(out_chunked - ref)).item())
        assert max_err < 0.03, f"L={q_len} max_err={max_err}"

        monkeypatch.setenv("HEYLOOK_D512_VERIFY_CHUNK", "0")
        assert (
            attn_mod._d512_verify_chunk_size(q, k, v, "causal", None, None) is None
        )
        if q_len == 5:
            called = []
            orig_sdpa = mx.fast.scaled_dot_product_attention
            monkeypatch.setattr(
                mx.fast,
                "scaled_dot_product_attention",
                lambda *a, **kw: (called.append(int(a[0].shape[2])), orig_sdpa(*a, **kw))[1],
            )
            _ = attn_mod.scaled_dot_product_attention(q, k, v, scale=1.0, mask="causal")
            assert called == [5]
            called.clear()
            monkeypatch.delenv("HEYLOOK_D512_VERIFY_CHUNK", raising=False)
            _ = attn_mod.scaled_dot_product_attention(q, k, v, scale=1.0, mask="causal")
            assert called == [3, 2]


def test_gemma4_speculative_argmax_from_hidden_matches_softcapped_logits():
    import mlx.nn as nn

    raw = _dense_text_cfg(num_layers=2)
    raw["final_logit_softcapping"] = 30.0
    mx.random.seed(77)
    lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))
    mx.eval(lm.parameters())
    assert lm.final_logit_softcapping == 30.0

    for label in ("bf16", "q4g32"):
        if label == "q4g32":
            nn.quantize(lm, group_size=32, bits=4)
            mx.eval(lm.parameters())
        for t in (1, 3, 5):
            h = mx.random.normal((1, t, raw["hidden_size"]), dtype=mx.bfloat16)
            got = lm.speculative_argmax_from_hidden(h)
            ref = mx.argmax(lm.speculative_logits_from_hidden(h), axis=-1).astype(mx.int32)
            mx.eval(got, ref)
            assert got.dtype == mx.int32
            assert tuple(got.shape) == (1, t)
            assert mx.array_equal(got, ref).item(), f"{label} T={t} argmax mismatch"


@pytest.mark.unit
def test_gemma4_mixed_image_audio_mask_and_chunked_prefill_policy():
    raw = _dense_text_cfg(num_layers=2)
    raw["sliding_window"] = 4
    raw["use_bidirectional_attention"] = "vision"
    lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))

    # Vision tokens (1) stay bidirectional; audio tokens (3) stay strictly causal.
    mm_types = mx.array([[0, 1, 1, 3, 3, 0]], dtype=mx.int32)
    h = mx.zeros((1, 6, raw["hidden_size"]), dtype=mx.float32)
    masks = lm.model._make_masks(h, [None, None], mm_token_type_ids=mm_types)
    swa_mask = masks[0]
    assert isinstance(swa_mask, mx.array)
    mx.eval(swa_mask)
    grid = swa_mask.tolist()
    # Vision span [1, 2] sees forward inside its own block.
    assert grid[1][2] is True
    assert grid[2][1] is True
    # Audio span [3, 4] stays causal (pos 3 cannot see pos 4).
    assert grid[3][4] is False
    assert grid[4][3] is True

    # Mixed image+audio must require span-safe chunking just like image-only prompts.
    assert (
        lm.chunked_prefill_policy(
            draft_model=None,
            prefill_kwargs={"mm_token_type_ids": mm_types},
            span_safe_chunking=False,
        )
        is False
    )
    assert (
        lm.chunked_prefill_policy(
            draft_model=None,
            prefill_kwargs={"mm_token_type_ids": mm_types},
            span_safe_chunking=True,
        )
        is True
    )
    # Audio-only prompts remain causal and allow regular chunked prefill.
    audio_only = mx.array([[0, 3, 3, 0]], dtype=mx.int32)
    assert (
        lm.chunked_prefill_policy(
            draft_model=None,
            prefill_kwargs={"mm_token_type_ids": audio_only},
            span_safe_chunking=False,
        )
        is True
    )


@pytest.mark.unit
def test_exact_gemma4_verifier_forwards_per_layer_inputs():
    from heylook_llm.models._primitives.caches import KVCache, RotatingKVCache
    from heylook_llm.models.gemma4.language import _EXACT_VERIFIER

    raw = _dense_text_cfg(num_layers=2)
    raw["hidden_size_per_layer_input"] = 16
    raw["vocab_size_per_layer_input"] = 64
    raw["exact_speculative_verify"] = False
    mx.random.seed(91)
    lm = Gemma4LanguageModel(Gemma4TextConfig.from_dict(raw))
    mx.eval(lm.parameters())

    def _fresh_cache():
        return [
            RotatingKVCache(max_size=raw["sliding_window"]),
            KVCache(),
        ]

    prefix = mx.array([[1, 5, 9, 12]], dtype=mx.int32)
    verify_toks = mx.array([[3, 7, 11, 15]], dtype=mx.int32)

    cache_ref = _fresh_cache()
    _ = lm(prefix, cache=cache_ref)
    out_ref = lm(verify_toks, cache=cache_ref, capture_layer_ids=[0, 1])

    cache_ver = _fresh_cache()
    _ = lm(prefix, cache=cache_ver)
    out_ver = _EXACT_VERIFIER(
        lm,
        verify_toks,
        cache=cache_ver,
        capture_layer_ids=[0, 1],
    )
    mx.eval(out_ref.logits, out_ver.logits, *out_ref.hidden_states, *out_ver.hidden_states)
    assert float(mx.max(mx.abs(out_ref.logits - out_ver.logits)).item()) < 1e-4
    for h_ref, h_ver in zip(out_ref.hidden_states, out_ver.hidden_states):
        assert float(mx.max(mx.abs(h_ref - h_ver)).item()) < 1e-4

    # Also check caller-supplied precomputed per_layer_inputs sliced by cache offset.
    full_toks = mx.concatenate([prefix, verify_toks], axis=1)
    full_pli = lm.model.get_per_layer_inputs(full_toks)
    cache_pli = _fresh_cache()
    _ = lm(prefix, cache=cache_pli, per_layer_inputs=full_pli)
    out_pli = _EXACT_VERIFIER(
        lm,
        verify_toks,
        cache=cache_pli,
        per_layer_inputs=full_pli,
    )
    mx.eval(out_pli.logits)
    assert float(mx.max(mx.abs(out_ref.logits - out_pli.logits)).item()) < 1e-4




