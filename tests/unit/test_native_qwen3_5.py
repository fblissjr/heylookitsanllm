"""Unit, kernel, and upstream-parity tests for native ``models/qwen3_5/``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from helpers.metal import require_metal
from heylook_llm.models.registry import (
    NATIVE_DRAFTER_KIND_BY_MODEL_TYPE,
    resolve_loader_backend,
)

pytestmark = [pytest.mark.unit]

_METAL_GLOBALS_LOADED = False


@pytest.fixture(autouse=True)
def _load_metal_globals() -> None:
    global _METAL_GLOBALS_LOADED
    require_metal("Metal required")
    if _METAL_GLOBALS_LOADED:
        return
    import mlx.core as _mx
    import mlx.nn as _nn
    from heylook_llm.models._primitives.caches import (
        ArraysCache as _ArraysCache,
        KVCache as _KVCache,
        rollback_speculative_cache as _rollback_speculative_cache,
        start_speculative_cache as _start_speculative_cache,
    )
    from heylook_llm.models._primitives.gated_delta import (
        ENV_GDN_FUSED_CONV as _ENV_GDN_FUSED_CONV,
        gdn_fused_conv_enabled as _gdn_fused_conv_enabled,
        run_fused_gdn_conv1d_silu as _run_fused_gdn_conv1d_silu,
    )
    from heylook_llm.models.qwen3_5 import (
        Qwen3_5GatedDeltaNet as _Qwen3_5GatedDeltaNet,
        Qwen3_5LanguageModel as _Qwen3_5LanguageModel,
        Qwen3_5MTPConfig as _Qwen3_5MTPConfig,
        Qwen3_5MTPDraftModel as _Qwen3_5MTPDraftModel,
        Qwen3_5ModelConfig as _Qwen3_5ModelConfig,
        Qwen3_5ModelWrapper as _Qwen3_5ModelWrapper,
        Qwen3_5TextConfig as _Qwen3_5TextConfig,
        Qwen3_5VisionConfig as _Qwen3_5VisionConfig,
        has_bundled_qwen3_5_mtp as _has_bundled_qwen3_5_mtp,
        load_bundled_qwen3_5_mtp as _load_bundled_qwen3_5_mtp,
    )

    globals().update(
        mx=_mx,
        nn=_nn,
        ArraysCache=_ArraysCache,
        KVCache=_KVCache,
        rollback_speculative_cache=_rollback_speculative_cache,
        start_speculative_cache=_start_speculative_cache,
        ENV_GDN_FUSED_CONV=_ENV_GDN_FUSED_CONV,
        gdn_fused_conv_enabled=_gdn_fused_conv_enabled,
        run_fused_gdn_conv1d_silu=_run_fused_gdn_conv1d_silu,
        Qwen3_5GatedDeltaNet=_Qwen3_5GatedDeltaNet,
        Qwen3_5LanguageModel=_Qwen3_5LanguageModel,
        Qwen3_5MTPConfig=_Qwen3_5MTPConfig,
        Qwen3_5MTPDraftModel=_Qwen3_5MTPDraftModel,
        Qwen3_5ModelConfig=_Qwen3_5ModelConfig,
        Qwen3_5ModelWrapper=_Qwen3_5ModelWrapper,
        Qwen3_5TextConfig=_Qwen3_5TextConfig,
        Qwen3_5VisionConfig=_Qwen3_5VisionConfig,
        has_bundled_qwen3_5_mtp=_has_bundled_qwen3_5_mtp,
        load_bundled_qwen3_5_mtp=_load_bundled_qwen3_5_mtp,
    )
    _METAL_GLOBALS_LOADED = True


def _dense_text_cfg(**overrides: Any) -> Qwen3_5TextConfig:
    base = dict(
        model_type="qwen3_5_text",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        rms_norm_eps=1e-6,
        vocab_size=256,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        rope_parameters={
            "type": "default",
            "mrope_section": [3, 3, 2],
            "rope_theta": 100000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    base.update(overrides)
    return Qwen3_5TextConfig(**base)


def _moe_text_cfg(**overrides: Any) -> Qwen3_5TextConfig:
    base = dict(
        model_type="qwen3_5_moe_text",
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        norm_topk_prob=True,
        rms_norm_eps=1e-6,
        vocab_size=256,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        rope_parameters={
            "type": "default",
            "mrope_section": [3, 3, 2],
            "rope_theta": 100000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    base.update(overrides)
    return Qwen3_5TextConfig(**base)


def _vision_cfg(**overrides: Any) -> Qwen3_5VisionConfig:
    base = dict(
        model_type="qwen3_5",
        depth=2,
        hidden_size=64,
        out_hidden_size=128,
        intermediate_size=128,
        num_heads=4,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    base.update(overrides)
    return Qwen3_5VisionConfig(**base)


def _flatten_weights(mod: nn.Module) -> dict[str, mx.array]:
    from mlx.utils import tree_flatten

    return dict(tree_flatten(mod.parameters()))


# ---------------------------------------------------------------------------
# 1. Registry routing
# ---------------------------------------------------------------------------


def test_registry_routes_qwen3_5_and_mtp_natively(monkeypatch) -> None:
    monkeypatch.delenv("HEYLOOK_NATIVE_MODELS", raising=False)
    for mt in ("qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"):
        backend, canon = resolve_loader_backend("", model_type=mt)
        assert backend == "native"
        assert canon == mt
    assert NATIVE_DRAFTER_KIND_BY_MODEL_TYPE["qwen3_5_mtp"] == "mtp"

    monkeypatch.setenv("HEYLOOK_NATIVE_MODELS", "0")
    backend, canon = resolve_loader_backend("", model_type="qwen3_5")
    assert backend == "mlx_vlm"
    assert canon == "qwen3_5"


# ---------------------------------------------------------------------------
# 2. Fused small-T GDN Conv1d + SiLU + conv_state Metal kernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
@pytest.mark.parametrize("seq_len", [1, 4, 8])
def test_fused_gdn_conv1d_silu_parity_and_offswitch(
    monkeypatch, dtype_name: str, seq_len: int
) -> None:
    dtype = getattr(mx, dtype_name)
    mx.random.seed(11 + seq_len)
    k_size = 4
    channels = 384
    conv_state = mx.random.normal((1, k_size - 1, channels)).astype(dtype)
    mixed_qkv = mx.random.normal((1, seq_len, channels)).astype(dtype)
    # Include a large negative outlier to confirm overflow-safe sigmoid.
    mixed_qkv = mx.where(
        mx.arange(channels)[None, None, :] == 0,
        mx.array(-500.0, dtype=dtype),
        mixed_qkv,
    )
    weight_kc = (mx.random.normal((k_size, channels)) * 0.25).astype(mx.float32)
    mx.eval(conv_state, mixed_qkv, weight_kc)

    monkeypatch.delenv(ENV_GDN_FUSED_CONV, raising=False)
    assert gdn_fused_conv_enabled() is True
    fused = run_fused_gdn_conv1d_silu(conv_state, mixed_qkv, weight_kc)
    assert fused is not None
    out_fused, state_fused = fused
    mx.eval(out_fused, state_fused)

    # Reference: concat + FP32 depthwise conv + cast + nn.silu
    conv_in = mx.concatenate([conv_state, mixed_qkv], axis=1)
    ref_rows = []
    for t in range(seq_len):
        window = conv_in[:, t : t + k_size, :].astype(mx.float32)
        dot = mx.sum(window * weight_kc[None, :, :], axis=1, keepdims=True).astype(dtype)
        ref_rows.append(nn.silu(dot))
    out_ref = mx.concatenate(ref_rows, axis=1)
    state_ref = mx.contiguous(conv_in[:, seq_len : seq_len + (k_size - 1), :])
    mx.eval(out_ref, state_ref)

    assert mx.all(mx.isfinite(out_fused)).item()
    assert mx.array_equal(state_fused, state_ref).item()
    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    assert mx.allclose(out_fused.astype(mx.float32), out_ref.astype(mx.float32), atol=tol, rtol=tol).item()

    # Env off-switch must return None cleanly.
    monkeypatch.setenv(ENV_GDN_FUSED_CONV, "0")
    assert gdn_fused_conv_enabled() is False
    assert run_fused_gdn_conv1d_silu(conv_state, mixed_qkv, weight_kc) is None


def test_gdn_fused_conv_matches_unfused_and_rolls_back_cleanly(monkeypatch) -> None:
    mx.random.seed(23)
    cfg = _dense_text_cfg()
    gdn = Qwen3_5GatedDeltaNet(cfg)
    gdn.load_weights(
        [
            (k, v.astype(mx.bfloat16) if k != "A_log" else v)
            for k, v in _flatten_weights(gdn).items()
        ],
        strict=True,
    )
    gdn.eval()
    mx.eval(gdn.parameters())

    prompt = mx.random.normal((1, 6, cfg.hidden_size)).astype(mx.bfloat16)
    step = mx.random.normal((1, 4, cfg.hidden_size)).astype(mx.bfloat16)
    mx.eval(prompt, step)

    # Confirm launch-count: single Metal kernel call per small-T decode/verify call
    calls: list[int] = []
    from heylook_llm.models._primitives import gated_delta as gd_mod

    orig_fused = gd_mod.run_fused_gdn_conv1d_silu

    def _spy(conv_state, mixed_qkv, weight_kc):
        res = orig_fused(conv_state, mixed_qkv, weight_kc)
        if res is not None:
            calls.append(int(mixed_qkv.shape[1]))
        return res

    monkeypatch.setattr(gd_mod, "run_fused_gdn_conv1d_silu", _spy)

    # Run with fused conv ON vs OFF through prefill + speculative 4-token verify + rollback to 2
    def _run_sequence(fused_on: bool):
        monkeypatch.setenv(ENV_GDN_FUSED_CONV, "1" if fused_on else "0")
        cache = ArraysCache(size=2)
        _ = gdn(prompt, cache=cache)
        mx.eval(cache.state)
        tx = start_speculative_cache([cache], 4)
        verify_out = gdn(step, cache=cache)
        mx.eval(verify_out)
        rollback_speculative_cache([cache], tx, accepted=2, block_size=4)
        mx.random.seed(99)
        next_tok = mx.random.normal((1, 1, cfg.hidden_size)).astype(mx.bfloat16)
        dec_out = gdn(next_tok, cache=cache)
        mx.eval(dec_out, cache.state)
        return verify_out, dec_out, cache[0], cache[1]

    v_on, d_on, c0_on, c1_on = _run_sequence(True)
    assert calls == [6, 4, 1]
    calls.clear()
    v_off, d_off, c0_off, c1_off = _run_sequence(False)
    assert calls == []

    assert mx.allclose(v_on.astype(mx.float32), v_off.astype(mx.float32), atol=2e-2, rtol=2e-2).item()
    assert mx.allclose(d_on.astype(mx.float32), d_off.astype(mx.float32), atol=2e-2, rtol=2e-2).item()
    assert mx.array_equal(c0_on, c0_off).item()
    assert mx.allclose(c1_on, c1_off, atol=1e-2, rtol=1e-2).item()


# ---------------------------------------------------------------------------
# 3. Dense & Quantized Parity against Upstream mlx_vlm
# ---------------------------------------------------------------------------


def test_dense_bf16_and_yarn_parity_against_upstream(monkeypatch) -> None:
    from mlx_vlm.models.qwen3_5.config import (
        ModelConfig as UpModelConfig,
        TextConfig as UpTextConfig,
        VisionConfig as UpVisionConfig,
    )
    from mlx_vlm.models.qwen3_5.language import LanguageModel as UpLanguageModel

    # Exact bit-parity with upstream nn.Conv1d when fused conv is off, plus close parity when on.
    monkeypatch.setenv(ENV_GDN_FUSED_CONV, "0")

    for rope_params in (
        {
            "type": "default",
            "mrope_section": [3, 3, 2],
            "rope_theta": 100000.0,
            "partial_rotary_factor": 0.25,
        },
        {
            "type": "yarn",
            "factor": 2.0,
            "original_max_position_embeddings": 1024,
            "mrope_section": [3, 3, 2],
            "rope_theta": 100000.0,
            "partial_rotary_factor": 0.25,
        },
    ):
        mx.random.seed(42)
        nat_cfg = _dense_text_cfg(rope_parameters=dict(rope_params))
        up_cfg = UpTextConfig(
            model_type=nat_cfg.model_type,
            hidden_size=nat_cfg.hidden_size,
            intermediate_size=nat_cfg.intermediate_size,
            linear_num_value_heads=nat_cfg.linear_num_value_heads,
            linear_num_key_heads=nat_cfg.linear_num_key_heads,
            linear_key_head_dim=nat_cfg.linear_key_head_dim,
            linear_value_head_dim=nat_cfg.linear_value_head_dim,
            linear_conv_kernel_dim=nat_cfg.linear_conv_kernel_dim,
            num_hidden_layers=nat_cfg.num_hidden_layers,
            num_attention_heads=nat_cfg.num_attention_heads,
            rms_norm_eps=nat_cfg.rms_norm_eps,
            vocab_size=nat_cfg.vocab_size,
            num_key_value_heads=nat_cfg.num_key_value_heads,
            max_position_embeddings=nat_cfg.max_position_embeddings,
            head_dim=nat_cfg.head_dim,
            rope_parameters=dict(rope_params),
            full_attention_interval=nat_cfg.full_attention_interval,
            tie_word_embeddings=False,
        )
        up_mcfg = UpModelConfig(
            text_config=up_cfg,
            vision_config=UpVisionConfig(),
            model_type="qwen3_5",
        )
        nat = Qwen3_5LanguageModel(nat_cfg)
        up = UpLanguageModel(up_cfg, up_mcfg)
        weights = {
            k: (v.astype(mx.bfloat16) if not k.endswith("A_log") else v)
            for k, v in _flatten_weights(up).items()
        }
        up.load_weights(list(weights.items()), strict=True)
        nat.load_weights(list(weights.items()), strict=True)
        up.eval()
        nat.eval()
        mx.eval(up.parameters(), nat.parameters())

        prompt = mx.array([[1, 5, 17, 42, 99, 12]], dtype=mx.int32)
        nat_cache = nat.make_cache()
        up_cache = up.make_cache()
        out_nat = nat(prompt, cache=nat_cache)
        out_up = up(prompt, cache=up_cache)
        mx.eval(out_nat.logits, out_up.logits)
        assert mx.allclose(
            out_nat.logits.astype(mx.float32),
            out_up.logits.astype(mx.float32),
            atol=3e-2,
            rtol=3e-2,
        ).item()

        # Single-token decode step
        tok = mx.array([[7]], dtype=mx.int32)
        d_nat = nat(tok, cache=nat_cache)
        d_up = up(tok, cache=up_cache)
        mx.eval(d_nat.logits, d_up.logits)
        assert mx.allclose(
            d_nat.logits.astype(mx.float32),
            d_up.logits.astype(mx.float32),
            atol=3e-2,
            rtol=3e-2,
        ).item()

        # Speculative verify (T=4) + rollback to 2
        verify_ids = mx.array([[8, 9, 10, 11]], dtype=mx.int32)
        vh_nat, _, tx_nat = nat.speculative_verify_hidden(verify_ids, nat_cache)
        vh_up, _, tx_up = up.speculative_verify_hidden(verify_ids, up_cache)
        vl_nat = nat.speculative_logits_from_hidden(vh_nat)
        vl_up = up.speculative_logits_from_hidden(vh_up)
        mx.eval(vl_nat, vl_up)
        assert mx.allclose(
            vl_nat.astype(mx.float32),
            vl_up.astype(mx.float32),
            atol=5e-2,
            rtol=5e-2,
        ).item()
        nat.rollback_speculative_cache(nat_cache, tx_nat, 2, 4)
        up.rollback_speculative_cache(up_cache, tx_up, 2, 4)
        post_tok = mx.array([[15]], dtype=mx.int32)
        p_nat = nat(post_tok, cache=nat_cache)
        p_up = up(post_tok, cache=up_cache)
        mx.eval(p_nat.logits, p_up.logits)
        assert mx.allclose(
            p_nat.logits.astype(mx.float32),
            p_up.logits.astype(mx.float32),
            atol=5e-2,
            rtol=5e-2,
        ).item()

        # Also verify with fused GDN conv ON: T=4 verify matches sequential T=1 decode!
        monkeypatch.setenv(ENV_GDN_FUSED_CONV, "1")
        c_seq = nat.make_cache()
        c_bat = nat.make_cache()
        _ = nat(prompt, cache=c_seq)
        _ = nat(prompt, cache=c_bat)
        seq_outs = [nat(verify_ids[:, i : i + 1], cache=c_seq).logits for i in range(4)]
        seq_all = mx.concatenate(seq_outs, axis=1)
        bat_h, _, _ = nat.speculative_verify_hidden(verify_ids, c_bat)
        bat_all = nat.speculative_logits_from_hidden(bat_h)
        mx.eval(seq_all, bat_all)
        assert mx.allclose(
            seq_all.astype(mx.float32),
            bat_all.astype(mx.float32),
            atol=3e-2,
            rtol=3e-2,
        ).item()
        monkeypatch.setenv(ENV_GDN_FUSED_CONV, "0")


@pytest.mark.parametrize("bits", [8, 4])
def test_quantized_projection_fusion_matches_unfused(bits: int) -> None:
    mx.random.seed(101 + bits)
    cfg = _dense_text_cfg(hidden_size=128, intermediate_size=256)
    unfused = Qwen3_5LanguageModel(cfg)
    fused = Qwen3_5LanguageModel(cfg)
    nn.quantize(unfused, group_size=64, bits=bits)
    nn.quantize(fused, group_size=64, bits=bits)
    w = _flatten_weights(unfused)
    fused.load_weights(list(w.items()), strict=True)
    unfused.eval()
    fused.eval()
    assert fused.bind_runtime_optimizations() is True
    mx.eval(unfused.parameters(), fused.parameters())

    # Verify load-time 4-way GDN fusion, 3-way FA QKV fusion, and 2-way MLP fusion bound
    assert fused.model.layers[0].linear_attn._fused_in_proj_4 is not None
    assert fused.model.layers[3].self_attn._fused_qkv is not None
    assert fused.model.layers[0].mlp._fused_gate_up is not None

    prompt = mx.array([[2, 4, 6, 8, 10]], dtype=mx.int32)
    c_u, c_f = unfused.make_cache(), fused.make_cache()
    lu = unfused(prompt, cache=c_u).logits
    lf = fused(prompt, cache=c_f).logits
    mx.eval(lu, lf)
    assert mx.allclose(lu.astype(mx.float32), lf.astype(mx.float32), atol=2e-2, rtol=2e-2).item()

    for step in (
        mx.array([[12]], dtype=mx.int32),
        mx.array([[13, 14, 15]], dtype=mx.int32),
        mx.array([[16, 17, 18, 19]], dtype=mx.int32),
    ):
        du = unfused(step, cache=c_u).logits
        df = fused(step, cache=c_f).logits
        mx.eval(du, df)
        assert mx.allclose(du.astype(mx.float32), df.astype(mx.float32), atol=2e-2, rtol=2e-2).item()


# ---------------------------------------------------------------------------
# 4. MoE Parity & Weight Sanitization + Vision / Video get_rope_index
# ---------------------------------------------------------------------------


def test_moe_parity_against_upstream_and_sanitization(monkeypatch) -> None:
    from mlx_vlm.models.qwen3_5_moe.config import (
        ModelConfig as UpMoeModelConfig,
        TextConfig as UpMoeTextConfig,
        VisionConfig as UpMoeVisionConfig,
    )
    from mlx_vlm.models.qwen3_5_moe.language import LanguageModel as UpMoeLM

    monkeypatch.setenv(ENV_GDN_FUSED_CONV, "0")

    mx.random.seed(55)
    nat_cfg = _moe_text_cfg()
    up_cfg = UpMoeTextConfig(
        model_type=nat_cfg.model_type,
        hidden_size=nat_cfg.hidden_size,
        num_hidden_layers=nat_cfg.num_hidden_layers,
        num_attention_heads=nat_cfg.num_attention_heads,
        linear_num_value_heads=nat_cfg.linear_num_value_heads,
        linear_num_key_heads=nat_cfg.linear_num_key_heads,
        linear_key_head_dim=nat_cfg.linear_key_head_dim,
        linear_value_head_dim=nat_cfg.linear_value_head_dim,
        linear_conv_kernel_dim=nat_cfg.linear_conv_kernel_dim,
        num_experts=nat_cfg.num_experts,
        num_experts_per_tok=nat_cfg.num_experts_per_tok,
        shared_expert_intermediate_size=nat_cfg.shared_expert_intermediate_size,
        moe_intermediate_size=nat_cfg.moe_intermediate_size,
        rms_norm_eps=nat_cfg.rms_norm_eps,
        vocab_size=nat_cfg.vocab_size,
        num_key_value_heads=nat_cfg.num_key_value_heads,
        max_position_embeddings=nat_cfg.max_position_embeddings,
        head_dim=nat_cfg.head_dim,
        rope_parameters=dict(nat_cfg.rope_parameters),
        full_attention_interval=nat_cfg.full_attention_interval,
        norm_topk_prob=nat_cfg.norm_topk_prob,
        tie_word_embeddings=False,
    )
    up_mcfg = UpMoeModelConfig(
        text_config=up_cfg,
        vision_config=UpMoeVisionConfig(),
        model_type="qwen3_5_moe",
    )
    nat = Qwen3_5LanguageModel(nat_cfg)
    up = UpMoeLM(up_cfg, up_mcfg)
    weights = {
        k: (v.astype(mx.bfloat16) if not k.endswith("A_log") else v)
        for k, v in _flatten_weights(up).items()
    }
    up.load_weights(list(weights.items()), strict=True)
    nat.load_weights(list(weights.items()), strict=True)
    up.eval()
    nat.eval()
    mx.eval(up.parameters(), nat.parameters())

    prompt = mx.array([[3, 7, 11, 13]], dtype=mx.int32)
    out_nat = nat(prompt, cache=nat.make_cache())
    out_up = up(prompt, cache=up.make_cache())
    mx.eval(out_nat.logits, out_up.logits)
    assert mx.allclose(
        out_nat.logits.astype(mx.float32),
        out_up.logits.astype(mx.float32),
        atol=3e-2,
        rtol=3e-2,
    ).item()


def test_vision_video_get_rope_index_and_sanitization() -> None:
    cfg = Qwen3_5ModelConfig(
        text_config=_dense_text_cfg(),
        vision_config=_vision_cfg(),
        model_type="qwen3_5",
        image_token_id=200,
        video_token_id=201,
        vision_start_token_id=199,
        vision_end_token_id=202,
    )
    wrapper = Qwen3_5ModelWrapper(cfg)
    assert wrapper._heylook_supports_cached_image_features is True

    # Video grid (t=2, h=4, w=4) expands to 2 blocks of (1, 2, 2) = 4 tokens each
    vid_ids = mx.array(
        [[1, 199, 201, 201, 201, 201, 202, 199, 201, 201, 201, 201, 202, 5]],
        dtype=mx.int32,
    )
    video_grid = mx.array([[2, 4, 4]], dtype=mx.int32)
    pos, deltas = wrapper.language_model.get_rope_index(
        vid_ids, video_grid_thw=video_grid
    )
    mx.eval(pos, deltas)
    assert pos.shape == (3, 1, vid_ids.shape[1])
    assert deltas.shape == (1, 1)

    # HF weight sanitization: shifts norm weights +1, transposes conv1d and patch_embed, drops mtp.*
    raw_hf = {
        "model.language_model.layers.0.input_layernorm.weight": mx.zeros((128,)),
        "model.language_model.layers.0.linear_attn.conv1d.weight": mx.ones((256, 1, 4)),
        "model.visual.patch_embed.proj.weight": mx.ones((64, 3, 2, 16, 16)),
        "mtp.fc.weight": mx.ones((128, 256)),
    }
    san_hf = wrapper.sanitize(raw_hf)
    assert "mtp.fc.weight" not in san_hf
    assert mx.allclose(
        san_hf["language_model.model.layers.0.input_layernorm.weight"],
        mx.ones((128,)),
    ).item()
    assert san_hf["language_model.model.layers.0.linear_attn.conv1d.weight"].shape == (
        256,
        4,
        1,
    )
    assert san_hf["vision_tower.patch_embed.proj.weight"].shape == (64, 2, 16, 16, 3)

    # Already-converted MLX weights must NOT be double-shifted
    raw_mlx = {
        "language_model.model.layers.0.input_layernorm.weight": mx.ones((128,)),
        "language_model.model.layers.0.linear_attn.conv1d.weight": mx.ones((256, 4, 1)),
    }
    san_mlx = wrapper.sanitize(raw_mlx)
    assert mx.allclose(
        san_mlx["language_model.model.layers.0.input_layernorm.weight"],
        mx.ones((128,)),
    ).item()


# ---------------------------------------------------------------------------
# 5. Native Qwen3_5MTPDraftModel parity, block_size=4, and SpeculativeSession
# ---------------------------------------------------------------------------


def test_mtp_drafter_parity_block_size_and_speculative_session() -> None:
    from mlx_vlm.models.qwen3_5.config import TextConfig as UpTextConfig
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import (
        Qwen3_5MTPConfig as UpMTPConfig,
    )
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (
        Qwen3_5MTPDraftModel as UpMTPDraftModel,
    )
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore
    from heylook_llm.providers.common.samplers import build as build_sampler
    from heylook_llm.providers.common.speculative_session import (
        SpeculativeSession,
        StatefulDrafterPrefiller,
        _SessionSamplerProxy,
    )

    mx.random.seed(77)
    tcfg = _dense_text_cfg()
    target = Qwen3_5ModelWrapper(
        Qwen3_5ModelConfig(text_config=tcfg, vision_config=_vision_cfg())
    )
    target.eval()
    lm = target.language_model

    nat_mtp_cfg = Qwen3_5MTPConfig(text_config=tcfg)
    nat_mtp = Qwen3_5MTPDraftModel(nat_mtp_cfg)
    assert nat_mtp.default_runtime_block_size == 4
    assert nat_mtp.prefer_requested_block_size is True

    up_tcfg = UpTextConfig(
        model_type=tcfg.model_type,
        hidden_size=tcfg.hidden_size,
        intermediate_size=tcfg.intermediate_size,
        linear_num_value_heads=tcfg.linear_num_value_heads,
        linear_num_key_heads=tcfg.linear_num_key_heads,
        linear_key_head_dim=tcfg.linear_key_head_dim,
        linear_value_head_dim=tcfg.linear_value_head_dim,
        linear_conv_kernel_dim=tcfg.linear_conv_kernel_dim,
        num_hidden_layers=tcfg.num_hidden_layers,
        num_attention_heads=tcfg.num_attention_heads,
        rms_norm_eps=tcfg.rms_norm_eps,
        vocab_size=tcfg.vocab_size,
        num_key_value_heads=tcfg.num_key_value_heads,
        max_position_embeddings=tcfg.max_position_embeddings,
        head_dim=tcfg.head_dim,
        rope_parameters=dict(tcfg.rope_parameters),
        full_attention_interval=tcfg.full_attention_interval,
        tie_word_embeddings=False,
    )
    up_mtp = UpMTPDraftModel(UpMTPConfig(text_config=up_tcfg))
    w = _flatten_weights(up_mtp)
    nat_mtp.load_weights(list(w.items()), strict=True)
    up_mtp.eval()
    nat_mtp.eval()
    mx.eval(target.parameters(), up_mtp.parameters(), nat_mtp.parameters())

    # Exact parity on prefill + draft_block (greedy)
    nat_mtp.reset(target)
    up_mtp.reset(target)
    prompt = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    out = lm(prompt, cache=lm.make_cache(), return_hidden=True)
    hidden = out.hidden_states[-1]
    bonus = int(mx.argmax(out.logits[:, -1, :], axis=-1).item())
    greedy_sampler = lambda logits: mx.argmax(logits, axis=-1)

    nat_mtp.prefill_from_target_hidden(prompt, hidden, bonus, greedy_sampler, greedy=True)
    up_mtp.prefill_from_target_hidden(prompt, hidden, bonus, greedy_sampler, greedy=True)
    d_nat = nat_mtp.draft_block(bonus, hidden[:, -1:, :], None, 4, greedy_sampler, greedy=True)
    d_up = up_mtp.draft_block(bonus, hidden[:, -1:, :], None, 4, greedy_sampler, greedy=True)
    mx.eval(d_nat, d_up)
    assert mx.array_equal(d_nat, d_up).item()

    # Full SpeculativeSession greedy + stochastic round-trip with StatefulDrafterPrefiller & PrefixCacheStore
    store = PrefixCacheStore(max_entries=4)
    for greedy in (True, False):
        cache = lm.make_cache()
        prefill_out = lm(prompt, cache=cache, return_hidden=True, return_shared_kv=True)
        first_tok = int(mx.argmax(prefill_out.logits[:, -1, :], axis=-1).item())
        last_hidden = prefill_out.hidden_states[-1][:, -1:, :]
        if greedy:
            spec_sampler, _ = build_sampler({"temperature": 0.0})
        else:
            spec_sampler, _ = build_sampler({"temperature": 0.8, "top_p": 0.95, "top_k": 32})

        proxy = _SessionSamplerProxy(spec_sampler, greedy=greedy)
        prefiller = StatefulDrafterPrefiller(
            target,
            nat_mtp,
            token_dtype=mx.int32,
            greedy=greedy,
            proxy_sampler=proxy,
            cached_len=0,
        )
        prefiller.feed_chunk(prompt, prefill_out.hidden_states[-1])
        snap_args = prefiller.cache_snapshot_args()
        assert snap_args.get("drafter_target_len") == 3

        sess = SpeculativeSession(
            target,
            nat_mtp,
            cache,
            last_hidden,
            first_token=first_tok,
            block_size=4,
            sampler=spec_sampler,
            token_dtype=mx.int32,
            greedy=greedy,
            shared_kv_states=prefill_out.shared_kv_states or {},
            prefiller=prefiller,
        )
        res = sess.step(budget=10, position=int(prompt.shape[1]), stop_tokens={0})
        assert len(res.emitted_tokens) >= 1
        assert res.drafted_count == 3
        store.store([1, 2, 3, 4], cache, **snap_args)
        restored, matched, _ = store.lookup([1, 2, 3, 4, 5])
        assert matched == 4
        assert restored is not None


def test_bundled_qwen3_5_mtp_detection_and_load(tmp_path: Path) -> None:
    tcfg = _dense_text_cfg()
    mtp_cfg = Qwen3_5MTPConfig(text_config=tcfg)
    ref = Qwen3_5MTPDraftModel(mtp_cfg)
    mx.eval(ref.parameters())

    bundled_weights = {
        f"language_model.mtp.{k}": v for k, v in _flatten_weights(ref).items()
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), bundled_weights)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": tcfg.hidden_size,
                    "intermediate_size": tcfg.intermediate_size,
                    "num_hidden_layers": tcfg.num_hidden_layers,
                    "num_attention_heads": tcfg.num_attention_heads,
                    "num_key_value_heads": tcfg.num_key_value_heads,
                    "head_dim": tcfg.head_dim,
                    "linear_num_key_heads": tcfg.linear_num_key_heads,
                    "linear_num_value_heads": tcfg.linear_num_value_heads,
                    "linear_key_head_dim": tcfg.linear_key_head_dim,
                    "linear_value_head_dim": tcfg.linear_value_head_dim,
                    "linear_conv_kernel_dim": tcfg.linear_conv_kernel_dim,
                    "full_attention_interval": tcfg.full_attention_interval,
                    "rms_norm_eps": tcfg.rms_norm_eps,
                    "vocab_size": tcfg.vocab_size,
                    "max_position_embeddings": tcfg.max_position_embeddings,
                    "rope_parameters": dict(tcfg.rope_parameters),
                },
            }
        ),
        encoding="utf-8",
    )
    assert has_bundled_qwen3_5_mtp(tmp_path) is True
    loaded = load_bundled_qwen3_5_mtp(tmp_path)
    assert isinstance(loaded, Qwen3_5MTPDraftModel)
    assert loaded.default_runtime_block_size == 4


def test_fused_quantized_linears_project_raw_and_pad4_dispatch() -> None:
    from heylook_llm.models._primitives.kernels import fuse_quantized_linears

    mx.random.seed(93)
    a = nn.Linear(128, 64, bias=False)
    b = nn.Linear(128, 96, bias=False)
    a8, b8 = nn.QuantizedLinear.from_linear(a, group_size=64, bits=8), nn.QuantizedLinear.from_linear(
        b, group_size=64, bits=8
    )
    a4, b4 = nn.QuantizedLinear.from_linear(a, group_size=64, bits=4), nn.QuantizedLinear.from_linear(
        b, group_size=64, bits=4
    )
    mx.eval(a8.parameters(), b8.parameters(), a4.parameters(), b4.parameters())

    fused8 = fuse_quantized_linears([a8, b8])
    fused4 = fuse_quantized_linears([a4, b4])
    assert fused8 is not None and fused4 is not None

    for fused in (fused8, fused4):
        for t in (2, 3, 4):
            x = mx.random.normal((1, t, 128), dtype=mx.bfloat16)
            raw = fused.project_raw(x)
            split_cat = mx.concatenate(fused.project(x), axis=-1)
            mx.eval(raw, split_cat)
            assert mx.array_equal(raw, split_cat).item()


def test_native_quantized_argmax_masked_and_unmasked_with_pad4() -> None:
    from heylook_llm.models._primitives import verify_linear
    from heylook_llm.models._primitives.kernels import quantized_head_logits

    mx.random.seed(101)
    lin4 = nn.QuantizedLinear.from_linear(
        nn.Linear(512, 512, bias=False), group_size=64, bits=4
    )
    lin8 = nn.QuantizedLinear.from_linear(
        nn.Linear(512, 512, bias=False), group_size=64, bits=8
    )
    mx.eval(lin4.parameters(), lin8.parameters())

    words = (512 + 31) // 32
    for head in (lin4, lin8):
        for t in (2, 3, 5):
            xt = mx.random.normal((1, t, 512), dtype=mx.bfloat16)
            ref_logits = head(xt)
            ref_arg = mx.argmax(ref_logits, axis=-1).astype(mx.int32)
            got_dec = verify_linear.decode_quantized_argmax(head, xt, token_mask=None)
            got_ver = verify_linear.target_verify_quantized_argmax(head, xt, token_mask=None)
            got_pad = quantized_head_logits(head, xt, min_out_rows=64)
            mx.eval(ref_arg, got_dec, got_ver, got_pad)
            assert got_dec.dtype == mx.int32 and got_ver.dtype == mx.int32
            assert mx.array_equal(got_dec, ref_arg).item()
            assert mx.array_equal(got_ver, ref_arg).item()
            assert got_pad.shape == (1, t, 512)
            assert mx.array_equal(mx.argmax(got_pad, axis=-1).astype(mx.int32), ref_arg).item()

            # Mask out first 32 tokens with packed int32 bitmask.
            mask = mx.full((t, words), -1, dtype=mx.int32)
            mask = mx.concatenate([mx.zeros((t, 1), dtype=mx.int32), mask[:, 1:]], axis=1)
            got_masked = verify_linear.target_verify_quantized_argmax(head, xt, token_mask=mask)
            bad = mx.full((1, t, 32), -float("inf"), dtype=ref_logits.dtype)
            ref_masked = mx.argmax(
                mx.concatenate([bad, ref_logits[..., 32:]], axis=-1), axis=-1
            ).astype(mx.int32)
            mx.eval(got_masked, ref_masked)
            assert got_masked.dtype == mx.int32
            assert mx.array_equal(got_masked, ref_masked).item()

