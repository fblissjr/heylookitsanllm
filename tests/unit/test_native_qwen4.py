"""Synthetic ``.safetensors`` parity & contract tests for native Wave 3A Qwen4.

Uses tiny dimensions (<50 MB RAM total) so the suite never loads real 35B
checkpoints or interferes with a live inference server.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from heylook_llm.models.registry import (
    NATIVE_MODEL_TYPES,
    canonical_native_model_type,
    has_bundled_native_mtp,
    native_models_enabled,
    resolve_loader_backend,
)
from heylook_llm.providers.common.loader_routing import (
    has_bundled_mlx_mtp,
    mlx_drafter_kind,
    mlx_vlm_supports,
)
from heylook_llm.providers.mlx_describe import describe_static, static_inputs


def _require_metal():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU required for synthetic MLX parity tests")
    return mx


def _tiny_qwen4_moe_config_dict(
    *,
    model_type: str = "qwen4_moe",
    include_vision: bool = True,
    ple_layer_ids: list[int] | None = None,
    dense: bool = False,
) -> dict[str, Any]:
    text_cfg: dict[str, Any] = {
        "model_type": (
            "qwen4_text"
            if dense
            else ("qwen4_exp" if model_type == "qwen4_exp" else "qwen4_moe_text")
        ),
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
        "vocab_size": 512,
        "max_position_embeddings": 1024,
        "hc_count": 4,
        "hc_lowrank": 32,
        "full_attention_interval": 4,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 32,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "output_gate_type": "sigmoid" if model_type == "qwen4_exp" else "silu",
        "hidden_act": "silu",
        "eos_token_id": 0,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "type": "default",
            "mrope_section": [3, 3, 2],
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
    }
    if not dense:
        text_cfg.update(
            {
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 64,
                "norm_topk_prob": True,
                "ple_layer_ids": [1] if ple_layer_ids is None else ple_layer_ids,
                "ple_embed_dim": 64,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 64,
                "make_ngram_vocab_size_divisible_by": 16,
                "split_ngram_parts": 8,
                "seed": 1234,
            }
        )
    if not include_vision:
        text_cfg["model_type"] = model_type
        return text_cfg
    return {
        "model_type": model_type,
        "vocab_size": 512,
        "eos_token_id": [0],
        "image_token_id": 500,
        "video_token_id": 501,
        "vision_start_token_id": 502,
        "vision_end_token_id": 503,
        "text_config": text_cfg,
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "depth": 2,
            "hidden_size": 64,
            "out_hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
    }


def _save_synthetic_checkpoint(
    dst: Path,
    cfg_dict: dict[str, Any],
    *,
    quantize_mixed: bool = False,
    include_bundled_mtp: bool = False,
) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from heylook_llm.models.qwen4 import (
        Qwen4ExpMTPConfig,
        Qwen4ExpMTPDraftModel,
        Qwen4ModelConfig,
        Qwen4ModelWrapper,
        Qwen4TextConfig,
        Qwen4TextModelWrapper,
    )

    mx.random.seed(42)
    dst.mkdir(parents=True, exist_ok=True)
    is_vlm = "text_config" in cfg_dict and "vision_config" in cfg_dict
    if is_vlm:
        cfg = Qwen4ModelConfig.from_dict(cfg_dict)
        model: Any = Qwen4ModelWrapper(cfg)
    else:
        cfg = Qwen4TextConfig.from_dict(cfg_dict)
        model = Qwen4TextModelWrapper(cfg)

    # Convert floating weights to bfloat16 for realistic Metal parity.
    model.set_dtype(mx.bfloat16)
    # Keep PLE integer constants as int64.
    for _, mod in model.named_modules():
        if hasattr(mod, "layer_multipliers"):
            mod.layer_multipliers = mod.layer_multipliers.astype(mx.int64)
            mod.ngram_heads_vocab_sizes = mod.ngram_heads_vocab_sizes.astype(mx.int64)
            mod.ngram_heads_offsets = mod.ngram_heads_offsets.astype(mx.int64)

    out_cfg = dict(cfg_dict)
    if quantize_mixed:
        quant_map: dict[str, Any] = {"group_size": 32, "bits": 8, "mode": "affine"}

        def _pred(path: str, mod: nn.Module):
            if not hasattr(mod, "to_quantized"):
                return False
            if "vision_tower" in path or "ngram_embedding" in path:
                return False
            if path.endswith(("mlp.gate", "shared_expert_gate")):
                return False
            if isinstance(mod, nn.Embedding):
                return False
            if "switch_mlp" in path:
                quant_map[path] = {"group_size": 32, "bits": 4, "mode": "affine"}
                return {"group_size": 32, "bits": 4, "mode": "affine"}
            return True

        nn.quantize(model, group_size=32, bits=8, mode="affine", class_predicate=_pred)
        out_cfg["quantization"] = quant_map
        out_cfg["quantization_config"] = quant_map

    weights = dict(tree_flatten(model.parameters()))
    if include_bundled_mtp:
        mx.random.seed(99)
        mtp_cfg = Qwen4ExpMTPConfig.from_dict(
            {"model_type": "qwen4_exp_mtp", "text_config": cfg_dict.get("text_config", cfg_dict)}
        )
        mtp = Qwen4ExpMTPDraftModel(mtp_cfg)
        mtp.set_dtype(mx.bfloat16)
        for k, v in tree_flatten(mtp.parameters()):
            weights[f"language_model.mtp.{k}"] = v

    mx.eval(list(weights.values()))
    mx.save_safetensors(str(dst / "model.safetensors"), weights)
    (dst / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")


@pytest.mark.unit
def test_registry_dispatch_and_describe_static(tmp_path: Path, monkeypatch) -> None:
    ckpt = tmp_path / "qwen4_mock"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

    monkeypatch.delenv("HEYLOOK_NATIVE_MODELS", raising=False)
    assert native_models_enabled() is True
    assert canonical_native_model_type("qwen4_exp_text") == "qwen4_moe_text"
    assert "qwen4_moe" in NATIVE_MODEL_TYPES
    assert resolve_loader_backend(ckpt) == ("native", "qwen4_moe")
    assert mlx_vlm_supports("qwen4_moe") is True
    assert mlx_drafter_kind({"model_type": "qwen4_exp_mtp"}) == "mtp"
    assert mlx_drafter_kind({"model_type": "qwen3", "dflash_config": {"block_size": 8}}) == "dflash"

    cfg = {"model_path": str(ckpt), "modalities": ["text", "vision"]}
    si_on = static_inputs("q4", cfg, False, {})
    desc_on = describe_static("q4", cfg, type("C", (), {"model_dump": lambda self: cfg})(), written=False, derived={})
    assert desc_on.runtime.value == "mlx-vlm"
    assert "heylook native model modules (qwen4_moe)" in (desc_on.runtime.source or "")

    monkeypatch.setenv("HEYLOOK_NATIVE_MODELS", "0")
    assert native_models_enabled() is False
    assert resolve_loader_backend(ckpt) == ("mlx_vlm", "qwen4_moe")
    si_off = static_inputs("q4", cfg, False, {})
    assert si_off.engine_build != si_on.engine_build
    desc_off = describe_static("q4", cfg, type("C", (), {"model_dump": lambda self: cfg})(), written=False, derived={})
    assert desc_off.runtime.value == "mlx-vlm"
    assert desc_off.runtime.source == "heylook B=1 runner over mlx-vlm model modules"


@pytest.mark.unit
def test_native_qwen4_moe_parity_and_prefix_cache(tmp_path: Path, monkeypatch) -> None:
    mx = _require_metal()
    import numpy as np

    from heylook_llm.applets.anatomy_capture import is_qwen4_architecture
    from heylook_llm.models._primitives.caches import get_qsa_kv_cache_class
    from heylook_llm.models.registry import load_model_and_processor
    from heylook_llm.providers.common import mlx_vlm_adapter
    from heylook_llm.providers.common.prefix_cache import PrefixCacheStore

    ckpt = tmp_path / "qwen4_moe_tiny"
    _save_synthetic_checkpoint(ckpt, _tiny_qwen4_moe_config_dict(), quantize_mixed=True)
    monkeypatch.setattr(mlx_vlm_adapter, "load_processor_for_checkpoint", lambda *a, **kw: object())

    monkeypatch.setenv("HEYLOOK_NATIVE_MODELS", "1")
    native_model, _ = load_model_and_processor(ckpt)
    assert getattr(native_model, "_heylook_native_model", False) is True
    assert getattr(native_model, "_heylook_native_model_type", None) == "qwen4_moe"
    assert is_qwen4_architecture(native_model) is True

    # Load upstream mlx-vlm model directly from the same .safetensors checkpoint.
    from mlx_vlm.utils import load_model as upstream_load_model

    upstream_model = upstream_load_model(ckpt)

    # Dense regime (10 tokens <= indexer_budget=16) + sparse regime (24 tokens > 16).
    for seq_len in (10, 24):
        prompt = mx.array([[((i * 17 + 3) % 400) + 1 for i in range(seq_len)]], dtype=mx.int32)
        c_nat = native_model.make_cache()
        c_up = upstream_model.language_model.make_cache()
        out_nat = native_model.language_model(prompt, cache=c_nat).logits
        out_up = upstream_model.language_model(prompt, cache=c_up).logits
        mx.eval(out_nat, out_up)
        diff = float(np.max(np.abs(np.array(out_nat.astype(mx.float32)) - np.array(out_up.astype(mx.float32)))))
        assert diff < 0.15, f"seq_len={seq_len} prefill max_abs diff={diff}"
        assert mx.argmax(out_nat[:, -1], axis=-1).item() == mx.argmax(out_up[:, -1], axis=-1).item()

        # 3-step greedy decode parity.
        tok = mx.argmax(out_nat[:, -1:], axis=-1).astype(mx.int32)
        for step in range(3):
            ln = native_model.language_model(tok, cache=c_nat).logits
            lu = upstream_model.language_model(tok, cache=c_up).logits
            mx.eval(ln, lu)
            tn = int(mx.argmax(ln[:, -1], axis=-1).item())
            tu = int(mx.argmax(lu[:, -1], axis=-1).item())
            assert tn == tu, f"seq_len={seq_len} step={step}: {tn} != {tu}"
            tok = mx.array([[tn]], dtype=mx.int32)

    # PrefixCacheStore exact hit, partial trim, and safetensors snapshot round-trip.
    prompt_ids = [((i * 13 + 7) % 400) + 1 for i in range(20)]
    c_full = native_model.make_cache()
    ref_out = native_model.language_model(mx.array([prompt_ids], dtype=mx.int32), cache=c_full).logits
    mx.eval(ref_out)

    store = PrefixCacheStore(memory_max_bytes=64 * 1024 * 1024, max_entries=4)
    assert store.store(prompt_ids, c_full) is True
    matched_caches, matched_len, _ = store.lookup(prompt_ids + [99])
    assert matched_caches is not None
    assert matched_len == 20
    assert type(matched_caches[native_model.language_model.model.fa_idx]) is get_qsa_kv_cache_class()

    snap_file = tmp_path / "prefix.safetensors"
    store.export_snapshot(snap_file, model_id="q4-tiny", model_type="qwen4_moe")
    store2 = PrefixCacheStore(memory_max_bytes=64 * 1024 * 1024, max_entries=4)
    store2.import_snapshot(snap_file, qsa_cache_cls=get_qsa_kv_cache_class())
    restored_caches, restored_len, _ = store2.lookup(prompt_ids + [99])
    assert restored_caches is not None
    assert restored_len == 20
    assert type(restored_caches[native_model.language_model.model.fa_idx]) is get_qsa_kv_cache_class()
    next_tok = mx.array([[99]], dtype=mx.int32)
    l_ref = native_model.language_model(next_tok, cache=c_full).logits
    l_res = native_model.language_model(next_tok, cache=restored_caches).logits
    mx.eval(l_ref, l_res)
    assert np.allclose(
        np.array(l_ref.astype(mx.float32)),
        np.array(l_res.astype(mx.float32)),
        atol=1e-2,
        rtol=1e-2,
    )


@pytest.mark.unit
def test_native_qwen4_speculative_verify_and_rollback(tmp_path: Path, monkeypatch) -> None:
    mx = _require_metal()
    import numpy as np

    from heylook_llm.models.registry import load_model_and_processor
    from heylook_llm.providers.common import mlx_vlm_adapter

    ckpt = tmp_path / "qwen4_verify"
    _save_synthetic_checkpoint(ckpt, _tiny_qwen4_moe_config_dict(), quantize_mixed=False)
    monkeypatch.setattr(mlx_vlm_adapter, "load_processor_for_checkpoint", lambda *a, **kw: object())

    model, _ = load_model_and_processor(ckpt)
    lm = model.language_model

    prompt = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    block = [11, 22, 33, 44]

    # Sequential T=1 reference over the 4-token block.
    c_seq = lm.make_cache()
    lm(prompt, cache=c_seq)
    seq_logits = []
    for tok in block:
        seq_logits.append(lm(mx.array([[tok]], dtype=mx.int32), cache=c_seq).logits)
    seq_all = mx.concatenate(seq_logits, axis=1)
    mx.eval(seq_all)

    # Verify T=4 in one call and compare to sequential.
    c_ver = lm.make_cache()
    lm(prompt, cache=c_ver)
    hidden, _, tx = lm.speculative_verify_hidden(mx.array([block], dtype=mx.int32), c_ver)
    ver_logits = lm.speculative_logits_from_hidden(hidden)
    mx.eval(ver_logits)
    diff = float(np.max(np.abs(np.array(ver_logits.astype(mx.float32)) - np.array(seq_all.astype(mx.float32)))))
    assert diff < 0.1, f"T=4 verify vs sequential max_abs={diff}"

    # Rollback to accept=2 (retains anchor + 2 accepted = 3 tokens), then advance
    # with token 77 and compare against clean 8+3+1.
    lm.rollback_speculative_cache(c_ver, tx, 2, len(block))
    c_clean = lm.make_cache()
    lm(prompt, cache=c_clean)
    for tok in block[:3]:
        lm(mx.array([[tok]], dtype=mx.int32), cache=c_clean)

    l_rb = lm(mx.array([[77]], dtype=mx.int32), cache=c_ver).logits
    l_cl = lm(mx.array([[77]], dtype=mx.int32), cache=c_clean).logits
    mx.eval(l_rb, l_cl)
    rb_diff = float(np.max(np.abs(np.array(l_rb.astype(mx.float32)) - np.array(l_cl.astype(mx.float32)))))
    assert rb_diff < 0.05, f"post-rollback max_abs={rb_diff}"


@pytest.mark.unit
def test_native_qwen4_vision_dense_text_and_drafters(tmp_path: Path, monkeypatch) -> None:
    mx = _require_metal()
    import numpy as np
    from mlx.utils import tree_flatten

    from heylook_llm.models._primitives.dflash import DFlash2Config, DFlash2DraftModel
    from heylook_llm.models.registry import (
        load_drafter,
        load_model_and_processor,
        validate_drafter_compatibility,
    )
    from heylook_llm.providers.common import dflash_runtime, mlx_vlm_adapter

    monkeypatch.setattr(mlx_vlm_adapter, "load_processor_for_checkpoint", lambda *a, **kw: object())

    # 1. Multimodal VLM + bundled MTP split.
    ckpt_vlm = tmp_path / "qwen4_vlm_mtp"
    cfg_vlm = _tiny_qwen4_moe_config_dict()
    _save_synthetic_checkpoint(ckpt_vlm, cfg_vlm, include_bundled_mtp=True)
    assert has_bundled_native_mtp(ckpt_vlm, cfg_vlm) is True
    assert has_bundled_mlx_mtp(ckpt_vlm, cfg_vlm) is True

    vlm, _ = load_model_and_processor(ckpt_vlm)
    # 1 frame, 4x4 patches (merged 2x2 = 4 image tokens), each patch = 3 * 2 * 4 * 4 = 96.
    grid_thw = mx.array([[1, 4, 4]], dtype=mx.int32)
    pixels = mx.random.normal((16, 96)).astype(mx.bfloat16)
    ids = mx.array([[1, 502, 500, 500, 500, 500, 503, 5, 6]], dtype=mx.int32)
    feats = vlm.get_input_embeddings(ids, pixels, image_grid_thw=grid_thw)
    assert feats.inputs_embeds.shape == (1, 9, 64)
    assert feats.position_ids.shape == (3, 1, 9)

    c_vlm = vlm.make_cache()
    out_vlm = vlm.language_model(
        ids, inputs_embeds=feats.inputs_embeds, position_ids=feats.position_ids, rope_deltas=feats.rope_deltas, cache=c_vlm
    )
    mx.eval(out_vlm.logits)
    assert out_vlm.logits.shape == (1, 9, 512)

    # Bundled MTP drafter lifecycle.
    drafter, kind = load_drafter(ckpt_vlm)
    assert kind == "mtp"
    assert getattr(drafter, "_heylook_native_drafter", False) is True
    validate_drafter_compatibility(vlm, drafter, kind)
    d_cache = drafter.reset(vlm)
    c_mtp = vlm.make_cache()
    prompt = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    prefill = vlm.language_model(prompt, cache=c_mtp, return_hidden=True)
    bonus = int(mx.argmax(prefill.logits[:, -1], axis=-1).item())
    drafter.prefill_from_target_hidden(prompt, prefill.hidden_states[-1], bonus, lambda x: mx.argmax(x, axis=-1), greedy=True)
    proposed = drafter.draft_block(bonus, prefill.hidden_states[-1][:, -1:], d_cache, 3, lambda x: mx.argmax(x, axis=-1), greedy=True)
    mx.eval(proposed)
    assert proposed.shape == (1, 2)

    # 2. Dense text-only qwen4_text.
    ckpt_dense = tmp_path / "qwen4_dense_text"
    _save_synthetic_checkpoint(
        ckpt_dense,
        _tiny_qwen4_moe_config_dict(model_type="qwen4_text", include_vision=False, dense=True),
    )
    dense_model, _ = load_model_and_processor(ckpt_dense)
    out_d = dense_model(mx.array([[1, 2, 3]], dtype=mx.int32)).logits
    mx.eval(out_d)
    assert out_d.shape == (1, 3, 512)

    # 3. Causal sliding-window DFlash2 drafter.
    df_dir = tmp_path / "dflash2_causal"
    df_dir.mkdir()
    df_cfg_dict = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 512,
        "max_position_embeddings": 1024,
        "is_causal": True,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 504,
            "target_layer_ids": [0, 2],
            "num_target_layers": 4,
            "use_swa": True,
            "swa_window_size": 16,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 8,
        },
    }
    df_cfg = DFlash2Config.from_dict(df_cfg_dict)
    assert df_cfg.is_causal is True
    assert df_cfg.runtime_block_size == 4
    df_tmp = DFlash2DraftModel(df_cfg)
    mx.save_safetensors(str(df_dir / "model.safetensors"), dict(tree_flatten(df_tmp.parameters())))
    (df_dir / "config.json").write_text(json.dumps(df_cfg_dict, indent=2), encoding="utf-8")

    df_loaded, df_kind = load_drafter(df_dir)
    assert df_kind == "dflash"
    assert dflash_runtime.dflash_b1_supported(vlm, df_loaded) is True
    assert dflash_runtime.bind_dflash_target(vlm, df_loaded, df_kind) is True

    c_df_t = vlm.make_cache()
    captured, logits_h, logits, tx = vlm.language_model._heylook_verify_dflash(
        mx.array([[1, 2, 3]], dtype=mx.int32), c_df_t, [0, 2]
    )
    mx.eval(*captured, logits_h, logits)
    assert len(captured) == 2
    assert captured[0].shape == (1, 3, 64)
    vlm.language_model.rollback_speculative_cache(c_df_t, tx, 1, 3)

    # 4. mlx-lm sanitizer & FP8 dequantization.
    from heylook_llm.models._primitives.fp8 import (
        convert_qwen4_fp8_weights,
        dequantize_fp8_weight,
    )
    from heylook_llm.models.qwen4.model import _is_mlx_lm_layout

    assert _is_mlx_lm_layout({"model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": mx.zeros((32, 256))})
    fp8_w = mx.ones((32, 32), dtype=mx.uint8)
    fp8_s = mx.full((1, 1), 2.0, dtype=mx.float32)
    deq_single = dequantize_fp8_weight(fp8_w, fp8_s)
    assert deq_single.dtype == mx.bfloat16
    assert np.isfinite(np.array(deq_single.astype(mx.float32))).all()
    raw_fp8 = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        raw_fp8[f"model.layers.0.mlp.experts.0.{proj}.weight"] = fp8_w
        raw_fp8[f"model.layers.0.mlp.experts.0.{proj}.weight_scale_inv"] = fp8_s
    conv_fp8 = convert_qwen4_fp8_weights(raw_fp8)
    assert "model.layers.0.mlp.experts.gate_up_proj" in conv_fp8
    assert "model.layers.0.mlp.experts.down_proj" in conv_fp8
    assert all(not k.endswith("_scale_inv") for k in conv_fp8)


@pytest.mark.unit
def test_native_qwen4_moe_fused_binds_and_matches_unfused() -> None:
    mx = _require_metal()
    import mlx.nn as nn
    import numpy as np

    from heylook_llm.models.qwen4.config import Qwen4TextConfig
    from heylook_llm.models.qwen4.language import Qwen4SparseMoeBlock
    from heylook_llm.providers.common.qwen4_moe_kernels import (
        bind_qwen4_moe_fused,
        run_fused_qwen4_moe,
    )

    mx.random.seed(7)
    cfg = Qwen4TextConfig.from_dict(
        {
            "model_type": "qwen4_moe_text",
            "hidden_size": 512,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "vocab_size": 256,
            "eos_token_id": 0,
        }
    )
    block = Qwen4SparseMoeBlock(cfg)
    block.set_dtype(mx.bfloat16)
    nn.quantize(
        block,
        group_size=64,
        bits=4,
        mode="affine",
        class_predicate=lambda p, m: (
            {"group_size": 64, "bits": 8, "mode": "affine"}
            if hasattr(m, "to_quantized") and p.endswith("gate")
            else hasattr(m, "to_quantized")
        ),
    )
    mx.eval(block.parameters())
    block.eval()

    holder = type("H", (), {"layers": [type("L", (), {"mlp": block})()]})()
    x = mx.random.normal((1, 2, 512)).astype(mx.bfloat16)
    unfused = block(x)
    mx.eval(unfused)

    assert bind_qwen4_moe_fused(holder) is True
    assert block._heylook_moe_fused_bound is True
    fused = run_fused_qwen4_moe(block, x)
    assert fused is not None
    mx.eval(fused)
    diff = float(
        np.max(np.abs(np.array(fused.astype(mx.float32)) - np.array(unfused.astype(mx.float32))))
    )
    assert diff < 0.25, f"fused vs unfused MoE max_abs={diff}"


@pytest.mark.unit
def test_native_qwen4_unmasked_argmax_and_fused_greedy_bypass_legacy_kernel(
    tmp_path: Path, monkeypatch
) -> None:
    mx = _require_metal()
    from heylook_llm.models.qwen4 import language as q4_lang
    from heylook_llm.models.registry import load_model_and_processor
    from heylook_llm.providers.common import mlx_vlm_adapter

    ckpt = tmp_path / "qwen4_argmax_native"
    cfg = _tiny_qwen4_moe_config_dict(model_type="qwen4_text", include_vision=False, dense=True)
    cfg["hidden_size"] = 512
    cfg["intermediate_size"] = 1024
    cfg["num_attention_heads"] = 8
    cfg["num_key_value_heads"] = 2
    cfg["head_dim"] = 64
    cfg["linear_key_head_dim"] = 64
    cfg["linear_value_head_dim"] = 64
    cfg["linear_num_key_heads"] = 2
    cfg["linear_num_value_heads"] = 4
    cfg["tie_word_embeddings"] = False
    _save_synthetic_checkpoint(ckpt, cfg, quantize_mixed=True)
    monkeypatch.setattr(mlx_vlm_adapter, "load_processor_for_checkpoint", lambda *a, **kw: object())

    model, _ = load_model_and_processor(ckpt)
    lm = model.language_model

    def _boom(*_a, **_kw):
        raise AssertionError("target_verify_quantized_argmax must not run when unmasked")

    monkeypatch.setattr(q4_lang, "target_verify_quantized_argmax", _boom)

    h = mx.random.normal((1, 4, lm.args.hidden_size)).astype(mx.bfloat16)
    got_arg = lm.speculative_argmax_from_hidden(h)
    ref_arg = mx.argmax(lm.lm_head(h), axis=-1).astype(mx.int32)
    mx.eval(got_arg, ref_arg)
    assert got_arg.dtype == mx.int32
    assert mx.array_equal(got_arg, ref_arg).item()

    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    c1 = lm.make_cache()
    c2 = lm.make_cache()
    got_fg = lm.fused_greedy_decode(ids, cache=c1)
    out_ref = lm(ids, cache=c2, return_hidden=True, skip_logits=True)
    h_ref = lm._mtp_logits_hidden(out_ref.hidden_states[-1])
    ref_fg = mx.argmax(lm.lm_head(h_ref), axis=-1).astype(mx.int32)
    mx.eval(got_fg, ref_fg)
    assert got_fg.dtype == mx.int32
    assert mx.array_equal(got_fg, ref_fg).item()
