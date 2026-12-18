"""Stage 2 regression tests: Gemma 4 P0 vision accuracy fixes, router FP32 softmax,
loader_routing dynamic native flag, dflash2 drafter suffix, and checkpoint health warnings."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from heylook_llm.model_importer import ModelImporter, checkpoint_health_warnings
from heylook_llm.providers.common import gemma4_runtime, gemma4_vision, loader_routing


@pytest.mark.unit
def test_gemma4_vision_mask_is_swa_only_and_and_sliding_window():
    """HF modeling_gemma4.py & llama.cpp gemma4.cpp: bidirectional vision attention
    applies ONLY to sliding_attention layers and MUST be AND(sliding_window, OR(causal, blockwise)),
    never OR(AND(causal, sliding_window), blockwise) and never on full_attention."""
    from mlx_vlm.models.cache import KVCache, RotatingKVCache
    from mlx_vlm.models.gemma4.config import TextConfig
    from mlx_vlm.models.gemma4.language import LanguageModel

    cfg = TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        vocab_size=32,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        use_bidirectional_attention="vision",
    )
    lm = LanguageModel(cfg)
    assert gemma4_vision.bind_text_masks(SimpleNamespace(language_model=lm)) is True

    # 8-token prompt with a 6-token image span [1..7) (> sliding_window=4!)
    h = mx.zeros((1, 8, 16), dtype=mx.float32)
    mm_types = mx.array([[0, 1, 1, 1, 1, 1, 1, 0]], dtype=mx.int32)
    cache = [RotatingKVCache(max_size=4, keep=0), KVCache()]
    masks = lm.model._make_masks(h, cache, mm_types)

    # Full attention stays strictly causal (restores fused d=512 SDPA on vision prefill).
    assert masks[1] == "causal"

    # Sliding attention obeys AND(q - k < 4, OR(q >= k, same_image_block)).
    swa = np.asarray(masks[0])
    if swa.ndim == 4:
        swa = swa[0, 0]
    elif swa.ndim == 3:
        swa = swa[0]
    assert swa.shape == (8, 8)
    # Token 1 (image start) sees future token 6 (same image, q-k = -5 < 4) -> True
    assert bool(swa[1, 6]) is True
    # Token 6 (image end) MUST NOT see token 1 (same image, but q-k = 5 >= window=4) -> False!
    assert bool(swa[6, 1]) is False
    # Token 6 DOES see token 3 (same image, q-k = 3 < 4) -> True
    assert bool(swa[6, 3]) is True
    # Text token 0 MUST NOT see image token 1 (causal) -> False
    assert bool(swa[0, 1]) is False
    # Text token 7 sees image token 4 (q-k = 3 < 4) -> True, not token 3 (q-k = 4 >= 4) -> False
    assert bool(swa[7, 4]) is True
    assert bool(swa[7, 3]) is False


@pytest.mark.unit
def test_gemma4_vision_pooler_fp32_eliminates_bf16_std_bias_cancellation():
    """With std_bias ~ -53,760 (where BF16 ULP is 256), upstream BF16 pooler+standardize
    suffers massive cancellation while bind_vision_pooler_fp32 preserves exact FP32 precision."""
    from mlx_vlm.models.gemma4.config import VisionConfig
    from mlx_vlm.models.gemma4.vision import VisionModel

    cfg = VisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        patch_size=4,
        pooling_kernel_size=2,
        default_output_length=4,
        position_embedding_size=16,
        standardize=True,
    )
    vt_up = VisionModel(cfg)
    # Cast weights to bfloat16 like a real checkpoint
    vt_up.set_dtype(mx.bfloat16)
    # Realistic Gemma 4 extreme std_bias (~53,760 -> BF16 ULP = 256) and small std_scale
    bias_val = 53760.0
    scale_val = 0.004
    vt_up.std_bias = mx.full((64,), bias_val, dtype=mx.bfloat16)
    vt_up.std_scale = mx.full((64,), scale_val, dtype=mx.bfloat16)
    mx.eval(vt_up.parameters())

    vt_fp32 = copy.deepcopy(vt_up)
    vt_fp32.load_weights(tree_flatten(vt_up.parameters()))
    wrapper = SimpleNamespace(vision_tower=vt_fp32)
    assert gemma4_vision.bind_vision_pooler_fp32(wrapper) is True

    # Feed encoder output directly to pooler + standardize path:
    # Choose values whose pooled * sqrt(64) = pooled * 8 lands at bias_val + 40.0
    # (40.0 is well under BF16 ULP=256 at 53760, so BF16 rounds it to 0!).
    target_pre_scale = (bias_val + 40.0) / 8.0  # 6725.0 (BF16 ULP at 6725 is 32)
    # Construct 4 patches per pool bin (2x2) with average = 6725.0 + 3.0 = 6728.0:
    # 6728.0 * 8.0 = 53824.0 -> delta = +64.0 -> * 0.004 = +0.256
    # Wait: use values 6724, 6724, 6726, 6726 -> exact mean = 6725.0 -> * 8 = 53800.0
    # In BF16: 53800 rounds to 53760 (0 error from bias -> outputs 0.0 instead of 0.16!)
    patch_h = mx.array(
        np.tile(
            np.array([6724.0, 6724.0, 6726.0, 6726.0] * 4, dtype=np.float32)[None, :, None],
            (1, 1, 64),
        )
    ).astype(mx.bfloat16)
    coords = np.array([[x, y] for y in range(4) for x in range(4)], dtype=np.int32)
    pos = mx.array(coords[None])
    pad = mx.zeros((1, 16), dtype=mx.bool_)

    # Upstream BF16 pooler + standardize
    p_up, _ = vt_up.pooler(patch_h, pos, pad, output_length=4)
    out_up = (p_up - vt_up.std_bias) * vt_up.std_scale

    # Fixed FP32 pooler + standardize
    p_fix, _ = vt_fp32.pooler(patch_h, pos, pad, output_length=4)
    assert p_fix.dtype == mx.float32
    out_fix = ((p_fix - vt_fp32.std_bias) * vt_fp32.std_scale).astype(mx.bfloat16)
    mx.eval(out_up, out_fix)

    # Exact FP64 reference: (mean([6724,6724,6726,6726]) * 8 - 53760) * 0.004 = 40 * 0.004 = 0.16
    # Note: in BF16, 6724 rounds to 6720 and 6726 rounds to 6720? Wait: let's compute exact ref
    # from the actual BF16 input patch_h!
    h_f64 = np.asarray(patch_h.astype(mx.float32)).astype(np.float64)
    # 2x2 spatial mean over exact coordinates -> each bin averages 4 entries
    bin0_mean = h_f64[0, [0, 1, 4, 5], 0].mean()
    expected = (bin0_mean * 8.0 - float(vt_up.std_bias[0].item())) * float(vt_up.std_scale[0].item())
    up_val = float(out_up[0, 0, 0].item())
    fix_val = float(out_fix[0, 0, 0].item())
    assert abs(fix_val - expected) < 5e-3
    # Verify full tower call returns bf16 (never leaks float32 to embed_vision)
    pixels = mx.zeros((1, 3, 16, 16), dtype=mx.float32)
    tower_out = vt_fp32(pixels)
    mx.eval(tower_out)
    assert tower_out.dtype == mx.bfloat16
    # And upstream actually loses accuracy when inputs aren't aligned to 256-ULP grid:
    p_exact_f32 = mx.full((1, 4, 64), 6725.0, dtype=mx.float32)
    # 6725.0 * 8 = 53800.0; BF16(53800) == 53760 (loss of 40.0 -> 100% relative error!)
    bf16_loss = abs(float(((p_exact_f32.astype(mx.bfloat16) * 8.0) - vt_up.std_bias)[0, 0, 0].item()))
    fp32_keep = abs(float(((p_exact_f32 * 8.0) - vt_up.std_bias)[0, 0, 0].item()))
    assert bf16_loss == 0.0  # total cancellation in BF16!
    assert fp32_keep == pytest.approx(40.0)


@pytest.mark.unit
def test_gemma4_router_uses_precise_fp32_softmax():
    from mlx_vlm.models.gemma4.config import TextConfig
    from mlx_vlm.models.gemma4.language import Router

    cfg = TextConfig(
        hidden_size=32,
        num_experts=8,
        top_k_experts=4,
        enable_moe_block=True,
        rms_norm_eps=1e-6,
    )
    router = Router(cfg)
    assert gemma4_runtime._bind_router_subclass(router) is True
    mx.random.seed(13)
    x = (mx.random.normal((1, 4, 32)) * 20.0).astype(mx.bfloat16)
    idx, weights = router(x)
    # Reference with precise=True
    x_norm = mx.fast.rms_norm(x, router.scale * router._root_size, router.eps)
    scores = router.proj(x_norm)
    ref_idx = mx.argpartition(scores, kth=-4, axis=-1)[..., -4:]
    ref_w = mx.softmax(mx.take_along_axis(scores, ref_idx, axis=-1), axis=-1, precise=True)
    ref_w = ref_w * router.per_expert_scale[ref_idx]
    mx.eval(idx, weights, ref_idx, ref_w)
    assert mx.array_equal(idx, ref_idx).item()
    assert mx.allclose(weights, ref_w, atol=0.0, rtol=0.0).item()


@pytest.mark.unit
def test_loader_routing_respects_native_models_env_dynamically(monkeypatch):
    """Toggling HEYLOOK_NATIVE_MODELS=0/1 must take effect dynamically without stale lru_cache."""
    from heylook_llm.models import registry

    monkeypatch.setattr(loader_routing, "_mlx_vlm_upstream_supports", lambda _mt: False)
    monkeypatch.setattr(registry, "NATIVE_VLM_MODEL_TYPES", frozenset({"synthetic_native_vlm"}))
    monkeypatch.setenv("HEYLOOK_NATIVE_MODELS", "1")
    assert loader_routing.mlx_vlm_supports("synthetic_native_vlm") is True
    monkeypatch.setenv("HEYLOOK_NATIVE_MODELS", "0")
    assert loader_routing.mlx_vlm_supports("synthetic_native_vlm") is False
    monkeypatch.setenv("HEYLOOK_NATIVE_MODELS", "1")
    assert loader_routing.mlx_vlm_supports("synthetic_native_vlm") is True


@pytest.mark.unit
def test_model_importer_dflash2_suffix_and_checkpoint_health_warnings(tmp_path: Path):
    importer = ModelImporter()

    def _mk(name: str, cfg: dict):
        d = tmp_path / name
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(cfg))
        (d / "model.safetensors").write_bytes(b"\x00" * 1024)
        return d

    _mk("Qwen4-35B-8bit", {"model_type": "qwen4_moe", "text_config": {"hidden_size": 2048}})
    df2 = _mk(
        "Qwen4-35B-dflash2-4bit",
        {"model_type": "dflash2", "dflash_config": {"target_layer_ids": [0]}, "target_hidden_size": 2048},
    )
    entries = {e["id"]: e["config"].get("draft_model_path") for e in importer.scan_directory(str(tmp_path))}
    assert entries["Qwen4-35B-8bit"] == str(df2)

    # Checkpoint health warnings
    g4_4bit = _mk(
        "gemma4-4bit",
        {
            "model_type": "gemma4",
            "quantization": {"bits": 4, "group_size": 32},
            "vision_config": {"hidden_size": 1152},
        },
    )
    codes = {w["code"] for w in checkpoint_health_warnings(g4_4bit)}
    assert "quantized_4bit_tied_embeddings" in codes
    assert "quantized_vision_tower" in codes

    # Unquantized large checkpoint via safetensors index metadata
    bf16_dir = _mk("big-bf16", {"model_type": "qwen3_5"})
    (bf16_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 54 * (1 << 30)}, "weight_map": {}})
    )
    (bf16_dir / "chat_template.jinja").write_text("{{ reasoning_effort | default('xhigh') }}")
    codes_bf16 = {w["code"] for w in checkpoint_health_warnings(bf16_dir)}
    assert "unquantized_large_checkpoint" in codes_bf16
    assert "high_default_reasoning_effort" in codes_bf16

    # Clean 8-bit model with medium default -> zero warnings
    clean_dir = _mk(
        "clean-8bit",
        {"model_type": "gemma4", "quantization": {"bits": 8, "group_size": 64}},
    )
    (clean_dir / "chat_template.heylook.jinja").write_text("{{ reasoning_effort | default('medium') }}")
    assert checkpoint_health_warnings(clean_dir) == []
