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
from heylook_llm.providers.common import loader_routing


@pytest.mark.unit
def test_gemma4_vision_mask_is_swa_only_and_and_sliding_window():
    """HF modeling_gemma4.py & llama.cpp gemma4.cpp: bidirectional vision attention
    applies ONLY to sliding_attention layers and MUST be AND(sliding_window, OR(causal, blockwise)),
    never OR(AND(causal, sliding_window), blockwise) and never on full_attention."""
    from heylook_llm.models._primitives.caches import KVCache, RotatingKVCache
    from heylook_llm.models.gemma4.config import Gemma4TextConfig as TextConfig
    from heylook_llm.models.gemma4.language import Gemma4LanguageModel as LanguageModel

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
    from heylook_llm.models.gemma4.config import Gemma4VisionConfig as VisionConfig
    from heylook_llm.models.gemma4.vision import Gemma4VisionModel as VisionModel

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
    vt_fp32 = VisionModel(cfg)
    vt_fp32.set_dtype(mx.bfloat16)
    bias_val = 53760.0
    scale_val = 0.004
    vt_fp32.std_bias = mx.full((64,), bias_val, dtype=mx.bfloat16)
    vt_fp32.std_scale = mx.full((64,), scale_val, dtype=mx.bfloat16)
    mx.eval(vt_fp32.parameters())

    patch_h = mx.array(
        np.tile(
            np.array([6724.0, 6724.0, 6726.0, 6726.0] * 4, dtype=np.float32)[None, :, None],
            (1, 1, 64),
        )
    ).astype(mx.bfloat16)
    coords = np.array([[x, y] for y in range(4) for x in range(4)], dtype=np.int32)
    pos = mx.array(coords[None])
    pad = mx.zeros((1, 16), dtype=mx.bool_)

    p_fix, _ = vt_fp32.pooler(patch_h, pos, pad, output_length=4)
    assert p_fix.dtype == mx.float32
    out_fix = ((p_fix - vt_fp32.std_bias) * vt_fp32.std_scale).astype(mx.bfloat16)
    mx.eval(out_fix)

    h_f64 = np.asarray(patch_h.astype(mx.float32)).astype(np.float64)
    bin0_mean = h_f64[0, [0, 1, 4, 5], 0].mean()
    expected = (bin0_mean * 8.0 - float(vt_fp32.std_bias[0].item())) * float(vt_fp32.std_scale[0].item())
    fix_val = float(out_fix[0, 0, 0].item())
    assert abs(fix_val - expected) < 5e-3
    pixels = mx.zeros((1, 3, 16, 16), dtype=mx.float32)
    tower_out = vt_fp32(pixels)
    mx.eval(tower_out)
    assert tower_out.dtype == mx.bfloat16
    p_exact_f32 = mx.full((1, 4, 64), 6725.0, dtype=mx.float32)
    bf16_loss = abs(float(((p_exact_f32.astype(mx.bfloat16) * 8.0) - vt_fp32.std_bias)[0, 0, 0].item()))
    fp32_keep = abs(float(((p_exact_f32 * 8.0) - vt_fp32.std_bias)[0, 0, 0].item()))
    assert bf16_loss == 0.0
    assert fp32_keep == pytest.approx(40.0)


@pytest.mark.unit
def test_gemma4_router_uses_precise_fp32_softmax():
    from heylook_llm.models.gemma4.config import Gemma4TextConfig as TextConfig
    from heylook_llm.models.gemma4.language import Gemma4Router as Router

    cfg = TextConfig(
        hidden_size=32,
        num_experts=8,
        top_k_experts=4,
        enable_moe_block=True,
        rms_norm_eps=1e-6,
    )
    router = Router(cfg)
    mx.random.seed(13)
    x = (mx.random.normal((1, 4, 32)) * 20.0).astype(mx.bfloat16)
    idx, weights = router(x)
    x_norm = mx.fast.rms_norm(x, router.scale * router._root_size, router.eps)
    scores = router.proj(x_norm)
    ref_idx = mx.argpartition(scores, kth=-4, axis=-1)[..., -4:]
    ref_w = mx.softmax(mx.take_along_axis(scores, ref_idx, axis=-1), axis=-1, precise=True)
    ref_w = ref_w * router.per_expert_scale[ref_idx]
    mx.eval(idx, weights, ref_idx, ref_w)
    assert mx.array_equal(idx, ref_idx).item()
    assert mx.allclose(weights, ref_w, atol=0.0, rtol=0.0).item()


@pytest.mark.unit
def test_loader_routing_supports_native_vlm_types(monkeypatch):
    """native_vlm_supports reflects NATIVE_VLM_MODEL_TYPES dynamically."""
    from heylook_llm.models import registry

    monkeypatch.setattr(registry, "NATIVE_VLM_MODEL_TYPES", frozenset({"synthetic_native_vlm"}))
    monkeypatch.setattr(registry, "_CANONICAL_NATIVE_MODEL_TYPES", frozenset({"synthetic_native_vlm"}))
    assert loader_routing.native_vlm_supports("synthetic_native_vlm") is True
    assert loader_routing.native_vlm_supports("nonexistent_vlm_type") is False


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


def test_health_warnings_unquantized_vision_tower_in_4bit_vlm(tmp_path):
    from heylook_llm.model_importer import checkpoint_health_warnings

    def _mk_vlm(name: str, weight_keys: list[str]):
        d = tmp_path / name
        d.mkdir(parents=True)
        (d / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "gemma4",
                    "quantization": {"bits": 4, "group_size": 32},
                    "vision_config": {"hidden_size": 1152},
                }
            )
        )
        (d / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 1024},
                    "weight_map": {k: "model-00001-of-00001.safetensors" for k in weight_keys},
                }
            )
        )
        return d

    bf16_vis = _mk_vlm(
        "gemma4-4bit-bf16-vis",
        [
            "language_model.model.embed_tokens.weight",
            "vision_tower.encoder.layers.0.q_proj.weight",
        ],
    )
    codes_bf16 = {w["code"] for w in checkpoint_health_warnings(bf16_vis)}
    assert "quantized_4bit_tied_embeddings" in codes_bf16
    assert "quantized_vision_tower" not in codes_bf16

    q_vis = _mk_vlm(
        "gemma4-4bit-q-vis",
        [
            "language_model.model.embed_tokens.weight",
            "vision_tower.encoder.layers.0.q_proj.weight",
            "vision_tower.encoder.layers.0.q_proj.scales",
        ],
    )
    codes_q = {w["code"] for w in checkpoint_health_warnings(q_vis)}
    assert "quantized_4bit_tied_embeddings" in codes_q
    assert "quantized_vision_tower" in codes_q


def test_model_importer_skips_retired_diffusion_checkpoint(tmp_path):
    from heylook_llm.model_importer import ModelImporter

    importer = ModelImporter()
    diff_dir = tmp_path / "google_diffusiongemma-26B-A4B-it-mlx"
    diff_dir.mkdir(parents=True)
    (diff_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "diffusion_gemma",
                "architectures": ["DiffusionGemmaForBlockDiffusion"],
            }
        )
    )
    (diff_dir / "model.safetensors").write_bytes(b"\x00" * 1024)

    ok_dir = tmp_path / "gemma-4-test"
    ok_dir.mkdir(parents=True)
    (ok_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    (ok_dir / "model.safetensors").write_bytes(b"\x00" * 1024)

    found = [e["id"] for e in importer.scan_directory(str(tmp_path))]
    assert "google_diffusiongemma-26B-A4B-it-mlx" not in found
    assert "gemma-4-test" in found


def test_gemma4_embedding_warning_skips_embeddings_packed_from_the_qat_grid(tmp_path):
    """A QAT-packed embedding is the checkpoint's own values, so only a rounded one warns.

    The QAT fixture is packed by the converter's own ``q4_0_grid``, so a change to
    how ``--mode qat`` stores the grid fails here instead of reviving the warning.
    """
    import importlib.util
    import sys

    conv = sys.modules.get("convert_mlx")
    if conv is None:
        spec = importlib.util.spec_from_file_location(
            "convert_mlx", Path(__file__).resolve().parents[2] / "scripts" / "convert_mlx.py"
        )
        conv = importlib.util.module_from_spec(spec)
        sys.modules["convert_mlx"] = conv
        spec.loader.exec_module(conv)

    rows, cols, gs = 256, 128, 32
    codes = mx.random.randint(-8, 8, (rows, cols // gs, gs), key=mx.random.key(0))
    step = mx.random.uniform(0.01, 0.05, (rows, cols // gs, 1), key=mx.random.key(1)).astype(mx.bfloat16)
    qat = conv.q4_0_grid((codes * step).reshape(rows, cols).astype(mx.bfloat16))
    assert qat is not None
    rtn = mx.quantize(
        (mx.random.normal((rows, cols), key=mx.random.key(2)) * 0.03).astype(mx.bfloat16),
        group_size=gs,
        bits=4,
    )
    # Rounding puts some groups on -8 x scale too, so the check must demand every group.
    rtn_s, rtn_b = (np.array(t.astype(mx.float32)) for t in rtn[1:])
    assert 0 < np.mean(rtn_b == -8.0 * rtn_s) < 1

    key = "language_model.model.embed_tokens"
    for kind, (w_q, scales, biases) in (("qat", qat), ("rtn", rtn)):
        for layout in ("index", "single"):
            d = tmp_path / f"{kind}-{layout}"
            d.mkdir()
            (d / "config.json").write_text(
                json.dumps({"model_type": "gemma4", "quantization": {"bits": 4, "group_size": gs}})
            )
            shard = "model-00001-of-00001.safetensors" if layout == "index" else "model.safetensors"
            tensors = {f"{key}.weight": w_q, f"{key}.scales": scales, f"{key}.biases": biases}
            mx.save_safetensors(str(d / shard), tensors)
            if layout == "index":
                (d / "model.safetensors.index.json").write_text(
                    json.dumps({"metadata": {}, "weight_map": {k: shard for k in tensors}})
                )
            codes_out = {w["code"] for w in checkpoint_health_warnings(d)}
            assert ("quantized_4bit_tied_embeddings" in codes_out) == (kind == "rtn"), (kind, layout)


def test_importer_skips_unsupported_mlx_model_types(tmp_path, monkeypatch):
    """Unsupported MLX checkpoints (e.g. inkling2_loop without mlx-lm) are skipped at scan time."""
    from heylook_llm.models import registry as reg

    monkeypatch.setattr(reg, "_mlx_lm_available", lambda: False)
    importer = ModelImporter()

    def _mk(name: str, cfg: dict):
        d = tmp_path / name
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(cfg))
        (d / "model.safetensors").write_bytes(b"\x00" * 1024)
        return d

    _mk("Inkling-2-Mini", {"model_type": "inkling2_loop"})
    _mk("gemma-4-ok", {"model_type": "gemma4"})
    _mk("qwen3_5-ok", {"model_type": "qwen3_5"})
    _mk("emb-gemma2-ok", {"model_type": "embedding_gemma2"})

    found = sorted(e["id"] for e in importer.scan_directory(str(tmp_path)))
    assert found == ["emb-gemma2-ok", "gemma-4-ok", "qwen3_5-ok"]
