"""Unit tests for load-time MLX floating-point weight-delta sidecars."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


class _FakeLinear:
    def __init__(self, weight, *, scales=None, biases=None):
        self.weight = weight
        self.scales = scales
        self.biases = biases


class _FakeController:
    def __init__(self, gain_weight):
        self.gain_weight = gain_weight


def _make_fake_model(mx, model_type: str = "inkling2_loop"):
    w0 = mx.ones((4, 3), dtype=mx.bfloat16)
    g0 = mx.zeros((4, 4), dtype=mx.bfloat16)
    q0 = mx.zeros((4, 2), dtype=mx.uint32)
    qs = mx.ones((4, 1), dtype=mx.bfloat16)
    layer0 = SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=_FakeLinear(w0)),
        controllers={"attn": _FakeController(g0)},
        mlp=_FakeLinear(q0, scales=qs),
    )
    lm = SimpleNamespace(
        config=SimpleNamespace(model_type=model_type),
        model=SimpleNamespace(layers=[layer0]),
    )
    return SimpleNamespace(config=SimpleNamespace(model_type=model_type), language_model=lm)


def test_apply_weight_patch_low_rank_and_dense_roundtrip(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.weight_patch import (
        WEIGHT_PATCH_FORMAT,
        apply_weight_patch,
    )

    model = _make_fake_model(mx)
    A = mx.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0], [-1.0, 0.5]], dtype=mx.float32)
    B = mx.array([[1.0, 2.0, 3.0], [0.5, -0.5, 1.0]], dtype=mx.float32)
    dense = mx.full((4, 4), 0.25, dtype=mx.float32)

    patch_path = tmp_path / "delta.safetensors"
    mx.save_safetensors(
        str(patch_path),
        {
            "language_model.model.layers.0.self_attn.o_proj.weight.__delta_a": A,
            "language_model.model.layers.0.self_attn.o_proj.weight.__delta_b": B,
            "language_model.model.layers.0.controllers.attn.gain_weight.__delta": dense,
        },
        metadata={
            "format": WEIGHT_PATCH_FORMAT,
            "base_model_type": "inkling2_loop",
            "description": "test delta",
        },
    )

    report = apply_weight_patch(model, patch_path, scale=0.5)
    assert report.filename == "delta.safetensors"
    assert report.applied_tensors == 2
    assert report.low_rank_tensors == 1
    assert report.dense_tensors == 1
    assert report.scale == 0.5
    assert report.base_model_type == "inkling2_loop"

    w_new = model.language_model.model.layers[0].self_attn.o_proj.weight
    g_new = model.language_model.model.layers[0].controllers["attn"].gain_weight
    assert w_new.dtype == mx.bfloat16
    assert g_new.dtype == mx.bfloat16

    expected_w = (mx.ones((4, 3), dtype=mx.float32) + 0.5 * (A @ B)).astype(mx.bfloat16)
    expected_g = (0.5 * dense).astype(mx.bfloat16)
    assert float(mx.max(mx.abs(w_new.astype(mx.float32) - expected_w.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(g_new.astype(mx.float32) - expected_g.astype(mx.float32))).item()) == 0.0


def test_apply_weight_patch_scale_zero_validates_without_mutating(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.weight_patch import WEIGHT_PATCH_FORMAT, apply_weight_patch

    model = _make_fake_model(mx)
    orig = model.language_model.model.layers[0].self_attn.o_proj.weight
    patch_path = tmp_path / "zero.safetensors"
    mx.save_safetensors(
        str(patch_path),
        {"language_model.model.layers.0.self_attn.o_proj.weight.__delta": mx.ones((4, 3), dtype=mx.float32)},
        metadata={"format": WEIGHT_PATCH_FORMAT, "base_model_type": "inkling2_loop"},
    )
    report = apply_weight_patch(model, patch_path, scale=0.0)
    assert report.applied_tensors == 0
    assert model.language_model.model.layers[0].self_attn.o_proj.weight is orig


def test_apply_weight_patch_refuses_bad_format_model_type_or_quantized(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.weight_patch import WEIGHT_PATCH_FORMAT, apply_weight_patch

    model = _make_fake_model(mx, model_type="inkling2_loop")

    # Wrong format
    bad_fmt = tmp_path / "bad_fmt.safetensors"
    mx.save_safetensors(
        str(bad_fmt),
        {"language_model.model.layers.0.self_attn.o_proj.weight.__delta": mx.zeros((4, 3), dtype=mx.float32)},
        metadata={"format": "wrong_v0"},
    )
    with pytest.raises(ValueError, match="unsupported format"):
        apply_weight_patch(model, bad_fmt)

    # Wrong base_model_type
    bad_mt = tmp_path / "bad_mt.safetensors"
    mx.save_safetensors(
        str(bad_mt),
        {"language_model.model.layers.0.self_attn.o_proj.weight.__delta": mx.zeros((4, 3), dtype=mx.float32)},
        metadata={"format": WEIGHT_PATCH_FORMAT, "base_model_type": "qwen3"},
    )
    with pytest.raises(ValueError, match="base_model_type"):
        apply_weight_patch(model, bad_mt)

    # Quantized parameter refusal
    quant_patch = tmp_path / "quant.safetensors"
    mx.save_safetensors(
        str(quant_patch),
        {"language_model.model.layers.0.mlp.weight.__delta": mx.zeros((4, 2), dtype=mx.float32)},
        metadata={"format": WEIGHT_PATCH_FORMAT, "base_model_type": "inkling2_loop"},
    )
    with pytest.raises(ValueError, match="quantized"):
        apply_weight_patch(model, quant_patch)


def test_weight_patch_handle_live_rescale_and_stock_restore(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from heylook_llm.providers.common.weight_patch import (
        WEIGHT_PATCH_FORMAT,
        prepare_weight_patch,
    )

    model = _make_fake_model(mx)
    orig_w = mx.array(model.language_model.model.layers[0].self_attn.o_proj.weight)
    A = mx.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0], [-1.0, 0.5]], dtype=mx.float32)
    B = mx.array([[1.0, 2.0, 3.0], [0.5, -0.5, 1.0]], dtype=mx.float32)

    patch_path = tmp_path / "live.safetensors"
    mx.save_safetensors(
        str(patch_path),
        {
            "language_model.model.layers.0.self_attn.o_proj.weight.__delta_a": A,
            "language_model.model.layers.0.self_attn.o_proj.weight.__delta_b": B,
        },
        metadata={"format": WEIGHT_PATCH_FORMAT, "base_model_type": "inkling2_loop"},
    )

    handle = prepare_weight_patch(model, patch_path, scale=1.0)
    assert handle.scale == 1.0 and handle.report.applied_tensors == 1

    # Dial down to 0.5 relative to original base weights (never compounding!)
    rep_half = handle.set_scale(0.5)
    assert rep_half.scale == 0.5
    expected_half = (orig_w.astype(mx.float32) + 0.5 * (A @ B)).astype(mx.bfloat16)
    actual_half = model.language_model.model.layers[0].self_attn.o_proj.weight
    assert float(mx.max(mx.abs(actual_half.astype(mx.float32) - expected_half.astype(mx.float32))).item()) == 0.0

    # Dial to 0.0 -> restores exact stock weights
    rep_zero = handle.set_scale(0.0)
    assert rep_zero.scale == 0.0 and rep_zero.applied_tensors == 0
    actual_zero = model.language_model.model.layers[0].self_attn.o_proj.weight
    assert float(mx.max(mx.abs(actual_zero.astype(mx.float32) - orig_w.astype(mx.float32))).item()) == 0.0


def test_weight_patch_config_fields_effect_classes():
    from heylook_llm.config import (
        EFFECT_APPLIES_LIVE,
        EFFECT_REQUIRES_RELOAD,
        MLXModelConfig,
        field_effect,
    )
    from heylook_llm.model_service import reload_required_for

    assert field_effect(MLXModelConfig.model_fields["weight_patch_path"]) == EFFECT_REQUIRES_RELOAD
    assert field_effect(MLXModelConfig.model_fields["weight_patch_scale"]) == EFFECT_APPLIES_LIVE
    assert "weight_patch_path" in reload_required_for("mlx")
    assert "weight_patch_scale" not in reload_required_for("mlx")
