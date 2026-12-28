"""Unit tests for native pure-MLX converter (scripts/convert_mlx.py)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
nn = pytest.importorskip("mlx.nn", exc_type=ImportError)

from heylook_llm.models.gemma4 import (
    Gemma4AssistantConfig,
    Gemma4AssistantDraftModel,
    Gemma4ModelConfig,
    Gemma4ModelWrapper,
)
from heylook_llm.models.registry import load_drafter

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "convert_mlx.py"
_SPEC = importlib.util.spec_from_file_location("convert_mlx", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_CONV = importlib.util.module_from_spec(_SPEC)
sys.modules["convert_mlx"] = _CONV
_SPEC.loader.exec_module(_CONV)


def _make_q4_0_tensor(
    shape: tuple[int, ...],
    *,
    low: int = -8,
    high: int = 7,
    seed: int = 0,
    zero_first_group: bool = False,
) -> mx.array:
    rng = np.random.default_rng(seed)
    codes = rng.integers(low, high + 1, size=shape).astype(np.float32)
    scales = rng.uniform(0.002, 0.05, size=(*shape[:-1], shape[-1] // 32, 1)).astype(
        np.float32
    )
    if zero_first_group:
        codes_g = codes.reshape(*shape[:-1], -1, 32)
        codes_g[..., 0, :] = 0.0
        scales[..., 0, :] = 0.0
        w = (codes_g * scales).reshape(shape)
    else:
        w = (codes.reshape(*shape[:-1], -1, 32) * scales).reshape(shape)
    return mx.array(w).astype(mx.bfloat16)


def _pack_ct_int4_tensor(
    shape: tuple[int, int], *, seed: int = 7
) -> tuple[mx.array, mx.array, mx.array, np.ndarray]:
    """Create compressed-tensors symmetric int4 g32 (weight_packed, weight_scale, weight_shape, ref_f32)."""
    rng = np.random.default_rng(seed)
    n_rows, k_cols = shape
    codes = rng.integers(-8, 8, size=(n_rows, k_cols), dtype=np.int32)
    scales = rng.uniform(0.004, 0.04, size=(n_rows, k_cols // 32)).astype(np.float32)
    scales_bf16 = np.asarray(mx.array(scales).astype(mx.bfloat16).astype(mx.float32))
    q = (codes + 8).astype(np.uint32).reshape(n_rows, k_cols // 8, 8)
    shifts = (np.arange(8, dtype=np.uint32) * 4).reshape(1, 1, 8)
    packed_u32 = np.sum(q << shifts, axis=-1, dtype=np.uint32)
    packed_i32 = packed_u32.view(np.int32)
    ref = (
        codes.astype(np.float32).reshape(n_rows, k_cols // 32, 32)
        * scales_bf16[:, :, None]
    ).reshape(n_rows, k_cols)
    return (
        mx.array(packed_i32),
        mx.array(scales).astype(mx.bfloat16),
        mx.array([n_rows, k_cols], dtype=mx.int64),
        ref,
    )


def _tiny_gemma4_vlm_config(*, quant_type: str | None = None) -> dict:
    cfg: dict = {
        "model_type": "gemma4",
        "image_token_index": 258880,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "head_dim": 64,
            "global_head_dim": 64,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "vocab_size": 512,
            "vocab_size_per_layer_input": 0,
            "sliding_window": 64,
            "sliding_window_pattern": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "attention_k_eq_v": True,
            "tie_word_embeddings": True,
            "enable_moe_block": False,
            "use_double_wide_mlp": False,
            "rms_norm_eps": 1e-6,
            "dtype": "bfloat16",
        },
        "vision_config": {
            "model_type": "gemma4_vision",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "patch_size": 16,
            "pooling_kernel_size": 2,
            "position_embedding_size": 64,
            "default_output_length": 16,
            "rms_norm_eps": 1e-6,
            "standardize": False,
            "use_clipped_linears": False,
            "dtype": "bfloat16",
        },
    }
    if quant_type is not None:
        cfg["quantization_config"] = {"quant_type": quant_type}
    return cfg


def _tiny_gemma4_assistant_config(*, use_ordered_embeddings: bool = False) -> dict:
    return {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 128,
        "use_ordered_embeddings": use_ordered_embeddings,
        "num_centroids": 8,
        "centroid_intermediate_top_k": 2,
        "tie_word_embeddings": True,
        "block_size": 4,
        "dtype": "bfloat16",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_global_key_value_heads": 1,
            "head_dim": 32,
            "global_head_dim": 32,
            "num_kv_shared_layers": 2,
            "hidden_size_per_layer_input": 0,
            "vocab_size": 256,
            "vocab_size_per_layer_input": 0,
            "sliding_window": 64,
            "layer_types": ["sliding_attention", "full_attention"],
            "attention_k_eq_v": True,
            "tie_word_embeddings": True,
            "enable_moe_block": False,
            "use_double_wide_mlp": False,
            "rms_norm_eps": 1e-6,
            "dtype": "bfloat16",
        },
    }


def _write_synthetic_gemma4_vlm(
    src_dir: Path,
    cfg: dict,
    *,
    qat_decoder: bool = True,
    qat_embed: bool = True,
    corrupt_decoder_key: str | None = None,
) -> None:
    src_dir.mkdir(parents=True, exist_ok=True)
    model = Gemma4ModelWrapper(Gemma4ModelConfig.from_dict(cfg))
    flat = dict(nn.utils.tree_flatten(model.parameters()))
    mx.eval(list(flat.values()))

    hf_weights: dict[str, mx.array] = {}
    for idx, (k, v) in enumerate(sorted(flat.items())):
        tensor = v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
        if k.endswith(".weight") and tensor.ndim >= 2:
            mod_path = k[: -len(".weight")]
            if mod_path == corrupt_decoder_key:
                tensor = mx.random.normal(tensor.shape).astype(mx.bfloat16)
            elif qat_decoder and _CONV.is_expected_qat_decoder_proj(mod_path):
                tensor = _make_q4_0_tensor(
                    tuple(tensor.shape),
                    low=-6 if idx % 2 else -8,
                    high=6 if idx % 2 else 7,
                    seed=idx + 1,
                    zero_first_group=(idx == 0),
                )
            elif mod_path.endswith("embed_tokens"):
                if qat_embed:
                    tensor = _make_q4_0_tensor(
                        tuple(tensor.shape), seed=99, zero_first_group=True
                    )
                else:
                    tensor = mx.random.normal(tensor.shape).astype(mx.bfloat16)

        # Write raw HF naming (model.language_model.*, model.vision_tower.*, model.embed_vision.*)
        if k.startswith("language_model.model."):
            hf_key = "model.language_model." + k[len("language_model.model.") :]
        else:
            hf_key = "model." + k
        hf_weights[hf_key] = tensor

    mx.eval(list(hf_weights.values()))
    mx.save_safetensors(str(src_dir / "model.safetensors"), hf_weights)
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (src_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (src_dir / "processor_config.json").write_text('{"verbatim": true}\n', encoding="utf-8")
    (src_dir / "generation_config.json").write_text('{"temperature": 1.0}\n', encoding="utf-8")
    # Debris that must never be copied into destination.
    cache_dir = src_dir / ".cache" / "huggingface" / "download"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "stale.incomplete").write_text("junk", encoding="utf-8")
    (src_dir / "leftover.part").write_text("junk", encoding="utf-8")


def _write_synthetic_gemma4_assistant(
    src_dir: Path,
    cfg: dict,
    *,
    qat_grid: bool = True,
) -> None:
    src_dir.mkdir(parents=True, exist_ok=True)
    model = Gemma4AssistantDraftModel(Gemma4AssistantConfig.from_dict(cfg))
    flat = dict(nn.utils.tree_flatten(model.parameters()))
    mx.eval(list(flat.values()))
    weights: dict[str, mx.array] = {}
    for idx, (k, v) in enumerate(sorted(flat.items())):
        tensor = v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
        if k.endswith(".weight") and tensor.ndim >= 2:
            mod_path = k[: -len(".weight")]
            if qat_grid and not mod_path.startswith("masked_embedding"):
                tensor = _make_q4_0_tensor(
                    tuple(tensor.shape), seed=idx + 10, zero_first_group=(idx == 0)
                )
        weights[k] = tensor
    mx.eval(list(weights.values()))
    mx.save_safetensors(str(src_dir / "model.safetensors"), weights)
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (src_dir / "generation_config.json").write_text(
        '{"num_assistant_tokens": 5}\n', encoding="utf-8"
    )


@pytest.mark.unit
def test_q4_0_grid_roundtrip_2d_3d_zero_groups_and_chunking():
    for shape, low, high in (
        ((64, 256), -8, 7),
        ((32, 128), -6, 6),  # k < 8 groups
        ((4, 16, 128), -5, 5),  # 3D MoE experts
    ):
        w = _make_q4_0_tensor(shape, low=low, high=high, seed=42, zero_first_group=True)
        packed = _CONV.q4_0_grid(w, scale_dtype=mx.bfloat16, groups_per_chunk=7)
        assert packed is not None
        w_q, scales, biases = packed
        assert w_q.shape == (*shape[:-1], shape[-1] // 8)
        assert scales.dtype == mx.bfloat16
        assert biases.dtype == mx.bfloat16
        checked, max_err = _CONV.verify_q4_0_biases(scales, biases)
        assert checked > 0
        assert max_err == 0.0
        stats = _CONV.verify_dequant_parity(
            w, w_q, scales, biases, group_size=32, bits=4, strict_allclose=True
        )
        assert stats["cos"] > 0.99999


@pytest.mark.unit
def test_q4_0_grid_rejects_off_grid_and_shifted_ranges():
    mx.random.seed(1)
    assert _CONV.q4_0_grid(mx.random.normal((32, 128)).astype(mx.bfloat16)) is None
    shifted = _make_q4_0_tensor((32, 128), low=-7, high=8, seed=2)
    assert _CONV.q4_0_grid(shifted) is None
    assert _CONV.q4_0_grid(_make_q4_0_tensor((16, 64))[:, :48]) is None


@pytest.mark.unit
def test_convert_compressed_tensors_int4_exact_and_shape_guard():
    packed_i32, w_scale, w_shape, ref = _pack_ct_int4_tensor((32, 128), seed=3)
    raw = {
        "model.language_model.layers.0.mlp.down_proj.weight_packed": packed_i32,
        "model.language_model.layers.0.mlp.down_proj.weight_scale": w_scale,
        "model.language_model.layers.0.mlp.down_proj.weight_shape": w_shape,
    }
    converted, prefixes = _CONV.convert_compressed_tensors_int4(raw)
    prefix = "model.language_model.layers.0.mlp.down_proj"
    assert prefixes == {prefix}
    assert f"{prefix}.weight_shape" not in converted
    w_q = converted[f"{prefix}.weight"]
    sc = converted[f"{prefix}.scales"]
    bi = converted[f"{prefix}.biases"]
    assert w_q.dtype == mx.uint32
    assert sc.dtype == mx.bfloat16 and bi.dtype == mx.bfloat16
    checked, max_err = _CONV.verify_q4_0_biases(sc, bi)
    assert checked == 32 * 4
    assert max_err == 0.0
    got = np.asarray(
        mx.dequantize(
            w_q, sc.astype(mx.float32), bi.astype(mx.float32), group_size=32, bits=4
        )
    )
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

    # Mismatched weight_shape must fail loud.
    bad = dict(raw)
    bad[f"{prefix}.weight_shape"] = mx.array([64, 128], dtype=mx.int64)
    with pytest.raises(ValueError, match="weight_shape"):
        _CONV.convert_compressed_tensors_int4(bad)


@pytest.mark.unit
def test_convert_gemma4_qat_end_to_end_isolated_vision_and_guards(tmp_path: Path):
    src = tmp_path / "gemma4_qat_src"
    dst = tmp_path / "gemma4_qat_dst"
    _write_synthetic_gemma4_vlm(src, _tiny_gemma4_vlm_config(), qat_decoder=True, qat_embed=True)

    summary = _CONV.convert_checkpoint(
        src, dst, mode="qat", overwrite=True, verify=True, verbose=False
    )
    assert summary["mode"] == "qat"
    assert summary["verify"]["max_bias_ratio_err"] == 0.0
    assert summary["verify"]["min_cos"] > 0.99999
    assert "model-vision.safetensors" in summary["shards"]
    assert (dst / "model.safetensors.index.json").is_file()
    # Verbatim sidecars copied; debris skipped.
    assert (dst / "chat_template.jinja").read_text(encoding="utf-8") == "{{ messages }}"
    assert (dst / "processor_config.json").read_text(encoding="utf-8") == '{"verbatim": true}\n'
    assert not (dst / ".cache").exists()
    assert not (dst / "leftover.part").exists()
    # Vision shard stays BF16 without scales.
    vis_tensors = mx.load(str(dst / "model-vision.safetensors"))
    assert vis_tensors
    assert not any(k.endswith(".scales") for k in vis_tensors)
    assert all(
        v.dtype == mx.bfloat16 for v in vis_tensors.values() if mx.issubdtype(v.dtype, mx.floating)
    )
    # Clean config.json quantization block.
    out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["quantization"] == {
        "group_size": 32,
        "bits": 4,
        "mode": "affine",
        "vision_tower": False,
    }

    # Fail-closed when an expected QAT decoder projection sits off-grid.
    bad_src = tmp_path / "gemma4_bad_decoder"
    _write_synthetic_gemma4_vlm(
        bad_src,
        _tiny_gemma4_vlm_config(),
        qat_decoder=True,
        qat_embed=True,
        corrupt_decoder_key="language_model.model.layers.0.mlp.down_proj",
    )
    with pytest.raises(ValueError, match="down_proj"):
        _CONV.convert_checkpoint(
            bad_src, tmp_path / "bad_out", mode="qat", overwrite=True, verbose=False
        )

    # Off-grid embed_tokens must NOT false-fail QAT (falls back + reports off-grid).
    off_embed_src = tmp_path / "gemma4_off_embed"
    _write_synthetic_gemma4_vlm(
        off_embed_src, _tiny_gemma4_vlm_config(), qat_decoder=True, qat_embed=False
    )
    off_sum = _CONV.convert_checkpoint(
        off_embed_src,
        tmp_path / "off_embed_out",
        mode="qat",
        overwrite=True,
        verify=True,
        verbose=False,
    )
    assert any("embed_tokens" in item for item in off_sum["qat_off_grid"])

    # Accidental RTN on quant_type == "q4_0" config must be blocked; auto selects qat.
    tagged_src = tmp_path / "gemma4_tagged_qat"
    _write_synthetic_gemma4_vlm(
        tagged_src,
        _tiny_gemma4_vlm_config(quant_type="q4_0"),
        qat_decoder=True,
        qat_embed=True,
    )
    with pytest.raises(ValueError, match="--mode qat"):
        _CONV.convert_checkpoint(
            tagged_src, tmp_path / "rtn_blocked", mode="quantize", overwrite=True, verbose=False
        )
    auto_sum = _CONV.convert_checkpoint(
        tagged_src, tmp_path / "auto_qat", mode="auto", overwrite=True, verify=True, verbose=False
    )
    assert auto_sum["mode"] == "qat"


@pytest.mark.unit
def test_convert_gemma4_assistant_qat_and_mixed_body_head_and_ordered_guard(tmp_path: Path):
    # 1. QAT assistant (all 2D tensors on Q4_0 grid -> single-file model.safetensors)
    qat_src = tmp_path / "asst_qat_src"
    qat_dst = tmp_path / "asst_qat_dst"
    _write_synthetic_gemma4_assistant(
        qat_src, _tiny_gemma4_assistant_config(use_ordered_embeddings=False), qat_grid=True
    )
    s_qat = _CONV.convert_checkpoint(
        qat_src, qat_dst, mode="qat", overwrite=True, verify=True, verbose=False
    )
    assert s_qat["is_drafter"] is True
    assert s_qat["shards"] == ["model.safetensors"]
    assert not (qat_dst / "model.safetensors.index.json").exists()
    assert s_qat["verify"]["max_bias_ratio_err"] == 0.0

    # 2. Continuous BF16 assistant with 4b_g64_body_8b_head recipe
    bf16_src = tmp_path / "asst_bf16_src"
    bf16_dst = tmp_path / "asst_bf16_dst"
    _write_synthetic_gemma4_assistant(
        bf16_src, _tiny_gemma4_assistant_config(use_ordered_embeddings=False), qat_grid=False
    )
    s_mix = _CONV.convert_checkpoint(
        bf16_src,
        bf16_dst,
        mode="quantize",
        recipe="4b_g64_body_8b_head",
        overwrite=True,
        verify=True,
        verbose=False,
    )
    assert s_mix["is_drafter"] is True
    out_cfg = json.loads((bf16_dst / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["quantization"]["bits"] == 4
    assert out_cfg["quantization"]["model.embed_tokens"] == {
        "group_size": 64,
        "bits": 8,
        "mode": "affine",
    }
    drafter, kind = load_drafter(bf16_dst, lazy=False)
    assert kind == "mtp"
    assert drafter.model.embed_tokens.bits == 8
    assert drafter.model.layers[0].mlp.gate_proj.bits == 4
    assert drafter.bind_runtime_optimizations() is True

    # 3. Ordered-embedding assistant must never quantize embed_tokens or centroids.
    ord_src = tmp_path / "asst_ord_src"
    ord_dst = tmp_path / "asst_ord_dst"
    _write_synthetic_gemma4_assistant(
        ord_src, _tiny_gemma4_assistant_config(use_ordered_embeddings=True), qat_grid=False
    )
    _CONV.convert_checkpoint(
        ord_src,
        ord_dst,
        mode="quantize",
        bits=4,
        group_size=64,
        overwrite=True,
        verify=True,
        verbose=False,
    )
    ord_weights = mx.load(str(ord_dst / "model.safetensors"))
    assert "model.embed_tokens.scales" not in ord_weights
    assert "masked_embedding.centroids.scales" not in ord_weights


@pytest.mark.unit
def test_convert_gemma4_compressed_tensors_auto_mode(tmp_path: Path):
    src = tmp_path / "ct_src"
    dst = tmp_path / "ct_dst"
    src.mkdir(parents=True, exist_ok=True)
    cfg = _tiny_gemma4_vlm_config()
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 32,
                }
            }
        },
    }
    model = Gemma4ModelWrapper(Gemma4ModelConfig.from_dict(cfg))
    flat = dict(nn.utils.tree_flatten(model.parameters()))
    mx.eval(list(flat.values()))
    hf_weights: dict[str, mx.array] = {}
    for idx, (k, v) in enumerate(sorted(flat.items())):
        tensor = v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
        if k.startswith("language_model.model."):
            hf_key = "model.language_model." + k[len("language_model.model.") :]
        else:
            hf_key = "model." + k
        mod_path = k[: -len(".weight")] if k.endswith(".weight") else ""
        if k.endswith(".weight") and _CONV.is_expected_qat_decoder_proj(mod_path):
            hf_prefix = hf_key[: -len(".weight")]
            wp, ws, wsh, _ref = _pack_ct_int4_tensor(
                (int(tensor.shape[0]), int(tensor.shape[1])), seed=idx + 1
            )
            hf_weights[f"{hf_prefix}.weight_packed"] = wp
            hf_weights[f"{hf_prefix}.weight_scale"] = ws
            hf_weights[f"{hf_prefix}.weight_shape"] = wsh
        else:
            hf_weights[hf_key] = tensor
    mx.eval(list(hf_weights.values()))
    mx.save_safetensors(str(src / "model.safetensors"), hf_weights)
    (src / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    summary = _CONV.convert_checkpoint(
        src, dst, mode="auto", overwrite=True, verify=True, verbose=False
    )
    assert summary["mode"] == "ct"
    assert summary["counts"]["repacked"] > 0
    assert summary["verify"]["max_bias_ratio_err"] == 0.0
    out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["quantization"] == {
        "group_size": 32,
        "bits": 4,
        "mode": "affine",
        "vision_tower": False,
    }

    # Legacy alias mode="ct_int4" resolves cleanly to "ct".
    alias_sum = _CONV.convert_checkpoint(
        src, tmp_path / "ct_alias_dst", mode="ct_int4", overwrite=True, verify=True, verbose=False
    )
    assert alias_sum["mode"] == "ct"


@pytest.mark.unit
def test_fusion_safe_recipes_and_sibling_mismatch_guard():
    s4 = {"group_size": 64, "bits": 4, "mode": "affine"}
    s6 = {"group_size": 64, "bits": 6, "mode": "affine"}
    s8 = {"group_size": 64, "bits": 8, "mode": "affine"}

    # MoE down_proj at 6-bit while gate_proj + up_proj match at 4-bit is valid!
    _CONV.validate_fusion_groups(
        {
            "language_model.model.layers.0.self_attn.q_proj": s8,
            "language_model.model.layers.0.self_attn.k_proj": s8,
            "language_model.model.layers.0.self_attn.v_proj": s8,
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj": s4,
            "language_model.model.layers.0.mlp.switch_mlp.up_proj": s4,
            "language_model.model.layers.0.mlp.switch_mlp.down_proj": s6,
        }
    )

    # Mismatched q_proj (4b) vs v_proj (8b) breaks sibling QKV fusion -> must raise!
    with pytest.raises(ValueError, match="Sibling fusion mismatch"):
        _CONV.validate_fusion_groups(
            {
                "language_model.model.layers.0.self_attn.q_proj": s4,
                "language_model.model.layers.0.self_attn.k_proj": s4,
                "language_model.model.layers.0.self_attn.v_proj": s8,
            }
        )

    # Check moe_8_4_down6 predicate assigns exact expected bit-widths.
    dummy_lin = nn.Linear(128, 128, bias=False)
    pred = _CONV.build_recipe_predicate(
        "moe_8_4_down6", bits=4, group_size=64, mode="affine"
    )
    assert pred("language_model.model.layers.0.self_attn.q_proj", dummy_lin)["bits"] == 8
    assert pred("language_model.model.layers.0.mlp.switch_mlp.gate_proj", dummy_lin)["bits"] == 4
    assert pred("language_model.model.layers.0.mlp.switch_mlp.up_proj", dummy_lin)["bits"] == 4
    assert pred("language_model.model.layers.0.mlp.switch_mlp.down_proj", dummy_lin)["bits"] == 6
    assert pred("vision_tower.encoder.layers.0.self_attn.q_proj", dummy_lin) is False


@pytest.mark.unit
def test_shard_buckets_and_logit_parity_math():
    assert _CONV._shard_bucket("vision_tower.encoder.layers.0.weight") == "vision"
    assert _CONV._shard_bucket("embed_vision.embedding_projection.weight") == "vision"
    assert _CONV._shard_bucket("audio_tower.layers.0.weight") == "audio"
    assert _CONV._shard_bucket("language_model.mtp.fc.weight") == "mtp"
    assert _CONV._shard_bucket("language_model.model.layers.0.mlp.down_proj.weight") == "lm"

    probe_path = Path(__file__).resolve().parents[2] / "scripts" / "logit_parity_probe.py"
    pspec = importlib.util.spec_from_file_location("logit_parity_probe", probe_path)
    assert pspec is not None and pspec.loader is not None
    pmod = importlib.util.module_from_spec(pspec)
    sys.modules["logit_parity_probe"] = pmod
    pspec.loader.exec_module(pmod)

    ref = np.array([[4.0, 1.0, -2.0, 0.5, -1.0], [0.0, 5.0, 1.0, -3.0, 0.2]], dtype=np.float32)
    identical = pmod.compare_logits(ref, ref.copy())
    assert identical["kl_mean"] == 0.0
    assert identical["top1_agree"] == 1.0
    assert identical["logit_max_abs"] == 0.0

    # Pure constant logit offset leaves softmax KL == 0 and top1 == 1.0.
    shifted = pmod.compare_logits(ref, ref + 12.5)
    assert shifted["kl_max"] < 1e-12
    assert shifted["top1_agree"] == 1.0
    assert shifted["logit_mae"] == pytest.approx(12.5)


def _pack_ct_int_generic(
    codes_u: np.ndarray,
    num_bits: int,
    *,
    packed_dim: int = 1,
) -> np.ndarray:
    """Pack unsigned integer codes ``[0, 2**num_bits - 1]`` in CT int32 layout."""
    pack_factor = 32 // num_bits
    arr = codes_u.astype(np.uint32)
    if packed_dim == 0:
        arr = arr.T
    rows, cols = arr.shape
    pad = (-cols) % pack_factor
    if pad:
        arr = np.pad(arr, ((0, 0), (0, pad)), mode="constant")
    grouped = arr.reshape(rows, -1, pack_factor)
    shifts = (np.arange(pack_factor, dtype=np.uint32) * num_bits).reshape(1, 1, pack_factor)
    packed_u32 = np.sum(grouped << shifts, axis=-1, dtype=np.uint32)
    packed_i32 = packed_u32.view(np.int32)
    return packed_i32.T if packed_dim == 0 else packed_i32


@pytest.mark.unit
def test_ct_zero_point_guard_and_asymmetric_packed_zp():
    packed_i32, w_scale, w_shape, ref = _pack_ct_int4_tensor((32, 128), seed=11)
    prefix = "model.language_model.layers.0.mlp.down_proj"
    base_raw = {
        f"{prefix}.weight_packed": packed_i32,
        f"{prefix}.weight_scale": w_scale,
        f"{prefix}.weight_shape": w_shape,
        f"{prefix}.weight_zero_point": mx.zeros_like(w_scale),
    }
    # Ambiguous unpacked weight_zero_point == 0 without symmetric=True must fail closed!
    with pytest.raises(ValueError, match="Ambiguous unpacked weight_zero_point"):
        _CONV.convert_compressed_tensors(base_raw, raw_cfg=None)

    # With symmetric=True declared in quantization_config, zero_point == 0 maps cleanly to -8*scale.
    sym_cfg = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "g0": {
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": 32,
                    }
                }
            },
        }
    }
    converted, specs = _CONV.convert_compressed_tensors(base_raw, raw_cfg=sym_cfg)
    assert specs[prefix] == {"group_size": 32, "bits": 4, "mode": "affine"}
    got = np.asarray(
        mx.dequantize(
            converted[f"{prefix}.weight"],
            converted[f"{prefix}.scales"].astype(mx.float32),
            converted[f"{prefix}.biases"].astype(mx.float32),
            group_size=32,
            bits=4,
        )
    )
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

    # Asymmetric packed int32 weight_zero_point (packed_dim=0) at 4-bit g64.
    rng = np.random.default_rng(19)
    n_rows, k_cols, gs = 32, 128, 64
    codes_u = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.int32)
    zp_u = rng.integers(0, 16, size=(n_rows, k_cols // gs), dtype=np.int32)
    scales_f = rng.uniform(0.005, 0.05, size=(n_rows, k_cols // gs)).astype(np.float32)
    scales_mx = mx.array(scales_f).astype(mx.bfloat16)
    scales_bf16 = np.asarray(scales_mx.astype(mx.float32))
    asym_cfg = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "g0": {
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "symmetric": False,
                        "strategy": "group",
                        "group_size": gs,
                    }
                }
            },
        }
    }
    asym_raw = {
        f"{prefix}.weight_packed": mx.array(_pack_ct_int_generic(codes_u, 4, packed_dim=1)),
        f"{prefix}.weight_scale": scales_mx,
        f"{prefix}.weight_zero_point": mx.array(_pack_ct_int_generic(zp_u, 4, packed_dim=0)),
        f"{prefix}.weight_shape": mx.array([n_rows, k_cols], dtype=mx.int64),
    }
    asym_out, asym_specs = _CONV.convert_compressed_tensors(asym_raw, raw_cfg=asym_cfg)
    assert asym_specs[prefix] == {"group_size": gs, "bits": 4, "mode": "affine"}
    ref_asym = (
        (codes_u.reshape(n_rows, k_cols // gs, gs) - zp_u[:, :, None]) * scales_bf16[:, :, None]
    ).reshape(n_rows, k_cols)
    got_asym = np.asarray(
        mx.dequantize(
            asym_out[f"{prefix}.weight"],
            asym_out[f"{prefix}.scales"].astype(mx.float32),
            asym_out[f"{prefix}.biases"].astype(mx.float32),
            group_size=gs,
            bits=4,
        )
    )
    # Biases stored in bfloat16 introduce at most 1 ULP of bias (~1e-2 relative).
    np.testing.assert_allclose(got_asym, ref_asym, rtol=1e-2, atol=2e-3)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("num_bits", "group_size"),
    [(2, 32), (4, 32), (8, 128)],
)
def test_ct_arbitrary_bit_widths_exact_repack(num_bits: int, group_size: int):
    rng = np.random.default_rng(100 + num_bits)
    n_rows, k_cols = 16, 128
    offset = 1 << (num_bits - 1)
    codes_s = rng.integers(-offset, offset, size=(n_rows, k_cols), dtype=np.int32)
    codes_u = codes_s + offset
    scales_mx = mx.array(
        rng.uniform(0.004, 0.04, size=(n_rows, k_cols // group_size)).astype(np.float32)
    ).astype(mx.bfloat16)
    scales_bf16 = np.asarray(scales_mx.astype(mx.float32))
    ref = (
        codes_s.reshape(n_rows, k_cols // group_size, group_size) * scales_bf16[:, :, None]
    ).reshape(n_rows, k_cols)
    prefix = "layer.proj"
    cfg = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "g0": {
                    "weights": {
                        "num_bits": num_bits,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": group_size,
                    }
                }
            },
        }
    }
    raw = {
        f"{prefix}.weight_packed": mx.array(_pack_ct_int_generic(codes_u, num_bits, packed_dim=1)),
        f"{prefix}.weight_scale": scales_mx,
        f"{prefix}.weight_shape": mx.array([n_rows, k_cols], dtype=mx.int64),
    }
    out, specs = _CONV.convert_compressed_tensors(raw, raw_cfg=cfg)
    assert specs[prefix] == {"group_size": group_size, "bits": num_bits, "mode": "affine"}
    got = np.asarray(
        mx.dequantize(
            out[f"{prefix}.weight"],
            out[f"{prefix}.scales"].astype(mx.float32),
            out[f"{prefix}.biases"].astype(mx.float32),
            group_size=group_size,
            bits=num_bits,
        )
    )
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("num_bits", [3, 5, 6])
def test_ct_unverified_bit_widths_fail_closed(num_bits: int):
    cfg = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "g0": {
                    "weights": {
                        "num_bits": num_bits,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": 32,
                    }
                }
            },
        }
    }
    # --mode auto must still recognize CT configs so conversion fails closed instead of RTN.
    assert _CONV.is_compressed_tensors_config(cfg) is True
    packed = mx.zeros((16, 128 // (32 // num_bits)), dtype=mx.int32)
    with pytest.raises(ValueError, match="3/5/6-bit"):
        _CONV.unpack_ct_int32(packed, num_bits, 128, packed_dim=1)
    with pytest.raises(ValueError, match="3/5/6-bit"):
        _CONV.convert_compressed_tensors(
            {
                "layer.proj.weight_packed": packed,
                "layer.proj.weight_scale": mx.ones((16, 4), dtype=mx.bfloat16),
                "layer.proj.weight_shape": mx.array([16, 128], dtype=mx.int64),
            },
            raw_cfg=cfg,
        )


@pytest.mark.unit
def test_ct_mxfp4_mxfp8_and_nvfp4_repack_and_guards():
    mx.random.seed(21)
    w = mx.random.normal((16, 128)).astype(mx.bfloat16)

    # 1. MXFP4 lossless repack + raw byte 255 NaN guard.
    w_mxfp4, s_mxfp4 = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
    ref_mxfp4 = np.asarray(
        mx.dequantize(w_mxfp4, s_mxfp4, group_size=32, bits=4, mode="mxfp4").astype(mx.float32)
    )
    mxfp4_cfg = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "mxfp4-pack-quantized",
            "config_groups": {
                "g0": {"weights": {"num_bits": 4, "type": "float", "group_size": 32}}
            },
        }
    }
    out, specs = _CONV.convert_compressed_tensors(
        {
            "p.weight_packed": w_mxfp4.view(mx.uint8),
            "p.weight_scale": s_mxfp4,
            "p.input_scale": mx.array([1.0], dtype=mx.float32),
        },
        raw_cfg=mxfp4_cfg,
    )
    assert specs["p"] == {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    assert "p.input_scale" not in out
    got_mxfp4 = np.asarray(
        mx.dequantize(out["p.weight"], out["p.scales"], group_size=32, bits=4, mode="mxfp4").astype(
            mx.float32
        )
    )
    np.testing.assert_allclose(got_mxfp4, ref_mxfp4, rtol=0, atol=0)

    bad_s = mx.array(np.full(s_mxfp4.shape, 255, dtype=np.uint8))
    with pytest.raises(ValueError, match="byte 255"):
        _CONV.convert_compressed_tensors(
            {"p.weight_packed": w_mxfp4.view(mx.uint8), "p.weight_scale": bad_s},
            raw_cfg=mxfp4_cfg,
        )

    # 2. MXFP8 lossless repack.
    w_mxfp8, s_mxfp8 = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")
    ref_mxfp8 = np.asarray(
        mx.dequantize(w_mxfp8, s_mxfp8, group_size=32, bits=8, mode="mxfp8").astype(mx.float32)
    )
    mxfp8_cfg = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "mxfp8-quantized",
            "config_groups": {
                "g0": {"weights": {"num_bits": 8, "type": "float", "group_size": 32}}
            },
        }
    }
    out8, specs8 = _CONV.convert_compressed_tensors(
        {"p.weight_packed": w_mxfp8.view(mx.uint8), "p.weight_scale": s_mxfp8},
        raw_cfg=mxfp8_cfg,
    )
    assert specs8["p"] == {"group_size": 32, "bits": 8, "mode": "mxfp8"}
    got_mxfp8 = np.asarray(
        mx.dequantize(out8["p.weight"], out8["p.scales"], group_size=32, bits=8, mode="mxfp8").astype(
            mx.float32
        )
    )
    np.testing.assert_allclose(got_mxfp8, ref_mxfp8, rtol=0, atol=0)

    # 3. NVFP4 unit passthrough, non-unit fail-closed + fallback, and SwitchLinear global_scale.
    w_nv, s_nv = mx.quantize(w, group_size=16, bits=4, mode="nvfp4")
    deq_nv = np.asarray(mx.dequantize(w_nv, s_nv, group_size=16, bits=4, mode="nvfp4").astype(mx.float32))
    nv_cfg = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "config_groups": {
                "g0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}
            },
        }
    }
    out_nv_unit, specs_nv_unit = _CONV.convert_compressed_tensors(
        {
            "p.weight_packed": w_nv.view(mx.uint8),
            "p.weight_scale": s_nv,
            "p.weight_global_scale": mx.array([1.0], dtype=mx.float32),
        },
        raw_cfg=nv_cfg,
    )
    assert specs_nv_unit["p"] == {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    assert "p.global_scale" not in out_nv_unit

    # Non-unit CT weight_global_scale (divisor = 4.0 -> inv_scale = 0.25) fails closed by default.
    non_unit_raw = {
        "p.weight_packed": w_nv.view(mx.uint8),
        "p.weight_scale": s_nv,
        "p.weight_global_scale": mx.array([4.0], dtype=mx.float32),
    }
    with pytest.raises(ValueError, match="non-unit global scale"):
        _CONV.convert_compressed_tensors(non_unit_raw, raw_cfg=nv_cfg)

    # Explicit fallback dequantizes cleanly with divisor semantics (deq / 4.0).
    out_fb, specs_fb = _CONV.convert_compressed_tensors(
        non_unit_raw, raw_cfg=nv_cfg, allow_nvfp4_dequant_fallback=True
    )
    assert "p" not in specs_fb
    np.testing.assert_allclose(
        np.asarray(out_fb["p.weight"].astype(mx.float32)), deq_nv * 0.25, rtol=1e-2, atol=1e-3
    )

    # SwitchLinear preserves non-unit ModelOpt weight_scale_2 (multiplier = 0.5 -> global_scale = 1344.0).
    out_sw, specs_sw = _CONV.convert_compressed_tensors(
        {
            "e.weight_packed": w_nv.view(mx.uint8),
            "e.weight_scale": s_nv,
            "e.weight_scale_2": mx.array([0.5], dtype=mx.float32),
        },
        raw_cfg=nv_cfg,
        switch_linear_prefixes={"e"},
    )
    assert specs_sw["e"] == {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    assert float(out_sw["e.global_scale"].item()) == pytest.approx(0.5 * 2688.0)

    # Divergent NVFP4 global scales across sibling fusion groups fail closed.
    with pytest.raises(ValueError, match="Divergent NVFP4 global scale"):
        _CONV.convert_compressed_tensors(
            {
                "layer.mlp.gate_proj.weight_packed": w_nv.view(mx.uint8),
                "layer.mlp.gate_proj.weight_scale": s_nv,
                "layer.mlp.gate_proj.weight_scale_2": mx.array([0.5], dtype=mx.float32),
                "layer.mlp.up_proj.weight_packed": w_nv.view(mx.uint8),
                "layer.mlp.up_proj.weight_scale": s_nv,
                "layer.mlp.up_proj.weight_scale_2": mx.array([1.0], dtype=mx.float32),
            },
            raw_cfg=nv_cfg,
            switch_linear_prefixes={"layer.mlp.gate_proj", "layer.mlp.up_proj"},
        )


@pytest.mark.unit
def test_repack_w4afp8_and_q8_0_blocks_exact():
    rng = np.random.default_rng(33)
    # 1. w4afp8 INT4-in-int8 (2 nibbles/byte, signed [-8, 7], g128).
    n_rows, k_cols = 16, 256
    signed_codes = rng.integers(-8, 8, size=(n_rows, k_cols), dtype=np.int8)
    lo = signed_codes[:, 0::2].astype(np.uint8) & 0x0F
    hi = (signed_codes[:, 1::2].astype(np.uint8) & 0x0F) << 4
    w_i8 = mx.array((lo | hi).view(np.int8))
    scales_mx = mx.array(rng.uniform(0.01, 0.1, size=(n_rows, k_cols // 128)).astype(np.float32)).astype(
        mx.bfloat16
    )
    scales_f = np.asarray(scales_mx.astype(mx.float32))
    w_u32, sc, bi = _CONV._QOPS.repack_w4afp8_expert_int4(w_i8, scales_mx)
    got = np.asarray(mx.dequantize(w_u32, sc.astype(mx.float32), bi.astype(mx.float32), group_size=128, bits=4))
    ref = (signed_codes.astype(np.float32).reshape(n_rows, k_cols // 128, 128) * scales_f[:, :, None]).reshape(
        n_rows, k_cols
    )
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

    # 2. Q8_0 blocks (n_rows, n_blocks, 34) uint8 -> MLX affine 8-bit g32.
    n_blocks = 4
    d_f16 = rng.uniform(0.01, 0.2, size=(n_rows, n_blocks)).astype(np.float16)
    qs_i8 = rng.integers(-128, 128, size=(n_rows, n_blocks, 32), dtype=np.int8)
    blocks = np.concatenate(
        [d_f16.view(np.uint8).reshape(n_rows, n_blocks, 2), qs_i8.view(np.uint8)],
        axis=-1,
    )
    w_q8, sc8, bi8 = _CONV._QOPS.repack_q8_0_blocks(mx.array(blocks))
    got8 = np.asarray(mx.dequantize(w_q8, sc8.astype(mx.float32), bi8.astype(mx.float32), group_size=32, bits=8))
    sc8_f = np.asarray(sc8.astype(mx.float32))
    ref8 = (qs_i8.astype(np.float32) * sc8_f[:, :, None]).reshape(n_rows, n_blocks * 32)
    np.testing.assert_allclose(got8, ref8, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
def test_microscale_mxfp4_ceil_x_and_nvfp4_four_over_six(tmp_path: Path):
    rng = np.random.default_rng(77)
    w_np = rng.normal(0.0, 0.2, size=(64, 256)).astype(np.float32)
    # Inject a few heavy outliers + one all-zero group.
    w_np[:, 0] *= 8.0
    w_np[0, :32] = 0.0
    w = mx.array(w_np).astype(mx.bfloat16)
    w_ref = np.asarray(w.astype(mx.float32))

    # MXFP4 ceil_x (c=7.25) vs stock mx.quantize(..., mode="mxfp4").
    wq_cx, sc_cx = _CONV.quantize_mxfp4_ceil_x(w)
    deq_cx = np.asarray(mx.dequantize(wq_cx, sc_cx, group_size=32, bits=4, mode="mxfp4").astype(mx.float32))
    assert np.all(np.isfinite(deq_cx))
    np.testing.assert_allclose(deq_cx[0, :32], 0.0, atol=0.0)
    wq_stock, sc_stock = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
    deq_stock = np.asarray(mx.dequantize(wq_stock, sc_stock, group_size=32, bits=4, mode="mxfp4").astype(mx.float32))
    mse_cx = float(np.mean((deq_cx - w_ref) ** 2))
    mse_stock = float(np.mean((deq_stock - w_ref) ** 2))
    assert mse_cx < mse_stock

    # NVFP4 Four-Over-Six vs stock mx.quantize(..., mode="nvfp4").
    wq_46, sc_46 = _CONV.quantize_nvfp4_four_over_six(w)
    deq_46 = np.asarray(mx.dequantize(wq_46, sc_46, group_size=16, bits=4, mode="nvfp4").astype(mx.float32))
    assert np.all(np.isfinite(deq_46))
    np.testing.assert_allclose(deq_46[0, :16], 0.0, atol=0.0)
    wq_nv, sc_nv = mx.quantize(w, group_size=16, bits=4, mode="nvfp4")
    deq_nv = np.asarray(mx.dequantize(wq_nv, sc_nv, group_size=16, bits=4, mode="nvfp4").astype(mx.float32))
    mse_46 = float(np.mean((deq_46 - w_ref) ** 2))
    mse_nv = float(np.mean((deq_nv - w_ref) ** 2))
    assert mse_46 <= mse_nv

    # End-to-end convert_checkpoint with quant_mode="mxfp4" and mxfp4_scale="ceil_x".
    src = tmp_path / "mxfp4_src"
    dst = tmp_path / "mxfp4_dst"
    _write_synthetic_gemma4_vlm(src, _tiny_gemma4_vlm_config(), qat_decoder=False, qat_embed=False)
    summary = _CONV.convert_checkpoint(
        src,
        dst,
        mode="quantize",
        quant_mode="mxfp4",
        bits=4,
        group_size=32,
        mxfp4_scale="ceil_x",
        overwrite=True,
        verify=True,
        verbose=False,
    )
    assert summary["counts"]["quantized"] > 0
    out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["quantization"]["mode"] == "mxfp4"


@pytest.mark.unit
@pytest.mark.parametrize(("bits", "group_size"), [(4, 32), (4, 64), (5, 64), (6, 128)])
def test_oqe_weighted_lsq_and_macac_flip_refinement(bits: int, group_size: int):
    rng = np.random.default_rng(200 + bits * 10 + group_size)
    n_rows, in_dim = 32, 256
    w_np = rng.normal(0.0, 0.15, size=(n_rows, in_dim)).astype(np.float32)
    # Heavy outliers on low-importance channels + all-zero group.
    w_np[:, 3] *= 10.0
    w_np[0, :group_size] = 0.0
    w = mx.array(w_np).astype(mx.bfloat16)
    w_ref = np.asarray(w.astype(mx.float32))

    # Non-uniform channel importance (heavier on even channels).
    imp_np = np.where(np.arange(in_dim) % 2 == 0, 5.0, 0.25).astype(np.float32)
    imp_np[3] = 0.05
    imp = mx.array(imp_np)

    # Stock RTN baseline.
    wq_rtn, sc_rtn, bi_rtn = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    deq_rtn = np.asarray(
        mx.dequantize(wq_rtn, sc_rtn, bi_rtn, group_size=group_size, bits=bits).astype(mx.float32)
    )
    werr_rtn = float(np.sum(imp_np[None, :] * (deq_rtn - w_ref) ** 2))

    # oQe imatrix-weighted LSQ refit.
    wq_oqe, sc_oqe, bi_oqe = _CONV.weighted_affine_quantize_oqe(
        w, group_size=group_size, bits=bits, importance=imp, scale_dtype=mx.bfloat16
    )
    assert sc_oqe.dtype == mx.bfloat16 and bi_oqe.dtype == mx.bfloat16
    deq_oqe = np.asarray(
        mx.dequantize(wq_oqe, sc_oqe, bi_oqe, group_size=group_size, bits=bits).astype(mx.float32)
    )
    assert np.all(np.isfinite(deq_oqe))
    werr_oqe = float(np.sum(imp_np[None, :] * (deq_oqe - w_ref) ** 2))
    assert werr_oqe < werr_rtn

    # MACaQ Flip-Refinement with correlated activations X -> G = X^T X / N.
    z = rng.normal(0.0, 1.0, size=(128, 32)).astype(np.float32)
    proj = rng.normal(0.0, 0.5, size=(32, in_dim)).astype(np.float32)
    x = z @ proj + rng.normal(0.0, 0.1, size=(128, in_dim)).astype(np.float32)
    gram = mx.array((x.T @ x) / x.shape[0])
    refined = _CONV.macac_flip_refine_affine(
        w, wq_oqe, sc_oqe, bi_oqe, gram, bits=bits, group_size=group_size
    )
    assert refined is not None
    wq_ref, before_obj, after_obj = refined
    assert after_obj <= before_obj
    deq_ref = np.asarray(
        mx.dequantize(wq_ref, sc_oqe, bi_oqe, group_size=group_size, bits=bits).astype(mx.float32)
    )
    out_err_before = float(np.sum(((deq_oqe - w_ref) @ x.T) ** 2))
    out_err_after = float(np.sum(((deq_ref - w_ref) @ x.T) ** 2))
    assert out_err_after < out_err_before


@pytest.mark.unit
def test_convert_gemma4_oqe_end_to_end_and_imatrix_cache(tmp_path: Path):
    src = tmp_path / "gemma4_oqe_src"
    dst = tmp_path / "gemma4_oqe_dst"
    im_path = tmp_path / "gemma4.imatrix.safetensors"
    _write_synthetic_gemma4_vlm(src, _tiny_gemma4_vlm_config(), qat_decoder=False, qat_embed=False)

    summary = _CONV.convert_checkpoint(
        src,
        dst,
        mode="oqe",
        bits=4,
        group_size=64,
        oqe_calib=True,
        oqe_refine=True,
        imatrix_path=im_path,
        calib_samples=2,
        calib_seq_len=16,
        overwrite=True,
        verify=True,
        verbose=False,
    )
    assert summary["mode"] == "oqe"
    assert summary["counts"]["quantized_oqe"] > 0
    assert summary["oqe"]["hooked_modules"] > 0
    assert summary["oqe"]["imatrix_modules"] > 0
    assert summary["oqe"]["refined_mods"] > 0
    assert im_path.is_file()

    # Second run reuses cached imatrix without rerunning forward passes.
    dst2 = tmp_path / "gemma4_oqe_cached"
    s2 = _CONV.convert_checkpoint(
        src,
        dst2,
        mode="oqe",
        bits=4,
        group_size=64,
        oqe_calib=True,
        oqe_refine=False,
        imatrix_path=im_path,
        overwrite=True,
        verify=True,
        verbose=False,
    )
    assert s2["oqe"]["source"] == "cached_imatrix"
    assert s2["counts"]["quantized_oqe"] == summary["counts"]["quantized_oqe"]


def _tiny_qwen3_5_vlm_config(*, tie_word_embeddings: bool = True) -> dict:
    return {
        "model_type": "qwen3_5",
        "image_token_id": 248,
        "video_token_id": 249,
        "vision_start_token_id": 246,
        "vision_end_token_id": 247,
        "tie_word_embeddings": tie_word_embeddings,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2,
            "vocab_size": 256,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": tie_word_embeddings,
            "attention_bias": False,
            "rope_parameters": {
                "type": "default",
                "mrope_section": [4, 2, 2],
                "rope_theta": 100000,
                "partial_rotary_factor": 0.25,
            },
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "depth": 1,
            "hidden_size": 64,
            "out_hidden_size": 128,
            "intermediate_size": 128,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
    }


@pytest.mark.unit
def test_offline_hadamard_gemma4_r2_and_qwen3_5_r1_forward_invariance(tmp_path: Path):
    from heylook_llm.models.qwen3_5 import Qwen3_5ModelConfig, Qwen3_5ModelWrapper

    # 1. Gemma 4 R2-only forward invariance (sliding v_proj/o_proj rotated, k_eq_v full skipped).
    mx.random.seed(41)
    g_cfg = _tiny_gemma4_vlm_config()
    g_model_a = Gemma4ModelWrapper(Gemma4ModelConfig.from_dict(g_cfg))
    g_weights = dict(nn.utils.tree_flatten(g_model_a.parameters()))
    # Make norm weights non-trivial so invariance really checks RMSNormNoScale commutation.
    for k in list(g_weights):
        if k.endswith(".weight") and g_weights[k].ndim == 1:
            g_weights[k] = (1.0 + 0.1 * mx.random.normal(g_weights[k].shape)).astype(mx.float32)
        elif mx.issubdtype(g_weights[k].dtype, mx.floating):
            g_weights[k] = g_weights[k].astype(mx.float32)
    g_model_a.load_weights(list(g_weights.items()), strict=True)
    mx.eval(g_model_a.parameters())

    toks = mx.array([[1, 5, 17, 42, 99, 7]], dtype=mx.int32)
    logits_a = g_model_a(toks).logits
    mx.eval(logits_a)

    g_rot, g_info = _CONV.apply_offline_hadamard_rotation(
        g_weights, g_cfg, canon_model_type="gemma4", block_size=64
    )
    assert g_info["rotations"] == ["R2"]
    assert g_info["rotated_pairs"] == 1  # layer 0 is sliding; layer 1 is k_eq_v full
    g_model_b = Gemma4ModelWrapper(Gemma4ModelConfig.from_dict(g_cfg))
    g_model_b.load_weights(list(g_rot.items()), strict=True)
    mx.eval(g_model_b.parameters())
    logits_b = g_model_b(toks).logits
    mx.eval(logits_b)
    np.testing.assert_allclose(np.asarray(logits_b), np.asarray(logits_a), rtol=1e-3, atol=1e-3)

    # End-to-end Gemma 4 convert_checkpoint with --hadamard-rotate.
    g_src = tmp_path / "g_had_src"
    g_dst = tmp_path / "g_had_dst"
    _write_synthetic_gemma4_vlm(g_src, g_cfg, qat_decoder=False, qat_embed=False)
    g_sum = _CONV.convert_checkpoint(
        g_src,
        g_dst,
        mode="quantize",
        bits=4,
        group_size=64,
        hadamard_rotate=True,
        hadamard_block_size=64,
        overwrite=True,
        verify=True,
        verbose=False,
    )
    assert g_sum["hadamard"]["rotations"] == ["R2"]

    # 2. Qwen 3.5 R1-only forward invariance (GDN + FA + tied->untied lm_head + vision merger!).
    mx.random.seed(52)
    q_cfg = _tiny_qwen3_5_vlm_config(tie_word_embeddings=True)
    q_model_a = Qwen3_5ModelWrapper(Qwen3_5ModelConfig.from_dict(q_cfg))
    q_weights = dict(nn.utils.tree_flatten(q_model_a.parameters()))
    for k in list(q_weights):
        if k.endswith(".weight") and q_weights[k].ndim == 1:
            q_weights[k] = (1.0 + 0.15 * mx.random.normal(q_weights[k].shape)).astype(mx.float32)
        elif mx.issubdtype(q_weights[k].dtype, mx.floating):
            q_weights[k] = q_weights[k].astype(mx.float32)
    q_model_a.load_weights(list(q_weights.items()), strict=True)
    mx.eval(q_model_a.parameters())

    q_logits_a = q_model_a(toks).logits
    mx.eval(q_logits_a)

    # Exact float32 R1 invariance check (including untied lm_head + vision merger).
    q_rot_f32, q_rot_info = _CONV.apply_offline_hadamard_rotation(
        q_weights, q_cfg, canon_model_type="qwen3_5", block_size=64
    )
    assert q_rot_info["rotations"] == ["R1"]
    assert q_rot_info["config_updates"] == {"tie_word_embeddings": False}
    q_cfg_untied = json.loads(json.dumps(q_cfg))
    q_cfg_untied["tie_word_embeddings"] = False
    q_cfg_untied["text_config"]["tie_word_embeddings"] = False
    q_model_f32 = Qwen3_5ModelWrapper(Qwen3_5ModelConfig.from_dict(q_cfg_untied))
    q_model_f32.load_weights(list(q_rot_f32.items()), strict=True)
    mx.eval(q_model_f32.parameters())
    q_logits_f32 = q_model_f32(toks).logits
    mx.eval(q_logits_f32)
    np.testing.assert_allclose(np.asarray(q_logits_f32), np.asarray(q_logits_a), rtol=1e-3, atol=1e-3)

    # Vision merger output matches R1 rotation: rotated_vision == orig_vision @ H_r1.
    h_r1 = _CONV._QOPS.sylvester_hadamard(64)
    vis_in = mx.random.normal((4, 3 * 2 * 16 * 16)).astype(mx.float32)
    grid = mx.array([[1, 2, 2]], dtype=mx.int32)
    vis_a, _ = q_model_a.vision_tower(vis_in, grid)
    vis_b, _ = q_model_f32.vision_tower(vis_in, grid)
    vis_a_rot = _CONV._QOPS._rotate_cols_block_hadamard(vis_a, h_r1)
    mx.eval(vis_b, vis_a_rot)
    np.testing.assert_allclose(np.asarray(vis_b), np.asarray(vis_a_rot), rtol=1e-3, atol=1e-3)

    # End-to-end convert_checkpoint round-trip (bfloat16) verifies config untying & sanitize norm preservation.
    q_src = tmp_path / "qwen35_had_src"
    q_dst = tmp_path / "qwen35_had_dst"
    q_src.mkdir(parents=True, exist_ok=True)
    q_bf16 = {
        k: (v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v)
        for k, v in q_weights.items()
    }
    mx.eval(list(q_bf16.values()))
    mx.save_safetensors(str(q_src / "model.safetensors"), q_bf16)
    (q_src / "config.json").write_text(json.dumps(q_cfg, indent=2) + "\n", encoding="utf-8")

    q_sum = _CONV.convert_checkpoint(
        q_src,
        q_dst,
        mode="copy",
        dtype="bfloat16",
        hadamard_rotate=True,
        hadamard_block_size=64,
        overwrite=True,
        verify=True,
        verbose=False,
    )
    assert q_sum["hadamard"]["rotations"] == ["R1"]
    q_out_cfg = json.loads((q_dst / "config.json").read_text(encoding="utf-8"))
    assert q_out_cfg["tie_word_embeddings"] is False
    assert q_out_cfg["text_config"]["tie_word_embeddings"] is False

    q_model_b = Qwen3_5ModelWrapper(Qwen3_5ModelConfig.from_dict(q_out_cfg))
    q_loaded, _ = _CONV.load_checkpoint_weights(q_dst)
    q_loaded = q_model_b.sanitize(q_loaded)
    # Folded norms must stay exactly 1.0 (never double-shifted by sanitize).
    np.testing.assert_allclose(
        np.asarray(q_loaded["language_model.model.layers.0.input_layernorm.weight"].astype(mx.float32)),
        1.0,
        atol=1e-6,
    )
    q_model_b.load_weights(list(q_loaded.items()), strict=True)
    mx.eval(q_model_b.parameters())
    q_logits_b = np.asarray(q_model_b(toks).logits.astype(mx.float32))
    q_logits_ref = np.asarray(q_logits_a)
    cos = float(
        np.dot(q_logits_b.ravel(), q_logits_ref.ravel())
        / (np.linalg.norm(q_logits_b.ravel()) * np.linalg.norm(q_logits_ref.ravel()) + 1e-12)
    )
    assert cos > 0.999

    # 3. Unsupported architecture fails closed.
    with pytest.raises(ValueError, match="unsupported architecture"):
        _CONV.apply_offline_hadamard_rotation({}, {}, canon_model_type="mistral5")


@pytest.mark.unit
def test_oqe_moe_switch_linear_per_expert_imatrix_and_zero_token_fallback():
    from heylook_llm.models._primitives.moe import SwitchGLU

    class _TinyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.switch_mlp = SwitchGLU(64, 32, 4, bias=False, exact_tokenwise=False)

        def __call__(self, x: mx.array) -> mx.array:
            # Route only to experts 0 and 2 so experts 1 and 3 are strictly zero-token!
            t = int(x.shape[1])
            idx = mx.broadcast_to(mx.array([[[0, 2]]], dtype=mx.uint32), (1, t, 2))
            return self.switch_mlp(x, idx)

    mx.random.seed(88)
    moe = _TinyMoE()
    mx.eval(moe.parameters())
    # Test both small batch (unsorted) and large batch (T=40, top_k=2 -> 80 >= 64, _gather_sort!).
    x_small = mx.random.normal((1, 4, 64)).astype(mx.float32) * 2.0
    x_large = mx.random.normal((1, 40, 64)).astype(mx.float32) * 2.0
    targets = {
        "switch_mlp.gate_proj",
        "switch_mlp.up_proj",
        "switch_mlp.down_proj",
    }
    imatrix, _grams, stats = _CONV.collect_oqe_calibration_stats(
        moe, [x_small, x_large], target_modules=targets, collect_gram=False
    )
    assert stats["hooked_modules"] == 3
    assert stats["zero_token_experts"] == {
        "switch_mlp.gate_proj": 2,
        "switch_mlp.up_proj": 2,
        "switch_mlp.down_proj": 2,
    }
    for key, exp_dim in (
        ("switch_mlp.gate_proj", 64),
        ("switch_mlp.down_proj", 32),
    ):
        imp = imatrix[key]
        assert tuple(imp.shape) == (4, exp_dim)
        # Zero-token experts (1 and 3) get exact uniform 1.0 fallback.
        np.testing.assert_allclose(np.asarray(imp[1]), 1.0, atol=0.0)
        np.testing.assert_allclose(np.asarray(imp[3]), 1.0, atol=0.0)
    assert float(mx.mean(imatrix["switch_mlp.gate_proj"][0]).item()) > 1.5

    # 3D [E, N, K] quantization with per-expert [E, K] imatrix works end-to-end.
    w3 = moe.switch_mlp.gate_proj.weight.astype(mx.bfloat16)
    wq, sc, bi = _CONV.weighted_affine_quantize_oqe(
        w3,
        group_size=32,
        bits=4,
        importance=imatrix["switch_mlp.gate_proj"],
        scale_dtype=mx.bfloat16,
    )
    assert tuple(wq.shape) == (4, 32, 8)
    assert sc.dtype == mx.bfloat16 and bi.dtype == mx.bfloat16
    deq = np.asarray(mx.dequantize(wq, sc, bi, group_size=32, bits=4).astype(mx.float32))
    assert np.all(np.isfinite(deq))


@pytest.mark.unit
def test_oqe_metal_offswitch_matches_fallback(monkeypatch):
    mx.random.seed(123)
    w = (mx.random.normal((16, 64)) * 0.1).astype(mx.bfloat16)
    x = mx.random.normal((8, 64)).astype(mx.float32)
    gram = (x.T @ x) / 8.0 + mx.eye(64, dtype=mx.float32) * 0.25

    monkeypatch.setenv("HEYLOOK_OQE_METAL", "1")
    wq_m, sc_m, bi_m = _CONV.weighted_affine_quantize_oqe(
        w, group_size=32, bits=4, scale_dtype=mx.bfloat16
    )
    ref_m = _CONV.macac_flip_refine_affine(
        w, wq_m, sc_m, bi_m, gram[None], bits=4, group_size=32
    )

    monkeypatch.setenv("HEYLOOK_OQE_METAL", "0")
    wq_f, sc_f, bi_f = _CONV.weighted_affine_quantize_oqe(
        w, group_size=32, bits=4, scale_dtype=mx.bfloat16
    )
    ref_f = _CONV.macac_flip_refine_affine(
        w, wq_f, sc_f, bi_f, gram[None], bits=4, group_size=32
    )

    deq_m = np.asarray(mx.dequantize(wq_m, sc_m, bi_m, group_size=32, bits=4).astype(mx.float32))
    deq_f = np.asarray(mx.dequantize(wq_f, sc_f, bi_f, group_size=32, bits=4).astype(mx.float32))
    assert np.allclose(deq_m, deq_f, atol=1e-2)

    assert ref_m is not None and ref_f is not None
    wq_rm, before_m, after_m = ref_m
    wq_rf, before_f, after_f = ref_f
    assert math.isfinite(before_m) and math.isfinite(after_m) and after_m <= before_m
    assert math.isfinite(before_f) and math.isfinite(after_f) and after_f <= before_f
    deq_rm = np.asarray(mx.dequantize(wq_rm, sc_m, bi_m, group_size=32, bits=4).astype(mx.float32))
    deq_rf = np.asarray(mx.dequantize(wq_rf, sc_f, bi_f, group_size=32, bits=4).astype(mx.float32))
    assert np.allclose(deq_rm, deq_rf, atol=1e-2)
    assert np.isclose(after_m, after_f, rtol=1e-3, atol=1e-4)


@pytest.mark.unit
def test_convert_qwen3_5_preserves_and_quantizes_bundled_mtp_shard(tmp_path: Path):
    from heylook_llm.models.qwen3_5 import Qwen3_5ModelConfig, Qwen3_5ModelWrapper
    from heylook_llm.models.qwen3_5.mtp import (
        Qwen3_5MTPConfig,
        Qwen3_5MTPDraftModel,
        has_bundled_qwen3_5_mtp,
        load_bundled_qwen3_5_mtp,
    )

    cfg = _tiny_qwen3_5_vlm_config(tie_word_embeddings=True)
    cfg["text_config"]["mtp_num_hidden_layers"] = 1
    src = tmp_path / "qwen35_mtp_src"
    dst = tmp_path / "qwen35_mtp_dst"
    src.mkdir(parents=True, exist_ok=True)

    mx.random.seed(51)
    model = Qwen3_5ModelWrapper(Qwen3_5ModelConfig.from_dict(cfg))
    mtp = Qwen3_5MTPDraftModel(
        Qwen3_5MTPConfig.from_dict(
            {"model_type": "qwen3_5_mtp", "text_config": cfg["text_config"]}
        )
    )
    weights: dict[str, mx.array] = {}
    for k, v in nn.utils.tree_flatten(model.parameters()):
        if k.startswith("language_model.model."):
            hf_k = "model.language_model." + k[len("language_model.model.") :]
        elif k.startswith("vision_tower."):
            hf_k = "model.visual." + k[len("vision_tower.") :]
        else:
            hf_k = k
        weights[hf_k] = v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
    for k, v in nn.utils.tree_flatten(mtp.parameters()):
        # Use HF zero-centered norm convention so sanitize shifts +1.0 once.
        val = v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
        if k.endswith(("norm.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")):
            val = mx.full(val.shape, 0.25, dtype=mx.bfloat16)
        weights[f"model.language_model.mtp.{k}"] = val
    mx.eval(list(weights.values()))
    mx.save_safetensors(str(src / "model.safetensors"), weights)
    (src / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # --hadamard-rotate must fail closed when bundled MTP shares embeddings/head.
    with pytest.raises(ValueError, match="bundled MTP"):
        _CONV.convert_checkpoint(
            src,
            tmp_path / "qwen35_had_fail",
            mode="quantize",
            bits=4,
            group_size=64,
            hadamard_rotate=True,
            overwrite=True,
            verbose=False,
        )

    summary = _CONV.convert_checkpoint(
        src,
        dst,
        mode="quantize",
        bits=4,
        group_size=64,
        overwrite=True,
        verify=True,
        verbose=False,
    )
    assert "model-mtp.safetensors" in summary["shards"]
    assert has_bundled_qwen3_5_mtp(dst)
    mtp_tensors = mx.load(str(dst / "model-mtp.safetensors"))
    assert any(k.endswith(".scales") for k in mtp_tensors)
    assert all(k.startswith("language_model.mtp.") for k in mtp_tensors)
    # Norm weight shifted once (+1.0 -> 1.25), and reloading does not double-shift.
    reloaded = load_bundled_qwen3_5_mtp(dst, lazy=True)
    mx.eval(reloaded.norm.weight)
    assert float(mx.mean(reloaded.norm.weight.astype(mx.float32)).item()) == pytest.approx(
        1.25, abs=1e-2
    )


@pytest.mark.unit
def test_oqe_panel_macac_refinement_matches_per_group_refinement(monkeypatch):
    mx.random.seed(909)
    in_dim = 512
    w = (mx.random.normal((12, in_dim)) * 0.12).astype(mx.bfloat16)
    x = mx.random.normal((32, in_dim)).astype(mx.float32)
    gram = (x.T @ x) / 32.0 + mx.eye(in_dim, dtype=mx.float32) * 0.1
    monkeypatch.setenv("HEYLOOK_OQE_METAL", "1")

    wq, sc, bi = _CONV.weighted_affine_quantize_oqe(
        w, group_size=64, bits=4, scale_dtype=mx.bfloat16
    )
    ref_panel = _CONV.macac_flip_refine_affine(
        w, wq, sc, bi, gram[None], bits=4, group_size=64, panel_cols=256
    )
    ref_single = _CONV.macac_flip_refine_affine(
        w, wq, sc, bi, gram[None], bits=4, group_size=64, panel_cols=64
    )
    assert ref_panel is not None and ref_single is not None
    wq_p, before_p, after_p = ref_panel
    wq_s, before_s, after_s = ref_single
    assert after_p <= before_p
    assert np.isclose(before_p, before_s, rtol=1e-5)
    assert np.isclose(after_p, after_s, rtol=1e-4, atol=1e-5)
    codes_p = np.asarray(_CONV._QOPS.unpack_affine_codes_f32(wq_p, bits=4, group_size=64, in_dim=in_dim))
    codes_s = np.asarray(_CONV._QOPS.unpack_affine_codes_f32(wq_s, bits=4, group_size=64, in_dim=in_dim))
    agreement = float(np.mean(codes_p == codes_s))
    assert agreement >= 0.999, f"Panel vs single-group code agreement too low: {agreement}"


