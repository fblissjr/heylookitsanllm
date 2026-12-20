"""Unit tests for native pure-MLX converter (scripts/convert_mlx.py)."""

from __future__ import annotations

import importlib.util
import json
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
    assert out_cfg["quantization"] == {"group_size": 32, "bits": 4, "mode": "affine"}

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
    assert summary["mode"] == "ct_int4"
    assert summary["counts"]["repacked"] > 0
    assert summary["verify"]["max_bias_ratio_err"] == 0.0
    out_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["quantization"] == {"group_size": 32, "bits": 4, "mode": "affine"}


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

