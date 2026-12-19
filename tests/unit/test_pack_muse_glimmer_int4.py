"""Unit tests for lossless Muse-Glimmer 1.5 QAD INT4 packer & BF16 quantizer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from heylook_llm.models._primitives.loader import install_model_weights
from heylook_llm.models.muse_glimmer import MuseGlimmerModelConfig, MuseGlimmerModelWrapper

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "pack_muse_glimmer_int4.py"
_SPEC = importlib.util.spec_from_file_location("pack_muse_glimmer_int4", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_PACKER = importlib.util.module_from_spec(_SPEC)
sys.modules["pack_muse_glimmer_int4"] = _PACKER
_SPEC.loader.exec_module(_PACKER)


def _pack_u4_ref(codes: np.ndarray) -> np.ndarray:
    """Pack uint8 codes in [0, 15] using Muse's low_nibble_even_col layout."""
    even = codes[:, 0::2]
    odd = codes[:, 1::2]
    return (even | (odd << 4)).astype(np.uint8)


def test_pack_u8_nibbles_matches_reference_order():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 16, size=(8, 64), dtype=np.uint8)
    packed_u8 = _pack_u4_ref(codes)
    packed_u32 = _PACKER.pack_u8_nibbles_to_u32(packed_u8)
    assert packed_u32.dtype == np.uint32
    assert packed_u32.shape == (8, 8)
    got_codes = _PACKER._unpack_mlx_u4(mx.array(packed_u32))
    np.testing.assert_array_equal(got_codes, codes.astype(np.float32))


@pytest.mark.parametrize("dst_gs", [64, 128])
def test_convert_fractional_q4_lossless(dst_gs: int):
    rng = np.random.default_rng(1)
    n, k = 16, 512
    codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    packed_u8 = _pack_u4_ref(codes)
    scale = (rng.uniform(0.005, 0.05, size=(n, k // 256))).astype(np.float16)
    offset = (rng.uniform(-8.0, -2.0, size=(n, k // 256))).astype(np.float16)
    w_q, sc, bi = _PACKER.convert_fractional_q4_to_mlx(
        packed_u8, scale, offset, src_group_size=256, dst_group_size=dst_gs
    )
    ref = (
        codes.astype(np.float32)
        + np.repeat(offset.astype(np.float32), 256, axis=-1)
    ) * np.repeat(scale.astype(np.float32), 256, axis=-1)
    _PACKER._verify_dequant_pair(
        f"frac_q4_g{dst_gs}",
        (w_q, sc, bi),
        ref,
        group_size=dst_gs,
        bits=4,
        code_check=(_PACKER._unpack_mlx_u4(w_q), codes.astype(np.float32)),
    )


def test_convert_vision_int4_and_int8_symmetric():
    rng = np.random.default_rng(2)
    n, k = 12, 128
    # Vision int4_affine gs=32
    codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    scale4 = rng.uniform(0.005, 0.04, size=(n, k // 32)).astype(np.float16)
    wmin4 = rng.uniform(-0.3, -0.05, size=(n, k // 32)).astype(np.float16)
    w_q4, s4, b4 = _PACKER.convert_vision_int4_affine_to_mlx(_pack_u4_ref(codes), scale4, wmin4)
    ref4 = codes.astype(np.float32) * np.repeat(scale4.astype(np.float32), 32, axis=-1) + np.repeat(
        wmin4.astype(np.float32), 32, axis=-1
    )
    _PACKER._verify_dequant_pair(
        "vis_int4",
        (w_q4, s4, b4),
        ref4,
        group_size=32,
        bits=4,
        code_check=(_PACKER._unpack_mlx_u4(w_q4), codes.astype(np.float32)),
    )

    # Vision int8_symmetric gs=32
    w_i8 = rng.integers(-127, 128, size=(n, k), dtype=np.int8)
    scale8 = rng.uniform(0.001, 0.02, size=(n, k // 32)).astype(np.float16)
    w_q8, s8, b8 = _PACKER.convert_vision_int8_symmetric_to_mlx(w_i8, scale8)
    ref8 = w_i8.astype(np.float32) * np.repeat(scale8.astype(np.float32), 32, axis=-1)
    got_u8 = np.asarray(w_q8).view(np.uint8).reshape(n, k)
    _PACKER._verify_dequant_pair(
        "vis_int8",
        (w_q8, s8, b8),
        ref8,
        group_size=32,
        bits=8,
        code_check=(got_u8, (w_i8.astype(np.int16) + 128).astype(np.uint8)),
    )


def test_end_to_end_mixed_quant_pack_and_strict_reload(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    cfg = {
        "model_type": "muse_glimmer",
        "image_token_id": 200,
        "video_token_id": 201,
        "out_hidden_size": 256,
        "projector_hidden_size": 64,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": 256,
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "sliding_window": 8,
            "max_position_embeddings": 1024,
            "eos_token_id": [200001, 200008],
            "layer_types": ["full_attention"],
            "layer_rope_theta": [0],
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "patch_size": 2,
            "patch_temporal": 1,
            "merge_size": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "max_position_embeddings": 16,
            "use_ij_pos_encoding": True,
        },
        "quantization_config": {"quant_method": "fractional_q4", "group_size": 256, "bits": 4},
    }
    (src / "config.json").write_text(json.dumps(cfg))

    # Build a tiny reference wrapper and pack its linear/embed weights into Muse INT4 format
    model_cfg = MuseGlimmerModelConfig.from_dict(cfg)
    ref = MuseGlimmerModelWrapper(model_cfg)
    rng = np.random.default_rng(7)
    raw: dict[str, mx.array] = {}

    def _to_hf(k: str) -> str:
        if k.startswith("language_model.model."):
            return k.replace("language_model.model.", "model.language_model.", 1)
        if k.startswith("language_model.lm_head."):
            return k.replace("language_model.lm_head.", "lm_head.", 1)
        return f"model.{k}"

    from mlx.utils import tree_flatten

    for k, v in tree_flatten(ref.parameters()):
        hf_k = _to_hf(k)
        prefix = hf_k[:-7] if hf_k.endswith(".weight") else hf_k
        if v.ndim == 2 and (hf_k.startswith("model.language_model.") or hf_k == "lm_head.weight") and v.shape[1] % 256 == 0:
            codes = rng.integers(0, 16, size=v.shape, dtype=np.uint8)
            raw[f"{prefix}.weight_packed"] = mx.array(_pack_u4_ref(codes))
            raw[f"{prefix}.weight_scale"] = mx.array(np.full((v.shape[0], v.shape[1] // 256), 0.01, dtype=np.float16))
            raw[f"{prefix}.weight_offset"] = mx.array(np.full((v.shape[0], v.shape[1] // 256), -8.0, dtype=np.float16))
        elif hf_k.endswith((".attn.q_proj.weight", ".attn.k_proj.weight", ".attn.proj.weight", ".mlp.fc1.weight")):
            codes = rng.integers(0, 16, size=v.shape, dtype=np.uint8)
            raw[f"{prefix}.weight_packed"] = mx.array(_pack_u4_ref(codes))
            raw[f"{prefix}.weight_scale"] = mx.array(np.full((v.shape[0], v.shape[1] // 32), 0.02, dtype=np.float16))
            raw[f"{prefix}.weight_min"] = mx.array(np.full((v.shape[0], v.shape[1] // 32), -0.16, dtype=np.float16))
        elif hf_k.endswith((".attn.v_proj.weight", ".mlp.fc2.weight")):
            w_i8 = rng.integers(-64, 64, size=v.shape, dtype=np.int8)
            raw[hf_k] = mx.array(w_i8)
            raw[f"{prefix}.weight_scale"] = mx.array(np.full((v.shape[0], v.shape[1] // 32), 0.01, dtype=np.float16))
        else:
            raw[hf_k] = v.astype(mx.bfloat16)

    mx.save_safetensors(str(src / "model.safetensors"), raw)

    summary = _PACKER.pack_int4_checkpoint(src, dst, dst_group_size=64, verify=True)
    assert summary["counts"]["fractional_q4"] > 0
    assert summary["counts"]["vision_int4"] == 4
    assert summary["counts"]["vision_int8"] == 2

    out_cfg = json.loads((dst / "config.json").read_text())
    assert "quantization_config" not in out_cfg
    assert out_cfg["vision_config"]["use_ij_pos_encoding"] is True
    assert out_cfg["text_config"]["eos_token_id"] == [200001, 200008]
    assert out_cfg["quantization"]["group_size"] == 64
    assert out_cfg["quantization"]["vision_tower.layers.0.attn.v_proj"] == {
        "group_size": 32,
        "bits": 8,
        "mode": "affine",
    }

    reloaded_cfg = MuseGlimmerModelConfig.from_dict(out_cfg)
    reloaded = MuseGlimmerModelWrapper(reloaded_cfg)
    loaded_weights = mx.load(str(dst / "model.safetensors"))
    install_model_weights(reloaded, out_cfg, loaded_weights, dst, strict=True)
    assert isinstance(reloaded.language_model.lm_head, nn.QuantizedLinear)
    assert reloaded.language_model.lm_head.group_size == 64
    assert isinstance(reloaded.vision_tower.layers[0].attn.q_proj, nn.QuantizedLinear)
    assert reloaded.vision_tower.layers[0].attn.q_proj.bits == 4
    assert reloaded.vision_tower.layers[0].attn.q_proj.group_size == 32
    assert isinstance(reloaded.vision_tower.layers[0].attn.v_proj, nn.QuantizedLinear)
    assert reloaded.vision_tower.layers[0].attn.v_proj.bits == 8
    assert reloaded.vision_tower.layers[0].attn.v_proj.group_size == 32
