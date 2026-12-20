#!/usr/bin/env python3
"""Native pure-MLX checkpoint converter, lossless vendor repacker, and quantizer.

Unifies conversion across Heylook's owned native model families and drafters
(``gemma4``, ``gemma4_assistant``, ``gemma4_dspark``, ``qwen3_5``, ``qwen4``,
``qwen3_5_mtp``, ``qwen4_exp_mtp``, ``mistral5``, ``muse_glimmer``, ``dflash2``,
``embedding_gemma2``) directly over ``heylook_llm.models.registry`` with zero
``mlx_vlm`` dependency.

Supported modes (``--mode``):
- ``auto`` (default): detects Mistral 5 raw snapshots (delegates to
  ``pack_mistral5.py``), Muse-Glimmer QAD INT4 snapshots (delegates to
  ``pack_muse_glimmer_int4.py``), ``compressed-tensors`` checkpoints
  (WNA16 2/3/4/5/6/8-bit sym/asym, MXFP4, MXFP8, NVFP4 -> ``ct``), QAT
  ``q4_0`` unquantized checkpoints (``qat``), or standard fusion-safe affine
  quantization (``quantize``).
- ``qat``: exact ``Q4_0`` grid recovery (``k in 8..1`` step search + FP32
  least-squares scale refit -> MLX affine 4-bit ``g32`` with ``biases = -8 *
  scales`` in ``bfloat16``). Fails closed if any expected QAT decoder
  projection (``self_attn.*_proj``, ``mlp.*_proj``, ``experts.*``,
  ``pre_projection``, ``post_projection``) sits off-grid, while leaving
  multimodal encoders, norms, and scalars in ``bfloat16``.
- ``ct`` (alias ``ct_int4``): lossless ``compressed-tensors`` repack into
  native MLX layouts — WNA16 (``bits in {2, 3, 4, 5, 6, 8}``, ``group_size in
  {32, 64, 128}``, symmetric & packed-zero-point asymmetric), MXFP4 (``g32``),
  MXFP8 (``g32``), and NVFP4 (``g16`` with divisor/multiplier global-scale
  handling).
- ``quantize``: fusion-safe quantization supporting ``uniform``, ``moe_8_4``,
  ``moe_8_5``, ``moe_8_6``, ``moe_8_4_down6``, and ``4b_g64_body_8b_head``
  recipes, plus data-free microscale observers (``mxfp4_ceil_x`` ``c=7.25`` and
  NVFP4 Four-Over-Six) and optional architecture-verified offline Hadamard
  rotation (``--hadamard-rotate``). Blocks accidental RTN on ``quant_type ==
  "q4_0"`` QAT checkpoints unless ``--allow-rtn-on-qat`` is set.
- ``oqe``: native pure-MLX calibrated affine quantization (``E[x^2]`` imatrix
  capture + BF16-aware weighted LSQ scale refit + optional MACaQ
  Flip-Refinement ``--oqe-refine``, emitting standard MLX ``affine`` weights
  with ``bfloat16`` scales/biases).
- ``mistral5`` / ``int4``: explicit delegation to ``pack_mistral5.py`` /
  ``pack_muse_glimmer_int4.py``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Callable, Optional

# Ensure local compiled MLX overlay (~/.heylook/mlx/overlay) is active before
# importing mlx.core, degrading cleanly in restricted sandboxes.
try:
    from heylook_llm.mlx_overlay import activate_all_overlays

    activate_all_overlays()
except Exception:
    pass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from heylook_llm.modality_detect import is_mistral5_params
from heylook_llm.models._primitives.loader import (
    install_model_weights,
    load_checkpoint_config,
    load_checkpoint_weights,
    skip_multimodal_module,
)
from heylook_llm.models.registry import (
    NATIVE_EMBEDDING_MODEL_TYPES,
    _instantiate_native_model,
    canonical_native_model_type,
    get_native_model_spec,
    load_drafter,
    load_model_and_processor,
    match_native_drafter_spec,
)


def _load_sibling_script(name: str):
    script_path = Path(__file__).resolve().parent / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load sibling script {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_QOPS = _load_sibling_script("_quant_ops.py")
REPACK_CHUNK_ELEMENTS = _QOPS.REPACK_CHUNK_ELEMENTS
OQE_BUILTIN_CALIBRATION_TEXTS = _QOPS.OQE_BUILTIN_CALIBRATION_TEXTS
pack_affine_codes_u32 = _QOPS.pack_affine_codes_u32
unpack_ct_int32 = _QOPS.unpack_ct_int32
parse_compressed_tensors_config = _QOPS.parse_compressed_tensors_config
is_compressed_tensors_config = _QOPS.is_compressed_tensors_config
convert_compressed_tensors = _QOPS.convert_compressed_tensors
repack_w4afp8_expert_int4 = _QOPS.repack_w4afp8_expert_int4
repack_q8_0_blocks = _QOPS.repack_q8_0_blocks
quantize_mxfp4_ceil_x = _QOPS.quantize_mxfp4_ceil_x
quantize_nvfp4_four_over_six = _QOPS.quantize_nvfp4_four_over_six
weighted_affine_quantize_oqe = _QOPS.weighted_affine_quantize_oqe
macac_flip_refine_affine = _QOPS.macac_flip_refine_affine
unify_fusion_group_specs = _QOPS.unify_fusion_group_specs
save_oqe_imatrix = _QOPS.save_oqe_imatrix
load_oqe_imatrix = _QOPS.load_oqe_imatrix
collect_oqe_calibration_stats = _QOPS.collect_oqe_calibration_stats
apply_offline_hadamard_rotation = _QOPS.apply_offline_hadamard_rotation

# Limit each FP32 QAT grid search chunk to ~16 MiB independent of layer shape.
_QAT_GROUPS_PER_CHUNK = 1 << 17
_QAT_GROUP_SIZE = 32
_QAT_BITS = 4
_QAT_GRID_SPEC: dict[str, Any] = {
    "group_size": _QAT_GROUP_SIZE,
    "bits": _QAT_BITS,
    "mode": "affine",
}

_SKIP_SIDECAR_SUFFIXES = (".safetensors", ".tmp", ".part", ".incomplete")
_SKIP_SIDECAR_NAMES = frozenset(
    {
        "config.json",
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
        ".DS_Store",
        ".gitattributes",
    }
)
_VISION_SHARD_PREFIXES = (
    "vision_tower.",
    "vision_model.",
    "vision_encoder.",
    "embed_vision.",
    "multi_modal_projector.",
    "patch_merger.",
    "vision_language_adapter.",
    "pre_mm_projector_norm.",
    "vl_connector.",
    "img_projector.",
    "aligner.",
)
_AUDIO_SHARD_PREFIXES = (
    "audio_tower.",
    "audio_model.",
    "embed_audio.",
)
_MTP_SHARD_PREFIXES = (
    "mtp.",
    "mtp_",
    "model.mtp.",
    "language_model.mtp.",
    "language_model.model.mtp.",
    "model.language_model.mtp.",
)
_LAYER_INDEX_RE = re.compile(r"\.layers\.(\d+)\.")

QUANT_RECIPES = (
    "uniform",
    "moe_8_4",
    "moe_8_5",
    "moe_8_6",
    "moe_8_4_down6",
    "4b_g64_body_8b_head",
    "drafter_4b_body_8b_head",
)

_SIBLING_FUSION_GROUPS: tuple[tuple[str, ...], ...] = (
    ("q_proj", "k_proj", "v_proj"),
    ("q_proj", "k_proj", "v_proj", "gate_proj"),
    ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
    ("gate_proj", "up_proj"),
)


def _tensor_nbytes(arr: mx.array) -> int:
    return int(arr.size) * int(arr.dtype.size)


def _save_safetensors_atomic(dst_path: Path, tensors: dict[str, mx.array]) -> int:
    tmp_path = dst_path.parent / f".tmp-{dst_path.name}"
    mx.save_safetensors(str(tmp_path), tensors)
    os.replace(tmp_path, dst_path)
    return int(dst_path.stat().st_size)


def _prepare_dst_dir(dst_dir: Path, *, overwrite: bool) -> None:
    if dst_dir.exists():
        existing = list(dst_dir.glob("*.safetensors"))
        if existing and not overwrite:
            raise FileExistsError(
                f"Destination {dst_dir} already has .safetensors files (pass --overwrite)."
            )
        if overwrite:
            for pattern in ("*.safetensors*", ".tmp-*.safetensors", "_shard_*.safetensors"):
                for stale in dst_dir.glob(pattern):
                    stale.unlink()
    dst_dir.mkdir(parents=True, exist_ok=True)


def copy_sidecar_files(src_dir: Path, dst_dir: Path) -> list[str]:
    """Copy tokenizer, template, processor, and metadata files verbatim.

    Never invokes ``processor.save_pretrained`` and skips ``.cache/`` or
    ``.incomplete`` download debris.
    """
    copied: list[str] = []
    for entry in sorted(src_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            if entry.name in ("__pycache__", ".cache"):
                continue
            dest = dst_dir / entry.name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(entry, dest)
            copied.append(f"{entry.name}/")
            continue
        if not entry.is_file():
            continue
        if entry.name in _SKIP_SIDECAR_NAMES or entry.name.endswith(_SKIP_SIDECAR_SUFFIXES):
            continue
        dst_file = dst_dir / entry.name
        dst_file.unlink(missing_ok=True)
        shutil.copy2(entry, dst_file)
        copied.append(entry.name)
    return copied


def is_qat_q4_0_unquantized_config(config: dict[str, Any]) -> bool:
    """Return True if config declares QAT ``q4_0`` training without weight quantization."""
    for section in (config, config.get("text_config")):
        if not isinstance(section, dict):
            continue
        qc = section.get("quantization_config")
        if (
            isinstance(qc, dict)
            and str(qc.get("quant_type") or "").lower() == "q4_0"
            and not qc.get("quant_method")
        ):
            return True
    return False


def is_compressed_tensors_int4_config(config: dict[str, Any]) -> bool:
    """Return True if config declares compressed-tensors symmetric int4 g32 weights."""
    qc = config.get("quantization_config")
    if not isinstance(qc, dict):
        return False
    if str(qc.get("quant_method") or "").lower() != "compressed-tensors":
        return False
    groups = qc.get("config_groups")
    if not isinstance(groups, dict):
        return False
    for group in groups.values():
        if not isinstance(group, dict):
            continue
        weights_cfg = group.get("weights")
        if not isinstance(weights_cfg, dict):
            continue
        if (
            int(weights_cfg.get("num_bits") or 0) == 4
            and bool(weights_cfg.get("symmetric", False))
            and int(weights_cfg.get("group_size") or 0) == 32
        ):
            return True
    return False


def is_expected_qat_decoder_proj(path: str) -> bool:
    """Whether ``path`` is a decoder projection expected to sit on the Q4_0 QAT grid.

    Multimodal encoders (vision/audio), routers, norms, scalars, and optional
    embeddings are excluded so QAT fail-closed guards do not false-fail.
    """
    if skip_multimodal_module(path):
        return False
    if path in ("pre_projection", "post_projection"):
        return True
    if path.endswith(("router.proj", "mlp.gate", "shared_expert_gate")):
        return False
    if ".self_attn." in path and path.endswith("_proj"):
        return True
    if ".linear_attn." in path and (
        ".in_proj_" in path or path.endswith(".out_proj")
    ):
        return True
    if any(
        seg in path
        for seg in (".mlp.", ".experts.", ".switch_glu.", ".switch_mlp.")
    ) and path.endswith("_proj"):
        return True
    return False


# ---------------------------------------------------------------------------
# Exact Q4_0 QAT grid recovery & compressed-tensors int4 g32 repacking
# ---------------------------------------------------------------------------


def _pack_q4_0_groups(
    groups: mx.array,
    *,
    scale_dtype: mx.Dtype = mx.bfloat16,
) -> Optional[tuple[mx.array, mx.array, mx.array]]:
    """Recover exact Q4_0 codes in ``[-8, 7]`` and least-squares scales per 32-group."""
    groups_f32 = groups.astype(mx.float32)
    amax = mx.abs(groups_f32).max(axis=-1, keepdims=True)
    is_zero = amax == 0
    amax_safe = mx.where(is_zero, mx.array(1.0, dtype=mx.float32), amax)

    # QAT learns each group's scale, so the largest magnitude in a group sits at
    # integer code k for some k in 1..8 (not always 8). Keep the largest step
    # amax / k putting every element within 1/16 step of an integer.
    step = mx.zeros_like(amax_safe)
    for k in range(8, 0, -1):
        r = groups_f32 * (float(k) / amax_safe)
        fits = mx.abs(r - mx.round(r)).max(axis=-1, keepdims=True) < (1.0 / 16.0)
        step = mx.where(fits, amax_safe / float(k), step)

    valid_steps = mx.where(is_zero, mx.array(True), step > 0)
    safe_step = mx.where(is_zero, mx.array(1.0, dtype=mx.float32), step)
    codes = mx.where(
        is_zero,
        mx.array(0.0, dtype=mx.float32),
        mx.round(groups_f32 / safe_step),
    )
    all_ok = mx.all(valid_steps) & (codes.min() >= -8.0) & (codes.max() <= 7.0)
    if not bool(all_ok.item()):
        return None

    # Refit FP32 scales by least squares to the BF16 checkpoint values.
    denom = mx.maximum(
        (codes * codes).sum(axis=-1, keepdims=True),
        mx.array(1.0, dtype=mx.float32),
    )
    scales_f32 = mx.where(
        is_zero,
        mx.array(0.0, dtype=mx.float32),
        (groups_f32 * codes).sum(axis=-1, keepdims=True) / denom,
    )

    # Pack eight 4-bit unsigned codes (code + 8 in 0..15) per uint32, low nibble first.
    q = (codes + 8.0).astype(mx.uint32).reshape(-1, 8)
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    w_q = (q << shifts).sum(axis=-1)

    scales = scales_f32.astype(scale_dtype)
    # Multiplying BF16/FP16 by -8.0 is an exact exponent shift (+3) + sign flip,
    # guaranteeing -bias / scale == 8.0 identically on every non-zero group.
    biases = (scales * mx.array(-8.0, dtype=scale_dtype)).astype(scale_dtype)
    return w_q, scales, biases


def q4_0_grid(
    weight: mx.array,
    *,
    scale_dtype: mx.Dtype = mx.bfloat16,
    groups_per_chunk: int = _QAT_GROUPS_PER_CHUNK,
) -> Optional[tuple[mx.array, mx.array, mx.array]]:
    """Return ``(w_q, scales, biases)`` if every 32-group sits on a Q4_0 grid, else ``None``."""
    if weight.ndim < 2 or not weight.size or int(weight.shape[-1]) % _QAT_GROUP_SIZE != 0:
        return None
    groups = weight.reshape(-1, _QAT_GROUP_SIZE)
    total_groups = int(groups.shape[0])
    chunks: list[tuple[mx.array, mx.array, mx.array]] = []
    for start in range(0, total_groups, groups_per_chunk):
        packed = _pack_q4_0_groups(
            groups[start : start + groups_per_chunk],
            scale_dtype=scale_dtype,
        )
        if packed is None:
            return None
        mx.eval(*packed)
        chunks.append(packed)

    w_parts, s_parts, b_parts = zip(*chunks)
    lead = weight.shape[:-1]
    k = int(weight.shape[-1])
    w_q = mx.concatenate(w_parts).reshape(*lead, k // 8)
    scales = mx.concatenate(s_parts).reshape(*lead, k // _QAT_GROUP_SIZE)
    biases = mx.concatenate(b_parts).reshape(*lead, k // _QAT_GROUP_SIZE)
    return w_q, scales, biases


def convert_compressed_tensors_int4(
    weights: dict[str, mx.array],
    *,
    scale_dtype: mx.Dtype = mx.bfloat16,
    raw_cfg: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, mx.array], set[str]]:
    """Backward-compatible wrapper around ``convert_compressed_tensors``."""
    out, repacked_specs = convert_compressed_tensors(
        weights, raw_cfg=raw_cfg, scale_dtype=scale_dtype
    )
    return out, set(repacked_specs)


def verify_q4_0_biases(
    scales: mx.array,
    biases: mx.array,
    *,
    max_groups: int = 8192,
    tol: float = 1e-4,
) -> tuple[int, float]:
    """Verify ``-bias / scale == 8.0`` across sampled non-zero groups."""
    s_flat = scales.reshape(-1)[:max_groups].astype(mx.float32)
    b_flat = biases.reshape(-1)[:max_groups].astype(mx.float32)
    mx.eval(s_flat, b_flat)
    nonzero = mx.abs(s_flat) > 0
    count = int(nonzero.sum().item())
    if count == 0:
        return 0, 0.0
    safe_s = mx.where(nonzero, s_flat, mx.array(1.0, dtype=mx.float32))
    err = mx.where(
        nonzero,
        mx.abs((-b_flat / safe_s) - 8.0),
        mx.array(0.0, dtype=mx.float32),
    )
    max_err = float(err.max().item())
    if max_err > tol:
        raise AssertionError(
            f"Q4_0 -bias/scale check failed: max_err={max_err:.6g} > tol={tol} "
            f"(checked {count} non-zero groups)."
        )
    return count, max_err


def verify_dequant_parity(
    ref_weight: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    bits: int,
    max_rows: int = 128,
    rtol: float = 2**-6,
    strict_allclose: bool = True,
) -> dict[str, float]:
    """Compare sampled rows of dequantized MLX weights against reference float weights.

    Note: ``scales`` are stored in ``bfloat16`` (7-bit mantissa, 1 ULP = ``2^-7``),
    so ``code * bf16(scale)`` vs ``bf16(code * scale_f32)`` can differ by slightly
    over 1 BF16 ULP (up to ~1.5 ULPs across opposite rounding boundaries); ``rtol=2^-6``
    (2 BF16 ULPs) plus ``cos >= 0.99995`` catches any off-grid shift immediately while
    allowing exact BF16 scale rounding.
    """
    if ref_weight.ndim == 3:
        n_exp = min(int(ref_weight.shape[0]), 4)
        n_rows = min(int(ref_weight.shape[1]), max_rows)
        ref = ref_weight[:n_exp, :n_rows].astype(mx.float32)
        q_sl = w_q[:n_exp, :n_rows]
        s_sl = scales[:n_exp, :n_rows].astype(mx.float32)
        b_sl = biases[:n_exp, :n_rows].astype(mx.float32)
    else:
        n_rows = min(int(ref_weight.shape[0]), max_rows)
        ref = ref_weight[:n_rows].astype(mx.float32)
        q_sl = w_q[:n_rows]
        s_sl = scales[:n_rows].astype(mx.float32)
        b_sl = biases[:n_rows].astype(mx.float32)

    got = mx.dequantize(q_sl, s_sl, b_sl, group_size=group_size, bits=bits)
    diff = mx.abs(got - ref)
    mae = float(diff.mean().item())
    max_abs = float(diff.max().item())
    ref_norm = float(mx.sqrt((ref * ref).sum()).item())
    got_norm = float(mx.sqrt((got * got).sum()).item())
    dot = float((ref * got).sum().item())
    cos = dot / max(ref_norm * got_norm, 1e-12)
    if strict_allclose and (
        cos < 0.99995 or not bool(mx.allclose(got, ref, rtol=rtol, atol=1e-6).item())
    ):
        raise AssertionError(
            f"Lossless dequant parity failed (rtol={rtol}): "
            f"cos={cos:.7f} mae={mae:.3e} max_abs={max_abs:.3e}"
        )
    return {"cos": cos, "mae": mae, "max_abs": max_abs}


# ---------------------------------------------------------------------------
# Fusion-safe recipes & sibling fusion-group validation
# ---------------------------------------------------------------------------


def build_recipe_predicate(
    recipe: str,
    *,
    bits: int,
    group_size: int,
    mode: str,
    model_predicate: Optional[Callable[..., Any]] = None,
) -> Callable[[str, nn.Module], Any]:
    """Build a fusion-safe quantization predicate for ``recipe``."""
    if recipe not in QUANT_RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}; expected one of {QUANT_RECIPES}.")
    if recipe == "drafter_4b_body_8b_head":
        recipe = "4b_g64_body_8b_head"

    default_spec = {"group_size": int(group_size), "bits": int(bits), "mode": str(mode)}

    def _call_model_pred(path: str, module: nn.Module) -> Any:
        if model_predicate is None:
            return True
        return model_predicate(path, module)

    def predicate(path: str, module: nn.Module) -> Any:
        if skip_multimodal_module(path):
            return False
        if not hasattr(module, "to_quantized"):
            return False

        if recipe == "4b_g64_body_8b_head":
            if path.endswith(("embed_tokens", "lm_head")):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return {"group_size": 64, "bits": 4, "mode": "affine"}

        if recipe in ("moe_8_4", "moe_8_5", "moe_8_6", "moe_8_4_down6"):
            is_routed = any(
                seg in path for seg in (".switch_mlp.", ".switch_glu.", ".experts.")
            )
            if not is_routed:
                base = _call_model_pred(path, module)
                if base is False:
                    return False
                if isinstance(base, dict) and "fallback_group_size" in base:
                    return {"group_size": 64, "bits": 8, "mode": "affine", **base}
                return {"group_size": 64, "bits": 8, "mode": "affine"}

            if recipe == "moe_8_4_down6":
                expert_bits = 6 if path.endswith(".down_proj") else 4
            else:
                expert_bits = int(recipe.rsplit("_", 1)[1])
            return {"group_size": int(group_size), "bits": expert_bits, "mode": "affine"}

        # Uniform recipe respects model_predicate overrides (e.g. router.proj -> 8-bit).
        base = _call_model_pred(path, module)
        if base is False:
            return False
        if isinstance(base, dict):
            return {**default_spec, **base}
        return dict(default_spec)

    return predicate


def validate_fusion_groups(module_quant_specs: dict[str, dict[str, Any]]) -> None:
    """Assert sibling projections fused at load time share identical quant specs."""
    by_parent: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for mod_path, spec in module_quant_specs.items():
        parent, _, leaf = mod_path.rpartition(".")
        by_parent[parent][leaf] = spec

    for parent, children in sorted(by_parent.items()):
        for group in _SIBLING_FUSION_GROUPS:
            present = [leaf for leaf in group if leaf in children]
            if len(present) < 2:
                continue
            first_key = (
                children[present[0]]["bits"],
                children[present[0]]["group_size"],
                children[present[0]]["mode"],
            )
            for leaf in present[1:]:
                cur_key = (
                    children[leaf]["bits"],
                    children[leaf]["group_size"],
                    children[leaf]["mode"],
                )
                if cur_key != first_key:
                    raise ValueError(
                        f"Sibling fusion mismatch under {parent!r}: "
                        f"{present[0]}={first_key} vs {leaf}={cur_key}. "
                        "Quantized siblings fused by fuse_quantized_linears must share "
                        "(bits, group_size, mode)."
                    )


# ---------------------------------------------------------------------------
# Registry instantiation & shard partitioning
# ---------------------------------------------------------------------------


def _instantiate_for_conversion(
    src_dir: Path,
    raw_cfg: dict[str, Any],
    *,
    skip_vision: bool = False,
    skip_audio: bool = False,
) -> tuple[nn.Module, bool, str]:
    """Instantiate a native model or drafter via ``models.registry`` without evaluating weights."""
    drafter_spec = match_native_drafter_spec(raw_cfg)
    if drafter_spec is not None:
        mod = importlib.import_module(f"heylook_llm.models.{drafter_spec.module}")
        cfg_cls = getattr(mod, drafter_spec.config_cls)
        model_cls = getattr(mod, drafter_spec.model_cls)
        cfg = cfg_cls.from_dict(raw_cfg)
        return model_cls(cfg), True, drafter_spec.model_types[0]

    mt = str(raw_cfg.get("model_type") or "").strip().lower()
    if mt in NATIVE_EMBEDDING_MODEL_TYPES:
        from heylook_llm.models.embedding_gemma2 import (
            EmbeddingGemma2Model,
            EmbeddingGemma2ModelConfig,
        )

        cfg = EmbeddingGemma2ModelConfig.from_dict(raw_cfg)
        return EmbeddingGemma2Model(cfg), False, mt

    canon_mt = canonical_native_model_type(mt)
    spec = get_native_model_spec(canon_mt) if canon_mt is not None else None
    if spec is None or canon_mt is None:
        raise ValueError(
            f"Unsupported model_type {mt!r} at {src_dir}. "
            "convert_mlx.py handles Heylook's native MLX families and drafters."
        )
    _cfg, model = _instantiate_native_model(
        spec,
        canon_mt,
        raw_cfg,
        src_dir,
        skip_audio=skip_audio,
        skip_vision=skip_vision,
    )
    return model, False, canon_mt


def _is_protected_module(model: nn.Module, mod_path: str) -> bool:
    if skip_multimodal_module(mod_path):
        return True
    # Gemma 4 E2B/E4B assistants with ordered embeddings slice embed_tokens.weight directly.
    if getattr(model, "masked_embedding", None) is not None and (
        mod_path.startswith("masked_embedding") or mod_path == "model.embed_tokens"
    ):
        return True
    # DFlash2 candidate selector codebooks and base_kernel must stay float.
    if mod_path.startswith("candidate_selector") or mod_path.endswith("base_kernel"):
        return True
    return False


def _shard_bucket(key: str) -> str:
    if key.startswith(_VISION_SHARD_PREFIXES):
        return "vision"
    if key.startswith(_AUDIO_SHARD_PREFIXES):
        return "audio"
    if key.startswith(_MTP_SHARD_PREFIXES):
        return "mtp"
    return "lm"


def _lm_sort_key(key: str) -> tuple[int, int, str]:
    """Order LM keys layer-contiguously so shards group decoder layers cleanly."""
    m = _LAYER_INDEX_RE.search(key)
    if m is not None:
        return (1, int(m.group(1)), key)
    if "embed_tokens" in key:
        return (0, 0, key)
    return (2, 0, key)


def _detect_auto_mode(src_dir: Path, raw_cfg: dict[str, Any]) -> str:
    params_path = src_dir / "params.json"
    if params_path.is_file():
        raw_params = json.loads(params_path.read_text(encoding="utf-8"))
        if is_mistral5_params(raw_params):
            return "mistral5"
    if (src_dir / "qat_quantization_spec.json").is_file():
        return "int4"
    if is_compressed_tensors_config(raw_cfg):
        return "ct"
    if is_qat_q4_0_unquantized_config(raw_cfg):
        return "qat"
    return "quantize"


def _infer_prequantized_spec(
    mod: Optional[nn.Module],
    w: mx.array,
    scales: mx.array,
    biases: Optional[mx.array],
    fallback_spec: dict[str, Any],
) -> dict[str, Any]:
    """Derive exact MLX ``(group_size, bits, mode)`` from a pre-quantized triplet."""
    if w.dtype == mx.uint32 and scales.dtype == mx.uint8 and biases is None:
        w_cols = int(w.shape[-1])
        s_cols = int(scales.shape[-1])
        if s_cols > 0:
            if (w_cols * 8) == s_cols * 32:
                return {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            if (w_cols * 8) == s_cols * 16:
                return {"group_size": 16, "bits": 4, "mode": "nvfp4"}
            if (w_cols * 4) == s_cols * 32:
                return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
    if w.dtype == mx.uint32 and biases is not None:
        in_dim: Optional[int] = None
        if mod is not None and hasattr(mod, "weight") and hasattr(mod.weight, "shape"):
            in_dim = int(mod.weight.shape[-1])
        if in_dim is not None and in_dim > 0:
            bits = (int(w.shape[-1]) * 32) // in_dim
            gs = in_dim // int(scales.shape[-1])
            if bits in (2, 3, 4, 5, 6, 8) and gs in (32, 64, 128):
                return {"group_size": gs, "bits": bits, "mode": "affine"}
    return dict(fallback_spec)


def _quantize_affine_chunked(
    w_in: mx.array,
    *,
    group_size: int,
    bits: int,
    scale_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array, mx.array]:
    """Chunked ``mx.quantize(..., mode='affine')`` bounding peak RAM on large tables."""
    if w_in.size <= REPACK_CHUNK_ELEMENTS or w_in.ndim != 2:
        w_q, scales, biases = mx.quantize(
            w_in, group_size=group_size, bits=bits, mode="affine"
        )
        return w_q, scales.astype(scale_dtype), biases.astype(scale_dtype)
    n_rows, in_dim = int(w_in.shape[0]), int(w_in.shape[1])
    rows_per_chunk = max(1, REPACK_CHUNK_ELEMENTS // max(in_dim, 1))
    w_parts: list[mx.array] = []
    s_parts: list[mx.array] = []
    b_parts: list[mx.array] = []
    for r0 in range(0, n_rows, rows_per_chunk):
        r1 = min(n_rows, r0 + rows_per_chunk)
        wq_c, sc_c, bi_c = mx.quantize(
            w_in[r0:r1], group_size=group_size, bits=bits, mode="affine"
        )
        sc_c = sc_c.astype(scale_dtype)
        bi_c = bi_c.astype(scale_dtype)
        mx.eval(wq_c, sc_c, bi_c)
        w_parts.append(wq_c)
        s_parts.append(sc_c)
        b_parts.append(bi_c)
    return (
        mx.concatenate(w_parts, axis=0),
        mx.concatenate(s_parts, axis=0),
        mx.concatenate(b_parts, axis=0),
    )


def _build_oqe_token_batches(
    src_dir: Path,
    raw_cfg: dict[str, Any],
    *,
    calib_file: Optional[Path] = None,
    calib_samples: int = 8,
    calib_seq_len: int = 128,
) -> list[mx.array]:
    """Build deterministic token ID batches ``[1, T]`` for oQe imatrix calibration."""
    texts: list[str] = []
    if calib_file is not None:
        raw_text = Path(calib_file).read_text(encoding="utf-8")
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("content") or obj.get("prompt")
                    if isinstance(txt, str) and txt.strip():
                        texts.append(txt.strip())
                        continue
                except json.JSONDecodeError:
                    pass
            texts.append(line)
    if not texts:
        texts = list(OQE_BUILTIN_CALIBRATION_TEXTS)

    has_tokenizer = (
        (src_dir / "tokenizer.json").is_file()
        or (src_dir / "tokenizer_config.json").is_file()
    )
    batches: list[mx.array] = []
    if has_tokenizer:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
            for txt in texts[: max(1, int(calib_samples))]:
                ids = tok.encode(txt)[: max(8, int(calib_seq_len))]
                if len(ids) >= 2:
                    batches.append(mx.array([ids], dtype=mx.int32))
        except Exception:
            batches = []

    if not batches:
        # Tokenizer-less synthetic checkpoints (e.g. unit tests): deterministic token IDs.
        tc = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
        vocab = max(16, int(tc.get("vocab_size") or 256))
        rng = np.random.default_rng(12345)
        n_batches = max(1, min(int(calib_samples), 4))
        seq_len = max(8, min(int(calib_seq_len), 32))
        for _ in range(n_batches):
            ids = rng.integers(1, vocab, size=(1, seq_len), dtype=np.int32)
            batches.append(mx.array(ids))
    return batches


def _resolve_quant_spec(
    raw_spec: dict[str, Any],
    input_dims: int,
) -> Optional[dict[str, Any]]:
    spec = dict(raw_spec)
    fallback_gs = spec.pop("fallback_group_size", None)
    gs = int(spec["group_size"])
    if input_dims % gs != 0:
        if fallback_gs is not None and input_dims % int(fallback_gs) == 0:
            spec["group_size"] = int(fallback_gs)
        else:
            return None
    return {
        "group_size": int(spec["group_size"]),
        "bits": int(spec["bits"]),
        "mode": str(spec.get("mode", "affine")),
    }


def _prepare_bundled_mtp_for_conversion(
    raw_mtp_weights: dict[str, mx.array],
    raw_cfg: dict[str, Any],
    canon_mt: str,
) -> tuple[dict[str, mx.array], dict[str, nn.Module]]:
    """Sanitize bundled ``mtp.*`` tensors and expose their modules for conversion."""
    text_cfg = dict(raw_cfg.get("text_config") or raw_cfg)
    if "model_type" not in text_cfg and raw_cfg.get("model_type"):
        text_cfg["model_type"] = raw_cfg["model_type"]
    if canon_mt in ("qwen3_5", "qwen3_5_moe"):
        from heylook_llm.models.qwen3_5.mtp import (
            Qwen3_5MTPConfig,
            Qwen3_5MTPDraftModel,
        )

        mtp_drafter: Any = Qwen3_5MTPDraftModel(
            Qwen3_5MTPConfig.from_dict(
                {"model_type": "qwen3_5_mtp", "text_config": text_cfg}
            )
        )
        sanitized = mtp_drafter.sanitize(raw_mtp_weights)
        out_weights = {f"language_model.mtp.{k}": v for k, v in sanitized.items()}
        out_mods = {
            f"language_model.mtp.{name}": mod
            for name, mod in mtp_drafter.named_modules()
            if name
        }
        return out_weights, out_mods
    if canon_mt == "qwen4":
        from heylook_llm.models._primitives.fp8 import convert_qwen4_fp8_weights
        from heylook_llm.models.qwen4.mtp import (
            Qwen4ExpMTPConfig,
            Qwen4ExpMTPDraftModel,
        )

        mtp_drafter = Qwen4ExpMTPDraftModel(
            Qwen4ExpMTPConfig.from_dict(
                {"model_type": "qwen4_exp_mtp", "text_config": text_cfg}
            )
        )
        fp8_clean = convert_qwen4_fp8_weights(raw_mtp_weights)
        sanitized = mtp_drafter.sanitize(fp8_clean)
        out_weights = {f"language_model.mtp.{k}": v for k, v in sanitized.items()}
        out_mods = {
            f"language_model.mtp.{name}": mod
            for name, mod in mtp_drafter.named_modules()
            if name
        }
        return out_weights, out_mods
    return dict(raw_mtp_weights), {}


def _build_quantization_config(
    module_specs: dict[str, dict[str, Any]],
    *,
    default_spec: dict[str, Any],
) -> dict[str, Any]:
    """Build compact MLX ``quantization`` dict with overrides only where differing."""
    out: dict[str, Any] = dict(default_spec)
    for mod_path in sorted(module_specs):
        spec = module_specs[mod_path]
        if spec != default_spec:
            out[mod_path] = dict(spec)
    return out


# ---------------------------------------------------------------------------
# Main conversion driver
# ---------------------------------------------------------------------------


def convert_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    mode: str = "auto",
    bits: int = 4,
    group_size: int = 64,
    quant_mode: str = "affine",
    recipe: str = "uniform",
    dtype: str = "bfloat16",
    max_shard_gb: float = 5.0,
    skip_vision: bool = False,
    skip_audio: bool = False,
    allow_rtn_on_qat: bool = False,
    external_ple: bool = False,
    mxfp4_scale: str = "ceil_x",
    nvfp4_scale: str = "4over6",
    nvfp4_dequant_fallback: bool = False,
    hadamard_rotate: bool = False,
    hadamard_block_size: Optional[int] = None,
    oqe_calib: bool = True,
    oqe_refine: bool = False,
    imatrix_path: Optional[Path] = None,
    calib_file: Optional[Path] = None,
    calib_samples: int = 8,
    calib_seq_len: int = 128,
    overwrite: bool = False,
    verify: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Convert, repack, or quantize a native MLX model or drafter checkpoint."""
    src_dir = Path(src_dir).expanduser().resolve()
    dst_dir = Path(dst_dir).expanduser().resolve()
    if src_dir == dst_dir:
        raise ValueError("Source and destination directories must differ.")
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    # Preserve raw JSON on disk (before load_checkpoint_config merges generation_config).
    raw_cfg_disk: dict[str, Any] = {}
    if (src_dir / "config.json").is_file():
        raw_cfg_disk = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))

    resolved_mode = _detect_auto_mode(src_dir, raw_cfg_disk) if mode == "auto" else mode
    if resolved_mode == "ct_int4":
        resolved_mode = "ct"

    # Delegate specialized lossless vendor packers cleanly to their canonical scripts.
    if resolved_mode == "mistral5":
        packer = _load_sibling_script("pack_mistral5.py")
        return packer.pack_mistral5_checkpoint(
            src_dir,
            dst_dir,
            max_shard_gb=max_shard_gb,
            overwrite=overwrite,
            verify=verify,
            verbose=verbose,
        )
    if resolved_mode == "int4":
        packer = _load_sibling_script("pack_muse_glimmer_int4.py")
        return packer.pack_int4_checkpoint(
            src_dir,
            dst_dir,
            dst_group_size=group_size if group_size in (64, 128) else 64,
            overwrite=overwrite,
            verify=verify,
        )

    if resolved_mode not in ("qat", "ct", "quantize", "oqe", "copy"):
        raise ValueError(f"Unsupported mode {resolved_mode!r}.")

    if (
        resolved_mode in ("quantize", "oqe")
        and is_qat_q4_0_unquantized_config(raw_cfg_disk)
        and not allow_rtn_on_qat
    ):
        raise ValueError(
            f"{src_dir.name} declares QAT q4_0 weights (quant_type='q4_0' without quant_method). "
            "Use --mode qat for lossless Q4_0 grid packing, or pass --allow-rtn-on-qat to override."
        )
    if resolved_mode == "oqe" and quant_mode != "affine":
        raise ValueError(
            f"--mode oqe produces native MLX affine weights only (got --quant-mode {quant_mode!r})."
        )
    if mxfp4_scale not in ("ceil_x", "mlx"):
        raise ValueError(f"Unsupported --mxfp4-scale {mxfp4_scale!r}; choose 'ceil_x' or 'mlx'.")
    if nvfp4_scale not in ("4over6", "mlx"):
        raise ValueError(f"Unsupported --nvfp4-scale {nvfp4_scale!r}; choose '4over6' or 'mlx'.")

    scale_dtype = getattr(mx, dtype)
    if scale_dtype not in (mx.bfloat16, mx.float16):
        raise ValueError(f"Unsupported --dtype {dtype!r}; choose 'bfloat16' or 'float16'.")
    if scale_dtype != mx.bfloat16 and verbose:
        print(
            "[convert_mlx] WARNING: scales/biases in float16 promote bfloat16 activations "
            "to float32 and bypass DensePrefillQuantizedLinear; bfloat16 is recommended."
        )

    t0 = time.perf_counter()
    raw_cfg = load_checkpoint_config(src_dir)
    model, is_drafter, canon_mt = _instantiate_for_conversion(
        src_dir,
        raw_cfg,
        skip_vision=skip_vision,
        skip_audio=skip_audio,
    )
    module_map: dict[str, nn.Module] = dict(model.named_modules())
    model_quant_predicate = getattr(model, "quant_predicate", None)
    model_cast_predicate = getattr(model, "cast_predicate", None) or (lambda _k: True)

    weights, _declared_keys = load_checkpoint_weights(src_dir)
    drafter_spec = match_native_drafter_spec(raw_cfg) if is_drafter else None
    if drafter_spec is not None and drafter_spec.convert_qwen4_fp8:
        from heylook_llm.models._primitives.fp8 import convert_qwen4_fp8_weights

        weights = convert_qwen4_fp8_weights(weights)

    ct_repacked_raw: dict[str, dict[str, Any]] = {}
    ct_parsed_cfg = parse_compressed_tensors_config(raw_cfg_disk) if resolved_mode == "ct" else None
    if resolved_mode == "ct":
        from heylook_llm.models._primitives.moe import SwitchLinear as NativeSwitchLinear

        switch_prefixes: set[str] = set()
        alias_fn = getattr(model, "quantization_path_aliases", None)
        for p, m in module_map.items():
            if isinstance(m, NativeSwitchLinear):
                switch_prefixes.add(p)
                if callable(alias_fn):
                    switch_prefixes.update(alias_fn(p))
        weights, ct_repacked_raw = convert_compressed_tensors(
            weights,
            raw_cfg=raw_cfg_disk or raw_cfg,
            scale_dtype=scale_dtype,
            allow_nvfp4_dequant_fallback=nvfp4_dequant_fallback,
            switch_linear_prefixes=switch_prefixes,
        )
        if not ct_repacked_raw and not nvfp4_dequant_fallback:
            raise ValueError(
                f"No compressed-tensors *.weight_packed keys found in {src_dir}."
            )

    # Extract raw bundled mtp.* weights BEFORE model.sanitize(weights) strips them
    # (Qwen 3.5 / 4 sanitize filters out mtp.* so it cannot affect base norm shifts).
    raw_mtp_weights: dict[str, mx.array] = {}
    if not is_drafter:
        for mk in [k for k in weights if _shard_bucket(k) == "mtp"]:
            raw_mtp_weights[mk] = weights.pop(mk)
    if raw_mtp_weights and hadamard_rotate:
        raise ValueError(
            "--hadamard-rotate cannot be combined with checkpoints carrying bundled "
            "MTP weights that share target embeddings/head."
        )

    weights = model.sanitize(weights)
    if raw_mtp_weights:
        mtp_weights_san, mtp_mods = _prepare_bundled_mtp_for_conversion(
            raw_mtp_weights, raw_cfg, canon_mt
        )
        for mk, mv in mtp_weights_san.items():
            weights.setdefault(mk, mv)
        module_map.update(mtp_mods)

    # Optional architecture-verified offline Hadamard rotation (zero runtime cost).
    hadamard_info: Optional[dict[str, Any]] = None
    cfg_updates: dict[str, Any] = {}
    if hadamard_rotate:
        if resolved_mode in ("qat", "ct"):
            raise ValueError(
                f"--hadamard-rotate cannot be combined with lossless repack mode {resolved_mode!r}."
            )
        weights, hadamard_info = apply_offline_hadamard_rotation(
            weights,
            raw_cfg,
            canon_model_type=canon_mt,
            block_size=hadamard_block_size,
        )
        cfg_updates = dict(hadamard_info.get("config_updates") or {})
        if cfg_updates:
            updated_cfg = copy.deepcopy(raw_cfg)
            for uk, uv in cfg_updates.items():
                updated_cfg[uk] = uv
                if isinstance(updated_cfg.get("text_config"), dict):
                    updated_cfg["text_config"][uk] = uv
            model, is_drafter, canon_mt = _instantiate_for_conversion(
                src_dir,
                updated_cfg,
                skip_vision=skip_vision,
                skip_audio=skip_audio,
            )
            module_map = dict(model.named_modules())
            model_quant_predicate = getattr(model, "quant_predicate", None)
            model_cast_predicate = getattr(model, "cast_predicate", None) or (lambda _k: True)
            raw_cfg = updated_cfg

    if resolved_mode == "qat":
        default_quant_spec = dict(_QAT_GRID_SPEC)
    elif resolved_mode == "ct":
        default_quant_spec = dict(_QAT_GRID_SPEC)
    elif resolved_mode in ("quantize", "oqe"):
        if recipe in ("4b_g64_body_8b_head", "drafter_4b_body_8b_head"):
            default_quant_spec = {"group_size": 64, "bits": 4, "mode": "affine"}
        elif recipe in ("moe_8_4", "moe_8_5", "moe_8_6", "moe_8_4_down6"):
            default_quant_spec = {"group_size": 64, "bits": 8, "mode": "affine"}
        else:
            default_quant_spec = {
                "group_size": int(group_size),
                "bits": int(bits),
                "mode": str(quant_mode),
            }
    else:
        default_quant_spec = {}

    recipe_pred = (
        build_recipe_predicate(
            recipe,
            bits=bits,
            group_size=group_size,
            mode=quant_mode,
            model_predicate=model_quant_predicate,
        )
        if resolved_mode in ("quantize", "oqe")
        else None
    )

    # Pre-plan quant specs and run optional oQe imatrix / Gram calibration.
    oqe_planned_specs: dict[str, dict[str, Any]] = {}
    oqe_imatrix: dict[str, mx.array] = {}
    oqe_grams: dict[str, mx.array] = {}
    oqe_stats: Optional[dict[str, Any]] = None
    if resolved_mode == "oqe":
        assert recipe_pred is not None
        for k, w in weights.items():
            if not k.endswith(".weight") or w.ndim < 2:
                continue
            mod_path = k[: -len(".weight")]
            mod = module_map.get(mod_path)
            if mod is None or not hasattr(mod, "to_quantized") or _is_protected_module(model, mod_path):
                continue
            raw_spec = recipe_pred(mod_path, mod)
            if not raw_spec:
                continue
            spec = _resolve_quant_spec(raw_spec, int(w.shape[-1]))
            if spec is not None:
                oqe_planned_specs[mod_path] = spec
        oqe_planned_specs = unify_fusion_group_specs(oqe_planned_specs)

        im_path = Path(imatrix_path).expanduser().resolve() if imatrix_path is not None else None
        if oqe_calib and im_path is not None and im_path.is_file() and not oqe_refine:
            oqe_imatrix = load_oqe_imatrix(im_path)
            oqe_stats = {
                "source": "cached_imatrix",
                "imatrix_modules": len(oqe_imatrix),
                "gram_modules": 0,
            }
        elif oqe_calib and oqe_planned_specs and not is_drafter:
            # Load sanitized float weights into model for exact activation calibration.
            model.load_weights(list(weights.items()), strict=False)
            mx.eval(model.parameters())
            token_batches = _build_oqe_token_batches(
                src_dir,
                raw_cfg,
                calib_file=calib_file,
                calib_samples=calib_samples,
                calib_seq_len=calib_seq_len,
            )
            oqe_imatrix, oqe_grams, oqe_stats = collect_oqe_calibration_stats(
                model,
                token_batches,
                target_modules=set(oqe_planned_specs),
                collect_gram=oqe_refine,
            )
            if im_path is not None and oqe_imatrix:
                save_oqe_imatrix(im_path, oqe_imatrix)
            mx.clear_cache()

    _prepare_dst_dir(dst_dir, overwrite=overwrite)
    max_shard_bytes = max(1, int(float(max_shard_gb) * (1 << 30)))

    # Partition keys into isolated vision/audio/mtp shards + layer-contiguous LM stream.
    vision_keys = sorted(k for k in weights if _shard_bucket(k) == "vision")
    audio_keys = sorted(k for k in weights if _shard_bucket(k) == "audio")
    mtp_keys = sorted(k for k in weights if _shard_bucket(k) == "mtp")
    lm_keys = sorted((k for k in weights if _shard_bucket(k) == "lm"), key=_lm_sort_key)

    # Identify pre-quantized modules already carrying `.scales` (e.g. ct).
    prequantized_mods = {
        k[: -len(".scales")] for k in weights if k.endswith(".scales")
    }

    counts: dict[str, int] = defaultdict(int)
    qat_on_grid_mods: list[str] = []
    qat_off_grid_mods: list[str] = []
    module_quant_specs: dict[str, dict[str, Any]] = {}
    weight_map: dict[str, str] = {}
    total_bytes = 0
    written_shards: list[tuple[str, str]] = []  # (kind, temp_or_final_name)
    verify_checked_projs = 0
    verify_max_bias_err = 0.0
    verify_min_cos = 1.0
    oqe_refined_mods = 0

    ct_is_sym_4b = (
        ct_parsed_cfg is not None
        and len(ct_parsed_cfg["groups"]) == 1
        and ct_parsed_cfg["groups"][0]["type"] == "int"
        and ct_parsed_cfg["groups"][0]["num_bits"] == 4
        and ct_parsed_cfg["groups"][0]["group_size"] == 32
        and ct_parsed_cfg["groups"][0]["symmetric"] is True
    )

    def _emit_fp(key: str, tensor: mx.array) -> dict[str, mx.array]:
        if mx.issubdtype(tensor.dtype, mx.floating) and model_cast_predicate(key):
            if tensor.dtype != scale_dtype:
                tensor = tensor.astype(scale_dtype)
        mx.eval(tensor)
        counts["kept_fp"] += 1
        return {key: tensor}

    def _process_key(key: str) -> dict[str, mx.array]:
        nonlocal verify_checked_projs, verify_max_bias_err, verify_min_cos, oqe_refined_mods
        if key not in weights:
            return {}
        if key.endswith((".scales", ".biases", ".global_scale")):
            parent_mod = key.rsplit(".", 1)[0]
            if parent_mod in prequantized_mods and f"{parent_mod}.weight" in weights:
                # Consumed together with its sibling `.weight` below.
                return {}
        w = weights.pop(key)

        # Pass through already-packed quantized triplets (e.g. ct).
        if key.endswith(".weight"):
            mod_path = key[: -len(".weight")]
            if mod_path in prequantized_mods:
                scales = weights.pop(f"{mod_path}.scales")
                biases = weights.pop(f"{mod_path}.biases", None)
                g_scale = weights.pop(f"{mod_path}.global_scale", None)
                inferred = _infer_prequantized_spec(
                    module_map.get(mod_path), w, scales, biases, default_quant_spec
                )
                if inferred["mode"] == "affine" and scales.dtype != scale_dtype and resolved_mode == "ct":
                    scales = scales.astype(scale_dtype)
                if biases is not None and biases.dtype != scale_dtype and resolved_mode == "ct":
                    biases = biases.astype(scale_dtype)
                to_eval = [w, scales]
                if biases is not None:
                    to_eval.append(biases)
                if g_scale is not None:
                    to_eval.append(g_scale)
                mx.eval(*to_eval)
                module_quant_specs[mod_path] = inferred
                counts["repacked"] += 1
                if (
                    verify
                    and resolved_mode == "ct"
                    and ct_is_sym_4b
                    and inferred == _QAT_GRID_SPEC
                    and is_expected_qat_decoder_proj(mod_path)
                    and biases is not None
                ):
                    _n, err = verify_q4_0_biases(scales, biases)
                    verify_checked_projs += 1
                    verify_max_bias_err = max(verify_max_bias_err, err)
                out_t = {key: w, f"{mod_path}.scales": scales}
                if biases is not None:
                    out_t[f"{mod_path}.biases"] = biases
                if g_scale is not None:
                    out_t[f"{mod_path}.global_scale"] = g_scale
                return out_t

        if resolved_mode in ("copy", "ct") or not key.endswith(".weight"):
            return _emit_fp(key, w)

        mod_path = key[: -len(".weight")]
        mod = module_map.get(mod_path)
        if mod is None or not hasattr(mod, "to_quantized") or _is_protected_module(model, mod_path):
            return _emit_fp(key, w)

        if w.ndim < 2:
            return _emit_fp(key, w)
        in_dims = int(w.shape[-1])

        if resolved_mode == "qat":
            # Honor explicit model_predicate overrides on non-QAT special layers
            # (e.g. Gemma 4 MoE router.proj -> 8-bit g64).
            mp_res = model_quant_predicate(mod_path, mod) if model_quant_predicate else True
            if mp_res is False:
                return _emit_fp(key, w)
            if isinstance(mp_res, dict) and not is_expected_qat_decoder_proj(mod_path):
                override = _resolve_quant_spec(
                    {"mode": "affine", **mp_res}, in_dims
                )
                if override is None:
                    return _emit_fp(key, w)
                w_in = w.astype(scale_dtype) if w.dtype != scale_dtype else w
                if override["mode"] == "affine":
                    w_q, scales, biases = _quantize_affine_chunked(
                        w_in,
                        group_size=override["group_size"],
                        bits=override["bits"],
                        scale_dtype=scale_dtype,
                    )
                else:
                    q_tuple = mx.quantize(
                        w_in,
                        group_size=override["group_size"],
                        bits=override["bits"],
                        mode=override["mode"],
                    )
                    w_q, scales = q_tuple[0], q_tuple[1]
                    biases = q_tuple[2].astype(scale_dtype) if len(q_tuple) > 2 else None
                if biases is not None:
                    mx.eval(w_q, scales, biases)
                else:
                    mx.eval(w_q, scales)
                module_quant_specs[mod_path] = override
                counts["quantized_override"] += 1
                qat_off_grid_mods.append(f"{mod_path} ({override['bits']}b g{override['group_size']} override)")
                out_t = {key: w_q, f"{mod_path}.scales": scales}
                if biases is not None:
                    out_t[f"{mod_path}.biases"] = biases
                return out_t

            packed = q4_0_grid(w, scale_dtype=scale_dtype)
            if packed is not None:
                w_q, scales, biases = packed
                mx.eval(w_q, scales, biases)
                module_quant_specs[mod_path] = dict(_QAT_GRID_SPEC)
                counts["qat_on_grid"] += 1
                qat_on_grid_mods.append(mod_path)
                if verify and (is_expected_qat_decoder_proj(mod_path) or mod_path.endswith("embed_tokens")):
                    _n, err = verify_q4_0_biases(scales, biases)
                    stats = verify_dequant_parity(
                        w,
                        w_q,
                        scales,
                        biases,
                        group_size=_QAT_GROUP_SIZE,
                        bits=_QAT_BITS,
                        strict_allclose=True,
                    )
                    verify_checked_projs += 1
                    verify_max_bias_err = max(verify_max_bias_err, err)
                    verify_min_cos = min(verify_min_cos, stats["cos"])
                return {
                    key: w_q,
                    f"{mod_path}.scales": scales,
                    f"{mod_path}.biases": biases,
                }

            # Off-grid handling: fail closed on expected QAT decoder projections!
            if is_expected_qat_decoder_proj(mod_path):
                raise ValueError(
                    f"QAT fail-closed guard: expected QAT decoder projection {mod_path!r} "
                    f"(shape={tuple(w.shape)}, dtype={w.dtype}) does not sit on a Q4_0 [-8, 7] g32 grid."
                )

            # Non-decoder quantizable tensor (e.g. off-grid embed_tokens / lm_head):
            # fall back cleanly to g32 4-bit affine and log it in the summary.
            fallback_spec = _resolve_quant_spec(dict(_QAT_GRID_SPEC), in_dims)
            if fallback_spec is None:
                qat_off_grid_mods.append(f"{mod_path} (kept fp, indivisible K={in_dims})")
                return _emit_fp(key, w)
            w_in = w.astype(scale_dtype) if w.dtype != scale_dtype else w
            w_q, scales, biases = _quantize_affine_chunked(
                w_in,
                group_size=fallback_spec["group_size"],
                bits=fallback_spec["bits"],
                scale_dtype=scale_dtype,
            )
            mx.eval(w_q, scales, biases)
            module_quant_specs[mod_path] = fallback_spec
            counts["quantized_fallback"] += 1
            qat_off_grid_mods.append(
                f"{mod_path} (off-grid -> affine {fallback_spec['bits']}b g{fallback_spec['group_size']})"
            )
            return {
                key: w_q,
                f"{mod_path}.scales": scales,
                f"{mod_path}.biases": biases,
            }

        if resolved_mode == "oqe":
            spec = oqe_planned_specs.get(mod_path)
            if spec is None:
                return _emit_fp(key, w)
            w_in = w.astype(scale_dtype) if w.dtype != scale_dtype else w
            imp = oqe_imatrix.get(mod_path)
            w_q, scales, biases = weighted_affine_quantize_oqe(
                w_in,
                group_size=spec["group_size"],
                bits=spec["bits"],
                importance=imp,
                scale_dtype=scale_dtype,
            )
            if oqe_refine and mod_path in oqe_grams:
                refined = macac_flip_refine_affine(
                    w_in,
                    w_q,
                    scales,
                    biases,
                    oqe_grams.pop(mod_path),
                    bits=spec["bits"],
                    group_size=spec["group_size"],
                )
                if refined is not None:
                    w_q, _before, _after = refined
                    oqe_refined_mods += 1
            mx.eval(w_q, scales, biases)
            module_quant_specs[mod_path] = spec
            counts["quantized_oqe"] += 1
            return {
                key: w_q,
                f"{mod_path}.scales": scales,
                f"{mod_path}.biases": biases,
            }

        # Standard fusion-safe quantization (--mode quantize).
        assert recipe_pred is not None
        raw_spec = recipe_pred(mod_path, mod)
        if not raw_spec:
            return _emit_fp(key, w)
        spec = _resolve_quant_spec(raw_spec, in_dims)
        if spec is None:
            return _emit_fp(key, w)
        w_in = w.astype(scale_dtype) if w.dtype != scale_dtype else w
        if spec["mode"] == "affine":
            w_q, scales, biases = _quantize_affine_chunked(
                w_in,
                group_size=spec["group_size"],
                bits=spec["bits"],
                scale_dtype=scale_dtype,
            )
        elif spec["mode"] == "mxfp4" and mxfp4_scale == "ceil_x":
            w_q, scales = quantize_mxfp4_ceil_x(w_in)
            biases = None
        elif spec["mode"] == "nvfp4" and nvfp4_scale == "4over6":
            w_q, scales = quantize_nvfp4_four_over_six(w_in)
            biases = None
        else:
            q_tuple = mx.quantize(
                w_in,
                group_size=spec["group_size"],
                bits=spec["bits"],
                mode=spec["mode"],
            )
            w_q, scales = q_tuple[0], q_tuple[1]
            biases = q_tuple[2].astype(scale_dtype) if len(q_tuple) > 2 else None
        if biases is not None:
            mx.eval(w_q, scales, biases)
        else:
            mx.eval(w_q, scales)
        module_quant_specs[mod_path] = spec
        counts["quantized"] += 1
        out_t = {key: w_q, f"{mod_path}.scales": scales}
        if biases is not None:
            out_t[f"{mod_path}.biases"] = biases
        return out_t

    # 1. Isolated vision shard (kept BF16 so skip_vision skips opening it).
    if vision_keys:
        vis_buf: dict[str, mx.array] = {}
        for k in vision_keys:
            vis_buf.update(_process_key(k))
        if vis_buf:
            nbytes = _save_safetensors_atomic(dst_dir / "model-vision.safetensors", vis_buf)
            total_bytes += nbytes
            for k in sorted(vis_buf):
                weight_map[k] = "model-vision.safetensors"
            written_shards.append(("vision", "model-vision.safetensors"))
            if verbose:
                print(
                    f"[convert_mlx] wrote model-vision.safetensors "
                    f"({len(vis_buf)} tensors, {nbytes / (1 << 20):.1f} MiB)"
                )
            del vis_buf
            mx.clear_cache()

    # 2. Isolated audio shard (when present).
    if audio_keys:
        aud_buf: dict[str, mx.array] = {}
        for k in audio_keys:
            aud_buf.update(_process_key(k))
        if aud_buf:
            nbytes = _save_safetensors_atomic(dst_dir / "model-audio.safetensors", aud_buf)
            total_bytes += nbytes
            for k in sorted(aud_buf):
                weight_map[k] = "model-audio.safetensors"
            written_shards.append(("audio", "model-audio.safetensors"))
            if verbose:
                print(
                    f"[convert_mlx] wrote model-audio.safetensors "
                    f"({len(aud_buf)} tensors, {nbytes / (1 << 20):.1f} MiB)"
                )
            del aud_buf
            mx.clear_cache()

    # 2b. Isolated bundled MTP shard (when present).
    if mtp_keys:
        mtp_buf: dict[str, mx.array] = {}
        for k in mtp_keys:
            mtp_buf.update(_process_key(k))
        if mtp_buf:
            nbytes = _save_safetensors_atomic(dst_dir / "model-mtp.safetensors", mtp_buf)
            total_bytes += nbytes
            for k in sorted(mtp_buf):
                weight_map[k] = "model-mtp.safetensors"
            written_shards.append(("mtp", "model-mtp.safetensors"))
            if verbose:
                print(
                    f"[convert_mlx] wrote model-mtp.safetensors "
                    f"({len(mtp_buf)} tensors, {nbytes / (1 << 20):.1f} MiB)"
                )
            del mtp_buf
            mx.clear_cache()

    # 3. Stream LM keys into bounded layer-contiguous shards.
    lm_buf: dict[str, mx.array] = {}
    lm_buf_bytes = 0
    lm_temp_shards: list[tuple[str, list[str]]] = []

    def _flush_lm_shard() -> None:
        nonlocal lm_buf, lm_buf_bytes, total_bytes
        if not lm_buf:
            return
        shard_idx = len(lm_temp_shards) + 1
        tmp_name = f"_shard_{shard_idx:05d}.safetensors"
        nbytes = _save_safetensors_atomic(dst_dir / tmp_name, lm_buf)
        total_bytes += nbytes
        keys = sorted(lm_buf)
        lm_temp_shards.append((tmp_name, keys))
        if verbose:
            print(
                f"[convert_mlx] flushed LM shard #{shard_idx} "
                f"({len(keys)} tensors, {nbytes / (1 << 30):.2f} GiB)"
            )
        lm_buf = {}
        lm_buf_bytes = 0
        mx.clear_cache()

    for k in lm_keys:
        emitted = _process_key(k)
        if not emitted:
            continue
        emitted_bytes = sum(_tensor_nbytes(v) for v in emitted.values())
        if lm_buf and (lm_buf_bytes + emitted_bytes > max_shard_bytes):
            _flush_lm_shard()
        lm_buf.update(emitted)
        lm_buf_bytes += emitted_bytes
    _flush_lm_shard()

    # Validate sibling fusion invariants across all quantized modules.
    if module_quant_specs:
        validate_fusion_groups(module_quant_specs)
        if resolved_mode == "ct":
            most_common = Counter(
                (s["group_size"], s["bits"], s["mode"])
                for s in module_quant_specs.values()
            ).most_common(1)[0][0]
            default_quant_spec = {
                "group_size": most_common[0],
                "bits": most_common[1],
                "mode": most_common[2],
            }

    # Finalize shard names cleanly.
    total_lm_shards = len(lm_temp_shards)
    single_file_model = total_lm_shards == 1 and not written_shards
    for idx, (tmp_name, keys) in enumerate(lm_temp_shards, start=1):
        final_name = (
            "model.safetensors"
            if single_file_model
            else f"model-{idx:05d}-of-{total_lm_shards:05d}.safetensors"
        )
        os.replace(dst_dir / tmp_name, dst_dir / final_name)
        for k in keys:
            weight_map[k] = final_name
        written_shards.append(("lm", final_name))

    if not single_file_model:
        index_payload = {
            "metadata": {"total_size": total_bytes},
            "weight_map": dict(sorted(weight_map.items())),
        }
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2) + "\n",
            encoding="utf-8",
        )

    # Write clean config.json with canonical quantization spec and zero source debris.
    out_cfg = copy.deepcopy(raw_cfg_disk) if raw_cfg_disk else copy.deepcopy(raw_cfg)
    out_cfg.pop("quantization", None)
    out_cfg.pop("quantization_config", None)
    if isinstance(out_cfg.get("text_config"), dict):
        out_cfg["text_config"].pop("quantization", None)
        out_cfg["text_config"].pop("quantization_config", None)
    for uk, uv in cfg_updates.items():
        out_cfg[uk] = uv
        if isinstance(out_cfg.get("text_config"), dict):
            out_cfg["text_config"][uk] = uv
    if module_quant_specs:
        q_block = _build_quantization_config(
            module_quant_specs,
            default_spec=default_quant_spec,
        )
        for vis_root in ("vision_tower", "visual"):
            if any(
                k.startswith(f"{vis_root}.") and k.endswith(".weight")
                for k in weight_map
            ) and not any(
                k == vis_root or k.startswith(f"{vis_root}.")
                for k in module_quant_specs
            ):
                q_block[vis_root] = False
        out_cfg["quantization"] = q_block
        out_cfg["quantization_config"] = copy.deepcopy(q_block)
    (dst_dir / "config.json").write_text(
        json.dumps(out_cfg, indent=2) + "\n",
        encoding="utf-8",
    )

    copied = copy_sidecar_files(src_dir, dst_dir)

    ple_manifest_path: Optional[str] = None
    if external_ple:
        from heylook_llm.models.qwen4.ple_storage import materialize_interleaved_ple_store

        manifest_out = dst_dir / "ple-q4.manifest.json"
        materialize_interleaved_ple_store(dst_dir, manifest_out)
        ple_manifest_path = str(manifest_out)

    # Post-write strict registry reload verification when --verify is requested.
    if verify:
        has_tokenizer = (
            (dst_dir / "tokenizer.json").is_file()
            or (dst_dir / "tokenizer_config.json").is_file()
            or (dst_dir / "tekken.json").is_file()
        )
        if is_drafter:
            _drafter, _kind = load_drafter(dst_dir, lazy=True)
            del _drafter
        elif has_tokenizer:
            _m, _p = load_model_and_processor(
                dst_dir,
                lazy=True,
                strict=True,
                skip_vision=skip_vision,
                skip_audio=skip_audio,
            )
            del _m, _p
        else:
            # Weight-only synthetic checkpoints (e.g. unit tests) still get
            # strict config + sanitize + quantize + load_weights validation.
            v_cfg = load_checkpoint_config(dst_dir)
            v_model, _v_is_drafter, _v_mt = _instantiate_for_conversion(
                dst_dir, v_cfg, skip_vision=skip_vision, skip_audio=skip_audio
            )
            v_weights, v_declared = load_checkpoint_weights(dst_dir)
            v_weights = v_model.sanitize(v_weights)
            install_model_weights(
                v_model,
                v_cfg,
                v_weights,
                dst_dir,
                lazy=True,
                strict=True,
                declared_keys=v_declared,
            )
            del v_model, v_weights
        if any(kind == "mtp" for kind, _name in written_shards):
            if canon_mt in ("qwen3_5", "qwen3_5_moe"):
                from heylook_llm.models.qwen3_5.mtp import load_bundled_qwen3_5_mtp

                _mtp = load_bundled_qwen3_5_mtp(dst_dir, lazy=True)
                del _mtp
            elif canon_mt == "qwen4":
                from heylook_llm.models.qwen4.mtp import load_bundled_qwen4_mtp

                _mtp = load_bundled_qwen4_mtp(dst_dir, lazy=True)
                del _mtp
        mx.clear_cache()

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[convert_mlx] DONE ({resolved_mode}, {canon_mt}, is_drafter={is_drafter}) "
            f"in {elapsed:.1f}s: {total_bytes / (1 << 30):.2f} GiB across "
            f"{len(written_shards)} shard(s) -> {dst_dir}"
        )
        print(f"  counts={dict(counts)}")
        if resolved_mode == "qat":
            print(
                f"  QAT summary: {len(qat_on_grid_mods)} on-grid Q4_0 modules, "
                f"{len(qat_off_grid_mods)} off-grid/override modules"
            )
            if qat_off_grid_mods:
                for item in qat_off_grid_mods[:12]:
                    print(f"    off-grid/override: {item}")
                if len(qat_off_grid_mods) > 12:
                    print(f"    ... (+{len(qat_off_grid_mods) - 12} more)")
        if resolved_mode == "oqe":
            print(f"  oQe summary: stats={oqe_stats} refined_mods={oqe_refined_mods}")
        if hadamard_info is not None:
            print(f"  Hadamard offline rotation: {hadamard_info}")
        if verify:
            print(
                f"  verify OK: strict registry reload passed | "
                f"checked_projs={verify_checked_projs} "
                f"max_bias_ratio_err={verify_max_bias_err:.3e} "
                f"min_cos={verify_min_cos:.7f}"
            )

    return {
        "mode": resolved_mode,
        "model_type": canon_mt,
        "is_drafter": is_drafter,
        "dst_dir": str(dst_dir),
        "shards": [name for _kind, name in written_shards],
        "total_bytes": total_bytes,
        "counts": dict(counts),
        "qat_on_grid": len(qat_on_grid_mods),
        "qat_off_grid": qat_off_grid_mods,
        "quantized_modules": len(module_quant_specs),
        "copied_sidecars": copied,
        "ple_manifest": ple_manifest_path,
        "hadamard": hadamard_info,
        "oqe": {**(oqe_stats or {}), "refined_mods": oqe_refined_mods}
        if resolved_mode == "oqe"
        else None,
        "verify": {
            "checked_projs": verify_checked_projs,
            "max_bias_ratio_err": verify_max_bias_err,
            "min_cos": verify_min_cos,
        }
        if verify
        else None,
        "elapsed_s": round(elapsed, 2),
    }


def configure_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Native pure-MLX converter, lossless vendor repacker, and quantizer."
    )
    parser.add_argument("src_dir", type=Path, help="Source Hugging Face checkpoint directory.")
    parser.add_argument("dst_dir", type=Path, help="Destination MLX checkpoint directory.")
    parser.add_argument(
        "--mode",
        choices=("auto", "qat", "ct", "ct_int4", "quantize", "oqe", "copy", "mistral5", "int4"),
        default="auto",
        help="Conversion mode (default: auto).",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=(2, 3, 4, 5, 6, 8),
        help="Target bit-width for --mode quantize/oqe (default: 4).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=64,
        choices=(32, 64, 128),
        help="Quantization group size (default: 64; qat always uses 32).",
    )
    parser.add_argument(
        "--quant-mode",
        choices=("affine", "mxfp4", "mxfp8", "nvfp4"),
        default="affine",
        help="MLX quantization format for --mode quantize (default: affine).",
    )
    parser.add_argument(
        "--recipe",
        choices=QUANT_RECIPES,
        default="uniform",
        help="Fusion-safe mixed-precision recipe for --mode quantize/oqe (default: uniform).",
    )
    parser.add_argument(
        "--mxfp4-scale",
        choices=("ceil_x", "mlx"),
        default="ceil_x",
        help="MXFP4 scale rule for --quant-mode mxfp4 (default: ceil_x UOS c=7.25).",
    )
    parser.add_argument(
        "--nvfp4-scale",
        choices=("4over6", "mlx"),
        default="4over6",
        help="NVFP4 scale rule for --quant-mode nvfp4 (default: 4over6).",
    )
    parser.add_argument(
        "--nvfp4-dequant-fallback",
        action="store_true",
        help="Dequantize CT/ModelOpt NVFP4 nn.Linear layers carrying non-unit global scale.",
    )
    parser.add_argument(
        "--hadamard-rotate",
        action="store_true",
        help="Apply architecture-verified offline Hadamard rotation (gemma4 R2 / qwen3_5 R1) before quantization.",
    )
    parser.add_argument(
        "--hadamard-block-size",
        type=int,
        default=None,
        help="Optional power-of-2 block size for --hadamard-rotate.",
    )
    parser.add_argument(
        "--no-calib",
        action="store_true",
        help="Run --mode oqe data-free (BF16-aware LSQ refit with uniform importance).",
    )
    parser.add_argument(
        "--oqe-refine",
        action="store_true",
        help="Enable MACaQ Flip-Refinement (shrunk-Gram code refinement) during --mode oqe.",
    )
    parser.add_argument(
        "--imatrix-path",
        type=Path,
        default=None,
        help="Save/reuse oQe imatrix safetensors cache at this path.",
    )
    parser.add_argument(
        "--calib-file",
        type=Path,
        default=None,
        help="Optional newline-delimited text or JSONL calibration file for --mode oqe.",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=8,
        help="Number of calibration samples for --mode oqe (default: 8).",
    )
    parser.add_argument(
        "--calib-seq-len",
        type=int,
        default=128,
        help="Max tokens per calibration sample for --mode oqe (default: 128).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16"),
        default="bfloat16",
        help="Float weight & scale/bias dtype (default: bfloat16).",
    )
    parser.add_argument(
        "--max-shard-gb",
        type=float,
        default=5.0,
        help="Maximum LM shard size in GiB (default: 5.0).",
    )
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Omit vision_tower / embed_vision weights.",
    )
    parser.add_argument(
        "--skip-audio",
        action="store_true",
        help="Omit audio_tower / embed_audio weights.",
    )
    parser.add_argument(
        "--allow-rtn-on-qat",
        action="store_true",
        help="Allow --mode quantize/oqe on checkpoints declaring quant_type='q4_0'.",
    )
    parser.add_argument(
        "--external-ple",
        action="store_true",
        help="Materialize interleaved Qwen 4 PLE mmap store after writing shards.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .safetensors files in dst_dir.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify Q4_0 -bias/scale == 8.0, dequant parity, and strict registry reload.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = configure_parser()
    args = parser.parse_args(argv)
    convert_checkpoint(
        args.src_dir,
        args.dst_dir,
        mode=args.mode,
        bits=args.bits,
        group_size=args.group_size,
        quant_mode=args.quant_mode,
        recipe=args.recipe,
        dtype=args.dtype,
        max_shard_gb=args.max_shard_gb,
        skip_vision=args.skip_vision,
        skip_audio=args.skip_audio,
        allow_rtn_on_qat=args.allow_rtn_on_qat,
        external_ple=args.external_ple,
        mxfp4_scale=args.mxfp4_scale,
        nvfp4_scale=args.nvfp4_scale,
        nvfp4_dequant_fallback=args.nvfp4_dequant_fallback,
        hadamard_rotate=args.hadamard_rotate,
        hadamard_block_size=args.hadamard_block_size,
        oqe_calib=not args.no_calib,
        oqe_refine=args.oqe_refine,
        imatrix_path=args.imatrix_path,
        calib_file=args.calib_file,
        calib_samples=args.calib_samples,
        calib_seq_len=args.calib_seq_len,
        overwrite=args.overwrite,
        verify=args.verify,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
