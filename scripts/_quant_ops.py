"""Pure-MLX quantization math, lossless vendor repackers, microscale observers,
oQe (imatrix + BF16-aware LSQ refit + MACaQ Flip-Refinement), and verified
offline Hadamard rotations for ``scripts/convert_mlx.py``.

Zero ``mlx_vlm`` or ``torch`` dependencies. All emitted quantized tensors
conform strictly to native MLX ``affine`` / ``mxfp4`` / ``mxfp8`` / ``nvfp4``
layouts (with ``bfloat16`` affine scales/biases by default so checkpoints stay
eligible for ``DensePrefillQuantizedLinear``, ``FusedQuantizedLinears``, and
``moe_kernels.py``).
"""

from __future__ import annotations

from collections import defaultdict
import functools
import math
import os
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Bounded repack/quantization chunk size (16M elements) for large vocab tables.
REPACK_CHUNK_ELEMENTS = 1 << 24

ENV_OQE_METAL = "HEYLOOK_OQE_METAL"


def _oqe_metal_enabled() -> bool:
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return False
    try:
        from heylook_llm.models._primitives.capabilities import env_enabled

        return env_enabled(ENV_OQE_METAL, default=True)
    except Exception:
        raw = os.environ.get(ENV_OQE_METAL)
        if raw is None:
            return True
        return raw.strip().lower() not in ("0", "off", "false", "no", "disabled")

# MXFP4 / NVFP4 constants (OCP MX & MLX fp_quantized.h).
_MXFP4_GROUP_SIZE = 32
_MXFP4_CEIL_X_DIVISOR = 7.25  # arXiv:2607.24377 Universal Optimal Scaling
_MXFP4_CEIL_X_EPS = 9.6e-7
_MXFP_NAN_BYTE = 255
_NVFP4_GROUP_SIZE = 16
_NVFP4_E4M3_MAX = 448.0
_NVFP4_E2M1_MAX = 6.0
_NVFP4_GLOBAL_SCALE_NORM = _NVFP4_E4M3_MAX * _NVFP4_E2M1_MAX  # 2688.0

# E2M1 positive magnitudes in ascending code order (indices 0..7; sign bit is 8).
_E2M1_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between consecutive E2M1 magnitudes (tie-to-even handled explicitly).
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

# oQe weighted LSQ refit & MACaQ Flip-Refinement constants (arXiv:2611.10649).
_LSQ_ROUNDS = 5
_LSQ_START_FACTORS = (0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15)
_OQE_CLIP_FACTORS = (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25)
_OQE_REFINE_SHRINK = 3.0
_OQE_REFINE_SWEEPS = 4
_OQE_REFINE_PASSES = 2
_OQE_REFINE_CHUNK_ELEMS = 1 << 25
_OQE_REFINE_PANEL_COLS = 1024

# Deterministic diverse offline calibration corpus (chat, code, JSON tools,
# reasoning, multilingual). Zero network download required.
OQE_BUILTIN_CALIBRATION_TEXTS: tuple[str, ...] = (
    (
        "Explain the tradeoffs between grouped-query attention, sliding-window "
        "attention, and linear recurrent state-space layers for long-context "
        "autoregressive inference on unified-memory Apple Silicon."
    ),
    (
        "```python\n"
        "def binary_search_left(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n"
        "```\n"
        "Prove loop termination and analyze the worst-case number of comparisons."
    ),
    (
        '{"tool_call": {"name": "search_inventory", "arguments": {"sku": '
        '"SKU-4091-B", "warehouse": "us-west-2", "include_backorders": true, '
        '"limit": 25}}}\n'
        "Summarize the API schema constraints and edge cases for pagination."
    ),
    (
        "Let A be a symmetric positive definite n x n matrix with eigenvalues "
        "0 < lambda_1 <= ... <= lambda_n. Show that adding c * diag(A) for c > 0 "
        "preserves positive definiteness and bounds the condition number of the "
        "preconditioned Hessian used in blockwise coordinate descent."
    ),
    (
        "SQL query optimization: compare a hash join against a merge join when "
        "the build side fits in L2 cache and the probe side streams sequentially "
        "from NVMe with predicate pushdown on timestamp partitions."
    ),
    (
        "Multilingual technical note — Francais: La quantification affine par "
        "groupes de 64 reduit la bande passante memoire sans modifier l'architecture. "
        "Deutsch: Eine exakte Rekonstruktion bewahrt die Gewichtsverteilung. "
        "日本語: グループ量子化と重要度行列により精度劣化を抑えます。"
        "Espanol: La calibracion con matriz de importancia protege los canales criticos."
    ),
    (
        "In a distributed speculative decoding pipeline, draft latency scales "
        "linearly with block depth while target verification latency exhibits step "
        "discontinuities when attention threadgroups exceed hardware occupancy limits. "
        "Derive the break-even acceptance rate for increasing block size from k to k+1."
    ),
    (
        "Write a concise incident postmortem covering root cause, blast radius, "
        "detection latency, rollback trigger, and deterministic regression tests "
        "for a cache key collision during prefix reuse."
    ),
)

_SIBLING_FUSION_GROUPS: tuple[tuple[str, ...], ...] = (
    ("q_proj", "k_proj", "v_proj"),
    ("q_proj", "k_proj", "v_proj", "gate_proj"),
    ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
    ("gate_proj", "up_proj"),
)


# ---------------------------------------------------------------------------
# Bit-packing / unpacking for MLX affine & compressed-tensors WNA16
# ---------------------------------------------------------------------------


def pack_affine_codes_u32(codes: mx.array, bits: int) -> mx.array:
    """Pack integer codes in ``[0, 2**bits - 1]`` into MLX ``uint32`` layout.

    Matches ``mx.quantize(..., mode="affine")`` bit-for-bit across
    ``bits in (2, 3, 4, 5, 6, 8)``. Chunks large tables to bound peak RAM.
    """
    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError(f"Unsupported MLX affine bit width: {bits}")
    orig = tuple(int(d) for d in codes.shape)
    k = orig[-1]
    if (k * bits) % 32 != 0:
        raise ValueError(
            f"Last dim {k} * bits {bits} must be divisible by 32 for MLX affine packing."
        )
    flat = codes.reshape(-1, k)
    n_rows = int(flat.shape[0])
    rows_per_chunk = max(1, REPACK_CHUNK_ELEMENTS // max(k, 1))
    packed_cols = (k * bits) // 32

    def _pack_chunk(chunk_u32: mx.array) -> mx.array:
        if bits in (2, 4, 8):
            el_per_int = 32 // bits
            shifts = mx.arange(0, 32, bits, dtype=mx.uint32)
            grouped = chunk_u32.reshape(chunk_u32.shape[0], -1, el_per_int)
            return mx.sum(mx.left_shift(grouped, shifts), axis=-1)
        bit_idx = mx.arange(bits, dtype=mx.uint32)
        bit_vals = mx.bitwise_and(mx.right_shift(chunk_u32[..., None], bit_idx), 1)
        bit_vals = bit_vals.reshape(chunk_u32.shape[0], -1, 32)
        shifts = mx.arange(32, dtype=mx.uint32)
        return mx.sum(mx.left_shift(bit_vals, shifts), axis=-1)

    if n_rows <= rows_per_chunk:
        packed = _pack_chunk(flat.astype(mx.uint32))
    else:
        parts: list[mx.array] = []
        for r0 in range(0, n_rows, rows_per_chunk):
            part = _pack_chunk(flat[r0 : min(n_rows, r0 + rows_per_chunk)].astype(mx.uint32))
            mx.eval(part)
            parts.append(part)
        packed = mx.concatenate(parts, axis=0)
    return packed.reshape(*orig[:-1], packed_cols)


def unpack_affine_codes_f32(
    packed: mx.array, *, bits: int, group_size: int, in_dim: int
) -> mx.array:
    """Unpack MLX affine ``uint32`` weights into float32 integer codes ``[0, 2**bits - 1]``."""
    flat = packed.reshape(-1, int(packed.shape[-1]))
    ones = mx.ones((int(flat.shape[0]), in_dim // group_size), dtype=mx.float32)
    zeros = mx.zeros_like(ones)
    codes = mx.dequantize(flat, ones, zeros, group_size=group_size, bits=bits)
    return codes.reshape(*packed.shape[:-1], in_dim)


def unpack_ct_int32(
    packed: mx.array,
    num_bits: int,
    target_dim: int,
    *,
    packed_dim: int = 1,
) -> mx.array:
    """Unpack ``compressed-tensors`` ``pack_to_int32`` tensor to ``uint32`` codes.

    Only ``num_bits in (2, 4, 8)`` divide 32-bit words cleanly without word-boundary
    straddling. Upstream ``compressed-tensors`` and ``vllm`` disagree on ``3/5/6``-bit
    ``pack-quantized`` layouts, so those bit widths fail closed.
    """
    if num_bits in (3, 5, 6):
        raise ValueError(
            f"Unsupported compressed-tensors pack-quantized num_bits={num_bits}: "
            "3/5/6-bit int32 striding is unverified against upstream compressed-tensors "
            "(only 2/4/8-bit divide 32-bit words cleanly)."
        )
    if num_bits not in (2, 4, 8):
        raise ValueError(f"Unsupported compressed-tensors num_bits={num_bits}.")
    if packed.dtype not in (mx.int32, mx.uint32):
        raise ValueError(
            f"Expected int32/uint32 packed tensor, got {packed.dtype} {tuple(packed.shape)}."
        )
    if packed_dim not in (0, 1) or packed.ndim != 2:
        raise ValueError(
            f"Expected 2D packed tensor with packed_dim in (0, 1), got ndim={packed.ndim} packed_dim={packed_dim}."
        )
    pack_factor = 32 // num_bits
    mask = mx.array((1 << num_bits) - 1, dtype=mx.uint32)
    shifts = mx.arange(0, pack_factor * num_bits, num_bits, dtype=mx.uint32)
    u32 = packed.view(mx.uint32) if packed.dtype == mx.int32 else packed
    if packed_dim == 1:
        unpacked = mx.bitwise_and(mx.right_shift(u32[..., None], shifts), mask)
        unpacked = unpacked.reshape(int(u32.shape[0]), int(u32.shape[1]) * pack_factor)
        return unpacked[:, :target_dim]
    # packed_dim == 0: transpose -> unpack along last dim -> transpose back.
    u32_t = mx.transpose(u32, (1, 0))
    unpacked_t = mx.bitwise_and(mx.right_shift(u32_t[..., None], shifts), mask)
    unpacked_t = unpacked_t.reshape(int(u32_t.shape[0]), int(u32_t.shape[1]) * pack_factor)
    return mx.transpose(unpacked_t[:, :target_dim], (1, 0))


# ---------------------------------------------------------------------------
# Compressed-tensors, w4afp8, and ModelOpt Q8_0 lossless repackers
# ---------------------------------------------------------------------------


def parse_compressed_tensors_config(config: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Extract normalized metadata from a ``compressed-tensors`` ``config.json``."""
    qc = config.get("quantization_config")
    if not isinstance(qc, dict):
        return None
    if str(qc.get("quant_method") or "").lower() != "compressed-tensors":
        return None
    groups_raw = qc.get("config_groups")
    groups: list[dict[str, Any]] = []
    if isinstance(groups_raw, dict):
        for gname, gcfg in groups_raw.items():
            if not isinstance(gcfg, dict):
                continue
            wcfg = gcfg.get("weights")
            if not isinstance(wcfg, dict):
                continue
            groups.append(
                {
                    "name": gname,
                    "targets": list(gcfg.get("targets") or ()),
                    "num_bits": int(wcfg.get("num_bits") or 0),
                    "type": str(wcfg.get("type") or "int").lower(),
                    "symmetric": wcfg.get("symmetric"),
                    "strategy": str(wcfg.get("strategy") or "group").lower(),
                    "group_size": (
                        int(wcfg["group_size"])
                        if wcfg.get("group_size") is not None
                        else None
                    ),
                }
            )
    return {
        "format": str(qc.get("format") or "").lower(),
        "groups": groups,
        "ignore": list(qc.get("ignore") or ()),
    }


def is_compressed_tensors_config(config: dict[str, Any]) -> bool:
    """Return True if ``config`` declares a lossless-repackable compressed-tensors scheme."""
    parsed = parse_compressed_tensors_config(config)
    if parsed is None:
        return False
    fmt = parsed["format"]
    if fmt in (
        "pack-quantized",
        "mxfp4-pack-quantized",
        "nvfp4-pack-quantized",
        "mxfp8-quantized",
    ):
        return True
    for g in parsed["groups"]:
        nb = g["num_bits"]
        wt = g["type"]
        gs = g["group_size"]
        if wt == "int" and nb in (2, 3, 4, 5, 6, 8) and gs in (32, 64, 128):
            return True
        if wt == "float" and (
            (nb == 4 and gs in (16, 32)) or (nb == 8 and gs == 32)
        ):
            return True
    return False


def _validate_mx_scales_no_nan(scales_u8: mx.array, prefix: str) -> None:
    """OCP MX spec: raw byte 255 is the NaN sentinel (detect before float cast)."""
    if scales_u8.dtype != mx.uint8:
        raise ValueError(
            f"Expected uint8 E8M0 scales on {prefix!r}, got {scales_u8.dtype}."
        )
    has_nan = bool(mx.any(scales_u8 == mx.array(_MXFP_NAN_BYTE, dtype=mx.uint8)).item())
    if has_nan:
        raise ValueError(
            f"Invalid OCP MX scale byte 255 (NaN sentinel) found on {prefix!r}."
        )


def _match_ct_weight_group(
    parsed_cfg: Optional[dict[str, Any]],
    w_packed: mx.array,
    w_scale: mx.array,
    w_shape: Optional[mx.array],
    w_zp: Optional[mx.array],
    w_global_scale: Optional[mx.array],
) -> dict[str, Any]:
    """Resolve exact (type, num_bits, group_size, symmetric) for one CT tensor."""
    if parsed_cfg is not None and len(parsed_cfg["groups"]) == 1:
        g = dict(parsed_cfg["groups"][0])
        return g

    # Infer from tensor dtypes & shapes when config_groups is absent or multi-group.
    if w_packed.dtype == mx.uint8 and w_scale.dtype == mx.uint8:
        _n_rows, p_cols = int(w_packed.shape[0]), int(w_packed.shape[1])
        s_cols = int(w_scale.shape[1])
        if w_global_scale is not None or (s_cols > 0 and (p_cols * 2) // s_cols == 16):
            return {
                "type": "float",
                "num_bits": 4,
                "group_size": 16,
                "symmetric": True,
                "strategy": "tensor_group",
            }
        if s_cols > 0 and (p_cols * 2) // s_cols == 32:
            return {
                "type": "float",
                "num_bits": 4,
                "group_size": 32,
                "symmetric": True,
                "strategy": "group",
            }
        if s_cols > 0 and p_cols // s_cols == 32:
            return {
                "type": "float",
                "num_bits": 8,
                "group_size": 32,
                "symmetric": True,
                "strategy": "group",
            }

    if w_packed.dtype in (mx.int32, mx.uint32):
        _n_rows, p_cols = int(w_packed.shape[0]), int(w_packed.shape[1])
        if w_shape is not None:
            mx.eval(w_shape)
            declared = tuple(int(x) for x in w_shape.tolist())
            in_cols = declared[1]
        else:
            in_cols = p_cols * 8  # default 4-bit when shape metadata omitted
        s_cols = int(w_scale.shape[1])
        gs = in_cols // s_cols if s_cols > 0 and in_cols % s_cols == 0 else 0
        # Match against config_groups if multiple groups exist.
        if parsed_cfg is not None:
            for g in parsed_cfg["groups"]:
                if g["type"] == "int" and g["num_bits"] in (2, 4, 8):
                    pf = 32 // g["num_bits"]
                    if math.ceil(in_cols / pf) == p_cols and (
                        g["group_size"] in (None, gs)
                    ):
                        out = dict(g)
                        out["group_size"] = gs
                        return out
                if g["type"] == "int" and g["num_bits"] in (3, 5, 6):
                    raise ValueError(
                        f"Unsupported compressed-tensors pack-quantized num_bits={g['num_bits']}: "
                        "3/5/6-bit int32 striding is unverified (only 2/4/8-bit divide 32-bit words cleanly)."
                    )
        # Infer bits from p_cols vs in_cols (2/4/8-bit only; 3/5/6-bit fail closed).
        for cand_bits in (4, 8, 2):
            if math.ceil(in_cols / (32 // cand_bits)) == p_cols:
                return {
                    "type": "int",
                    "num_bits": cand_bits,
                    "group_size": gs,
                    "symmetric": None if w_zp is not None else True,
                    "strategy": "group",
                }

    raise ValueError(
        f"Cannot resolve compressed-tensors scheme from weight_packed={w_packed.dtype} "
        f"{tuple(w_packed.shape)} and weight_scale={w_scale.dtype} {tuple(w_scale.shape)}."
    )


def convert_compressed_tensors(
    weights: dict[str, mx.array],
    raw_cfg: Optional[dict[str, Any]] = None,
    *,
    scale_dtype: mx.Dtype = mx.bfloat16,
    allow_nvfp4_dequant_fallback: bool = False,
    switch_linear_prefixes: Optional[set[str]] = None,
) -> tuple[dict[str, mx.array], dict[str, dict[str, Any]]]:
    """Losslessly repack ``compressed-tensors`` checkpoints into native MLX layouts.

    Supports:
    - ``pack-quantized`` WNA16 (``bits in {2, 4, 8}``, ``group_size in
      {32, 64, 128}``, symmetric AND asymmetric packed ``weight_zero_point``).
      Fails closed on unverified ``3/5/6``-bit striding and on ambiguous
      unpacked ``weight_zero_point == 0`` when ``symmetric: true`` is not declared.
    - ``mxfp4-pack-quantized`` (E2M1 ``uint8`` -> ``uint32`` + E8M0 ``g32``,
      with raw-byte ``255`` NaN check).
    - ``mxfp8-quantized`` (FP8 ``uint8`` -> ``uint32`` + E8M0 ``g32``).
    - ``nvfp4-pack-quantized`` (E2M1 ``uint8`` -> ``uint32`` + E4M3 ``g16`` +
      ``weight_global_scale`` divisor ``1/scale`` or ModelOpt ``weight_scale_2``
      multiplier; fails closed on non-unit global scale for plain ``nn.Linear``
      unless ``allow_nvfp4_dequant_fallback=True``, and fails closed when
      ``_SIBLING_FUSION_GROUPS`` siblings carry divergent NVFP4 global scales).

    Returns ``(new_weights, per_prefix_mlx_quant_specs)``.
    """
    parsed_cfg = (
        parse_compressed_tensors_config(raw_cfg) if isinstance(raw_cfg, dict) else None
    )
    out = dict(weights)
    repacked_specs: dict[str, dict[str, Any]] = {}
    nvfp4_inv_scales: dict[str, float] = {}
    switch_prefixes = switch_linear_prefixes or set()

    # Drop unused W4A4/W8A8 activation calibration scales cleanly.
    for act_key in [
        k for k in out if k.endswith((".input_scale", ".input_global_scale"))
    ]:
        out.pop(act_key)

    packed_keys = [k for k in out if k.endswith(".weight_packed")]
    for packed_key in packed_keys:
        prefix = packed_key[: -len(".weight_packed")]
        scale_key = f"{prefix}.weight_scale"
        shape_key = f"{prefix}.weight_shape"
        zp_key = f"{prefix}.weight_zero_point"
        gs_key = f"{prefix}.weight_global_scale"
        s2_key = f"{prefix}.weight_scale_2"
        if scale_key not in out:
            raise ValueError(
                f"Compressed-tensors tensor {packed_key!r} is missing sibling {scale_key!r}."
            )
        w_packed = out.pop(packed_key)
        w_scale = out.pop(scale_key)
        w_shape = out.pop(shape_key, None)
        w_zp = out.pop(zp_key, None)
        w_global_scale = out.pop(gs_key, None)
        w_scale_2 = out.pop(s2_key, None)

        g = _match_ct_weight_group(
            parsed_cfg, w_packed, w_scale, w_shape, w_zp, w_global_scale or w_scale_2
        )
        wtype = g["type"]
        nb = int(g["num_bits"])
        gs = int(g["group_size"] or 0)
        symmetric = g.get("symmetric")

        # --- Float microscale formats (MXFP4, MXFP8, NVFP4) ---
        if wtype == "float":
            if nb == 4 and gs == _MXFP4_GROUP_SIZE:
                _validate_mx_scales_no_nan(w_scale, prefix)
                if w_packed.dtype != mx.uint8 or int(w_packed.shape[-1]) % 4 != 0:
                    raise ValueError(
                        f"Expected uint8 MXFP4 weight_packed with cols % 4 == 0 on {prefix!r}, "
                        f"got {w_packed.dtype} {tuple(w_packed.shape)}."
                    )
                out[f"{prefix}.weight"] = w_packed.view(mx.uint32)
                out[f"{prefix}.scales"] = w_scale
                repacked_specs[prefix] = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
                continue

            if nb == 8 and gs == _MXFP4_GROUP_SIZE:
                _validate_mx_scales_no_nan(w_scale, prefix)
                if w_packed.dtype != mx.uint8 or int(w_packed.shape[-1]) % 4 != 0:
                    raise ValueError(
                        f"Expected uint8 MXFP8 weight_packed with cols % 4 == 0 on {prefix!r}, "
                        f"got {w_packed.dtype} {tuple(w_packed.shape)}."
                    )
                out[f"{prefix}.weight"] = w_packed.view(mx.uint32)
                out[f"{prefix}.scales"] = w_scale
                repacked_specs[prefix] = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
                continue

            if nb == 4 and gs == _NVFP4_GROUP_SIZE:
                if w_packed.dtype != mx.uint8 or int(w_packed.shape[-1]) % 4 != 0:
                    raise ValueError(
                        f"Expected uint8 NVFP4 weight_packed with cols % 4 == 0 on {prefix!r}, "
                        f"got {w_packed.dtype} {tuple(w_packed.shape)}."
                    )
                if w_scale.dtype != mx.uint8:
                    w_scale = w_scale.view(mx.uint8)
                # Resolve global decode multiplier:
                # - CT weight_global_scale is stored as a DIVISOR (1 / inv_scale).
                # - ModelOpt weight_scale_2 is stored as a MULTIPLIER (inv_scale).
                inv_scale: Optional[mx.array] = None
                if w_global_scale is not None:
                    gs_f32 = w_global_scale.astype(mx.float32)
                    if bool(mx.any(gs_f32 <= 0).item()):
                        raise ValueError(
                            f"Non-positive weight_global_scale on NVFP4 {prefix!r}."
                        )
                    inv_scale = 1.0 / gs_f32
                elif w_scale_2 is not None:
                    inv_scale = w_scale_2.astype(mx.float32)

                w_u32 = w_packed.view(mx.uint32)
                is_unit = inv_scale is None or bool(
                    mx.all(mx.abs(inv_scale - 1.0) < 1e-6).item()
                )
                if is_unit:
                    out[f"{prefix}.weight"] = w_u32
                    out[f"{prefix}.scales"] = w_scale
                    repacked_specs[prefix] = {
                        "group_size": 16,
                        "bits": 4,
                        "mode": "nvfp4",
                    }
                    nvfp4_inv_scales[prefix] = 1.0
                    continue
                if prefix in switch_prefixes:
                    # QuantizedSwitchLinear supports per-expert global_scale = inv * 2688.
                    assert inv_scale is not None
                    out[f"{prefix}.weight"] = w_u32
                    out[f"{prefix}.scales"] = w_scale
                    out[f"{prefix}.global_scale"] = (
                        inv_scale * _NVFP4_GLOBAL_SCALE_NORM
                    ).astype(mx.float32)
                    repacked_specs[prefix] = {
                        "group_size": 16,
                        "bits": 4,
                        "mode": "nvfp4",
                    }
                    if inv_scale.size == 1:
                        nvfp4_inv_scales[prefix] = float(inv_scale.reshape(-1)[0].item())
                    continue
                if allow_nvfp4_dequant_fallback:
                    assert inv_scale is not None
                    deq = mx.dequantize(
                        w_u32, w_scale, group_size=16, bits=4, mode="nvfp4"
                    ).astype(mx.float32)
                    out[f"{prefix}.weight"] = (deq * inv_scale).astype(scale_dtype)
                    continue
                raise ValueError(
                    f"NVFP4 module {prefix!r} carries a non-unit global scale "
                    f"(inv_scale={float(inv_scale.reshape(-1)[0].item()):.6g}), which "
                    "MLX nn.QuantizedLinear does not apply. Pass "
                    "--nvfp4-dequant-fallback to dequantize such layers cleanly."
                )

            raise ValueError(
                f"Unsupported compressed-tensors float scheme on {prefix!r}: "
                f"bits={nb}, group_size={gs}."
            )

        # --- Integer pack-quantized WNA16 -> MLX affine ---
        if nb in (3, 5, 6):
            raise ValueError(
                f"Unsupported compressed-tensors pack-quantized num_bits={nb} on {prefix!r}: "
                "3/5/6-bit int32 striding is unverified against upstream compressed-tensors "
                "(only 2/4/8-bit divide 32-bit words cleanly)."
            )
        if nb not in (2, 4, 8):
            raise ValueError(
                f"Unsupported compressed-tensors integer bit width {nb} on {prefix!r} "
                "(pack-quantized repacking supports 2, 4, 8)."
            )
        if gs not in (32, 64, 128):
            raise ValueError(
                f"Unsupported group_size={gs} on {prefix!r} (MLX affine supports 32, 64, 128)."
            )
        if w_packed.ndim != 2 or w_packed.dtype not in (mx.int32, mx.uint32):
            raise ValueError(
                f"Expected 2D int32/uint32 weight_packed for {prefix!r}, "
                f"got {w_packed.dtype} {tuple(w_packed.shape)}."
            )

        n_rows, packed_cols = int(w_packed.shape[0]), int(w_packed.shape[1])
        pack_factor = 32 // nb
        if w_shape is not None:
            mx.eval(w_shape)
            declared = tuple(int(x) for x in w_shape.tolist())
            if declared[0] != n_rows or math.ceil(declared[1] / pack_factor) != packed_cols:
                raise ValueError(
                    f"Compressed-tensors weight_shape {declared} on {prefix!r} "
                    f"does not match packed shape ({n_rows}, {packed_cols}) for {nb}-bit."
                )
            in_cols = declared[1]
        else:
            in_cols = packed_cols * pack_factor

        expected_groups = in_cols // gs
        if in_cols % gs != 0 or tuple(int(d) for d in w_scale.shape) != (n_rows, expected_groups):
            raise ValueError(
                f"Expected weight_scale shape ({n_rows}, {expected_groups}) for {prefix!r}, "
                f"got {tuple(w_scale.shape)}."
            )

        offset = float(1 << (nb - 1))
        scales = w_scale.astype(scale_dtype)
        scales_f32 = scales.astype(mx.float32)

        if w_zp is None:
            if symmetric is False:
                raise ValueError(
                    f"Asymmetric compressed-tensors module {prefix!r} is missing weight_zero_point."
                )
            biases = (scales * mx.array(-offset, dtype=scale_dtype)).astype(scale_dtype)
        else:
            packed_zp_rows = math.ceil(n_rows / pack_factor)
            zp_shape = tuple(int(d) for d in w_zp.shape)
            if (
                w_zp.ndim == 2
                and w_zp.dtype in (mx.int32, mx.uint32)
                and zp_shape == (packed_zp_rows, expected_groups)
                and zp_shape != (n_rows, expected_groups)
            ):
                # Standard CT asymmetric packed zero-point along packed_dim=0.
                # Both weight_packed and weight_zero_point share CT's +offset shift,
                # so (w_u - zp_u) == (w_signed - zp_signed) algebraically.
                zp_u = unpack_ct_int32(w_zp, nb, n_rows, packed_dim=0).astype(mx.float32)
                biases = (-zp_u * scales_f32).astype(scale_dtype)
            elif zp_shape == (n_rows, expected_groups) or w_zp.size == 1:
                zp_f32 = w_zp.astype(mx.float32)
                all_offset = bool(mx.all(zp_f32 == offset).item())
                all_zero = bool(mx.all(zp_f32 == 0.0).item())
                if all_offset:
                    biases = (scales * mx.array(-offset, dtype=scale_dtype)).astype(scale_dtype)
                elif all_zero:
                    if symmetric is True:
                        # Exporter wrote pre-pack signed zero_point=0 on a symmetric
                        # uintNb{offset} packed tensor.
                        biases = (scales * mx.array(-offset, dtype=scale_dtype)).astype(
                            scale_dtype
                        )
                    else:
                        raise ValueError(
                            f"Ambiguous unpacked weight_zero_point == 0 on {prefix!r} "
                            "without symmetric=True in quantization_config; refusing to "
                            "guess between unsigned zero-point 0 and signed two's-complement."
                        )
                elif symmetric is False:
                    zp_min = float(mx.min(zp_f32).item())
                    zp_max = float(mx.max(zp_f32).item())
                    if zp_min < 0.0:
                        # Signed zero-point in [-offset, offset - 1] paired with +offset packed codes.
                        zp_u = zp_f32 + offset
                    elif zp_max <= float((1 << nb) - 1):
                        zp_u = zp_f32
                    else:
                        raise ValueError(
                            f"Out-of-range weight_zero_point [{zp_min}, {zp_max}] for {nb}-bit on {prefix!r}."
                        )
                    biases = (-zp_u * scales_f32).astype(scale_dtype)
                else:
                    raise ValueError(
                        f"Non-symmetric weight_zero_point on {prefix!r} with symmetric={symmetric!r}."
                    )
            else:
                raise ValueError(
                    f"Unsupported weight_zero_point shape {zp_shape} dtype {w_zp.dtype} on {prefix!r}."
                )

        if nb in (2, 4, 8):
            w_u32 = w_packed.view(mx.uint32) if w_packed.dtype == mx.int32 else w_packed
        else:
            codes_u32 = unpack_ct_int32(w_packed, nb, in_cols, packed_dim=1)
            w_u32 = pack_affine_codes_u32(codes_u32, nb)

        out[f"{prefix}.weight"] = w_u32
        out[f"{prefix}.scales"] = scales
        out[f"{prefix}.biases"] = biases
        repacked_specs[prefix] = {"group_size": gs, "bits": nb, "mode": "affine"}

    if nvfp4_inv_scales:
        by_parent: dict[str, dict[str, float]] = defaultdict(dict)
        for prefix, inv_val in nvfp4_inv_scales.items():
            if "." in prefix:
                parent, leaf = prefix.rsplit(".", 1)
                by_parent[parent][leaf] = inv_val
        for parent, children in sorted(by_parent.items()):
            for group in _SIBLING_FUSION_GROUPS:
                present = [leaf for leaf in group if leaf in children]
                if len(present) < 2:
                    continue
                first_leaf = present[0]
                first_scale = children[first_leaf]
                for leaf in present[1:]:
                    if not math.isclose(
                        children[leaf], first_scale, rel_tol=1e-5, abs_tol=1e-6
                    ):
                        raise ValueError(
                            f"Divergent NVFP4 global scale across sibling fusion group under "
                            f"{parent!r}: {first_leaf}={first_scale:.6g} vs "
                            f"{leaf}={children[leaf]:.6g}. Pass --nvfp4-dequant-fallback "
                            "to dequantize these layers cleanly before fusion."
                        )

    return out, repacked_specs


def repack_w4afp8_expert_int4(
    w_i8: mx.array,
    scale_inv: mx.array,
    *,
    scale_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Losslessly repack signed INT4-in-int8 (2/byte, ``w4afp8``) to MLX affine 4-bit.

    XOR with ``0x88`` adds ``8 mod 16`` to both nibbles simultaneously, mapping
    signed two's-complement ``[-8, 7]`` to unsigned ``uint4b8`` ``[0, 15]``.
    """
    if w_i8.dtype != mx.int8 or int(w_i8.shape[-1]) % 4 != 0:
        raise ValueError(
            f"Expected int8 tensor with last dim % 4 == 0, got {w_i8.dtype} {tuple(w_i8.shape)}."
        )
    w_u32 = mx.bitwise_xor(w_i8.view(mx.uint8), mx.array(0x88, dtype=mx.uint8)).view(
        mx.uint32
    )
    scales = scale_inv.astype(scale_dtype)
    biases = (scales * mx.array(-8.0, dtype=scale_dtype)).astype(scale_dtype)
    return w_u32, scales, biases


def repack_q8_0_blocks(
    blocks_u8: mx.array,
    *,
    scale_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Losslessly repack ``Q8_0`` ``(..., K // 32, 34)`` uint8 blocks to MLX affine 8-bit g32."""
    if blocks_u8.dtype != mx.uint8 or blocks_u8.ndim < 2 or int(blocks_u8.shape[-1]) != 34:
        raise ValueError(
            f"Expected uint8 Q8_0 blocks of shape (..., n_blocks, 34), "
            f"got {blocks_u8.dtype} {tuple(blocks_u8.shape)}."
        )
    lead = blocks_u8.shape[:-2]
    n_blocks = int(blocks_u8.shape[-2])
    flat = blocks_u8.reshape(-1, n_blocks, 34)
    # First 2 bytes: IEEE float16 block scale; remaining 32 bytes: signed int8 codes.
    d_f16 = mx.contiguous(flat[..., :2]).view(mx.float16).reshape(*lead, n_blocks)
    q_u8 = mx.bitwise_xor(
        mx.contiguous(flat[..., 2:]), mx.array(0x80, dtype=mx.uint8)
    )
    w_u32 = q_u8.reshape(*lead, n_blocks * 32).view(mx.uint32)
    scales = d_f16.astype(scale_dtype)
    biases = (scales * mx.array(-128.0, dtype=scale_dtype)).astype(scale_dtype)
    return w_u32, scales, biases


# ---------------------------------------------------------------------------
# Data-free microscale upgrades: MXFP4 ceil_x & NVFP4 Four-Over-Six
# ---------------------------------------------------------------------------


def _quantize_to_e2m1_nibbles(scaled_f32: mx.array) -> mx.array:
    """Round float32 values to E2M1 4-bit codes ``0..15`` (tie-to-even)."""
    sign = (scaled_f32 < 0).astype(mx.uint8) << 3
    a = mx.abs(scaled_f32)
    # Tie-to-even boundaries for {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    # even indices: 0 (0.0), 2 (1.0), 4 (2.0), 6 (4.0) -> strict '>' wins ties for even!
    # odd indices:  1 (0.5), 3 (1.5), 5 (3.0), 7 (6.0) -> '>=' pushes tie to even!
    idx = mx.zeros(a.shape, dtype=mx.uint8)
    idx = mx.where(a > 0.25, mx.array(1, dtype=mx.uint8), idx)
    idx = mx.where(a >= 0.75, mx.array(2, dtype=mx.uint8), idx)
    idx = mx.where(a > 1.25, mx.array(3, dtype=mx.uint8), idx)
    idx = mx.where(a >= 1.75, mx.array(4, dtype=mx.uint8), idx)
    idx = mx.where(a > 2.5, mx.array(5, dtype=mx.uint8), idx)
    idx = mx.where(a >= 3.5, mx.array(6, dtype=mx.uint8), idx)
    idx = mx.where(a > 5.0, mx.array(7, dtype=mx.uint8), idx)
    return mx.bitwise_or(sign, idx)


def _pack_e2m1_nibbles_u32(nibbles_u8: mx.array) -> mx.array:
    """Pack even/odd E2M1 nibbles (2/byte LSB-first) into MLX ``uint32``."""
    lead = nibbles_u8.shape[:-1]
    k = int(nibbles_u8.shape[-1])
    if k % 8 != 0:
        raise ValueError(f"E2M1 last dim {k} must be divisible by 8.")
    pairs = nibbles_u8.reshape(*lead, k // 2, 2)
    packed_u8 = mx.bitwise_or(pairs[..., 0], mx.left_shift(pairs[..., 1], 4))
    return mx.contiguous(packed_u8).view(mx.uint32)


def quantize_mxfp4_ceil_x(weight: mx.array) -> tuple[mx.array, mx.array]:
    """Single-pass data-free MXFP4 quantization using Universal Optimal Scaling (``c=7.25``).

    Follows ``coderef/llm-compressor/src/llmcompressor/observers/ceil_x.py``
    (arXiv:2607.24377): ``shared_exp = ceil(log2(absmax / 7.25 + 9.6e-7))``
    computed deliberately in ``bfloat16`` so borderline exponents round cleanly.
    Emits exact MLX ``mode="mxfp4"`` ``(weight_u32, scales_e8m0_u8)``.
    """
    orig = tuple(int(d) for d in weight.shape)
    k = orig[-1]
    if k % _MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"MXFP4 requires last dim divisible by 32, got {k}.")
    grouped = weight.reshape(-1, k // _MXFP4_GROUP_SIZE, _MXFP4_GROUP_SIZE)
    absmax_bf16 = mx.abs(grouped.astype(mx.bfloat16)).max(axis=-1, keepdims=True)
    is_zero = absmax_bf16 == 0

    log2_in = (
        absmax_bf16 / mx.array(_MXFP4_CEIL_X_DIVISOR, dtype=mx.bfloat16)
        + mx.array(_MXFP4_CEIL_X_EPS, dtype=mx.bfloat16)
    )
    shared_exp = mx.ceil(mx.log2(log2_in)).astype(mx.float32)
    shared_exp = mx.clip(shared_exp, -127.0, 127.0)

    e8m0 = mx.where(
        is_zero,
        mx.array(0, dtype=mx.uint8),
        (shared_exp + 127.0).astype(mx.uint8),
    )
    inv_scale = mx.where(
        is_zero,
        mx.array(0.0, dtype=mx.float32),
        mx.power(mx.array(2.0, dtype=mx.float32), -shared_exp),
    )
    scaled = grouped.astype(mx.float32) * inv_scale
    nibbles = _quantize_to_e2m1_nibbles(scaled).reshape(*orig)
    w_u32 = _pack_e2m1_nibbles_u32(nibbles)
    scales_u8 = e8m0.reshape(*orig[:-1], k // _MXFP4_GROUP_SIZE)
    return w_u32, scales_u8


def _float32_to_fp8_e4m3_u8(x: mx.array) -> mx.array:
    """Round non-negative float32 values into IEEE FP8 E4M3FN ``uint8`` bytes."""
    # Exact round-to-nearest-even via MLX's native FP8 conversion when available,
    # with pure-numpy/MLX fallback.
    if hasattr(mx, "to_fp8"):
        return mx.to_fp8(mx.clip(x, 0.0, _NVFP4_E4M3_MAX))
    # Pure float32 -> E4M3FN byte encoder (non-negative, clamped to [0, 448]).
    x_np = np.clip(np.asarray(x.astype(mx.float32)), 0.0, _NVFP4_E4M3_MAX)
    # Build 127-entry positive E4M3FN LUT (codes 0..126; 127 is NaN in E4M3FN).
    lut = _e4m3fn_positive_lut()
    idx = np.searchsorted(lut, x_np, side="left")
    idx = np.clip(idx, 0, len(lut) - 1)
    prev = np.maximum(idx - 1, 0)
    d_hi = np.abs(lut[idx] - x_np)
    d_lo = np.abs(x_np - lut[prev])
    # Tie-to-even on code index.
    choose_prev = (d_lo < d_hi) | ((d_lo == d_hi) & ((prev & 1) == 0))
    codes = np.where(choose_prev, prev, idx).astype(np.uint8)
    return mx.array(codes)


@functools.cache
def _e4m3fn_positive_lut() -> np.ndarray:
    vals = np.zeros(127, dtype=np.float32)
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        if exp == 0:
            vals[code] = (man / 8.0) * (2.0**-6)
        else:
            vals[code] = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return vals


def quantize_nvfp4_four_over_six(
    weight: mx.array,
    *,
    metric: str = "mse",
) -> tuple[mx.array, mx.array]:
    """Per-16-group Four-Over-Six NVFP4 weight quantization (``mode="nvfp4"``).

    Compares E2M1 block ceiling ``6.0`` (standard) against ``4.0`` (finer
    step size for interior weights, clamping outliers to ``±6``) using exact
    MLX ``mx.dequantize(..., mode="nvfp4")`` reconstruction error per group.
    """
    if metric not in ("mse", "mae"):
        raise ValueError(f"Unsupported metric {metric!r}; choose 'mse' or 'mae'.")
    orig = tuple(int(d) for d in weight.shape)
    k = orig[-1]
    if k % _NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"NVFP4 requires last dim divisible by 16, got {k}.")

    w_f32 = weight.astype(mx.float32)
    grouped = w_f32.reshape(-1, k // _NVFP4_GROUP_SIZE, _NVFP4_GROUP_SIZE)
    absmax = mx.abs(grouped).max(axis=-1, keepdims=True)
    is_zero = absmax == 0

    # Candidate 6.0: MLX native quantize(..., mode="nvfp4") as baseline.
    w6_u32, s6_u8 = mx.quantize(
        weight.astype(mx.bfloat16) if weight.dtype == mx.float32 else weight,
        group_size=_NVFP4_GROUP_SIZE,
        bits=4,
        mode="nvfp4",
    )
    deq6 = mx.dequantize(
        w6_u32, s6_u8, group_size=_NVFP4_GROUP_SIZE, bits=4, mode="nvfp4"
    ).astype(mx.float32)

    # Candidate 4.0: scale = absmax / 4.0 quantized to FP8 E4M3.
    s4_raw = mx.where(is_zero, mx.array(0.0, dtype=mx.float32), absmax / 4.0)
    s4_u8 = _float32_to_fp8_e4m3_u8(s4_raw.reshape(*orig[:-1], k // _NVFP4_GROUP_SIZE))
    # Decode exact E4M3 float values via LUT so encoding matches MLX dequantize.
    lut_mx = mx.array(_e4m3fn_positive_lut())
    s4_f32 = lut_mx[mx.minimum(s4_u8.astype(mx.int32), 126)].reshape(absmax.shape)
    inv_s4 = mx.where(s4_f32 > 0, 1.0 / mx.maximum(s4_f32, 1e-12), 0.0)
    nib4 = _quantize_to_e2m1_nibbles(grouped * inv_s4).reshape(*orig)
    w4_u32 = _pack_e2m1_nibbles_u32(nib4)
    deq4 = mx.dequantize(
        w4_u32, s4_u8, group_size=_NVFP4_GROUP_SIZE, bits=4, mode="nvfp4"
    ).astype(mx.float32)

    diff6 = (deq6 - w_f32).reshape(grouped.shape)
    diff4 = (deq4 - w_f32).reshape(grouped.shape)
    if metric == "mse":
        err6 = mx.sum(diff6 * diff6, axis=-1)
        err4 = mx.sum(diff4 * diff4, axis=-1)
    else:
        err6 = mx.sum(mx.abs(diff6), axis=-1)
        err4 = mx.sum(mx.abs(diff4), axis=-1)

    take4 = err4 < err6  # shape: (-1, k // 16)
    s_best = mx.where(
        take4.reshape(s6_u8.shape),
        s4_u8,
        s6_u8,
    )
    # 16 elements = 2 uint32 words per group for 4-bit.
    take4_w = mx.repeat(take4, 2, axis=-1).reshape(w6_u32.shape)
    w_best = mx.where(take4_w, w4_u32, w6_u32)
    return w_best, s_best


# ---------------------------------------------------------------------------
# Native Pure-MLX oQe: weighted LSQ refit + MACaQ Flip-Refinement + imatrix
# ---------------------------------------------------------------------------


def _affine_minmax_params(grouped_f32: mx.array, bits: int) -> tuple[mx.array, mx.array]:
    """Exact-zero-preserving affine min-max initializer (matches MLX affine)."""
    n_bins = mx.array((1 << bits) - 1, dtype=mx.float32)
    eps = mx.array(1e-7, dtype=mx.float32)
    zero = mx.array(0.0, dtype=mx.float32)
    w_max = mx.max(grouped_f32, axis=-1, keepdims=True)
    w_min = mx.min(grouped_f32, axis=-1, keepdims=True)
    mask = mx.abs(w_min) > mx.abs(w_max)
    scales = mx.maximum((w_max - w_min) / n_bins, eps)
    scales = mx.where(mask, scales, -scales)
    edge = mx.where(mask, w_min, w_max)
    q0 = mx.round(edge / scales)
    scales = mx.where(q0 != zero, edge / q0, scales)
    biases = mx.where(q0 == zero, zero, edge)
    return scales, biases


def _weighted_lsq_refit_mlx(
    grouped: mx.array,
    imp: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    scale_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """BF16/FP16-aware alternating weighted least-squares refit (pure MLX)."""
    n_bins = mx.array((1 << bits) - 1, dtype=mx.float32)
    tiny = mx.array(1e-7, dtype=mx.float32)

    def _stored(x: mx.array) -> mx.array:
        return x.astype(scale_dtype).astype(mx.float32)

    def _fit(s: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
        safe_s = mx.where(mx.abs(s) > 0.0, s, tiny)
        codes = mx.clip(mx.round((grouped - b) / safe_s), 0.0, n_bins)
        err = mx.sum(imp * (grouped - (codes * s + b)) ** 2, axis=-1, keepdims=True)
        return codes, err

    total = mx.sum(imp, axis=-1, keepdims=True)
    sum_v = mx.sum(imp * grouped, axis=-1, keepdims=True)
    best_s, best_b = _stored(scales), _stored(biases)
    _, best_err = _fit(best_s, best_b)
    w_min = mx.min(grouped, axis=-1, keepdims=True)
    w_max = mx.max(grouped, axis=-1, keepdims=True)

    starts = [(best_s, best_b)]
    for factor in _LSQ_START_FACTORS:
        s0 = mx.maximum((w_max - w_min) * factor / n_bins, tiny)
        starts.append((s0, (w_max + w_min) * 0.5 - n_bins * 0.5 * s0))

    for s, b in starts:
        s, b = _stored(s), _stored(b)
        for _ in range(_LSQ_ROUNDS):
            codes, err = _fit(s, b)
            take = err < best_err
            best_err = mx.where(take, err, best_err)
            best_s = mx.where(take, s, best_s)
            best_b = mx.where(take, b, best_b)
            sum_c = mx.sum(imp * codes, axis=-1, keepdims=True)
            sum_cc = mx.sum(imp * codes * codes, axis=-1, keepdims=True)
            sum_cv = mx.sum(imp * codes * grouped, axis=-1, keepdims=True)
            denom = sum_cc - (sum_c * sum_c) / total
            safe = mx.where(denom > 0.0, denom, mx.array(1.0, dtype=mx.float32))
            new_s = (sum_cv - (sum_c * sum_v) / total) / safe
            ok = (denom > 0.0) & (mx.abs(new_s) > tiny)
            new_b = (sum_v - new_s * sum_c) / total
            s = _stored(mx.where(ok, new_s, s))
            b = _stored(mx.where(ok, new_b, b))
        mx.eval(best_s, best_b, best_err)
    return best_s, best_b


_LSQ_REFIT_METAL_SOURCE = """
    constexpr int VPL = GS / 32;
    constexpr float FACTORS[7] = {0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f, 1.15f};
    const uint lane = thread_index_in_simdgroup;
    const uint g = thread_position_in_grid.x / 32;
    if (g >= meta[0]) return;
    const float nb = float(NB);
    const float tiny = 1e-7f;
    float v[VPL];
    float w[VPL];
    float lo = INFINITY;
    float hi = -INFINITY;
    float part_w = 0.0f;
    float part_v = 0.0f;
    for (int k = 0; k < VPL; ++k) {
        const uint i = g * GS + k * 32 + lane;
        v[k] = x[i];
        w[k] = imp[i];
        lo = min(lo, v[k]);
        hi = max(hi, v[k]);
        part_w += w[k];
        part_v += w[k] * v[k];
    }
    const float w_min = simd_min(lo);
    const float w_max = simd_max(hi);
    const float total = simd_sum(part_w);
    const float sum_v = simd_sum(part_v);

    float best_s = float(T(s0[g]));
    if (fabs(best_s) == 0.0f) best_s = tiny;
    float best_b = float(T(b0[g]));
    float part = 0.0f;
    for (int k = 0; k < VPL; ++k) {
        const float c = clamp(rint((v[k] - best_b) / best_s), 0.0f, nb);
        const float d = v[k] - (c * best_s + best_b);
        part += w[k] * d * d;
    }
    float best_err = simd_sum(part);
    const float start_s = best_s;
    const float start_b = best_b;

    for (int start = 0; start < 8; ++start) {
        float s = start_s;
        float b = start_b;
        if (start > 0) {
            s = max((w_max - w_min) * FACTORS[start - 1] / nb, tiny);
            b = (w_max + w_min) * 0.5f - nb * 0.5f * s;
        }
        s = float(T(s));
        if (fabs(s) == 0.0f) s = tiny;
        b = float(T(b));
        for (int r = 0; r < ROUNDS; ++r) {
            float pe = 0.0f, pc = 0.0f, pcc = 0.0f, pcv = 0.0f;
            for (int k = 0; k < VPL; ++k) {
                const float c = clamp(rint((v[k] - b) / s), 0.0f, nb);
                const float d = v[k] - (c * s + b);
                pe += w[k] * d * d;
                pc += w[k] * c;
                pcc += w[k] * c * c;
                pcv += w[k] * c * v[k];
            }
            const float err = simd_sum(pe);
            if (err < best_err) {
                best_err = err;
                best_s = s;
                best_b = b;
            }
            const float sum_c = simd_sum(pc);
            const float sum_cc = simd_sum(pcc);
            const float sum_cv = simd_sum(pcv);
            const float denom = sum_cc - sum_c * sum_c / total;
            const float new_s =
                (sum_cv - sum_c * sum_v / total) / (denom > 0.0f ? denom : 1.0f);
            if (denom > 1e-9f * total && fabs(new_s) > tiny) {
                float cand_s = float(T(new_s));
                if (fabs(cand_s) > 0.0f) {
                    s = cand_s;
                    b = float(T((sum_v - new_s * sum_c) / total));
                }
            }
        }
    }
    if (lane == 0) {
        s_out[g] = best_s;
        b_out[g] = best_b;
    }
"""


@functools.cache
def _lsq_refit_metal_kernel():
    return mx.fast.metal_kernel(
        name="heylook_oqe_weighted_lsq_refit",
        input_names=["x", "imp", "s0", "b0", "meta"],
        output_names=["s_out", "b_out"],
        source=_LSQ_REFIT_METAL_SOURCE,
    )


def _weighted_lsq_refit_metal(
    grouped: mx.array,
    imp: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    scale_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    n_groups = int(grouped.shape[0]) * int(grouped.shape[1])
    s, b = _lsq_refit_metal_kernel()(
        inputs=[
            mx.contiguous(grouped.reshape(-1)),
            mx.contiguous(imp.reshape(-1)),
            mx.contiguous(scales.reshape(-1)),
            mx.contiguous(biases.reshape(-1)),
            mx.array([n_groups], dtype=mx.uint32),
        ],
        template=[
            ("T", scale_dtype),
            ("GS", int(grouped.shape[-1])),
            ("NB", (1 << bits) - 1),
            ("ROUNDS", _LSQ_ROUNDS),
        ],
        grid=(n_groups * 32, 1, 1),
        threadgroup=(min(256, n_groups * 32), 1, 1),
        output_shapes=[(n_groups,), (n_groups,)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return s.reshape(scales.shape), b.reshape(biases.shape)


def weighted_affine_quantize_oqe(
    weight: mx.array,
    *,
    group_size: int,
    bits: int,
    importance: Optional[mx.array] = None,
    scale_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Quantize ``weight`` using imatrix-weighted clipping + BF16-aware LSQ refit.

    When ``importance`` is ``None``, runs data-free uniform BF16-aware LSQ refit.
    Output layout matches ``mx.quantize(..., mode="affine")`` with ``scale_dtype``
    scales and biases. Chunks large matrices along rows to bound GPU memory.
    """
    orig = tuple(int(d) for d in weight.shape)
    in_dim = orig[-1]
    if in_dim % group_size != 0:
        raise ValueError(f"Last dim {in_dim} not divisible by group_size {group_size}.")

    w_flat = weight.reshape(-1, in_dim)
    n_rows = int(w_flat.shape[0])

    if importance is None:
        imp_full = None
    else:
        imp = importance if isinstance(importance, mx.array) else mx.array(importance)
        if tuple(int(d) for d in imp.shape) == (in_dim,):
            imp_full = mx.broadcast_to(imp.reshape(1, in_dim), (n_rows, in_dim))
        elif len(orig) == 3 and tuple(int(d) for d in imp.shape) == (orig[0], in_dim):
            imp_full = mx.broadcast_to(imp[:, None, :], orig).reshape(n_rows, in_dim)
        else:
            imp_full = mx.broadcast_to(imp, orig).reshape(n_rows, in_dim)

    rows_per_chunk = max(1, REPACK_CHUNK_ELEMENTS // max(in_dim * 2, 1))
    n_bins = mx.array((1 << bits) - 1, dtype=mx.float32)
    eps = mx.array(1e-7, dtype=mx.float32)
    use_metal = group_size in (32, 64, 128) and _oqe_metal_enabled()

    packed_parts: list[mx.array] = []
    scale_parts: list[mx.array] = []
    bias_parts: list[mx.array] = []

    for r0 in range(0, n_rows, rows_per_chunk):
        r1 = min(n_rows, r0 + rows_per_chunk)
        chunk_w = w_flat[r0:r1].astype(mx.float32)
        grouped = chunk_w.reshape(r1 - r0, in_dim // group_size, group_size)
        if imp_full is None:
            imp_g = mx.ones(grouped.shape, dtype=mx.float32)
        else:
            imp_g = mx.maximum(
                imp_full[r0:r1].reshape(grouped.shape).astype(mx.float32),
                mx.array(1e-8, dtype=mx.float32),
            )

        best_s, best_b = _affine_minmax_params(grouped, bits)
        init_codes = mx.clip(mx.round((grouped - best_b) / best_s), 0.0, n_bins)
        best_err = mx.sum(
            imp_g * (grouped - (init_codes * best_s + best_b)) ** 2,
            axis=-1,
            keepdims=True,
        )

        w_min = mx.min(grouped, axis=-1, keepdims=True)
        w_max = mx.max(grouped, axis=-1, keepdims=True)
        for edge, opposite, sign in ((w_max, w_min, -1.0), (w_min, w_max, 1.0)):
            raw = mx.maximum(mx.abs(edge - opposite) / n_bins, eps) * sign
            q0 = mx.round(edge / raw)
            scale0 = mx.where(q0 != 0.0, edge / q0, raw)
            bias0 = mx.where(q0 == 0.0, mx.array(0.0, dtype=mx.float32), edge)
            for factor in _OQE_CLIP_FACTORS:
                s_c = scale0 * mx.array(factor, dtype=mx.float32)
                b_c = bias0
                c_c = mx.clip(mx.round((grouped - b_c) / s_c), 0.0, n_bins)
                err_c = mx.sum(
                    imp_g * (grouped - (c_c * s_c + b_c)) ** 2,
                    axis=-1,
                    keepdims=True,
                )
                take = err_c < best_err
                best_err = mx.where(take, err_c, best_err)
                best_s = mx.where(take, s_c, best_s)
                best_b = mx.where(take, b_c, best_b)

        refit_fn = _weighted_lsq_refit_metal if use_metal else _weighted_lsq_refit_mlx
        best_s, best_b = refit_fn(grouped, imp_g, best_s, best_b, bits, scale_dtype)

        # Quantize codes against stored scale_dtype precision so dequant matches exactly.
        s_store = best_s.astype(scale_dtype)
        b_store = best_b.astype(scale_dtype)
        s_eval = s_store.astype(mx.float32)
        b_eval = b_store.astype(mx.float32)
        safe_s = mx.where(mx.abs(s_eval) > 0.0, s_eval, mx.array(1.0, dtype=mx.float32))
        codes_u32 = mx.clip(mx.round((grouped - b_eval) / safe_s), 0.0, n_bins).astype(
            mx.uint32
        )
        codes_u32 = mx.where(mx.abs(s_eval) > 0.0, codes_u32, mx.array(0, dtype=mx.uint32))
        packed_chunk = pack_affine_codes_u32(codes_u32.reshape(r1 - r0, in_dim), bits)
        s_chunk = s_store.reshape(r1 - r0, in_dim // group_size)
        b_chunk = b_store.reshape(r1 - r0, in_dim // group_size)
        mx.eval(packed_chunk, s_chunk, b_chunk)
        packed_parts.append(packed_chunk)
        scale_parts.append(s_chunk)
        bias_parts.append(b_chunk)

    packed = mx.concatenate(packed_parts, axis=0).reshape(*orig[:-1], (in_dim * bits) // 32)
    scales = mx.concatenate(scale_parts, axis=0).reshape(*orig[:-1], in_dim // group_size)
    biases = mx.concatenate(bias_parts, axis=0).reshape(*orig[:-1], in_dim // group_size)
    return packed, scales, biases


_CODE_REFINE_METAL_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= T) return;
    const device float* h = hbb + (t / ROWS) * GS * GS;
    const float s = scales[t];
    const float qmax = float(QMAX);
    float r[GS];
    float q[GS];
    for (int k = 0; k < GS; ++k) {
        r[k] = res[t * GS + k];
        q[k] = codes[t * GS + k];
    }
    if (s != 0.0f) {
        for (int p = 0; p < PASSES; ++p) {
            bool moved = false;
            for (int j = 0; j < GS; ++j) {
                float den = s * h[j * GS + j];
                float target = q[j] - r[j] / den;
                if (den == 0.0f || !isfinite(target)) continue;
                float qn = clamp(rint(target), 0.0f, qmax);
                float dq = qn - q[j];
                if (dq != 0.0f) {
                    for (int k = 0; k < GS; ++k) r[k] += s * dq * h[j * GS + k];
                    q[j] = qn;
                    moved = true;
                }
            }
            if (!moved) break;
        }
    }
    for (int k = 0; k < GS; ++k) {
        out_delta[t * GS + k] = s * (q[k] - codes[t * GS + k]);
        out_codes[t * GS + k] = q[k];
    }
"""


@functools.cache
def _code_refine_metal_kernel():
    return mx.fast.metal_kernel(
        name="heylook_oqe_code_refine",
        input_names=["codes", "scales", "res", "hbb"],
        output_names=["out_codes", "out_delta"],
        source=_CODE_REFINE_METAL_SOURCE,
    )


def _shrunk_gram(gram: mx.array, shrink: float = _OQE_REFINE_SHRINK) -> mx.array:
    in_dim = int(gram.shape[-1])
    h = gram.reshape(-1, in_dim, in_dim).astype(mx.float32)
    idx = mx.arange(in_dim)
    h = h.at[:, idx, idx].add(float(shrink) * h[:, idx, idx])
    mx.eval(h)
    return h


def macac_flip_refine_affine(
    weight: mx.array,
    packed: mx.array,
    scales: mx.array,
    biases: mx.array,
    gram: mx.array,
    *,
    bits: int,
    group_size: int,
    shrink: float = _OQE_REFINE_SHRINK,
    sweeps: int = _OQE_REFINE_SWEEPS,
    passes: int = _OQE_REFINE_PASSES,
    panel_cols: int = _OQE_REFINE_PANEL_COLS,
) -> Optional[tuple[mx.array, float, float]]:
    """MACaQ Flip-Refinement (arXiv:2611.10649) over affine integer codes.

    Keeps stored ``scales`` and ``biases`` fixed while iteratively flipping
    codes via coordinate descent on ``tr((W_hat - W) H (W_hat - W)^T)`` using
    shrunk Gram ``H = G + shrink * diag(G)``. Returns ``(new_packed, before,
    after)`` or ``None`` if objective is non-finite or did not decrease.
    """
    lead = tuple(int(d) for d in weight.shape[:-1])
    in_dim = int(weight.shape[-1])
    w3 = weight.reshape(-1, int(weight.shape[-2]), in_dim) if weight.ndim == 3 else weight[None]
    n_exp, n_rows = int(w3.shape[0]), int(w3.shape[1])
    hessian = _shrunk_gram(gram, shrink=shrink)
    if int(hessian.shape[0]) == 1 and n_exp > 1:
        hessian = mx.broadcast_to(hessian, (n_exp, in_dim, in_dim))

    codes_all = unpack_affine_codes_f32(
        packed, bits=bits, group_size=group_size, in_dim=in_dim
    ).reshape(n_exp, n_rows, in_dim)
    s_all = scales.astype(mx.float32).reshape(n_exp, n_rows, in_dim // group_size)
    b_all = biases.astype(mx.float32).reshape(n_exp, n_rows, in_dim // group_size)

    use_metal = _oqe_metal_enabled()
    qmax = float((1 << bits) - 1)
    chunk_rows = max(1, _OQE_REFINE_CHUNK_ELEMS // max(n_exp * in_dim, 1))
    refined_chunks: list[mx.array] = []
    before_total = 0.0
    after_total = 0.0

    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        rows = r1 - r0
        w_blk = w3[:, r0:r1].astype(mx.float32)
        c_blk = codes_all[:, r0:r1]
        s_blk = s_all[:, r0:r1]
        b_blk = b_all[:, r0:r1]
        s_full = mx.repeat(s_blk, group_size, axis=-1)
        b_full = mx.repeat(b_blk, group_size, axis=-1)
        err = s_full * c_blk + b_full - w_blk
        r = err @ hessian
        before = float(mx.sum(err * r).item())
        last = before

        if not math.isfinite(before) or before <= 0.0:
            refined_chunks.append(c_blk)
            before_total += max(before, 0.0)
            after_total += max(before, 0.0)
            continue

        for _ in range(sweeps):
            if use_metal:
                kernel = _code_refine_metal_kernel()
                blocks: list[mx.array] = []
                eff_panel = max(group_size, int(panel_cols))
                p0 = 0
                deltas: list[mx.array] = []
                for g in range(in_dim // group_size):
                    c0, c1 = g * group_size, (g + 1) * group_size
                    r_group = r[..., c0:c1]
                    if deltas:
                        panel = mx.concatenate(deltas, axis=-1)
                        r_group = r_group + panel @ hessian[:, p0:c0, c0:c1]
                    new_c, delta = kernel(
                        inputs=[
                            mx.contiguous(c_blk[..., c0:c1].reshape(n_exp * rows, group_size)),
                            mx.contiguous(s_blk[..., g].reshape(n_exp * rows)),
                            mx.contiguous(r_group.reshape(n_exp * rows, group_size)),
                            mx.contiguous(hessian[:, c0:c1, c0:c1]),
                        ],
                        template=[
                            ("T", n_exp * rows),
                            ("GS", group_size),
                            ("ROWS", rows),
                            ("QMAX", int(qmax)),
                            ("PASSES", int(passes)),
                        ],
                        grid=(n_exp * rows, 1, 1),
                        threadgroup=(min(256, n_exp * rows), 1, 1),
                        output_shapes=[(n_exp * rows, group_size)] * 2,
                        output_dtypes=[mx.float32, mx.float32],
                    )
                    deltas.append(delta.reshape(n_exp, rows, group_size))
                    blocks.append(new_c.reshape(n_exp, rows, group_size))
                    if (c1 - p0) >= eff_panel or c1 == in_dim:
                        r = r + mx.concatenate(deltas, axis=-1) @ hessian[:, p0:c1, :]
                        mx.eval(r, blocks)
                        p0, deltas = c1, []
                c_blk = mx.concatenate(blocks, axis=-1)
            else:
                # Exact pure-numpy CPU fallback for headless/non-Metal runs.
                c_np = np.asarray(c_blk).copy()
                r_np = np.asarray(r).copy()
                s_np = np.asarray(s_blk)
                h_np = np.asarray(hessian)
                for g in range(in_dim // group_size):
                    c0, c1 = g * group_size, (g + 1) * group_size
                    h_gg = h_np[:, c0:c1, c0:c1]
                    s_g = s_np[..., g]
                    old_g = c_np[..., c0:c1].copy()
                    for _p in range(passes):
                        moved = False
                        for j in range(group_size):
                            den = s_g * h_gg[:, j, j][:, None]
                            valid = np.abs(den) > 0.0
                            step = np.where(valid, r_np[..., c0 + j] / np.where(valid, den, 1.0), 0.0)
                            qn = np.clip(np.rint(c_np[..., c0 + j] - step), 0.0, qmax)
                            dq = np.where(valid, qn - c_np[..., c0 + j], 0.0)
                            if np.any(dq != 0.0):
                                c_np[..., c0 + j] += dq
                                # Update residual inside group immediately.
                                r_np[..., c0:c1] += (s_g * dq)[..., None] * h_gg[:, j, :][:, None, :]
                                moved = True
                        if not moved:
                            break
                    delta_g = s_g[..., None] * (c_np[..., c0:c1] - old_g)
                    # Propagate off-block residual delta to remaining columns.
                    full_update = np.einsum("erg,egk->erk", delta_g, h_np[:, c0:c1, :])
                    in_blk_update = np.einsum("erg,egk->erk", delta_g, h_gg)
                    r_np += full_update
                    r_np[..., c0:c1] -= in_blk_update
                c_blk = mx.array(c_np)
                r = mx.array(r_np)

            obj = float(mx.sum((s_full * c_blk + b_full - w_blk) * r).item())
            done = (last - obj) <= 1e-4 * abs(before)
            last = obj
            if done:
                break

        mx.eval(c_blk)
        refined_chunks.append(c_blk)
        before_total += before
        after_total += last

    if not (math.isfinite(after_total) and after_total <= before_total):
        return None
    codes_final = mx.concatenate(refined_chunks, axis=1).reshape(*lead, in_dim)
    new_packed = pack_affine_codes_u32(codes_final.astype(mx.uint32), bits)
    mx.eval(new_packed)
    return new_packed, before_total, after_total


def unify_fusion_group_specs(
    module_specs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Promote sibling projections in a fusion group to the widest spec in the group."""
    out = {k: dict(v) for k, v in module_specs.items()}
    by_parent: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for mod_path, spec in out.items():
        parent, _, leaf = mod_path.rpartition(".")
        by_parent[parent][leaf] = spec

    for parent, children in by_parent.items():
        for group in _SIBLING_FUSION_GROUPS:
            present = [leaf for leaf in group if leaf in children]
            if len(present) < 2:
                continue
            widest = max(
                (children[leaf] for leaf in present),
                key=lambda s: (int(s["bits"]), -int(s["group_size"])),
            )
            for leaf in present:
                key = f"{parent}.{leaf}" if parent else leaf
                out[key] = dict(widest)
    return out


def save_oqe_imatrix(path: Path, imatrix: dict[str, mx.array]) -> None:
    """Persist captured oQe imatrix entries as a single safetensors file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.astype(mx.float32) for k, v in sorted(imatrix.items())}
    mx.eval(list(payload.values()))
    mx.save_safetensors(str(path), payload)


def load_oqe_imatrix(path: Path) -> dict[str, mx.array]:
    """Load a cached oQe imatrix safetensors file."""
    loaded = mx.load(str(path))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected dict in imatrix safetensors {path}.")
    return {k: v.astype(mx.float32) for k, v in loaded.items()}


def collect_oqe_calibration_stats(
    model: nn.Module,
    token_batches: list[mx.array],
    *,
    target_modules: set[str],
    collect_gram: bool = False,
    gram_max_dim: int = 16384,
) -> tuple[dict[str, mx.array], dict[str, mx.array], dict[str, Any]]:
    """Run calibration batches through ``model`` to collect per-module ``E[x^2]`` and optional ``X^T X``.

    Hooks both ``nn.Linear`` and MoE ``SwitchLinear`` modules in-place and
    always restores original classes/methods in ``finally``. Zero-token experts
    stay untouched (safe RTN/uniform fallback during quantization).
    """
    from heylook_llm.models._primitives.moe import SwitchLinear as NativeSwitchLinear

    imp_sum: dict[str, mx.array] = {}
    imp_cnt: dict[str, int] = defaultdict(int)
    gram_sum: dict[str, mx.array] = {}
    gram_cnt: dict[str, int] = defaultdict(int)
    expert_counts: dict[str, np.ndarray] = {}

    # Track hooked wrappers so we restore cleanly even on failure.
    saved_calls: list[tuple[Any, Any]] = []
    module_map = dict(model.named_modules())

    def _accumulate_linear(path: str, x: mx.array) -> None:
        xf = x.reshape(-1, int(x.shape[-1])).astype(mx.float32)
        n = int(xf.shape[0])
        if n == 0:
            return
        sq = mx.sum(xf * xf, axis=0)
        imp_sum[path] = sq if path not in imp_sum else (imp_sum[path] + sq)
        imp_cnt[path] += n
        if collect_gram and int(xf.shape[-1]) <= gram_max_dim:
            g = xf.T @ xf
            gram_sum[path] = g if path not in gram_sum else (gram_sum[path] + g)
            gram_cnt[path] += n

    def _accumulate_switch(path: str, x: mx.array, indices: mx.array, n_experts: int) -> None:
        # Handles both unsorted SwitchGLU inputs ([B, T, 1, 1, K] / [B, T, top_k, 1, H])
        # and _gather_sort'd inputs ([N, 1, K] with 1D sorted indices [N]).
        in_dim = int(x.shape[-1])
        x_flat = x.reshape(-1, in_dim).astype(mx.float32)
        exp_ids = np.asarray(indices.reshape(-1))
        n_entries = int(exp_ids.size)
        n_x = int(x_flat.shape[0])
        if n_x == 0 or n_entries == 0:
            return
        if n_x == n_entries:
            x_rep = x_flat
        elif n_entries % n_x == 0:
            x_rep = mx.repeat(x_flat, n_entries // n_x, axis=0)
        else:
            return
        if path not in imp_sum:
            imp_sum[path] = mx.zeros((n_experts, in_dim), dtype=mx.float32)
            expert_counts[path] = np.zeros(n_experts, dtype=np.int64)
        for e in np.unique(exp_ids):
            e_int = int(e)
            mask_idx = np.nonzero(exp_ids == e_int)[0]
            if mask_idx.size == 0:
                continue
            xe = x_rep[mx.array(mask_idx)]
            sq = mx.sum(xe * xe, axis=0)
            imp_sum[path] = imp_sum[path].at[e_int].add(sq)
            expert_counts[path][e_int] += int(mask_idx.size)

    class _HookedLinear(nn.Linear):
        def __call__(self, x: mx.array) -> mx.array:
            _accumulate_linear(self._oqe_hook_path, x)
            return super().__call__(x)

    class _HookedSwitchLinear(NativeSwitchLinear):
        def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
            _accumulate_switch(
                self._oqe_hook_path, x, indices, int(self.weight.shape[0])
            )
            return super().__call__(x, indices, sorted_indices=sorted_indices)

    for path in sorted(target_modules):
        mod = module_map.get(path)
        if mod is None:
            continue
        if type(mod) is nn.Linear:
            saved_calls.append((mod, mod.__class__))
            mod._oqe_hook_path = path
            mod.__class__ = _HookedLinear
        elif type(mod) is NativeSwitchLinear:
            saved_calls.append((mod, mod.__class__))
            mod._oqe_hook_path = path
            mod.__class__ = _HookedSwitchLinear

    try:
        for batch in token_batches:
            out = model(batch)
            if hasattr(out, "logits"):
                out = out.logits
            elif isinstance(out, tuple):
                out = out[0]
            if out is not None:
                mx.eval(out)
            if imp_sum:
                mx.eval(list(imp_sum.values()))
            if gram_sum:
                mx.eval(list(gram_sum.values()))
    finally:
        for mod, orig_cls in saved_calls:
            mod.__class__ = orig_cls
            if hasattr(mod, "_oqe_hook_path"):
                delattr(mod, "_oqe_hook_path")

    imatrix: dict[str, mx.array] = {}
    for path, s in imp_sum.items():
        if path in expert_counts:
            cnt_arr = expert_counts[path]
            safe_cnt = mx.array(np.maximum(cnt_arr, 1).astype(np.float32))[:, None]
            mean_sq = s / safe_cnt
            # Zero-token experts fall back to uniform 1.0 (never zero weights).
            unseen = mx.array((cnt_arr == 0))[:, None]
            mean_sq = mx.where(unseen, mx.array(1.0, dtype=mx.float32), mean_sq)
            imatrix[path] = mean_sq
        else:
            cnt = max(1, imp_cnt[path])
            imatrix[path] = s / float(cnt)

    grams: dict[str, mx.array] = {
        path: g / float(max(1, gram_cnt[path])) for path, g in gram_sum.items()
    }
    if imatrix:
        mx.eval(list(imatrix.values()))
    if grams:
        mx.eval(list(grams.values()))

    zero_token_experts = {
        p: int(np.sum(c == 0)) for p, c in expert_counts.items() if int(np.sum(c == 0)) > 0
    }
    stats = {
        "hooked_modules": len(saved_calls),
        "imatrix_modules": len(imatrix),
        "gram_modules": len(grams),
        "batches": len(token_batches),
        "zero_token_experts": zero_token_experts,
    }
    return imatrix, grams, stats


# ---------------------------------------------------------------------------
# Architecture-verified offline Hadamard rotations (SpinQuant R1 / R2)
# ---------------------------------------------------------------------------


def sylvester_hadamard(size: int) -> mx.array:
    """Return orthonormal ``size x size`` Sylvester Hadamard matrix in ``float32``."""
    if size <= 0 or (size & (size - 1)) != 0:
        raise ValueError(f"Sylvester Hadamard size must be a power of 2, got {size}.")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < size:
        h = np.block([[h, h], [h, -h]])
    h = h / math.sqrt(float(size))
    return mx.array(h.astype(np.float32))


def _rotate_cols_block_hadamard(w: mx.array, h_block: mx.array) -> mx.array:
    """Right-multiply ``w`` columns (last dim) by block-diagonal ``H``: ``W @ H``."""
    b = int(h_block.shape[0])
    orig_dtype = w.dtype
    orig_shape = tuple(int(d) for d in w.shape)
    k = orig_shape[-1]
    if k % b != 0:
        raise ValueError(f"Weight last dim {k} not divisible by Hadamard block {b}.")
    wf = w.astype(mx.float32).reshape(*orig_shape[:-1], k // b, b)
    rot = wf @ h_block
    return rot.reshape(orig_shape).astype(orig_dtype)


def _rotate_rows_block_hadamard(w: mx.array, h_block: mx.array) -> mx.array:
    """Left-multiply ``w`` output rows (axis -2) by block-diagonal ``H^T`` (= ``H``): ``H @ W``."""
    b = int(h_block.shape[0])
    orig_dtype = w.dtype
    orig_shape = tuple(int(d) for d in w.shape)
    if len(orig_shape) < 2:
        raise ValueError(f"Expected >=2D weight for row rotation, got {orig_shape}.")
    n_out = orig_shape[-2]
    k = orig_shape[-1]
    if n_out % b != 0:
        raise ValueError(f"Weight output dim {n_out} not divisible by Hadamard block {b}.")
    wf = w.astype(mx.float32).reshape(*orig_shape[:-2], n_out // b, b, k)
    rot = mx.matmul(h_block, wf)
    return rot.reshape(orig_shape).astype(orig_dtype)


def _largest_pow2_divisor(n: int, cap: int = 256) -> int:
    p = 1
    while (p * 2) <= cap and n % (p * 2) == 0:
        p *= 2
    return p


def apply_offline_hadamard_rotation(
    weights: dict[str, mx.array],
    config: dict[str, Any],
    *,
    canon_model_type: str,
    block_size: Optional[int] = None,
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """Apply architecture-verified zero-runtime-cost offline Hadamard rotations.

    Only transforms layers where exact mathematical invariance holds:
    - ``gemma4``: **R2-only** per-head rotation on sliding-attention layers with
      separate ``v_proj`` (commutes across weightless ``v_norm`` ``RMSNormNoScale``;
      skips ``k_eq_v`` full-attention layers and skips R1 due to Gemma 4's
      weighted post-attention / post-feedforward sandwich norms).
    - ``qwen3_5``: **R1-only** residual-stream rotation + pre-norm folding
      (fuses ``input_layernorm``, ``post_attention_layernorm``, final ``norm``
      into following linears, sets folded norms to ``1.0``, rotates residual
      readers/writers + ``embed_tokens`` + ``lm_head`` + ``visual`` output
      projector; unties ``tie_word_embeddings`` when tied; skips R2 due to
      elementwise attention output gating).

    Fails closed on unsupported architectures so weights are never corrupted.
    Returns ``(rotated_weights, config_updates)``.
    """
    out = dict(weights)
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    config_updates: dict[str, Any] = {}

    if canon_model_type in ("gemma4", "gemma4_text"):
        head_dim = int(text_cfg.get("head_dim") or 256)
        b = int(block_size) if block_size is not None else _largest_pow2_divisor(head_dim, cap=head_dim)
        if head_dim % b != 0 or (b & (b - 1)) != 0:
            raise ValueError(f"Gemma 4 R2 Hadamard block_size={b} must be power-of-2 dividing head_dim={head_dim}.")
        h_r2 = sylvester_hadamard(b)
        rotated = 0
        for key in list(out):
            if not key.endswith(".self_attn.v_proj.weight"):
                continue
            attn_prefix = key[: -len(".v_proj.weight")]
            o_key = f"{attn_prefix}.o_proj.weight"
            if o_key not in out:
                continue
            # v_proj output rows (head_dim) rotated by H, o_proj input cols rotated by H.
            # Because H is symmetric orthonormal (H^T = H) and v_norm is RMSNormNoScale,
            # (v @ H) -> RMSNormNoScale -> SDPA -> (attn @ H^T) -> o_proj is invariant!
            out[key] = _rotate_rows_block_hadamard(out[key], h_r2)
            out[o_key] = _rotate_cols_block_hadamard(out[o_key], h_r2)
            mx.eval(out[key], out[o_key])
            rotated += 1
        return out, {"rotations": ["R2"], "block_size": b, "rotated_pairs": rotated}

    if canon_model_type in ("qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"):
        hidden_size = int(text_cfg["hidden_size"])
        b = int(block_size) if block_size is not None else _largest_pow2_divisor(hidden_size, cap=hidden_size)
        if hidden_size % b != 0 or (b & (b - 1)) != 0:
            raise ValueError(f"Qwen 3.5 R1 Hadamard block_size={b} must be power-of-2 dividing hidden_size={hidden_size}.")
        h_r1 = sylvester_hadamard(b)

        # Locate prefix ("language_model.model." for VLM/wrapper or "model.").
        embed_key = next((k for k in out if k.endswith(".embed_tokens.weight") and not k.startswith(("vision_", "visual."))), None)
        if embed_key is None:
            raise ValueError("Cannot locate embed_tokens.weight for Qwen 3.5 R1 rotation.")
        lm_root = embed_key[: -len("embed_tokens.weight")]
        lm_head_prefix = lm_root[:-len("model.")] if lm_root.endswith("model.") else lm_root

        # Untie lm_head if tied (embed_tokens has no final_norm folded; lm_head does!).
        lm_head_key = f"{lm_head_prefix}lm_head.weight"
        tied = lm_head_key not in out
        if tied:
            out[lm_head_key] = out[embed_key]
            config_updates["tie_word_embeddings"] = False

        # Rotate embed_tokens columns: E' = E @ H.
        out[embed_key] = _rotate_cols_block_hadamard(out[embed_key], h_r1)
        mx.eval(out[embed_key])

        # If vision projector writes into text hidden_size, rotate its output rows by H.
        for vis_out_key in list(out):
            is_merger_out = (
                vis_out_key.endswith((".merger.linear_fc2.weight", ".merger.mlp.2.weight"))
                or (
                    "deepstack_merger_list." in vis_out_key
                    and vis_out_key.endswith(".linear_fc2.weight")
                )
            )
            if (
                vis_out_key.startswith(("vision_tower.", "visual.", "vision_model."))
                and is_merger_out
                and out[vis_out_key].ndim == 2
                and int(out[vis_out_key].shape[0]) == hidden_size
            ):
                out[vis_out_key] = _rotate_rows_block_hadamard(out[vis_out_key], h_r1)
                bias_k = vis_out_key[: -len(".weight")] + ".bias"
                if bias_k in out and int(out[bias_k].shape[-1]) == hidden_size:
                    out[bias_k] = _rotate_cols_block_hadamard(out[bias_k][None, :], h_r1)[0]
                mx.eval(out[vis_out_key])

        def _fold_norm_and_rotate_in(weight_key: str, norm_w: mx.array) -> None:
            if weight_key not in out:
                return
            w = out[weight_key]
            orig_dt = w.dtype
            nw = norm_w.astype(mx.float32)
            # Keep float32 through both norm fold and Hadamard multiply (single final cast).
            w_folded = w.astype(mx.float32) * nw
            out[weight_key] = _rotate_cols_block_hadamard(w_folded, h_r1).astype(orig_dt)
            mx.eval(out[weight_key])

        def _rotate_out(weight_key: str) -> None:
            if weight_key not in out:
                return
            out[weight_key] = _rotate_rows_block_hadamard(out[weight_key], h_r1)
            bias_k = weight_key[: -len(".weight")] + ".bias"
            if bias_k in out and int(out[bias_k].shape[-1]) == hidden_size:
                out[bias_k] = _rotate_cols_block_hadamard(out[bias_k][None, :], h_r1)[0]
            mx.eval(out[weight_key])

        # Fold per-layer pre-norms and rotate every residual reader/writer.
        layer_indices = sorted(
            {
                int(k.split(".layers.", 1)[1].split(".", 1)[0])
                for k in out
                if k.startswith(f"{lm_root}layers.")
            }
        )
        for li in layer_indices:
            lp = f"{lm_root}layers.{li}."
            in_norm_k = f"{lp}input_layernorm.weight"
            if in_norm_k in out:
                in_norm_w = out[in_norm_k]
                for sub in (
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                    "linear_attn.in_proj_b.weight",
                    "linear_attn.in_proj_a.weight",
                ):
                    _fold_norm_and_rotate_in(f"{lp}{sub}", in_norm_w)
                out[in_norm_k] = mx.ones_like(in_norm_w)
                mx.eval(out[in_norm_k])

            _rotate_out(f"{lp}self_attn.o_proj.weight")
            _rotate_out(f"{lp}linear_attn.out_proj.weight")

            mlp_norm_k = f"{lp}post_attention_layernorm.weight"
            if mlp_norm_k in out:
                mlp_norm_w = out[mlp_norm_k]
                for sub in (
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                    "mlp.gate.weight",
                    "mlp.shared_expert_gate.weight",
                    "mlp.shared_expert.gate_proj.weight",
                    "mlp.shared_expert.up_proj.weight",
                    "mlp.switch_mlp.gate_proj.weight",
                    "mlp.switch_mlp.up_proj.weight",
                ):
                    _fold_norm_and_rotate_in(f"{lp}{sub}", mlp_norm_w)
                out[mlp_norm_k] = mx.ones_like(mlp_norm_w)
                mx.eval(out[mlp_norm_k])

            for sub in (
                "mlp.down_proj.weight",
                "mlp.shared_expert.down_proj.weight",
                "mlp.switch_mlp.down_proj.weight",
            ):
                _rotate_out(f"{lp}{sub}")

        final_norm_k = f"{lm_root}norm.weight"
        if final_norm_k in out:
            final_norm_w = out[final_norm_k]
            _fold_norm_and_rotate_in(lm_head_key, final_norm_w)
            out[final_norm_k] = mx.ones_like(final_norm_w)
            mx.eval(out[final_norm_k])

        return out, {
            "rotations": ["R1"],
            "block_size": b,
            "layers_rotated": len(layer_indices),
            "config_updates": config_updates,
        }

    raise ValueError(
        f"Offline Hadamard rotation is currently verified only for 'gemma4' (R2) "
        f"and 'qwen3_5' (R1); refusing unsupported architecture {canon_model_type!r}."
    )
