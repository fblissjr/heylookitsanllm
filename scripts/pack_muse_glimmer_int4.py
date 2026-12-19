#!/usr/bin/env python3
"""Losslessly pack Muse-Glimmer 1.5 QAD INT4 or quantize BF16 checkpoints for native MLX.

Supports two modes:
1. ``--mode int4`` (default): reads ``Muse-Glimmer-1.5-30B-INT4`` (or an INT4
   DFlash-2 assistant using ``fractional_q4`` gs=256) sequentially and packs
   it losslessly into MLX-native ``uint32`` affine weights with zero
   re-quantization:
   - LM ``fractional_q4`` (gs=256) -> MLX 4-bit affine ``gs=64`` (4x scale/bias
     replication) or ``gs=128`` (2x replication), matching ``qat_quantization_spec.json``.
   - Vision ``int4_affine`` (gs=32) -> MLX 4-bit affine ``gs=32`` (per-module override).
   - Vision ``int8_symmetric`` (gs=32) -> MLX 8-bit affine ``gs=32`` (``q = w + 128``).
   - Unquantized BF16 tensors copied verbatim under canonical sanitized names.

2. ``--mode quantize``: streams BF16 target or DFlash-2 assistant shards and
   affine-quantizes eligible 2D linear/embedding weights (preserving vision tower
   in BF16 on targets, and preserving ``candidate_selector`` codebooks,
   ``base_kernel``, and norms in BF16 on DFlash-2 assistants). Preserves all
   1.5 config keys verbatim (including ``use_ij_pos_encoding: true`` and
   ``eos_token_id: [200001, 200008]``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Any, Optional

import mlx.core as mx
import numpy as np

from heylook_llm.models.muse_glimmer.model import _sanitize_muse_glimmer_weights

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[str, Optional[mx.Dtype]]] = {
    "BOOL": ("?", mx.bool_),
    "U8": ("<u1", mx.uint8),
    "I8": ("<i1", mx.int8),
    "I16": ("<i2", mx.int16),
    "U16": ("<u2", mx.uint16),
    "I32": ("<i4", mx.int32),
    "U32": ("<u4", mx.uint32),
    "I64": ("<i8", mx.int64),
    "U64": ("<u8", mx.uint64),
    "F16": ("<f2", mx.float16),
    "BF16": ("<u2", mx.bfloat16),
    "F32": ("<f4", mx.float32),
    "F64": ("<f8", mx.float64),
}

_SKIP_METADATA_SUFFIXES = (".safetensors", ".tmp", ".part")
_SKIP_METADATA_NAMES = frozenset(
    {
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
        ".DS_Store",
    }
)
_DRAFTER_CODEBOOKS = frozenset(
    {
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    }
)
_QUANT_SUFFIXES = (".weight_packed", ".weight_scale", ".weight_offset", ".weight_min")


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hlen = struct.unpack("<Q", raw_len)[0]
        header = json.loads(fh.read(hlen))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header in {path}")
    return header, 8 + hlen


def _load_shard_numpy(shard_path: Path) -> dict[str, tuple[str, np.ndarray]]:
    """Read a safetensors shard sequentially into NumPy arrays (tag, ndarray)."""
    header, data_offset = _read_safetensors_header(shard_path)
    payload_size = shard_path.stat().st_size - data_offset
    if payload_size < 0:
        raise ValueError(f"Invalid payload size for {shard_path}")

    buf = bytearray(payload_size)
    mv = memoryview(buf)
    chunk_bytes = 32 * 1024 * 1024
    with shard_path.open("rb") as fh:
        fh.seek(data_offset)
        pos = 0
        while pos < payload_size:
            nread = fh.readinto(mv[pos : min(pos + chunk_bytes, payload_size)])
            if not nread:
                raise EOFError(f"Unexpected EOF reading {shard_path} at {pos}/{payload_size}")
            pos += nread

    out: dict[str, tuple[str, np.ndarray]] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dtype_tag = meta["dtype"]
        spec = _SAFETENSORS_DTYPE_MAP.get(dtype_tag)
        if spec is None:
            raise ValueError(f"Unsupported dtype {dtype_tag!r} for {key!r} in {shard_path}")
        np_dtype, _ = spec
        start, stop = meta["data_offsets"]
        shape = tuple(int(dim) for dim in meta["shape"])
        arr = np.frombuffer(mv[start:stop], dtype=np_dtype).reshape(shape).copy()
        out[key] = (dtype_tag, arr)

    mv.release()
    del buf
    return out


def _np_to_mx(dtype_tag: str, arr: np.ndarray) -> mx.array:
    mx_arr = mx.array(arr)
    if dtype_tag == "BF16":
        return mx_arr.view(mx.bfloat16)
    _, mx_dtype = _SAFETENSORS_DTYPE_MAP[dtype_tag]
    if mx_dtype is not None and mx_arr.dtype != mx_dtype:
        return mx_arr.astype(mx_dtype)
    return mx_arr


def _discover_weight_map(src_dir: Path) -> tuple[dict[str, str], list[Path]]:
    for index_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        idx_path = src_dir / index_name
        if not idx_path.is_file():
            continue
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = data.get("weight_map")
        if isinstance(wm, dict) and wm:
            shard_names = sorted(set(wm.values()))
            shards = [src_dir / name for name in shard_names]
            missing = [p.name for p in shards if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"Missing shards referenced by {index_name}: {missing}")
            return {str(k): str(v) for k, v in wm.items()}, shards

    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")
    wm: dict[str, str] = {}
    for shard in shards:
        header, _ = _read_safetensors_header(shard)
        for key in header:
            if key != "__metadata__":
                wm[key] = shard.name
    return wm, shards


def _is_dflash2_assistant(config: dict[str, Any]) -> bool:
    archs = config.get("architectures") or ()
    return "DFlash2DraftModel" in archs or isinstance(config.get("dflash_config"), dict)


def _sanitize_key(key: str, *, is_assistant: bool) -> Optional[str]:
    if is_assistant:
        k = key.removeprefix("model.")
        if k in _DRAFTER_CODEBOOKS:
            k = f"{k}.weight"
        return k
    san = _sanitize_muse_glimmer_weights({key: None})  # type: ignore[arg-type]
    if not san:
        return None
    return next(iter(san))


def _sanitize_module_prefix(prefix: str, *, is_assistant: bool) -> str:
    k = _sanitize_key(f"{prefix}.weight", is_assistant=is_assistant)
    if k is None or not k.endswith(".weight"):
        raise ValueError(f"Cannot sanitize module prefix {prefix!r}")
    return k[: -len(".weight")]


def pack_u8_nibbles_to_u32(weight_packed: np.ndarray) -> np.ndarray:
    """View little-endian ``low_nibble_even_col`` uint8 ``[N, K/2]`` as MLX uint32 ``[N, K/8]``."""
    if weight_packed.dtype != np.uint8 or weight_packed.ndim != 2:
        raise ValueError(f"Expected uint8 2D array, got {weight_packed.dtype} {weight_packed.shape}")
    n, k_half = weight_packed.shape
    if k_half % 4 != 0:
        raise ValueError(f"Packed width {k_half} must be divisible by 4 for uint32 packing")
    return np.ascontiguousarray(weight_packed).view("<u4").reshape(n, k_half // 4)


def convert_fractional_q4_to_mlx(
    weight_packed: np.ndarray,
    weight_scale: np.ndarray,
    weight_offset: np.ndarray,
    *,
    src_group_size: int = 256,
    dst_group_size: int = 64,
) -> tuple[mx.array, mx.array, mx.array]:
    """Convert Muse ``fractional_q4`` (gs=256) losslessly to MLX 4-bit affine."""
    if src_group_size % dst_group_size != 0:
        raise ValueError(f"src_group_size={src_group_size} not divisible by dst_group_size={dst_group_size}")
    rep = src_group_size // dst_group_size
    w_u32 = pack_u8_nibbles_to_u32(weight_packed)
    scale_f32 = np.asarray(weight_scale, dtype=np.float32)
    offset_f32 = np.asarray(weight_offset, dtype=np.float32)
    scales_f32 = np.repeat(scale_f32, rep, axis=-1)
    biases_f32 = np.repeat(offset_f32 * scale_f32, rep, axis=-1)
    return (
        mx.array(w_u32),
        mx.array(scales_f32).astype(mx.bfloat16),
        mx.array(biases_f32).astype(mx.bfloat16),
    )


def convert_vision_int4_affine_to_mlx(
    weight_packed: np.ndarray,
    weight_scale: np.ndarray,
    weight_min: np.ndarray,
) -> tuple[mx.array, mx.array, mx.array]:
    """Convert vision ``int4_affine`` (gs=32) to MLX 4-bit affine."""
    w_u32 = pack_u8_nibbles_to_u32(weight_packed)
    scales = mx.array(np.asarray(weight_scale, dtype=np.float32)).astype(mx.bfloat16)
    biases = mx.array(np.asarray(weight_min, dtype=np.float32)).astype(mx.bfloat16)
    return mx.array(w_u32), scales, biases


def convert_vision_int8_symmetric_to_mlx(
    weight_i8: np.ndarray,
    weight_scale: np.ndarray,
) -> tuple[mx.array, mx.array, mx.array]:
    """Convert vision ``int8_symmetric`` (gs=32) to MLX 8-bit affine (``q = w + 128``)."""
    if weight_i8.dtype != np.int8 or weight_i8.ndim != 2:
        raise ValueError(f"Expected int8 2D array, got {weight_i8.dtype} {weight_i8.shape}")
    n, k = weight_i8.shape
    if k % 4 != 0:
        raise ValueError(f"Width {k} must be divisible by 4 for uint32 packing")
    q_u8 = (weight_i8.astype(np.int16) + 128).astype(np.uint8)
    w_u32 = np.ascontiguousarray(q_u8).view("<u4").reshape(n, k // 4)
    scale_f32 = np.asarray(weight_scale, dtype=np.float32)
    scales = mx.array(scale_f32).astype(mx.bfloat16)
    biases = mx.array(-128.0 * scale_f32).astype(mx.bfloat16)
    return mx.array(w_u32), scales, biases


def _verify_dequant_pair(
    name: str,
    mlx_tuple: tuple[mx.array, mx.array, mx.array],
    ref_f32: np.ndarray,
    *,
    group_size: int,
    bits: int,
    code_check: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    if code_check is not None:
        got_codes, ref_codes = code_check
        mismatches = int(np.count_nonzero(got_codes != ref_codes))
        if mismatches:
            raise AssertionError(f"{name}: {mismatches} quantized code mismatch(es)")
    w_q, scales, biases = mlx_tuple
    got = np.asarray(
        mx.dequantize(w_q, scales, biases, group_size=group_size, bits=bits).astype(mx.float32)
    )
    diff = np.abs(got - ref_f32)
    mae = float(diff.mean())
    ref_mean = float(np.abs(ref_f32).mean())
    rel_mae = mae / max(ref_mean, 1e-6)
    ref_norm = float(np.linalg.norm(ref_f32.ravel()))
    got_norm = float(np.linalg.norm(got.ravel()))
    cos = float(np.dot(ref_f32.ravel(), got.ravel()) / max(ref_norm * got_norm, 1e-12))
    denom = np.maximum(np.abs(ref_f32), 1e-3)
    max_rel = float((diff / denom).max())
    if cos < 0.9999 or rel_mae > 1.5e-2:
        raise AssertionError(
            f"{name}: dequant verify failed (cos={cos:.7f}, mae={mae:.3e}, rel_mae={rel_mae:.3e}, max_rel={max_rel:.3e})"
        )
    print(f"  [verify OK] {name}: cos={cos:.7f} mae={mae:.3e} rel_mae={rel_mae:.3e} max_rel={max_rel:.3e}")


def _unpack_u4_ref(weight_packed: np.ndarray) -> np.ndarray:
    q_even = (weight_packed & 0x0F).astype(np.float32)
    q_odd = (weight_packed >> 4).astype(np.float32)
    return np.stack([q_even, q_odd], axis=-1).reshape(weight_packed.shape[0], -1)


def _unpack_mlx_u4(w_u32: mx.array) -> np.ndarray:
    raw = np.asarray(w_u32).view(np.uint8).reshape(w_u32.shape[0], -1)
    return _unpack_u4_ref(raw)


def _save_safetensors_atomic(dst_path: Path, tensors: dict[str, mx.array]) -> int:
    tmp_path = dst_path.parent / f".tmp-{dst_path.name}"
    mx.save_safetensors(str(tmp_path), tensors)
    os.replace(tmp_path, dst_path)
    return int(dst_path.stat().st_size)


def _copy_metadata_files(src_dir: Path, dst_dir: Path) -> list[str]:
    copied: list[str] = []
    for entry in sorted(src_dir.iterdir()):
        if not entry.is_file():
            continue
        if entry.name in _SKIP_METADATA_NAMES or entry.name == "config.json":
            continue
        if entry.name.startswith(".") or entry.name.endswith(_SKIP_METADATA_SUFFIXES):
            continue
        shutil.copy2(entry, dst_dir / entry.name)
        copied.append(entry.name)
    return copied


def _prepare_dst_dir(dst_dir: Path, *, overwrite: bool) -> None:
    if dst_dir.exists():
        existing = list(dst_dir.glob("*.safetensors"))
        if existing and not overwrite:
            raise FileExistsError(
                f"Destination {dst_dir} already has .safetensors files (pass --overwrite)."
            )
        if overwrite:
            for stale in list(dst_dir.glob("*.safetensors*")) + list(dst_dir.glob(".tmp-*")):
                stale.unlink()
    dst_dir.mkdir(parents=True, exist_ok=True)


def _write_shards(
    dst_dir: Path,
    shard_tensors: list[tuple[str, dict[str, mx.array]]],
) -> dict[str, Any]:
    weight_map: dict[str, str] = {}
    total_size = 0
    total = len(shard_tensors)
    for idx, (_label, tensors) in enumerate(shard_tensors, start=1):
        name = "model.safetensors" if total == 1 else f"model-{idx:05d}-of-{total:05d}.safetensors"
        out_path = dst_dir / name
        nbytes = _save_safetensors_atomic(out_path, tensors)
        total_size += nbytes
        for k in sorted(tensors):
            weight_map[k] = name
    if total > 1:
        idx_path = dst_dir / "model.safetensors.index.json"
        idx_path.write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return {"shards": total, "tensors": len(weight_map), "bytes": total_size}


def _should_quantize_bf16_key(
    sanitized_key: str,
    shape: tuple[int, ...],
    *,
    is_assistant: bool,
    group_size: int,
) -> bool:
    if len(shape) != 2 or not sanitized_key.endswith(".weight"):
        return False
    if shape[1] % group_size != 0:
        return False
    if is_assistant:
        if sanitized_key in (
            "candidate_selector.predecessor_codebook.weight",
            "candidate_selector.successor_codebook.weight",
        ):
            return False
        return (
            sanitized_key == "fc.weight"
            or sanitized_key == "candidate_selector.hidden_projection.weight"
            or ".self_attn.q_proj." in sanitized_key
            or ".self_attn.k_proj." in sanitized_key
            or ".self_attn.v_proj." in sanitized_key
            or ".self_attn.o_proj." in sanitized_key
            or ".mlp.gate_proj." in sanitized_key
            or ".mlp.up_proj." in sanitized_key
            or ".mlp.down_proj." in sanitized_key
            or ".kernel_projection." in sanitized_key
        )
    # Target: quantize LM embeddings, lm_head, and decoder linears; keep vision in BF16.
    if sanitized_key.startswith(("vision_tower.", "vision_adapter.", "vision_projection.", "perception_emb_norm.")):
        return False
    return (
        sanitized_key == "language_model.lm_head.weight"
        or sanitized_key == "language_model.model.embed_tokens.weight"
        or ".self_attn." in sanitized_key
        or ".mlp." in sanitized_key
    )


def pack_int4_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    dst_group_size: int = 64,
    overwrite: bool = False,
    verify: bool = False,
) -> dict[str, Any]:
    """Pack a Muse-Glimmer 1.5 QAD INT4 checkpoint losslessly for native MLX."""
    src_dir = src_dir.expanduser().resolve()
    dst_dir = dst_dir.expanduser().resolve()
    if src_dir == dst_dir:
        raise ValueError("Source and destination directories must differ.")
    if dst_group_size not in (64, 128):
        raise ValueError(f"Unsupported dst_group_size={dst_group_size}; choose 64 or 128.")

    t0 = time.perf_counter()
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    is_assistant = _is_dflash2_assistant(cfg)
    _prepare_dst_dir(dst_dir, overwrite=overwrite)
    raw_wm, raw_shards = _discover_weight_map(src_dir)

    quant_overrides: dict[str, dict[str, Any]] = {}
    counts = defaultdict(int)
    verified_kinds: set[str] = set()
    weight_map: dict[str, str] = {}
    total_size = 0
    total_shards = len(raw_shards)
    pending_modules: dict[str, dict[str, tuple[str, np.ndarray]]] = defaultdict(dict)

    for shard_idx, shard_path in enumerate(raw_shards, start=1):
        print(f"[{shard_idx}/{total_shards}] Packing {shard_path.name} ...")
        raw = _load_shard_numpy(shard_path)
        packed_modules: dict[str, dict[str, tuple[str, np.ndarray]]] = defaultdict(dict)
        plain_keys: list[str] = []

        for key in raw:
            if key.endswith(_QUANT_SUFFIXES):
                prefix, suffix = key.rsplit(".", 1)
                pending_modules[prefix][suffix] = raw[key]
            elif key.endswith(".weight"):
                prefix = key[:-7]
                if f"{prefix}.weight_scale" in raw_wm:
                    pending_modules[prefix]["weight"] = raw[key]
                else:
                    plain_keys.append(key)
            else:
                plain_keys.append(key)

        for prefix in list(pending_modules):
            parts = pending_modules[prefix]
            complete_frac = {"weight_packed", "weight_scale", "weight_offset"} <= parts.keys()
            complete_v4 = {"weight_packed", "weight_scale", "weight_min"} <= parts.keys()
            complete_v8 = (
                "weight" in parts
                and "weight_scale" in parts
                and f"{prefix}.weight_packed" not in raw_wm
            )
            if complete_frac or complete_v4 or complete_v8:
                packed_modules[prefix] = pending_modules.pop(prefix)

        out_tensors: dict[str, mx.array] = {}
        # Handle plain tensors
        for key in plain_keys:
            san_key = _sanitize_key(key, is_assistant=is_assistant)
            if san_key is None:
                continue
            tag, arr = raw[key]
            out_tensors[san_key] = _np_to_mx(tag, arr)
            counts["plain"] += 1

        # Handle quantized modules
        for prefix, parts in sorted(packed_modules.items()):
            san_prefix = _sanitize_module_prefix(prefix, is_assistant=is_assistant)
            if "weight_packed" in parts and "weight_offset" in parts:
                _, w_p = parts["weight_packed"]
                _, w_s = parts["weight_scale"]
                _, w_o = parts["weight_offset"]
                src_gs = (w_p.shape[1] * 2) // w_s.shape[1]
                mlx_q = convert_fractional_q4_to_mlx(
                    w_p, w_s, w_o, src_group_size=src_gs, dst_group_size=dst_group_size
                )
                out_tensors[f"{san_prefix}.weight"] = mlx_q[0]
                out_tensors[f"{san_prefix}.scales"] = mlx_q[1]
                out_tensors[f"{san_prefix}.biases"] = mlx_q[2]
                counts["fractional_q4"] += 1
                if verify and "fractional_q4" not in verified_kinds:
                    row_slice = slice(0, min(64, w_p.shape[0]))
                    q_ref = _unpack_u4_ref(w_p[row_slice])
                    s_ref = np.repeat(w_s[row_slice].astype(np.float32), src_gs, axis=-1)
                    o_ref = np.repeat(w_o[row_slice].astype(np.float32), src_gs, axis=-1)
                    ref_f32 = (q_ref + o_ref) * s_ref
                    _verify_dequant_pair(
                        f"fractional_q4:{san_prefix}",
                        (mlx_q[0][row_slice], mlx_q[1][row_slice], mlx_q[2][row_slice]),
                        ref_f32,
                        group_size=dst_group_size,
                        bits=4,
                        code_check=(_unpack_mlx_u4(mlx_q[0][row_slice]), q_ref),
                    )
                    verified_kinds.add("fractional_q4")
            elif "weight_packed" in parts and "weight_min" in parts:
                _, w_p = parts["weight_packed"]
                _, w_s = parts["weight_scale"]
                _, w_m = parts["weight_min"]
                gs = (w_p.shape[1] * 2) // w_s.shape[1]
                mlx_q = convert_vision_int4_affine_to_mlx(w_p, w_s, w_m)
                out_tensors[f"{san_prefix}.weight"] = mlx_q[0]
                out_tensors[f"{san_prefix}.scales"] = mlx_q[1]
                out_tensors[f"{san_prefix}.biases"] = mlx_q[2]
                quant_overrides[san_prefix] = {"group_size": int(gs), "bits": 4, "mode": "affine"}
                counts["vision_int4"] += 1
                if verify and "vision_int4" not in verified_kinds:
                    row_slice = slice(0, min(64, w_p.shape[0]))
                    q_ref = _unpack_u4_ref(w_p[row_slice])
                    s_ref = np.repeat(w_s[row_slice].astype(np.float32), gs, axis=-1)
                    m_ref = np.repeat(w_m[row_slice].astype(np.float32), gs, axis=-1)
                    ref_f32 = q_ref * s_ref + m_ref
                    _verify_dequant_pair(
                        f"vision_int4:{san_prefix}",
                        (mlx_q[0][row_slice], mlx_q[1][row_slice], mlx_q[2][row_slice]),
                        ref_f32,
                        group_size=int(gs),
                        bits=4,
                        code_check=(_unpack_mlx_u4(mlx_q[0][row_slice]), q_ref),
                    )
                    verified_kinds.add("vision_int4")
            elif "weight" in parts and "weight_scale" in parts:
                _, w_i8 = parts["weight"]
                _, w_s = parts["weight_scale"]
                gs = w_i8.shape[1] // w_s.shape[1]
                mlx_q = convert_vision_int8_symmetric_to_mlx(w_i8, w_s)
                out_tensors[f"{san_prefix}.weight"] = mlx_q[0]
                out_tensors[f"{san_prefix}.scales"] = mlx_q[1]
                out_tensors[f"{san_prefix}.biases"] = mlx_q[2]
                quant_overrides[san_prefix] = {"group_size": int(gs), "bits": 8, "mode": "affine"}
                counts["vision_int8"] += 1
                if verify and "vision_int8" not in verified_kinds:
                    row_slice = slice(0, min(64, w_i8.shape[0]))
                    s_ref = np.repeat(w_s[row_slice].astype(np.float32), gs, axis=-1)
                    ref_f32 = w_i8[row_slice].astype(np.float32) * s_ref
                    got_u8 = np.asarray(mlx_q[0][row_slice]).view(np.uint8).reshape(row_slice.stop, -1)
                    ref_u8 = (w_i8[row_slice].astype(np.int16) + 128).astype(np.uint8)
                    _verify_dequant_pair(
                        f"vision_int8:{san_prefix}",
                        (mlx_q[0][row_slice], mlx_q[1][row_slice], mlx_q[2][row_slice]),
                        ref_f32,
                        group_size=int(gs),
                        bits=8,
                        code_check=(got_u8, ref_u8),
                    )
                    verified_kinds.add("vision_int8")
            else:
                raise ValueError(f"Unexpected quantized tensor group for {prefix!r}: {sorted(parts)}")

        mx.eval(list(out_tensors.values()))
        out_name = (
            "model.safetensors"
            if total_shards == 1
            else f"model-{shard_idx:05d}-of-{total_shards:05d}.safetensors"
        )
        nbytes = _save_safetensors_atomic(dst_dir / out_name, out_tensors)
        total_size += nbytes
        for k in sorted(out_tensors):
            weight_map[k] = out_name
        del raw, out_tensors
        mx.clear_cache()

    if pending_modules:
        raise ValueError(
            f"Incomplete quantized tensor group(s) across shards: "
            f"{ {k: sorted(v) for k, v in sorted(pending_modules.items())} }"
        )

    if total_shards > 1:
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    out_cfg = dict(cfg)
    out_cfg.pop("quantization_config", None)
    quant_block: dict[str, Any] = {
        "group_size": int(dst_group_size),
        "bits": 4,
        "mode": "affine",
    }
    quant_block.update(sorted(quant_overrides.items()))
    out_cfg["quantization"] = quant_block
    (dst_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    copied = _copy_metadata_files(src_dir, dst_dir)
    elapsed = time.perf_counter() - t0
    summary = {
        "mode": "int4",
        "is_assistant": is_assistant,
        "dst_dir": str(dst_dir),
        "shards": total_shards,
        "bytes": total_size,
        "counts": dict(counts),
        "overrides": len(quant_overrides),
        "copied_files": copied,
        "elapsed_s": round(elapsed, 2),
        "source_keys": len(raw_wm),
    }
    print(f"Done in {elapsed:.1f}s: {total_size / (1 << 30):.2f} GiB -> {dst_dir} ({dict(counts)})")
    return summary


def quantize_bf16_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    bits: int = 8,
    group_size: int = 64,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream-quantize a BF16 Muse-Glimmer target or DFlash-2 assistant for native MLX."""
    src_dir = src_dir.expanduser().resolve()
    dst_dir = dst_dir.expanduser().resolve()
    if src_dir == dst_dir:
        raise ValueError("Source and destination directories must differ.")
    if bits not in (4, 8):
        raise ValueError(f"Unsupported bits={bits}; choose 4 or 8.")
    if group_size not in (32, 64, 128):
        raise ValueError(f"Unsupported group_size={group_size}.")

    t0 = time.perf_counter()
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    is_assistant = _is_dflash2_assistant(cfg)
    _prepare_dst_dir(dst_dir, overwrite=overwrite)
    raw_wm, raw_shards = _discover_weight_map(src_dir)

    weight_map: dict[str, str] = {}
    total_size = 0
    total_shards = len(raw_shards)
    counts = defaultdict(int)

    for shard_idx, shard_path in enumerate(raw_shards, start=1):
        print(f"[{shard_idx}/{total_shards}] Quantizing {shard_path.name} ({bits}-bit g{group_size}) ...")
        raw = _load_shard_numpy(shard_path)
        out_tensors: dict[str, mx.array] = {}
        for key in sorted(raw):
            san_key = _sanitize_key(key, is_assistant=is_assistant)
            if san_key is None:
                continue
            tag, arr = raw[key]
            mx_arr = _np_to_mx(tag, arr)
            if _should_quantize_bf16_key(
                san_key, tuple(mx_arr.shape), is_assistant=is_assistant, group_size=group_size
            ):
                wq, sc, bi = mx.quantize(mx_arr, group_size=group_size, bits=bits, mode="affine")
                base = san_key[: -len(".weight")]
                out_tensors[san_key] = wq
                out_tensors[f"{base}.scales"] = sc
                out_tensors[f"{base}.biases"] = bi
                counts["quantized"] += 1
            else:
                out_tensors[san_key] = mx_arr
                counts["kept_fp"] += 1

        mx.eval(list(out_tensors.values()))
        out_name = (
            "model.safetensors"
            if total_shards == 1
            else f"model-{shard_idx:05d}-of-{total_shards:05d}.safetensors"
        )
        nbytes = _save_safetensors_atomic(dst_dir / out_name, out_tensors)
        total_size += nbytes
        for k in sorted(out_tensors):
            weight_map[k] = out_name
        del raw, out_tensors
        mx.clear_cache()

    if total_shards > 1:
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    out_cfg = dict(cfg)
    out_cfg.pop("quantization_config", None)
    out_cfg["quantization"] = {
        "group_size": int(group_size),
        "bits": int(bits),
        "mode": "affine",
    }
    (dst_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    copied = _copy_metadata_files(src_dir, dst_dir)
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s: {total_size / (1 << 30):.2f} GiB -> {dst_dir} ({dict(counts)})")
    return {
        "mode": "quantize",
        "bits": bits,
        "group_size": group_size,
        "is_assistant": is_assistant,
        "dst_dir": str(dst_dir),
        "shards": total_shards,
        "bytes": total_size,
        "counts": dict(counts),
        "copied_files": copied,
        "elapsed_s": round(elapsed, 2),
        "source_keys": len(raw_wm),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src_dir", type=Path, help="Source Hugging Face checkpoint directory.")
    parser.add_argument("dst_dir", type=Path, help="Destination MLX checkpoint directory.")
    parser.add_argument(
        "--mode",
        choices=("int4", "quantize"),
        default="int4",
        help="'int4' for lossless QAD INT4 packing, 'quantize' for BF16->MLX affine quantization.",
    )
    parser.add_argument("--bits", type=int, default=8, choices=(4, 8), help="Bits for --mode quantize.")
    parser.add_argument(
        "--group-size",
        type=int,
        default=64,
        choices=(32, 64, 128),
        help="Target group size (64 or 128 for --mode int4).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing destination shards.")
    parser.add_argument("--verify", action="store_true", help="Verify bit-exact codes and dequant accuracy.")
    args = parser.parse_args(argv)

    if args.mode == "int4":
        pack_int4_checkpoint(
            args.src_dir,
            args.dst_dir,
            dst_group_size=args.group_size,
            overwrite=args.overwrite,
            verify=args.verify,
        )
    else:
        quantize_bf16_checkpoint(
            args.src_dir,
            args.dst_dir,
            bits=args.bits,
            group_size=args.group_size,
            overwrite=args.overwrite,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
