#!/usr/bin/env python3
"""Losslessly pre-pack a raw Mistral 5 (NemoChonk Nano / Flash) checkpoint for fast MLX loading.

Raw consolidated Mistral 5 checkpoints store each of the 512 routed MXFP4 experts
as separate safetensors keys (60,861 keys on Nano; 77,432 keys on Flash) scattered
across multiple shards, causing tens of thousands of tiny reads and load-time
re-stacking.

This script streams each raw shard sequentially once, applies the exact canonical
``sanitize_mistral5_weights`` and ``sanitize_mistral5_mtp_weights`` transforms
one logical block at a time (bounded RAM), and writes:
- block-contiguous MLX-native shards ``model-00001-of-NNNNN.safetensors``
  (~1,150 pre-stacked MXFP4/BF16 tensors instead of 60k+ keys),
- an isolated ``model-mtp.safetensors`` shard for bundled MTP (when present),
- standard ``model.safetensors.index.json`` plus copied ``params.json`` /
  ``tekken.json`` / tokenizer metadata.

Weights are bit-identical to runtime sanitization (zero re-quantization).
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

from heylook_llm.modality_detect import is_mistral5_params, normalize_mistral5_params
from heylook_llm.models.mistral5.config import Mistral5ModelConfig
from heylook_llm.models.mistral5.model import sanitize_mistral5_weights
from heylook_llm.models.mistral5.mtp import sanitize_mistral5_mtp_weights

_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "vision_language_adapter.",
    "pre_mm_projector_norm.",
)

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
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
        ".DS_Store",
    }
)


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


def _load_shard_sequential(
    shard_path: Path,
    wanted_keys: Optional[set[str]] = None,
    *,
    chunk_bytes: int = 32 * 1024 * 1024,
) -> dict[str, mx.array]:
    """Read a safetensors shard sequentially once into RAM and extract MLX arrays.

    Avoids tens of thousands of tiny random ``pread`` calls when reading raw
    Mistral checkpoints from SMB/NAS volumes.
    """
    header, data_offset = _read_safetensors_header(shard_path)
    file_size = shard_path.stat().st_size
    payload_size = file_size - data_offset
    if payload_size < 0:
        raise ValueError(f"Invalid payload size for {shard_path}")

    buf = bytearray(payload_size)
    mv = memoryview(buf)
    with shard_path.open("rb") as fh:
        fh.seek(data_offset)
        pos = 0
        while pos < payload_size:
            end = min(pos + chunk_bytes, payload_size)
            nread = fh.readinto(mv[pos:end])
            if not nread:
                raise EOFError(
                    f"Unexpected EOF reading {shard_path} at byte {pos}/{payload_size}"
                )
            pos += nread

    tensors: dict[str, mx.array] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if wanted_keys is not None and key not in wanted_keys:
            continue
        dtype_tag = meta["dtype"]
        spec = _SAFETENSORS_DTYPE_MAP.get(dtype_tag)
        if spec is None:
            raise ValueError(
                f"Unsupported safetensors dtype {dtype_tag!r} for key {key!r} in {shard_path}"
            )
        np_dtype, mx_view_dtype = spec
        start, stop = meta["data_offsets"]
        shape = tuple(int(dim) for dim in meta["shape"])
        np_arr = np.frombuffer(mv[start:stop], dtype=np_dtype).reshape(shape)
        arr = mx.array(np_arr)
        if dtype_tag == "BF16":
            arr = arr.view(mx.bfloat16)
        elif mx_view_dtype is not None and arr.dtype != mx_view_dtype:
            arr = arr.astype(mx_view_dtype)
        tensors[key] = arr

    if tensors:
        mx.eval(list(tensors.values()))
    mv.release()
    del buf
    return tensors


def _discover_raw_weight_map(src_dir: Path) -> tuple[dict[str, str], list[Path]]:
    for index_name in (
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
    ):
        idx_path = src_dir / index_name
        if not idx_path.is_file():
            continue
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = data.get("weight_map")
        if isinstance(wm, dict) and wm:
            shards = [
                src_dir / name
                for name in sorted(set(wm.values()))
                if (src_dir / name).is_file()
            ]
            if len(shards) != len(set(wm.values())):
                missing = sorted(
                    name for name in set(wm.values()) if not (src_dir / name).is_file()
                )
                raise FileNotFoundError(
                    f"Missing shard(s) referenced by {index_name}: {missing}"
                )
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


def _build_slot_to_block_map(cfg: Mistral5ModelConfig) -> dict[int, int]:
    slots: dict[int, int] = {}
    for block_idx, (slot_i, _mixer, ffn) in enumerate(cfg.text_config.blocks):
        slots[slot_i] = block_idx
        if ffn:
            slots[slot_i + 1] = block_idx
    return slots


def _classify_raw_key(key: str, slot_to_block: dict[int, int]) -> str:
    if key.startswith(("mtp_", "mtp.")):
        return "mtp"
    if key.startswith(_VISION_PREFIXES):
        return "vision"
    if key.startswith("layers."):
        slot = int(key.split(".", 2)[1])
        block_idx = slot_to_block.get(slot)
        if block_idx is None:
            raise ValueError(f"Raw layer slot {slot} in key {key!r} not in blocks map")
        return f"block:{block_idx:04d}"
    return "root"


def _tensor_nbytes(arr: mx.array) -> int:
    return int(arr.size) * int(arr.dtype.size)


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
        if entry.name in _SKIP_METADATA_NAMES:
            continue
        if entry.name.startswith(".") or entry.name.endswith(_SKIP_METADATA_SUFFIXES):
            continue
        shutil.copy2(entry, dst_dir / entry.name)
        copied.append(entry.name)
    return copied


def pack_mistral5_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    max_shard_gb: float = 5.0,
    include_mtp: bool = True,
    overwrite: bool = False,
    verify: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Pack a raw Mistral 5 checkpoint into block-contiguous MLX-native shards."""
    src_dir = Path(src_dir).expanduser().resolve()
    dst_dir = Path(dst_dir).expanduser().resolve()
    if src_dir == dst_dir:
        raise ValueError("Source and destination directories must differ.")

    params_path = src_dir / "params.json"
    if not params_path.is_file():
        raise FileNotFoundError(f"Expected Mistral 5 params.json in {src_dir}")
    raw_params = json.loads(params_path.read_text(encoding="utf-8"))
    if not is_mistral5_params(raw_params):
        raise ValueError(f"{params_path} is not a Mistral 5 params.json checkpoint.")

    norm_cfg = normalize_mistral5_params(raw_params)
    model_cfg = Mistral5ModelConfig.from_dict(norm_cfg)
    text_cfg = model_cfg.text_config
    blocks = list(text_cfg.blocks)
    vision_heads = (
        model_cfg.vision_config.num_attention_heads
        if model_cfg.vision_config is not None
        else None
    )

    if dst_dir.exists():
        existing_weights = list(dst_dir.glob("*.safetensors"))
        if existing_weights and not overwrite:
            raise FileExistsError(
                f"Destination {dst_dir} already has .safetensors files (pass --overwrite)."
            )
        if overwrite:
            for stale in dst_dir.glob("*.safetensors*"):
                stale.unlink()
            for stale in dst_dir.glob(".tmp-*.safetensors"):
                stale.unlink()
    dst_dir.mkdir(parents=True, exist_ok=True)

    raw_wm, raw_shards = _discover_raw_weight_map(src_dir)
    slot_to_block = _build_slot_to_block_map(model_cfg)

    unit_expected: dict[str, int] = defaultdict(int)
    shard_wanted: dict[str, set[str]] = defaultdict(set)
    skipped_mtp = 0
    for key, shard_name in raw_wm.items():
        unit = _classify_raw_key(key, slot_to_block)
        if unit == "mtp" and not include_mtp:
            skipped_mtp += 1
            continue
        unit_expected[unit] += 1
        shard_wanted[shard_name].add(key)

    max_shard_bytes = max(1, int(float(max_shard_gb) * (1 << 30)))
    t_start = time.perf_counter()

    if verbose:
        print(
            f"[pack_mistral5] {src_dir.name} -> {dst_dir}\n"
            f"  blocks={len(blocks)} | raw_keys={len(raw_wm)} "
            f"| raw_shards={len(raw_shards)} | include_mtp={include_mtp} "
            f"| max_shard_gb={max_shard_gb:.2f}",
            flush=True,
        )

    pending: dict[str, dict[str, mx.array]] = defaultdict(dict)
    pending_packed_blocks: dict[str, dict[str, mx.array]] = {}
    output_weight_map: dict[str, str] = {}
    total_payload_bytes = 0
    trunk_tmp_shards: list[tuple[Path, list[str]]] = []
    current_shard_tensors: dict[str, mx.array] = {}
    current_shard_bytes = 0
    mtp_shard_bytes = 0
    mtp_tensor_count = 0

    # Keep decoder blocks contiguous in shard order for multi-Mac pipeline sharding,
    # while flushing root/vision/MTP immediately into dedicated shards so block
    # packing never stalls waiting for a late-shard root tensor (e.g. norm/output).
    block_unit_order = [
        f"block:{b:04d}"
        for b in range(len(blocks))
        if f"block:{b:04d}" in unit_expected
    ]
    next_block_idx = 0
    flushed_blocks: set[str] = set()
    pending_packed_block_bytes = 0
    max_pending_block_bytes = max(2 * max_shard_bytes, 16 * (1 << 30))

    def _flush_current_trunk_shard() -> None:
        nonlocal current_shard_bytes
        if not current_shard_tensors:
            return
        idx = len(trunk_tmp_shards) + 1
        tmp_name = f"tmp-trunk-{idx:05d}.safetensors"
        tmp_path = dst_dir / tmp_name
        written = _save_safetensors_atomic(tmp_path, current_shard_tensors)
        keys = sorted(current_shard_tensors.keys())
        trunk_tmp_shards.append((tmp_path, keys))
        if verbose:
            print(
                f"  wrote trunk shard #{idx} ({len(keys)} tensors, "
                f"{written / (1 << 30):.2f} GiB)",
                flush=True,
            )
        current_shard_tensors.clear()
        current_shard_bytes = 0
        mx.clear_cache()

    def _append_block_to_trunk(unit: str) -> None:
        nonlocal current_shard_bytes, total_payload_bytes, pending_packed_block_bytes
        packed = pending_packed_blocks.pop(unit)
        flushed_blocks.add(unit)
        unit_bytes = sum(_tensor_nbytes(arr) for arr in packed.values())
        pending_packed_block_bytes = max(0, pending_packed_block_bytes - unit_bytes)
        if current_shard_tensors and (current_shard_bytes + unit_bytes > max_shard_bytes):
            _flush_current_trunk_shard()
        current_shard_tensors.update(packed)
        current_shard_bytes += unit_bytes
        total_payload_bytes += unit_bytes
        del packed

    def _drain_ready_ordered_blocks(*, force: bool = False) -> None:
        nonlocal next_block_idx
        while next_block_idx < len(block_unit_order):
            unit = block_unit_order[next_block_idx]
            if unit in flushed_blocks:
                next_block_idx += 1
                continue
            if unit not in pending_packed_blocks:
                break
            next_block_idx += 1
            _append_block_to_trunk(unit)
        # Bound peak RAM if a raw checkpoint puts early blocks in very late shards.
        if pending_packed_blocks and (
            force or pending_packed_block_bytes > max_pending_block_bytes
        ):
            for unit in sorted(pending_packed_blocks):
                _append_block_to_trunk(unit)
                if not force and pending_packed_block_bytes <= max_pending_block_bytes // 2:
                    break
            _flush_current_trunk_shard()

    for shard_idx, shard_path in enumerate(raw_shards, start=1):
        wanted = shard_wanted.get(shard_path.name)
        if not wanted:
            continue
        t_sh = time.perf_counter()
        shard_tensors = _load_shard_sequential(shard_path, wanted)
        if verbose:
            gib = shard_path.stat().st_size / (1 << 30)
            dt = max(time.perf_counter() - t_sh, 1e-6)
            print(
                f"  read raw shard {shard_idx}/{len(raw_shards)} ({shard_path.name}, "
                f"{gib:.2f} GiB, {len(shard_tensors)} keys) in {dt:.1f}s "
                f"({gib * 1024 / dt:.0f} MiB/s)",
                flush=True,
            )

        touched_units: set[str] = set()
        for key, arr in shard_tensors.items():
            unit = _classify_raw_key(key, slot_to_block)
            pending[unit][key] = arr
            touched_units.add(unit)
        shard_tensors.clear()
        del shard_tensors

        for unit in sorted(touched_units):
            if len(pending[unit]) != unit_expected[unit]:
                continue
            raw_unit = pending.pop(unit)
            if unit == "mtp":
                packed_mtp = sanitize_mistral5_mtp_weights(raw_unit, text_cfg)
                mtp_out = {f"mtp.{k}": v for k, v in packed_mtp.items()}
                mx.eval(list(mtp_out.values()))
                mtp_bytes = sum(_tensor_nbytes(arr) for arr in mtp_out.values())
                mtp_path = dst_dir / "model-mtp.safetensors"
                mtp_shard_bytes = _save_safetensors_atomic(mtp_path, mtp_out)
                mtp_tensor_count = len(mtp_out)
                total_payload_bytes += mtp_bytes
                for k in sorted(mtp_out):
                    output_weight_map[k] = "model-mtp.safetensors"
                if verbose:
                    print(
                        f"  wrote model-mtp.safetensors ({mtp_tensor_count} tensors, "
                        f"{mtp_shard_bytes / (1 << 30):.2f} GiB)",
                        flush=True,
                    )
                raw_unit.clear()
                packed_mtp.clear()
                mtp_out.clear()
                del raw_unit, packed_mtp, mtp_out
                mx.clear_cache()
            elif unit in ("root", "vision"):
                packed = sanitize_mistral5_weights(
                    raw_unit,
                    text_cfg,
                    vision_num_heads=vision_heads,
                    include_vision=(vision_heads is not None),
                )
                mx.eval(list(packed.values()))
                unit_bytes = sum(_tensor_nbytes(arr) for arr in packed.values())
                shard_name = f"model-{unit}.safetensors"
                written = _save_safetensors_atomic(dst_dir / shard_name, packed)
                total_payload_bytes += unit_bytes
                for k in sorted(packed):
                    output_weight_map[k] = shard_name
                if verbose:
                    print(
                        f"  wrote {shard_name} ({len(packed)} tensors, "
                        f"{written / (1 << 30):.2f} GiB)",
                        flush=True,
                    )
                raw_unit.clear()
                packed.clear()
                del raw_unit, packed
                mx.clear_cache()
            else:
                packed = sanitize_mistral5_weights(
                    raw_unit,
                    text_cfg,
                    vision_num_heads=vision_heads,
                    include_vision=(vision_heads is not None),
                )
                mx.eval(list(packed.values()))
                raw_unit.clear()
                del raw_unit
                pending_packed_block_bytes += sum(
                    _tensor_nbytes(arr) for arr in packed.values()
                )
                pending_packed_blocks[unit] = packed
                _drain_ready_ordered_blocks()
                mx.clear_cache()

    if pending:
        leftover = {u: len(v) for u, v in pending.items()}
        raise RuntimeError(f"Unresolved raw units after reading all shards: {leftover}")
    _drain_ready_ordered_blocks(force=True)
    if pending_packed_blocks:
        raise RuntimeError(
            f"Unflushed packed block units: {sorted(pending_packed_blocks)}"
        )
    _flush_current_trunk_shard()

    total_trunk_shards = len(trunk_tmp_shards)
    for idx, (tmp_path, keys) in enumerate(trunk_tmp_shards, start=1):
        final_name = f"model-{idx:05d}-of-{total_trunk_shards:05d}.safetensors"
        os.replace(tmp_path, dst_dir / final_name)
        for key in keys:
            output_weight_map[key] = final_name

    copied_meta = _copy_metadata_files(src_dir, dst_dir)

    index_payload = {
        "metadata": {
            "total_size": total_payload_bytes,
            "heylook_packed_mistral5": "1",
            "source_raw_keys": str(len(raw_wm)),
            "packed_keys": str(len(output_weight_map)),
        },
        "weight_map": dict(sorted(output_weight_map.items())),
    }
    tmp_index = dst_dir / ".tmp-model.safetensors.index.json"
    tmp_index.write_text(
        json.dumps(index_payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp_index, dst_dir / "model.safetensors.index.json")

    elapsed = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "raw_keys": len(raw_wm),
        "skipped_mtp_keys": skipped_mtp,
        "packed_keys": len(output_weight_map),
        "trunk_shards": total_trunk_shards,
        "mtp_tensors": mtp_tensor_count,
        "mtp_shard_bytes": mtp_shard_bytes,
        "total_payload_bytes": total_payload_bytes,
        "copied_metadata": copied_meta,
        "elapsed_s": round(elapsed, 2),
    }

    if verify:
        from heylook_llm.models.mistral5.mtp import (
            has_bundled_mistral5_mtp,
            load_bundled_mistral5_mtp,
        )
        from heylook_llm.models.registry import (
            load_model_and_processor,
            validate_drafter_compatibility,
        )

        t_v = time.perf_counter()
        model, _proc = load_model_and_processor(dst_dir, lazy=True, strict=True)
        verified_mtp = False
        if mtp_tensor_count > 0:
            if not has_bundled_mistral5_mtp(dst_dir):
                raise RuntimeError(
                    f"Packed checkpoint {dst_dir} failed has_bundled_mistral5_mtp()"
                )
            drafter = load_bundled_mistral5_mtp(dst_dir, lazy=True)
            validate_drafter_compatibility(model, drafter, "mtp")
            verified_mtp = True
            del drafter
        del model
        mx.clear_cache()
        summary["verified_lazy"] = True
        summary["verified_mtp"] = verified_mtp
        summary["verify_s"] = round(time.perf_counter() - t_v, 2)

    if verbose:
        print(
            f"[pack_mistral5] DONE in {elapsed:.1f}s | "
            f"{len(raw_wm)} -> {len(output_weight_map)} keys | "
            f"{total_trunk_shards} trunk shards + {'1 MTP shard' if mtp_tensor_count else 'no MTP'} | "
            f"payload={total_payload_bytes / (1 << 30):.2f} GiB",
            flush=True,
        )
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Losslessly pre-pack a raw Mistral 5 checkpoint (params.json + "
            "consolidated shards) into fast MLX-native shards."
        )
    )
    parser.add_argument("src_dir", type=Path, help="Raw Mistral 5 checkpoint directory.")
    parser.add_argument("dst_dir", type=Path, help="Output directory for packed MLX checkpoint.")
    parser.add_argument(
        "--max-shard-gb",
        type=float,
        default=5.0,
        help="Target maximum size in GiB per trunk shard (default: 5.0).",
    )
    parser.add_argument(
        "--no-mtp",
        action="store_true",
        help="Omit bundled MTP weights from the packed checkpoint.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .safetensors files in dst_dir.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run strict lazy load + drafter compatibility check after packing.",
    )
    args = parser.parse_args(argv)
    summary = pack_mistral5_checkpoint(
        args.src_dir,
        args.dst_dir,
        max_shard_gb=args.max_shard_gb,
        include_mtp=not args.no_mtp,
        overwrite=args.overwrite,
        verify=args.verify,
        verbose=True,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
