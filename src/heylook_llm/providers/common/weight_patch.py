"""Load-time and live-scalable weight-delta sidecar loader for MLX models.

Applies a compact ``.safetensors`` sidecar (format ``heylook_weight_patch_v1``)
carrying either low-rank factor pairs (``<param>.__delta_a`` and
``<param>.__delta_b``) or dense deltas (``<param>.__delta``) to named
floating-point parameters -- or, when the patch header explicitly opts in via
``allow_quantized == "true"``, affine-quantized linear weights -- on a loaded
MLX model right after weight loading.

Keeping a lightweight reference to the original touched base tensors (including
original packed ``(weight, scales, biases)`` tuples for affine-quantized
modules) and low-rank factors inside :class:`WeightPatchHandle` allows live
scale adjustments (including ``0.0`` to restore bit-exact stock weights with
zero re-quantization drift) without reloading the base checkpoint from disk.

Fail-closed invariants:
- Rejects files missing or disagreeing with ``format == "heylook_weight_patch_v1"``.
- Rejects ``base_model_type`` mismatches when declared in metadata.
- Refuses to mutate quantized parameters unless metadata explicitly declares
  ``allow_quantized == "true"`` AND the target is a 2-D affine quantized module
  with matching ``(weight, scales, biases, group_size, bits)`` geometry.
- Rejects missing parameter paths, orphaned low-rank halves, or shape mismatches.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Any

WEIGHT_PATCH_FORMAT = "heylook_weight_patch_v1"

_SUFFIX_A = ".__delta_a"
_SUFFIX_B = ".__delta_b"
_SUFFIX_DENSE = ".__delta"
_TRUTHY_META = frozenset({"1", "true", "yes"})


@dataclass(frozen=True)
class _QuantizedBase:
    """Original affine-quantized linear tensors for bit-exact scale=0 restore."""

    weight: Any
    scales: Any
    biases: Any
    group_size: int
    bits: int
    mode: str


@dataclass(frozen=True)
class WeightPatchReport:
    """Observed metadata for an MLX weight patch (basename only)."""

    filename: str
    applied_tensors: int
    low_rank_tensors: int
    dense_tensors: int
    scale: float
    base_model_type: str | None = None
    description: str | None = None
    quantized_tensors: int = 0


class WeightPatchHandle:
    """Live handle retaining original base tensors + deltas for instant rescaling."""

    def __init__(
        self,
        *,
        filename: str,
        base_model_type: str | None,
        description: str | None,
        targets: list[tuple[Any, str, Any, Any, str]],
        scale: float,
    ) -> None:
        self.filename = filename
        self.base_model_type = base_model_type
        self.description = description
        self._targets = targets  # (parent, leaf, base_w_or_qbase, payload, kind)
        self.report: WeightPatchReport = self._apply_scale(float(scale))
        self.scale: float = self.report.scale

    def _apply_scale(self, scale_f: float) -> WeightPatchReport:
        import mlx.core as mx

        if not math.isfinite(scale_f) or scale_f < 0.0:
            raise ValueError(f"weight_patch_scale must be finite and >= 0.0, got {scale_f}")

        if abs(scale_f) < 1e-9:
            restored: list[Any] = []
            for parent, leaf, base_w, _payload, _kind in self._targets:
                if isinstance(base_w, _QuantizedBase):
                    parent.weight = base_w.weight
                    parent.scales = base_w.scales
                    parent.biases = base_w.biases
                    restored.extend([base_w.weight, base_w.scales, base_w.biases])
                elif type(parent) is dict:
                    parent[leaf] = base_w
                    restored.append(base_w)
                else:
                    setattr(parent, leaf, base_w)
                    restored.append(base_w)
            if restored:
                mx.eval(*restored)
            logging.info(
                "weight_patch: %s set to scale=0.0 (stock weights restored across %d targets)",
                self.filename,
                len(self._targets),
            )
            return WeightPatchReport(
                filename=self.filename,
                applied_tensors=0,
                low_rank_tensors=0,
                dense_tensors=0,
                scale=0.0,
                base_model_type=self.base_model_type,
                description=self.description,
                quantized_tensors=0,
            )

        eval_tensors: list[Any] = []
        n_lr = 0
        n_dense = 0
        n_quant = 0
        for parent, leaf, base_w, payload, kind in self._targets:
            if kind == "low_rank":
                A, B = payload
                delta = A.astype(mx.float32) @ B.astype(mx.float32)
                n_lr += 1
            else:
                delta = payload.astype(mx.float32)
                n_dense += 1

            if isinstance(base_w, _QuantizedBase):
                w_fp = mx.dequantize(
                    base_w.weight,
                    base_w.scales,
                    base_w.biases,
                    group_size=base_w.group_size,
                    bits=base_w.bits,
                    mode=base_w.mode,
                ).astype(mx.float32)
                w_edited = (w_fp + scale_f * delta).astype(base_w.scales.dtype)
                wq, sq, bq = mx.quantize(
                    w_edited,
                    group_size=base_w.group_size,
                    bits=base_w.bits,
                    mode=base_w.mode,
                )
                parent.weight = wq
                parent.scales = sq
                parent.biases = bq
                eval_tensors.extend([wq, sq] + ([bq] if bq is not None else []))
                n_quant += 1
            else:
                new_w = (base_w.astype(mx.float32) + scale_f * delta).astype(base_w.dtype)
                if type(parent) is dict:
                    parent[leaf] = new_w
                else:
                    setattr(parent, leaf, new_w)
                eval_tensors.append(new_w)

        if eval_tensors:
            mx.eval(*eval_tensors)
        applied = n_lr + n_dense
        logging.info(
            "weight_patch: applied %s (scale=%g, %d low-rank, %d dense, %d quantized)",
            self.filename,
            scale_f,
            n_lr,
            n_dense,
            n_quant,
        )
        return WeightPatchReport(
            filename=self.filename,
            applied_tensors=applied,
            low_rank_tensors=n_lr,
            dense_tensors=n_dense,
            scale=scale_f,
            base_model_type=self.base_model_type,
            description=self.description,
            quantized_tensors=n_quant,
        )

    def set_scale(self, scale: float) -> WeightPatchReport:
        """Re-apply the patch at ``scale`` relative to the original base tensors."""
        scale_f = float(scale)
        self.report = self._apply_scale(scale_f)
        self.scale = 0.0 if abs(scale_f) < 1e-9 else scale_f
        return self.report


def _resolve_model_types(model: Any) -> set[str]:
    """Collect declared ``model_type`` strings from a loaded MLX model."""
    found: set[str] = set()
    candidates = [
        getattr(model, "config", None),
        getattr(getattr(model, "language_model", None), "config", None),
    ]
    for cfg in candidates:
        if cfg is None:
            continue
        if isinstance(cfg, dict):
            mt = cfg.get("model_type")
            if isinstance(mt, str) and mt:
                found.add(mt)
            tc = cfg.get("text_config")
            if isinstance(tc, dict) and isinstance(tc.get("model_type"), str):
                found.add(tc["model_type"])
        else:
            mt = getattr(cfg, "model_type", None)
            if isinstance(mt, str) and mt:
                found.add(mt)
            tc = getattr(cfg, "text_config", None)
            if isinstance(tc, dict) and isinstance(tc.get("model_type"), str):
                found.add(tc["model_type"])
            elif tc is not None:
                tmt = getattr(tc, "model_type", None)
                if isinstance(tmt, str) and tmt:
                    found.add(tmt)
    return found


def _resolve_parent_and_leaf(root: Any, dotted_path: str) -> tuple[Any, str, Any]:
    """Resolve ``a.b.0.weight`` on ``root`` into ``(parent, leaf_key, value)``."""
    parts = [p for p in dotted_path.split(".") if p]
    if not parts:
        raise ValueError(f"weight_patch: empty parameter path {dotted_path!r}")
    cur: Any = root
    for idx, part in enumerate(parts[:-1]):
        if isinstance(cur, (list, tuple)):
            if not part.isdigit():
                raise ValueError(
                    f"weight_patch: expected integer index at {'.'.join(parts[: idx + 1])!r}"
                )
            pos = int(part)
            if pos < 0 or pos >= len(cur):
                raise ValueError(
                    f"weight_patch: index {pos} out of range at {'.'.join(parts[: idx + 1])!r}"
                )
            cur = cur[pos]
        elif type(cur) is dict:
            if part not in cur:
                raise ValueError(
                    f"weight_patch: missing key {part!r} in {dotted_path!r}"
                )
            cur = cur[part]
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            if not hasattr(cur, part):
                raise ValueError(
                    f"weight_patch: missing attribute {part!r} in {dotted_path!r}"
                )
            cur = getattr(cur, part)
    leaf = parts[-1]
    if type(cur) is dict:
        if leaf not in cur:
            raise ValueError(f"weight_patch: missing leaf key {leaf!r} in {dotted_path!r}")
        return cur, leaf, cur[leaf]
    if isinstance(cur, dict) and leaf in cur:
        return cur, leaf, cur[leaf]
    if not hasattr(cur, leaf):
        raise ValueError(f"weight_patch: missing leaf attribute {leaf!r} in {dotted_path!r}")
    return cur, leaf, getattr(cur, leaf)


def _is_quantized_target(parent: Any, leaf: str, param: Any, mx: Any) -> bool:
    """True if ``param`` looks like a quantized / non-floating weight."""
    if not isinstance(param, mx.array):
        return True
    float_dtypes = (mx.float16, mx.bfloat16, mx.float32)
    if param.dtype not in float_dtypes:
        return True
    if leaf == "weight":
        if isinstance(parent, dict):
            if "scales" in parent or "biases" in parent:
                return True
        else:
            if getattr(parent, "scales", None) is not None or getattr(parent, "biases", None) is not None:
                return True
    return False


def _inspect_affine_quantized_target(
    parent: Any,
    leaf: str,
    param: Any,
    mx: Any,
    target: str,
) -> tuple[_QuantizedBase, tuple[int, int]]:
    """Validate an affine-quantized linear module and return ``(base_snapshot, dequant_shape)``.

    Note: ``mlx.nn.Module`` (including ``nn.QuantizedLinear``) subclasses ``dict``,
    so reject only bare ``type(parent) is dict`` mappings rather than ``isinstance(parent, dict)``.
    """
    if leaf != "weight" or type(parent) is dict:
        raise ValueError(
            f"weight_patch: refusing to modify unsupported quantized parameter {target!r}"
        )
    if not isinstance(param, mx.array) or param.ndim != 2 or param.dtype != mx.uint32:
        raise ValueError(
            f"weight_patch: refusing to modify unsupported quantized parameter {target!r}"
        )

    float_dtypes = (mx.float16, mx.bfloat16, mx.float32)
    scales = getattr(parent, "scales", None)
    biases = getattr(parent, "biases", None)
    bits = getattr(parent, "bits", None)
    group_size = getattr(parent, "group_size", None)
    mode = str(getattr(parent, "mode", "affine") or "affine")

    if (
        mode != "affine"
        or not isinstance(scales, mx.array)
        or scales.ndim != 2
        or scales.dtype not in float_dtypes
        or not isinstance(biases, mx.array)
        or biases.shape != scales.shape
        or biases.dtype != scales.dtype
        or not isinstance(bits, int)
        or isinstance(bits, bool)
        or bits not in (4, 8)
        or not isinstance(group_size, int)
        or isinstance(group_size, bool)
        or group_size <= 0
    ):
        raise ValueError(
            f"weight_patch: refusing to modify unsupported quantized parameter {target!r}"
        )

    pack_factor = 32 // int(bits)
    rows = int(param.shape[0])
    cols = int(param.shape[1]) * pack_factor
    if int(scales.shape[0]) != rows or int(scales.shape[1]) * int(group_size) != cols:
        raise ValueError(
            f"weight_patch: inconsistent quantized scales shape for {target!r}: "
            f"weight={tuple(param.shape)}, scales={tuple(scales.shape)}, "
            f"bits={bits}, group_size={group_size}"
        )

    return (
        _QuantizedBase(
            weight=param,
            scales=scales,
            biases=biases,
            group_size=int(group_size),
            bits=int(bits),
            mode=mode,
        ),
        (rows, cols),
    )


def prepare_weight_patch(
    model: Any,
    patch_path: str | Path,
    *,
    scale: float = 1.0,
) -> WeightPatchHandle:
    """Validate, apply, and return a live-scalable :class:`WeightPatchHandle`."""
    import mlx.core as mx

    path = Path(str(patch_path)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"weight_patch_path does not exist or is not a file: {path}")

    scale_f = float(scale)
    if not math.isfinite(scale_f) or scale_f < 0.0:
        raise ValueError(f"weight_patch_scale must be finite and >= 0.0, got {scale_f}")

    loaded = mx.load(str(path), return_metadata=True)
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        raise ValueError(f"weight_patch: expected safetensors with metadata at {path.name}")
    tensors, metadata = loaded
    meta = dict(metadata or {})

    fmt = meta.get("format")
    if fmt != WEIGHT_PATCH_FORMAT:
        raise ValueError(
            f"weight_patch: unsupported format {fmt!r} in {path.name} "
            f"(expected {WEIGHT_PATCH_FORMAT!r})"
        )

    base_model_type = meta.get("base_model_type") or None
    if base_model_type:
        loaded_types = _resolve_model_types(model)
        if loaded_types and base_model_type not in loaded_types:
            raise ValueError(
                f"weight_patch: {path.name} targets base_model_type={base_model_type!r}, "
                f"but loaded model declares {sorted(loaded_types)}"
            )

    allow_quantized = str(meta.get("allow_quantized") or "").strip().lower() in _TRUTHY_META

    low_rank: dict[str, dict[str, Any]] = {}
    dense: dict[str, Any] = {}
    for key, arr in tensors.items():
        if key.endswith(_SUFFIX_A):
            target = key[: -len(_SUFFIX_A)]
            low_rank.setdefault(target, {})["a"] = arr
        elif key.endswith(_SUFFIX_B):
            target = key[: -len(_SUFFIX_B)]
            low_rank.setdefault(target, {})["b"] = arr
        elif key.endswith(_SUFFIX_DENSE):
            target = key[: -len(_SUFFIX_DENSE)]
            dense[target] = arr
        else:
            raise ValueError(
                f"weight_patch: unrecognized tensor key {key!r} in {path.name} "
                f"(expected suffix {_SUFFIX_A!r}, {_SUFFIX_B!r}, or {_SUFFIX_DENSE!r})"
            )

    overlap = set(low_rank) & set(dense)
    if overlap:
        raise ValueError(
            f"weight_patch: target(s) define both low-rank and dense deltas: {sorted(overlap)}"
        )

    planned: list[tuple[Any, str, Any, Any, str]] = []
    factor_tensors: list[Any] = []
    for target in sorted(low_rank):
        pair = low_rank[target]
        if "a" not in pair or "b" not in pair:
            raise ValueError(f"weight_patch: incomplete low-rank pair for {target!r}")
        A, B = pair["a"], pair["b"]
        if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
            raise ValueError(
                f"weight_patch: incompatible low-rank shapes for {target!r}: "
                f"A={tuple(A.shape)}, B={tuple(B.shape)}"
            )
        parent, leaf, param = _resolve_parent_and_leaf(model, target)
        expected_shape = (int(A.shape[0]), int(B.shape[1]))
        if _is_quantized_target(parent, leaf, param, mx):
            if not allow_quantized:
                raise ValueError(
                    f"weight_patch: refusing to modify non-floating or quantized parameter {target!r}"
                )
            base_state, model_shape = _inspect_affine_quantized_target(
                parent, leaf, param, mx, target
            )
        else:
            base_state = param
            model_shape = tuple(param.shape)
        if model_shape != expected_shape:
            raise ValueError(
                f"weight_patch: shape mismatch for {target!r}: "
                f"model={model_shape}, patch={expected_shape}"
            )
        planned.append((parent, leaf, base_state, (A, B), "low_rank"))
        factor_tensors.extend([A, B])

    for target in sorted(dense):
        D = dense[target]
        if not isinstance(D, mx.array):
            raise ValueError(f"weight_patch: invalid dense tensor for {target!r}")
        parent, leaf, param = _resolve_parent_and_leaf(model, target)
        if _is_quantized_target(parent, leaf, param, mx):
            if not allow_quantized:
                raise ValueError(
                    f"weight_patch: refusing to modify non-floating or quantized parameter {target!r}"
                )
            if D.ndim != 2:
                raise ValueError(
                    f"weight_patch: quantized target {target!r} requires a 2-D dense delta, "
                    f"got {tuple(D.shape)}"
                )
            base_state, model_shape = _inspect_affine_quantized_target(
                parent, leaf, param, mx, target
            )
        else:
            base_state = param
            model_shape = tuple(param.shape)
        if model_shape != tuple(D.shape):
            raise ValueError(
                f"weight_patch: shape mismatch for {target!r}: "
                f"model={model_shape}, patch={tuple(D.shape)}"
            )
        planned.append((parent, leaf, base_state, D, "dense"))
        factor_tensors.append(D)

    if not planned:
        raise ValueError(f"weight_patch: {path.name} contains no weight deltas")

    # Materialize loaded patch factors on the load stream so cross-thread
    # set_scale() calls never read lazy un-evaluated arrays (.claude/rules/mlx.md).
    if factor_tensors:
        mx.eval(*factor_tensors)

    return WeightPatchHandle(
        filename=path.name,
        base_model_type=base_model_type,
        description=meta.get("description") or None,
        targets=planned,
        scale=scale_f,
    )


def apply_weight_patch(
    model: Any,
    patch_path: str | Path,
    *,
    scale: float = 1.0,
) -> WeightPatchReport:
    """Validate and apply a ``heylook_weight_patch_v1`` ``.safetensors`` sidecar."""
    return prepare_weight_patch(model, patch_path, scale=scale).report
