"""Load-time BF16 / floating-point weight-delta sidecar loader for MLX models.

Applies a compact ``.safetensors`` sidecar (format ``heylook_weight_patch_v1``)
carrying either low-rank factor pairs (``<param>.__delta_a`` and
``<param>.__delta_b``) or dense deltas (``<param>.__delta``) to named
floating-point parameters on a loaded MLX model right after weight loading.

Fail-closed invariants:
- Rejects files missing or disagreeing with ``format == "heylook_weight_patch_v1"``.
- Rejects ``base_model_type`` mismatches when declared in metadata.
- Refuses to mutate quantized parameters (packed integer dtypes or modules
  carrying sibling ``scales`` / ``biases``) so quantized weights stay untouched.
- Rejects missing parameter paths, orphaned low-rank halves, or shape mismatches.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

WEIGHT_PATCH_FORMAT = "heylook_weight_patch_v1"

_SUFFIX_A = ".__delta_a"
_SUFFIX_B = ".__delta_b"
_SUFFIX_DENSE = ".__delta"


@dataclass(frozen=True)
class WeightPatchReport:
    """Observed metadata for a load-time MLX weight patch (basename only)."""

    filename: str
    applied_tensors: int
    low_rank_tensors: int
    dense_tensors: int
    scale: float
    base_model_type: str | None = None
    description: str | None = None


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
        elif isinstance(cur, dict):
            if part not in cur:
                raise ValueError(
                    f"weight_patch: missing key {part!r} in {dotted_path!r}"
                )
            cur = cur[part]
        else:
            if not hasattr(cur, part):
                raise ValueError(
                    f"weight_patch: missing attribute {part!r} in {dotted_path!r}"
                )
            cur = getattr(cur, part)
    leaf = parts[-1]
    if isinstance(cur, dict):
        if leaf not in cur:
            raise ValueError(f"weight_patch: missing leaf key {leaf!r} in {dotted_path!r}")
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


def apply_weight_patch(
    model: Any,
    patch_path: str | Path,
    *,
    scale: float = 1.0,
) -> WeightPatchReport:
    """Validate and apply a ``heylook_weight_patch_v1`` ``.safetensors`` sidecar."""
    import mlx.core as mx

    path = Path(str(patch_path)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"weight_patch_path does not exist or is not a file: {path}")

    scale_f = float(scale)
    if scale_f < 0.0:
        raise ValueError(f"weight_patch_scale must be >= 0.0, got {scale_f}")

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

    # Group tensor entries into low-rank pairs vs dense deltas before mutating anything.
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

    # Validate every target upfront so a bad patch leaves the model untouched.
    planned: list[tuple[Any, str, Any, Any, str]] = []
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
        if _is_quantized_target(parent, leaf, param, mx):
            raise ValueError(
                f"weight_patch: refusing to modify non-floating or quantized parameter {target!r}"
            )
        expected_shape = (int(A.shape[0]), int(B.shape[1]))
        if tuple(param.shape) != expected_shape:
            raise ValueError(
                f"weight_patch: shape mismatch for {target!r}: "
                f"model={tuple(param.shape)}, patch={expected_shape}"
            )
        planned.append((parent, leaf, param, (A, B), "low_rank"))

    for target in sorted(dense):
        D = dense[target]
        parent, leaf, param = _resolve_parent_and_leaf(model, target)
        if _is_quantized_target(parent, leaf, param, mx):
            raise ValueError(
                f"weight_patch: refusing to modify non-floating or quantized parameter {target!r}"
            )
        if tuple(param.shape) != tuple(D.shape):
            raise ValueError(
                f"weight_patch: shape mismatch for {target!r}: "
                f"model={tuple(param.shape)}, patch={tuple(D.shape)}"
            )
        planned.append((parent, leaf, param, D, "dense"))

    if not planned:
        raise ValueError(f"weight_patch: {path.name} contains no weight deltas")

    if scale_f == 0.0:
        logging.info(
            "weight_patch: validated %s (%d targets) with scale=0.0; leaving weights unchanged",
            path.name,
            len(planned),
        )
        return WeightPatchReport(
            filename=path.name,
            applied_tensors=0,
            low_rank_tensors=0,
            dense_tensors=0,
            scale=0.0,
            base_model_type=base_model_type,
            description=meta.get("description") or None,
        )

    updated: list[Any] = []
    n_lr = 0
    n_dense = 0
    for parent, leaf, param, payload, kind in planned:
        if kind == "low_rank":
            A, B = payload
            delta = A.astype(mx.float32) @ B.astype(mx.float32)
            n_lr += 1
        else:
            delta = payload.astype(mx.float32)
            n_dense += 1
        new_w = (param.astype(mx.float32) + scale_f * delta).astype(param.dtype)
        if isinstance(parent, dict):
            parent[leaf] = new_w
        else:
            setattr(parent, leaf, new_w)
        updated.append(new_w)

    mx.eval(*updated)
    logging.info(
        "weight_patch: applied %s (scale=%g, %d low-rank, %d dense)",
        path.name,
        scale_f,
        n_lr,
        n_dense,
    )
    return WeightPatchReport(
        filename=path.name,
        applied_tensors=len(updated),
        low_rank_tensors=n_lr,
        dense_tensors=n_dense,
        scale=scale_f,
        base_model_type=base_model_type,
        description=meta.get("description") or None,
    )
