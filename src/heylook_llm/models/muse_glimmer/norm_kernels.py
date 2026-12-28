"""Fused FP32 CenteredRMSNorm + residual Metal kernel for Muse-Glimmer (1.0 & 1.5).

Zero ``mlx_vlm`` or ``providers/`` imports. Controlled by ``HEYLOOK_MUSE_NORM_KERNEL``
(default on; set to ``0`` to fall back to compiled ``_centered_rms_norm``).
"""

from __future__ import annotations

import functools
from typing import Any

import mlx.core as mx

from .._primitives.capabilities import env_enabled

ENV_MUSE_NORM_KERNEL = "HEYLOOK_MUSE_NORM_KERNEL"
_MAX_THREADS = 1024

_HEADER = """
template <int D, int GROUPS>
float row_scale(
    float total,
    float eps,
    uint lane,
    uint group,
    threadgroup float* sums,
    threadgroup float* scale) {
    total = simd_sum(total);
    if (lane == 0) sums[group] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        total = simd_sum(lane < GROUPS ? sums[lane] : 0.0f);
        if (lane == 0) scale[0] = metal::precise::rsqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scale[0];
}
"""

_NORM_ADD = """
    using V = vec<T, 4>;
    constexpr int CELLS = D / 4;
    constexpr int STEPS = (CELLS + THREADS - 1) / THREADS;
    const long row = long(threadgroup_position_in_grid.x) * CELLS;
    const int first = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const uint group = simdgroup_index_in_threadgroup;
    threadgroup float sums[32];
    threadgroup float scale[1];
    const device V* in = (const device V*)y + row;
    const device V* residual = (const device V*)r + row;
    device V* hidden = (device V*)h_out + row;
    float4 held[STEPS];

    float total = 0.0f;
    for (int s = 0; s < STEPS; ++s) {
        const int cell = s * THREADS + first;
        held[s] = cell < CELLS ? float4(in[cell]) : float4(0.0f);
        total += dot(held[s], held[s]);
    }
    float by = row_scale<D, THREADS / 32>(total, eps1[0], lane, group, sums, scale);
    total = 0.0f;
    for (int s = 0; s < STEPS; ++s) {
        const int cell = s * THREADS + first;
        if (cell >= CELLS) break;
        const float4 gain = 1.0f + float4(((const device vec<W, 4>*)w1)[cell]);
        V value = V(held[s] * by * gain);
        if (HAS_R) value = V(float4(residual[cell]) + float4(value));
        hidden[cell] = value;
        held[s] = float4(value);
        total += dot(held[s], held[s]);
    }
"""

_NORM_AGAIN = """
    device V* next = (device V*)n_out + row;
    by = row_scale<D, THREADS / 32>(total, eps2[0], lane, group, sums, scale);
    for (int s = 0; s < STEPS; ++s) {
        const int cell = s * THREADS + first;
        if (cell >= CELLS) break;
        const float4 gain = 1.0f + float4(((const device vec<W, 4>*)w2)[cell]);
        next[cell] = V(held[s] * by * gain);
    }
"""


def muse_norm_kernel_enabled() -> bool:
    """True unless ``HEYLOOK_MUSE_NORM_KERNEL`` is explicitly disabled."""
    return env_enabled(ENV_MUSE_NORM_KERNEL, default=True)


@functools.lru_cache(maxsize=32)
def _eps_scalar(eps: float) -> mx.array:
    return mx.array([float(eps)], dtype=mx.float32)


@functools.lru_cache(maxsize=8)
def _kernel(pair: bool):
    return mx.fast.metal_kernel(
        name="heylook_muse_norm_pair" if pair else "heylook_muse_norm",
        input_names=["r", "y", "w1", "eps1"] + (["w2", "eps2"] if pair else []),
        output_names=["h_out"] + (["n_out"] if pair else []),
        header=_HEADER,
        source=_NORM_ADD + (_NORM_AGAIN if pair else ""),
    )


def _inputs_valid(
    x: Any,
    *,
    residual: Any = None,
    first: Any = None,
    second: Any = None,
) -> bool:
    if not isinstance(x, mx.array) or x.ndim < 1:
        return False
    dim = int(x.shape[-1])
    if (
        x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or dim < 8
        or dim % 8 != 0
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return False
    if residual is not None and (
        not isinstance(residual, mx.array)
        or residual.shape != x.shape
        or residual.dtype != x.dtype
    ):
        return False
    if first is not None:
        w1 = getattr(first, "weight", None)
        if (
            not isinstance(w1, mx.array)
            or w1.shape != (dim,)
            or w1.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        ):
            return False
    if second is not None:
        w1 = getattr(first, "weight", None) if first is not None else None
        w2 = getattr(second, "weight", None)
        if (
            not isinstance(w1, mx.array)
            or not isinstance(w2, mx.array)
            or w2.shape != (dim,)
            or w2.dtype != w1.dtype
        ):
            return False
    return True


def fits(
    x: mx.array,
    *,
    residual: Any = None,
    first: Any = None,
    second: Any = None,
) -> bool:
    """True when ``x`` (and optional residual/weights) can run through the fused Metal norm kernel."""
    if not muse_norm_kernel_enabled():
        return False
    return _inputs_valid(x, residual=residual, first=first, second=second)


def norm_add_norm(
    residual: mx.array | None,
    y: mx.array,
    first: Any,
    second: Any = None,
) -> Any:
    """Compute ``h = (residual + ) first(y)``, plus ``second(h)`` when ``second`` is given."""
    if not _inputs_valid(y, residual=residual, first=first, second=second):
        raise ValueError(
            "norm_add_norm inputs have incompatible shape, dtype, or device for fused Metal kernel"
        )
    dim = int(y.shape[-1])
    rows = int(y.size // dim)
    if rows == 0:
        return (y, y) if second is not None else y
    cells = dim // 4
    threads = min(_MAX_THREADS, max(32, ((cells + 31) // 32) * 32))
    norms = [first] if second is None else [first, second]
    result = _kernel(second is not None)(
        inputs=[
            y if residual is None else residual,
            y,
            *(
                value
                for norm in norms
                for value in (norm.weight, _eps_scalar(float(norm.eps)))
            ),
        ],
        template=[
            ("T", y.dtype),
            ("W", first.weight.dtype),
            ("D", dim),
            ("THREADS", threads),
            ("HAS_R", residual is not None),
        ],
        grid=(threads * rows, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[y.shape] * len(norms),
        output_dtypes=[y.dtype] * len(norms),
    )
    return result[0] if second is None else (result[0], result[1])


__all__ = [
    "ENV_MUSE_NORM_KERNEL",
    "fits",
    "muse_norm_kernel_enabled",
    "norm_add_norm",
]
