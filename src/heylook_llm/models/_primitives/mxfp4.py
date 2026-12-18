"""Shared MXFP4 expert kernels, partitioned MoE reduction, and BF16 verify linears.

Zero ``mlx_vlm`` or ``providers/`` imports. Reusable across Mistral 5 (Nano &
Flash) and any future MXFP4-expert / BF16-trunk architecture. Every custom
Metal kernel carries a default-on env off-switch per the 4-bar kernel rule.
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .capabilities import env_enabled
from .moe import QuantizedSwitchLinear
from .sparse_attention import round_fp8


def mxfp4_sorted_kernel_enabled() -> bool:
    return env_enabled("HEYLOOK_MXFP4_SORTED_KERNEL", default=True)


def bf16_fp32_logits_kernel_enabled() -> bool:
    return env_enabled("HEYLOOK_BF16_FP32_LOGITS_KERNEL", default=True)


def expert_partition_reduce_kernel_enabled() -> bool:
    return env_enabled("HEYLOOK_EXPERT_PARTITION_REDUCE_KERNEL", default=True)


class ShortBlockExactLinear(nn.Linear):
    """``nn.Linear`` matching single-token GEMV accumulation for ``1 < T <= 8``."""

    def __call__(self, x: mx.array) -> mx.array:
        if x.ndim != 3 or int(x.shape[1]) > 8 or x.shape[:2] == (1, 1):
            return super().__call__(x)

        b, n, d = x.shape
        if mx.default_device() == mx.cpu or d >= 16 * int(self.weight.shape[0]):
            project = super().__call__
            rows = mx.split(x.reshape(b * n, 1, d), b * n, axis=0)
            return mx.concatenate([project(row) for row in rows]).reshape(b, n, -1)

        rows = mx.zeros((b, n), dtype=mx.uint32)
        out_dtype = mx.result_type(x, self.weight)
        x_in = x if x.dtype == out_dtype else x.astype(out_dtype)
        weight = (
            self.weight if self.weight.dtype == out_dtype else self.weight.astype(out_dtype)
        )
        out = mx.gather_mm(x_in[..., None, :], weight.T, rhs_indices=rows).squeeze(-2)
        return out + self.bias if "bias" in self else out


_BF16_FP32_LOGITS_KERNEL = (
    mx.fast.metal_kernel(
        name="heylook_bf16_fp32_logits",
        input_names=["x", "w"],
        output_names=["out"],
        source="""
    uint row = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint start = thread_position_in_grid.z * T;
    auto weights = reinterpret_cast<const device bfloat4*>(w) + row * (D/4);
    auto input = reinterpret_cast<const device bfloat4*>(x) + start * (D/4);
    float4 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int i = lane; i < D / 4; i += 32) {
        float4 v = float4(weights[i]);
        for (int t = 0; t < T; ++t) {
            acc[t] += v * float4(input[t * (D/4) + i]);
        }
    }
    for (int t = 0; t < T; ++t) {
        float s = simd_sum((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w));
        if (lane == 0) out[(start + t) * V + row] = s;
    }
""",
    )
    if mx.metal.is_available()
    else None
)


class FP32OutputProjection(ShortBlockExactLinear):
    """BF16 output head emitting FP32 logits with row-invariant short-block reduction."""

    def __call__(self, x: mx.array) -> mx.array:
        v, d = int(self.weight.shape[0]), int(self.weight.shape[1])
        rows = int(x.shape[-2]) if x.ndim == 3 else int(x.size // d)
        if (
            _BF16_FP32_LOGITS_KERNEL is not None
            and bf16_fp32_logits_kernel_enabled()
            and mx.default_device() == mx.gpu
            and not self.training
            and x.dtype == self.weight.dtype == mx.bfloat16
            and d % 128 == 0
            and v % 8 == 0
            and 0 < rows <= 8
        ):
            return _BF16_FP32_LOGITS_KERNEL(
                inputs=[x, self.weight],
                template=[("D", d), ("T", rows), ("V", v)],
                grid=(32, v, x.size // (d * rows)),
                threadgroup=(32, 8, 1),
                output_shapes=[(*x.shape[:-1], v)],
                output_dtypes=[mx.float32],
            )[0]
        return super().__call__(x.astype(mx.float32))


_MXFP4_SORTED_GATHER = (
    mx.fast.metal_kernel(
        name="heylook_mxfp4_sorted_gather",
        input_names=["x", "w", "scales", "offsets"],
        output_names=["out"],
        header="""
inline float2 deq(ushort x, float scale) {
    ushort a = ((x & 7) << 9) | ((x & 8) << 12);
    ushort b = ((x & 112) << 5) | ((x & 128) << 8);
    return float2(as_type<half2>(ushort2(a, b))) * scale;
}
""",
        source="""
    uint id = thread_position_in_grid.y;
    uint lo = 0, hi = E;
    while (lo + 1 < hi) {
        uint mid = (lo + hi) / 2;
        if (offsets[mid] / 8 + mid <= id) lo = mid;
        else hi = mid;
    }
    uint start = offsets[lo] + (id - lo - offsets[lo] / 8) * 8;
    uint stop = offsets[lo + 1];
    if (start >= stop) return;

    uint lane = thread_index_in_simdgroup;
    uint r = (lane / 16) * 4 + ((lane / 2) % 4);
    uint c = ((lane / 8) % 2) * 4 + (lane % 2) * 2;
    uint row = thread_position_in_grid.x / 32 * 32 + r;
    uint token = start + c;
    auto x0 = x + size_t(min(token, stop - 1)) * K;
    auto x1 = x + size_t(min(token + 1, stop - 1)) * K;
    size_t base = (size_t(lo) * N + row) * (K / 32);
    auto packed = reinterpret_cast<const device uint4*>(w) + base;
    auto factors = scales + base;

    using Matrix = simdgroup_matrix<float, 8, 8>;
    Matrix acc[4];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i)
        reinterpret_cast<thread float2&>(acc[i].thread_elements()) = 0.0f;

    for (int k = 0; k < K; k += 32) {
        Matrix inputs[4];
        #pragma clang loop unroll(full)
        for (short f = 0; f < 4; ++f) {
            uint idx = k + f * 8 + r;
            reinterpret_cast<thread float2&>(inputs[f].thread_elements()) =
                float2(x0[idx], x1[idx]);
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; ++i) {
            uint offset = i * (K / 4) + k / 32;
            uint4 bits = packed[offset];
            float scale = as_type<float>(uint(factors[offset]) << 23) * 16384.f;
            #pragma clang loop unroll(full)
            for (short f = 0; f < 4; ++f) {
                Matrix a;
                reinterpret_cast<thread float2&>(a.thread_elements()) =
                    deq(bits[f] >> (c * 4), scale);
                simdgroup_multiply_accumulate(acc[i], a, inputs[f], acc[i]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i) {
        float2 s = reinterpret_cast<thread float2&>(acc[i].thread_elements());
        auto dest = out + row + 8 * i;
        if (token < stop) dest[size_t(token) * N] = bfloat(s.x);
        if (token + 1 < stop) dest[size_t(token + 1) * N] = bfloat(s.y);
    }
""",
    )
    if mx.metal.is_available()
    else None
)


class MXFP4ExpertLinear(QuantizedSwitchLinear):
    """MXFP4 ``QuantizedSwitchLinear`` with sorted-prefill SIMD-group Metal kernel."""

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        e, n, _ = self.weight.shape
        k = int(x.shape[-1])
        if (
            not sorted_indices
            or self.training
            or _MXFP4_SORTED_GATHER is None
            or not mxfp4_sorted_kernel_enabled()
            or mx.default_device() != mx.gpu
            or x.dtype != mx.bfloat16
            or self.scales.dtype != mx.uint8
            or (k < 1024 and indices.size >= e)
            or k % 32
            or n % 32
            or x.size != indices.size * k
        ):
            return super().__call__(x, indices, sorted_indices)
        counts = (
            mx.zeros((e + 1,), dtype=mx.uint32)
            .at[indices + 1]
            .add(mx.array(1, dtype=mx.uint32))
        )
        offsets = mx.cumsum(counts)
        return _MXFP4_SORTED_GATHER(
            inputs=[x, self.weight, self.scales, offsets],
            template=[("N", n), ("E", e), ("K", k)],
            grid=(n, (indices.size + 7) // 8 + e, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(*x.shape[:-1], n)],
            output_dtypes=[x.dtype],
        )[0]


class PartitionedMXFP4Down(MXFP4ExpertLinear):
    """Project independent slices of an expert intermediate dim in one gather."""

    def __init__(
        self, h: int, d: int, parts: int, num_experts: int, **kwargs: Any
    ) -> None:
        super().__init__(h // parts, d, parts * num_experts, **kwargs)
        self.parts = int(parts)
        self.count = int(num_experts)

    def partials(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        x = mx.moveaxis(x.reshape(*x.shape[:-1], self.parts, -1), -2, 0)
        offsets = mx.arange(self.parts, dtype=indices.dtype) * self.count
        ids = indices + offsets.reshape(self.parts, *([1] * indices.ndim))
        return super().__call__(x, ids, sorted_indices)

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        y = self.partials(x, indices, sorted_indices)
        return y.astype(mx.float32).sum(0).astype(y.dtype)


_EXPERT_PARTITION_REDUCE = (
    mx.fast.metal_kernel(
        name="heylook_expert_partition_sum",
        input_names=["values", "weights", "order"],
        output_names=["result"],
        source="""
            uint row = thread_position_in_grid.y;
            uint col = thread_position_in_grid.x;
            float total = 0;
            for (int p = 0; p < P; ++p) {
                float partial = 0;
                for (int i = 0; i < TOP; ++i) {
                    uint ix = row * TOP + i;
                    uint token = order[ix];
                    partial += float(values[(p * M + token) * D + col]) * weights[ix];
                }
                total += float(bfloat(partial));
            }
            result[row * D + col] = bfloat(total);
        """,
    )
    if mx.metal.is_available()
    else None
)


def reduce_expert_partitions(
    values: mx.array, weights: mx.array, order: Optional[mx.array] = None
) -> mx.array:
    """Undo optional expert sort, weight-reduce top-k, BF16-round each partition, and sum."""
    parts, d = int(values.shape[0]), int(values.shape[-1])
    if (
        _EXPERT_PARTITION_REDUCE is not None
        and expert_partition_reduce_kernel_enabled()
        and mx.default_device() == mx.gpu
        and values.dtype == mx.bfloat16
        and weights.dtype == mx.float32
        and weights.size > 1
        and d % 128 == 0
    ):
        return _EXPERT_PARTITION_REDUCE(
            inputs=[
                values,
                weights,
                (
                    order
                    if order is not None
                    else mx.arange(weights.size, dtype=mx.uint32)
                ),
            ],
            template=[
                ("TOP", int(weights.shape[-1])),
                ("P", parts),
                ("D", d),
                ("M", int(weights.size)),
            ],
            grid=(d, weights.size // int(weights.shape[-1]), 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(*weights.shape[:-1], d)],
            output_dtypes=[values.dtype],
        )[0]

    if order is not None:
        values = values[:, order]
    values = values.reshape(parts, *weights.shape, d)
    partial_sum = (values * weights[..., None]).sum(axis=-2).astype(values.dtype)
    return partial_sum.astype(mx.float32).sum(axis=0).astype(values.dtype)


def pack_mxfp4_experts(
    weights: dict[str, mx.array],
    prefix: str,
    dest: str,
    count: int,
    out: dict[str, mx.array],
    *,
    fc2_parts: int = 1,
) -> None:
    """Stack per-expert uint8 MXFP4 weights & UE8M0 scales into MLX ``uint32`` / ``uint8``.

    When ``fc2_parts > 1`` (e.g. Mistral 5 Flash 4-way expert reduction), slices
    ``w2`` directly into partition-major order ``[fc2_parts * count, d, width // fc2_parts]``
    to avoid a full intermediate stack + transpose allocation on 400B+ checkpoints.
    """
    for w, fc in (("w1", "fc1"), ("w2", "fc2")):
        for name, field in (("weight", "weight"), ("weight_scale", "scales")):
            parts = [
                weights.pop(f"{prefix}experts.{i}.{w}.{name}") for i in range(count)
            ]
            if field == "weight":
                parts = [
                    p.view(mx.uint32) if p.dtype == mx.uint8 else p for p in parts
                ]
            if fc == "fc2" and fc2_parts > 1:
                chunk = int(parts[0].shape[-1]) // fc2_parts
                ordered = [
                    p[:, k * chunk : (k + 1) * chunk]
                    for k in range(fc2_parts)
                    for p in parts
                ]
                out[f"{dest}experts.{fc}.{field}"] = mx.stack(ordered)
            else:
                out[f"{dest}experts.{fc}.{field}"] = mx.stack(parts)


def partition_mxfp4_experts(
    weights: dict[str, mx.array], num_experts: int, parts: int
) -> dict[str, mx.array]:
    """Repack ``experts.fc2`` across ``parts`` independent intermediate slices."""
    if parts <= 1:
        return weights
    for name in list(weights):
        value = weights[name]
        if (
            name.endswith((".experts.fc2.weight", ".experts.fc2.scales"))
            and int(value.shape[0]) == num_experts
        ):
            _, d, width = value.shape
            grouped = value.reshape(num_experts, d, parts, width // parts)
            weights[name] = mx.contiguous(grouped.transpose(2, 0, 1, 3)).flatten(0, 1)
    return weights


def apply_fp8_weight_scales(weights: dict[str, mx.array]) -> None:
    """Apply native Mistral ``*.qscale_weight`` FP8 block scales in place."""
    for key in list(weights):
        if key.endswith(".qscale_weight"):
            weight_key = key.removesuffix("qscale_weight") + "weight"
            scale = weights.pop(key)
            if weight_key in weights:
                weights[weight_key] = round_fp8(weights[weight_key], scale=scale)


__all__ = [
    "FP32OutputProjection",
    "MXFP4ExpertLinear",
    "PartitionedMXFP4Down",
    "ShortBlockExactLinear",
    "apply_fp8_weight_scales",
    "bf16_fp32_logits_kernel_enabled",
    "expert_partition_reduce_kernel_enabled",
    "mxfp4_sorted_kernel_enabled",
    "pack_mxfp4_experts",
    "partition_mxfp4_experts",
    "reduce_expert_partitions",
]
