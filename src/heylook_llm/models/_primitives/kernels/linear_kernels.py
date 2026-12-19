"""Pure-MLX quantized linear Metal kernels, 8-bit QMV probes, and load-time fusion.

Zero ``mlx_vlm`` or ``providers/`` imports. Shared across Gemma 4, Qwen 3.5/3.8,
and Qwen 4 native models and runtime shims.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
import os
import time
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

MIN_QMV_OUT_ROWS = 32768
MIN_VERIFY_T = 2
MAX_VERIFY_T = 8
SUPPORTED_AFFINE_BITS = (8,)
SUPPORTED_GROUP_SIZES = (32, 64, 128)
N_TILE_ALIGNMENT = 8

_NATIVE_8BIT_QMV_FASTER_CACHE: dict[tuple[int, str, int, int], bool] = {}
_NATIVE_8BIT_QMV_FOR_T_CACHE: dict[tuple[int, str, int, int, int], bool] = {}
ENV_GEMMA4_8BIT_QMV = "HEYLOOK_GEMMA4_8BIT_QMV"
ENV_8BIT_QMV = "HEYLOOK_8BIT_QMV"


def _has_additive_bias(mod: Any) -> bool:
    return (isinstance(mod, dict) and "bias" in mod) or (
        hasattr(mod, "__contains__")
        and callable(getattr(mod, "get", None))
        and "bias" in mod
    )


def _can_run_qmv(x: mx.array) -> bool:
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    return (
        x.ndim == 3
        and MIN_VERIFY_T <= x.shape[1] <= MAX_VERIFY_T
        and x.dtype in (mx.bfloat16, mx.float16)
    )


def _quantized_module_spec(mod: Any, expected_dtype: Any, expected_k: int):
    bits = getattr(mod, "bits", None)
    group_size = getattr(mod, "group_size", None)
    if (
        getattr(mod, "mode", None) != "affine"
        or bits not in SUPPORTED_AFFINE_BITS
        or group_size not in SUPPORTED_GROUP_SIZES
    ):
        return None

    weight = getattr(mod, "weight", None)
    scales = getattr(mod, "scales", None)
    biases = getattr(mod, "biases", None)
    if weight is None or scales is None or biases is None:
        return None
    if (
        weight.ndim != 2
        or weight.dtype != mx.uint32
        or scales.dtype != expected_dtype
        or biases.dtype != expected_dtype
    ):
        return None

    pack_factor = 32 // bits
    values_per_thread = pack_factor * 2
    block_size = values_per_thread * 32
    n_size = int(weight.shape[0])
    k_size = int(weight.shape[1]) * pack_factor
    if (
        k_size != expected_k
        or k_size % block_size != 0
        or n_size % N_TILE_ALIGNMENT != 0
        or group_size % values_per_thread != 0
    ):
        return None
    if scales.shape != (n_size, k_size // group_size) or biases.shape != scales.shape:
        return None
    return bits, group_size, n_size, k_size, weight, scales, biases


@lru_cache(maxsize=None)
def _hoisted_8bit_qmv_kernel(n_sizes: Optional[tuple[int, ...]] = None):
    """Compiled uint2-hoisted 8-bit multi-token QMV kernel (single or fused)."""
    header = r"""
    using namespace metal;
    constant constexpr int SIMD_SIZE = 32;
    constant constexpr int VALUES_PER_THREAD = 8;
    constant constexpr int BLOCK_SIZE = 256;
    constant constexpr int RESULTS_PER_SIMDGROUP = 4;
    constant constexpr int NUM_SIMDGROUPS = 2;
    constant constexpr int BN = 8;
    """
    coords = r"""
    uint n_tile = threadgroup_position_in_grid.y;
    uint b_idx = threadgroup_position_in_grid.z;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;
    int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
    int local_out = out_row;
    """
    if n_sizes is None:
        input_names = ["x", "w", "scales", "biases"]
        sel = coords + r"""
        const device uint* sel_w = (const device uint*)w;
        const device T* sel_s = scales;
        const device T* sel_b = biases;
        """
    else:
        input_names = ["x"]
        for index in range(len(n_sizes)):
            input_names.extend([f"w{index}", f"scales{index}", f"biases{index}"])
        branches = []
        offset = int(n_sizes[0])
        for index, n_size in enumerate(n_sizes[1:], start=1):
            branches.append(
                f"""
            if (out_row >= {offset}) {{
                local_out = out_row - {offset};
                sel_w = (const device uint*)w{index};
                sel_s = scales{index};
                sel_b = biases{index};
            }}"""
            )
            offset += int(n_size)
        sel = coords + f"""
        const device uint* sel_w = (const device uint*)w0;
        const device T* sel_s = scales0;
        const device T* sel_b = biases0;
        {"".join(branches)}
        """
    source = sel + r"""
    int in_vec_u32 = K_SIZE / 4;
    int in_vec_g = K_SIZE / GS;
    const device uint* ws = sel_w + local_out * in_vec_u32 + int(simd_lid) * 2;
    const device T* sc = sel_s + local_out * in_vec_g + int(simd_lid) / (GS / VALUES_PER_THREAD);
    const device T* bs = sel_b + local_out * in_vec_g + int(simd_lid) / (GS / VALUES_PER_THREAD);
    const device T* xk = x + int(b_idx) * VERIFY_T * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

    float result[VERIFY_T][RESULTS_PER_SIMDGROUP];
    for (int t = 0; t < VERIFY_T; ++t) {
        for (int r = 0; r < RESULTS_PER_SIMDGROUP; ++r) {
            result[t][r] = 0.0f;
        }
    }

    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
        float x_reg[VERIFY_T][8];
        float sums[VERIFY_T];
        for (int t = 0; t < VERIFY_T; ++t) {
            const device T* xt = xk + t * K_SIZE;
            float s0 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = float(xt[i]);
                x_reg[t][i] = v;
                s0 += v;
            }
            sums[t] = s0;
        }
        #pragma unroll
        for (int r = 0; r < RESULTS_PER_SIMDGROUP; ++r) {
            uint2 packed = *(const device uint2*)(ws + r * in_vec_u32);
            uchar4 b0 = as_type<uchar4>(packed.x);
            uchar4 b1 = as_type<uchar4>(packed.y);
            float w0f = float(b0.x), w1f = float(b0.y), w2f = float(b0.z), w3f = float(b0.w);
            float w4f = float(b1.x), w5f = float(b1.y), w6f = float(b1.z), w7f = float(b1.w);
            float s = float(sc[r * in_vec_g]);
            float b = float(bs[r * in_vec_g]);
            #pragma unroll
            for (int t = 0; t < VERIFY_T; ++t) {
                float acc = w0f * x_reg[t][0] + w1f * x_reg[t][1] + w2f * x_reg[t][2] + w3f * x_reg[t][3]
                          + w4f * x_reg[t][4] + w5f * x_reg[t][5] + w6f * x_reg[t][6] + w7f * x_reg[t][7];
                result[t][r] += s * acc + sums[t] * b;
            }
        }
        ws += BLOCK_SIZE / 4;
        sc += BLOCK_SIZE / GS;
        bs += BLOCK_SIZE / GS;
        xk += BLOCK_SIZE;
    }

    for (int r = 0; r < RESULTS_PER_SIMDGROUP; ++r) {
        int n = out_row + r;
        for (int t = 0; t < VERIFY_T; ++t) {
            float val = simd_sum(result[t][r]);
            if (simd_lid == 0) {
                int out_idx = (int(b_idx) * VERIFY_T + t) * N_SIZE + n;
                y[out_idx] = T(val);
            }
        }
    }
    """
    tag = "single" if n_sizes is None else "fused_" + "_".join(str(n) for n in n_sizes)
    return mx.fast.metal_kernel(
        name=f"heylook_hoisted8_qmv_{tag}",
        input_names=input_names,
        output_names=["y"],
        header=header,
        source=source,
    )


def qmv_multi(
    mod: Any, x: mx.array, *, min_out_rows: int = MIN_QMV_OUT_ROWS
) -> Optional[mx.array]:
    """Run hoisted split-K multi-token QMV for eligible affine 8-bit layers and tied heads.

    4-bit affine layers always stand down so callers route to native ``mx.quantized_matmul``.
    """
    if not _can_run_qmv(x):
        return None
    batch, verify_t, k_in = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    spec = _quantized_module_spec(mod, x.dtype, k_in)
    if spec is None:
        return None
    bits, group_size, n_size, k_size, weight, scales, biases = spec
    if bits != 8 or n_size < min_out_rows:
        return None

    kernel = _hoisted_8bit_qmv_kernel()
    template = [
        ("T", x.dtype),
        ("VERIFY_T", verify_t),
        ("K_SIZE", k_size),
        ("N_SIZE", n_size),
        ("GS", group_size),
    ]

    out = kernel(
        inputs=[mx.contiguous(x), weight, scales, biases],
        template=template,
        grid=(32, 2 * (n_size // 8), batch),
        threadgroup=(32, 2, 1),
        output_shapes=[(batch, verify_t, n_size)],
        output_dtypes=[x.dtype],
    )[0]
    if _has_additive_bias(mod):
        out = out + mod["bias"]
    return out


def qmv_fused(
    linears: Sequence[Any], x: mx.array, *, min_out_rows: int = MIN_QMV_OUT_ROWS
) -> Optional[tuple[mx.array, ...]]:
    """Run fused hoisted split-K multi-token QMV over 2-4 sibling affine 8-bit projections.

    4-bit affine layers always stand down so callers route to native ``mx.quantized_matmul``.
    """
    if not (2 <= len(linears) <= 4) or not _can_run_qmv(x):
        return None
    batch, verify_t, k_in = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    specs = []
    for linear in linears:
        if not isinstance(linear, nn.QuantizedLinear) or _has_additive_bias(linear):
            return None
        spec = _quantized_module_spec(linear, x.dtype, k_in)
        if spec is None:
            return None
        specs.append(spec)

    bits0, gs0 = specs[0][0], specs[0][1]
    if bits0 != 8 or any(s[0] != bits0 or s[1] != gs0 for s in specs[1:]):
        return None
    n_sizes = tuple(s[2] for s in specs)
    total_n = sum(n_sizes)
    if total_n < min_out_rows:
        return None

    kernel = _hoisted_8bit_qmv_kernel(n_sizes)
    template = [
        ("T", x.dtype),
        ("VERIFY_T", verify_t),
        ("K_SIZE", k_in),
        ("N_SIZE", total_n),
        ("GS", gs0),
    ]

    inputs = [mx.contiguous(x)]
    for _, _, _, _, weight, scales, biases in specs:
        inputs.extend((weight, scales, biases))
    out = kernel(
        inputs=inputs,
        template=template,
        grid=(32, 2 * (total_n // 8), batch),
        threadgroup=(32, 2, 1),
        output_shapes=[(batch, verify_t, total_n)],
        output_dtypes=[x.dtype],
    )[0]
    split_indices = []
    offset = 0
    for n_size in n_sizes[:-1]:
        offset += n_size
        split_indices.append(offset)
    return tuple(mx.split(out, split_indices, axis=-1))


def quantized_head_logits(
    head: Any, hidden: mx.array, *, min_out_rows: int = MIN_QMV_OUT_ROWS
) -> mx.array:
    """Project ``hidden`` through an LM head / tied embedding, padding ``T in (2, 3)`` to 4.

    MLX 0.33.0's ``quantized_matmul`` dispatches ``M < 4`` to repeated ``qmv`` (1.8x-2.8x
    slower on wide vocab heads) and switches to ``affine_qmv_mma`` at ``M >= 4``.
    Zero-padding ``T in (2, 3)`` to 4 and slicing ``[:, :T, :]`` hits ``affine_qmv_mma``
    without custom Metal kernels.
    """
    project = head.as_linear if isinstance(head, nn.QuantizedEmbedding) else head
    if (
        isinstance(head, (nn.QuantizedLinear, nn.QuantizedEmbedding))
        and hidden.ndim == 3
        and int(hidden.shape[0]) == 1
        and int(hidden.shape[1]) in (2, 3)
        and int(head.weight.shape[0]) >= min_out_rows
    ):
        t = int(hidden.shape[1])
        pad = mx.zeros((1, 4 - t, int(hidden.shape[2])), dtype=hidden.dtype)
        return project(mx.concatenate([hidden, pad], axis=1))[:, :t, :]
    return project(hidden)


def _parse_8bit_qmv_override(*env_names: str) -> Optional[bool]:
    for name in env_names:
        mode = (os.environ.get(name) or "").strip().lower()
        if not mode or mode == "auto":
            continue
        if mode in ("native", "off", "0", "false", "skip"):
            logging.info(
                "8-bit QMV: using native quantized_matmul (override %s=%s)",
                name,
                mode,
            )
            return True
        if mode in ("hoisted", "on", "1", "true"):
            logging.info(
                "8-bit QMV: using hoisted kernel (override %s=%s)",
                name,
                mode,
            )
            return False
    return None


def _probe_8bit_qmv_min_ms(
    probe_mod: Any,
    native_fn: Any,
    *,
    verify_t: int,
    in_dim: int,
    dtype: Any,
) -> Optional[tuple[float, float]]:
    x = mx.random.normal((1, verify_t, in_dim)).astype(dtype)
    mx.eval(x)
    if qmv_multi(probe_mod, x, min_out_rows=1) is None:
        return None
    for _ in range(3):
        mx.eval(native_fn(x))
        mx.eval(qmv_multi(probe_mod, x, min_out_rows=1))
    native_times = []
    hoisted_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        mx.eval(native_fn(x))
        native_times.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        mx.eval(qmv_multi(probe_mod, x, min_out_rows=1))
        hoisted_times.append(time.perf_counter() - t1)
    return min(native_times) * 1000.0, min(hoisted_times) * 1000.0


def native_8bit_qmv_beats_hoisted(embed: Any = None) -> bool:
    """True when native MLX ``quantized_matmul`` beats ``_hoisted_8bit_qmv_kernel``."""
    override = _parse_8bit_qmv_override(ENV_GEMMA4_8BIT_QMV, ENV_8BIT_QMV)
    if override is not None:
        return override
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    qmm = getattr(mx, "quantized_matmul", None)
    verify_t = 5

    if embed is not None:
        if getattr(embed, "bits", None) != 8 or not callable(
            getattr(embed, "as_linear", None)
        ):
            return False
        weight = getattr(embed, "weight", None)
        scales = getattr(embed, "scales", None)
        if weight is None or scales is None or getattr(weight, "ndim", 0) != 2:
            return False
        n_out = int(weight.shape[0])
        if n_out < MIN_QMV_OUT_ROWS:
            return False
        in_dim = int(weight.shape[1]) * 4
        dtype = scales.dtype
        if _quantized_module_spec(embed, dtype, in_dim) is None:
            return False
        probe_mod = embed
        native_fn = embed.as_linear
    else:
        in_dim, n_out = 5376, 65536
        dtype = mx.bfloat16
        probe_mod = None
        native_fn = None

    key = (id(qmm), str(mx.default_device()), in_dim, n_out)
    cached = _NATIVE_8BIT_QMV_FASTER_CACHE.get(key)
    if cached is not None:
        return cached

    if probe_mod is None:
        probe_mod = nn.QuantizedLinear(in_dim, n_out, bias=False, group_size=64, bits=8)
        probe_mod.set_dtype(dtype)
        native_fn = probe_mod
        mx.eval(probe_mod.weight, probe_mod.scales, probe_mod.biases)

    timings = _probe_8bit_qmv_min_ms(
        probe_mod, native_fn, verify_t=verify_t, in_dim=in_dim, dtype=dtype
    )
    if timings is None:
        return False
    native_min_ms, hoisted_min_ms = timings
    native_wins = native_min_ms < hoisted_min_ms
    _NATIVE_8BIT_QMV_FASTER_CACHE[key] = native_wins
    logging.info(
        "8-bit QMV (%dx%d, T=%d): using %s (native=%.2f ms, hoisted=%.2f ms)",
        in_dim,
        n_out,
        verify_t,
        "native quantized_matmul" if native_wins else "hoisted kernel",
        native_min_ms,
        hoisted_min_ms,
    )
    return native_wins


def native_8bit_qmv_beats_hoisted_for_t(mod: Any, verify_t: int) -> bool:
    """True when native MLX ``quantized_matmul`` beats hoisted QMV at ``verify_t``."""
    override = _parse_8bit_qmv_override(ENV_8BIT_QMV, ENV_GEMMA4_8BIT_QMV)
    if override is not None:
        return override
    verify_t = int(verify_t)
    if verify_t < MIN_VERIFY_T or verify_t > MAX_VERIFY_T:
        return False
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    if not isinstance(
        mod, (nn.QuantizedLinear, nn.QuantizedEmbedding, FusedQuantizedLinears)
    ):
        return False
    if getattr(mod, "bits", None) != 8 or getattr(mod, "mode", None) != "affine":
        return False
    weight = getattr(mod, "weight", None)
    scales = getattr(mod, "scales", None)
    biases = getattr(mod, "biases", None)
    if (
        weight is None
        or scales is None
        or biases is None
        or getattr(weight, "ndim", 0) != 2
    ):
        return False
    n_out = int(weight.shape[0])
    in_dim = int(weight.shape[1]) * 4
    dtype = scales.dtype
    if _quantized_module_spec(mod, dtype, in_dim) is None:
        return False

    qmm = getattr(mx, "quantized_matmul", None)
    key = (id(qmm), str(mx.default_device()), in_dim, n_out, verify_t)
    cached = _NATIVE_8BIT_QMV_FOR_T_CACHE.get(key)
    if cached is not None:
        return cached

    if isinstance(mod, FusedQuantizedLinears):
        native_fn = mod.project_raw
    elif callable(getattr(mod, "as_linear", None)):
        native_fn = mod.as_linear
    else:
        native_fn = mod
    timings = _probe_8bit_qmv_min_ms(
        mod, native_fn, verify_t=verify_t, in_dim=in_dim, dtype=dtype
    )
    if timings is None:
        return False
    native_min_ms, hoisted_min_ms = timings
    native_wins = native_min_ms < hoisted_min_ms
    _NATIVE_8BIT_QMV_FOR_T_CACHE[key] = native_wins
    logging.info(
        "8-bit QMV (%dx%d, T=%d): using %s (native=%.2f ms, hoisted=%.2f ms)",
        in_dim,
        n_out,
        verify_t,
        "native quantized_matmul" if native_wins else "hoisted kernel",
        native_min_ms,
        hoisted_min_ms,
    )
    return native_wins


def verified_one_expert_view(a: mx.array) -> mx.array:
    """Return ``a[:1]`` when it aliases ``a`` at offset 0, else ``a``.

    Eliminates MLX's 50 MB command-buffer flush on stacked MoE expert weights
    while indexing all experts from the verified base pointer.
    """
    view = a[:1]
    mx.eval(view)
    whole, first = memoryview(a), memoryview(view)
    addr_a = np.frombuffer(whole, dtype=np.uint8).ctypes.data
    addr_v = np.frombuffer(first, dtype=np.uint8).ctypes.data
    if whole.c_contiguous and first.c_contiguous and addr_v == addr_a:
        return view
    return a


@dataclass(slots=True)
class FusedQuantizedLinears:
    """Non-Module container holding concatenated sibling ``QuantizedLinear`` buffers."""

    weight: mx.array
    scales: mx.array
    biases: Optional[mx.array]
    splits: tuple[int, ...]
    group_size: int
    bits: int
    mode: str

    def project_raw(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x,
            self.weight,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )

    def project(self, x: mx.array) -> tuple[mx.array, ...]:
        return tuple(mx.split(self.project_raw(x), list(self.splits), axis=-1))

    __call__ = project


def fuse_quantized_linears(
    linears: Sequence[Any], *, rebind_slices: bool = True
) -> Optional[FusedQuantizedLinears]:
    """Concatenate sibling bias-free ``QuantizedLinear`` weights into one buffer.

    When ``rebind_slices=True``, re-points each child module's ``weight``,
    ``scales``, and ``biases`` to zero-copy slices of the fused buffer so peak
    weight memory stays flat.
    """
    if len(linears) < 2:
        return None
    if not all(
        isinstance(m, nn.QuantizedLinear) and not _has_additive_bias(m)
        for m in linears
    ):
        return None
    bits0 = getattr(linears[0], "bits", None)
    gs0 = getattr(linears[0], "group_size", None)
    mode0 = getattr(linears[0], "mode", None)
    if bits0 is None or gs0 is None or mode0 is None:
        return None
    if any(
        getattr(m, "bits", None) != bits0
        or getattr(m, "group_size", None) != gs0
        or getattr(m, "mode", None) != mode0
        for m in linears[1:]
    ):
        return None
    weights = [getattr(m, "weight", None) for m in linears]
    scales = [getattr(m, "scales", None) for m in linears]
    biases = [getattr(m, "biases", None) for m in linears]
    if any(
        w is None
        or s is None
        or getattr(w, "ndim", 0) != 2
        or getattr(s, "ndim", 0) != 2
        for w, s in zip(weights, scales)
    ):
        return None
    has_biases = all(b is not None and getattr(b, "ndim", 0) == 2 for b in biases)
    if not has_biases and any(b is not None for b in biases):
        return None
    in_cols = int(weights[0].shape[1])
    if any(int(w.shape[1]) != in_cols for w in weights[1:]):
        return None

    fw = mx.concatenate(weights, axis=0)
    fs = mx.concatenate(scales, axis=0)
    fb = mx.concatenate(biases, axis=0) if has_biases else None
    if fb is not None:
        mx.eval(fw, fs, fb)
    else:
        mx.eval(fw, fs)

    splits: list[int] = []
    offset = 0
    for idx, m in enumerate(linears):
        rows = int(weights[idx].shape[0])
        if rebind_slices:
            m.weight = fw[offset : offset + rows]
            m.scales = fs[offset : offset + rows]
            if fb is not None:
                m.biases = fb[offset : offset + rows]
        offset += rows
        if idx < len(linears) - 1:
            splits.append(offset)

    return FusedQuantizedLinears(
        weight=fw,
        scales=fs,
        biases=fb,
        splits=tuple(splits),
        group_size=int(gs0),
        bits=int(bits0),
        mode=str(mode0),
    )


__all__ = [
    "ENV_8BIT_QMV",
    "ENV_GEMMA4_8BIT_QMV",
    "FusedQuantizedLinears",
    "MAX_VERIFY_T",
    "MIN_QMV_OUT_ROWS",
    "MIN_VERIFY_T",
    "N_TILE_ALIGNMENT",
    "SUPPORTED_AFFINE_BITS",
    "SUPPORTED_GROUP_SIZES",
    "_NATIVE_8BIT_QMV_FASTER_CACHE",
    "_NATIVE_8BIT_QMV_FOR_T_CACHE",
    "_can_run_qmv",
    "_has_additive_bias",
    "_hoisted_8bit_qmv_kernel",
    "_parse_8bit_qmv_override",
    "_probe_8bit_qmv_min_ms",
    "_quantized_module_spec",
    "fuse_quantized_linears",
    "native_8bit_qmv_beats_hoisted",
    "native_8bit_qmv_beats_hoisted_for_t",
    "qmv_fused",
    "qmv_multi",
    "quantized_head_logits",
    "verified_one_expert_view",
]
