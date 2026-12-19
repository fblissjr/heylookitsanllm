"""Shared ``B=1`` MoE layers and expert-weight sanitization helpers.

``SwitchGLU`` evaluates short ``1 < T <= 8`` decode/verify sequences tokenwise
so ``L=2..8`` never switches into the ``_gather_sort`` path at ``L * top_k >= 64``
and stays row-invariant with ``T=1`` decode.
"""

from __future__ import annotations

from functools import partial
import math
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

GLOBAL_SCALE_SUFFIXES = ("weight_scale_2", "weight_global_scale")
EXPERT_WEIGHT_SUFFIXES = (
    "weight",
    "scales",
    "biases",
    "global_scale",
    *GLOBAL_SCALE_SUFFIXES,
)
SHORT_PREFILL_MAX_T = 8


@partial(mx.compile, shapeless=True)
def swiglu(gate: mx.array, x: mx.array) -> mx.array:
    return nn.silu(gate) * x


class SwiGLU(nn.Module):
    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return swiglu(gate, x)


def expert_scale_rows(scale: mx.array, shape: tuple[int, ...]) -> mx.array:
    """Broadcast a tensor or per-expert factor over its output rows."""
    if scale.size == 1:
        scale = scale.reshape(())
    else:
        scale = scale.reshape(*shape[:-1], -1)
    return mx.broadcast_to(scale, shape)


def stack_expert_projection(
    weights: dict[str, mx.array],
    source: str,
    projection: str,
    target: str,
    num_experts: int,
) -> None:
    for suffix in (*EXPERT_WEIGHT_SUFFIXES, "bias"):
        if f"{source}.0.{projection}.{suffix}" in weights:
            weights[f"{target}.{suffix}"] = mx.stack(
                [
                    weights.pop(f"{source}.{i}.{projection}.{suffix}")
                    for i in range(num_experts)
                ]
            )


def split_expert_projection(
    weights: dict[str, mx.array],
    source: str,
    targets: tuple[str, ...] | list[str],
) -> None:
    """Split fused output rows, including each row's quantization parameters."""
    weight_key = f"{source}.weight"
    if source in weights:
        weights[weight_key] = weights.pop(source)
    if weight_key not in weights:
        return
    if weights[weight_key].ndim != 3:
        raise ValueError(
            f"{source} has shape {weights[weight_key].shape}; expected "
            "[num_experts, output_rows, input_columns]"
        )
    shape = weights[weight_key].shape[:-1]
    for suffix in (*EXPERT_WEIGHT_SUFFIXES, "bias"):
        key = f"{source}.{suffix}"
        if key not in weights:
            continue
        value = weights.pop(key)
        if suffix == "global_scale" and value.ndim == 1:
            for target in targets:
                weights[f"{target}.{suffix}"] = value
            continue
        if suffix in GLOBAL_SCALE_SUFFIXES:
            value = expert_scale_rows(value, shape)
        axis = -1 if suffix in (*GLOBAL_SCALE_SUFFIXES, "bias") else -2
        parts = mx.split(value, len(targets), axis=axis)
        for target, part in zip(targets, parts):
            weights[f"{target}.{suffix}"] = mx.contiguous(part)


def move_expert_projection(
    weights: dict[str, mx.array], source: str, target: str
) -> None:
    for suffix in (*EXPERT_WEIGHT_SUFFIXES, "bias"):
        key = (
            source if suffix == "weight" and source in weights else f"{source}.{suffix}"
        )
        if key in weights:
            weights[f"{target}.{suffix}"] = weights.pop(key)


def _gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    *_, m = indices.shape
    flat = indices.flatten()
    order = mx.argsort(flat)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], flat[order], inv_order


def _scatter_unsort(
    x: mx.array, inv_order: mx.array, shape: Optional[tuple[int, ...]] = None
) -> mx.array:
    x = x[inv_order]
    if shape is not None:
        x = mx.unflatten(x, 0, shape)
    return x


def _quantize_experts(
    weight: mx.array, *, group_size: int, bits: int, mode: str
) -> tuple[mx.array, mx.array, mx.array]:
    """Quantize each expert with its own nvfp4 tensor global_scale (mlx#5066)."""
    if mode != "nvfp4":
        raise ValueError(f"A global scale needs 'nvfp4' mode, got '{mode}'.")
    gs = mx.max(mx.abs(weight), axis=(-2, -1)).astype(mx.float32)
    qs = [
        mx.quantize(weight[e], group_size, bits, mode=mode, global_scale=gs[e])
        for e in range(int(weight.shape[0]))
    ]
    return mx.stack([q for q, _ in qs]), mx.stack([s for _, s in qs]), gs


class QuantizedSwitchLinear(nn.Module):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        bias: bool = True,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        global_scale: bool = False,
    ) -> None:
        super().__init__()
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        scale = math.sqrt(1 / input_dims)
        weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
        )
        self._quantize(weight, global_scale=global_scale)
        if bias:
            self.bias = mx.zeros((num_experts, output_dims))
        self.freeze()

    def _quantize(self, weight: mx.array, global_scale: bool = False) -> None:
        if global_scale:
            self.weight, self.scales, self.global_scale = _quantize_experts(
                weight, group_size=self.group_size, bits=self.bits, mode=self.mode
            )
            self.biases = None
        else:
            self.weight, self.scales, *biases = mx.quantize(
                weight,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
            self.biases = biases[0] if biases else None
            self.global_scale = None

    @property
    def input_dims(self) -> int:
        return self.scales.shape[2] * self.group_size

    @property
    def output_dims(self) -> int:
        return self.weight.shape[1]

    @property
    def num_experts(self) -> int:
        return self.weight.shape[0]

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        gs = self.get("global_scale")
        kwargs: dict[str, Any] = {
            "rhs_indices": indices,
            "transpose": True,
            "group_size": self.group_size,
            "bits": self.bits,
            "mode": self.mode,
            "sorted_indices": sorted_indices,
        }
        if gs is not None:
            kwargs["global_scale"] = gs
        x = mx.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            self.get("biases"),
            **kwargs,
        )
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x


class SwitchLinear(nn.Module):
    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        scale = math.sqrt(1 / input_dims)
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
        )
        if bias:
            self.bias = mx.zeros((num_experts, output_dims))

    @property
    def input_dims(self) -> int:
        return self.weight.shape[2]

    @property
    def output_dims(self) -> int:
        return self.weight.shape[1]

    @property
    def num_experts(self) -> int:
        return self.weight.shape[0]

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        x = mx.gather_mm(
            x,
            self["weight"].swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x

    def to_quantized(
        self,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        global_scale: bool = False,
    ) -> QuantizedSwitchLinear:
        ql = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear)
        nn.Module.__init__(ql)
        ql.group_size = group_size
        ql.bits = bits
        ql.mode = mode
        ql._quantize(self.weight, global_scale=global_scale)
        if "bias" in self:
            ql.bias = self.bias
        ql.freeze()
        return ql


class SwitchGLU(nn.Module):
    tokenwise_decode = True

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        activation: Any = None,
        bias: bool = False,
        exact_tokenwise: bool = True,
    ) -> None:
        super().__init__()
        self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts, bias=bias)
        self.down_proj = SwitchLinear(hidden_dims, input_dims, num_experts, bias=bias)
        self.activation = SwiGLU() if activation is None else activation
        self.num_experts = num_experts
        self.tokenwise_decode = bool(exact_tokenwise)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        if (
            self.tokenwise_decode
            and not self.training
            and x.ndim == 3
            and 1 < x.shape[1] <= SHORT_PREFILL_MAX_T
        ):
            return mx.concatenate(
                [
                    self(mx.contiguous(x[:, i : i + 1]), indices[:, i : i + 1])
                    for i in range(x.shape[1])
                ],
                axis=1,
            )

        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        if self.training:
            idx = mx.stop_gradient(idx)
        sorted_indices = do_sort
        if (
            hasattr(self.gate_proj, "mode")
            and self.gate_proj.num_experts != self.num_experts
        ):
            sorted_indices = do_sort and indices.size >= 4 * self.num_experts
        x_up = self.up_proj(x, idx, sorted_indices=sorted_indices)
        x_gate = self.gate_proj(x, idx, sorted_indices=sorted_indices)
        x = self.down_proj(
            self.activation(x_up, x_gate),
            idx,
            sorted_indices=sorted_indices,
        )
        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)
