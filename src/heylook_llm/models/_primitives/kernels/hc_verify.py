"""Pure-MLX Hyper-Connection & dense-verify SDPA row-exactness helpers.

Zero ``mlx_vlm`` or ``providers/`` imports. Used directly by native Qwen4 and
re-exported by ``qwen3_5_runtime`` for upstream Qwen4 checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import logging
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn

from ..attention import scaled_dot_product_attention
from .linear_kernels import MAX_VERIFY_T, MIN_VERIFY_T, _has_additive_bias

QWEN4_HC_PROJECTIONS = (
    "input_mix_weight_down",
    "input_mix_weight_up",
    "block_inject_weight",
)
QWEN4_HC_ROWS_ATTR = "_heylook_hc_plain_rows"
QWEN4_HC_DTYPE_ATTR = "_heylook_hc_plain_dtype"
QWEN4_HC_FUSED_ATTR = "_heylook_hc_fused"
QWEN4_HC_FUSED_ROWS_ATTR = "_heylook_hc_fused_rows"
QWEN4_HC_FUSED_DTYPE_ATTR = "_heylook_hc_fused_dtype"
QWEN4_SDPA_ROWS_ATTR = "_heylook_qsa_sdpa_rows"
QWEN4_SDPA_DTYPE_ATTR = "_heylook_qsa_sdpa_dtype"


class _PlainProjections:
    """Stands in for a verifier as ``self`` so ``_hyper_connection`` runs plain calls."""

    @staticmethod
    def _linear(linear: Any, x: mx.array) -> mx.array:
        return linear(x)


_PLAIN_PROJECTIONS = _PlainProjections()


@dataclass(slots=True)
class FusedHCDownInject:
    """Non-Module container holding concatenated ``input_mix_weight_down`` +
    ``block_inject_weight`` quantized tensors (hidden from ``nn.Module.parameters``)."""

    weight: Any
    scales: Any
    biases: Any
    group_size: int
    bits: int
    mode: str
    down_out: int


@lru_cache(maxsize=None)
def qwen4_hc_split_gates(hc_count: int, down_out: int):
    @partial(mx.compile, shapeless=True)
    def _gates(raw_down: mx.array, raw_inj: mx.array) -> tuple[mx.array, mx.array]:
        return (
            nn.silu(raw_down / hc_count),
            2 * mx.sigmoid(raw_inj / hc_count),
        )

    def split_gates(raw: mx.array) -> tuple[mx.array, mx.array]:
        return _gates(raw[..., :down_out], raw[..., down_out:])

    return split_gates


def build_fused_hc_down_inject(module: Any) -> Optional[FusedHCDownInject]:
    if "input_mix_weight_down" not in module or "block_inject_weight" not in module:
        return None
    down = module["input_mix_weight_down"]
    inj = module["block_inject_weight"]
    if not (
        isinstance(down, nn.QuantizedLinear) and isinstance(inj, nn.QuantizedLinear)
    ):
        return None
    if _has_additive_bias(down) or _has_additive_bias(inj):
        return None
    if (
        (down.get("global_scale") if hasattr(down, "get") else getattr(down, "global_scale", None)) is not None
        or (inj.get("global_scale") if hasattr(inj, "get") else getattr(inj, "global_scale", None)) is not None
    ):
        return None
    if (
        int(down.bits) != int(inj.bits)
        or int(down.group_size) != int(inj.group_size)
        or str(getattr(down, "mode", "affine"))
        != str(getattr(inj, "mode", "affine"))
        or down.weight.shape[1] != inj.weight.shape[1]
        or down.scales.shape[1] != inj.scales.shape[1]
    ):
        return None
    down_b = getattr(down, "biases", None)
    inj_b = getattr(inj, "biases", None)
    if (down_b is None) != (inj_b is None):
        return None
    weight = mx.concatenate([down.weight, inj.weight], axis=0)
    scales = mx.concatenate([down.scales, inj.scales], axis=0)
    biases = mx.concatenate([down_b, inj_b], axis=0) if down_b is not None else None
    mx.eval(weight, scales, *([biases] if biases is not None else ()))
    return FusedHCDownInject(
        weight=weight,
        scales=scales,
        biases=biases,
        group_size=int(down.group_size),
        bits=int(down.bits),
        mode=str(getattr(down, "mode", "affine")),
        down_out=int(down.weight.shape[0]),
    )


def qwen4_hc_modules(lm: Any) -> list[Any]:
    inner = getattr(lm, "model", None)
    modules: list[Any] = []
    for layer in getattr(inner, "layers", None) or ():
        for name in ("attn_hyper_connection", "mlp_hyper_connection"):
            module = getattr(layer, name, None)
            if module is not None:
                modules.append(module)
    mixer = getattr(inner, "hyper_connection_mixer", None)
    if mixer is not None:
        modules.append(mixer)
    return modules


def qwen4_qsa_attentions(lm: Any) -> list[Any]:
    inner = getattr(lm, "model", None)
    attentions: list[Any] = []
    for layer in getattr(inner, "layers", None) or ():
        if getattr(layer, "is_linear", False):
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attentions.append(attn)
    return attentions


def run_qwen4_hc_fused(
    verifier_self: Any,
    module: Any,
    hidden_states: mx.array,
    fused: FusedHCDownInject,
    plain_rows: int,
    *,
    hyper_pointwise_fn: Callable[[int, int], tuple[Any, Any, Any]],
) -> tuple[mx.array, mx.array, mx.array]:
    normed = module.hc_norm(hidden_states)
    raw = mx.quantized_matmul(
        normed,
        fused.weight,
        scales=fused.scales,
        biases=fused.biases,
        transpose=True,
        group_size=fused.group_size,
        bits=fused.bits,
        mode=fused.mode,
    )
    mix, injection = qwen4_hc_split_gates(int(module.hc_count), fused.down_out)(raw)
    t_len = int(hidden_states.shape[1])
    if t_len == 1 or (plain_rows and t_len <= plain_rows):
        up_proj = module.input_mix_weight_up(mix)
    else:
        up_proj = verifier_self._linear(module.input_mix_weight_up, mix)
    _, mix_streams, _ = hyper_pointwise_fn(int(module.hc_count), int(module.hidden_size))
    mixed = mix_streams(up_proj, normed)
    return mixed, hidden_states, injection


def qwen4_hc_exact_rows(
    verifier: Any,
    upstream: Callable[..., Any],
    modules: list[Any],
    max_rows: int = MAX_VERIFY_T,
) -> tuple[int, Any]:
    """Widest verify width up to ``max_rows`` where plain HC projections match single-row."""

    def outputs(result: Any) -> tuple[Any, ...]:
        return result if isinstance(result, tuple) else (result,)

    dtype = None
    try:
        per_width: dict[int, list[mx.array]] = {
            rows: [] for rows in range(MIN_VERIFY_T, max_rows + 1)
        }
        for index, module in enumerate(modules):
            projections = [
                module[name] for name in QWEN4_HC_PROJECTIONS if name in module
            ]
            if not projections or not all(
                isinstance(p, nn.QuantizedLinear) for p in projections
            ):
                return 0, None
            module_dtype = module.hc_norm.weight.dtype
            if not mx.issubdtype(module_dtype, mx.floating) or (
                dtype is not None and dtype != module_dtype
            ):
                return 0, None
            dtype = module_dtype
            dims = int(module.hc_count) * int(module.hidden_size)
            hidden = mx.random.normal(
                (1, max_rows, dims), key=mx.random.key(0x51E4 + index)
            ).astype(dtype)
            single = [
                outputs(upstream(verifier, module, hidden[:, i : i + 1]))
                for i in range(max_rows)
            ]
            for rows, checks in per_width.items():
                together = outputs(
                    upstream(_PLAIN_PROJECTIONS, module, hidden[:, :rows])
                )
                for slot, got in enumerate(together):
                    want = mx.concatenate([single[i][slot] for i in range(rows)], axis=1)
                    checks.append(mx.array_equal(got, want))
        verdicts = {
            rows: mx.all(mx.stack(checks)) for rows, checks in per_width.items()
        }
        mx.eval(list(verdicts.values()))
    except Exception as exc:  # noqa: BLE001
        logging.info("qwen4 hc exact check raised %r", exc)
        return 0, None
    exact = 0
    for rows in sorted(verdicts):
        if not bool(verdicts[rows].item()):
            break
        exact = rows
    return exact, (dtype if exact else None)


def qwen4_hc_fused_exact_rows(
    verifier: Any,
    upstream: Callable[..., Any],
    pairs: list[tuple[Any, FusedHCDownInject]],
    max_rows: int = MAX_VERIFY_T,
    *,
    hyper_pointwise_fn: Callable[[int, int], tuple[Any, Any, Any]],
) -> tuple[int, Any]:
    """Widest ``T`` in ``1..max_rows`` where fused down+inject matches single-row."""
    dtype = None
    try:
        per_width: dict[int, list[mx.array]] = {
            rows: [] for rows in range(1, max_rows + 1)
        }
        for index, (module, fused) in enumerate(pairs):
            module_dtype = module.hc_norm.weight.dtype
            if not mx.issubdtype(module_dtype, mx.floating) or (
                dtype is not None and dtype != module_dtype
            ):
                return 0, None
            dtype = module_dtype
            dims = int(module.hc_count) * int(module.hidden_size)
            hidden = mx.random.normal(
                (1, max_rows, dims), key=mx.random.key(0x62F1 + index)
            ).astype(dtype)
            single = [
                upstream(verifier, module, hidden[:, i : i + 1])
                for i in range(max_rows)
            ]
            plain_rows = getattr(module, QWEN4_HC_ROWS_ATTR, 0)
            for rows, checks in per_width.items():
                together = run_qwen4_hc_fused(
                    verifier,
                    module,
                    hidden[:, :rows],
                    fused,
                    plain_rows if plain_rows else 0,
                    hyper_pointwise_fn=hyper_pointwise_fn,
                )
                for slot, got in enumerate(together):
                    want = mx.concatenate([single[i][slot] for i in range(rows)], axis=1)
                    checks.append(mx.array_equal(got, want))
        verdicts = {
            rows: mx.all(mx.stack(checks)) for rows, checks in per_width.items()
        }
        mx.eval(list(verdicts.values()))
    except Exception as exc:  # noqa: BLE001
        logging.info("qwen4 hc fused check raised %r", exc)
        return 0, None
    exact = 0
    for rows in sorted(verdicts):
        if not bool(verdicts[rows].item()):
            break
        exact = rows
    return exact, (dtype if exact else None)


def qwen4_dense_sdpa_exact_rows(
    attentions: list[Any], max_rows: int = MAX_VERIFY_T
) -> tuple[int, Any]:
    """Widest verify width ``3..max_rows`` where bool-masked SDPA matches 1-token SDPA."""
    if max_rows < 3 or not attentions:
        return 0, None
    dtype = None
    configs = set()
    try:
        for attn in attentions:
            mod_dtype = attn.q_norm.weight.dtype
            if not mx.issubdtype(mod_dtype, mx.floating) or (
                dtype is not None and dtype != mod_dtype
            ):
                return 0, None
            dtype = mod_dtype
            n_heads = getattr(attn, "num_attention_heads", None)
            if n_heads is None:
                n_heads = attn.num_heads
            configs.add(
                (
                    int(n_heads),
                    int(attn.num_key_value_heads),
                    int(attn.head_dim),
                    float(attn.scale),
                )
            )
        per_width: dict[int, list[mx.array]] = {
            rows: [] for rows in range(3, max_rows + 1)
        }
        for cfg_idx, (n_heads, n_kv_heads, head_dim, scale) in enumerate(
            sorted(configs)
        ):
            for p_idx, prefix in enumerate((32, 256)):
                seed = 0x6A09 + cfg_idx * 17 + p_idx * 3
                q = mx.random.normal(
                    (1, n_heads, max_rows, head_dim), key=mx.random.key(seed)
                ).astype(dtype)
                k = mx.random.normal(
                    (1, n_kv_heads, prefix + max_rows, head_dim),
                    key=mx.random.key(seed + 1),
                ).astype(dtype)
                v = mx.random.normal(
                    (1, n_kv_heads, prefix + max_rows, head_dim),
                    key=mx.random.key(seed + 2),
                ).astype(dtype)
                single = [
                    scaled_dot_product_attention(
                        q[:, :, i : i + 1, :],
                        k[:, :, : prefix + i + 1, :],
                        v[:, :, : prefix + i + 1, :],
                        cache=None,
                        scale=scale,
                        mask=None,
                    )
                    for i in range(max_rows)
                ]
                for rows, checks in per_width.items():
                    key_len = prefix + rows
                    causal_mask = (
                        mx.arange(key_len)[None, None, None, :]
                        < (prefix + mx.arange(rows) + 1)[None, None, :, None]
                    )
                    got = scaled_dot_product_attention(
                        q[:, :, :rows, :],
                        k[:, :, :key_len, :],
                        v[:, :, :key_len, :],
                        cache=None,
                        scale=scale,
                        mask=causal_mask,
                    )
                    want = mx.concatenate(single[:rows], axis=2)
                    checks.append(mx.array_equal(got, want))
        verdicts = {
            rows: mx.all(mx.stack(checks)) for rows, checks in per_width.items()
        }
        mx.eval(list(verdicts.values()))
    except Exception as exc:  # noqa: BLE001
        logging.info("qwen4 dense sdpa check raised %r", exc)
        return 0, None

    exact = 0
    for rows in sorted(verdicts):
        if not bool(verdicts[rows].item()):
            break
        exact = rows
    if exact < 3:
        return 0, None
    return exact, dtype


__all__ = [
    "FusedHCDownInject",
    "QWEN4_HC_DTYPE_ATTR",
    "QWEN4_HC_FUSED_ATTR",
    "QWEN4_HC_FUSED_DTYPE_ATTR",
    "QWEN4_HC_FUSED_ROWS_ATTR",
    "QWEN4_HC_PROJECTIONS",
    "QWEN4_HC_ROWS_ATTR",
    "QWEN4_SDPA_DTYPE_ATTR",
    "QWEN4_SDPA_ROWS_ATTR",
    "_PLAIN_PROJECTIONS",
    "_PlainProjections",
    "build_fused_hc_down_inject",
    "qwen4_dense_sdpa_exact_rows",
    "qwen4_hc_exact_rows",
    "qwen4_hc_fused_exact_rows",
    "qwen4_hc_modules",
    "qwen4_hc_split_gates",
    "qwen4_qsa_attentions",
    "run_qwen4_hc_fused",
]
