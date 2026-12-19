"""Self-contained inference-only LoRA and DoRA adapter loader for MLX models.

Restores ``LoRALinear``, ``DoRALinear``, ``LoRAEmbedding``, ``DoRAEmbedding``,
``LoRASwitchLinear``, legacy ``LoRaLayer`` (``rank`` / ``alpha``), and
``fine_tune_type="full"`` checkpoints directly onto MLX ``nn.Module`` trees with
zero ``mlx_vlm`` or provider imports.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .moe import QuantizedSwitchLinear, SwitchLinear

DEFAULT_LORA_NUM_LAYERS = -1
_ADAPTER_LEAVES = frozenset({"lora_a", "lora_b", "m", "A", "B", "a", "b"})
_LAYER_PARAMETER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")


def _dequantize_linear_weight(layer: Any) -> mx.array:
    """Dequantize a quantized linear, embedding, or switch-linear weight."""
    kwargs: dict[str, Any] = {
        "group_size": layer.group_size,
        "bits": layer.bits,
        "mode": getattr(layer, "mode", "affine"),
    }
    gs = layer.get("global_scale") if hasattr(layer, "get") else getattr(layer, "global_scale", None)
    if gs is not None:
        kwargs["global_scale"] = gs
    return mx.dequantize(
        layer.weight,
        layer.scales,
        getattr(layer, "biases", None),
        **kwargs,
    )


def _unpacked_input_dims(layer: Union[nn.Linear, nn.QuantizedLinear]) -> tuple[int, int]:
    """Return ``(output_dims, input_dims)`` accounting for quantized bit packing."""
    output_dims, input_dims = layer.weight.shape
    if isinstance(layer, nn.QuantizedLinear):
        input_dims = input_dims * 32 // layer.bits
    return output_dims, input_dims


class LoRaLayer(nn.Module):
    """Legacy LoRA wrapper (``adapter_config.json`` with bare ``rank`` / ``alpha``)."""

    def __init__(
        self,
        linear: Union[nn.Linear, nn.QuantizedLinear],
        rank: int,
        alpha: float = 0.1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.original_layer = linear
        self.dropout = nn.Dropout(p=dropout)

        output_dims, input_dims = _unpacked_input_dims(linear)
        std_dev = 1.0 / math.sqrt(rank)
        self.A = mx.random.uniform(
            low=-std_dev,
            high=std_dev,
            shape=(input_dims, rank),
        )
        self.B = mx.zeros((rank, output_dims))
        self.scale = alpha / rank

    @property
    def weight(self) -> mx.array:
        return self.original_layer.weight

    def __call__(self, x: mx.array) -> mx.array:
        y = self.original_layer(x)
        lora_update = (self.dropout(x) @ self.A) @ self.B
        return y + (self.scale * lora_update).astype(x.dtype)


class LoRALinear(nn.Module):
    """Low-rank adapter over ``nn.Linear`` or ``nn.QuantizedLinear``."""

    @staticmethod
    def from_base(
        linear: Union[nn.Linear, nn.QuantizedLinear],
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
    ) -> LoRALinear:
        output_dims, input_dims = _unpacked_input_dims(linear)
        lora_lin = LoRALinear(
            input_dims=input_dims,
            output_dims=output_dims,
            r=r,
            dropout=dropout,
            scale=scale,
        )
        lora_lin.linear = linear
        return lora_lin

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dims, output_dims, bias=bias)
        self.dropout = nn.Dropout(p=dropout)
        self.scale = scale

        init_scale = 1.0 / math.sqrt(input_dims)
        self.lora_a = mx.random.uniform(
            low=-init_scale,
            high=init_scale,
            shape=(input_dims, r),
        )
        self.lora_b = mx.zeros(shape=(r, output_dims))

    @property
    def weight(self) -> mx.array:
        """The base weight, for model code that reads its dtype or shape."""
        return self.linear.weight

    def fuse(self, dequantize: bool = False) -> Union[nn.Linear, nn.QuantizedLinear]:
        linear = self.linear
        bias = "bias" in linear
        is_quantized = isinstance(linear, nn.QuantizedLinear)
        weight = _dequantize_linear_weight(linear) if is_quantized else linear.weight

        output_dims, input_dims = weight.shape
        fused_linear = nn.Linear(input_dims, output_dims, bias=bias)
        delta = ((self.scale * self.lora_b.T) @ self.lora_a.T).astype(weight.dtype)
        fused_linear.weight = weight + delta
        if bias:
            fused_linear.bias = linear.bias

        if is_quantized and not dequantize:
            fused_linear = nn.QuantizedLinear.from_linear(
                fused_linear,
                linear.group_size,
                linear.bits,
                mode=getattr(linear, "mode", "affine"),
            )
        return fused_linear

    def __call__(self, x: mx.array) -> mx.array:
        y = self.linear(x)
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(x.dtype)


class LoRASwitchLinear(nn.Module):
    """Low-rank adapter over MoE ``SwitchLinear`` or ``QuantizedSwitchLinear``."""

    @staticmethod
    def from_base(
        linear: Union[SwitchLinear, QuantizedSwitchLinear],
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
    ) -> LoRASwitchLinear:
        lora_lin = LoRASwitchLinear(
            input_dims=linear.input_dims,
            output_dims=linear.output_dims,
            num_experts=linear.num_experts,
            r=r,
            dropout=dropout,
            scale=scale,
        )
        lora_lin.linear = linear
        return lora_lin

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.linear = SwitchLinear(input_dims, output_dims, num_experts, bias=bias)
        self.dropout = nn.Dropout(p=dropout)
        self.scale = scale

        init_scale = 1.0 / math.sqrt(input_dims)
        self.lora_a = mx.random.uniform(
            low=-init_scale,
            high=init_scale,
            shape=(num_experts, r, input_dims),
        )
        self.lora_b = mx.zeros(shape=(num_experts, output_dims, r))
        self.num_experts = num_experts

    def fuse(
        self, dequantize: bool = False
    ) -> Union[SwitchLinear, QuantizedSwitchLinear]:
        linear = self.linear
        bias = "bias" in linear
        is_quantized = isinstance(linear, QuantizedSwitchLinear)
        weight = _dequantize_linear_weight(linear) if is_quantized else linear.weight

        num_experts, output_dims, input_dims = weight.shape
        fused_linear = SwitchLinear(input_dims, output_dims, num_experts, bias=bias)
        lora_b = self.scale * self.lora_b
        lora_a = self.lora_a.reshape(num_experts, -1, input_dims)
        fused_linear.weight = weight + (lora_b @ lora_a).astype(weight.dtype)
        if bias:
            fused_linear.bias = linear.bias

        if is_quantized and not dequantize:
            has_gs = linear.get("global_scale") is not None
            fused_linear = fused_linear.to_quantized(
                group_size=linear.group_size,
                bits=linear.bits,
                mode=getattr(linear, "mode", "affine"),
                global_scale=has_gs,
            )
        return fused_linear

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        y = self.linear(x, indices, sorted_indices=sorted_indices)
        z = mx.gather_mm(
            self.dropout(x),
            self.lora_a.swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )
        z = mx.gather_mm(
            z,
            self.lora_b.swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )
        return y + (self.scale * z).astype(x.dtype)


class LoRAEmbedding(nn.Module):
    """Low-rank adapter over ``nn.Embedding`` or ``nn.QuantizedEmbedding``."""

    @staticmethod
    def from_base(
        embedding: Union[nn.Embedding, nn.QuantizedEmbedding],
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
    ) -> LoRAEmbedding:
        num_embeddings, dims = embedding.weight.shape
        if isinstance(embedding, nn.QuantizedEmbedding):
            dims = dims * 32 // embedding.bits
        lora_embedding = LoRAEmbedding(
            num_embeddings=num_embeddings,
            dims=dims,
            r=r,
            dropout=dropout,
            scale=scale,
        )
        lora_embedding.embedding = embedding
        return lora_embedding

    def __init__(
        self,
        num_embeddings: int,
        dims: int,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, dims)
        self.dropout = nn.Dropout(p=dropout)
        self.scale = scale

        init_scale = 1.0 / math.sqrt(num_embeddings)
        self.lora_a = mx.random.uniform(
            low=-init_scale,
            high=init_scale,
            shape=(num_embeddings, r),
        )
        self.lora_b = mx.zeros(shape=(r, dims))

    def fuse(
        self, dequantize: bool = False
    ) -> Union[nn.Embedding, nn.QuantizedEmbedding]:
        embedding = self.embedding
        is_quantized = isinstance(embedding, nn.QuantizedEmbedding)
        weight = _dequantize_linear_weight(embedding) if is_quantized else embedding.weight

        num_embeddings, dims = weight.shape
        fused_embedding = nn.Embedding(num_embeddings, dims)
        fused_embedding.weight = weight + ((self.scale * self.lora_a) @ self.lora_b).astype(
            weight.dtype
        )

        if is_quantized and not dequantize:
            fused_embedding = nn.QuantizedEmbedding.from_embedding(
                fused_embedding,
                group_size=embedding.group_size,
                bits=embedding.bits,
                mode=getattr(embedding, "mode", "affine"),
            )
        return fused_embedding

    def __call__(self, x: mx.array) -> mx.array:
        y = self.embedding(x)
        z = self.dropout(self.lora_a[x] @ self.lora_b)
        return y + (self.scale * z).astype(y.dtype)

    def as_linear(self, x: mx.array) -> mx.array:
        y = self.embedding.as_linear(x)
        z = (self.dropout(x) @ self.lora_b.T) @ self.lora_a.T
        return y + (self.scale * z).astype(x.dtype)


class DoRALinear(nn.Module):
    """Weight-decomposed low-rank adapter (DoRA) over ``nn.Linear`` / ``nn.QuantizedLinear``."""

    @staticmethod
    def from_base(
        linear: Union[nn.Linear, nn.QuantizedLinear],
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
    ) -> DoRALinear:
        output_dims, input_dims = _unpacked_input_dims(linear)
        dora_lin = DoRALinear(
            input_dims=input_dims,
            output_dims=output_dims,
            r=r,
            dropout=dropout,
            scale=scale,
        )
        dora_lin.set_linear(linear)
        return dora_lin

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.set_linear(nn.Linear(input_dims, output_dims, bias=bias))
        self.dropout = nn.Dropout(p=dropout)
        self.scale = scale

        init_scale = 1.0 / math.sqrt(input_dims)
        self.lora_a = mx.random.uniform(
            low=-init_scale,
            high=init_scale,
            shape=(input_dims, r),
        )
        self.lora_b = mx.zeros(shape=(r, output_dims))

    @property
    def weight(self) -> mx.array:
        """The base weight, for model code that reads its dtype or shape."""
        return self.linear.weight

    def set_linear(self, linear: Union[nn.Linear, nn.QuantizedLinear]) -> None:
        self.linear = linear
        self.m = mx.linalg.norm(self._dequantized_weight().astype(mx.float32), axis=1)

    def _is_quantized(self) -> bool:
        return isinstance(self.linear, nn.QuantizedLinear)

    def _dequantized_weight(self) -> mx.array:
        if self._is_quantized():
            return _dequantize_linear_weight(self.linear)
        return self.linear.weight

    def fuse(self, dequantize: bool = False) -> Union[nn.Linear, nn.QuantizedLinear]:
        linear = self.linear
        bias = "bias" in linear
        weight = self._dequantized_weight()

        output_dims, input_dims = weight.shape
        fused_linear = nn.Linear(input_dims, output_dims, bias=False)
        lora_b = self.scale * self.lora_b.T
        lora_a = self.lora_a.T
        weight = weight + (lora_b @ lora_a).astype(weight.dtype)
        norm_scale = self.m / mx.linalg.norm(weight, axis=1)
        fused_linear.weight = (norm_scale[:, None] * weight).astype(weight.dtype)
        if bias:
            fused_linear.bias = linear.bias

        if self._is_quantized() and not dequantize:
            fused_linear = nn.QuantizedLinear.from_linear(
                fused_linear,
                group_size=linear.group_size,
                bits=linear.bits,
                mode=getattr(linear, "mode", "affine"),
            )
        return fused_linear

    def __call__(self, x: mx.array) -> mx.array:
        w = self._dequantized_weight()
        y = x @ w.T
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        out = y + (self.scale * z).astype(x.dtype)

        adapted = w + (self.scale * self.lora_b.T) @ self.lora_a.T
        denom = mx.stop_gradient(mx.linalg.norm(adapted, axis=1))
        out = (self.m / denom).astype(x.dtype) * out

        if "bias" in self.linear:
            out = out + self.linear.bias
        return out


class DoRAEmbedding(nn.Module):
    """Weight-decomposed low-rank adapter (DoRA) over ``nn.Embedding``."""

    @staticmethod
    def from_base(
        embedding: nn.Embedding,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
    ) -> DoRAEmbedding:
        if isinstance(embedding, nn.QuantizedEmbedding):
            raise ValueError("DoRAEmbedding does not yet support quantization.")
        num_embeddings, dims = embedding.weight.shape
        dora_embedding = DoRAEmbedding(
            num_embeddings=num_embeddings,
            dims=dims,
            r=r,
            dropout=dropout,
            scale=scale,
        )
        dora_embedding.set_embedding(embedding)
        return dora_embedding

    def __init__(
        self,
        num_embeddings: int,
        dims: int,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 20.0,
    ) -> None:
        super().__init__()
        self.set_embedding(nn.Embedding(num_embeddings, dims))
        self.dropout = nn.Dropout(p=dropout)
        self.scale = scale

        init_scale = 1.0 / math.sqrt(num_embeddings)
        self.lora_a = mx.random.uniform(
            low=-init_scale,
            high=init_scale,
            shape=(num_embeddings, r),
        )
        self.lora_b = mx.zeros(shape=(r, dims))

    def set_embedding(self, embedding: nn.Embedding) -> None:
        self.embedding = embedding
        self.m = mx.linalg.norm(embedding.weight, axis=1)

    def fuse(self, dequantize: bool = False) -> nn.Embedding:
        del dequantize
        weight = self.embedding.weight
        num_embeddings, dims = weight.shape
        fused_embedding = nn.Embedding(num_embeddings, dims)
        adapted = weight + ((self.scale * self.lora_a) @ self.lora_b).astype(weight.dtype)
        norm_scale = self.m / mx.linalg.norm(adapted, axis=1)
        fused_embedding.weight = (norm_scale[:, None] * adapted).astype(weight.dtype)
        return fused_embedding

    def __call__(self, x: mx.array) -> mx.array:
        y = self.embedding(x)
        z = self.scale * self.lora_a[x] @ self.lora_b
        out = y + self.dropout(z).astype(y.dtype)

        adapted = y + z
        denom = mx.stop_gradient(mx.linalg.norm(adapted, axis=-1))
        return (self.m[x] / denom)[..., None] * out

    def as_linear(self, x: mx.array) -> mx.array:
        y = self.embedding.as_linear(x)
        z = (self.dropout(x) @ self.lora_b.T) @ self.lora_a.T
        out = y + (self.scale * z).astype(x.dtype)

        adapted = self.embedding.weight + (self.scale * self.lora_a) @ self.lora_b
        denom = mx.stop_gradient(mx.linalg.norm(adapted, axis=1))
        return (self.m / denom) * out


# ── Module navigation & quantization helpers ────────────────────────────────


def get_module_by_name(model: Any, name: str) -> Any:
    """Resolve a dotted module path (supporting list indices) on ``model``."""
    module = model
    for part in name.split("."):
        if part.isdigit():
            module = module[int(part)]
        else:
            module = getattr(module, part)
    return module


def set_module_by_name(model: Any, name: str, new_module: Any) -> None:
    """Replace the module at dotted path ``name`` on ``model``."""
    parent, _, key = name.rpartition(".")
    module = get_module_by_name(model, parent) if parent else model
    if key.isdigit():
        module[int(key)] = new_module
    else:
        setattr(module, key, new_module)


def _adapter_target(model: nn.Module) -> nn.Module:
    """Return the transformer module that owns the target layers."""
    language_model = getattr(model, "language_model", None)
    if language_model is not None:
        inner = getattr(language_model, "model", None)
        if not hasattr(language_model, "layers") and inner is not None and hasattr(inner, "layers"):
            return inner
        return language_model
    inner_model = getattr(model, "model", None)
    if inner_model is not None and hasattr(inner_model, "layers"):
        return inner_model
    return model


def _record_adapter_config(model: Any, config: Dict[str, Any]) -> None:
    model_config = getattr(model, "config", None)
    if isinstance(model_config, dict):
        model_config["lora"] = config
    elif model_config is not None:
        model_config.lora = config
    model._heylook_adapter_config = config
    model._vlm_adapter_config = config


def _read_checkpoint(
    path: Union[str, Path], *, require_config: bool = True
) -> tuple[Path, Dict[str, Any] | None]:
    resolved = Path(path).expanduser()
    if not resolved.exists():
        raise FileNotFoundError(f"The checkpoint path does not exist: {resolved}")
    if resolved.is_dir():
        weights = resolved / "adapters.safetensors"
        if not weights.is_file():
            weights = resolved / "weights.safetensors"
    else:
        weights = resolved
    if not weights.is_file():
        raise FileNotFoundError(
            f"No checkpoint weights found in {resolved}. Pass the saved .safetensors file directly."
        )
    config_path = weights.parent / "adapter_config.json"
    if not config_path.is_file():
        if require_config:
            raise FileNotFoundError(
                f"Missing adapter metadata: {config_path}. "
                "Keep adapter_config.json beside the saved weights."
            )
        return weights, None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint metadata must be a JSON object: {config_path}")
    return weights, config


def _restore_quantization(model: nn.Module, config: Dict[str, Dict[str, Any]]) -> None:
    """Recreate the saved base quantization before attaching adapters."""
    if not config:
        return
    modules = dict(model.named_modules())
    pending: dict[str, Dict[str, Any]] = {}
    for name, parameters in config.items():
        layer = modules.get(name)
        if isinstance(layer, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            actual = {
                "group_size": layer.group_size,
                "bits": layer.bits,
                "mode": getattr(layer, "mode", "affine"),
            }
            if actual != parameters:
                raise ValueError(
                    f"Quantization differs for {name}: expected {parameters}, got {actual}. "
                    "Load the original base checkpoint or a floating-point base."
                )
        elif isinstance(layer, (nn.Linear, nn.Embedding)):
            pending[name] = parameters
        else:
            raise ValueError(
                f"Cannot restore quantization for missing or unsupported layer {name}."
            )
    if pending:
        nn.quantize(model, class_predicate=lambda name, _: pending.get(name, False))


def dequantize_model(model: nn.Module) -> nn.Module:
    """Replace quantized linear and embedding modules with float modules."""
    replacements = []
    for name, layer in model.named_modules():
        if not isinstance(layer, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            continue
        weight = _dequantize_linear_weight(layer)
        if isinstance(layer, nn.QuantizedLinear):
            replacement: nn.Module = nn.Linear(
                weight.shape[1], weight.shape[0], bias="bias" in layer
            )
            if "bias" in layer:
                replacement.bias = layer.bias
        else:
            replacement = nn.Embedding(weight.shape[0], weight.shape[1])
        replacement.weight = weight
        replacements.append((name, replacement))
    if replacements:
        model.update_modules(tree_unflatten(replacements))
    return model


def _to_lora_module(
    layer: nn.Module, lora_parameters: Dict[str, Any], *, use_dora: bool = False
) -> nn.Module:
    rank = int(lora_parameters["rank"])
    dropout = float(lora_parameters.get("dropout", 0.0))
    if "scale" in lora_parameters:
        scale = float(lora_parameters["scale"])
    elif "alpha" in lora_parameters:
        scale = float(lora_parameters["alpha"]) / rank
    else:
        scale = 20.0

    if not use_dora and hasattr(layer, "to_lora"):
        return layer.to_lora(r=rank, scale=scale, dropout=dropout)

    if isinstance(layer, (nn.Linear, nn.QuantizedLinear)):
        lora_cls: Any = DoRALinear if use_dora else LoRALinear
    elif isinstance(layer, (SwitchLinear, QuantizedSwitchLinear)):
        if use_dora:
            raise ValueError(f"{type(layer).__name__} doesn't support DoRA yet.")
        lora_cls = LoRASwitchLinear
    elif isinstance(layer, (nn.Embedding, nn.QuantizedEmbedding)):
        lora_cls = DoRAEmbedding if use_dora else LoRAEmbedding
    else:
        raise ValueError(f"Can't convert layer of type {type(layer).__name__} to LoRA")

    return lora_cls.from_base(layer, r=rank, scale=scale, dropout=dropout)


def linear_to_lora_layers(
    model: nn.Module,
    num_layers: int,
    config: Dict[str, Any],
    use_dora: bool = False,
) -> None:
    """Convert eligible modules on ``model`` (and its last ``num_layers`` blocks) to LoRA/DoRA."""
    keys = config.get("keys", None)
    if keys is None:
        discovered: set[str] = set()
        supported_types = (
            nn.Linear,
            nn.QuantizedLinear,
            SwitchLinear,
            QuantizedSwitchLinear,
            nn.Embedding,
            nn.QuantizedEmbedding,
        )

        def _collect(path: str, module: nn.Module) -> None:
            if hasattr(module, "to_lora") or isinstance(module, supported_types):
                discovered.add(path)

        for layer in getattr(model, "layers", ()):
            layer.apply_to_modules(_collect)
        keys = discovered

    layers = getattr(model, "layers", ())
    slice_start = -max(num_layers, 0) if num_layers > 0 else 0
    target_layers = layers if num_layers < 0 else (layers[slice_start:] if num_layers > 0 else ())
    for layer in target_layers:
        lora_layers = [
            (k, _to_lora_module(m, config, use_dora=use_dora))
            for k, m in layer.named_modules()
            if k in keys
        ]
        if lora_layers:
            layer.update_modules(tree_unflatten(lora_layers))

    lora_modules = [
        (k, _to_lora_module(m, config, use_dora=use_dora))
        for k, m in model.named_modules()
        if k in keys
    ]
    if lora_modules:
        model.update_modules(tree_unflatten(lora_modules))


def find_all_linear_names(model: nn.Module) -> list[str]:
    """Discover leaf linear layer names on ``model``, excluding multimodal projectors and ``lm_head``."""
    lora_module_names: set[str] = set()
    multimodal_keywords = (
        "mm_projector",
        "vision_tower",
        "vision_resampler",
        "aligner",
    )
    for name, module in model.named_modules():
        if any(kw in name for kw in multimodal_keywords):
            continue
        if isinstance(module, (nn.Linear, nn.QuantizedLinear)):
            parts = name.split(".")
            lora_module_names.add(parts[0] if len(parts) == 1 else parts[-1])
    lora_module_names.discard("lm_head")
    return sorted(lora_module_names)


def _freeze_known_towers(model: nn.Module) -> None:
    top_level_to_freeze = {
        "language_model",
        "vision_model",
        "vision_tower",
        "visual",
        "vision",
        "vision_encoder",
        "aligner",
        "connector",
        "multi_modal_projector",
        "mm_projector",
        "audio_tower",
        "embed_audio",
        "embed_vision",
    }
    for name, _module in model.named_modules():
        top_name = name.split(".")[0]
        if top_name in top_level_to_freeze and hasattr(model, top_name):
            try:
                model[top_name].freeze()
            except Exception:
                try:
                    top = model[top_name]
                    leaves = tree_flatten(
                        top.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)
                    )
                    for _, leaf in leaves:
                        leaf.freeze(recurse=False)
                except Exception:
                    pass


def _resolve_legacy_targets(model: nn.Module, linear_layers: list[str]) -> list[str]:
    target = _adapter_target(model)
    prefix = next(
        (name for name, module in model.named_modules() if module is target), ""
    )
    modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, (nn.Linear, nn.QuantizedLinear))
    }
    candidates = [
        name for name in modules if not prefix or name.startswith(prefix + ".")
    ]
    keys: list[str] = []
    for name in linear_layers:
        if name in modules:
            matches = [name]
        elif "." in name:
            matches = [k for k in (name, f"{prefix}.{name}") if k in modules]
        else:
            matches = [k for k in candidates if k.split(".")[-1] == name]
        if not matches:
            raise ValueError(
                f"No matching Linear targets for {name}. Available layer names: {sorted(modules)}."
            )
        keys.extend(matches)
    if not keys:
        raise ValueError(
            f"No matching Linear targets. Available layer names: {sorted(modules)}."
        )
    return list(dict.fromkeys(keys))


def _layer_place(name: str) -> tuple[int, str] | None:
    match = _LAYER_PARAMETER_RE.search(name)
    if match is None:
        return None
    return int(match.group(1)), match.group(2)


def _match_adapter_weights_by_layer(
    weights: dict[str, mx.array], allowed: dict[str, mx.array]
) -> dict[str, mx.array]:
    """Remap adapter tensor keys across text/VLM layer prefixes when unambiguous."""
    by_place: dict[tuple[int, str], list[str]] = {}
    for name in allowed:
        place = _layer_place(name)
        if place is not None:
            by_place.setdefault(place, []).append(name)
    matched: dict[str, mx.array] = {}
    for name, w in weights.items():
        if name not in allowed:
            place = _layer_place(name)
            if place is not None:
                candidates = by_place.get(place, [])
                if len(candidates) == 1 and candidates[0] not in weights:
                    name = candidates[0]
            else:
                alt = (
                    name.removeprefix("language_model.")
                    if name.startswith("language_model.")
                    else f"language_model.{name}"
                )
                if alt in allowed and alt not in weights:
                    name = alt
        matched[name] = w
    return matched


def _load_validated_adapter_weights(
    model: nn.Module, weights_path: Path, *, fine_tune_type: str
) -> None:
    weights = mx.load(str(weights_path))
    params = dict(tree_flatten(model.parameters()))
    if fine_tune_type == "full":
        allowed = params
    else:
        allowed = {
            name: param
            for name, param in params.items()
            if name.rsplit(".", 1)[-1] in _ADAPTER_LEAVES
        }
        weights = _match_adapter_weights_by_layer(weights, allowed)
    errors: list[str] = []
    for name, w in weights.items():
        if name not in allowed:
            errors.append(f"  {name}: not an adapter parameter in the model")
        elif w.shape != allowed[name].shape:
            errors.append(
                f"  {name}: adapter shape {tuple(w.shape)} does not match "
                f"model parameter shape {tuple(allowed[name].shape)}"
            )
    if errors:
        raise ValueError(
            f"Adapter at {weights_path} contains incompatible tensors:\n"
            + "\n".join(errors)
        )
    model.load_weights(list(weights.items()), strict=False)


def _apply_lora_parameters(model: nn.Module, config: Dict[str, Any]) -> nn.Module:
    lora_parameters = dict(config["lora_parameters"])
    fine_tune_type = config.get("fine_tune_type", "lora")
    use_dora = fine_tune_type == "dora"
    num_layers = int(config.get("num_layers", DEFAULT_LORA_NUM_LAYERS))

    if fine_tune_type == "full":
        return model

    target_owner = _adapter_target(model)
    if "keys" not in lora_parameters:
        linear_to_lora_layers(
            target_owner,
            num_layers,
            lora_parameters,
            use_dora=use_dora,
        )
        return model

    per_layer_or_target_keys: list[str] = []
    for name in lora_parameters["keys"]:
        target: Any = model
        try:
            module = get_module_by_name(target, name)
        except (AttributeError, IndexError, KeyError):
            per_layer_or_target_keys.append(name)
            continue
        set_module_by_name(
            target, name, _to_lora_module(module, lora_parameters, use_dora=use_dora)
        )
    if per_layer_or_target_keys:
        linear_to_lora_layers(
            target_owner,
            num_layers,
            {**lora_parameters, "keys": per_layer_or_target_keys},
            use_dora=use_dora,
        )
    return model


def _apply_legacy_lora_layers(model: nn.Module, config: Dict[str, Any]) -> nn.Module:
    rank = int(config["rank"])
    alpha = float(config.get("alpha", 0.1))
    dropout = float(config.get("dropout", 0.1))
    if rank <= 0:
        raise ValueError("LoRA rank must be positive.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(
            "LoRA dropout must be between 0 (inclusive) and 1 (exclusive)."
        )
    target_owner = _adapter_target(model)
    names = find_all_linear_names(target_owner)
    keys = _resolve_legacy_targets(model, names)
    _freeze_known_towers(model)
    model.freeze()
    for name in keys:
        module = get_module_by_name(model, name)
        set_module_by_name(model, name, LoRaLayer(module, rank, alpha, dropout))
    return model


def apply_lora_layers(model: nn.Module, adapter_path: Union[str, Path]) -> nn.Module:
    """Restore LoRA, DoRA, legacy LoRA, or full-finetune weights onto ``model``.

    Pass either a directory containing ``adapters.safetensors`` /
    ``weights.safetensors`` and ``adapter_config.json``, or the ``.safetensors``
    file directly with ``adapter_config.json`` beside it.
    """
    weights_path, config = _read_checkpoint(adapter_path)
    assert config is not None
    if config.get("fine_tune_type") == "full":
        dequantize_model(model)
        model.load_weights(str(weights_path), strict=True)
        _record_adapter_config(model, config)
        return model
    if "rank" not in config and "lora_parameters" not in config:
        raise ValueError("The adapter does not have lora params in the config")
    _restore_quantization(model, config.get("base_quantization", {}))
    model.freeze()
    if "lora_parameters" in config:
        _apply_lora_parameters(model, config)
    else:
        _apply_legacy_lora_layers(model, config)
    _load_validated_adapter_weights(
        model,
        weights_path,
        fine_tune_type=str(config.get("fine_tune_type", "lora")),
    )
    _record_adapter_config(model, config)
    return model


load_adapters = apply_lora_layers

__all__ = [
    "DEFAULT_LORA_NUM_LAYERS",
    "DoRAEmbedding",
    "DoRALinear",
    "LoRAEmbedding",
    "LoRALinear",
    "LoRASwitchLinear",
    "LoRaLayer",
    "apply_lora_layers",
    "dequantize_model",
    "find_all_linear_names",
    "get_module_by_name",
    "linear_to_lora_layers",
    "load_adapters",
    "set_module_by_name",
]
