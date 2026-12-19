"""Native ``B=1`` Qwen 3.5 / Qwen 3.8 MTP drafter (standalone and bundled)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import struct
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.caches import KVCache, create_attention_mask
from .._primitives.kernels.moe_kernels import bind_native_qwen4_moe_fused
from .._primitives.loader import (
    install_model_weights,
    load_checkpoint_config,
    load_checkpoint_weights,
)
from .._primitives.mtp import AutoregressiveMTPDraftModel
from .._primitives.protocol import BaseModelConfig, config_kwargs
from .config import Qwen3_5TextConfig
from .language import Qwen3_5DecoderLayer, Qwen3_5MLP, Qwen3_5SparseMoeBlock

MTP_PREFIXES: tuple[str, ...] = (
    "language_model.model.mtp.",
    "model.language_model.mtp.",
    "language_model.mtp.",
    "model.mtp.",
    "mtp.",
)
_MTP_NORM_SUFFIXES: tuple[str, ...] = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    "norm.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)
_EXPERT_PATTERN = re.compile(
    r"(.*\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)


@dataclass
class Qwen3_5MTPConfig(BaseModelConfig):
    model_type: str = "qwen3_5_mtp"
    text_config: Optional[Qwen3_5TextConfig] = None
    block_size: int = 3
    runtime_block_size: Optional[int] = None
    tie_word_embeddings: bool = False
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        if isinstance(self.text_config, Mapping):
            self.text_config = Qwen3_5TextConfig.from_dict(self.text_config)
        if self.text_config is not None:
            self.tie_word_embeddings = bool(self.text_config.tie_word_embeddings)

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Qwen3_5MTPConfig":
        flat = dict(params)
        text_config = flat.get("text_config") or {}
        mtp_depth = int(
            (text_config.get("mtp_num_hidden_layers") if isinstance(text_config, Mapping) else None)
            or 1
        )
        flat.setdefault("block_size", mtp_depth + 2)
        return cls(**config_kwargs(cls, flat))

    from_hf_dict = from_dict


class Qwen3_5MTPDraftModel(AutoregressiveMTPDraftModel):
    """Native ``B=1`` Qwen 3.5 / 3.8 MTP drafter with ``default_runtime_block_size = 4``.

    Inherits ``AutoregressiveMTPDraftModel`` for stateful KV caching and native
    non-greedy draft probability capture. Defaulting runtime block size to 4
    lifts the 2/2 acceptance ceiling and lands target verify at ``T=4`` where
    MLX's 8-bit ``affine_qmv_mma`` kernel takes over.
    """

    default_runtime_block_size = 4
    prefer_requested_block_size = True
    is_native_drafter = True
    _heylook_native_drafter = True

    def __init__(self, config: Qwen3_5MTPConfig) -> None:
        super().__init__(config)
        text_config = config.text_config
        if text_config is None:
            raise ValueError("Qwen3_5MTPConfig.text_config must be set")
        self.args = text_config
        hidden_size = text_config.hidden_size
        mtp_layers = max(1, int(getattr(text_config, "mtp_num_hidden_layers", 1) or 1))
        layer_config = replace(
            text_config,
            num_hidden_layers=mtp_layers,
            full_attention_interval=1,
        )
        self.fc = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.pre_fc_norm_embedding = nn.RMSNorm(
            hidden_size, eps=text_config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = nn.RMSNorm(
            hidden_size, eps=text_config.rms_norm_eps
        )
        self.layers = [
            Qwen3_5DecoderLayer(args=layer_config, layer_idx=0)
            for _ in range(mtp_layers)
        ]
        self.norm = nn.RMSNorm(hidden_size, eps=text_config.rms_norm_eps)
        self._input_embed_scale: float = 1.0
        self._greedy_argmax_fn: Any = None

    def bind(self, target_model: Any) -> "Qwen3_5MTPDraftModel":
        super().bind(target_model)
        lm = getattr(target_model, "language_model", target_model)
        inner = getattr(lm, "model", lm)
        self._input_embed_scale = float(getattr(inner, "embed_scale", 1.0))
        self._greedy_argmax_fn = getattr(lm, "speculative_argmax_from_hidden", None)
        return self

    def validate_target_compatibility(self, target_model: Any) -> None:
        target = getattr(target_model, "language_model", target_model)
        args = getattr(target, "args", None)
        model_type = str(getattr(args, "model_type", ""))
        if model_type and not model_type.startswith(("qwen3_5", "qwen3_8")):
            raise ValueError(
                "Qwen3.5 MTP requires a Qwen3.5/3.8 target model, got "
                f"model_type={model_type!r}."
            )

    def make_cache(self) -> list[KVCache]:
        return [KVCache() for _ in self.layers]

    def _forward_tokens(
        self,
        tokens: mx.array,
        hidden: mx.array,
        token_dtype: mx.Dtype,
        **kwargs: Any,
    ) -> tuple[mx.array, mx.array]:
        token_embed = self._input_embed(tokens.astype(token_dtype))
        if self._input_embed_scale != 1.0:
            token_embed = token_embed * self._input_embed_scale
        logits_hidden, next_hidden = self._forward_hidden(
            token_embed,
            hidden[:, : tokens.shape[1], ...],
            tokens,
            self._cache,
            **kwargs,
        )
        self._next_position += int(tokens.shape[1])
        return logits_hidden, next_hidden

    def _forward_hidden(
        self,
        token_embed: mx.array,
        hidden: mx.array,
        tokens: mx.array,
        cache: Optional[list[Any]],
        **kwargs: Any,
    ) -> tuple[mx.array, mx.array]:
        del kwargs
        h = mx.concatenate(
            [
                self.pre_fc_norm_embedding(token_embed),
                self.pre_fc_norm_hidden(hidden),
            ],
            axis=-1,
        )
        h = self.fc(h)
        if cache is None:
            cache = [None] * len(self.layers)
        position_ids = self._position_ids(length=int(tokens.shape[1]))
        for layer, layer_cache in zip(self.layers, cache):
            mask = (
                create_attention_mask(h, layer_cache)
                if layer_cache is not None
                else ("causal" if h.shape[1] > 1 else None)
            )
            h = layer(h, mask=mask, cache=layer_cache, position_ids=position_ids)
        out = self.norm(h)
        return out, out

    def bind_runtime_optimizations(self) -> bool:
        """Fuse MTP full-attention QKV and MLP gate+up (or MoE plans)."""
        bound = bool(self.args.is_moe and bind_native_qwen4_moe_fused(self))
        for layer in self.layers:
            if not layer.is_linear and layer.self_attn.try_fuse_qkv():
                bound = True
            if isinstance(layer.mlp, Qwen3_5MLP):
                if layer.mlp.try_fuse_gate_up():
                    bound = True
            elif isinstance(layer.mlp, Qwen3_5SparseMoeBlock):
                if not getattr(layer.mlp, "_heylook_moe_fused_bound", False):
                    if layer.mlp.shared_expert.try_fuse_gate_up():
                        bound = True
        return bound

    def sanitize(
        self,
        weights: dict[str, mx.array],
        *,
        shift_norms: Optional[bool] = None,
    ) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        for key, value in weights.items():
            is_hf_layout = False
            for prefix in MTP_PREFIXES:
                if key.startswith(prefix):
                    is_hf_layout = prefix != "language_model.mtp."
                    key = key[len(prefix) :]
                    break
            do_shift = is_hf_layout if shift_norms is None else bool(shift_norms)
            if do_shift and any(key.endswith(sfx) for sfx in _MTP_NORM_SUFFIXES):
                if value.ndim == 1 and mx.issubdtype(value.dtype, mx.floating):
                    value = value + 1.0
            out[key] = value

        expert_prefixes = [
            key[: -len(".experts.gate_up_proj")]
            for key in out
            if key.endswith(".experts.gate_up_proj")
        ]
        for prefix in expert_prefixes:
            gate_up_key = f"{prefix}.experts.gate_up_proj"
            gate_weight, up_weight = mx.split(out.pop(gate_up_key), 2, axis=-2)
            out[f"{prefix}.switch_mlp.gate_proj.weight"] = gate_weight
            out[f"{prefix}.switch_mlp.up_proj.weight"] = up_weight
            if f"{gate_up_key}_scales" in out:
                gate_scales, up_scales = mx.split(
                    out.pop(f"{gate_up_key}_scales"), 2, axis=-2
                )
                out[f"{prefix}.switch_mlp.gate_proj.scales"] = gate_scales
                out[f"{prefix}.switch_mlp.up_proj.scales"] = up_scales
            down_key = f"{prefix}.experts.down_proj"
            out[f"{prefix}.switch_mlp.down_proj.weight"] = out.pop(down_key)
            if f"{down_key}_scales" in out:
                out[f"{prefix}.switch_mlp.down_proj.scales"] = out.pop(
                    f"{down_key}_scales"
                )

        groups: dict[tuple[str, str, str], dict[int, str]] = {}
        for key in out:
            if match := _EXPERT_PATTERN.fullmatch(key):
                expert_prefix, expert, projection, suffix = match.groups()
                groups.setdefault((expert_prefix, projection, suffix), {})[
                    int(expert)
                ] = key
        for (expert_prefix, projection, suffix), expert_keys in groups.items():
            experts = sorted(expert_keys)
            if experts != list(range(len(experts))):
                raise ValueError(
                    f"Qwen3.5 MTP expert indexes are not contiguous for "
                    f"{expert_prefix}: {experts}."
                )
            base = expert_prefix[: -len(".experts")]
            out[f"{base}.switch_mlp.{projection}.{suffix}"] = mx.stack(
                [out.pop(expert_keys[expert]) for expert in experts]
            )
        return out


def has_bundled_qwen3_5_mtp(model_path: str | Path) -> bool:
    """Return True when ``model_path`` contains bundled Qwen 3.5 / 3.8 MTP weights."""
    path = Path(model_path)
    index_file = path / "model.safetensors.index.json"
    if index_file.exists():
        try:
            weight_map = json.loads(index_file.read_text(encoding="utf-8")).get(
                "weight_map", {}
            )
            if isinstance(weight_map, dict):
                return any(k.startswith(MTP_PREFIXES) for k in weight_map)
        except (OSError, ValueError):
            pass
    for shard in sorted(path.glob("*.safetensors")):
        try:
            with shard.open("rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(hlen))
            if isinstance(header, dict) and any(
                k.startswith(MTP_PREFIXES) for k in header
            ):
                return True
        except Exception:
            continue
    return False


def _remap_mtp_quantization(quantization: dict[str, Any]) -> dict[str, Any]:
    remapped: dict[str, Any] = {}
    for key, value in quantization.items():
        for prefix in MTP_PREFIXES:
            if key.startswith(prefix):
                remapped[key[len(prefix) :]] = value
                break
    return {**quantization, **remapped}


def load_bundled_qwen3_5_mtp(
    model_path: str | Path, *, lazy: bool = False
) -> Qwen3_5MTPDraftModel:
    """Load an in-memory ``Qwen3_5MTPDraftModel`` from a bundled Qwen3.5/3.8 checkpoint."""
    path = Path(model_path)
    raw_cfg = load_checkpoint_config(path)
    text_cfg = dict(raw_cfg.get("text_config") or raw_cfg)
    if "model_type" not in text_cfg and raw_cfg.get("model_type"):
        text_cfg["model_type"] = raw_cfg["model_type"]
    mtp_cfg_dict: dict[str, Any] = {
        "model_type": "qwen3_5_mtp",
        "text_config": text_cfg,
    }
    raw_quant = raw_cfg.get("quantization") or raw_cfg.get("quantization_config")
    all_weights, _ = load_checkpoint_weights(path)
    mtp_weights = {k: v for k, v in all_weights.items() if k.startswith(MTP_PREFIXES)}
    if not mtp_weights:
        raise ValueError(f"No bundled Qwen3.5 MTP weights found in {path}")
    if isinstance(raw_quant, dict) and any(k.endswith(".scales") for k in mtp_weights):
        mtp_cfg_dict["quantization"] = _remap_mtp_quantization(raw_quant)
    cfg = Qwen3_5MTPConfig.from_dict(mtp_cfg_dict)
    drafter = Qwen3_5MTPDraftModel(cfg)
    sanitized = drafter.sanitize(mtp_weights)
    install_model_weights(drafter, mtp_cfg_dict, sanitized, path, lazy=lazy, strict=True)
    if not lazy:
        drafter.bind_runtime_optimizations()
    return drafter
