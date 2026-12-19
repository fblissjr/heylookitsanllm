"""Native ``B=1`` Qwen4 MTP drafter (standalone and bundled in-memory split).

Scoping ``_heylook_index_share_active`` around ``draft_block`` lets chained MTP
steps reuse QSA block selection within one round past the sparse threshold when
``complete_count`` is unchanged (off-switch: ``HEYLOOK_QWEN4_MTP_INDEX_SHARE=0``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.caches import make_qsa_kv_cache
from .._primitives.fp8 import convert_qwen4_fp8_weights
from .._primitives.kernels.hc_verify import (
    build_fused_hc_down_inject,
    qwen4_hc_exact_rows,
    qwen4_hc_fused_exact_rows,
)
from .._primitives.kernels.moe_kernels import bind_native_qwen4_moe_fused
from .._primitives.loader import (
    install_model_weights,
    load_checkpoint_config,
    load_checkpoint_weights,
)
from .._primitives.moe import move_expert_projection, split_expert_projection
from .._primitives.mtp import AutoregressiveMTPDraftModel
from .._primitives.protocol import BaseModelConfig, config_kwargs
from .config import Qwen4TextConfig
from .language import (
    _FORWARD,
    Qwen4BatchInvariantForward,
    Qwen4DecoderLayer,
    Qwen4GatedResidual,
    Qwen4RMSNorm,
    _qwen4_hyper_pointwise,
    create_qwen4_attention_mask,
)

MTP_PREFIXES = (
    "language_model.model.mtp.",
    "model.language_model.mtp.",
    "language_model.mtp.",
    "model.mtp.",
    "mtp.",
)
MTP_EXPERT_PROJECTIONS = {
    "layers.0.mlp.experts.gate_up_proj": (
        "layers.0.mlp.switch_mlp.gate_proj",
        "layers.0.mlp.switch_mlp.up_proj",
    ),
    "layers.0.mlp.experts.down_proj": ("layers.0.mlp.switch_mlp.down_proj",),
}


@dataclass
class Qwen4ExpMTPConfig(BaseModelConfig):
    model_type: str = "qwen4_exp_mtp"
    text_config: Optional[Qwen4TextConfig] = None
    block_size: int = 2
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.text_config, Mapping):
            self.text_config = Qwen4TextConfig.from_dict(self.text_config)
        if self.text_config is not None:
            self.tie_word_embeddings = bool(self.text_config.tie_word_embeddings)

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Qwen4ExpMTPConfig":
        flat = dict(params)
        text_config = flat.get("text_config") or {}
        mtp_depth = int(text_config.get("mtp_num_hidden_layers", 1) or 1)
        flat.setdefault("block_size", mtp_depth + 1)
        return cls(**config_kwargs(cls, flat))

    from_hf_dict = from_dict


class Qwen4ExpMTPDraftModel(AutoregressiveMTPDraftModel):
    is_native_drafter = True
    default_runtime_block_size = 4
    prefer_requested_block_size = False

    def __init__(self, config: Qwen4ExpMTPConfig) -> None:
        super().__init__(config)
        text_config = config.text_config
        if text_config is None:
            raise ValueError("Qwen4ExpMTPConfig.text_config must be set")
        self.args = text_config
        hidden_size = text_config.hidden_size
        hc_hidden_size = text_config.hc_count * hidden_size
        self.pre_fc_norm_embedding = Qwen4RMSNorm(
            hidden_size, eps=text_config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = Qwen4RMSNorm(
            hc_hidden_size, eps=text_config.rms_norm_eps
        )
        self.fc_embedding = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc_hidden = nn.Linear(hidden_size, hidden_size, bias=False)

        layer_overrides: dict[str, Any] = {
            "num_hidden_layers": 1,
            "layer_types": ["qwen_sparse_attention"],
            "full_attention_interval": 1,
            "ple_layer_ids": [],
        }
        if getattr(text_config, "mtp_num_experts", None) is not None:
            layer_overrides["num_experts"] = int(text_config.mtp_num_experts)
        if getattr(text_config, "mtp_num_experts_per_tok", None) is not None:
            layer_overrides["num_experts_per_tok"] = int(
                text_config.mtp_num_experts_per_tok
            )
        layer_config = replace(text_config, **layer_overrides)
        self.layers = [Qwen4DecoderLayer(layer_config, layer_idx=0)]
        self.hyper_connection_mixer = Qwen4GatedResidual(layer_config, use_combine=False)

    @property
    def quant_predicate(self):
        return lambda path, _m: not path.endswith("mlp.gate")

    def validate_target_compatibility(self, target_model: Any) -> None:
        target = getattr(target_model, "language_model", target_model)
        args = getattr(target, "args", None)
        model_type = str(getattr(args, "model_type", ""))
        if not model_type.startswith(("qwen4_exp", "qwen4_moe", "qwen4")):
            raise ValueError(
                "Qwen4-Exp MTP requires a Qwen4 target model, got "
                f"model_type={model_type!r}."
            )
        if getattr(args, "hc_count", None) != self.args.hc_count:
            raise ValueError("Qwen4 target and MTP hc_count do not match.")

    def make_cache(self) -> list[Any]:
        return [make_qsa_kv_cache() for _ in self.layers]

    def _target_hidden(self, hidden: mx.array) -> mx.array:
        expected = self.args.hc_count * self.args.hidden_size
        if hidden.ndim == 4:
            hidden = hidden.reshape(*hidden.shape[:-2], expected)
        if hidden.ndim != 3 or hidden.shape[-1] != expected:
            raise ValueError(
                "Qwen4-Exp MTP expects target hidden shape "
                "[batch, tokens, hc_count * hidden_size]."
            )
        return hidden

    def fuse_inputs(self, token_embed: mx.array, hidden: mx.array) -> mx.array:
        hidden = self._target_hidden(hidden)
        projected_embedding = self.fc_embedding(self.pre_fc_norm_embedding(token_embed))
        hidden_streams = self.pre_fc_norm_hidden(hidden).reshape(
            *hidden.shape[:-1], self.args.hc_count, self.args.hidden_size
        )
        projected_hidden = self.fc_hidden(hidden_streams)
        return (projected_embedding[..., None, :] + projected_hidden).reshape(hidden.shape)

    def _forward_hidden(
        self,
        token_embed: mx.array,
        hidden: mx.array,
        tokens: mx.array,
        cache: Optional[list[Any]],
        **kwargs: Any,
    ) -> tuple[mx.array, mx.array]:
        del kwargs
        hidden = self.fuse_inputs(token_embed, hidden)
        if cache is None:
            cache = [None] * len(self.layers)
        position_ids = self._position_ids(length=tokens.shape[1])
        mask = create_qwen4_attention_mask(hidden, cache[0])
        for layer, layer_cache in zip(self.layers, cache):
            hidden = layer(
                hidden,
                tokens,
                mask=mask,
                cache=layer_cache,
                position_ids=position_ids,
            )
        return self.hyper_connection_mixer(hidden), hidden

    def draft_block(
        self,
        last_bonus: Any,
        hidden: mx.array,
        cache: Any,
        block_size: int,
        sampler: Any,
        token_dtype: mx.Dtype = mx.int32,
        greedy: bool = False,
    ) -> mx.array:
        indexers = [
            layer.self_attn.indexer
            for layer in self.layers
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "indexer")
        ]
        for idx in indexers:
            idx._heylook_index_share_active = True
            idx._heylook_index_share_state = None
        try:
            return super().draft_block(
                last_bonus,
                hidden,
                cache,
                block_size,
                sampler,
                token_dtype=token_dtype,
                greedy=greedy,
            )
        finally:
            for idx in indexers:
                idx._heylook_index_share_active = False
                idx._heylook_index_share_state = None

    def bind_runtime_optimizations(self) -> bool:
        """Prebuild fused MoE plans and load-time-verified fused HC down+inject on the MTP layer."""
        bound = bool(not self.args.is_dense and bind_native_qwen4_moe_fused(self))
        hc_modules = [
            mod
            for layer in self.layers
            for mod in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
        ]
        hc_modules.append(self.hyper_connection_mixer)
        rows, dtype = qwen4_hc_exact_rows(
            _FORWARD, Qwen4BatchInvariantForward._hyper_connection_exact, hc_modules
        )
        for mod in hc_modules:
            mod._heylook_hc_plain_rows = rows
            mod._heylook_hc_plain_dtype = dtype
        pairs = [
            (m, f)
            for m in hc_modules
            if (f := build_fused_hc_down_inject(m)) is not None
        ]
        if pairs:
            frows, fdtype = qwen4_hc_fused_exact_rows(
                _FORWARD,
                Qwen4BatchInvariantForward._hyper_connection_exact,
                pairs,
                hyper_pointwise_fn=_qwen4_hyper_pointwise,
            )
            for mod, fused in pairs:
                mod._heylook_hc_fused = fused if frows >= 1 else None
                mod._heylook_hc_fused_rows = frows
                mod._heylook_hc_fused_dtype = fdtype
            if frows >= 1:
                bound = True
        return bound

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        stripped: dict[str, mx.array] = {}
        for key, value in weights.items():
            for prefix in MTP_PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            stripped[key] = value
        for source, targets in MTP_EXPERT_PROJECTIONS.items():
            if len(targets) == 1:
                move_expert_projection(stripped, source, targets[0])
            else:
                split_expert_projection(stripped, source, targets)
        return stripped


def _remap_mtp_quantization(quantization: dict[str, Any]) -> dict[str, Any]:
    remapped: dict[str, Any] = {}
    for key, value in quantization.items():
        for prefix in MTP_PREFIXES:
            if key.startswith(prefix):
                remapped[key[len(prefix) :]] = value
                break
    for source, targets in MTP_EXPERT_PROJECTIONS.items():
        if source in remapped:
            for target in targets:
                remapped.setdefault(target, remapped[source])
    return {**quantization, **remapped}


def has_bundled_qwen4_mtp(model_path: str | Path) -> bool:
    """Return True when ``model_path`` contains bundled Qwen4 MTP weights."""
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
    import struct

    for shard in sorted(path.glob("*.safetensors")):
        try:
            with shard.open("rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(hlen))
            if any(k.startswith(MTP_PREFIXES) for k in header):
                return True
        except Exception:
            continue
    return False


def load_bundled_qwen4_mtp(
    model_path: str | Path, *, lazy: bool = False
) -> Qwen4ExpMTPDraftModel:
    """Load an in-memory ``Qwen4ExpMTPDraftModel`` from a bundled Qwen4 checkpoint."""
    path = Path(model_path)
    raw_cfg = load_checkpoint_config(path)
    text_cfg = dict(raw_cfg.get("text_config") or raw_cfg)
    if "model_type" not in text_cfg and raw_cfg.get("model_type"):
        text_cfg["model_type"] = raw_cfg["model_type"]
    if "eos_token_id" not in text_cfg and raw_cfg.get("eos_token_id") is not None:
        text_cfg["eos_token_id"] = raw_cfg["eos_token_id"]
    if "mtp_num_experts" not in text_cfg and raw_cfg.get("mtp_num_experts") is not None:
        text_cfg["mtp_num_experts"] = raw_cfg["mtp_num_experts"]
    if (
        "mtp_num_experts_per_tok" not in text_cfg
        and raw_cfg.get("mtp_num_experts_per_tok") is not None
    ):
        text_cfg["mtp_num_experts_per_tok"] = raw_cfg["mtp_num_experts_per_tok"]
    mtp_cfg_dict: dict[str, Any] = {
        "model_type": "qwen4_exp_mtp",
        "text_config": text_cfg,
    }
    raw_quant = raw_cfg.get("quantization") or raw_cfg.get("quantization_config")
    all_weights, _ = load_checkpoint_weights(path)
    mtp_weights = {k: v for k, v in all_weights.items() if k.startswith(MTP_PREFIXES)}
    if not mtp_weights:
        raise ValueError(f"No bundled Qwen4 MTP weights found in {path}")
    mtp_weights = convert_qwen4_fp8_weights(mtp_weights)
    if isinstance(raw_quant, dict) and any(k.endswith(".scales") for k in mtp_weights):
        mtp_cfg_dict["quantization"] = _remap_mtp_quantization(raw_quant)
    cfg = Qwen4ExpMTPConfig.from_dict(mtp_cfg_dict)
    drafter = Qwen4ExpMTPDraftModel(cfg)
    sanitized = drafter.sanitize(mtp_weights)
    install_model_weights(drafter, mtp_cfg_dict, sanitized, path, lazy=lazy, strict=True)
    if not lazy:
        drafter.bind_runtime_optimizations()
    return drafter
