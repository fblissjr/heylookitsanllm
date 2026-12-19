"""Native ``B=1`` Mistral 5 bundled & standalone MTP speculative drafter.

Zero ``mlx_vlm`` or ``providers/`` imports. Reuses ``AutoregressiveMTPDraftModel``
(with native non-greedy ``q`` capture), ``SparseMQAAttention``, and
``ShortcutLatentMoE``. When loading from a multi-shard consolidated snapshot
(e.g. Flash 422B), reads ONLY the shard(s) containing ``mtp_*`` tensors.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
from pathlib import Path
import struct
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from .._primitives.caches import KVCache
from .._primitives.loader import (
    install_model_weights,
    load_checkpoint_config,
    load_checkpoint_weights,
)
from .._primitives.mtp import AutoregressiveMTPDraftModel
from .._primitives.mxfp4 import (
    apply_fp8_weight_scales,
    pack_mxfp4_experts,
    partition_mxfp4_experts,
)
from .._primitives.protocol import BaseModelConfig, config_kwargs
from .._primitives.sparse_attention import SparseMQAAttention
from .._primitives.mxfp4 import ShortBlockExactLinear
from .config import Mistral5TextConfig, expert_partitions
from .language import Mistral5RMSNorm, ShortcutLatentMoE

_RAW_MTP_ROOT_MAP = {
    "mtp_norm_e": "pre_fc_norm_embedding",
    "mtp_norm_h": "pre_fc_norm_hidden",
    "mtp_linear": "fc",
    "mtp_norm": "norm",
}
_MTP_KEY_PREFIXES = ("mtp_", "mtp.")


def _is_mtp_key(key: str) -> bool:
    return key.startswith(_MTP_KEY_PREFIXES)


@dataclass
class Mistral5MTPConfig(BaseModelConfig):
    text_config: Mistral5TextConfig
    block_size: int = 4
    model_type: str = "mistral5_mtp"

    def __post_init__(self) -> None:
        if isinstance(self.text_config, Mapping):
            self.text_config = Mistral5TextConfig.from_dict(self.text_config)

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Mistral5MTPConfig":
        flat = dict(params)
        text = flat.get("text_config")
        if isinstance(text, Mapping):
            text_cfg = Mistral5TextConfig.from_dict(text)
        elif isinstance(text, Mistral5TextConfig):
            text_cfg = text
        else:
            text_cfg = Mistral5TextConfig.from_dict(flat)
        flat["text_config"] = text_cfg
        if "block_size" not in flat:
            mtp_meta = text_cfg.mtp or {}
            flat["block_size"] = int(mtp_meta.get("depth", 3)) + 1
        return cls(**config_kwargs(cls, flat))


class Mistral5MTPBlock(nn.Module):
    def __init__(self, config: Mistral5TextConfig) -> None:
        super().__init__()
        mtp = config.mtp or {}
        self.attention_norm = Mistral5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.ffn_norm = Mistral5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.shortcut = bool(mtp.get("shortcut_moe", False))
        dsa = mtp.get("dsa") or config.dsa
        self.attention = SparseMQAAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            dsa=dsa,
            linear_cls=ShortBlockExactLinear,
        )
        self.ffn = ShortcutLatentMoE(
            replace(config, dsa=dsa), use_shortcut=self.shortcut
        )

    def __call__(self, x: mx.array, cache: Any = None, **kwargs: Any) -> mx.array:
        del kwargs
        residual = x + self.attention(self.attention_norm(x), cache)
        normed = self.ffn_norm(residual)
        return residual + self.ffn(normed, x if self.shortcut else normed).astype(
            x.dtype
        )


def sanitize_mistral5_mtp_weights(
    weights: dict[str, mx.array], text_config: Mistral5TextConfig
) -> dict[str, mx.array]:
    """Sanitize raw bundled ``mtp_*`` weights or already-split ``mistral5_mtp`` weights."""
    moe = text_config.moe
    parts = expert_partitions(moe)
    num_experts = int(moe["num_experts"])

    has_raw_prefix = any(k.startswith("mtp_") for k in weights)
    if not has_raw_prefix:
        if any(k.startswith("mtp.") for k in weights):
            stripped = {
                k.removeprefix("mtp."): v
                for k, v in weights.items()
                if k.startswith("mtp.")
            }
            return partition_mxfp4_experts(stripped, num_experts, parts)
        return partition_mxfp4_experts(dict(weights), num_experts, parts)

    raw = {k: v for k, v in weights.items() if k.startswith("mtp_")}
    apply_fp8_weight_scales(raw)
    out: dict[str, mx.array] = {}
    n_layers = int((text_config.mtp or {}).get("n_layers", 1))
    for i in range(n_layers):
        pack_mxfp4_experts(
            raw,
            f"mtp_layers.{i}.",
            f"layers.{i}.ffn.",
            num_experts,
            out,
            fc2_parts=parts,
        )
    for k, v in raw.items():
        root, rest = k.split(".", 1)
        if root == "mtp_layers":
            layer, name = rest.split(".", 1)
            if not name.startswith(("attention_norm.", "attention.", "ffn_norm.")):
                name = "ffn." + name
            out[f"layers.{layer}.{name}"] = v
        elif root in _RAW_MTP_ROOT_MAP:
            out[f"{_RAW_MTP_ROOT_MAP[root]}.{rest}"] = v
        else:
            out[k] = v
    return partition_mxfp4_experts(out, num_experts, parts)


class Mistral5MTPDraftModel(AutoregressiveMTPDraftModel):
    is_native_drafter = True
    def __init__(self, config: Mistral5MTPConfig) -> None:
        super().__init__(config)
        text = config.text_config
        self.args = text
        d = int(text.hidden_size)
        n_layers = int((text.mtp or {}).get("n_layers", 1))
        self.fc = ShortBlockExactLinear(2 * d, d, bias=False)
        self.pre_fc_norm_embedding = Mistral5RMSNorm(d, eps=text.rms_norm_eps)
        self.pre_fc_norm_hidden = Mistral5RMSNorm(d, eps=text.rms_norm_eps)
        self.layers = [Mistral5MTPBlock(text) for _ in range(n_layers)]
        self.norm = Mistral5RMSNorm(d, eps=text.rms_norm_eps)

    @property
    def quant_predicate(self):
        return lambda path, _m: ".experts." not in path and not path.endswith(".gate")

    def validate_target_compatibility(self, target_model: Any) -> None:
        target = getattr(target_model, "language_model", target_model)
        args = getattr(target, "args", None) or getattr(target, "config", None)
        model_type = str(getattr(args, "model_type", "")).lower()
        if not model_type.startswith(("mistral5", "nemochonk", "mistral_large5")):
            raise ValueError(
                "Mistral 5 MTP requires a Mistral 5 target model, got "
                f"model_type={model_type!r}."
            )
        t_hidden = getattr(args, "hidden_size", None)
        if t_hidden is not None and int(t_hidden) != int(self.args.hidden_size):
            raise ValueError(
                f"Mistral 5 MTP hidden_size ({self.args.hidden_size}) "
                f"does not match target ({t_hidden})."
            )
        t_vocab = getattr(args, "vocab_size", None)
        if t_vocab is not None and int(t_vocab) != int(self.args.vocab_size):
            raise ValueError(
                f"Mistral 5 MTP vocab_size ({self.args.vocab_size}) "
                f"does not match target ({t_vocab})."
            )

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return sanitize_mistral5_mtp_weights(weights, self.config.text_config)

    def make_cache(self) -> list[Any]:
        return [KVCache() for _ in self.layers]

    def _forward_hidden(
        self,
        token_embed: mx.array,
        hidden: mx.array,
        tokens: mx.array,
        cache: Optional[list[Any]],
        **kwargs: Any,
    ) -> tuple[mx.array, mx.array]:
        del tokens, kwargs
        h = mx.concatenate(
            [self.pre_fc_norm_embedding(token_embed), self.pre_fc_norm_hidden(hidden)],
            axis=-1,
        )
        h = self.fc(h)
        for i, layer in enumerate(self.layers):
            h = layer(h, cache=cache[i] if cache is not None else None)
        h = self.norm(h)
        return h, h


def _find_mtp_index_shards(path: Path) -> Optional[list[Path]]:
    for index_name in (
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
    ):
        index_file = path / index_name
        if not index_file.is_file():
            continue
        try:
            weight_map = json.loads(index_file.read_text(encoding="utf-8")).get(
                "weight_map", {}
            )
        except (OSError, ValueError):
            continue
        if not isinstance(weight_map, dict):
            continue
        shards = sorted(
            {
                shard
                for key, shard in weight_map.items()
                if isinstance(key, str) and _is_mtp_key(key)
            }
        )
        return [path / shard for shard in shards if (path / shard).is_file()]
    return None


def has_bundled_mistral5_mtp(model_path: str | Path) -> bool:
    """Return True when ``model_path`` contains bundled Mistral 5 ``mtp_*`` or ``mtp.*`` tensors."""
    path = Path(model_path)
    if not path.is_dir():
        return False
    indexed = _find_mtp_index_shards(path)
    if indexed is not None:
        return bool(indexed)
    for shard in sorted(path.glob("*.safetensors")):
        try:
            with shard.open("rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(hlen))
            if isinstance(header, dict) and any(_is_mtp_key(k) for k in header):
                return True
        except Exception:
            continue
    return False


def _load_only_mtp_weights(path: Path) -> dict[str, mx.array]:
    indexed_shards = _find_mtp_index_shards(path)
    if indexed_shards is not None:
        selected: dict[str, mx.array] = {}
        for shard in indexed_shards:
            shard_weights = mx.load(str(shard))
            for key, value in shard_weights.items():
                if _is_mtp_key(key):
                    selected[key] = value
            del shard_weights
        return selected

    all_weights, _ = load_checkpoint_weights(path)
    return {k: v for k, v in all_weights.items() if _is_mtp_key(k)}


def load_bundled_mistral5_mtp(
    model_path: str | Path, *, lazy: bool = False
) -> Mistral5MTPDraftModel:
    """Load an in-memory ``Mistral5MTPDraftModel`` from a bundled Mistral 5 checkpoint."""
    path = Path(model_path)
    raw_cfg = load_checkpoint_config(path)
    text_cfg = Mistral5TextConfig.from_dict(raw_cfg)
    if not text_cfg.mtp:
        raise ValueError(f"Checkpoint {path} has no 'mtp' metadata block.")
    mtp_weights = _load_only_mtp_weights(path)
    if not mtp_weights:
        raise ValueError(
            f"No bundled Mistral 5 MTP weights ('mtp_*' or 'mtp.*') found in {path}"
        )
    cfg = Mistral5MTPConfig(
        text_config=text_cfg,
        block_size=int(text_cfg.mtp.get("depth", 3)) + 1,
        model_type="mistral5_mtp",
    )
    drafter = Mistral5MTPDraftModel(cfg)
    sanitized = drafter.sanitize(mtp_weights)
    mtp_cfg_dict: dict[str, Any] = {}
    raw_quant = raw_cfg.get("quantization") or raw_cfg.get("quantization_config")
    if isinstance(raw_quant, dict) and any(k.endswith(".scales") for k in sanitized):
        remapped_quant: dict[str, Any] = {}
        for key, value in raw_quant.items():
            for prefix in ("language_model.mtp.", "model.mtp.", "mtp.", "mtp_"):
                if key.startswith(prefix):
                    remapped_quant[key[len(prefix) :]] = value
                    break
        mtp_cfg_dict["quantization"] = {**raw_quant, **remapped_quant}
    install_model_weights(drafter, mtp_cfg_dict, sanitized, path, lazy=lazy, strict=True)
    mtp_weights.clear()
    sanitized.clear()
    del mtp_weights, sanitized
    if not lazy:
        mx.clear_cache()
    return drafter


__all__ = [
    "Mistral5MTPBlock",
    "Mistral5MTPConfig",
    "Mistral5MTPDraftModel",
    "has_bundled_mistral5_mtp",
    "load_bundled_mistral5_mtp",
    "sanitize_mistral5_mtp_weights",
]
