"""Pure-MLX Gemma 4 stateless MTP (Assistant) drafter.

Zero ``mlx_vlm`` or ``providers/`` imports. Incorporates:
- Hoisted drafter masks computed once outside the K-step autoregressive loop.
- Scalar position handling with zero per-step ``.item()`` syncs.
- Skips the unused ``post_projection`` on the final draft step.
- Load-time MLP ``gate_proj + up_proj`` weight fusion on drafter layers.
- Native non-greedy ``q``-probability capture via ``_primitives.mtp``.
- Centroid-routed ``MaskedEmbedder`` for E2B / E4B ordered-embedding drafters.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from .._primitives.mtp import _run_with_q_capture, _stack_captured_q
from .._primitives.protocol import BaseModelConfig, config_kwargs
from .._primitives.speculative_ops import slice_sliding_shared_kv
from ..registry import GEMMA4_BLOCK_TOTAL_BY_TARGET_WIDTH
from .config import Gemma4TextConfig
from .language import Gemma4DecoderLayer


@dataclass
class Gemma4AssistantConfig(BaseModelConfig):
    """Drafter config for Gemma 4 Multi-Token Prediction (Assistant) checkpoints."""

    model_type: str = "gemma4_assistant"
    backbone_hidden_size: int = 1536
    use_ordered_embeddings: bool = False
    num_centroids: int = 2048
    centroid_intermediate_top_k: int = 32
    tie_word_embeddings: bool = True
    block_size: int = 4
    target_layer_ids: list[int] = field(default_factory=list)
    text_config: Optional[Gemma4TextConfig] = None
    target_layer_types: list[str] = field(default_factory=list)
    quantization: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        if isinstance(self.text_config, Mapping):
            self.text_config = Gemma4TextConfig.from_dict(self.text_config)
        if self.text_config is not None:
            if not self.text_config.num_kv_shared_layers:
                self.text_config.num_kv_shared_layers = (
                    self.text_config.num_hidden_layers
                )

    @classmethod
    def from_dict(cls, params: Mapping[str, Any]) -> "Gemma4AssistantConfig":
        flat = dict(params)
        if "block_size" not in flat:
            gen_cfg = flat.get("generation_config")
            num_asst = (
                gen_cfg.get("num_assistant_tokens")
                if isinstance(gen_cfg, Mapping)
                else None
            )
            if isinstance(num_asst, int) and not isinstance(num_asst, bool) and num_asst >= 1:
                flat["block_size"] = min(7, max(4, int(num_asst) + 1))
        return cls(**config_kwargs(cls, flat))

    from_hf_dict = from_dict


class MaskedEmbedder(nn.Module):
    """Centroid-routed sparse LM head for Gemma 4 E2B / E4B assistant drafters."""

    def __init__(self, config: Gemma4AssistantConfig) -> None:
        super().__init__()
        text_cfg = config.text_config
        assert text_cfg is not None
        self.hidden_size = text_cfg.hidden_size
        self.vocab_size = text_cfg.vocab_size
        self.num_centroids = config.num_centroids
        self.top_k = config.centroid_intermediate_top_k
        self.vocab_size_per_centroid = self.vocab_size // self.num_centroids

        self.centroids = nn.Linear(self.hidden_size, self.num_centroids, bias=False)
        self.token_ordering = mx.zeros((self.vocab_size,), dtype=mx.int32)
        self._freeze_static_buffers()

    def _freeze_static_buffers(self) -> None:
        self.freeze(keys="token_ordering", recurse=False, strict=True)

    def unfreeze(self, *, recurse: bool = True, keys=None, strict: bool = False):
        super().unfreeze(recurse=recurse, keys=keys, strict=strict)
        self._freeze_static_buffers()
        return self

    def _selected_logits(
        self, hidden_states: mx.array, lm_head_weight: mx.array
    ) -> tuple[mx.array, mx.array]:
        b, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        centroid_logits = self.centroids(hidden_states)
        topk_idx = mx.argpartition(centroid_logits, kth=-self.top_k, axis=-1)[
            ..., -self.top_k :
        ]
        ordering = self.token_ordering.reshape(
            self.num_centroids, self.vocab_size_per_centroid
        )
        selected_canonical = ordering[topk_idx]
        flat_idx = selected_canonical.reshape(-1)
        selected_emb = lm_head_weight[flat_idx].reshape(
            b, seq_len, self.top_k * self.vocab_size_per_centroid, self.hidden_size
        )
        selected_logits = mx.matmul(
            hidden_states[..., None, :], selected_emb.swapaxes(-1, -2)
        ).squeeze(-2)
        return selected_canonical, selected_logits

    def __call__(self, hidden_states: mx.array, lm_head_weight: mx.array) -> mx.array:
        b, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        selected_canonical, selected_logits = self._selected_logits(
            hidden_states, lm_head_weight
        )
        mask_value = float(selected_logits.min().item()) - 1.0
        scatter_idx = selected_canonical.reshape(b, seq_len, -1)
        out = mx.full(
            (b, seq_len, self.vocab_size), vals=mask_value, dtype=hidden_states.dtype
        )
        return mx.put_along_axis(out, scatter_idx, selected_logits, axis=-1)

    def argmax(self, hidden_states: mx.array, lm_head_weight: mx.array) -> mx.array:
        selected_canonical, selected_logits = self._selected_logits(
            hidden_states, lm_head_weight
        )
        best = mx.argmax(selected_logits, axis=-1)[..., None]
        selected_canonical = selected_canonical.reshape(*hidden_states.shape[:2], -1)
        return mx.take_along_axis(selected_canonical, best, axis=-1).squeeze(-1)


def _single_value_or_none(value: Any) -> Optional[int]:
    if isinstance(value, mx.array) and value.size == 1:
        return int(value.item())
    return None


def bidirectional_full_mask(
    query_len: int,
    kv_len: int,
    kv_valid_len: Optional[Union[int, mx.array]] = None,
    key_offset: Union[int, mx.array] = 0,
    dtype: mx.Dtype = mx.float32,
) -> Optional[mx.array]:
    del query_len
    if kv_valid_len is None or isinstance(kv_valid_len, int):
        if kv_valid_len is None:
            return None
        if isinstance(key_offset, int) and key_offset + kv_len <= kv_valid_len:
            return None
        k_idx = mx.arange(key_offset, key_offset + kv_len)
        inside = k_idx < kv_valid_len
        bias = mx.where(
            inside, mx.array(0.0, dtype=dtype), mx.array(-mx.inf, dtype=dtype)
        )
        return bias[None, None, None, :]
    if isinstance(key_offset, mx.array):
        k_idx = key_offset[:, None] + mx.arange(kv_len)[None, :]
    else:
        k_idx = mx.arange(key_offset, key_offset + kv_len)[None, :]
    inside = k_idx < kv_valid_len[:, None]
    bias = mx.where(inside, mx.array(0.0, dtype=dtype), mx.array(-mx.inf, dtype=dtype))
    return bias[:, None, None, :]


def bidirectional_swa_mask(
    query_len: int,
    query_offset: Union[int, mx.array],
    kv_len: int,
    window: int,
    kv_valid_len: Optional[Union[int, mx.array]] = None,
    key_offset: Union[int, mx.array] = 0,
    dtype: mx.Dtype = mx.float32,
) -> Optional[mx.array]:
    if (
        isinstance(query_offset, int)
        and (kv_valid_len is None or isinstance(kv_valid_len, int))
        and isinstance(key_offset, int)
        and kv_len <= window
        and (kv_valid_len is None or key_offset + kv_len <= kv_valid_len)
        and (query_offset + query_len - 1) - key_offset < window
        and (key_offset + kv_len - 1) - query_offset < window
    ):
        return None

    if isinstance(query_offset, int):
        key_offset_scalar = _single_value_or_none(key_offset)
        if key_offset_scalar is not None:
            key_offset = key_offset_scalar
        valid_len_scalar = _single_value_or_none(kv_valid_len)
        if valid_len_scalar is not None:
            kv_valid_len = valid_len_scalar
        q_idx = mx.arange(query_offset, query_offset + query_len)[:, None]
        k_idx = mx.arange(key_offset, key_offset + kv_len)[None, :]
        dist = q_idx - k_idx
        inside = (dist > -window) & (dist < window)
        if kv_valid_len is not None:
            inside = inside & (k_idx < int(kv_valid_len))
        bias = mx.where(
            inside, mx.array(0.0, dtype=dtype), mx.array(-mx.inf, dtype=dtype)
        )
        return bias[None, None, :, :]

    q_idx = query_offset[:, None] + mx.arange(query_len)[None, :]
    if isinstance(key_offset, mx.array):
        k_idx = key_offset[:, None, None] + mx.arange(kv_len)[None, None, :]
    else:
        k_idx = mx.arange(key_offset, key_offset + kv_len)[None, None, :]
    dist = q_idx[:, :, None] - k_idx
    inside = (dist > -window) & (dist < window)
    if kv_valid_len is not None:
        valid = (
            kv_valid_len
            if isinstance(kv_valid_len, mx.array)
            else mx.array(kv_valid_len)
        )
        inside = inside & (k_idx < valid[:, None, None])
    bias = mx.where(inside, mx.array(0.0, dtype=dtype), mx.array(-mx.inf, dtype=dtype))
    return bias[:, None, :, :]


def make_drafter_masks(
    shared_kv_states: dict[str, tuple[mx.array, mx.array]],
    query_len: int,
    query_offset: Union[int, mx.array],
    sliding_window: int,
    dtype: mx.Dtype = mx.float32,
    kv_valid_len: Optional[Union[int, mx.array]] = None,
) -> dict[str, Optional[mx.array]]:
    if kv_valid_len is None:
        kv_valid_len = query_offset
    masks: dict[str, Optional[mx.array]] = {}
    for layer_type, (keys, _values) in shared_kv_states.items():
        kv_len = int(keys.shape[-2])
        if layer_type == "sliding_attention":
            # Align keys onto absolute positions [key_offset, key_offset + kv_len)
            # so query_offset = kv_valid_len - 1 keeps all window valid keys.
            key_offset = (
                max(kv_valid_len - kv_len, 0)
                if isinstance(kv_valid_len, int)
                else mx.maximum(kv_valid_len - kv_len, 0)
            )
            masks[layer_type] = bidirectional_swa_mask(
                query_len,
                query_offset,
                kv_len,
                sliding_window,
                kv_valid_len,
                key_offset,
                dtype,
            )
        else:
            key_offset = (
                max(kv_valid_len - kv_len, 0)
                if isinstance(kv_valid_len, int)
                else mx.maximum(kv_valid_len - kv_len, 0)
            )
            masks[layer_type] = bidirectional_full_mask(
                query_len, kv_len, kv_valid_len, key_offset, dtype
            )
    return masks


class _DraftInner(nn.Module):
    def __init__(self, text_config: Gemma4TextConfig) -> None:
        super().__init__()
        self.config = text_config
        self.embed_tokens = nn.Embedding(
            text_config.vocab_size, text_config.hidden_size
        )
        self.layers = [
            Gemma4DecoderLayer(text_config, layer_idx=i, kv_shared_only=True)
            for i in range(text_config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(text_config.hidden_size, eps=text_config.rms_norm_eps)


class Gemma4AssistantDraftModel(nn.Module):
    """Native stateless ``B=1`` Gemma 4 Assistant MTP drafter."""

    is_native_drafter = True
    supports_greedy_draft_argmax = True
    prefer_requested_block_size = True
    _heylook_native_model = True
    _heylook_native_drafter = True
    _heylook_gemma4_drafter = True

    def __init__(self, config: Gemma4AssistantConfig) -> None:
        super().__init__()
        self.config = config
        text_cfg = config.text_config
        if text_cfg is None:
            raise ValueError("Gemma4AssistantConfig.text_config must be set")

        self.default_runtime_block_size = GEMMA4_BLOCK_TOTAL_BY_TARGET_WIDTH.get(
            config.backbone_hidden_size, min(5, max(2, int(config.block_size)))
        )
        self.model = _DraftInner(text_cfg)
        self.pre_projection = nn.Linear(
            2 * config.backbone_hidden_size, text_cfg.hidden_size, bias=False
        )
        self.post_projection = nn.Linear(
            text_cfg.hidden_size, config.backbone_hidden_size, bias=False
        )
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(
                text_cfg.hidden_size, text_cfg.vocab_size, bias=False
            )

        self._lm_head_fn: Any = None
        self._input_embed: Any = None
        self._input_embed_scale: float = 1.0
        self._shared_kv: Optional[dict[str, tuple[mx.array, mx.array]]] = None
        self._kv_offset: int = 0
        self._kv_valid_len: Any = 0
        self._position: Any = 0
        self.accept_lens: list[int] = []
        self.draft_lens: list[int] = []
        self.masked_embedding: Optional[MaskedEmbedder] = (
            MaskedEmbedder(config) if config.use_ordered_embeddings else None
        )

    def bind_runtime_optimizations(self) -> bool:
        """Fuse ``gate_proj + up_proj`` on every drafter layer."""
        bound = False
        for layer in self.model.layers:
            if layer.mlp.try_fuse_gate_up():
                bound = True
        return bound

    def validate_target_compatibility(self, target_model: Any) -> None:
        lm = getattr(target_model, "language_model", target_model)
        tcfg = getattr(lm, "config", None) or getattr(lm, "args", None)
        t_hidden = getattr(tcfg, "hidden_size", None)
        if (
            t_hidden is not None
            and int(t_hidden) != int(self.config.backbone_hidden_size)
        ):
            raise ValueError(
                f"Gemma 4 assistant backbone_hidden_size ({self.config.backbone_hidden_size}) "
                f"does not match target hidden_size ({t_hidden})."
            )

    def bind(self, target_model: Any) -> "Gemma4AssistantDraftModel":
        if self.masked_embedding is not None:
            embed_w = self.model.embed_tokens.weight
            masked = self.masked_embedding
            self._lm_head_fn = lambda h: masked(h, embed_w)
        elif self.config.tie_word_embeddings:
            self._lm_head_fn = self.model.embed_tokens.as_linear
        else:
            self._lm_head_fn = self.lm_head

        inner = None
        if hasattr(target_model, "embed_tokens"):
            inner = target_model
        elif hasattr(target_model, "model") and hasattr(
            target_model.model, "embed_tokens"
        ):
            inner = target_model.model
        elif (
            hasattr(target_model, "language_model")
            and hasattr(target_model.language_model, "model")
            and hasattr(target_model.language_model.model, "embed_tokens")
        ):
            inner = target_model.language_model.model
        if inner is not None:
            self._input_embed = inner.embed_tokens
            self._input_embed_scale = float(getattr(inner, "embed_scale", 1.0))

        tcfg = getattr(getattr(target_model, "language_model", target_model), "config", None)
        if tcfg is not None and getattr(tcfg, "layer_types", None):
            self.config.target_layer_types = list(tcfg.layer_types)
        return self

    def make_cache(self) -> list[Any]:
        return []

    def reset(self, target_model: Any) -> list[Any]:
        self.bind(target_model)
        self.accept_lens = []
        self.draft_lens = []
        self._shared_kv = None
        self._kv_offset = 0
        self._kv_valid_len = 0
        return self.make_cache()

    def set_shared_kv(
        self,
        shared_kv_states: dict[str, tuple[mx.array, mx.array]],
        kv_offset: Any,
        position: Any = None,
        kv_valid_len: Any = None,
        left_padding: Any = None,
    ) -> None:
        del left_padding
        if isinstance(kv_offset, int):
            self._kv_offset = kv_offset
        elif isinstance(kv_offset, mx.array):
            self._kv_offset = int(kv_offset.max().item())
        else:
            self._kv_offset = int(mx.array(kv_offset).max().item())
        self._kv_valid_len = kv_offset if kv_valid_len is None else kv_valid_len
        if position is None:
            position = kv_offset
        self._shared_kv = shared_kv_states
        if isinstance(position, (int, mx.array)):
            self._position = position
        else:
            self._position = mx.array(position)

    def release_shared_kv(self) -> None:
        self._shared_kv = None

    def prepare_shared_kv(
        self, shared: dict[str, Any], *, position: int
    ) -> dict[str, Any]:
        if not shared or "sliding_attention" not in shared:
            return shared
        text_cfg = getattr(self.config, "text_config", None)
        window = getattr(text_cfg, "sliding_window", None)
        if not window:
            return shared
        return slice_sliding_shared_kv(
            shared, position=position, window=int(window)
        )

    def _forward_hidden(
        self,
        inputs_embeds: mx.array,
        shared_kv_states: dict[str, tuple[mx.array, mx.array]],
        position_ids: mx.array,
        *,
        masks: Optional[dict[str, Optional[mx.array]]] = None,
        offset: Any = None,
        compute_post_projection: bool = True,
    ) -> tuple[Optional[mx.array], mx.array]:
        text_cfg = self.config.text_config
        assert text_cfg is not None
        h = self.pre_projection(inputs_embeds)
        if masks is None or offset is None:
            query_offset = (
                int(position_ids[0, 0].item())
                if int(position_ids.shape[0]) == 1
                else position_ids[:, 0]
            )
            if masks is None:
                masks = make_drafter_masks(
                    shared_kv_states,
                    query_len=int(h.shape[1]),
                    query_offset=query_offset,
                    sliding_window=int(text_cfg.sliding_window),
                    dtype=h.dtype,
                    kv_valid_len=self._kv_valid_len,
                )
            if offset is None:
                offset = (
                    query_offset
                    if isinstance(query_offset, int)
                    else position_ids[:, 0]
                )

        for layer in self.model.layers:
            h, _, _ = layer(
                h,
                mask=masks[layer.layer_type],
                cache=None,
                per_layer_input=None,
                shared_kv=shared_kv_states[layer.layer_type],
                offset=offset,
            )

        h = self.model.norm(h)
        last_hidden = self.post_projection(h) if compute_post_projection else None
        return last_hidden, h

    def __call__(
        self,
        inputs_embeds: mx.array,
        shared_kv_states: dict[str, tuple[mx.array, mx.array]],
        position_ids: mx.array,
        cache: Any = None,
    ) -> tuple[mx.array, mx.array]:
        del cache
        last_hidden, h = self._forward_hidden(
            inputs_embeds, shared_kv_states, position_ids
        )
        assert last_hidden is not None
        logits = (
            self._lm_head_fn(h)
            if self._lm_head_fn is not None
            else self.model.embed_tokens.as_linear(h)
        )
        return last_hidden, logits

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
        del cache
        if hasattr(sampler, "_heylook_pending_draft"):
            sampler._heylook_pending_draft = None
        if self._shared_kv is None:
            raise RuntimeError(
                "Gemma 4 assistant drafter requires shared K/V via set_shared_kv() before draft_block()."
            )
        if self._input_embed is None:
            raise RuntimeError(
                "bind(target_model) must be called before draft_block()."
            )
        n_steps = int(block_size) - 1
        if n_steps <= 0:
            batch = 1 if isinstance(last_bonus, int) else int(last_bonus.shape[0])
            return mx.zeros((batch, 0), dtype=token_dtype)

        eff_greedy = bool(greedy or getattr(sampler, "_heylook_greedy", False))
        shared_kv = self._shared_kv
        pos = self._position
        if isinstance(pos, int):
            pos_offset: Any = pos
        elif isinstance(pos, mx.array) and pos.size == 1:
            pos_offset = int(pos.item())
        else:
            pos_offset = pos

        tok = (
            mx.array([[last_bonus]], dtype=token_dtype)
            if isinstance(last_bonus, int)
            else last_bonus[:, None].astype(token_dtype)
        )
        h_prev = hidden
        tokens: list[mx.array] = []
        q_rows: list[Any] = []
        masks: Optional[dict[str, Optional[mx.array]]] = None
        text_cfg = self.config.text_config
        assert text_cfg is not None
        sliding_window = int(text_cfg.sliding_window)
        kv_valid_len = self._kv_valid_len

        for step in range(n_steps):
            tok_embed = self._input_embed(tok) * self._input_embed_scale
            inputs_embeds = mx.concatenate([tok_embed, h_prev], axis=-1)
            h = self.pre_projection(inputs_embeds)
            if masks is None:
                masks = make_drafter_masks(
                    shared_kv,
                    query_len=int(h.shape[1]),
                    query_offset=pos_offset,
                    sliding_window=sliding_window,
                    dtype=h.dtype,
                    kv_valid_len=kv_valid_len,
                )
            for layer in self.model.layers:
                h, _, _ = layer(
                    h,
                    mask=masks[layer.layer_type],
                    cache=None,
                    per_layer_input=None,
                    shared_kv=shared_kv[layer.layer_type],
                    offset=pos_offset,
                )
            h = self.model.norm(h)
            if step < n_steps - 1:
                h_prev = self.post_projection(h)

            if eff_greedy and self.masked_embedding is not None:
                tok = self.masked_embedding.argmax(h, self.model.embed_tokens.weight)
            else:
                logits = (
                    self._lm_head_fn(h)
                    if self._lm_head_fn is not None
                    else self.model.embed_tokens.as_linear(h)
                )
                if eff_greedy:
                    tok = mx.argmax(logits, axis=-1).astype(token_dtype)
                else:
                    sampled, step_q = _run_with_q_capture(sampler, sampler, logits)
                    tok = sampled.reshape(tok.shape).astype(token_dtype)
                    if step_q:
                        q_rows.extend(step_q)
            tokens.append(tok.reshape(-1, 1).astype(token_dtype))

        out_toks = mx.concatenate(tokens, axis=1)
        if q_rows and hasattr(sampler, "_heylook_pending_draft"):
            q_mat = _stack_captured_q(q_rows)
            if q_mat is not None:
                sampler._heylook_pending_draft = (out_toks, q_mat)
        return out_toks

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        for k, v in weights.items():
            if k == "masked_embedding.token_ordering":
                v = v.astype(mx.int32)
            if k == "lm_head.weight" and self.config.tie_word_embeddings:
                continue
            out[k] = v
        return out


__all__ = [
    "Gemma4AssistantConfig",
    "Gemma4AssistantDraftModel",
    "MaskedEmbedder",
    "bidirectional_full_mask",
    "bidirectional_swa_mask",
    "make_drafter_masks",
]
