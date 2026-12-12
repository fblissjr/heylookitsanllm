"""Single-row (B=1) DFlash / DFlash2 speculative decoding runtime for ``b1_runner``.

Supports DFlash v1 and DFlash2 (including causal sliding-window checkpoints such
as ``incoai/Qwen4-35B-A3B-DFlash2``) inside Heylook's B=1 runner so requests keep
``PrefixCacheStore``, ``VisionFeatureCache``, ``GracefulThinkingBudgetCriteria``,
and lossless non-greedy block verification (Sun et al., arXiv:2403.10444).
"""

from __future__ import annotations

from copy import copy
import inspect
import logging
import os
import time
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from .mlx_vlm_patches import _apply_mtp_penalties
from .samplers import (
    SparseDraftProbs,
    block_verify_dense,
    block_verify_sparse,
    fast_top_k_indices,
    leviathan_verify_sparse,
)
from .speculative_session import (
    MTPBlockSizer,
    SpeculativeStepResult,
    _SessionSamplerProxy,
    _apply_thinking_budget_single,
    _env_enabled,
)

PATCH_DFLASH2_CAUSAL_CONFIG = "heylook#dflash2-causal-config"
PATCH_QWEN4_DFLASH_TARGET = "heylook#qwen4-dflash-target"

_QWEN4_DFLASH_LM_CLASSES: dict[type, type] = {}
_QWEN4_DFLASH_MODEL_CLASSES: dict[type, type] = {}


def _dflash_capture_mode() -> str:
    raw = os.environ.get("HEYLOOK_QWEN4_DFLASH_CAPTURE", "next_attn").strip().lower()
    return raw if raw in ("next_attn", "layer_out") else "next_attn"


def install_dflash2_compat() -> bool:
    """Allow ``DFlash2Config.from_dict`` to load causal sliding-window DFlash2 checkpoints.

    Upstream ``mlx-vlm`` raises ``ValueError`` when ``is_causal=True`` in
    ``DFlash2Config.validate``. Causal DFlash2 checkpoints (e.g. Qwen4-35B-A3B-DFlash2)
    use sliding-window causal attention across every draft layer; this wrapper
    validates that invariant and restores ``config.is_causal = True``.
    """
    try:
        from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    except ImportError:
        return False

    cur = getattr(DFlash2Config.from_dict, "__func__", None)
    if getattr(cur, "_heylook_patch", None) == PATCH_DFLASH2_CAUSAL_CONFIG:
        return True
    if not callable(cur):
        return False

    upstream = cur

    def _from_dict(cls, params: dict):
        if params.get("is_causal"):
            layer_types = params.get("layer_types") or ()
            if not layer_types or set(layer_types) != {"sliding_attention"}:
                raise ValueError(
                    "Causal DFlash2 requires sliding_attention in every draft layer."
                )
            patched = dict(params)
            patched["is_causal"] = False
            dflash_cfg = patched.get("dflash_config")
            has_rt = "runtime_block_size" in patched or (
                isinstance(dflash_cfg, dict) and "runtime_block_size" in dflash_cfg
            )
            if not has_rt:
                trained = (
                    dflash_cfg.get("block_size")
                    if isinstance(dflash_cfg, dict) and dflash_cfg.get("block_size") is not None
                    else patched.get("block_size", 4)
                )
                patched["runtime_block_size"] = min(4, max(2, int(trained)))
            cfg = upstream(cls, patched)
            cfg.is_causal = True
            return cfg
        return upstream(cls, params)

    _from_dict._heylook_patch = PATCH_DFLASH2_CAUSAL_CONFIG
    _from_dict._heylook_upstream = upstream
    DFlash2Config.from_dict = classmethod(_from_dict)
    DFlash2Config.from_hf_dict = DFlash2Config.from_dict
    return True


def maybe_quantize_dflash_drafter(drafter: Any) -> int:
    """Affine-quantize ``nn.Linear`` layers of an unquantized DFlash drafter.

    Controlled by ``HEYLOOK_DFLASH_QUANT`` (default ``4``, or ``8`` / ``off``).
    Leaves embeddings and ``CandidateSelector`` codebooks in original precision.
    """
    raw = os.environ.get("HEYLOOK_DFLASH_QUANT", "4").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return 0
    try:
        bits = int(raw)
    except ValueError:
        logging.warning("Ignoring invalid HEYLOOK_DFLASH_QUANT=%r", raw)
        return 0
    if bits not in (4, 8):
        logging.warning("Ignoring unsupported HEYLOOK_DFLASH_QUANT=%d (expected 4 or 8)", bits)
        return 0
    if getattr(getattr(drafter, "config", None), "quantization", None):
        return 0

    group_size = 64
    count = 0

    def _pred(path: str, module: nn.Module) -> bool:
        nonlocal count
        if not isinstance(module, nn.Linear):
            return False
        if int(module.weight.shape[-1]) % group_size != 0:
            return False
        count += 1
        return True

    nn.quantize(drafter, group_size=group_size, bits=bits, class_predicate=_pred)
    if count:
        if hasattr(drafter, "_fused_context_kv_weight"):
            drafter._fused_context_kv_weight = None
        mx.eval(drafter.parameters())
        logging.info("DFlash drafter quantized: %d linear layers at %d-bit (g%d)", count, bits, group_size)
    return count


def dflash_b1_supported(model: Any, drafter: Any) -> bool:
    """True when ``drafter`` (kind ``'dflash'``) can run inside ``b1_runner``."""
    if model is None or drafter is None:
        return False
    if "unittest.mock" in type(model).__module__ or "unittest.mock" in type(drafter).__module__:
        return False
    if getattr(drafter, "d2t", None) is not None:
        return False
    lm = getattr(model, "language_model", model)
    if not callable(getattr(lm, "rollback_speculative_cache", None)):
        return False
    cfg = getattr(drafter, "config", None)
    layer_ids = getattr(cfg, "target_layer_ids", None)
    if not layer_ids:
        return False
    return (
        hasattr(drafter, "layers")
        and hasattr(drafter, "norm")
        and hasattr(drafter, "rope")
        and (hasattr(drafter, "fc") or hasattr(drafter, "encoder"))
    )


def _qwen4_dflash_verify_forward(
    lm: Any,
    inputs: mx.array,
    cache: list[Any],
    capture_layer_ids: Sequence[int],
    *,
    inputs_embeds: Optional[mx.array] = None,
    position_ids: Optional[mx.array] = None,
    skip_logits: bool = False,
    capture_next_attn: bool = True,
) -> tuple[list[mx.array], mx.array, Optional[mx.array]]:
    """Run ``Qwen4ExpBatchInvariantForward`` while capturing DFlash target layers.

    For Qwen4 MoE DFlash2 checkpoints trained on SGLang, ``capture_next_attn=True``
    captures ``layers[i + 1].attn_hyper_connection``'s mixed input (after any
    optional PLE) for ``i < len(layers) - 1``, and the final ``hyper_connection_mixer``
    output when ``len(layers) - 1`` is requested.
    """
    from mlx_vlm.models.qwen4_exp import language as q4

    fwd = q4._QWEN4_BATCH_INVARIANT_FORWARD
    inner = lm.model
    capture = set(int(i) for i in capture_layer_ids)
    captured_by_id: dict[int, mx.array] = {}

    hidden = inner.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
    hidden = mx.tile(hidden, (1, 1, inner.args.hc_count))
    if cache is None:
        cache = [None] * len(inner.layers)
    fa_mask = q4._create_qwen3_5_attention_mask(hidden, cache[inner.fa_idx])
    ssm_mask = q4._create_qwen3_5_ssm_mask(hidden, cache[inner.ssm_idx])

    for index, (layer, layer_cache) in enumerate(zip(inner.layers, cache)):
        layer_mask = ssm_mask if layer.is_linear else fa_mask
        if "ple" in layer:
            hidden = hidden + fwd._ple(
                layer.ple,
                hidden,
                inputs,
                layer_cache,
                layer_mask,
            )
        mixed, hyper_input, injection = fwd._hyper_connection(
            layer.attn_hyper_connection, hidden
        )
        if capture_next_attn and (index - 1) in capture:
            captured_by_id[index - 1] = mixed
        if layer.is_linear:
            branch = fwd._gated_delta(layer.linear_attn, mixed, layer_mask, layer_cache)
        else:
            branch = fwd._qsa_attention(
                layer.self_attn,
                mixed,
                layer_cache,
                position_ids,
                layer_mask,
            )
        hidden = fwd._inject(branch, hyper_input, injection)

        mixed_mlp, hyper_input, injection = fwd._hyper_connection(
            layer.mlp_hyper_connection, hidden
        )
        branch = fwd._feed_forward(layer.mlp, mixed_mlp)
        hidden = fwd._inject(branch, hyper_input, injection)
        if (not capture_next_attn) and index in capture:
            captured_by_id[index] = fwd._hyper_connection(
                inner.hyper_connection_mixer, hidden
            )
        mx.async_eval(hidden)

    logits_hidden = fwd._hyper_connection(inner.hyper_connection_mixer, hidden)
    if capture_next_attn and (len(inner.layers) - 1) in capture:
        captured_by_id[len(inner.layers) - 1] = logits_hidden
    captured = [captured_by_id[int(i)] for i in capture_layer_ids if int(i) in captured_by_id]

    if skip_logits:
        logits = None
    elif lm.args.tie_word_embeddings:
        logits = fwd._embedding_as_linear(inner.embed_tokens, logits_hidden)
    else:
        logits = fwd._linear(lm.lm_head, logits_hidden)
    return captured, logits_hidden, logits


def bind_dflash_target(model: Any, drafter: Any, kind: str) -> bool:
    """Bind Qwen4 target layer-capture and batch-invariant verify support for DFlash.

    Pre-materializes fused context KV weights on the loading thread for all
    DFlash drafters; installs target capture/verify hooks for Qwen4 models.
    """
    if kind != "dflash" or model is None or drafter is None:
        return False
    # Pre-materialize fused context KV projection on the loading thread so
    # worker threads never share a lazily-bound stream across requests.
    if hasattr(drafter, "layers") and hasattr(drafter, "_fused_context_kv_weight"):
        projs = [
            p
            for layer in drafter.layers
            for p in (layer.self_attn.k_proj, layer.self_attn.v_proj)
        ]
        if projs and all(isinstance(p, nn.Linear) for p in projs):
            fused = mx.concatenate([p.weight for p in projs], axis=0)
            mx.eval(fused)
            drafter._fused_context_kv_weight = fused

    lm = getattr(model, "language_model", model)
    if lm is None or "unittest.mock" in type(lm).__module__:
        return False
    try:
        from mlx_vlm.models.qwen4_exp import language as q4
    except ImportError:
        return False
    if not isinstance(lm, q4.LanguageModel):
        return False

    inner = getattr(lm, "model", None)
    if not isinstance(inner, q4.Qwen4ExpModel):
        return False

    if getattr(lm, "_heylook_qwen4_dflash_bound", False):
        return True

    capture_next_attn = _dflash_capture_mode() == "next_attn"

    # 1. Subclass inner Qwen4ExpModel so chunked prefill captures next-layer mixed
    #    attention input (after optional PLE) when capture_layer_ids is non-empty.
    inner_base = type(inner)
    inner_sub = _QWEN4_DFLASH_MODEL_CLASSES.get(inner_base)
    if inner_sub is None:

        class _HeylookQwen4DFlashModel(inner_base):
            def __call__(
                self,
                inputs: mx.array,
                inputs_embeds: Optional[mx.array] = None,
                mask: Optional[mx.array] = None,
                cache=None,
                position_ids: Optional[mx.array] = None,
                capture_layer_ids=None,
                hidden_sink=None,
                **kwargs,
            ):
                want_next_attn = bool(
                    hidden_sink is not None
                    and capture_layer_ids
                    and getattr(self, "_heylook_dflash_capture_next_attn", False)
                )
                if not want_next_attn:
                    return inner_base.__call__(
                        self,
                        inputs,
                        inputs_embeds=inputs_embeds,
                        mask=mask,
                        cache=cache,
                        position_ids=position_ids,
                        capture_layer_ids=capture_layer_ids,
                        hidden_sink=hidden_sink,
                        **kwargs,
                    )

                hidden_states = (
                    self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
                )
                if cache is None:
                    cache = [None] * len(self.layers)
                hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
                fa_mask = q4._create_qwen4_exp_attention_mask(
                    hidden_states, cache[self.fa_idx]
                )
                ssm_mask = q4._create_qwen3_5_ssm_mask(
                    hidden_states, cache[self.ssm_idx]
                )
                if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
                    ssm_mask = mask

                capture = set(int(i) for i in capture_layer_ids)
                captured_by_id: dict[int, mx.array] = {}
                for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
                    layer_mask = ssm_mask if layer.is_linear else fa_mask
                    if (index - 1) in capture:
                        if "ple" in layer:
                            hidden_states = hidden_states + layer.ple(
                                hidden_states, inputs, layer_cache, layer_mask
                            )
                        mixed, hyper_input, injection_weights = layer.attn_hyper_connection(
                            hidden_states
                        )
                        captured_by_id[index - 1] = mixed
                        if layer.is_linear:
                            branch = layer.linear_attn(
                                mixed, mask=layer_mask, cache=layer_cache
                            )
                        else:
                            branch = layer.self_attn(
                                mixed,
                                mask=layer_mask,
                                cache=layer_cache,
                                position_ids=position_ids,
                            )
                        hidden_states = (
                            hyper_input
                            + (branch[..., None, :] * injection_weights[..., None]).reshape(
                                *hyper_input.shape
                            )
                        )
                        mixed_mlp, hyper_input, injection_weights = (
                            layer.mlp_hyper_connection(hidden_states)
                        )
                        branch = layer.mlp(mixed_mlp)
                        hidden_states = (
                            hyper_input
                            + (branch[..., None, :] * injection_weights[..., None]).reshape(
                                *hyper_input.shape
                            )
                        )
                    else:
                        hidden_states = layer(
                            hidden_states,
                            inputs,
                            mask=layer_mask,
                            cache=layer_cache,
                            position_ids=position_ids,
                        )
                out = self.hyper_connection_mixer(hidden_states)
                if (len(self.layers) - 1) in capture:
                    captured_by_id[len(self.layers) - 1] = out
                for layer_id in capture_layer_ids:
                    if int(layer_id) in captured_by_id:
                        hidden_sink.append(captured_by_id[int(layer_id)])
                return out

        _HeylookQwen4DFlashModel.__name__ = f"_HeylookDFlash{inner_base.__name__}"
        _QWEN4_DFLASH_MODEL_CLASSES[inner_base] = _HeylookQwen4DFlashModel
        inner_sub = _HeylookQwen4DFlashModel

    inner.__class__ = inner_sub
    inner._heylook_dflash_capture_next_attn = capture_next_attn

    # 2. Subclass LanguageModel so:
    #    - 1-token prefill tails with non-empty capture_layer_ids do not bypass
    #      into _batch_invariant_decode (which drops capture_layer_ids), and
    #    - _heylook_verify_dflash runs Qwen4's batch-invariant verifier + cache
    #      transaction while capturing target_layer_ids in one forward pass.
    lm_base = type(lm)
    lm_sub = _QWEN4_DFLASH_LM_CLASSES.get(lm_base)
    if lm_sub is None:

        class _HeylookQwen4DFlashLM(lm_base):
            def __call__(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
                capture_ids = kwargs.get("capture_layer_ids")
                if (
                    capture_ids
                    and cache is not None
                    and inputs is not None
                    and inputs.ndim == 2
                    and inputs.shape[1] == 1
                    and not kwargs.get("speculative_verify", False)
                ):
                    # Temporarily bypass _batch_invariant_decode (which ignores
                    # capture_layer_ids) so 1-token prefill tails capture layers.
                    prev_flag = getattr(self, "_heylook_bypass_biv_decode", False)
                    self._heylook_bypass_biv_decode = True
                    try:
                        return lm_base.__call__(
                            self,
                            inputs,
                            inputs_embeds=inputs_embeds,
                            mask=mask,
                            cache=cache,
                            **kwargs,
                        )
                    finally:
                        self._heylook_bypass_biv_decode = prev_flag
                return lm_base.__call__(
                    self,
                    inputs,
                    inputs_embeds=inputs_embeds,
                    mask=mask,
                    cache=cache,
                    **kwargs,
                )

            def _supports_batch_invariant_decode(self):
                if getattr(self, "_heylook_bypass_biv_decode", False):
                    return False
                return lm_base._supports_batch_invariant_decode(self)

            def _heylook_verify_dflash(
                self,
                inputs: mx.array,
                cache: list[Any],
                capture_layer_ids: Sequence[int],
                *,
                skip_logits: bool = False,
            ):
                from mlx_vlm.speculative.cache_state import start_speculative_cache

                batch, length = inputs.shape
                mx.async_eval([entry.state for entry in cache])
                cache_entry = cache[self.model.fa_idx]
                cache_offset = getattr(cache_entry, "offset", 0)
                if isinstance(cache_offset, mx.array) and cache_offset.ndim > 0:
                    offsets = cache_offset[:batch].astype(mx.int64)
                else:
                    offsets = mx.full((batch,), int(cache_offset), dtype=mx.int64)
                rope_deltas = self._rope_deltas
                if rope_deltas is not None:
                    offsets = offsets + rope_deltas[:batch].reshape(-1).astype(mx.int64)
                position_ids = offsets[:, None] + mx.arange(length, dtype=mx.int64)[None]
                if self._position_ids is not None and self._position_ids.ndim == 3:
                    position_ids = mx.broadcast_to(position_ids[None], (3, batch, length))
                transaction = start_speculative_cache(cache, length)
                try:
                    captured, logits_hidden, logits = _qwen4_dflash_verify_forward(
                        self,
                        inputs,
                        cache,
                        capture_layer_ids,
                        position_ids=position_ids,
                        skip_logits=skip_logits,
                        capture_next_attn=bool(
                            getattr(
                                self.model,
                                "_heylook_dflash_capture_next_attn",
                                True,
                            )
                        ),
                    )
                    return captured, logits_hidden, logits, transaction
                except BaseException:
                    transaction.abort()
                    raise

        _HeylookQwen4DFlashLM.__name__ = f"_HeylookDFlash{lm_base.__name__}"
        _QWEN4_DFLASH_LM_CLASSES[lm_base] = _HeylookQwen4DFlashLM
        lm_sub = _HeylookQwen4DFlashLM

    lm.__class__ = lm_sub
    lm._heylook_qwen4_dflash_bound = True
    logging.info(
        "%s bound: capture_mode=%s target_layers=%s",
        PATCH_QWEN4_DFLASH_TARGET,
        "next_attn" if capture_next_attn else "layer_out",
        list(drafter.config.target_layer_ids),
    )
    return True


def _make_chronological_dflash_cache(draft: Any, *, buffer_size: int = 64) -> list[Any]:
    """Create per-layer draft caches that preserve chronological order for causal SWA."""
    from mlx_vlm.models.cache import BufferedRotatingKVCache, KVCache

    cfg = draft.config
    explicit_window = getattr(cfg, "draft_window_size", None)
    if explicit_window is not None and int(explicit_window) > 0:
        return [
            BufferedRotatingKVCache(
                max_size=max(1, int(explicit_window) - 1),
                keep=0,
                buffer_size=buffer_size,
            )
            for _ in draft.layers
        ]
    layer_types = getattr(cfg, "layer_types", None) or ["full_attention"] * len(draft.layers)
    caches: list[Any] = []
    for layer_type in layer_types:
        if layer_type == "sliding_attention":
            window = getattr(cfg, "sliding_window", None)
            if window is None or int(window) <= 1:
                raise ValueError(
                    "DFlash sliding_attention layer requires sliding_window > 1."
                )
            caches.append(
                BufferedRotatingKVCache(
                    max_size=int(window) - 1,
                    keep=0,
                    buffer_size=buffer_size,
                )
            )
        else:
            caches.append(KVCache())
    return caches


def _project_dflash_context(draft: Any, captured: Sequence[mx.array]) -> mx.array:
    cat = captured[0] if len(captured) == 1 else mx.concatenate(list(captured), axis=-1)
    encoder = getattr(draft, "encoder", None)
    if encoder is not None:
        return encoder(cat)
    norms = getattr(draft, "aux_hidden_norms", None)
    if norms:
        parts = mx.split(cat, len(norms), axis=-1)
        cat = mx.concatenate([norm(part) for norm, part in zip(norms, parts)], axis=-1)
    return draft.hidden_norm(draft.fc(cat))


def _ingest_dflash_context(
    draft: Any,
    draft_cache: list[Any],
    captured: Sequence[mx.array],
) -> None:
    """Project captured target layers and append K/V into each draft layer's cache."""
    if not captured:
        return
    seq_len = int(captured[0].shape[1])
    if seq_len <= 0:
        return

    # If every layer is sliding with the same max_size and this chunk exceeds it,
    # skip older rows before projecting fc / k_proj / v_proj and advance offsets.
    max_sizes = [getattr(c, "max_size", None) for c in draft_cache]
    if all(isinstance(ms, int) and ms > 0 for ms in max_sizes):
        cap = max(max_sizes)
        if seq_len > cap:
            skip = seq_len - cap
            captured = [h[:, skip:, :] for h in captured]
            for c in draft_cache:
                c.keys = None
                c.values = None
                if hasattr(c, "_idx"):
                    c._idx = 0
                c.offset += skip
                if hasattr(c, "start_position"):
                    c.start_position = c.offset
            seq_len = cap

    h_ctx = _project_dflash_context(draft, captured)
    batch = int(h_ctx.shape[0])
    projected = (
        draft._project_context_kv(h_ctx)
        if hasattr(draft, "_project_context_kv")
        else None
    )

    for idx, (layer, c) in enumerate(zip(draft.layers, draft_cache)):
        attn = layer.self_attn
        if projected is not None:
            ctx_k, ctx_v = projected[idx]
        else:
            ctx_k, ctx_v = attn._project_kv(h_ctx)
        ctx_k = attn.k_norm(
            ctx_k.reshape(batch, seq_len, attn.n_kv_heads, attn.head_dim)
        ).transpose(0, 2, 1, 3)
        ctx_v = ctx_v.reshape(
            batch, seq_len, attn.n_kv_heads, attn.head_dim
        ).transpose(0, 2, 1, 3)
        if getattr(layer, "use_rope", True):
            ctx_k = draft.rope(ctx_k, offset=c.offset)
        c.update_and_fetch(ctx_k, ctx_v)


class DFlashPrefiller:
    """Feeds chunked prefill target-layer captures into a DFlash draft KV cache."""

    def __init__(
        self,
        model: Any,
        draft: Any,
        *,
        cached_len: int,
        restored_drafter_layers: Optional[list[Any]] = None,
    ) -> None:
        from mlx_vlm.models.cache import BufferedRotatingKVCache, RotatingKVCache

        self.draft = copy(draft)
        self.draft.reset(model)
        self.target_layer_ids = [int(i) for i in self.draft.config.target_layer_ids]
        self.draft_cache = _make_chronological_dflash_cache(self.draft)
        self.enabled = True

        if cached_len > 0:
            if (
                restored_drafter_layers is not None
                and len(restored_drafter_layers) == len(self.draft_cache)
                and all(
                    int(getattr(c, "offset", -1)) == cached_len
                    for c in restored_drafter_layers
                )
            ):
                fixed: list[Any] = []
                for c in restored_drafter_layers:
                    if isinstance(c, RotatingKVCache) and not isinstance(
                        c, BufferedRotatingKVCache
                    ):
                        fixed.append(BufferedRotatingKVCache.from_cache(c, buffer_size=64))
                    else:
                        fixed.append(c)
                self.draft_cache = fixed
            else:
                # Warm target prefix hit without saved DFlash cache: keep RoPE
                # offsets aligned so suffix + decode captures stay in phase.
                for c in self.draft_cache:
                    c.offset = int(cached_len)
                    if hasattr(c, "start_position"):
                        c.start_position = int(cached_len)

    def feed_chunk(self, captured_layers: Optional[Sequence[mx.array]]) -> None:
        if not captured_layers or len(captured_layers) != len(self.target_layer_ids):
            return
        _ingest_dflash_context(self.draft, self.draft_cache, captured_layers)

    def eval_extras(self) -> list[Any]:
        return [c.state for c in self.draft_cache if c.state is not None]

    def cache_snapshot_args(self) -> dict[str, Any]:
        offsets = [getattr(c, "offset", None) for c in self.draft_cache]
        if (
            not offsets
            or any(not isinstance(o, int) or o <= 0 for o in offsets)
            or len(set(offsets)) != 1
        ):
            return {}
        if any(getattr(c, "keys", None) is None for c in self.draft_cache):
            return {}
        return {
            "drafter_cache": self.draft_cache,
            "drafter_target_len": int(offsets[0]),
        }


def _dflash_layer_attend(
    layer: Any,
    x: mx.array,
    rope: Any,
    cache: Any,
) -> mx.array:
    """Attend block queries ``x`` (1, L, H) over already-ingested chronological context + block."""
    from mlx_vlm.models.cache import create_causal_mask

    attn = layer.self_attn
    batch, length, _ = x.shape
    queries = attn.q_proj(x)
    prop_k, prop_v = attn._project_kv(x)
    queries = attn.q_norm(
        queries.reshape(batch, length, attn.n_heads, attn.head_dim)
    ).transpose(0, 2, 1, 3)
    prop_k = attn.k_norm(
        prop_k.reshape(batch, length, attn.n_kv_heads, attn.head_dim)
    ).transpose(0, 2, 1, 3)
    prop_v = prop_v.reshape(batch, length, attn.n_kv_heads, attn.head_dim).transpose(
        0, 2, 1, 3
    )

    if getattr(layer, "use_rope", True):
        queries = rope(queries, offset=cache.offset)
        prop_k = rope(prop_k, offset=cache.offset)

    # Fetch chronological context KV bounded to the sliding window (if any).
    ctx_k = None
    ctx_v = None
    if getattr(cache, "keys", None) is not None:
        valid = int(getattr(cache, "_idx", cache.keys.shape[2]))
        if valid > 0:
            if attn.is_sliding and attn.sliding_window is not None:
                keep = min(valid, int(attn.sliding_window) - 1)
                ctx_k = cache.keys[..., valid - keep : valid, :]
                ctx_v = cache.values[..., valid - keep : valid, :]
            else:
                ctx_k = cache.keys[..., :valid, :]
                ctx_v = cache.values[..., :valid, :]

    if ctx_k is not None:
        keys = mx.concatenate([ctx_k, prop_k], axis=2)
        values = mx.concatenate([ctx_v, prop_v], axis=2)
        ctx_len = int(ctx_k.shape[2])
    else:
        keys, values = prop_k, prop_v
        ctx_len = 0

    if attn.is_causal:
        window = attn.sliding_window if attn.is_sliding else None
        if window is None or (ctx_len + length) <= int(window):
            mask: Any = "causal"
        else:
            mask = create_causal_mask(
                length, offset=ctx_len, window_size=int(window)
            )
    else:
        mask = None

    out = mx.fast.scaled_dot_product_attention(
        queries,
        keys,
        values,
        scale=attn.scale,
        mask=mask,
        sinks=getattr(attn, "attention_sink_bias", None),
    )
    return attn.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, -1))


_DFLASH2_CONV_SOURCE = r"""
    uint e = thread_position_in_grid.x;
    uint c = e % H;
    uint t = (e / H) % L;
    uint bl = e / H;
    uint g = c / GS;
    T acc = T(0);
    for (int o = 0; o < KS; ++o) {
        T xv = int(t) >= o ? x[e - uint(o) * H] : T(0);
        T k = static_cast<T>(
            float(base[(SET * KS + o) * H + c])
            + float(dyn[((bl * 2 + SET) * KS + o) * G + g])
        );
        T prod = static_cast<T>(float(k) * float(xv));
        acc = static_cast<T>(float(acc) + float(prod));
    }
    out[e] = acc;
"""
_DFLASH2_CONV_KERNEL: Any = None


def _get_dflash2_conv_kernel():
    global _DFLASH2_CONV_KERNEL
    if _DFLASH2_CONV_KERNEL is None:
        _DFLASH2_CONV_KERNEL = mx.fast.metal_kernel(
            name="heylook_dflash2_conv",
            input_names=["x", "dyn", "base"],
            output_names=["out"],
            source=_DFLASH2_CONV_SOURCE,
        )
    return _DFLASH2_CONV_KERNEL


def _dflash2_conv_run(conv: Any, hidden: mx.array, dynamic: mx.array, which: int) -> mx.array:
    batch, length, width = hidden.shape
    (out,) = _get_dflash2_conv_kernel()(
        inputs=[mx.contiguous(hidden), mx.contiguous(dynamic), conv.base_kernel],
        template=[
            ("T", hidden.dtype),
            ("H", int(width)),
            ("L", int(length)),
            ("GS", int(conv.group_size)),
            ("G", int(width) // int(conv.group_size)),
            ("KS", int(conv.kernel_size)),
            ("SET", int(which)),
        ],
        grid=(int(hidden.size), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[hidden.shape],
        output_dtypes=[hidden.dtype],
    )
    return out


def _dflash2_conv_prepare(conv: Any, hidden: mx.array, *, use_kernel: bool) -> tuple[mx.array, mx.array]:
    if not use_kernel or not mx.metal.is_available():
        return conv.prepare(hidden)
    groups = int(hidden.shape[-1]) // int(conv.group_size)
    dynamic = conv.kernel_projection(hidden).reshape(
        *hidden.shape[:-1], 2, int(conv.kernel_size), groups
    )
    return _dflash2_conv_run(conv, hidden, dynamic, 0), dynamic


def _dflash2_conv_finish(conv: Any, hidden: mx.array, dynamic: mx.array, *, use_kernel: bool) -> mx.array:
    if not use_kernel or not mx.metal.is_available():
        return conv.finish(hidden, dynamic)
    return _dflash2_conv_run(conv, hidden, dynamic, 1)


def _dflash_draft_hidden(
    draft: Any,
    inputs: mx.array,
    draft_cache: list[Any],
    *,
    use_conv_kernel: Optional[bool] = None,
) -> mx.array:
    """Run one DFlash / DFlash2 block forward using already-ingested context KV."""
    conv_fast = (
        _env_enabled("HEYLOOK_DFLASH_CONV_KERNEL", default=True)
        if use_conv_kernel is None
        else bool(use_conv_kernel)
    )
    h = draft._embed_input_tokens(inputs)
    for layer, c in zip(draft.layers, draft_cache):
        attn_conv = getattr(layer, "attention_conv", None)
        mlp_conv = getattr(layer, "mlp_conv", None)
        if attn_conv is not None:
            residual = h
            x, kernel = _dflash2_conv_prepare(
                attn_conv, layer.input_layernorm(h), use_kernel=conv_fast
            )
            attended = _dflash_layer_attend(layer, x, draft.rope, c)
            h = residual + _dflash2_conv_finish(
                attn_conv, attended, kernel, use_kernel=conv_fast
            )
            residual = h
            x, kernel = _dflash2_conv_prepare(
                mlp_conv, layer.post_attention_layernorm(h), use_kernel=conv_fast
            )
            h = residual + _dflash2_conv_finish(
                mlp_conv, layer.mlp(x), kernel, use_kernel=conv_fast
            )
        else:
            h = h + _dflash_layer_attend(layer, layer.input_layernorm(h), draft.rope, c)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
    return draft.norm(h)


def _select_dflash2_proposals(
    selector: Any,
    draft_hidden: mx.array,
    logits: mx.array,
    anchor: mx.array,
    proxy_sampler: _SessionSamplerProxy,
    *,
    greedy: bool,
    token_dtype: mx.Dtype,
) -> tuple[mx.array, Optional[Any]]:
    """Run DFlash2 ``CandidateSelector`` for greedy or lossless non-greedy drafting."""
    top_k = int(selector.top_k)
    vocab_size = int(logits.shape[-1])
    candidates = fast_top_k_indices(logits, top_k)
    unary = mx.take_along_axis(logits, candidates, axis=-1)
    projected = selector.hidden_projection(draft_hidden)
    predecessor = anchor.reshape(-1)

    spec_probs = None if greedy else proxy_sampler._heylook_spec_probs
    rng = None if greedy else proxy_sampler._heylook_rng
    use_sparse_q = callable(spec_probs)
    path: list[mx.array] = []
    q_rows: list[mx.array] = []

    for pos in range(int(draft_hidden.shape[1])):
        edges = mx.sum(
            selector.predecessor_codebook(predecessor)[:, None]
            * projected[:, pos, None]
            * selector.successor_codebook(candidates[:, pos]),
            axis=-1,
        )
        scores = unary[:, pos] + edges  # (1, top_k)
        if greedy or not use_sparse_q:
            pick = mx.argmax(scores, axis=-1).reshape(-1)
        else:
            q_p, q_scaled = spec_probs(scores, already_logprobs=False)
            pick = (
                mx.random.categorical(q_scaled, key=rng.next_key()).reshape(-1)
                if rng is not None
                else mx.random.categorical(q_scaled).reshape(-1)
            )
            q_rows.append(q_p[0])
        predecessor = mx.take_along_axis(
            candidates[:, pos], pick[:, None], axis=-1
        )[:, 0]
        path.append(predecessor)

    proposals = mx.stack(path, axis=1).astype(token_dtype)
    if not use_sparse_q:
        return proposals, None
    q_sparse = SparseDraftProbs(
        indices=candidates[0].astype(mx.int32),
        probs=mx.stack(q_rows, axis=0),
        vocab_size=vocab_size,
    )
    return proposals, q_sparse


class DFlashSession:
    """Owned single-row DFlash / DFlash2 speculative decoder for ``b1_runner``."""

    def __init__(
        self,
        model: Any,
        draft: Any,
        prompt_cache: list[Any],
        first_token: int,
        block_size: int,
        sampler: Any,
        token_dtype: mx.Dtype,
        greedy: bool,
        *,
        rope_deltas: Optional[mx.array] = None,
        penalty_processors: Optional[list[Any]] = None,
        gen_history: Optional[list[int]] = None,
        prefiller: DFlashPrefiller,
    ) -> None:
        from mlx_vlm.speculative.common import _SpeculativeSamplerRNG
        from mlx_vlm.speculative.mtp import _mtp_cache_positions

        self.model = getattr(model, "language_model", model)
        self.base_draft = draft
        self.draft = prefiller.draft
        self.draft_cache = prefiller.draft_cache
        self.target_layer_ids = list(prefiller.target_layer_ids)
        self.cache = prompt_cache
        self.sampler = sampler
        self.dtype = token_dtype
        self.greedy = bool(greedy)
        self.penalty_processors = list(penalty_processors or [])
        self.gen_history = gen_history
        self.proxy_sampler = _SessionSamplerProxy(sampler, greedy=self.greedy)
        self.positioned = callable(getattr(sampler, "sample_target", None))
        trained_block = int(getattr(getattr(draft, "config", None), "block_size", block_size) or block_size)
        self.block_size = min(max(2, int(block_size)), trained_block)
        self.configured_block_size = trained_block
        self._use_block_verify = _env_enabled("HEYLOOK_BLOCK_VERIFY", default=True)
        self._use_conv_kernel = _env_enabled("HEYLOOK_DFLASH_CONV_KERNEL", default=True)
        seeded = bool(getattr(sampler, "_heylook_seeded", False))
        adaptive_ok = (
            _env_enabled("HEYLOOK_MTP_ADAPTIVE_BLOCK", default=False)
            and self.block_size >= 2
            and not self.positioned
            and not seeded
            and not bool(getattr(draft, "prefer_requested_block_size", False))
        )
        self._block_sizer: Optional[MTPBlockSizer] = (
            MTPBlockSizer(self.block_size) if adaptive_ok else None
        )
        self.rope_deltas = rope_deltas
        _, positions = _mtp_cache_positions(prompt_cache, 1)
        self.position = int(positions[0])
        self.bonus = int(first_token)
        self.rng = _SpeculativeSamplerRNG(
            self.draft, enabled=not self.greedy and not self.positioned
        )

    def _apply_penalties(self, logits_2d: mx.array, draft_list: list[int]) -> mx.array:
        if not self.penalty_processors or self.gen_history is None:
            return logits_2d
        return _apply_mtp_penalties(
            mx, logits_2d, draft_list, (self.penalty_processors, self.gen_history)
        )

    def _draft_block(self, anchor_tok: int, block_size: int) -> tuple[mx.array, Optional[Any]]:
        proposal_len = int(block_size) - 1
        if proposal_len <= 0:
            return mx.zeros((1, 0), dtype=self.dtype), None

        anchor = mx.array([int(anchor_tok)], dtype=self.dtype)
        masks = mx.full(
            (1, proposal_len),
            int(self.draft.config.mask_token_id),
            dtype=self.dtype,
        )
        inputs = mx.concatenate([anchor[:, None], masks], axis=1)
        draft_hidden = _dflash_draft_hidden(
            self.draft,
            inputs,
            self.draft_cache,
            use_conv_kernel=self._use_conv_kernel,
        )[:, 1:]
        selector = getattr(self.draft, "candidate_selector", None)
        if selector is not None:
            logits = self.draft._logits(draft_hidden)
            return _select_dflash2_proposals(
                selector,
                draft_hidden,
                logits,
                anchor,
                self.proxy_sampler,
                greedy=self.greedy or self.positioned,
                token_dtype=self.dtype,
            )

        if self.greedy or self.positioned:
            argmax_fn = getattr(self.draft, "argmax_from_hidden", None)
            if callable(argmax_fn):
                return argmax_fn(draft_hidden).astype(self.dtype), None
            logits = self.draft._logits(draft_hidden)
            return mx.argmax(logits, axis=-1).astype(self.dtype), None

        logits = self.draft._logits(draft_hidden)
        flat = logits[0]  # (proposal_len, vocab)
        rng = self.proxy_sampler._heylook_rng
        sparse_checked = self.proxy_sampler._heylook_sparse_spec_probs_checked
        if callable(sparse_checked):
            sparse = sparse_checked(flat, already_logprobs=False)
            if sparse is not None:
                q_idx, q_p, q_scaled, _ = sparse
                local = (
                    mx.random.categorical(q_scaled, key=rng.next_key())
                    if rng is not None
                    else mx.random.categorical(q_scaled)
                )
                toks = mx.take_along_axis(q_idx, local[..., None], axis=-1).squeeze(-1)
                return toks[None].astype(self.dtype), SparseDraftProbs(
                    q_idx, q_p, int(flat.shape[-1])
                )
        sparse_fn = self.proxy_sampler._heylook_sparse_spec_probs
        if callable(sparse_fn):
            sparse = sparse_fn(flat, already_logprobs=False)
            if sparse is not None:
                q_idx, q_p, q_scaled = sparse
                local = (
                    mx.random.categorical(q_scaled, key=rng.next_key())
                    if rng is not None
                    else mx.random.categorical(q_scaled)
                )
                toks = mx.take_along_axis(q_idx, local[..., None], axis=-1).squeeze(-1)
                return toks[None].astype(self.dtype), SparseDraftProbs(
                    q_idx, q_p, int(flat.shape[-1])
                )
        spec_probs = self.proxy_sampler._heylook_spec_probs
        if callable(spec_probs):
            q_p, q_scaled = spec_probs(flat, already_logprobs=False)
            toks = (
                mx.random.categorical(q_scaled, key=rng.next_key())
                if rng is not None
                else mx.random.categorical(q_scaled)
            )
            return toks[None].astype(self.dtype), q_p
        return mx.argmax(logits, axis=-1).astype(self.dtype), None

    def _verify_target(
        self,
        verify_input: mx.array,
        *,
        want_greedy_argmax: bool,
    ) -> tuple[list[mx.array], Optional[mx.array], Optional[mx.array], Any]:
        verify_dflash = getattr(self.model, "_heylook_verify_dflash", None)
        if callable(verify_dflash):
            argmax_fn = getattr(self.model, "speculative_argmax_from_hidden", None)
            use_fast_argmax = want_greedy_argmax and callable(argmax_fn)
            captured, logits_hidden, logits, tx = verify_dflash(
                verify_input,
                self.cache,
                self.target_layer_ids,
                skip_logits=use_fast_argmax,
            )
            if use_fast_argmax:
                target_tokens = argmax_fn(logits_hidden)
                if target_tokens is not None:
                    return captured, None, target_tokens, tx
                logits = self.model.speculative_logits_from_hidden(logits_hidden)
            return captured, logits, None, tx

        from mlx_vlm.speculative.dflash import _dflash_verify

        out, tx = _dflash_verify(
            self.model, verify_input, self.cache, self.target_layer_ids
        )
        return list(out.hidden_states or ()), out.logits, None, tx

    def _walk(
        self,
        logits: Optional[mx.array],
        target_tokens: Optional[mx.array],
        proposals: mx.array,
        q_probs: Optional[Any],
        budget: int,
        base_position: int,
    ) -> tuple[int, list[int]]:
        from mlx_vlm.generate.common import generation_stream
        from mlx_vlm.speculative.common import _speculative_walk

        n_draft = int(proposals.shape[1])
        total_t = n_draft + 1

        if target_tokens is not None:
            if n_draft == 0:
                mx.eval(target_tokens)
                tok = int(target_tokens.reshape(-1)[0].item())
                return 0, [tok][:budget]
            mx.async_eval(target_tokens)
            return _speculative_walk(proposals, target_tokens, budget)

        assert logits is not None
        logits_2d = logits[0] if logits.ndim == 3 and logits.shape[0] == 1 else logits
        logits_2d = logits_2d[:total_t]
        draft_list = [int(tok) for tok in proposals[0].tolist()] if n_draft > 0 else []

        if self.greedy and not self.penalty_processors and not self.positioned:
            with mx.stream(generation_stream):
                toks = mx.argmax(logits_2d, axis=-1)
            mx.eval(toks)
            if n_draft == 0:
                return 0, [int(toks.reshape(-1)[0].item())][:budget]
            return _speculative_walk(proposals, toks[None, :], budget)

        spec_probs = self.proxy_sampler._heylook_spec_probs
        sparse_spec_probs = self.proxy_sampler._heylook_sparse_spec_probs
        sparse_checked = self.proxy_sampler._heylook_sparse_spec_probs_checked
        rng = self.proxy_sampler._heylook_rng
        if (
            n_draft > 0
            and not self.positioned
            and callable(spec_probs)
            and q_probs is not None
        ):
            def _run_dense_verify(penalized_logits: mx.array):
                q_dense = (
                    mx.put_along_axis(
                        mx.zeros(
                            (int(q_probs.indices.shape[0]), q_probs.vocab_size),
                            dtype=q_probs.probs.dtype,
                        ),
                        q_probs.indices,
                        q_probs.probs,
                        axis=-1,
                    )
                    if isinstance(q_probs, SparseDraftProbs)
                    else q_probs
                )
                p_probs, _ = spec_probs(penalized_logits, already_logprobs=False)
                if int(q_dense.shape[1]) != int(p_probs.shape[1]):
                    return None
                if self._use_block_verify:
                    return block_verify_dense(proposals[0], p_probs, q_dense, rng=rng)
                d1 = proposals[0].astype(mx.int32)
                p_sel = mx.take_along_axis(
                    p_probs[:n_draft], d1[:, None], axis=-1
                ).squeeze(-1)
                q_sel = mx.take_along_axis(
                    q_dense, d1[:, None], axis=-1
                ).squeeze(-1)
                u = (
                    mx.random.uniform(shape=(n_draft,), key=rng.next_key())
                    if rng is not None
                    else mx.random.uniform(shape=(n_draft,))
                )
                rej = (u * q_sel) >= p_sel
                acc_i = mx.argmax(
                    mx.concatenate([rej, mx.array([True])]).astype(mx.int32)
                )
                q_pad = mx.concatenate(
                    [
                        q_dense,
                        mx.zeros((1, p_probs.shape[1]), dtype=p_probs.dtype),
                    ],
                    axis=0,
                )
                res = mx.maximum(p_probs[acc_i] - q_pad[acc_i], 0.0)
                chosen = mx.where(mx.sum(res) > 1e-12, res, p_probs[acc_i])
                log_dist = mx.where(chosen > 0, mx.log(chosen), -mx.inf)
                b_tok = (
                    mx.random.categorical(log_dist, key=rng.next_key())
                    if rng is not None
                    else mx.random.categorical(log_dist)
                )
                return acc_i, b_tok

            with mx.stream(generation_stream):
                penalized = self._apply_penalties(logits_2d, draft_list)
                run_verify = False
                exact_flag = None
                if isinstance(q_probs, SparseDraftProbs) and q_probs.vocab_size == int(penalized.shape[-1]):
                    sparse_p = (
                        sparse_checked(penalized, already_logprobs=False)
                        if callable(sparse_checked)
                        else (
                            (*sp, None)
                            if (
                                callable(sparse_spec_probs)
                                and (sp := sparse_spec_probs(penalized, already_logprobs=False)) is not None
                            )
                            else None
                        )
                    )
                    if sparse_p is not None:
                        p_idx, p_val, _, exact_flag = sparse_p
                        vfn = (
                            block_verify_sparse
                            if self._use_block_verify
                            else leviathan_verify_sparse
                        )
                        acc_idx, bonus_tok = vfn(
                            proposals[0], p_idx, p_val, q_probs, rng=rng
                        )
                        run_verify = True
                if not run_verify:
                    dense_res = _run_dense_verify(penalized)
                    if dense_res is not None:
                        acc_idx, bonus_tok = dense_res
                        run_verify = True
            if run_verify:
                if exact_flag is not None:
                    mx.eval(acc_idx, bonus_tok, exact_flag)
                    if not bool(exact_flag.item()):
                        with mx.stream(generation_stream):
                            dense_res = _run_dense_verify(penalized)
                        if dense_res is not None:
                            acc_idx, bonus_tok = dense_res
                            mx.eval(acc_idx, bonus_tok)
                else:
                    mx.eval(acc_idx, bonus_tok)
                accepted = int(acc_idx.item())
                bonus = int(bonus_tok.item())
                new_tokens = draft_list[:accepted]
                if len(new_tokens) < budget:
                    new_tokens.append(bonus)
                return accepted, new_tokens[:budget]

        with mx.stream(generation_stream):
            penalized = self._apply_penalties(logits_2d, draft_list)
            logprobs = penalized - mx.logsumexp(penalized, axis=-1, keepdims=True)
            if self.positioned:
                positions = [int(base_position) + p for p in range(total_t)]
                toks = self.sampler.sample_target(
                    logprobs,
                    row_ids=[0] * total_t,
                    positions=positions,
                )
            elif self.greedy:
                toks = mx.argmax(logprobs, axis=-1)
            else:
                toks = None

        if toks is not None:
            mx.eval(toks)
            if n_draft == 0:
                return 0, [int(toks.reshape(-1)[0].item())][:budget]
            return _speculative_walk(proposals, toks[None, :], budget)

        mx.eval(logprobs)
        accepted = 0
        new_tokens: list[int] = []
        for pos in range(total_t):
            with mx.stream(generation_stream):
                t = self.sampler(logprobs[pos : pos + 1])
            mx.eval(t)
            tok = int(t.reshape(-1).item())
            if pos < n_draft and tok == draft_list[pos]:
                accepted += 1
                if len(new_tokens) < budget:
                    new_tokens.append(tok)
                continue
            if len(new_tokens) < budget:
                new_tokens.append(tok)
            break
        return accepted, new_tokens

    def step(
        self,
        budget: int,
        position: int,
        *,
        stop_tokens: set[int],
        thinking_budget_criteria: Any = None,
    ) -> SpeculativeStepResult:
        from mlx_vlm.speculative.cache_state import (
            abort_speculative_round,
            commit_speculative_round,
        )
        from mlx_vlm.speculative.common import _record_speculative_round

        if budget <= 0:
            raise ValueError("DFlashSession.step requires positive token budget")

        round_start = time.perf_counter()
        if self._block_sizer is not None:
            chosen_block = self._block_sizer.block_size
            block_size = min(chosen_block, budget)
        else:
            chosen_block = min(self.block_size, budget)
            block_size = chosen_block

        if self.rope_deltas is not None:
            self.model._rope_deltas = self.rope_deltas
        if hasattr(self.model, "_position_ids"):
            self.model._position_ids = None

        tx = None
        budget_forced = False
        try:
            prev_bonus = int(self.bonus)
            if block_size <= 1:
                proposals = mx.zeros((1, 0), dtype=self.dtype)
                q_probs = None
                verify_input = mx.array([[prev_bonus]], dtype=self.dtype)
            else:
                proposals, q_probs = self.rng.draft_tokens(
                    self._draft_block, prev_bonus, block_size
                )
                if isinstance(q_probs, SparseDraftProbs):
                    mx.async_eval(q_probs.indices, q_probs.probs)
                verify_input = mx.concatenate(
                    [mx.array([[prev_bonus]], dtype=self.dtype), proposals], axis=1
                )

            want_greedy_argmax = (
                self.greedy and not self.penalty_processors and not self.positioned
            )
            captured, logits, target_tokens, tx = self._verify_target(
                verify_input,
                want_greedy_argmax=want_greedy_argmax,
            )
            eval_items: list[Any] = list(captured)
            if target_tokens is not None:
                eval_items.append(target_tokens)
            elif logits is not None:
                eval_items.append(logits)
            self.rng.target_eval(*eval_items)

            accepted, round_tokens = self._walk(
                logits, target_tokens, proposals, q_probs, budget, position
            )
            if round_tokens:
                accepted = min(accepted, len(round_tokens) - 1)
            else:
                accepted = 0

            raw_accepted, raw_tokens = accepted, round_tokens
            accepted, round_tokens = _apply_thinking_budget_single(
                accepted, round_tokens, thinking_budget_criteria
            )
            budget_forced = (accepted != raw_accepted) or (round_tokens != raw_tokens)

            stop_idx: Optional[int] = None
            for idx, tok in enumerate(round_tokens):
                if int(tok) in stop_tokens:
                    stop_idx = idx
                    break

            if stop_idx is not None:
                emitted = [int(t) for t in round_tokens[:stop_idx]]
                commit_accepted = int(stop_idx)
                committed_tokens = [prev_bonus, *emitted]
                finish_reason: Optional[str] = "stop"
                stopped_on_eos = True
            else:
                emitted = [int(t) for t in round_tokens]
                commit_accepted = int(accepted)
                committed_tokens = (
                    [prev_bonus, *emitted[:-1]] if emitted else [prev_bonus]
                )
                finish_reason = "length" if len(emitted) >= budget else None
                stopped_on_eos = False

            self.rng.target_sampled(sync_draft=not self.positioned)
            commit_speculative_round(
                self.model, self.cache, tx, [commit_accepted], block_size
            )
            tx = None
        except BaseException:
            if tx is not None:
                abort_speculative_round(tx)
            raise

        committed_count = commit_accepted + 1
        if captured:
            committed_cap = [h[:, :committed_count, :] for h in captured]
            _ingest_dflash_context(self.draft, self.draft_cache, committed_cap)

        self.bonus = int(round_tokens[-1]) if round_tokens else prev_bonus
        self.position += committed_count

        _record_speculative_round(self.draft, commit_accepted, max(0, block_size - 1))
        _record_speculative_round(
            self.base_draft, commit_accepted, max(0, block_size - 1)
        )
        if (
            self._block_sizer is not None
            and not stopped_on_eos
            and not budget_forced
            and block_size == chosen_block
        ):
            self._block_sizer.record(
                drafted=max(0, block_size - 1),
                accepted=commit_accepted,
                duration=time.perf_counter() - round_start,
            )
        return SpeculativeStepResult(
            emitted_tokens=emitted,
            committed_tokens=committed_tokens,
            finish_reason=finish_reason,
            accepted_count=commit_accepted,
            stopped_on_eos=stopped_on_eos,
            drafted_count=max(0, block_size - 1),
        )

    def drafter_cache_for_store(self, target_token_len: int) -> dict[str, Any]:
        """Return ``PrefixCacheStore.store`` kwargs persisting DFlash draft KV caches."""
        if target_token_len <= 0 or not self.draft_cache:
            return {}
        offsets = [getattr(c, "offset", None) for c in self.draft_cache]
        if (
            any(not isinstance(o, int) or o < target_token_len for o in offsets)
            or len(set(offsets)) != 1
        ):
            return {}
        if any(getattr(c, "keys", None) is None for c in self.draft_cache):
            return {}
        return {
            "drafter_cache": self.draft_cache,
            "drafter_trim_tail": int(offsets[0]) - int(target_token_len),
            "drafter_target_len": int(target_token_len),
        }


__all__ = [
    "DFlashPrefiller",
    "DFlashSession",
    "PATCH_DFLASH2_CAUSAL_CONFIG",
    "PATCH_QWEN4_DFLASH_TARGET",
    "bind_dflash_target",
    "dflash_b1_supported",
    "install_dflash2_compat",
    "maybe_quantize_dflash_drafter",
]
