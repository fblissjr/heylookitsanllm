"""Single-row (B=1) DFlash / DFlash2 speculative decoding runtime for ``b1_runner``.

Supports DFlash v1 and DFlash2 (including causal sliding-window checkpoints such
as ``incoai/Qwen4-35B-A3B-DFlash2``) inside Heylook's B=1 runner so requests keep
``PrefixCacheStore``, ``VisionFeatureCache``, ``GracefulThinkingBudgetCriteria``,
and lossless non-greedy block verification (Sun et al., arXiv:2403.10444).
"""

from __future__ import annotations

from copy import copy
import logging
import os
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from heylook_llm.models._primitives.caches import (
    BufferedRotatingKVCache as NativeBufferedRotatingKVCache,
    KVCache as NativeKVCache,
    RotatingKVCache as NativeRotatingKVCache,
    abort_speculative_round,
    commit_speculative_round,
)
from heylook_llm.models._primitives.dflash import (
    _DFLASH2_CONV_KERNEL,  # noqa: F401
    _DFLASH2_CONV_SOURCE,  # noqa: F401
    _get_dflash2_conv_kernel,  # noqa: F401
    dflash2_conv_finish as _dflash2_conv_finish,
    dflash2_conv_prepare as _dflash2_conv_prepare,
    dflash_cached_layer_attend as _dflash_layer_attend,
)
from heylook_llm.models._primitives.speculative_ops import (
    dflash_verify,
    mtp_cache_positions,
)

from .speculative_verify import (
    sample_draft_from_logits,
    verify_speculative_round,
)
from .fast_sampling import fast_top_k_indices
from .samplers import SparseDraftProbs
from .speculative_session import (
    SpeculativeStepResult,
    _SessionSamplerProxy,
    _apply_thinking_budget_single,
    _env_enabled,
)

PATCH_QWEN4_DFLASH_TARGET = "heylook#qwen4-dflash-target"


def _dflash_capture_mode() -> str:
    raw = os.environ.get("HEYLOOK_QWEN4_DFLASH_CAPTURE", "next_attn").strip().lower()
    return raw if raw in ("next_attn", "layer_out") else "next_attn"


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
    """True when ``drafter`` (kind ``'dflash'``) can run inside ``b1_runner``.

    Fails closed against every attribute and attention contract invoked by
    ``_make_chronological_dflash_cache``, ``_project_dflash_context``,
    ``_ingest_dflash_context``, ``_dflash_layer_attend``,
    ``_dflash_draft_hidden``, and ``bind_dflash_target`` so incompatible
    DFlash variants (e.g. ``MuseGlimmerAssistantDraftModel``,
    ``LagunaDFlashDraftModel``) fall cleanly into ``drafter_skipped`` before
    quantization or target mutation.
    """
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
    if getattr(cfg, "mask_token_id", None) is None:
        return False

    for method_name in ("_embed_input_tokens", "_logits", "reset"):
        if not callable(getattr(drafter, method_name, None)):
            return False
    if getattr(drafter, "norm", None) is None or getattr(drafter, "rope", None) is None:
        return False
    has_encoder = getattr(drafter, "encoder", None) is not None
    has_fc = (
        getattr(drafter, "fc", None) is not None
        and getattr(drafter, "hidden_norm", None) is not None
    )
    if not (has_encoder or has_fc):
        return False

    layers = getattr(drafter, "layers", None)
    if not layers or not isinstance(layers, (list, tuple)):
        return False
    needs_fused_kv = hasattr(drafter, "_fused_context_kv_weight")
    for layer in layers:
        for attr in ("input_layernorm", "post_attention_layernorm", "mlp"):
            if getattr(layer, attr, None) is None:
                return False
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            return False
        for fn_name in ("_project_kv", "q_proj", "o_proj", "q_norm", "k_norm"):
            if not callable(getattr(attn, fn_name, None)):
                return False
        for attr in ("is_sliding", "is_causal", "scale", "n_heads", "n_kv_heads", "head_dim"):
            if not hasattr(attn, attr):
                return False
        if needs_fused_kv and not (
            hasattr(attn, "k_proj")
            and (hasattr(attn, "v_proj") or bool(getattr(attn, "use_k_eq_v", False)))
        ):
            return False
        if bool(getattr(attn, "is_sliding", False)):
            window = getattr(attn, "sliding_window", None)
            if window is None or int(window) <= 1:
                return False
    return True


def bind_dflash_target(model: Any, drafter: Any, kind: str) -> bool:
    """Bind Qwen4 target layer-capture and batch-invariant verify support for DFlash.

    Pre-materializes fused context KV weights on the loading thread for all
    DFlash drafters; installs target capture/verify hooks for Qwen4 models.
    """
    if kind != "dflash" or model is None or drafter is None:
        return False
    # Pre-materialize fused projections on the loading thread so worker threads
    # never share a lazily-bound stream across requests.
    bind_fn = getattr(drafter, "bind_runtime_optimizations", None)
    if callable(bind_fn):
        bind_fn()
    elif (
        hasattr(drafter, "layers")
        and hasattr(drafter, "_fused_context_kv_weight")
        and all(
            hasattr(layer.self_attn, "k_proj")
            and hasattr(layer.self_attn, "v_proj")
            and not getattr(layer.self_attn, "use_k_eq_v", False)
            for layer in drafter.layers
        )
    ):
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
    cfg_fn = getattr(lm, "configure_dflash_capture", None)
    if callable(cfg_fn):
        mode = _dflash_capture_mode()
        cfg_fn(mode)
        logging.info(
            "%s bound (native): capture_mode=%s target_layers=%s",
            PATCH_QWEN4_DFLASH_TARGET,
            mode,
            list(getattr(getattr(drafter, "config", None), "target_layer_ids", []) or []),
        )
        return True
    if callable(getattr(lm, "verify_dflash", None)) or callable(
        getattr(lm, "_heylook_verify_dflash", None)
    ):
        return True
    return False


def _make_chronological_dflash_cache(draft: Any, *, buffer_size: int = 64) -> list[Any]:
    """Create per-layer draft caches that preserve chronological order for causal SWA."""
    native_make = getattr(draft, "make_chronological_cache", None)
    if callable(native_make):
        return list(native_make(buffer_size=buffer_size))
    cfg = draft.config
    explicit_window = getattr(cfg, "draft_window_size", None)
    if explicit_window is not None and int(explicit_window) > 0:
        return [
            NativeBufferedRotatingKVCache(
                max_size=max(1, int(explicit_window) - 1),
                keep=0,
                buffer_size=buffer_size,
            )
            for _ in draft.layers
        ]
    layer_types = getattr(cfg, "layer_types", None) or ["full_attention"] * len(draft.layers)
    is_causal = bool(getattr(cfg, "is_causal", False))
    caches: list[Any] = []
    for layer_type in layer_types:
        if layer_type == "sliding_attention":
            window = getattr(cfg, "sliding_window", None)
            if window is None or int(window) <= 1:
                raise ValueError(
                    "DFlash sliding_attention layer requires sliding_window > 1."
                )
            cap = int(window) - 1 if is_causal else int(window)
            caches.append(
                NativeBufferedRotatingKVCache(
                    max_size=cap,
                    keep=0,
                    buffer_size=buffer_size,
                )
            )
        else:
            caches.append(NativeKVCache())
    return caches


def _project_dflash_context(draft: Any, captured: Sequence[mx.array]) -> mx.array:
    native_project = getattr(draft, "project_context", None)
    if callable(native_project):
        return native_project(captured)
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
                    if isinstance(c, NativeRotatingKVCache) and not isinstance(
                        c, NativeBufferedRotatingKVCache
                    ):
                        fixed.append(
                            NativeBufferedRotatingKVCache.from_cache(c, buffer_size=64)
                        )
                    elif (
                        type(c).__name__ == "RotatingKVCache"
                        and not hasattr(c, "buffer_size")
                    ):
                        fixed.append(
                            NativeBufferedRotatingKVCache.from_cache(c, buffer_size=64)
                        )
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

    def chunk_kwargs(self) -> dict[str, Any]:
        return {"capture_layer_ids": list(self.target_layer_ids)}

    def feed_output(self, chunk_ids: mx.array, out: Any) -> None:
        del chunk_ids
        self.feed_chunk(getattr(out, "hidden_states", None))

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


def _dflash_draft_hidden(
    draft: Any,
    inputs: mx.array,
    draft_cache: list[Any],
    *,
    use_conv_kernel: Optional[bool] = None,
    skip_anchor_norm: bool = False,
) -> mx.array:
    """Run one DFlash / DFlash2 block forward using already-ingested context KV."""
    native_forward = getattr(draft, "draft_block_hidden", None)
    if callable(native_forward):
        code = getattr(native_forward, "__code__", None)
        if (
            skip_anchor_norm
            and code is not None
            and "skip_anchor_norm" in code.co_varnames
        ):
            return native_forward(
                inputs,
                draft_cache,
                use_conv_kernel=use_conv_kernel,
                skip_anchor_norm=True,
            )
        out = native_forward(inputs, draft_cache, use_conv_kernel=use_conv_kernel)
        return out[:, 1:] if skip_anchor_norm else out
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
        elif getattr(layer, "pre_feedforward_layernorm", None) is not None:
            # Gemma 4 DSpark sandwich-norm block with layer_scalar.
            residual = h
            attended = _dflash_layer_attend(layer, layer.input_layernorm(h), draft.rope, c)
            h = residual + layer.post_attention_layernorm(attended)
            residual = h
            ffw = layer.mlp(layer.pre_feedforward_layernorm(h))
            post_ffw = getattr(layer, "post_feedforward_layernorm", None)
            if post_ffw is not None:
                ffw = post_ffw(ffw)
            h = residual + ffw
            layer_scalar = getattr(layer, "layer_scalar", None)
            if layer_scalar is not None:
                h = h * layer_scalar
        else:
            h = h + _dflash_layer_attend(layer, layer.input_layernorm(h), draft.rope, c)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
    if skip_anchor_norm:
        h = h[:, 1:]
    return draft.norm(h)


_dflash_draft_hidden._supports_skip_anchor_norm = True  # type: ignore[attr-defined]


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
        phase_session: Any = None,
    ) -> None:
        from .speculative_verify import _SpeculativeSamplerRNG

        self.model = getattr(model, "language_model", model)
        self.base_draft = draft
        self.draft = prefiller.draft
        self.draft_cache = prefiller.draft_cache
        self.target_layer_ids = list(prefiller.target_layer_ids)
        self.cache = prompt_cache
        self.sampler = sampler
        self.phase_session = phase_session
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
        self.rope_deltas = rope_deltas
        _, positions = mtp_cache_positions(prompt_cache, 1)
        self.position = int(positions[0])
        self.bonus = int(first_token)
        self.rng = _SpeculativeSamplerRNG(
            self.draft, enabled=not self.greedy and not self.positioned
        )

    def _draft_block(self, anchor_tok: int, block_size: int) -> tuple[mx.array, Optional[Any]]:
        proposal_len = int(block_size) - 1
        if proposal_len <= 0:
            return mx.zeros((1, 0), dtype=self.dtype), None

        anchor = mx.array([int(anchor_tok)], dtype=self.dtype)
        markov_head = getattr(self.draft, "markov_head", None)
        sample_from_anchor = bool(
            getattr(self.draft.config, "sample_from_anchor", False)
            if markov_head is not None
            else False
        )
        mask_count = proposal_len - int(sample_from_anchor)
        masks = mx.full(
            (1, mask_count),
            int(self.draft.config.mask_token_id),
            dtype=self.dtype,
        )
        inputs = mx.concatenate([anchor[:, None], masks], axis=1)
        skip_anchor = not sample_from_anchor
        if skip_anchor and getattr(
            _dflash_draft_hidden, "_supports_skip_anchor_norm", False
        ):
            draft_hidden = _dflash_draft_hidden(
                self.draft,
                inputs,
                self.draft_cache,
                use_conv_kernel=self._use_conv_kernel,
                skip_anchor_norm=True,
            )
        else:
            draft_hidden = _dflash_draft_hidden(
                self.draft,
                inputs,
                self.draft_cache,
                use_conv_kernel=self._use_conv_kernel,
            )
            if skip_anchor:
                draft_hidden = draft_hidden[:, 1:]

        if markov_head is not None:
            base_logits = self.draft._logits(draft_hidden)
            prev_tok = anchor.reshape(-1)
            sampled_toks: list[mx.array] = []
            q_rows: list[Any] = []
            for step in range(proposal_len):
                step_logits = markov_head.apply_step_logits(
                    base_logits[:, step], prev_tok
                )
                if self.greedy or self.positioned:
                    next_tok = mx.argmax(step_logits, axis=-1).reshape(-1)
                else:
                    tok_s, q_entry = sample_draft_from_logits(
                        step_logits,
                        sampler=self.proxy_sampler,
                        token_dtype=self.dtype,
                    )
                    if tok_s is not None:
                        next_tok = tok_s.reshape(-1)
                        if q_entry is not None:
                            q_rows.append(q_entry)
                    else:
                        next_tok = mx.argmax(step_logits, axis=-1).reshape(-1)
                prev_tok = next_tok
                sampled_toks.append(next_tok[:, None])
            out_toks = mx.concatenate(sampled_toks, axis=1).astype(self.dtype)
            q_stacked = None
            if q_rows:
                from .samplers import stack_captured_q

                q_stacked = stack_captured_q(q_rows)
            return out_toks, q_stacked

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
        toks, q_entry = sample_draft_from_logits(
            logits[0], sampler=self.proxy_sampler, token_dtype=self.dtype
        )
        if toks is not None:
            return toks[None], q_entry
        return mx.argmax(logits, axis=-1).astype(self.dtype), None

    def _verify_target(
        self,
        verify_input: mx.array,
        *,
        want_greedy_argmax: bool,
    ) -> tuple[list[mx.array], Optional[mx.array], Optional[mx.array], Any]:
        verify_dflash = getattr(self.model, "verify_dflash", None) or getattr(
            self.model, "_heylook_verify_dflash", None
        )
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

        out, tx = dflash_verify(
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
        from .speculative_verify import _speculative_walk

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

        reply_row_mask = None
        if self.phase_session is not None and bool(getattr(self.sampler, "_heylook_uses_xtc", False)):
            draft_list = [int(tok) for tok in proposals[0].tolist()] if n_draft > 0 else []
            reply_row_mask = mx.array(
                self.phase_session.reply_mask_for_draft(draft_list), dtype=mx.bool_
            )[:, None]

        return verify_speculative_round(
            logits_2d,
            proposals,
            q_probs,
            sampler=self.sampler,
            proxy_sampler=self.proxy_sampler,
            greedy=self.greedy,
            penalty_processors=self.penalty_processors,
            gen_history=self.gen_history,
            positioned=self.positioned,
            use_block_verify=self._use_block_verify,
            budget=budget,
            base_position=base_position,
            reply_row_mask=reply_row_mask,
        )

    def step(
        self,
        budget: int,
        position: int,
        *,
        stop_tokens: set[int],
        thinking_budget_criteria: Any = None,
    ) -> SpeculativeStepResult:
        from .speculative_verify import _record_speculative_round

        if budget <= 0:
            raise ValueError("DFlashSession.step requires positive token budget")

        block_size = min(self.block_size, budget)

        if self.rope_deltas is not None:
            self.model._rope_deltas = self.rope_deltas

        tx = None
        try:
            prev_bonus = int(self.bonus)
            if block_size <= 1:
                proposals = mx.zeros((1, 0), dtype=self.dtype)
                q_probs = None
                verify_input = mx.array([[prev_bonus]], dtype=self.dtype)
            else:
                use_xtc_phase = self.phase_session is not None and bool(
                    getattr(self.sampler, "_heylook_uses_xtc", False)
                )
                if use_xtc_phase:
                    self.sampler._heylook_reply_row_mask = mx.array(
                        [[not self.phase_session.in_thinking]], dtype=mx.bool_
                    )
                try:
                    proposals, q_probs = self.rng.draft_tokens(
                        self._draft_block, prev_bonus, block_size
                    )
                finally:
                    if use_xtc_phase:
                        self.sampler._heylook_reply_row_mask = None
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

            accepted, round_tokens = _apply_thinking_budget_single(
                accepted, round_tokens, thinking_budget_criteria
            )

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


_DRAFTER_TARGET_REF_ATTRS = (
    "embed_tokens",
    "lm_head",
    "argmax_from_hidden",
    "_input_embed",
    "_lm_head_fn",
    "_fused_context_kv_weight",
    "_fused_context_kv",
)


def detach_drafter_target_refs(draft: Any) -> None:
    """Clear target-bound references from a loaded drafter before model unload."""
    if draft is None:
        return
    drafter = draft[0] if isinstance(draft, tuple) and draft else draft
    if drafter is None:
        return
    targets = [drafter]
    inner = getattr(drafter, "model", None)
    if inner is not None and inner is not drafter:
        targets.append(inner)
    for obj in targets:
        for attr in _DRAFTER_TARGET_REF_ATTRS:
            if hasattr(obj, attr):
                try:
                    setattr(obj, attr, None)
                except Exception:
                    pass


__all__ = [
    "DFlashPrefiller",
    "DFlashSession",
    "PATCH_QWEN4_DFLASH_TARGET",
    "bind_dflash_target",
    "detach_drafter_target_refs",
    "dflash_b1_supported",
    "maybe_quantize_dflash_drafter",
]
