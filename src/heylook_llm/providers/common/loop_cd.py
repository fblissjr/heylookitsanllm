"""Loop Contrastive Decoding (LoopCD) for looped-transformer MLX models.

Owned MLX runtime specialization (VISION.md principle 6, sibling to
``gemma4_runtime.py``): contrasts the final loop pass against the prior pass
(pass R vs pass R-1, e.g. pass 3 vs pass 2 on Inkling-2-Mini) after the
sparse-MoE coda layers so voice, formatting, and reasoning sharpen without
re-training or mutating upstream ``mlx_vlm`` classes.

Shared-KV design (APC-compatible, zero extra prefill compute):
  The reference pass (R-1) runs through the coda layers against the live
  pass-R coda caches inside a ``SpeculativeCacheTransaction`` that aborts
  immediately after materializing ``href``. That leaves the main KV and
  ``ShortConv`` caches bit-identical to native pass R, so cross-request
  prefix caching (``PrefixCacheStore`` / APC) stays intact even when
  ``loop_contrast`` is toggled on or off mid-conversation.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

# Architectures whose internal looped forward layout matches this runtime.
# Capabilities gate on this set so `/v1/models` never advertises loop_contrast
# on an architecture whose forward contract we do not yet support.
SUPPORTED_LOOP_MODEL_TYPES: frozenset[str] = frozenset({
    "inkling2_loop",
    "inkling2_loop_text",
})

# Default contrast formulation behind the single public `loop_contrast` knob.
# Supported modes:
#   - "adaptive_alpha": Eq. 4 top-2 margin adaptive LoopCD-Logits + alpha=0.05
#     plausibility floor (winner in Exp 8 bakeoff: 0 foreign/garble leaks,
#     zero thinking starvation up to 1.0, strongest voice/DSL adherence).
#   - "post_coda": fixed post-coda pre-RMSNorm contrast (1 lm_head).
DEFAULT_LOOP_CONTRAST_MODE: str = "adaptive_alpha"
DEFAULT_LOOP_CONTRAST_ALPHA: float = 0.05


def _config_file_stamp(model_path: str) -> tuple[int | None, int | None]:
    try:
        st = (Path(model_path) / "config.json").stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (None, None)


@lru_cache(maxsize=64)
def _checkpoint_supports_loop_contrast_cached(
    model_path: str, _stamp: tuple[int | None, int | None]
) -> bool:
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False

    blocks = [data] + [
        b for b in (data.get("text_config"), data.get("language_config"))
        if isinstance(b, dict)
    ]
    matched_type = any(
        str(b.get("model_type") or "") in SUPPORTED_LOOP_MODEL_TYPES
        for b in blocks
    )
    if not matched_type:
        return False

    for b in blocks:
        loop_cfg = b.get("loop_config")
        if not isinstance(loop_cfg, dict):
            continue
        num_passes = loop_cfg.get("num_passes")
        core_start = loop_cfg.get("core_start")
        core_end = loop_cfg.get("core_end")
        if (
            isinstance(num_passes, int)
            and not isinstance(num_passes, bool)
            and num_passes > 1
            and isinstance(core_start, int)
            and isinstance(core_end, int)
            and 0 <= core_start < core_end
        ):
            return True
    return False


def checkpoint_supports_loop_contrast(model_path: str | Path | None) -> bool:
    """True when the checkpoint on disk is a supported looped MLX model.

    Pure stdlib (no MLX import) so ``capabilities.py`` and ``mlx_describe.py``
    can answer for unloaded models and in Metal-free test environments.
    """
    if not model_path:
        return False
    resolved = str(Path(str(model_path)).expanduser())
    return _checkpoint_supports_loop_contrast_cached(
        resolved, _config_file_stamp(resolved)
    )


def model_supports_loop_contrast(model: Any) -> bool:
    """True when the loaded MLX model exposes the looped forward surface we need.

    Acts as the runtime surface guard (VISION.md principle 6): if an upstream
    ``mlx_vlm`` refactor renames ``loop``, ``layer_indices``, ``message_queries``,
    ``final_input``, ``norm``, or ``_logits_from_norm``, this returns False
    rather than crashing mid-decode or silently misbehaving.
    """
    if model is None:
        return False
    lm = getattr(model, "language_model", model)
    text_model = getattr(lm, "model", None)
    if text_model is None:
        return False
    loop = getattr(text_model, "loop", None)
    if loop is None:
        return False
    num_passes = getattr(loop, "num_passes", None)
    core_start = getattr(loop, "core_start", None)
    core_end = getattr(loop, "core_end", None)
    if not (
        isinstance(num_passes, int)
        and not isinstance(num_passes, bool)
        and num_passes > 1
        and isinstance(core_start, int)
        and isinstance(core_end, int)
        and 0 <= core_start < core_end
    ):
        return False

    cfg = getattr(lm, "config", None)
    num_layers = getattr(cfg, "num_hidden_layers", None)
    if not isinstance(num_layers, int) or core_end > num_layers:
        return False

    required_text = ("embed", "layers", "layer_indices", "message_queries", "final_input", "norm")
    if any(getattr(text_model, attr, None) is None for attr in required_text):
        return False
    if not callable(getattr(lm, "_logits_from_norm", None)):
        return False
    return True


def collect_control_token_ids(processor: Any = None, lm: Any = None) -> frozenset[int]:
    """Derive special/control token IDs that LoopCD must not contrast.

    Contrasting structural control tokens (such as ``<|end_message|>``,
    ``<|content_text|>``, or EOS) distorts ``ThinkExit`` and turn-ending
    probabilities when pass R and pass R-1 disagree on stopping.
    """
    ids: set[int] = set()
    tok = getattr(processor, "tokenizer", processor) if processor is not None else None
    if tok is not None:
        all_special = getattr(tok, "all_special_ids", None)
        if isinstance(all_special, (list, tuple, set, frozenset)):
            for tid in all_special:
                if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                    ids.add(tid)
        added = getattr(tok, "added_tokens_decoder", None)
        if isinstance(added, dict):
            for tid_key, entry in added.items():
                is_special = (
                    getattr(entry, "special", False)
                    if not isinstance(entry, dict)
                    else bool(entry.get("special", False))
                )
                if not is_special:
                    continue
                try:
                    tid = int(tid_key)
                except (TypeError, ValueError):
                    continue
                if tid >= 0:
                    ids.add(tid)
    if lm is not None:
        for cfg in (getattr(lm, "args", None), getattr(lm, "config", None)):
            eos = getattr(cfg, "eos_token_id", None) if cfg is not None else None
            if isinstance(eos, int) and not isinstance(eos, bool) and eos >= 0:
                ids.add(eos)
            elif isinstance(eos, (list, tuple, set, frozenset)):
                for tid in eos:
                    if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                        ids.add(tid)
    return frozenset(ids)


def _build_exempt_mask(mx: Any, vocab: int, exempt_token_ids: Iterable[int] | None) -> Any | None:
    """Return a 1-D bool mask over ``[0, vocab)`` for control tokens, or None."""
    if not exempt_token_ids or vocab <= 0:
        return None
    valid = sorted({int(t) for t in exempt_token_ids if 0 <= int(t) < vocab})
    if not valid:
        return None
    lo, hi = valid[0], valid[-1]
    if hi - lo + 1 == len(valid):
        # Fast contiguous-range path (e.g. Inkling special block 199998..200057).
        idx = mx.arange(vocab)
        return (idx >= lo) & (idx <= hi)
    flags = [False] * vocab
    for tid in valid:
        flags[tid] = True
    return mx.array(flags, dtype=mx.bool_)


def apply_adaptive_alpha_contrast(
    mx: Any,
    z_final: Any,
    z_ref: Any,
    *,
    strength: float,
    alpha: float = DEFAULT_LOOP_CONTRAST_ALPHA,
    exempt_token_ids: Iterable[int] | None = None,
    exempt_mask: Any = None,
) -> Any:
    """Apply top-2 margin adaptive contrastive decoding with plausibility floor.

    Shared by :mod:`loop_cd` (pass R vs pass R-1) and :mod:`layer_cd` (final
    layer vs premature layer). Preserves native ``z_final`` logits on exempt
    control tokens while still applying the ``alpha`` plausibility floor.
    """
    z_final = z_final.astype(mx.float32)
    z_ref = z_ref.astype(mx.float32)
    probs = mx.softmax(z_final, axis=-1)
    top2 = mx.topk(probs, k=2, axis=-1)
    margin = mx.max(top2, axis=-1, keepdims=True) - mx.min(top2, axis=-1, keepdims=True)
    w_eff = float(strength) * (1.0 - margin)
    z_cd = z_final + w_eff * (z_final - z_ref)
    vocab_dim = int(z_final.shape[-1])
    if (
        (exempt_mask is None or int(exempt_mask.shape[-1]) != vocab_dim)
        and exempt_token_ids
    ):
        exempt_mask = _build_exempt_mask(mx, vocab_dim, exempt_token_ids)
    if exempt_mask is not None and int(exempt_mask.shape[-1]) == vocab_dim:
        z_cd = mx.where(exempt_mask, z_final, z_cd)
    max_p = mx.max(probs, axis=-1, keepdims=True)
    mask = probs >= (float(alpha) * max_p)
    return mx.where(mask, z_cd, mx.array(-1e9, dtype=mx.float32))


def _run_coda_pre_norm(lm: Any, x_in: Any, blocks_in: list[Any], coda_caches: Any) -> Any:
    """Run coda layers ``[core_end .. num_hidden_layers)`` + ``final_input``, before RMSNorm."""
    text_model = lm.model
    loop = text_model.loop
    num_layers = lm.config.num_hidden_layers
    x = x_in
    blocks = list(blocks_in)
    for offset, index in enumerate(range(loop.core_end, num_layers)):
        c = coda_caches[offset] if coda_caches is not None else None
        x = text_model.layers[index](x, blocks, c, None, speculative_verify=False)
    return text_model.final_input(blocks, x)[..., 0, :]


def forward_loop_contrast(
    lm: Any,
    inputs: Any = None,
    *,
    inputs_embeds: Any = None,
    cache: Any = None,
    strength: float,
    mode: str = DEFAULT_LOOP_CONTRAST_MODE,
    alpha: float = DEFAULT_LOOP_CONTRAST_ALPHA,
    ref_pass_offset: int = 1,
    exempt_token_ids: Iterable[int] | None = None,
    _exempt_mask: Any = None,
    skip_logits: bool = False,
    return_hidden: bool = False,
    return_shared_kv: bool = False,
    capture_layer_ids: Any = None,
    speculative_verify: bool = False,
    **kwargs: Any,
) -> Any:
    """Single looped-transformer forward with pass R vs pass R-1 contrast."""
    ref_tensor = inputs_embeds if inputs_embeds is not None else inputs
    batch_size = int(ref_tensor.shape[0]) if hasattr(ref_tensor, "shape") and len(ref_tensor.shape) > 0 else 1
    logits_to_keep = kwargs.get("logits_to_keep")
    # BatchGenerator's PromptBatch.step passes `n_to_process` on intermediate
    # prefill chunks whose logits are discarded (it never passes skip_logits).
    # Also fall through on multi-row batches or multi-position logit requests.
    if (
        skip_logits
        or kwargs.get("n_to_process") is not None
        or (isinstance(logits_to_keep, int) and logits_to_keep > 1)
        or batch_size > 1
        or strength <= 0.0
        or speculative_verify
        or capture_layer_ids is not None
        or not model_supports_loop_contrast(lm)
    ):
        return lm(
            inputs=inputs,
            inputs_embeds=inputs_embeds,
            cache=cache,
            return_hidden=return_hidden,
            return_shared_kv=return_shared_kv,
            skip_logits=skip_logits,
            capture_layer_ids=capture_layer_ids,
            speculative_verify=speculative_verify,
            **kwargs,
        )

    import mlx.core as mx
    from . import mlx_vlm_adapter

    LanguageModelOutput = mlx_vlm_adapter.language_model_output_class()
    start_speculative_cache = mlx_vlm_adapter.start_speculative_cache

    text_model = lm.model
    loop = text_model.loop
    layer_indices = text_model.layer_indices
    num_passes = loop.num_passes
    ref_pass = max(1, num_passes - ref_pass_offset)
    core_len = loop.core_end - loop.core_start
    epilogue_visit = loop.core_start + num_passes * core_len

    x = text_model.embed(inputs) if inputs_embeds is None else inputs_embeds
    seq_len = int(x.shape[1])
    blocks: list[Any] = []
    bank = None
    prelude = None
    prelude_blocks: list[Any] = []
    ref_state: tuple[Any, list[Any]] | None = None
    href = None
    current_pass = 0

    if cache and len(cache) != len(layer_indices):
        raise ValueError(
            "Looped model requires a separate cache for every layer visit"
        )

    for visit, index in enumerate(layer_indices):
        if index == loop.core_start:
            if visit == index:
                prelude, prelude_blocks = x, blocks.copy()
                current_pass = 1
            else:
                if current_pass == ref_pass:
                    ref_state = (x, blocks.copy())
                states = mx.stack([*blocks[len(prelude_blocks) + 1 :], x], axis=-2)
                bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                x, blocks = prelude, prelude_blocks.copy()
                current_pass += 1

        if visit == epilogue_visit and ref_state is not None:
            ref_x, ref_blocks = ref_state
            if cache:
                coda_caches = cache[epilogue_visit:]
                # Evaluate href INSIDE the transaction before abort() rolls back
                # the coda caches, so buffers stay valid across cache implementations.
                with start_speculative_cache(coda_caches, seq_len):
                    href = _run_coda_pre_norm(lm, ref_x, ref_blocks, coda_caches)
                    mx.eval(href)
            else:
                href = _run_coda_pre_norm(lm, ref_x, ref_blocks, None)

        messages = None
        if bank is not None and index < loop.core_end:
            query = text_model.message_queries[index - loop.core_start]
            scores = (query @ bank.swapaxes(-1, -2)) * x.shape[-1] ** -0.5
            messages = mx.softmax(scores, axis=-1) @ bank

        x = text_model.layers[index](
            x,
            blocks,
            cache[visit] if cache else None,
            messages,
            speculative_verify=False,
        )

    h3 = text_model.final_input(blocks, x)[..., 0, :]
    h3_last = h3[:, -1:, :].astype(mx.float32)

    if href is None:
        normed = text_model.norm(h3_last).astype(x.dtype)
        logits = lm._logits_from_norm(normed)
    elif mode == "post_coda":
        hr_last = href[:, -1:, :].astype(mx.float32)
        h_ext = h3_last + float(strength) * (h3_last - hr_last)
        normed = text_model.norm(h_ext).astype(x.dtype)
        logits = lm._logits_from_norm(normed)
    elif mode == "adaptive_alpha":
        hr_last = href[:, -1:, :].astype(mx.float32)
        # Batch pass-R and pass-(R-1) hidden states into ONE lm_head call (T=2
        # stays inside Inkling's fast cached-FP32 projection path B*T <= 15),
        # streaming the ~2 GB unembedding matrix once per decode token instead
        # of twice.
        h_both = mx.concatenate([h3_last, hr_last], axis=1)
        z_both = lm._logits_from_norm(text_model.norm(h_both).astype(x.dtype)).astype(mx.float32)
        z3 = z_both[:, :1, :]
        zr = z_both[:, 1:, :]
        logits = apply_adaptive_alpha_contrast(
            mx,
            z3,
            zr,
            strength=strength,
            alpha=alpha,
            exempt_token_ids=exempt_token_ids,
            exempt_mask=_exempt_mask,
        )
    else:
        raise ValueError(f"Unsupported loop contrast mode: {mode!r}")

    return LanguageModelOutput(
        logits=logits,
        hidden_states=[h3] if return_hidden else None,
        shared_kv_states={} if return_shared_kv else None,
    )


class _LoopContrastProxy:
    """Non-mutating per-request proxy wrapping a loaded ``language_model``.

    Forwards every attribute lookup (``make_cache``, ``config``, ``model``,
    ``chunked_prefill_policy``, etc.) to the underlying model while routing
    ``__call__`` through :func:`forward_loop_contrast`.
    """

    def __init__(
        self,
        lm: Any,
        *,
        strength: float,
        mode: str = DEFAULT_LOOP_CONTRAST_MODE,
        alpha: float = DEFAULT_LOOP_CONTRAST_ALPHA,
        exempt_token_ids: Iterable[int] | None = None,
    ):
        self._lm = lm
        self._strength = float(strength)
        self._mode = mode
        self._alpha = float(alpha)
        self._exempt_token_ids: frozenset[int] = (
            frozenset(int(t) for t in exempt_token_ids)
            if exempt_token_ids is not None
            else collect_control_token_ids(lm=lm)
        )
        self._exempt_mask_cache: tuple[int, Any] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lm, name)

    def _get_exempt_mask(self, vocab: int) -> Any | None:
        if not self._exempt_token_ids:
            return None
        cached = self._exempt_mask_cache
        if cached is not None and cached[0] == vocab:
            return cached[1]
        import mlx.core as mx

        mask = _build_exempt_mask(mx, vocab, self._exempt_token_ids)
        self._exempt_mask_cache = (vocab, mask)
        return mask

    def __call__(
        self,
        inputs: Any = None,
        inputs_embeds: Any = None,
        cache: Any = None,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        skip_logits: bool = False,
        capture_layer_ids: Any = None,
        speculative_verify: bool = False,
        **kwargs: Any,
    ) -> Any:
        cfg = getattr(self._lm, "config", None)
        vocab = getattr(cfg, "unpadded_vocab_size", None) or getattr(cfg, "vocab_size", None)
        exempt_mask = (
            self._get_exempt_mask(int(vocab))
            if isinstance(vocab, int) and vocab > 0 and self._exempt_token_ids
            else None
        )
        return forward_loop_contrast(
            self._lm,
            inputs=inputs,
            inputs_embeds=inputs_embeds,
            cache=cache,
            strength=self._strength,
            mode=self._mode,
            alpha=self._alpha,
            exempt_token_ids=self._exempt_token_ids,
            _exempt_mask=exempt_mask,
            skip_logits=skip_logits,
            return_hidden=return_hidden,
            return_shared_kv=return_shared_kv,
            capture_layer_ids=capture_layer_ids,
            speculative_verify=speculative_verify,
            **kwargs,
        )


def wrap_language_model(
    lm: Any,
    *,
    strength: float | None,
    mode: str = DEFAULT_LOOP_CONTRAST_MODE,
    alpha: float = DEFAULT_LOOP_CONTRAST_ALPHA,
    processor: Any = None,
    exempt_token_ids: Iterable[int] | None = None,
) -> Any:
    """Return a non-mutating LoopCD proxy when ``strength > 0``, else ``lm`` unchanged."""
    if strength is None or float(strength) <= 0.0:
        return lm
    exempt = (
        frozenset(int(t) for t in exempt_token_ids)
        if exempt_token_ids is not None
        else collect_control_token_ids(processor=processor, lm=lm)
    )
    return _LoopContrastProxy(
        lm,
        strength=float(strength),
        mode=mode,
        alpha=alpha,
        exempt_token_ids=exempt,
    )
