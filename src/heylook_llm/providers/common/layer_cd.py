"""Layer Contrastive Decoding (DoLa) for native MLX transformer models.

Owned MLX runtime specialization (VISION.md principle 6): captures one premature
upper-middle layer's hidden state during the normal forward pass via
``capture_layer_ids``, projects only the final token through the model's readout
head, and contrasts final-layer vs premature-layer logits using top-2 margin
adaptive-alpha contrast with an ``alpha`` plausibility floor.

Zero extra transformer layers are executed and all KV / recurrent caches
remain bit-identical to native decode, so cross-request prefix caching
(``PrefixCacheStore`` / APC) stays intact when ``layer_contrast`` is toggled
on or off mid-conversation.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

from .thinking_phase import (
    ThinkingPhaseSession,
    make_phase_session,
    make_phase_session_from_template,
)

DEFAULT_LAYER_CONTRAST_ALPHA: float = 0.05
DEFAULT_LAYER_CONTRAST_DEPTH: float = 0.75
MIN_LAYER_CONTRAST_LAYERS: int = 4

# Native MLX model_type families whose forward pass supports ``capture_layer_ids``.
SUPPORTED_LAYER_CONTRAST_MODEL_TYPES: frozenset[str] = frozenset({
    "qwen4",
    "qwen4_text",
    "qwen4_exp",
    "qwen4_exp_text",
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "gemma4",
    "gemma4_text",
    "muse_glimmer",
    "muse_glimmer_text",
})


def collect_control_token_ids(processor: Any = None, lm: Any = None) -> frozenset[int]:
    """Derive special/control token IDs that contrastive decoding must not alter.

    Contrasting structural control tokens (such as channel markers or EOS)
    distorts turn-ending probabilities when final and premature layers disagree
    on stopping.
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
    alpha: float = DEFAULT_LAYER_CONTRAST_ALPHA,
    exempt_token_ids: Iterable[int] | None = None,
    exempt_mask: Any = None,
) -> Any:
    """Apply top-2 margin adaptive contrastive decoding with plausibility floor.

    Preserves native ``z_final`` logits on exempt control tokens while still
    applying the ``alpha`` plausibility floor.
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


def _never() -> bool:
    return False


def default_ref_layer_index(
    num_layers: int,
    depth: float = DEFAULT_LAYER_CONTRAST_DEPTH,
) -> int:
    """Return the default 0-based premature layer index for DoLa contrast."""
    return max(0, min(num_layers - 2, int(round(num_layers * depth)) - 1))


def _resolve_default_ref_layer(
    lm: Any,
    num_layers: int,
    depth: float = DEFAULT_LAYER_CONTRAST_DEPTH,
) -> int:
    """Pick the default premature layer, snapping hybrid models onto full/QSA attention.

    On hybrid linear/attention architectures (Qwen4 GDN+QSA, Qwen3.5 GDN+FA) whose
    inner layers declare ``is_linear``, landing on a linear recurrent layer produces
    a weaker contrast baseline than tapping the nearest non-linear attention layer
    (e.g. L27 instead of L29 on 40-layer Qwen4). Pure-attention models keep ``base``.
    """
    base = default_ref_layer_index(num_layers, depth)
    inner_layers = getattr(getattr(lm, "model", None), "layers", None)
    if inner_layers is None:
        return base
    try:
        if len(inner_layers) != num_layers:
            return base
    except TypeError:
        return base
    if getattr(inner_layers[base], "is_linear", None) is not True:
        return base
    non_linear = [
        idx for idx in range(num_layers - 1)
        if getattr(inner_layers[idx], "is_linear", None) is False
    ]
    if not non_linear:
        return base
    return min(non_linear, key=lambda idx: (abs(idx - base), idx))


def resolve_ref_layer(model: Any, ref_layer: int | None = None) -> int | None:
    """Resolve the 0-based premature layer index used by DoLa for ``model`` or ``lm``."""
    lm = getattr(model, "language_model", model)
    if lm is None:
        return None
    num_layers = _resolve_layer_count(lm)
    if num_layers is None or num_layers < MIN_LAYER_CONTRAST_LAYERS:
        return None
    if ref_layer is None:
        return _resolve_default_ref_layer(lm, num_layers)
    return max(0, min(num_layers - 2, int(ref_layer)))


def _config_file_stamp(model_path: str) -> tuple[int | None, int | None]:
    try:
        st = (Path(model_path) / "config.json").stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (None, None)


@lru_cache(maxsize=64)
def _checkpoint_supports_layer_contrast_cached(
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
        str(b.get("model_type") or "") in SUPPORTED_LAYER_CONTRAST_MODEL_TYPES
        for b in blocks
    )
    if not matched_type:
        return False

    for b in blocks:
        n_layers = b.get("num_hidden_layers")
        if (
            isinstance(n_layers, int)
            and not isinstance(n_layers, bool)
            and n_layers >= MIN_LAYER_CONTRAST_LAYERS
        ):
            return True
    return False


def checkpoint_supports_layer_contrast(model_path: str | Path | None) -> bool:
    """True when the checkpoint on disk supports DoLa ``layer_contrast``.

    Pure stdlib (no MLX import) so ``capabilities.py`` and ``mlx_describe.py``
    can answer for unloaded models and in Metal-free test environments.
    """
    if not model_path:
        return False
    resolved = str(Path(str(model_path)).expanduser())
    return _checkpoint_supports_layer_contrast_cached(
        resolved, _config_file_stamp(resolved)
    )


def _resolve_layer_count(lm: Any) -> int | None:
    for owner in (getattr(lm, "config", None), getattr(lm, "args", None)):
        n = getattr(owner, "num_hidden_layers", None) if owner is not None else None
        if isinstance(n, int) and not isinstance(n, bool) and n > 0:
            return n
    text_model = getattr(lm, "model", None)
    inner_layers = getattr(text_model, "layers", None) if text_model is not None else None
    if inner_layers is not None:
        try:
            n = len(inner_layers)
            if n > 0:
                return n
        except TypeError:
            pass
    return None


def _callable_accepts_capture_layer_ids(fn: Any) -> bool:
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "capture_layer_ids" in sig.parameters


def _supports_capture_layer_ids(lm: Any) -> bool:
    text_model = getattr(lm, "model", None)
    return _callable_accepts_capture_layer_ids(
        getattr(lm, "__call__", None)
    ) or _callable_accepts_capture_layer_ids(
        getattr(text_model, "__call__", None) if text_model is not None else None
    )


def _has_logits_projector(lm: Any) -> bool:
    if callable(getattr(lm, "logits_from_hidden", None)):
        return True
    if callable(getattr(lm, "lm_head", None)):
        return True
    text_model = getattr(lm, "model", None)
    embed = getattr(text_model, "embed_tokens", None) if text_model is not None else None
    if callable(getattr(embed, "as_linear", None)):
        return True
    if callable(getattr(lm, "_logits_from_norm", None)):
        return True
    return False


def model_supports_layer_contrast(model: Any) -> bool:
    """Runtime surface guard for DoLa ``layer_contrast`` on a loaded MLX model."""
    if model is None:
        return False
    lm = getattr(model, "language_model", model)
    if lm is None or getattr(lm, "model", None) is None:
        return False
    num_layers = _resolve_layer_count(lm)
    if num_layers is None or num_layers < MIN_LAYER_CONTRAST_LAYERS:
        return False
    if not _supports_capture_layer_ids(lm):
        return False
    if not _has_logits_projector(lm):
        return False
    return True


def _project_captured_hidden(mx: Any, lm: Any, h_ref: Any) -> Any:
    """Project the last token of a captured premature layer hidden state to logits.

    Prefers ``lm.logits_from_hidden(normed_h)`` when the model exposes it so
    architecture-specific readout scaling (e.g. Muse Glimmer's
    ``output_multiplier`` and Gemma 4 / Muse softcapping) stays bit-identical to
    the final-layer readout.
    """
    h_last = h_ref[:, -1:, :] if getattr(h_ref, "ndim", 0) >= 3 else h_ref[-1:]
    text_model = lm.model
    norm_fn = (
        getattr(text_model, "norm", None)
        or getattr(text_model, "embedding_norm", None)
        or getattr(text_model, "norm_f", None)
    )
    if callable(norm_fn):
        h_last = norm_fn(h_last)

    logits_from_hidden = getattr(lm, "logits_from_hidden", None)
    if callable(logits_from_hidden):
        return logits_from_hidden(h_last)

    lm_head = getattr(lm, "lm_head", None)
    if callable(lm_head):
        z_ref = lm_head(h_last)
    else:
        embed = getattr(text_model, "embed_tokens", None)
        as_linear = getattr(embed, "as_linear", None) if embed is not None else None
        if callable(as_linear):
            z_ref = as_linear(h_last)
        else:
            z_ref = lm._logits_from_norm(h_last)

    out_mult = (
        getattr(lm, "output_multiplier", None)
        or getattr(getattr(lm, "args", None), "output_multiplier", None)
        or getattr(getattr(lm, "config", None), "output_multiplier", None)
    )
    if isinstance(out_mult, (int, float)) and not isinstance(out_mult, bool) and float(out_mult) != 1.0:
        z_ref = z_ref * float(out_mult)

    softcap = (
        getattr(lm, "final_logit_softcapping", None)
        or getattr(getattr(lm, "config", None), "final_logit_softcapping", None)
        or getattr(getattr(lm, "args", None), "final_logit_softcapping", None)
    )
    if isinstance(softcap, (int, float)) and not isinstance(softcap, bool) and softcap > 0:
        sc = float(softcap)
        z_ref = sc * mx.tanh(z_ref.astype(mx.float32) / sc)
    return z_ref


def _call_with_layer_capture(lm: Any, ref_layer: int, call_kwargs: dict[str, Any]) -> Any:
    """Invoke ``lm`` with ``capture_layer_ids=[ref_layer]``.

    On Qwen3.5 / Qwen4 checkpoints, ``T == 1`` decode normally routes through
    ``_batch_invariant_decode`` which ignores ``capture_layer_ids``. Temporarily
    shadowing ``_supports_batch_invariant_decode`` on the instance inside a
    ``try ... finally`` routes cleanly through ``lm.model(..., capture_layer_ids)``
    while preserving all MRoPE / ``position_ids`` / ``rope_deltas`` logic.
    """
    if not callable(getattr(lm, "_batch_invariant_decode", None)):
        return lm(capture_layer_ids=[ref_layer], **call_kwargs)

    had_own = "_supports_batch_invariant_decode" in getattr(lm, "__dict__", {})
    prev_own = lm.__dict__.get("_supports_batch_invariant_decode") if had_own else None
    lm._supports_batch_invariant_decode = _never
    try:
        return lm(capture_layer_ids=[ref_layer], **call_kwargs)
    finally:
        if had_own:
            lm._supports_batch_invariant_decode = prev_own
        else:
            lm.__dict__.pop("_supports_batch_invariant_decode", None)


def forward_layer_contrast(
    lm: Any,
    inputs: Any = None,
    *,
    inputs_embeds: Any = None,
    cache: Any = None,
    strength: float,
    alpha: float = DEFAULT_LAYER_CONTRAST_ALPHA,
    ref_layer: int | None = None,
    exempt_token_ids: Iterable[int] | None = None,
    _exempt_mask: Any = None,
    in_thinking: bool = False,
    skip_logits: bool = False,
    return_hidden: bool = False,
    return_shared_kv: bool = False,
    capture_layer_ids: Any = None,
    speculative_verify: bool = False,
    **kwargs: Any,
) -> Any:
    """Single transformer forward with final-layer vs premature-layer DoLa contrast.

    When ``in_thinking`` is True (model is inside an open ``<think>...</think>``
    or channel reasoning span), DoLa is an exact zero-overhead passthrough so
    internal chain-of-thought reasoning stays unperturbed and fast single-token
    decode paths (e.g. ``_batch_invariant_decode``) run natively until thinking
    closes.
    """
    ref_tensor = inputs_embeds if inputs_embeds is not None else inputs
    batch_size = (
        int(ref_tensor.shape[0])
        if hasattr(ref_tensor, "shape") and len(ref_tensor.shape) > 0
        else 1
    )
    logits_to_keep = kwargs.get("logits_to_keep")
    if (
        in_thinking
        or skip_logits
        or kwargs.get("n_to_process") is not None
        or (isinstance(logits_to_keep, int) and logits_to_keep > 1)
        or batch_size > 1
        or strength <= 0.0
        or speculative_verify
        or capture_layer_ids is not None
        or return_hidden
        or not model_supports_layer_contrast(lm)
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
    from heylook_llm.models._primitives.protocol import LanguageModelOutput

    target_ref = resolve_ref_layer(lm, ref_layer=ref_layer)
    assert target_ref is not None

    call_kwargs: dict[str, Any] = {
        "inputs": inputs,
        "inputs_embeds": inputs_embeds,
        "cache": cache,
        **kwargs,
    }
    if return_shared_kv:
        call_kwargs["return_shared_kv"] = True

    output = _call_with_layer_capture(lm, target_ref, call_kwargs)
    out_logits = getattr(output, "logits", None)
    out_hidden = getattr(output, "hidden_states", None)
    if out_logits is None or not out_hidden:
        return output

    z_final = out_logits[:, -1:, :]
    z_ref = _project_captured_hidden(mx, lm, out_hidden[0])
    logits = apply_adaptive_alpha_contrast(
        mx,
        z_final,
        z_ref,
        strength=strength,
        alpha=alpha,
        exempt_token_ids=exempt_token_ids,
        exempt_mask=_exempt_mask,
    )
    return LanguageModelOutput(
        logits=logits,
        hidden_states=None,
        shared_kv_states=getattr(output, "shared_kv_states", None),
    )


class _LayerContrastProxy:
    """Non-mutating per-request proxy wrapping a loaded ``language_model``."""

    def __init__(
        self,
        lm: Any,
        *,
        strength: float,
        alpha: float = DEFAULT_LAYER_CONTRAST_ALPHA,
        ref_layer: int | None = None,
        exempt_token_ids: Iterable[int] | None = None,
        in_thinking_fn: Callable[[], bool] | None = None,
    ):
        self._lm = lm
        self._strength = float(strength)
        self._alpha = float(alpha)
        self._ref_layer = ref_layer
        self._in_thinking_fn = in_thinking_fn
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
        in_thinking = bool(self._in_thinking_fn()) if self._in_thinking_fn is not None else False
        exempt_mask = None
        if not in_thinking:
            # Prefer TextConfig (`lm.args` or nested `lm.config.text_config`) before
            # outer VLM `lm.config`, whose default `vocab_size` can differ from the
            # actual LM head width.
            outer_cfg = getattr(self._lm, "config", None)
            cfg = (
                getattr(self._lm, "args", None)
                or getattr(outer_cfg, "text_config", None)
                or outer_cfg
            )
            vocab = getattr(cfg, "unpadded_vocab_size", None) or getattr(cfg, "vocab_size", None)
            exempt_mask = (
                self._get_exempt_mask(int(vocab))
                if isinstance(vocab, int) and vocab > 0 and self._exempt_token_ids
                else None
            )
        return forward_layer_contrast(
            self._lm,
            inputs=inputs,
            inputs_embeds=inputs_embeds,
            cache=cache,
            strength=self._strength,
            alpha=self._alpha,
            ref_layer=self._ref_layer,
            exempt_token_ids=self._exempt_token_ids,
            _exempt_mask=exempt_mask,
            in_thinking=in_thinking,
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
    alpha: float = DEFAULT_LAYER_CONTRAST_ALPHA,
    ref_layer: int | None = None,
    processor: Any = None,
    exempt_token_ids: Iterable[int] | None = None,
    in_thinking_fn: Callable[[], bool] | None = None,
) -> Any:
    """Return a non-mutating DoLa layer-contrast proxy when ``strength > 0``, else ``lm`` unchanged."""
    if strength is None or float(strength) <= 0.0:
        return lm
    exempt = (
        frozenset(int(t) for t in exempt_token_ids)
        if exempt_token_ids is not None
        else collect_control_token_ids(processor=processor, lm=lm)
    )
    return _LayerContrastProxy(
        lm,
        strength=float(strength),
        alpha=alpha,
        ref_layer=ref_layer,
        exempt_token_ids=exempt,
        in_thinking_fn=in_thinking_fn,
    )


__all__ = [
    "DEFAULT_LAYER_CONTRAST_ALPHA",
    "DEFAULT_LAYER_CONTRAST_DEPTH",
    "MIN_LAYER_CONTRAST_LAYERS",
    "SUPPORTED_LAYER_CONTRAST_MODEL_TYPES",
    "ThinkingPhaseSession",
    "_LayerContrastProxy",
    "_build_exempt_mask",
    "_project_captured_hidden",
    "_resolve_default_ref_layer",
    "apply_adaptive_alpha_contrast",
    "checkpoint_supports_layer_contrast",
    "collect_control_token_ids",
    "default_ref_layer_index",
    "forward_layer_contrast",
    "make_phase_session",
    "make_phase_session_from_template",
    "model_supports_layer_contrast",
    "resolve_ref_layer",
    "wrap_language_model",
]
