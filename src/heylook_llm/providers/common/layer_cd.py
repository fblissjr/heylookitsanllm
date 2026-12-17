"""Layer Contrastive Decoding (DoLa) for non-looped MLX transformer models.

Owned MLX runtime specialization (VISION.md principle 6, sibling to
``loop_cd.py``): captures one premature upper-middle layer's hidden state
during the normal forward pass via ``capture_layer_ids``, projects only the
final token through the model's readout head, and contrasts final-layer vs
premature-layer logits using the shared top-2 margin adaptive-alpha formula
from :mod:`loop_cd`.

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

from .loop_cd import (
    DEFAULT_LOOP_CONTRAST_ALPHA,
    _build_exempt_mask,
    apply_adaptive_alpha_contrast,
    checkpoint_supports_loop_contrast,
    collect_control_token_ids,
    model_supports_loop_contrast,
)

DEFAULT_LAYER_CONTRAST_ALPHA: float = DEFAULT_LOOP_CONTRAST_ALPHA
DEFAULT_LAYER_CONTRAST_DEPTH: float = 0.75
MIN_LAYER_CONTRAST_LAYERS: int = 4

# Verified capture_layer_ids-capable mlx-vlm model_type families.
# Looped checkpoints (e.g. inkling2_loop) are excluded in favor of loop_contrast.
SUPPORTED_LAYER_CONTRAST_MODEL_TYPES: frozenset[str] = frozenset({
    "qwen4",
    "qwen4_text",
    "qwen4_exp",
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen3",
    "qwen3_moe",
    "gemma4",
    "gemma4_text",
    "gemma4_unified",
    "llama",
    "deepseek_v4",
    "deepseek_v41",
    "glm_moe_dsa",
    "mistral3",
    "mistral4",
    "mistral_large4",
    "mistral_large4_text",
    "lfm2",
    "lfm2_vl",
    "lfm2-vl",
    "nemotron_h",
    "nemotron_h_nano_omni",
    "kimi_k3",
    "kimi_linear",
    "minimax_m3",
    "minimax_m3_vl",
    "muse_glimmer",
    "muse_glimmer_text",
    "laguna",
    "minicpm5_moe",
    "ricursive",
    "inkling2",
    "inkling2_text",
})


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
    if checkpoint_supports_loop_contrast(model_path):
        return False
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
    if model is None or model_supports_loop_contrast(model):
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
    """Project the last token of a captured premature layer hidden state to logits."""
    h_last = h_ref[:, -1:, :] if getattr(h_ref, "ndim", 0) >= 3 else h_ref[-1:]
    text_model = lm.model
    norm_fn = (
        getattr(text_model, "norm", None)
        or getattr(text_model, "embedding_norm", None)
        or getattr(text_model, "norm_f", None)
    )
    if callable(norm_fn):
        h_last = norm_fn(h_last)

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
    from . import mlx_vlm_adapter

    LanguageModelOutput = mlx_vlm_adapter.language_model_output_class()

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


class ThinkingPhaseSession:
    """Per-request thinking phase tracker for reasoning-bypass decoding controls."""

    def __init__(
        self,
        *,
        enabled: bool,
        starts_inside_thinking: bool,
        think_open_id: int | None,
        think_close_id: int | None,
        parser: Any = None,
        decode_fn: Callable[[list[int]], str] | None = None,
        requires_thought_channel: bool = False,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.starts_inside_thinking: bool = bool(starts_inside_thinking)
        self._parser: Any = parser
        self._decode_fn: Callable[[list[int]], str] | None = decode_fn
        self._requires_thought_channel: bool = bool(requires_thought_channel)
        self._awaiting_channel: bool = False
        if parser is not None and decode_fn is not None:
            self.in_thinking: bool = bool(
                enabled and getattr(parser, "in_thinking", starts_inside_thinking)
            )
        else:
            self.in_thinking = bool(enabled and starts_inside_thinking)
        self.phase: str = "prefill"
        self.think_open_id: int | None = (
            int(think_open_id) if isinstance(think_open_id, int) else None
        )
        self.think_close_id: int | None = (
            int(think_close_id) if isinstance(think_close_id, int) else None
        )

    def finish_prefill(self, first_tok: int | None = None) -> None:
        """Transition from prompt prefill into decode and observe ``first_tok``."""
        self.phase = "decode"
        if first_tok is not None:
            self.observe_token(first_tok)

    def observe_token(self, tok: int) -> None:
        """Update ``in_thinking`` after a generated token is committed."""
        if not self.enabled:
            return
        tok_i = int(tok)
        if self._parser is not None and self._decode_fn is not None:
            try:
                piece = self._decode_fn([tok_i])
            except Exception:
                piece = ""
            if isinstance(piece, str) and piece:
                self._parser.process_chunk(piece, token_id=tok_i)
            self.in_thinking = bool(getattr(self._parser, "in_thinking", self.in_thinking))
            return
        if self._awaiting_channel:
            self._awaiting_channel = False
            piece = ""
            if self._decode_fn is not None:
                try:
                    raw = self._decode_fn([tok_i])
                    piece = raw.strip().lower() if isinstance(raw, str) else ""
                except Exception:
                    piece = ""
            if piece == "thought" or piece.startswith("thought"):
                self.in_thinking = True
            elif self.think_open_id is not None and tok_i == self.think_open_id:
                self._awaiting_channel = True
            return
        if self.in_thinking:
            if self.think_close_id is not None and tok_i == self.think_close_id:
                self.in_thinking = False
        elif self.think_open_id is not None and tok_i == self.think_open_id:
            if self._requires_thought_channel:
                self._awaiting_channel = True
            else:
                self.in_thinking = True

    def observe_tokens(self, toks: Iterable[int]) -> None:
        """Observe a sequence of committed tokens in emission order."""
        if not self.enabled:
            return
        for tok in toks:
            self.observe_token(tok)


def make_phase_session(criteria: Any) -> ThinkingPhaseSession:
    """Build a standalone per-request thinking phase tracker from ``criteria``."""
    if criteria is None:
        return ThinkingPhaseSession(
            enabled=False,
            starts_inside_thinking=False,
            think_open_id=None,
            think_close_id=None,
        )
    decode_fn = getattr(criteria, "_decode_fn", None)
    return ThinkingPhaseSession(
        enabled=bool(getattr(criteria, "enable_thinking", True)),
        starts_inside_thinking=bool(getattr(criteria, "in_thinking", False)),
        think_open_id=getattr(criteria, "thinking_start_token_id", None),
        think_close_id=getattr(criteria, "thinking_end_token_id", None),
        decode_fn=decode_fn if callable(decode_fn) else None,
        requires_thought_channel=bool(getattr(criteria, "_requires_thought_channel", False)),
    )


def make_phase_session_from_template(
    template_info: Any,
    tokenizer: Any,
    *,
    thinking_enabled: bool,
    continuing: bool = False,
    resumes_thinking: bool = False,
    post_tool_response: bool = False,
) -> ThinkingPhaseSession | None:
    """Build a parser-driven ``ThinkingPhaseSession`` for channel-hop models (Muse, Inkling 2, Harmony)."""
    if template_info is None or tokenizer is None:
        return None
    always_channel_reasoning = bool(
        getattr(template_info, "has_recipient_channel_structure", False)
        or getattr(template_info, "has_harmony_structure", False)
    )
    if not thinking_enabled and not always_channel_reasoning:
        return None
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        return None
    from heylook_llm.reasoning_parser import select_reasoning_parser as build_reasoning_parser, starts_inside_thinking

    parser = build_reasoning_parser(
        template_info,
        thinking_enabled=thinking_enabled,
        continuing=continuing,
        resumes_thinking=resumes_thinking,
        post_tool_response=post_tool_response,
        strip_specials=False,
    )
    if not hasattr(parser, "in_thinking"):
        return None
    initial = starts_inside_thinking(
        template_info,
        thinking_enabled=thinking_enabled,
        continuing=continuing,
        resumes_thinking=resumes_thinking,
        post_tool_response=post_tool_response,
    )
    return ThinkingPhaseSession(
        enabled=True,
        starts_inside_thinking=initial,
        think_open_id=None,
        think_close_id=None,
        parser=parser,
        decode_fn=decode_fn,
    )
