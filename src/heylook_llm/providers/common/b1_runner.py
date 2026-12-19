"""Single-row (B=1) MLX execution engine backed by Heylook's CoW prefix cache."""

from __future__ import annotations

import logging
import time
from typing import Any, Generator, Iterable, Optional

import mlx.core as mx

from ..base import CacheReport, GenerationChunk, InvalidGenerationRequest, SpecReport
from .dflash_runtime import (
    DFlashPrefiller,
    DFlashSession,
    dflash_b1_supported,
)
from .prefix_cache import (
    PrefixCacheStore,
    cache_has_recurrent,
    cache_layout_supported,
    capture_rotating_fallbacks_before_evict,
)
from .speculative_session import (
    SpeculativeSession,
    StatefulDrafterPrefiller,
    _SessionSamplerProxy,
    is_stateful_drafter,
)

_DEFAULT_PREFILL_STEP_SIZE = 1024
_INTERIOR_STRIDE_TOKENS = 1024
_INTERIOR_MAX_CAPTURES = 4


def _is_mock_or_none(obj: Any) -> bool:
    return obj is None or "unittest.mock" in type(obj).__module__


def _make_model_cache(lm: Any) -> list[Any]:
    """Create a fresh per-layer cache list for ``lm``."""
    make_cache = getattr(lm, "make_cache", None)
    if callable(make_cache):
        return list(make_cache())
    layers = getattr(lm, "layers", None)
    if layers is not None:
        if getattr(lm, "_heylook_native_model", False):
            from heylook_llm.models._primitives.caches import KVCache

            return [KVCache() for _ in range(len(layers))]
        from . import mlx_vlm_adapter

        KVCache = mlx_vlm_adapter.kv_cache_class()
        return [KVCache() for _ in range(len(layers))]
    raise ValueError("language_model exposes neither make_cache() nor layers")


def model_prefix_cache_supported(model: Any) -> bool:
    """True when ``model``'s cache layout supports CoW ``PrefixCacheStore`` snapshots."""
    if _is_mock_or_none(model):
        return False
    lm = getattr(model, "language_model", None)
    if _is_mock_or_none(lm):
        return False
    cached_ok = getattr(lm, "_heylook_b1_layout_ok", None)
    if cached_ok is None:
        has_rec = False
        try:
            sample = _make_model_cache(lm)
            cached_ok = bool(sample) and cache_layout_supported(sample)
            if cached_ok:
                has_rec = cache_has_recurrent(sample)
        except Exception:  # noqa: BLE001 - conservative fallback on unusual model caches
            cached_ok = False
        try:
            lm._heylook_b1_layout_ok = cached_ok
            lm._heylook_b1_has_recurrent = has_rec
        except Exception:  # noqa: BLE001
            pass
    return bool(cached_ok)


def b1_runner_blocker(
    *,
    model: Any,
    apc_manager: Any = None,
    draft: Any = None,
) -> Optional[str]:
    """Reason this request cannot run on ``b1_runner``, or ``None`` when eligible."""
    del apc_manager
    if draft is not None:
        if not isinstance(draft, tuple) or len(draft) < 2:
            return f"unsupported drafter ({type(draft).__name__})"
        kind = draft[1]
        if kind == "dflash":
            if not dflash_b1_supported(model, draft[0]):
                return "unsupported DFlash drafter"
        elif kind != "mtp":
            return f"unsupported drafter kind ({kind})"
    if _is_mock_or_none(model):
        return "no loaded model"
    lm = getattr(model, "language_model", None)
    if _is_mock_or_none(lm):
        return "no language_model"
    if not callable(getattr(lm, "make_cache", None)) and getattr(lm, "layers", None) is None:
        return "language_model exposes neither make_cache() nor layers"
    return None


def can_use_b1_runner(
    *,
    model: Any,
    apc_manager: Any = None,
    draft: Any = None,
) -> bool:
    """True when this request can execute on ``b1_runner``."""
    return (
        b1_runner_blocker(
            model=model,
            apc_manager=apc_manager,
            draft=draft,
        )
        is None
    )


def model_has_recurrent_cache(model: Any) -> bool:
    """True when ``model.language_model`` cache contains recurrent ``ArraysCache`` layers."""
    lm = getattr(model, "language_model", None)
    if _is_mock_or_none(lm):
        return False
    cached = getattr(lm, "_heylook_b1_has_recurrent", None)
    if isinstance(cached, bool):
        return cached
    try:
        has_rec = cache_has_recurrent(_make_model_cache(lm))
    except Exception:  # noqa: BLE001
        return False
    try:
        lm._heylook_b1_has_recurrent = has_rec
    except Exception:  # noqa: BLE001
        pass
    return has_rec


def get_or_create_b1_cache(apc_manager: Any) -> Optional[PrefixCacheStore]:
    """Return the model-scoped CoW :class:`PrefixCacheStore`."""
    if apc_manager is None:
        return None
    if isinstance(apc_manager, PrefixCacheStore):
        return apc_manager
    store = getattr(apc_manager, "_heylook_b1_cache", None)
    if store is None:
        from . import vlm_engine as _ve

        max_entries = int(
            getattr(apc_manager, "checkpoint_entries", 0) or _ve.APC_CHECKPOINT_ENTRIES
        )
        store = PrefixCacheStore(
            memory_max_bytes=int(getattr(apc_manager, "memory_max_bytes", 0) or 0),
            max_entries=max_entries,
            memory_reserve_bytes=int(
                getattr(apc_manager, "memory_reserve_bytes", 0) or 0
            ),
        )
        apc_manager._heylook_b1_cache = store
    return store


def _generation_stream():
    from .mlx_stream import generation_stream

    return generation_stream


def _resolve_draft_block_size(
    draft_model: Any,
    draft_block_size: Optional[int],
    *,
    default: int = 5,
) -> int:
    """Resolve runtime draft block size matching mlx-vlm's _dflash_block_total.

    Explicit draft_block_size wins; otherwise honor config.runtime_block_size
    (clamped to config.block_size), then draft_model.default_runtime_block_size
    (e.g. 4 on Qwen4ExpMTPDraftModel whose config.block_size is 2), else
    config.block_size (or ``default``).
    """
    if draft_block_size is not None:
        return int(draft_block_size)
    cfg = getattr(draft_model, "config", None)
    configured = int(getattr(cfg, "block_size", default) or default)
    runtime = getattr(cfg, "runtime_block_size", None)
    if runtime is not None:
        return min(configured, max(1, int(runtime)))
    default_runtime = getattr(draft_model, "default_runtime_block_size", None)
    if default_runtime is not None:
        return max(1, int(default_runtime))
    return configured


def _buffer_rotating_size(draft_model: Any, draft_block_size: Optional[int]) -> int:
    if draft_model is None:
        return 256
    cfg = getattr(draft_model, "config", None)
    configured = int(getattr(cfg, "block_size", draft_block_size or 1) or 1)
    requested = _resolve_draft_block_size(draft_model, draft_block_size, default=1)
    raw = max(256, max(configured, requested) * 8)
    aligned = ((raw + 255) // 256) * 256
    return min(512, aligned)


def _should_use_buffered_rotating(lm: Any, *, drafting: bool) -> bool:
    if drafting:
        return True
    if getattr(lm, "_heylook_prefers_buffered_rotating", False):
        return True
    from . import gemma4_vision as _gv

    return (
        _gv.mlx_sdpa_supports_window_size()
        and getattr(
            getattr(getattr(lm, "model", None), "_make_masks", None),
            "__func__",
            None,
        )
        is _gv.gemma4_make_masks
    )


def _ensure_buffered_rotating_caches(prompt_cache: list[Any], buffer_size: int) -> None:
    from heylook_llm.models._primitives.caches import (
        BufferedRotatingKVCache as NativeBufferedRotatingKVCache,
        CacheList as NativeCacheList,
        RotatingKVCache as NativeRotatingKVCache,
    )
    from . import mlx_vlm_adapter

    _, UpRotating, UpBuffered, _, UpCacheList = mlx_vlm_adapter.cache_classes()

    def _convert(entry: Any) -> Any:
        t = type(entry)
        if t is UpCacheList or t is NativeCacheList:
            entry.caches = tuple(_convert(ch) for ch in entry.caches)
            return entry
        if t is UpBuffered or t is NativeBufferedRotatingKVCache:
            entry.buffer_size = max(int(entry.buffer_size), buffer_size)
            return entry
        if t is NativeRotatingKVCache and int(getattr(entry, "keep", 0) or 0) == 0:
            if entry.keys is None:
                return NativeBufferedRotatingKVCache(
                    entry.max_size, keep=0, buffer_size=buffer_size
                )
            return NativeBufferedRotatingKVCache.from_cache(
                entry, buffer_size=buffer_size
            )
        if t is UpRotating and int(getattr(entry, "keep", 0) or 0) == 0:
            if entry.keys is None:
                return UpBuffered(
                    entry.max_size, keep=0, buffer_size=buffer_size
                )
            return UpBuffered.from_cache(entry, buffer_size=buffer_size)
        return entry

    for idx, entry in enumerate(prompt_cache):
        prompt_cache[idx] = _convert(entry)


_SEQUENCE_ALIGNED_PROMPT_KWARGS = frozenset(
    {
        "attention_mask",
        "decoder_inputs_embeds",
        "deepstack_visual_embeds",
        "visual_pos_masks",
        "per_layer_inputs",
        "full_text_row_masked_out_mask",
        "position_ids",
        "pos_hw",
        "mm_token_type_ids",
        "token_type_ids",
    }
)


def _is_mrope_position_ids_prompt_kwarg(key: str, v: mx.array) -> bool:
    return key == "position_ids" and v.ndim == 3 and v.shape[0] == 3


def _is_sequence_aligned_prompt_kwarg(
    key: str, v: mx.array, sequence_length: int
) -> bool:
    if key not in _SEQUENCE_ALIGNED_PROMPT_KWARGS:
        return False
    if _is_mrope_position_ids_prompt_kwarg(key, v):
        return int(v.shape[2]) == sequence_length
    return v.ndim >= 2 and int(v.shape[1]) == sequence_length


def _slice_sequence_aligned_prompt_kwarg(
    key: str, v: mx.array, start: Optional[int] = None, stop: Optional[int] = None
) -> mx.array:
    sequence_axis = 2 if _is_mrope_position_ids_prompt_kwarg(key, v) else 1
    slices = [slice(None)] * v.ndim
    slices[sequence_axis] = slice(start, stop)
    return v[tuple(slices)]


def _slice_prompt_kwargs(
    kwargs: dict[str, Any],
    *,
    full_len: int,
    start: Optional[int] = None,
    stop: Optional[int] = None,
) -> dict[str, Any]:
    if not kwargs:
        return {}
    out = {}
    for k, v in kwargs.items():
        if isinstance(v, mx.array) and _is_sequence_aligned_prompt_kwarg(
            k, v, full_len
        ):
            out[k] = _slice_sequence_aligned_prompt_kwarg(k, v, start=start, stop=stop)
        else:
            out[k] = v
    return out


def _sample_next_token(
    logits: mx.array,
    sampler: Any,
    *,
    greedy: bool,
    active_processors: list,
    context_tokens: list[int],
    position: int,
) -> mx.array:
    if logits.ndim == 1:
        logits = logits[None, :]
    if active_processors:
        ctx_arr = mx.array(context_tokens)
        for proc in active_processors:
            logits = proc(ctx_arr, logits)

    if (
        greedy
        and not active_processors
        and (sampler is None or getattr(sampler, "_heylook_greedy", False))
    ):
        return mx.argmax(logits, axis=-1).reshape(1)

    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    if sampler is None:
        return mx.argmax(logprobs, axis=-1).reshape(1)
    sample_target = getattr(sampler, "sample_target", None)
    if callable(sample_target):
        tok = sample_target(logprobs, row_ids=[0], positions=[position])
        return tok.reshape(1)
    return sampler(logprobs).reshape(1)


def _extract_rope_deltas(lm: Any, prompt_kwargs: dict[str, Any]) -> Optional[mx.array]:
    rd = (prompt_kwargs or {}).get("rope_deltas")
    if isinstance(rd, mx.array):
        if rd.ndim == 0:
            return rd.reshape(1, 1)
        if rd.ndim == 1:
            return rd[:, None]
        return rd
    lm_rd = getattr(lm, "_rope_deltas", None)
    if isinstance(lm_rd, mx.array):
        if lm_rd.ndim == 0:
            return lm_rd.reshape(1, 1)
        if lm_rd.ndim == 1:
            return lm_rd[:, None]
        return lm_rd
    return None


def _rope_deltas_for_prefix(
    lm: Any,
    prompt_kwargs: dict[str, Any],
    prefix_len: int,
    full_len: int,
) -> Optional[mx.array]:
    """Return exact mRoPE ``rope_deltas`` for ``prompt[:prefix_len]``.

    When an intermediate checkpoint precedes a later image in the same request,
    storing the full prompt's ``rope_deltas`` would corrupt a later text-only
    continuation that restores that earlier checkpoint. Deriving the delta from
    ``position_ids[:, :, :prefix_len]`` keeps every checkpoint self-consistent.
    """
    if prefix_len >= full_len:
        return _extract_rope_deltas(lm, prompt_kwargs)
    pos_ids = (prompt_kwargs or {}).get("position_ids")
    if (
        isinstance(pos_ids, mx.array)
        and pos_ids.ndim == 3
        and int(pos_ids.shape[-1]) >= prefix_len > 0
    ):
        rd_ref = _extract_rope_deltas(lm, prompt_kwargs)
        dtype = rd_ref.dtype if isinstance(rd_ref, mx.array) else pos_ids.dtype
        max_pos = mx.max(pos_ids[:, :, : int(prefix_len)])
        return (max_pos + 1 - int(prefix_len)).astype(dtype).reshape(1, 1)
    return _extract_rope_deltas(lm, prompt_kwargs)


def _min_rotating_window(prompt_cache: Any) -> Optional[int]:
    """Smallest ``max_size`` across any rotating KV layer, or ``None`` if all layers are unbounded."""
    if not prompt_cache:
        return None
    smallest: Optional[int] = None
    for layer in prompt_cache:
        sublayers = getattr(layer, "caches", None)
        leaves = sublayers if isinstance(sublayers, (list, tuple)) else (layer,)
        for leaf in leaves:
            ms = getattr(leaf, "max_size", None)
            if isinstance(ms, int) and ms > 0:
                smallest = ms if smallest is None else min(smallest, ms)
    return smallest


def _plan_chunk_stops(
    *,
    cached: int,
    total_len: int,
    step_size: Optional[int],
    boundaries: Iterable[int],
    adjust_fn,
    has_recurrent: bool = False,
    apc_manager: Any = None,
    salt_plan: Any = None,
    min_rotating_window: Optional[int] = None,
    trimmable_at_end: bool = False,
) -> tuple[list[int], set[int]]:
    """Return sorted chunk end positions strictly in ``(cached, total_len)`` and snapshot stops."""
    min_tokens = (
        int(getattr(apc_manager, "exact_cache_min_tokens", 16) or 16)
        if apc_manager is not None
        else 0
    )
    if has_recurrent:
        if total_len <= cached + 1:
            return [], set()
        from . import vlm_engine as _ve

        interval = int(
            getattr(
                apc_manager,
                "checkpoint_interval_tokens",
                _ve.APC_CHECKPOINT_INTERVAL_TOKENS,
            )
            or _ve.APC_CHECKPOINT_INTERVAL_TOKENS
        )
        rem_len = total_len - cached
        if rem_len <= interval and (
            step_size is None or step_size <= 0 or rem_len <= step_size
        ):
            # Short recurrent suffixes (<= one checkpoint interval) still keep
            # explicit boundaries (system end, media delimiters), while skipping
            # periodic interval snaps that add an extra full forward + eval sync
            # right before the N-1 and N snapshots.
            snap_stops: set[int] = set()
            for b in boundaries:
                if cached < b < total_len - 1:
                    adj = adjust_fn(int(b)) if adjust_fn is not None else int(b)
                    if cached < adj < total_len - 1 and adj >= min_tokens:
                        snap_stops.add(adj)
            return sorted(snap_stops), snap_stops
        block_size = int(getattr(apc_manager, "block_size", 16) or 16)
        min_tokens = int(getattr(apc_manager, "exact_cache_min_tokens", 16) or 16)
        planned = _ve.capture_lengths(
            total_len - 1,
            interval=interval,
            block_size=block_size,
            captures=_ve.APC_CHECKPOINT_CAPTURES,
            min_tokens=min_tokens,
            boundaries=boundaries,
            adjust=adjust_fn or (lambda m: m),
            interior_stride=_ve.APC_INTERIOR_STRIDE_TOKENS,
            interior_max=_ve.APC_INTERIOR_MAX_CAPTURES,
        )
        snap_stops = {p for p in planned if cached < p < total_len - 1}
        stops = set(snap_stops)
        if step_size is not None and step_size > 0 and (total_len - cached) > step_size:
            pos = cached + step_size
            while pos < total_len:
                step_pos = pos
                if adjust_fn is not None:
                    adj = adjust_fn(pos)
                    if not (cached < adj < total_len):
                        pos += step_size
                        continue
                    step_pos = adj
                stops.add(step_pos)
                if step_pos == total_len - 1 and (
                    adjust_fn is None or adjust_fn(step_pos) == step_pos
                ):
                    snap_stops.add(step_pos)
                pos = max(pos, step_pos) + step_size
        return sorted(stops), snap_stops

    # When every layer remains trimmable back to 0 at ``total_len`` (pure KVCache
    # or rotating KV cache that has not yet evicted past its window), the end-of-
    # prefill store already trims in O(1) to any boundary with the same media salt.
    # Splitting short prompts into tiny sub-chunks only adds extra forward passes,
    # blocking eval syncs, and BF16 tiling drift.
    end_salt = (
        salt_plan.salt_for_len(total_len)
        if salt_plan is not None and hasattr(salt_plan, "salt_for_len")
        else None
    )
    can_trim_all = trimmable_at_end and (
        min_rotating_window is None or total_len <= min_rotating_window
    )
    snap_stops: set[int] = set()
    for b in boundaries:
        if cached < b < total_len:
            adj = adjust_fn(int(b)) if adjust_fn is not None else int(b)
            if not (cached < adj < total_len) or adj < min_tokens:
                continue
            if can_trim_all:
                if end_salt is None or salt_plan.salt_for_len(adj) == end_salt:
                    continue
            snap_stops.add(adj)

    if step_size is None or step_size <= 0 or (total_len - cached) <= step_size:
        return sorted(snap_stops), snap_stops

    stops = set(snap_stops)
    pos = cached + step_size
    while pos < total_len:
        step_pos = pos
        if adjust_fn is not None:
            adj = adjust_fn(pos)
            if not (cached < adj < total_len):
                pos += step_size
                continue
            step_pos = adj
        stops.add(step_pos)
        pos = max(pos, step_pos) + step_size

    span = total_len - cached
    stride = _INTERIOR_STRIDE_TOKENS
    while stride > 0 and (span - 1) // stride > _INTERIOR_MAX_CAPTURES:
        stride *= 2
    if stride > 0:
        p = ((cached // stride) + 1) * stride
        while p < total_len:
            adj = adjust_fn(p) if adjust_fn is not None else p
            if cached < adj < total_len:
                stops.add(adj)
                snap_stops.add(adj)
            p += stride

    return sorted(stops), snap_stops


def _uniform_cache_offset(prompt_cache: list[Any]) -> Optional[int]:
    from heylook_llm.models._primitives.caches import CacheList as NativeCacheList
    from . import mlx_vlm_adapter

    _, _, _, _, CacheList = mlx_vlm_adapter.cache_classes()

    offsets: list[int] = []

    def _visit(entry: Any) -> bool:
        if type(entry) is CacheList or type(entry) is NativeCacheList:
            return all(_visit(ch) for ch in entry.caches)
        off = getattr(entry, "offset", None)
        if isinstance(off, int):
            offsets.append(off)
        return True

    if not all(_visit(c) for c in prompt_cache) or not offsets:
        return None
    first = offsets[0]
    return first if all(o == first for o in offsets) else None


def _collect_stop_tokens(stop_tokens: Iterable[int], model: Any, lm: Any) -> set[int]:
    """Union caller stop tokens with model/LM config EOS ids (matching BatchGenerator)."""
    out = {int(t) for t in stop_tokens}
    configs = (
        getattr(model, "config", None),
        getattr(lm, "config", None),
        getattr(getattr(model, "config", None), "text_config", None),
        getattr(getattr(model, "config", None), "language_config", None),
    )
    for cfg in configs:
        if cfg is None or _is_mock_or_none(cfg):
            continue
        raw = getattr(cfg, "eos_token_id", None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            out.add(int(raw))
        elif isinstance(raw, (list, tuple, set, frozenset)):
            for item in raw:
                if isinstance(item, int) and not isinstance(item, bool):
                    out.add(int(item))
    return out


def _apply_forced_budget_check(criteria: Any, tok: int) -> Optional[int]:
    if criteria is None:
        return None
    criteria(tok)
    pop = getattr(criteria, "pop_forced_token_id", None)
    if callable(pop):
        return pop()
    return None


def _track_end_thinking_criteria(end_crit: Any, tok: int) -> None:
    if end_crit is None:
        return
    observe = getattr(end_crit, "observe_standby_token", None)
    if callable(observe):
        observe(tok)
        return
    if (
        not getattr(end_crit, "in_thinking", False)
        and getattr(end_crit, "thinking_start_token_id", None) is not None
        and tok == end_crit.thinking_start_token_id
    ):
        end_crit.in_thinking = True
    elif (
        getattr(end_crit, "in_thinking", False)
        and tok == getattr(end_crit, "thinking_end_token_id", None)
    ):
        end_crit.in_thinking = False


def generate_b1(
    *,
    model,
    processor,
    apc_manager,
    input_ids: mx.array,
    raw_inputs: dict,
    sampler,
    embed_extras: Optional[dict] = None,
    detokenizer=None,
    processors: list,
    stop_tokens: Iterable[int],
    max_tokens: int,
    greedy: bool = False,
    abort_event=None,
    continuing: bool = False,
    context_length: Optional[int] = None,
    prefill_step_size: Optional[int] = None,
    model_id: Optional[str] = None,
    reset_peak: bool = True,
    thinking_budget=None,
    end_thinking_criteria=None,
    shared_prefixes: Iterable[list[int]] = (),
    draft=None,
    draft_block_size: Optional[int] = None,
    draft_max_context: Optional[int] = None,
    loop_contrast: Optional[float] = None,
    layer_contrast: Optional[float] = None,
    template_info: Any = None,
    thinking_enabled: Optional[bool] = None,
    resumes_thinking: bool = False,
    post_tool_response: bool = False,
    cache_prompt: Optional[bool] = None,
) -> Generator[GenerationChunk, None, None]:
    """Single-row MLX generation path using zero-copy CoW prefix reuse."""
    from . import layer_cd as _layer_cd
    from . import loop_cd as _loop_cd
    from . import vlm_engine as _ve
    from .generation_core import generated_only

    prompt_list = [int(t) for t in input_ids.squeeze(0).tolist()]
    n = len(prompt_list)
    if context_length and n > context_length:
        raise InvalidGenerationRequest(
            f"Prompt is {n} tokens; {model_id or 'this model'} has a "
            f"context of {context_length} tokens. Shorten the conversation or the "
            f"system prompt."
        )

    lm = model.language_model
    phase_session: Any = None
    decode_lm = _loop_cd.wrap_language_model(
        lm, strength=loop_contrast, processor=processor
    )
    decode_lm = _layer_cd.wrap_language_model(
        decode_lm,
        strength=layer_contrast,
        processor=processor,
        in_thinking_fn=lambda: bool(
            phase_session is not None
            and phase_session.in_thinking
            and (
                thinking_budget is None
                or bool(getattr(thinking_budget, "in_thinking", True))
            )
        ),
    )
    stop = _collect_stop_tokens(stop_tokens, model, lm)
    if reset_peak:
        mx.reset_peak_memory()
    started = time.perf_counter()

    data = {
        k: v
        for k, v in raw_inputs.items()
        if k not in ("input_ids", "pixel_values", "attention_mask")
    }
    active = generated_only(processors) or []
    drafting = False
    draft_blocked: Optional[str] = None
    if draft is not None:
        blocker_info = _ve.drafting_blocker_info(
            active,
            draft_kind=draft[1],
            prompt_tokens=n,
            draft_max_context=draft_max_context,
            loop_contrast=loop_contrast,
            layer_contrast=layer_contrast,
            b1_dflash_penalties=True,
            pipeline_parallel=bool(
                getattr(getattr(model, "_pipeline_assignment", None), "world_size", 1) > 1
            ),
        )
        if blocker_info is None:
            drafting = True
        else:
            draft_blocked, blocker = blocker_info
            logging.debug(f"{model_id}: not drafting this request: {blocker}")

    raw_procs: list[Any] = []
    mtp_gen_tokens: Optional[list[int]] = None
    eff_greedy = greedy
    if drafting and active:
        mtp_gen_tokens = []
        raw_procs = [getattr(p, "_heylook_raw_processor", p) for p in active]
        eff_greedy = False

    cache_bypassed = cache_prompt is False
    cache_unsupported_reason: Optional[str] = None
    b1_cache = None if cache_bypassed else get_or_create_b1_cache(apc_manager)
    if b1_cache is not None and not model_prefix_cache_supported(model):
        b1_cache = None
        cache_unsupported_reason = (
            "model cache layout is not snapshottable by PrefixCacheStore"
        )
    detok = detokenizer
    if detok is None:
        from .lm_detokenizer import NaiveStreamingDetokenizer

        tok = getattr(processor, "tokenizer", processor)
        detok = NaiveStreamingDetokenizer(tok)

    boundaries = _ve.shared_prefix_len(prompt_list, shared_prefixes)
    salt_plan: Optional[_ve.PrefixMediaSalt] = None
    clean_embed_extras = dict(embed_extras or {})
    per_image_keys = clean_embed_extras.pop("_per_image_keys", None)
    per_video_keys = clean_embed_extras.pop("_per_video_keys", None)
    vision_cached_images: Optional[int] = None
    vision_total_images: Optional[int] = None
    vision_feature_hits: Optional[int] = None
    vision_prefix_skipped: Optional[int] = None
    aborted = False
    finish = None
    generated = 0
    accepted = 0
    drafted = 0
    spec_rounds = 0
    spec_block_size: Optional[int] = None
    spec_round_emitted = 0
    spec_full_rounds = 0
    spec_hit_cap_rounds = 0
    accept_hist: dict[int, int] = {}
    lookup_miss_reason: Optional[str] = None
    lookup_best_rej_len = 0
    lookup_best_rej_reason: Optional[str] = None
    prompt_cache: list[Any] = []
    cache_tokens = list(prompt_list)
    cache_aligned = True
    has_media = any(
        raw_inputs.get(k) is not None
        for k in ("pixel_values", "pixel_values_videos", "audio_features", "input_features")
    )
    rope_deltas: Optional[mx.array] = None
    pregen_fallbacks: dict[int, Any] = {}
    has_recurrent = False
    has_uncaptured_rotating = False
    draft_prefiller: Optional[StatefulDrafterPrefiller] = None
    dflash_prefiller: Optional[DFlashPrefiller] = None
    spec_session: Optional[Any] = None
    prefill_cached = 0
    prefill_pos = 0
    snapped_stops: set[int] = set()
    prefill_gen_kwargs: dict[str, Any] = {}

    phase_criteria = thinking_budget or end_thinking_criteria
    usable_phase_criteria = (
        phase_criteria
        if (phase_criteria is not None and not getattr(phase_criteria, "disabled", False))
        else None
    )
    if layer_contrast is not None and float(layer_contrast) > 0.0:
        if usable_phase_criteria is not None:
            phase_session = _layer_cd.make_phase_session(usable_phase_criteria)
        elif template_info is not None:
            tok = getattr(processor, "tokenizer", processor)
            phase_session = _layer_cd.make_phase_session_from_template(
                template_info,
                tok,
                thinking_enabled=bool(thinking_enabled or resumes_thinking),
                continuing=continuing,
                resumes_thinking=resumes_thinking,
                post_tool_response=post_tool_response,
            )
    decoding_rep = _ve.build_decoding_report(
        model=model,
        layer_contrast=layer_contrast,
        loop_contrast=loop_contrast,
        draft_blocked=draft_blocked,
        thinking_loop_guard=getattr(thinking_budget, "loop_guard", None),
    )
    try:
        use_buf_rot = _should_use_buffered_rotating(lm, drafting=drafting)
        buf_size = (
            _buffer_rotating_size(draft[0] if drafting else None, draft_block_size)
            if use_buf_rot
            else 64
        )
        media_ids = _ve.multimodal_token_ids(model, processor)
        suffix_is_text = (
            (lambda m: not any(t in media_ids for t in prompt_list[m:]))
            if media_ids
            else None
        )
        cold = _ve.apc_is_empty(apc_manager) if b1_cache is not None else False

        with mx.stream(_generation_stream()):
            cached = 0
            restored_rd = None
            restored_drafter_layers = None
            restored_drafter_last_hidden = None
            if b1_cache is not None:
                salt_plan = _ve.build_prefix_media_salt(
                    prompt_list,
                    raw_inputs,
                    model,
                    processor,
                    media_ids=media_ids,
                    per_image_keys=per_image_keys,
                    per_video_keys=per_video_keys,
                )
                if salt_plan.allows_media_suffix and salt_plan.spans:
                    start_delims, end_delims = _ve.media_delimiter_token_ids(
                        model, processor
                    )
                    span_bounds = _ve.media_span_boundaries(
                        prompt_list,
                        salt_plan.spans,
                        start_delims,
                        end_delims,
                        max_prefix_tokens=n - 1,
                    )
                    if span_bounds:
                        boundaries = sorted(set(boundaries) | set(span_bounds))
                if max_tokens <= 0 and b1_cache.has_exact(
                    prompt_list, extra_hash=salt_plan.full_salt
                ):
                    raw_media_count = (
                        (len(per_image_keys) if per_image_keys else 0)
                        + (len(per_video_keys) if per_video_keys else 0)
                    )
                    vis_total = (
                        len(salt_plan.spans)
                        if (has_media and salt_plan.spans)
                        else (raw_media_count if (has_media and raw_media_count > 0) else None)
                    )
                    cache_rep = _ve.cache_report(
                        n,
                        n,
                        cold=False,
                        has_media=has_media,
                        memory=None,
                        vision_cached_images=vis_total,
                        vision_total_images=vis_total,
                        vision_feature_hits=0 if vis_total is not None else None,
                        vision_prefix_skipped=vis_total,
                    )
                    yield GenerationChunk(
                        text="",
                        token=None,
                        finish_reason="length",
                        prompt_tokens=n,
                        generation_tokens=0,
                        prompt_tps=0.0,
                        generation_tps=0.0,
                        peak_memory=mx.get_peak_memory() / 1e9,
                        cache=cache_rep,
                        decoding=decoding_rep,
                    )
                    return

                min_reuse = int(getattr(apc_manager, "exact_cache_min_tokens", 0) or 0)
                lookup_res = b1_cache.lookup_full(
                    prompt_list,
                    extra_hash=salt_plan.full_salt,
                    extra_hash_fn=salt_plan if salt_plan.allows_media_suffix else None,
                    min_prefix_tokens=max(0, min_reuse - 1),
                    suffix_is_text_only=(
                        None if salt_plan.allows_media_suffix else suffix_is_text
                    ),
                    boundary_is_valid=(
                        salt_plan.is_valid_boundary if salt_plan.spans else None
                    ),
                    use_buffered_rotating=use_buf_rot,
                    buffer_size=buf_size,
                )
                if lookup_res.layers is not None and lookup_res.matched_tokens > 0:
                    prompt_cache = lookup_res.layers
                    cached = lookup_res.matched_tokens
                    restored_rd = lookup_res.rope_deltas
                    restored_drafter_layers = lookup_res.drafter_layers
                    restored_drafter_last_hidden = lookup_res.drafter_last_hidden
                    lookup_best_rej_len = int(
                        getattr(lookup_res, "best_rejected_len", 0) or 0
                    )
                    lookup_best_rej_reason = getattr(
                        lookup_res, "best_rejected_reason", None
                    )
                else:
                    cached = 0
                    lookup_miss_reason = getattr(lookup_res, "miss_reason", None)
                    lookup_best_rej_len = int(
                        getattr(lookup_res, "best_rejected_len", 0) or 0
                    )
                    lookup_best_rej_reason = getattr(
                        lookup_res, "best_rejected_reason", None
                    )
            if not prompt_cache:
                prompt_cache = _make_model_cache(lm)
                if use_buf_rot:
                    _ensure_buffered_rotating_caches(prompt_cache, buf_size)
                if hasattr(lm, "_rope_deltas"):
                    lm._rope_deltas = None
            elif hasattr(lm, "_rope_deltas"):
                lm._rope_deltas = restored_rd

            has_recurrent = cache_has_recurrent(prompt_cache)
            has_uncaptured_rotating = b1_cache is not None and not has_recurrent
            rem_len = n - cached
            suffix_ids = input_ids[:, cached:]

            gen_kwargs: dict[str, Any] = {}
            rem_kwargs: dict[str, Any] = {}
            suffix_embeds = None
            can_suffix_embed = (
                cached > 0
                and not has_media
                and not data
                and not embed_extras
                and not hasattr(lm, "get_rope_index")
            )
            supports_qwen_suffix_embed = (
                getattr(lm, "_heylook_qwen3_5_suffix_embed", False)
                or getattr(lm, "_heylook_qwen4_suffix_embed", False)
            )
            has_audio_media = any(
                raw_inputs.get(k) is not None
                for k in ("audio_features", "input_features")
            )
            suffix_has_no_media = (
                cached > 0
                and has_media
                and not has_audio_media
                and bool(media_ids)
                and not any(t in media_ids for t in prompt_list[cached:])
            )
            non_rope_media_suffix_only = (
                suffix_has_no_media
                and not hasattr(lm, "get_rope_index")
                and set(data)
                <= {
                    "image_position_ids",
                    "video_position_ids",
                    "image_grid_thw",
                    "video_grid_thw",
                    "pixel_values_videos",
                    "mm_token_type_ids",
                    "token_type_ids",
                    "num_soft_tokens_per_image",
                    "num_frames_per_video",
                }
                and set(clean_embed_extras) <= {"vision_cache", "_image_key", "_video_key"}
            )
            qwen_media_suffix_only = (
                suffix_has_no_media
                and restored_rd is not None
                and set(data)
                <= {
                    "image_grid_thw",
                    "video_grid_thw",
                    "pixel_values_videos",
                    "mm_token_type_ids",
                    "second_per_grid_ts",
                }
                and set(clean_embed_extras) <= {"vision_cache", "_image_key", "_video_key"}
            )
            used_media_suffix_only = False
            if can_suffix_embed or non_rope_media_suffix_only:
                embed = model.get_input_embeddings(suffix_ids, None, mask=None)
                emb_dict = {
                    k: v for k, v in embed.to_dict().items() if v is not None
                }
                if "inputs_embeds" in emb_dict and all(
                    k in ("inputs_embeds", "per_layer_inputs") for k in emb_dict
                ):
                    suffix_embeds = emb_dict.pop("inputs_embeds")
                    rem_kwargs = dict(emb_dict)
                    gen_kwargs = dict(emb_dict)
                    used_media_suffix_only = non_rope_media_suffix_only
            elif (
                cached > 0
                and supports_qwen_suffix_embed
                and getattr(getattr(lm, "model", None), "embed_tokens", None)
                is not None
                and (
                    (not has_media and not data and not embed_extras)
                    or qwen_media_suffix_only
                )
            ):
                suffix_embeds = lm.model.embed_tokens(suffix_ids)
                rd = (
                    restored_rd
                    if restored_rd is not None
                    else mx.zeros((1, 1), dtype=input_ids.dtype)
                )
                rem_kwargs = {"rope_deltas": rd}
                gen_kwargs = {"rope_deltas": rd}
                used_media_suffix_only = qwen_media_suffix_only

            if used_media_suffix_only:
                vis_total = (
                    len(salt_plan.spans)
                    if (salt_plan is not None and salt_plan.spans)
                    else (
                        (len(per_image_keys) if per_image_keys else 0)
                        + (len(per_video_keys) if per_video_keys else 0)
                    )
                )
                if vis_total > 0:
                    vision_cached_images = vis_total
                    vision_total_images = vis_total
                    vision_feature_hits = 0
                    vision_prefix_skipped = vis_total

            if suffix_embeds is None:
                vis_cache = clean_embed_extras.get("vision_cache")
                has_pv_img = raw_inputs.get("pixel_values") is not None
                has_pv_vid = raw_inputs.get("pixel_values_videos") is not None
                vis_hits_before: Optional[int] = None
                if (
                    (has_pv_img or has_pv_vid)
                    and vis_cache is not None
                    and "cached_image_features" not in clean_embed_extras
                ):
                    from .vision_feature_cache import prepare_per_image_vision_features

                    img_spans = (
                        _ve.find_media_spans(
                            prompt_list,
                            _ve.image_token_ids(model, processor) or media_ids,
                        )
                        if has_pv_img
                        else ()
                    )
                    vid_spans = (
                        _ve.find_logical_video_spans(
                            prompt_list,
                            _ve.video_token_ids(model, processor),
                            raw_inputs.get("video_grid_thw"),
                        )
                        or ()
                        if has_pv_vid
                        else ()
                    )
                    resolved_img_keys = per_image_keys
                    if (
                        has_pv_img
                        and not resolved_img_keys
                        and not has_pv_vid
                        and salt_plan is not None
                        and salt_plan.per_image_hashes
                    ):
                        resolved_img_keys = tuple(
                            f"px:{h & ((1 << 64) - 1):016x}"
                            for h in salt_plan.per_image_hashes
                        )
                    resolved_vid_keys = per_video_keys
                    if has_pv_vid and not resolved_vid_keys and vid_spans:
                        vid_hashes = _ve._extract_per_video_hashes(raw_inputs, vid_spans)
                        if vid_hashes:
                            resolved_vid_keys = tuple(
                                f"vpx:{h & ((1 << 64) - 1):016x}"
                                for h in vid_hashes
                            )
                    if resolved_img_keys or resolved_vid_keys:
                        vis_breakdown: dict[str, int] = {}
                        assembled_vis, vis_hits, vis_total = (
                            prepare_per_image_vision_features(
                                model,
                                raw_inputs,
                                vision_cache=vis_cache,
                                per_image_keys=resolved_img_keys or (),
                                per_video_keys=resolved_vid_keys or (),
                                cached_prefix_len=cached,
                                image_spans=img_spans,
                                video_spans=vid_spans,
                                breakdown=vis_breakdown,
                            )
                        )
                        if assembled_vis is not None:
                            clean_embed_extras["cached_image_features"] = assembled_vis
                            vision_cached_images = vis_hits
                            vision_total_images = vis_total
                            vision_feature_hits = vis_breakdown.get("feature_hits", vis_hits)
                            vision_prefix_skipped = vis_breakdown.get("prefix_skipped", 0)
                        elif vis_total > 0 and callable(getattr(vis_cache, "stats", None)):
                            # Fallback VLM where model.get_input_embeddings queries vision_cache itself.
                            vis_hits_before = int(vis_cache.stats().get("hits", 0))
                            vision_total_images = vis_total

                embed = model.get_input_embeddings(
                    input_ids,
                    raw_inputs.get("pixel_values"),
                    mask=raw_inputs.get("attention_mask"),
                    **data,
                    **clean_embed_extras,
                )
                if (
                    vis_hits_before is not None
                    and vis_cache is not None
                    and vision_total_images is not None
                ):
                    delta = int(vis_cache.stats().get("hits", 0)) - vis_hits_before
                    if delta > 0:
                        vision_cached_images = vision_total_images
                        vision_feature_hits = vision_total_images
                        vision_prefix_skipped = 0
                    else:
                        vision_cached_images = 0
                        vision_feature_hits = 0
                        vision_prefix_skipped = 0
                gen_kwargs = {
                    **data,
                    **{k: v for k, v in embed.to_dict().items() if v is not None},
                }
                full_embeds = gen_kwargs.pop("inputs_embeds", None)
                if full_embeds is None:
                    raise ValueError(
                        "get_input_embeddings did not produce inputs_embeds"
                    )
                suffix_embeds = full_embeds[:, cached:, :]
                rem_kwargs = _slice_prompt_kwargs(
                    gen_kwargs, full_len=n, start=cached
                )

            if restored_rd is not None:
                if "rope_deltas" not in gen_kwargs:
                    gen_kwargs["rope_deltas"] = restored_rd
                if "rope_deltas" not in rem_kwargs:
                    rem_kwargs["rope_deltas"] = restored_rd

            spec_prefill_kw: dict[str, Any] = {}
            if drafting:
                from heylook_llm.models._primitives.speculative_ops import (
                    speculative_hidden_state,
                    speculative_prefill_kwargs,
                )

                spec_prefill_kw = speculative_prefill_kwargs(draft[1], draft[0])
                if draft[1] == "dflash":
                    dflash_prefiller = DFlashPrefiller(
                        model,
                        draft[0],
                        cached_len=cached,
                        restored_drafter_layers=restored_drafter_layers,
                    )
                elif is_stateful_drafter(draft[0]):
                    draft_prefiller = StatefulDrafterPrefiller(
                        model,
                        draft[0],
                        token_dtype=input_ids.dtype,
                        greedy=eff_greedy,
                        proxy_sampler=_SessionSamplerProxy(
                            sampler, greedy=eff_greedy
                        ),
                        cached_len=cached,
                        restored_drafter_layers=restored_drafter_layers,
                        restored_last_hidden=restored_drafter_last_hidden,
                    )

            adjust_fn = None
            span_safe_chunking = False
            mm_types_arr = rem_kwargs.get("mm_token_type_ids")
            if mm_types_arr is None:
                mm_types_arr = rem_kwargs.get("token_type_ids")
            mm_visual_spans: tuple[tuple[int, int], ...] = ()
            if (
                isinstance(mm_types_arr, mx.array)
                and mm_types_arr.ndim == 2
                and int(mm_types_arr.shape[1]) == rem_len
            ):
                mm_list = [int(v) for v in mm_types_arr[0].tolist()]
                raw_spans = _ve.find_media_spans(mm_list, (1, 2))
                if raw_spans:
                    mm_visual_spans = tuple((cached + s, cached + e) for s, e in raw_spans)

            if (
                salt_plan is not None
                and salt_plan.allows_media_suffix
                and salt_plan.spans
            ):
                combined_spans = (
                    tuple(sorted(set(salt_plan.spans) | set(mm_visual_spans)))
                    if mm_visual_spans
                    else salt_plan.spans
                )
                adjust_fn = lambda m, _sp=combined_spans: _ve.adjust_prefix_outside_media_spans(
                    m, _sp, max_prefix_tokens=n - 1
                )
                span_safe_chunking = True
            elif mm_visual_spans:
                if b1_cache is not None and media_ids:
                    adjust_fn = lambda m: _ve.adjust_prefix_to_text_suffix_boundary(
                        prompt_list, m, media_ids, max_prefix_tokens=n - 1
                    )
                else:
                    adjust_fn = lambda m, _sp=mm_visual_spans: _ve.adjust_prefix_outside_media_spans(
                        m, _sp, max_prefix_tokens=n - 1
                    )
                span_safe_chunking = True
            elif media_ids:
                adjust_fn = lambda m: _ve.adjust_prefix_to_text_suffix_boundary(
                    prompt_list, m, media_ids, max_prefix_tokens=n - 1
                )
                span_safe_chunking = True

            chunk_policy = getattr(lm, "chunked_prefill_policy", None)
            allow_chunk = True
            if callable(chunk_policy):
                policy_kw = (
                    {**rem_kwargs, **spec_prefill_kw} if drafting else dict(rem_kwargs)
                )
                if span_safe_chunking:
                    policy_kw["_heylook_span_safe_chunking"] = True
                allow_chunk = bool(
                    chunk_policy(
                        input_ids=suffix_ids,
                        inputs_embeds=suffix_embeds,
                        prompt_cache=prompt_cache,
                        draft_model=draft[0] if drafting else None,
                        draft_kind=draft[1] if drafting else None,
                        prefill_kwargs=policy_kw,
                    )
                )
            step_size = (
                (prefill_step_size or _DEFAULT_PREFILL_STEP_SIZE)
                if allow_chunk
                else None
            )

            chunk_stops, snap_stops = _plan_chunk_stops(
                cached=cached,
                total_len=n,
                step_size=step_size,
                boundaries=boundaries,
                adjust_fn=adjust_fn,
                has_recurrent=has_recurrent,
                apc_manager=apc_manager,
                salt_plan=salt_plan,
                min_rotating_window=_min_rotating_window(prompt_cache),
                trimmable_at_end=(not has_recurrent),
            )

            report_progress = getattr(abort_event, "set_prefill_progress", None)
            pos = cached
            prefill_cached = cached
            prefill_pos = cached
            prefill_gen_kwargs = gen_kwargs
            chunk_draft_kw: dict[str, Any] = (
                {"capture_layer_ids": list(dflash_prefiller.target_layer_ids)}
                if dflash_prefiller is not None
                else (
                    {"return_hidden": True}
                    if (draft_prefiller is not None and draft_prefiller.enabled)
                    else {}
                )
            )

            def _prefiller_eval_extras() -> list[Any]:
                if dflash_prefiller is not None:
                    return dflash_prefiller.eval_extras()
                if draft_prefiller is None or not draft_prefiller.enabled:
                    return []
                extras: list[Any] = [c.state for c in draft_prefiller.draft._cache]
                if draft_prefiller.pending_prev_hidden is not None:
                    extras.append(draft_prefiller.pending_prev_hidden)
                return extras

            def _prefiller_snapshot_args() -> dict[str, Any]:
                if dflash_prefiller is not None:
                    return dflash_prefiller.cache_snapshot_args()
                if draft_prefiller is not None:
                    return draft_prefiller.cache_snapshot_args()
                return {}

            for stop_pos in chunk_stops:
                if abort_event is not None and abort_event.is_set():
                    aborted = True
                    return
                rel_start = pos - cached
                rel_end = stop_pos - cached
                step_kw = _slice_prompt_kwargs(
                    rem_kwargs, full_len=rem_len, start=rel_start, stop=rel_end
                )
                chunk_ids = suffix_ids[:, rel_start:rel_end]
                chunk_out = lm(
                    chunk_ids,
                    cache=prompt_cache,
                    inputs_embeds=suffix_embeds[:, rel_start:rel_end],
                    logits_to_keep=1,
                    **step_kw,
                    **chunk_draft_kw,
                )
                if dflash_prefiller is not None:
                    dflash_prefiller.feed_chunk(getattr(chunk_out, "hidden_states", None))
                elif draft_prefiller is not None:
                    out_hidden = getattr(chunk_out, "hidden_states", None)
                    if out_hidden:
                        draft_prefiller.feed_chunk(chunk_ids, out_hidden[-1])
                if stop_pos in snap_stops and b1_cache is not None:
                    mx.eval([c.state for c in prompt_cache], *_prefiller_eval_extras())
                    snap_drafter_kw = _prefiller_snapshot_args()
                    b1_cache.store(
                        prompt_list[:stop_pos],
                        prompt_cache,
                        extra_hash=(
                            salt_plan.salt_for_len(stop_pos)
                            if salt_plan is not None
                            else 0
                        ),
                        trim_tail=0,
                        rope_deltas=_rope_deltas_for_prefix(lm, gen_kwargs, stop_pos, n),
                        **snap_drafter_kw,
                    )
                    snapped_stops.add(stop_pos)
                else:
                    mx.async_eval([c.state for c in prompt_cache], *_prefiller_eval_extras())
                pos = stop_pos
                prefill_pos = pos
                if report_progress is not None:
                    report_progress(pos - cached, rem_len)

            if abort_event is not None and abort_event.is_set():
                aborted = True
                return

            final_rel = pos - cached
            tail_len = n - pos
            final_kw = _slice_prompt_kwargs(
                rem_kwargs, full_len=rem_len, start=final_rel
            )
            final_ids = suffix_ids[:, final_rel:]
            final_embeds = suffix_embeds[:, final_rel:]

            # Skip the redundant N-1 snapshot when a turn-boundary checkpoint
            # already snapped within 16 tokens of N (avoids a 3rd prefill pass
            # and a duplicate recurrent state snapshot).
            skip_near_n_minus_1 = pos in snapped_stops and tail_len <= 16 and pos >= 32
            if has_recurrent and b1_cache is not None and tail_len >= 2 and not skip_near_n_minus_1:
                # ArraysCache cannot trim back after running token N; snapshot N-1 first.
                pre_ids = final_ids[:, :-1]
                pre_embeds = final_embeds[:, :-1]
                pre_kw = _slice_prompt_kwargs(
                    final_kw, full_len=tail_len, start=0, stop=tail_len - 1
                )
                pre_out = lm(
                    pre_ids,
                    cache=prompt_cache,
                    inputs_embeds=pre_embeds,
                    logits_to_keep=1,
                    **pre_kw,
                    **chunk_draft_kw,
                )
                if dflash_prefiller is not None:
                    dflash_prefiller.feed_chunk(getattr(pre_out, "hidden_states", None))
                elif draft_prefiller is not None:
                    out_hidden = getattr(pre_out, "hidden_states", None)
                    if out_hidden:
                        draft_prefiller.feed_chunk(pre_ids, out_hidden[-1])
                mx.eval([c.state for c in prompt_cache], *_prefiller_eval_extras())
                pre_drafter_kw = _prefiller_snapshot_args()
                b1_cache.store(
                    prompt_list[: n - 1],
                    prompt_cache,
                    extra_hash=(
                        salt_plan.salt_for_len(n - 1) if salt_plan is not None else 0
                    ),
                    trim_tail=0,
                    rope_deltas=_rope_deltas_for_prefix(lm, gen_kwargs, n - 1, n),
                    **pre_drafter_kw,
                )
                last_kw = _slice_prompt_kwargs(
                    final_kw, full_len=tail_len, start=tail_len - 1, stop=tail_len
                )
                last_ids = final_ids[:, -1:]
                prefill_out = decode_lm(
                    last_ids,
                    cache=prompt_cache,
                    inputs_embeds=final_embeds[:, -1:],
                    logits_to_keep=1,
                    **last_kw,
                    **spec_prefill_kw,
                )
                if dflash_prefiller is not None:
                    dflash_prefiller.feed_chunk(getattr(prefill_out, "hidden_states", None))
                elif draft_prefiller is not None:
                    out_hidden = getattr(prefill_out, "hidden_states", None)
                    if out_hidden:
                        draft_prefiller.feed_chunk(last_ids, out_hidden[-1])
            else:
                prefill_out = decode_lm(
                    final_ids,
                    cache=prompt_cache,
                    inputs_embeds=final_embeds,
                    logits_to_keep=1,
                    **final_kw,
                    **spec_prefill_kw,
                )
                if dflash_prefiller is not None:
                    dflash_prefiller.feed_chunk(getattr(prefill_out, "hidden_states", None))
                elif draft_prefiller is not None:
                    out_hidden = getattr(prefill_out, "hidden_states", None)
                    if out_hidden:
                        draft_prefiller.feed_chunk(final_ids, out_hidden[-1])

            rope_deltas = _extract_rope_deltas(lm, gen_kwargs)
            if max_tokens <= 0:
                mx.eval([c.state for c in prompt_cache], *_prefiller_eval_extras())
                first_tok = None
            else:
                raw_logits = (
                    prefill_out.logits if hasattr(prefill_out, "logits") else prefill_out
                )
                logits = raw_logits[:, -1, :]
                first_y = _sample_next_token(
                    logits,
                    sampler,
                    greedy=eff_greedy,
                    active_processors=[] if drafting else active,
                    context_tokens=prompt_list,
                    position=0,
                )
                mx.eval(first_y, [c.state for c in prompt_cache], *_prefiller_eval_extras())
                first_tok = int(first_y.item())
                if phase_session is not None:
                    phase_session.finish_prefill(first_tok)

            if b1_cache is not None and has_recurrent:
                prompt_drafter_kw = _prefiller_snapshot_args()
                b1_cache.store(
                    prompt_list,
                    prompt_cache,
                    extra_hash=(
                        salt_plan.salt_for_len(n) if salt_plan is not None else 0
                    ),
                    trim_tail=0,
                    rope_deltas=rope_deltas,
                    **prompt_drafter_kw,
                )

            prefill_done_at = time.perf_counter()
            if report_progress is not None:
                report_progress(rem_len, rem_len)
            if cache_bypassed:
                cache_rep = CacheReport(
                    prompt_tokens=n,
                    cached_tokens=0,
                    outcome="ineligible",
                    cause="cache_prompt_false",
                    reason="prompt caching bypassed for this request (cache_prompt=false)",
                )
            elif cache_unsupported_reason is not None:
                cache_rep = CacheReport(
                    prompt_tokens=n,
                    cached_tokens=0,
                    outcome="ineligible",
                    cause="layout_unsupported",
                    reason=cache_unsupported_reason,
                )
            else:
                memory = (
                    _ve.apc_memory_pressure(apc_manager)
                    if (apc_manager is not None and cached == 0)
                    else None
                )
                cache_rep = _ve.cache_report(
                    n,
                    cached,
                    cold=cold,
                    has_media=has_media,
                    memory=memory,
                    vision_cached_images=vision_cached_images,
                    vision_total_images=vision_total_images,
                    vision_feature_hits=vision_feature_hits,
                    vision_prefix_skipped=vision_prefix_skipped,
                    miss_reason=lookup_miss_reason,
                    best_rejected_len=lookup_best_rej_len,
                    best_rejected_reason=lookup_best_rej_reason,
                )

            def _emit_chunk(
                tok: Optional[int],
                *,
                is_last: bool,
                is_first: bool,
                fin: Optional[str],
                include_spec: bool = False,
            ) -> GenerationChunk:
                nonlocal generated
                text = ""
                if tok is not None:
                    generated += 1
                    detok.add_token(tok)
                    text = detok.last_segment
                if is_last and fin is not None:
                    detok.finalize()
                    text += detok.last_segment
                now = time.perf_counter()
                chunk = GenerationChunk(
                    text=text,
                    token=tok,
                    finish_reason=fin if is_last else None,
                    prompt_tokens=n,
                    generation_tokens=generated,
                    prompt_tps=(n - cached) / max(prefill_done_at - started, 1e-9),
                    generation_tps=(
                        generated / max(now - prefill_done_at, 1e-9) if generated else 0.0
                    ),
                    peak_memory=mx.get_peak_memory() / 1e9,
                )
                if drafting and ((is_last and fin is not None) or include_spec):
                    decode_elapsed = max(now - prefill_done_at, 1e-9)
                    chunk.spec = SpecReport(
                        accepted=accepted,
                        drafted=drafted or None,
                        emitted=generated,
                        rounds=spec_rounds or None,
                        accept_hist=(
                            tuple(sorted(accept_hist.items())) if accept_hist else None
                        ),
                        block_size=spec_block_size,
                        round_emitted=spec_round_emitted if spec_rounds else None,
                        full_rounds=spec_full_rounds if spec_rounds else None,
                        hit_cap_rounds=spec_hit_cap_rounds if spec_rounds else None,
                        rounds_per_second=(
                            spec_rounds / decode_elapsed if spec_rounds else None
                        ),
                    )
                if is_first:
                    if not continuing and chunk.text.startswith(" "):
                        chunk.text = chunk.text.lstrip()
                    chunk.cache = cache_rep
                    chunk.decoding = decoding_rep
                if is_last and fin is not None:
                    final_dec = _ve.finalize_decoding_report(decoding_rep, thinking_budget)
                    if final_dec is not None and final_dec is not decoding_rep:
                        chunk.decoding = final_dec
                return chunk

            # Handle zero-token cap and first token (never emit a stop token as text).
            if max_tokens <= 0:
                finish = "length"
                yield _emit_chunk(None, is_last=True, is_first=True, fin="length")
                return

            if first_tok in stop:
                finish = "stop"
                yield _emit_chunk(None, is_last=True, is_first=True, fin="stop")
                return

            if max_tokens == 1:
                finish = "length"
                if mtp_gen_tokens is not None:
                    mtp_gen_tokens.append(first_tok)
                yield _emit_chunk(first_tok, is_last=True, is_first=True, fin="length")
                return

            if mtp_gen_tokens is not None:
                mtp_gen_tokens.append(first_tok)
            if thinking_budget is not None:
                if drafting:
                    thinking_budget(first_tok)
                    pending_forced = None
                else:
                    pending_forced = _apply_forced_budget_check(thinking_budget, first_tok)
            else:
                pending_forced = None
                if end_thinking_criteria is not None:
                    _track_end_thinking_criteria(end_thinking_criteria, first_tok)
            yield _emit_chunk(first_tok, is_last=False, is_first=True, fin=None)

            pop_end_reasoning = getattr(abort_event, "pop_end_reasoning", None)

            if not drafting:
                next_input_tok = first_tok
                fwd_kw = {"rope_deltas": rope_deltas} if rope_deltas is not None else {}
                active_budget = thinking_budget
                while generated < max_tokens:
                    if abort_event is not None and abort_event.is_set():
                        aborted = True
                        return
                    if pop_end_reasoning is not None and pop_end_reasoning():
                        crit = active_budget or end_thinking_criteria
                        if (
                            crit is not None
                            and getattr(crit, "in_thinking", False)
                            and not getattr(crit, "budget_exceeded", False)
                        ):
                            active_budget = crit
                            if hasattr(crit, "force_close"):
                                forced_tok = crit.force_close()
                                if pending_forced is None and forced_tok is not None:
                                    pending_forced = int(forced_tok)
                            else:
                                crit.thinking_budget = 0
                                crit.budget_exceeded = True
                                seq = getattr(crit, "_forced_sequence", None) or []
                                idx = int(getattr(crit, "_forced_index", 0) or 0)
                                if pending_forced is None and idx < len(seq):
                                    pending_forced = int(seq[idx])
                                    crit._forced_index = idx + 1

                    if has_uncaptured_rotating:
                        has_uncaptured_rotating = capture_rotating_fallbacks_before_evict(
                            prompt_cache,
                            target_len=n,
                            incoming=1,
                            captured=pregen_fallbacks,
                        )
                    step_in = mx.array([[next_input_tok]], dtype=input_ids.dtype)
                    out = decode_lm(step_in, cache=prompt_cache, **fwd_kw)
                    cache_tokens.append(next_input_tok)

                    if pending_forced is not None:
                        tok = int(pending_forced)
                        pending_forced = None
                    else:
                        step_logits = (out.logits if hasattr(out, "logits") else out)[
                            :, -1, :
                        ]
                        y = _sample_next_token(
                            step_logits,
                            sampler,
                            greedy=eff_greedy,
                            active_processors=active,
                            context_tokens=cache_tokens,
                            position=generated,
                        )
                        mx.eval(y)
                        tok = int(y.item())

                    if tok in stop:
                        finish = "stop"
                        yield _emit_chunk(None, is_last=True, is_first=False, fin="stop")
                        return

                    if active_budget is not None:
                        forced_after = _apply_forced_budget_check(active_budget, tok)
                        if forced_after is not None and pending_forced is None:
                            pending_forced = forced_after
                    elif end_thinking_criteria is not None:
                        _track_end_thinking_criteria(end_thinking_criteria, tok)
                    if phase_session is not None:
                        phase_session.observe_token(tok)

                    is_last = generated + 1 >= max_tokens
                    if is_last:
                        finish = "length"
                    yield _emit_chunk(
                        tok,
                        is_last=is_last,
                        is_first=False,
                        fin="length" if is_last else None,
                    )
                    if is_last:
                        return
                    if generated % 256 == 0:
                        mx.eval([c.state for c in prompt_cache])
                    next_input_tok = tok
            else:
                block_size = _resolve_draft_block_size(
                    draft[0], draft_block_size, default=5
                )
                spec_block_size = block_size
                if draft[1] == "dflash":
                    assert dflash_prefiller is not None
                    spec_session = DFlashSession(
                        model,
                        draft[0],
                        prompt_cache,
                        first_tok,
                        block_size,
                        sampler,
                        input_ids.dtype,
                        eff_greedy,
                        rope_deltas=rope_deltas,
                        penalty_processors=raw_procs if active else None,
                        gen_history=mtp_gen_tokens,
                        prefiller=dflash_prefiller,
                    )
                else:
                    spec_session = SpeculativeSession(
                        model,
                        draft[0],
                        prompt_cache,
                        speculative_hidden_state(draft[1], prefill_out),
                        first_tok,
                        block_size,
                        sampler,
                        input_ids.dtype,
                        eff_greedy,
                        shared_kv_states=getattr(prefill_out, "shared_kv_states", None),
                        prompt_tokens=input_ids,
                        rope_deltas=rope_deltas,
                        penalty_processors=raw_procs if active else None,
                        gen_history=mtp_gen_tokens,
                        prefiller=draft_prefiller,
                    )
                active_crit = thinking_budget

                while generated < max_tokens:
                    if abort_event is not None and abort_event.is_set():
                        aborted = True
                        return
                    if pop_end_reasoning is not None and pop_end_reasoning():
                        crit = active_crit or end_thinking_criteria
                        if (
                            crit is not None
                            and getattr(crit, "in_thinking", False)
                            and not getattr(crit, "budget_exceeded", False)
                        ):
                            crit.thinking_budget = 0
                            crit.budget_exceeded = True
                            active_crit = crit

                    if has_uncaptured_rotating:
                        has_uncaptured_rotating = capture_rotating_fallbacks_before_evict(
                            prompt_cache,
                            target_len=n,
                            incoming=block_size + 1,
                            captured=pregen_fallbacks,
                        )
                    step_res = spec_session.step(
                        max_tokens - generated,
                        generated,
                        stop_tokens=stop,
                        thinking_budget_criteria=active_crit,
                    )
                    accepted += step_res.accepted_count
                    step_drafted = int(getattr(step_res, "drafted_count", 0) or 0)
                    drafted += step_drafted
                    spec_rounds += 1
                    spec_round_emitted += len(step_res.emitted_tokens)
                    if block_size > 1 and step_drafted == block_size - 1:
                        spec_full_rounds += 1
                        if step_res.accepted_count == step_drafted:
                            spec_hit_cap_rounds += 1
                    accept_hist[step_res.accepted_count] = (
                        accept_hist.get(step_res.accepted_count, 0) + 1
                    )

                    if step_res.committed_tokens and (
                        len(cache_tokens) + len(step_res.committed_tokens)
                        == spec_session.position
                    ):
                        cache_tokens.extend(step_res.committed_tokens)
                    else:
                        cache_aligned = False

                    toks = step_res.emitted_tokens
                    round_finish = step_res.finish_reason
                    if mtp_gen_tokens is not None and toks:
                        mtp_gen_tokens.extend(toks)
                    if active_crit is None and end_thinking_criteria is not None:
                        for tok in toks:
                            _track_end_thinking_criteria(end_thinking_criteria, tok)
                    if phase_session is not None and toks:
                        phase_session.observe_tokens(toks)

                    steps: list[Optional[int]] = toks if toks else [None]
                    for idx, step_tok in enumerate(steps):
                        is_last_in_round = idx == len(steps) - 1
                        is_final = is_last_in_round and round_finish is not None
                        if is_final:
                            finish = round_finish
                        yield _emit_chunk(
                            step_tok,
                            is_last=is_final,
                            is_first=False,
                            fin=round_finish if is_final else None,
                            include_spec=is_last_in_round,
                        )
                        if is_final:
                            return
    finally:
        if b1_cache is not None:
            if salt_plan is not None and boundaries:
                b1_cache.touch(prompt_list, boundaries, extra_hash_fn=salt_plan)
            with mx.stream(_generation_stream()):
                drafter_post_kw = (
                    spec_session.drafter_cache_for_store(len(cache_tokens))
                    if spec_session is not None
                    else {}
                )
                dflash_prompt_kw: dict[str, Any] = {}
                if dflash_prefiller is not None:
                    dflash_prompt_kw = (
                        spec_session.drafter_cache_for_store(n)
                        if spec_session is not None
                        else dflash_prefiller.cache_snapshot_args()
                    )
                post_eval_extras: list[Any] = []
                eval_drafter_cache = (
                    drafter_post_kw.get("drafter_cache")
                    or dflash_prompt_kw.get("drafter_cache")
                )
                if eval_drafter_cache:
                    post_eval_extras.extend(c.state for c in eval_drafter_cache)
                if drafter_post_kw.get("drafter_last_hidden") is not None:
                    post_eval_extras.append(drafter_post_kw["drafter_last_hidden"])

                full_salt = salt_plan.full_salt if salt_plan is not None else 0
                if (
                    aborted
                    and prompt_cache
                    and prefill_pos > prefill_cached
                    and prefill_pos < n
                    and prefill_pos not in snapped_stops
                    and _uniform_cache_offset(prompt_cache) == prefill_pos
                ):
                    abort_eval_extras: list[Any] = []
                    abort_drafter_kw: dict[str, Any] = {}
                    if dflash_prefiller is not None:
                        abort_eval_extras = dflash_prefiller.eval_extras()
                        abort_drafter_kw = dflash_prefiller.cache_snapshot_args()
                    elif draft_prefiller is not None and draft_prefiller.enabled:
                        abort_eval_extras = [
                            c.state for c in draft_prefiller.draft._cache
                        ]
                        if draft_prefiller.pending_prev_hidden is not None:
                            abort_eval_extras.append(
                                draft_prefiller.pending_prev_hidden
                            )
                        abort_drafter_kw = draft_prefiller.cache_snapshot_args()
                    mx.eval([c.state for c in prompt_cache], *abort_eval_extras)
                    b1_cache.store(
                        prompt_list[:prefill_pos],
                        prompt_cache,
                        extra_hash=(
                            salt_plan.salt_for_len(prefill_pos)
                            if salt_plan is not None
                            else 0
                        ),
                        trim_tail=0,
                        rope_deltas=_rope_deltas_for_prefix(
                            lm, prefill_gen_kwargs, prefill_pos, n
                        ),
                        **abort_drafter_kw,
                    )
                if not has_recurrent and prompt_cache:
                    cur_off = _uniform_cache_offset(prompt_cache)
                    if cur_off is not None and cur_off >= n:
                        mx.eval([c.state for c in prompt_cache], *post_eval_extras)
                        will_store_postgen = (
                            not aborted
                            and generated > 0
                            and finish in ("stop", "length")
                            and cache_aligned
                            and len(cache_tokens) > n
                            and cur_off == len(cache_tokens)
                        )
                        b1_cache.store(
                            prompt_list,
                            prompt_cache,
                            extra_hash=full_salt,
                            trim_tail=0,
                            cache_trim_tail=cur_off - n,
                            rope_deltas=rope_deltas,
                            layer_fallbacks=pregen_fallbacks,
                            allow_kv_compact=not will_store_postgen,
                            **dflash_prompt_kw,
                        )
                        if will_store_postgen:
                            stored_postgen = b1_cache.store(
                                cache_tokens,
                                prompt_cache,
                                extra_hash=full_salt,
                                trim_tail=0,
                                cache_trim_tail=0,
                                rope_deltas=rope_deltas,
                                **drafter_post_kw,
                            )
                            if not stored_postgen:
                                b1_cache.rearm_compaction(
                                    prompt_list,
                                    extra_hash=full_salt,
                                )
                    pregen_fallbacks.clear()
                elif (
                    not aborted
                    and generated > 0
                    and finish in ("stop", "length")
                    and cache_aligned
                    and len(cache_tokens) > n
                    and _uniform_cache_offset(prompt_cache) == len(cache_tokens)
                ):
                    mx.eval([c.state for c in prompt_cache], *post_eval_extras)
                    b1_cache.store(
                        cache_tokens,
                        prompt_cache,
                        extra_hash=full_salt,
                        trim_tail=0,
                        rope_deltas=rope_deltas,
                        **drafter_post_kw,
                    )
                b1_cache.compact_pending()
        if aborted:
            try:
                mx.synchronize(_generation_stream())
            except Exception:
                logging.debug("b1_runner: aborted stream synchronize skipped", exc_info=True)
