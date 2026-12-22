"""One prompt through the model at ``B = 1``, for every caller that generates.

Chat (``b1_runner``) and Loom forks (``branch_runner``) start the same way:
look the prompt up in the prefix cache, embed what is left (text, images,
video, audio), run it in chunks that never split a picture, and snapshot the
points a later prompt can resume from. :class:`PromptPass` is that start. What
differs is what happens after the last prompt token, and that stays in the
runners. A model keeps no per-request state across calls except mRoPE's
``_rope_deltas``, which a pass sets before its first forward.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Iterable, Optional
from weakref import WeakKeyDictionary

import mlx.core as mx

from heylook_llm.models._primitives.caches import (
    ensure_buffered_rotating_caches,
    min_rotating_window as _min_rotating_window,
    uniform_cache_offset as _uniform_cache_offset,
)
from heylook_llm.models._primitives.protocol import model_runtime_capabilities

from ..base import CacheReport
from .prefix_cache import PrefixCacheStore, cache_has_recurrent, cache_layout_supported

_DEFAULT_PREFILL_STEP_SIZE = 1024
_INTERIOR_STRIDE_TOKENS = 1024
_INTERIOR_MAX_CAPTURES = 4
_LAYOUT_PROBE_CACHE: WeakKeyDictionary[Any, tuple[bool, bool]] = WeakKeyDictionary()
_SPAN_SAFE_PARAM_CACHE: WeakKeyDictionary[Any, bool] = WeakKeyDictionary()


def _probe_lm_cache_layout(lm: Any) -> tuple[bool, bool]:
    try:
        cached = _LAYOUT_PROBE_CACHE.get(lm)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    has_rec = False
    try:
        sample = _make_model_cache(lm)
        layout_ok = bool(sample) and cache_layout_supported(sample)
        if layout_ok:
            has_rec = cache_has_recurrent(sample)
    except Exception:  # noqa: BLE001 - conservative fallback on unusual model caches
        layout_ok = False
    result = (bool(layout_ok), bool(has_rec))
    try:
        _LAYOUT_PROBE_CACHE[lm] = result
    except TypeError:
        pass
    return result


def _chunk_policy_accepts_span_safe(fn: Any) -> bool:
    try:
        cached = _SPAN_SAFE_PARAM_CACHE.get(fn)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    try:
        params = inspect.signature(fn).parameters
        accepts = "span_safe_chunking" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts = False
    try:
        _SPAN_SAFE_PARAM_CACHE[fn] = accepts
    except TypeError:
        pass
    return accepts


def _is_mock_or_none(obj: Any) -> bool:
    return obj is None or "unittest.mock" in type(obj).__module__


def _make_model_cache(lm: Any) -> list[Any]:
    """Create a fresh per-layer cache list for ``lm``."""
    make_cache = getattr(lm, "make_cache", None)
    if callable(make_cache):
        return list(make_cache())
    layers = getattr(lm, "layers", None)
    if layers is not None:
        from heylook_llm.models._primitives.caches import KVCache

        return [KVCache() for _ in range(len(layers))]
    raise ValueError("language_model exposes neither make_cache() nor layers")


def model_prefix_cache_supported(model: Any) -> bool:
    """True when ``model``'s cache layout supports CoW ``PrefixCacheStore`` snapshots."""
    if _is_mock_or_none(model):
        return False
    lm = getattr(model, "language_model", None)
    if _is_mock_or_none(lm):
        return False
    layout_ok, _ = _probe_lm_cache_layout(lm)
    return layout_ok


def model_has_recurrent_cache(model: Any) -> bool:
    """True when ``model.language_model`` cache contains recurrent ``ArraysCache`` layers."""
    lm = getattr(model, "language_model", None)
    if _is_mock_or_none(lm):
        return False
    _, has_rec = _probe_lm_cache_layout(lm)
    return has_rec


def get_or_create_b1_cache(apc_manager: Any) -> Optional[PrefixCacheStore]:
    """Return the model-scoped CoW :class:`PrefixCacheStore`, or ``None``."""
    if isinstance(apc_manager, PrefixCacheStore):
        return apc_manager
    return None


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


class PromptPass:
    """The prompt side of one request. Call, inside the generation stream:
    ``plan_media()``, ``restore()``, ``prefill()``; then ``store_prompt()`` once
    the caller has evaluated the prompt's state. ``store_partial()`` keeps what
    a stopped prefill finished."""

    def __init__(
        self,
        *,
        model: Any,
        processor: Any,
        apc_manager: Any,
        input_ids: mx.array,
        raw_inputs: dict[str, Any],
        embed_extras: Optional[dict[str, Any]] = None,
        shared_prefixes: Iterable[list[int]] = (),
        cache_prompt: Optional[bool] = None,
        prefill_step_size: Optional[int] = None,
        buffer_size: Optional[int] = None,
        abort_event: Any = None,
    ) -> None:
        from . import vlm_engine as _ve

        self.model = model
        self.lm = model.language_model
        self.processor = processor
        self.apc_manager = apc_manager
        self.input_ids = input_ids
        self.raw_inputs = raw_inputs
        self.tokens = [int(t) for t in input_ids.squeeze(0).tolist()]
        self.n = len(self.tokens)
        self.prefill_step_size = prefill_step_size
        # Rotating caches keep this many extra tokens so a few can be rolled
        # back (drafting, forks); None leaves them as the model made them.
        self.buffer_size = buffer_size
        self.abort_event = abort_event
        self.data = {
            k: v
            for k, v in raw_inputs.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")
        }
        self.has_media = any(
            raw_inputs.get(k) is not None
            for k in ("pixel_values", "pixel_values_videos", "audio_features", "input_features")
        )
        self.embed_extras = embed_extras
        self.clean_embed_extras = dict(embed_extras or {})
        self.per_image_keys = self.clean_embed_extras.pop("_per_image_keys", None)
        self.per_video_keys = self.clean_embed_extras.pop("_per_video_keys", None)
        self.media_ids = _ve.multimodal_token_ids(model, processor)

        self.bypassed = cache_prompt is False
        self.unsupported_reason: Optional[str] = None
        self.store: Optional[PrefixCacheStore] = (
            None if self.bypassed else get_or_create_b1_cache(apc_manager)
        )
        if self.store is not None and not model_prefix_cache_supported(model):
            self.store = None
            self.unsupported_reason = (
                "model cache layout is not snapshottable by PrefixCacheStore"
            )
        self.boundaries = _ve.shared_prefix_len(self.tokens, shared_prefixes)
        self.salt_plan: Optional[_ve.PrefixMediaSalt] = None

        self.cache: list[Any] = []
        self.cached = 0
        self.pos = 0  # prompt tokens the cache holds
        self.cold = False
        self.has_recurrent = False
        self.aborted = False
        self.restored_drafter_layers: Optional[list[Any]] = None
        self.restored_drafter_last_hidden: Optional[mx.array] = None
        self.rope_deltas: Optional[mx.array] = None
        self.drafter: Any = None
        self._restored_rd: Optional[mx.array] = None
        self._gen_kwargs: dict[str, Any] = {}
        self._snapped: set[int] = set()
        self._miss_reason: Optional[str] = None
        self._best_rejected_len = 0
        self._best_rejected_reason: Optional[str] = None
        self.vision_cached_images: Optional[int] = None
        self.vision_total_images: Optional[int] = None
        self.vision_feature_hits: Optional[int] = None
        self.vision_prefix_skipped: Optional[int] = None

    # -- cache ---------------------------------------------------------------

    def _salt(self, length: int) -> int:
        return self.salt_plan.salt_for_len(length) if self.salt_plan is not None else 0

    @property
    def full_salt(self) -> int:
        return self.salt_plan.full_salt if self.salt_plan is not None else 0

    def plan_media(self) -> None:
        """Where each picture sits, so a cached prefix is only reused with the
        same pictures and never cuts through one."""
        from . import vlm_engine as _ve

        if self.store is None:
            return
        self.cold = _ve.apc_is_empty(self.apc_manager)
        self.salt_plan = _ve.build_prefix_media_salt(
            self.tokens,
            self.raw_inputs,
            self.model,
            self.processor,
            media_ids=self.media_ids,
            per_image_keys=self.per_image_keys,
            per_video_keys=self.per_video_keys,
        )
        if self.salt_plan.allows_media_suffix and self.salt_plan.spans:
            start_delims, end_delims = _ve.media_delimiter_token_ids(
                self.model, self.processor
            )
            span_bounds = _ve.media_span_boundaries(
                self.tokens,
                self.salt_plan.spans,
                start_delims,
                end_delims,
                max_prefix_tokens=self.n - 1,
            )
            if span_bounds:
                self.boundaries = sorted(set(self.boundaries) | set(span_bounds))

    def already_stored(self) -> bool:
        return self.store is not None and self.store.has_exact(
            self.tokens, extra_hash=self.full_salt
        )

    def stored_report(self) -> CacheReport:
        """The report for a prompt ``already_stored`` answered True for."""
        from . import vlm_engine as _ve

        spans = self.salt_plan.spans if self.salt_plan is not None else ()
        count = len(spans) if spans else len(self.per_image_keys or ()) + len(self.per_video_keys or ())
        images = count if (self.has_media and count > 0) else None
        return _ve.cache_report(
            self.n,
            self.n,
            cold=False,
            has_media=self.has_media,
            memory=None,
            vision_cached_images=images,
            vision_total_images=images,
            vision_feature_hits=0 if images is not None else None,
            vision_prefix_skipped=images,
        )

    def restore(self) -> None:
        """Take the longest usable cached prefix, or start an empty cache."""
        if self.store is not None and self.salt_plan is not None:
            salt_plan = self.salt_plan
            min_reuse = int(getattr(self.apc_manager, "exact_cache_min_tokens", 0) or 0)
            suffix_is_text = (
                (lambda m: not any(t in self.media_ids for t in self.tokens[m:]))
                if self.media_ids
                else None
            )
            found = self.store.lookup_full(
                self.tokens,
                extra_hash=salt_plan.full_salt,
                extra_hash_fn=salt_plan if salt_plan.allows_media_suffix else None,
                min_prefix_tokens=max(0, min_reuse - 1),
                suffix_is_text_only=(
                    None if salt_plan.allows_media_suffix else suffix_is_text
                ),
                boundary_is_valid=(
                    salt_plan.is_valid_boundary if salt_plan.spans else None
                ),
                use_buffered_rotating=self.buffer_size is not None,
                buffer_size=self.buffer_size or 64,
            )
            self._best_rejected_len = int(getattr(found, "best_rejected_len", 0) or 0)
            self._best_rejected_reason = getattr(found, "best_rejected_reason", None)
            if found.layers is not None and found.matched_tokens > 0:
                self.cache = found.layers
                self.cached = int(found.matched_tokens)
                self._restored_rd = found.rope_deltas
                self.restored_drafter_layers = found.drafter_layers
                self.restored_drafter_last_hidden = found.drafter_last_hidden
            else:
                self._miss_reason = getattr(found, "miss_reason", None)
        if not self.cache:
            self.cache = _make_model_cache(self.lm)
            if self.buffer_size is not None:
                ensure_buffered_rotating_caches(self.cache, self.buffer_size)
        if hasattr(self.lm, "_rope_deltas"):
            self.lm._rope_deltas = self._restored_rd
        self.pos = self.cached
        self.has_recurrent = cache_has_recurrent(self.cache)

    def _snapshot(self, length: int) -> None:
        """Store the prompt's first ``length`` tokens, which is where the cache
        stands now."""
        if self.store is None:
            return
        mx.eval([c.state for c in self.cache], *self._drafter_extras())
        self.store.store(
            self.tokens[:length],
            self.cache,
            extra_hash=self._salt(length),
            trim_tail=0,
            rope_deltas=_rope_deltas_for_prefix(self.lm, self._gen_kwargs, length, self.n),
            **(self.drafter.cache_snapshot_args() if self.drafter is not None else {}),
        )
        self._snapped.add(length)

    def store_prompt(self) -> None:
        """Store the whole prompt. A recurrent cache cannot be trimmed back
        after decoding, so chat calls this for those before the first step;
        forks call it always, because decoding forks the cache."""
        self._snapshot(self.n)

    def store_partial(self) -> None:
        """A prefill stopped midway: keep what it finished."""
        if (
            self.store is not None
            and self.aborted
            and self.cache
            and self.cached < self.pos < self.n
            and self.pos not in self._snapped
            and _uniform_cache_offset(self.cache) == self.pos
        ):
            self._snapshot(self.pos)

    def touch_boundaries(self) -> None:
        if self.store is not None and self.salt_plan is not None and self.boundaries:
            self.store.touch(self.tokens, self.boundaries, extra_hash_fn=self.salt_plan)

    def report(self) -> CacheReport:
        from . import vlm_engine as _ve

        if self.bypassed or self.unsupported_reason is not None:
            return CacheReport(
                prompt_tokens=self.n,
                cached_tokens=0,
                outcome="ineligible",
                cause="cache_prompt_false" if self.bypassed else "layout_unsupported",
                reason=(
                    "prompt caching bypassed for this request (cache_prompt=false)"
                    if self.bypassed
                    else self.unsupported_reason
                ),
            )
        return _ve.cache_report(
            self.n,
            self.cached,
            cold=self.cold,
            has_media=self.has_media,
            memory=(
                _ve.apc_memory_pressure(self.apc_manager)
                if (self.apc_manager is not None and self.cached == 0)
                else None
            ),
            vision_cached_images=self.vision_cached_images,
            vision_total_images=self.vision_total_images,
            vision_feature_hits=self.vision_feature_hits,
            vision_prefix_skipped=self.vision_prefix_skipped,
            miss_reason=self._miss_reason,
            best_rejected_len=self._best_rejected_len,
            best_rejected_reason=self._best_rejected_reason,
        )

    # -- embedding -----------------------------------------------------------

    def _embed(self) -> tuple[mx.array, dict[str, Any]]:
        """Embeddings and per-token kwargs for the uncached rest of the prompt.
        Pictures inside the cached prefix are not encoded again."""
        from . import vlm_engine as _ve

        model, lm, processor = self.model, self.lm, self.processor
        input_ids, raw_inputs, data = self.input_ids, self.raw_inputs, self.data
        embed_extras, clean_embed_extras = self.embed_extras, self.clean_embed_extras
        prompt_list, n, cached = self.tokens, self.n, self.cached
        media_ids, has_media = self.media_ids, self.has_media
        per_image_keys, per_video_keys = self.per_image_keys, self.per_video_keys
        salt_plan, restored_rd = self.salt_plan, self._restored_rd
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
        supports_qwen_suffix_embed = model_runtime_capabilities(
            lm
        ).supports_mrope_suffix_embed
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
                self.vision_cached_images = vis_total
                self.vision_total_images = vis_total
                self.vision_feature_hits = 0
                self.vision_prefix_skipped = vis_total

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
                        self.vision_cached_images = vis_hits
                        self.vision_total_images = vis_total
                        self.vision_feature_hits = vis_breakdown.get("feature_hits", vis_hits)
                        self.vision_prefix_skipped = vis_breakdown.get("prefix_skipped", 0)
                    elif vis_total > 0 and callable(getattr(vis_cache, "stats", None)):
                        # Fallback VLM where model.get_input_embeddings queries vision_cache itself.
                        vis_hits_before = int(vis_cache.stats().get("hits", 0))
                        self.vision_total_images = vis_total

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
                and self.vision_total_images is not None
            ):
                delta = int(vis_cache.stats().get("hits", 0)) - vis_hits_before
                if delta > 0:
                    self.vision_cached_images = self.vision_total_images
                    self.vision_feature_hits = self.vision_total_images
                    self.vision_prefix_skipped = 0
                else:
                    self.vision_cached_images = 0
                    self.vision_feature_hits = 0
                    self.vision_prefix_skipped = 0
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

        self._gen_kwargs = gen_kwargs
        return suffix_embeds, rem_kwargs

    def _media_adjuster(
        self, rem_kwargs: dict[str, Any]
    ) -> tuple[Optional[Callable[[int], int]], bool]:
        """How to move a chunk end off a picture, and whether chunks are then
        safe for a model that must see each picture whole."""
        from . import vlm_engine as _ve

        prompt_list, n, cached = self.tokens, self.n, self.cached
        media_ids, salt_plan = self.media_ids, self.salt_plan
        rem_len = n - cached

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
            if self.store is not None and media_ids:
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

        return adjust_fn, span_safe_chunking

    # -- forward -------------------------------------------------------------

    def _drafter_extras(self) -> list[Any]:
        return self.drafter.eval_extras() if self.drafter is not None else []

    def prefill(
        self,
        *,
        draft: Optional[tuple[Any, str]] = None,
        make_drafter: Optional[Callable[["PromptPass"], Any]] = None,
        final_lm: Any = None,
        final_kwargs: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Run the uncached rest of the prompt and return the model's output
        for its last token, unevaluated; None when the request was stopped
        (``aborted``). ``make_drafter`` builds the drafter's prefill hook once
        the cached length is known; ``final_lm``/``final_kwargs`` apply to the
        last forward only."""
        lm, n, cached = self.lm, self.n, self.cached
        final_kwargs = final_kwargs or {}
        rem_len = n - cached
        suffix_ids = self.input_ids[:, cached:]
        suffix_embeds, rem_kwargs = self._embed()
        if make_drafter is not None:
            self.drafter = make_drafter(self)
        capture_kwargs = self.drafter.chunk_kwargs() if self.drafter is not None else {}
        adjust_fn, span_safe = self._media_adjuster(rem_kwargs)

        allow_chunk = True
        chunk_policy = getattr(lm, "chunked_prefill_policy", None)
        if callable(chunk_policy):
            policy_kw = {**rem_kwargs, **final_kwargs}
            policy_extra: dict[str, Any] = {}
            if _chunk_policy_accepts_span_safe(chunk_policy):
                policy_extra["span_safe_chunking"] = span_safe
            elif span_safe:
                policy_kw["_heylook_span_safe_chunking"] = True
            allow_chunk = bool(
                chunk_policy(
                    input_ids=suffix_ids,
                    inputs_embeds=suffix_embeds,
                    prompt_cache=self.cache,
                    draft_model=draft[0] if draft else None,
                    draft_kind=draft[1] if draft else None,
                    prefill_kwargs=policy_kw,
                    **policy_extra,
                )
            )
        chunk_stops, snap_stops = _plan_chunk_stops(
            cached=cached,
            total_len=n,
            step_size=(
                (self.prefill_step_size or _DEFAULT_PREFILL_STEP_SIZE)
                if allow_chunk
                else None
            ),
            boundaries=self.boundaries,
            adjust_fn=adjust_fn,
            has_recurrent=self.has_recurrent,
            apc_manager=self.apc_manager,
            salt_plan=self.salt_plan,
            min_rotating_window=_min_rotating_window(self.cache),
            trimmable_at_end=(not self.has_recurrent),
        )

        def forward(target: Any, stop: int, extra: dict[str, Any]) -> Any:
            start, end = self.pos - cached, stop - cached
            ids = suffix_ids[:, start:end]
            out = target(
                ids,
                cache=self.cache,
                inputs_embeds=suffix_embeds[:, start:end],
                logits_to_keep=1,
                **_slice_prompt_kwargs(rem_kwargs, full_len=rem_len, start=start, stop=end),
                **extra,
            )
            if self.drafter is not None:
                self.drafter.feed_output(ids, out)
            self.pos = stop
            return out

        def stopped() -> bool:
            self.aborted = self.abort_event is not None and self.abort_event.is_set()
            return self.aborted

        for stop_pos in chunk_stops:
            if stopped():
                return None
            forward(lm, stop_pos, capture_kwargs)
            if stop_pos in snap_stops and self.store is not None:
                self._snapshot(stop_pos)
            else:
                mx.async_eval([c.state for c in self.cache], *self._drafter_extras())
            self._report_progress(self.pos - cached)
        if stopped():
            return None

        # A recurrent cache cannot step back over the last token, so it is
        # stored at N-1 first, unless a checkpoint already sits just before it.
        tail_len = n - self.pos
        near_checkpoint = self.pos in self._snapped and tail_len <= 16 and self.pos >= 32
        if (
            self.has_recurrent
            and self.store is not None
            and tail_len >= 2
            and not near_checkpoint
        ):
            forward(lm, n - 1, capture_kwargs)
            self._snapshot(n - 1)
        out = forward(final_lm or lm, n, final_kwargs)
        self.rope_deltas = _extract_rope_deltas(lm, self._gen_kwargs)
        return out

    def _report_progress(self, done: int) -> None:
        report = getattr(self.abort_event, "set_prefill_progress", None)
        if report is not None:
            report(done, self.n - self.cached)

    def finish(self) -> None:
        """The caller has evaluated the last prompt token."""
        self._report_progress(self.n - self.cached)
