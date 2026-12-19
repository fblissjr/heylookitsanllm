# src/heylook_llm/providers/common/vlm_engine.py
"""Single-row MLX generation entry point and prefix-cache policy helpers.

Every autoregressive MLX request runs through ``b1_runner.generate_b1`` backed
by Heylook's Copy-on-Write :class:`PrefixCacheStore` (zero ``BatchGenerator`` /
``APCManager`` dependency). This module owns:

- prefix-cache sizing (``make_prefix_cache_store``, ``APC_MEMORY_SHARE``),
  checkpoint scheduling (``capture_lengths``), and memory-pressure reporting
  (``apc_memory_pressure``, ``apc_is_empty``, ``cache_report``);
- content-addressed multimodal salt hashing (``hash_image_payload``,
  ``semantic_extra_hash``, ``build_prefix_media_salt``, ``PrefixMediaSalt``)
  and media-span boundary adjustment (``multimodal_token_ids``,
  ``adjust_prefix_to_text_suffix_boundary``);
- speculative drafting gates (``drafting_blocker_info``) and ``DecodingReport``
  assembly.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import logging
import os
from typing import Any, Callable, Generator, Iterable, Optional, Sequence

import mlx.core as mx

from ..base import CacheReport, DecodingReport, GenerationChunk

_SEED_PARENT_HASH = 0

# The spike's settings (2026-09-23, measured): at mlx-vlm's defaults a
# checkpoint model keeps only its prompt end and one 2048-aligned boundary,
# so a follow-up that diverges at the previous reply finds nothing. CAPTURES
# is how many of those near-end states one request snapshots (the prompt end
# plus the aligned boundaries before it).
APC_CHECKPOINT_INTERVAL_TOKENS = 64
APC_CHECKPOINT_CAPTURES = 3
# How many snapshots the store keeps across requests. mlx-vlm spends one
# number on both (its checkpoint_entries), so at the spike's setting every
# request evicted the last conversation's states and a new chat never found
# its system prompt. The store's byte budget (APC_MEMORY_SHARE) also bounds
# it. 64 entries keep multi-image conversations (4-10 checkpoints/turn) and
# pinned system/reference-image prefixes warm while still bounded by
# APC_MEMORY_SHARE and live Metal headroom.
APC_CHECKPOINT_ENTRIES = 64
# Coarse interior checkpoints so long user_only prompts or shared user-side
# preambles (without a system boundary) hit on the second request instead of
# waiting for the third. Power-of-2 stride doubling keeps interior points
# aligned across prompts of different lengths while bounding snapshot count.
APC_INTERIOR_STRIDE_TOKENS = 1024
APC_INTERIOR_MAX_CAPTURES = 4
# The store's byte budget, as a share of the Metal working set. mlx-vlm's own
# is min(8 GiB, a tenth of the working set) for every model, but a snapshot
# is a copy of every layer's cache, so its size follows the model's KV layout:
# on a dense model with four times the KV per token of a MoE one (gemma-4 31B
# vs 26B-A4B) the 8 GiB held about one request's snapshots, and going back to
# an earlier chat re-prefilled it on the dense model only (measured
# 2026-11-19, internal/claude/perf/apc_budget_gemma4_2026-11-19/). At this
# share APC_CHECKPOINT_ENTRIES binds first at ordinary prompt lengths. A
# larger budget cannot run the machine out of memory: APC still checks live
# headroom against its reserve before every store and restore and evicts to
# keep it (APCManager._make_room). What it costs is what an idle store holds.
# Never below mlx-vlm's own default, since the share exceeds a tenth.
APC_MEMORY_SHARE = 0.25
# mlx-vlm's own override; when it is set, heylook leaves the budget to it.
APC_MEMORY_ENV = "APC_MEMORY_MAX_GB"
# Where engine.cache.memory_budget_bytes comes from (both describers).
APC_MEMORY_SOURCE = (f"vlm_engine.APC_MEMORY_SHARE ({APC_MEMORY_SHARE:g}) of the Metal "
                     f"working set; {APC_MEMORY_ENV} in the environment overrides it")


def apc_memory_budget_gb(working_set_bytes: Any) -> Optional[float]:
    """The byte budget heylook gives a model's prefix cache, in GiB, or None
    to leave it to mlx-vlm: when ``APC_MEMORY_MAX_GB`` is set in the
    environment (an operator's override) or the working set is unknown."""
    if os.environ.get(APC_MEMORY_ENV) is not None:
        return None
    if not isinstance(working_set_bytes, int) or working_set_bytes <= 0:
        return None
    return working_set_bytes * APC_MEMORY_SHARE / 2**30


def _metal_working_set_bytes() -> Optional[int]:
    """The working set mlx-vlm sizes its own budget from."""
    try:
        return int(mx.device_info()["max_recommended_working_set_size"])
    except (AttributeError, RuntimeError, KeyError, TypeError, ValueError):
        return None


APC_MEMORY_RESERVE_ENV = "APC_MEMORY_RESERVE_GB"
APC_DEFAULT_BLOCK_SIZE = 16
APC_EXACT_MIN_TOKENS = 16


def _parse_env_gb(env_name: str, default_bytes: int) -> int:
    raw = os.environ.get(env_name)
    if raw is None:
        return max(0, int(default_bytes))
    try:
        return max(0, int(float(raw) * (1 << 30)))
    except ValueError:
        return max(0, int(default_bytes))


def make_prefix_cache_store():
    """Create a per-model, in-memory-only CoW :class:`PrefixCacheStore`."""
    from .prefix_cache import PrefixCacheStore

    working_set = _metal_working_set_bytes()
    budget_gb = apc_memory_budget_gb(working_set)
    if budget_gb is not None:
        max_bytes = max(0, int(budget_gb * (1 << 30)))
    else:
        fallback_budget = min(8 << 30, (working_set or (10 << 30)) // 10)
        max_bytes = _parse_env_gb(APC_MEMORY_ENV, fallback_budget)
    automatic_reserve = max(1 << 30, (working_set or 0) // 10)
    reserve_bytes = _parse_env_gb(APC_MEMORY_RESERVE_ENV, automatic_reserve)

    store = PrefixCacheStore(
        memory_max_bytes=max_bytes,
        max_entries=APC_CHECKPOINT_ENTRIES,
        memory_reserve_bytes=reserve_bytes,
    )
    store.checkpoint_interval_tokens = APC_CHECKPOINT_INTERVAL_TOKENS
    store.checkpoint_entries = APC_CHECKPOINT_ENTRIES
    store.block_size = APC_DEFAULT_BLOCK_SIZE
    store.exact_cache_min_tokens = APC_EXACT_MIN_TOKENS
    return store


make_apc_manager = make_prefix_cache_store


def capture_lengths(final: int, *, interval: int, block_size: int, captures: int,
                    min_tokens: int, boundaries: Iterable[int] = (),
                    adjust=lambda n: n,
                    interior_stride: int = 0,
                    interior_max: int = 0) -> list[int]:
    """The prompt lengths one request snapshots on a checkpoint model.

    mlx-vlm's own rule (``APCCoordinator.checkpoint_lengths``) with its
    capture count taken from ``captures`` instead of the store size: the
    prompt end (``final``) and the ``captures - 1`` interval-aligned lengths
    before it, which a follow-up restores when it diverges inside the
    previous reply. Plus ``boundaries``: prefix lengths other requests will
    share (the end of the system prompt), so a new conversation restores
    them. When ``interior_stride`` > 0, adds coarse interior grid points
    (doubling stride if needed to stay within ``interior_max`` captures) so
    long ``user_only`` prompts hit on the second request. ``adjust`` moves
    a length to where the rest of the prompt is text only (mlx-vlm's media
    rule); lengths outside ``[min_tokens, final)`` are dropped. Pure: no MLX."""
    lengths = {final}
    candidates = list(boundaries)
    eff_interval = ((interval + block_size - 1) // block_size) * block_size if interval > 0 else 0
    near_end: list[int] = []
    if eff_interval > 0 and captures > 1:
        last = ((final - 1) // eff_interval) * eff_interval
        first = max(eff_interval, last - (captures - 2) * eff_interval)
        near_end = list(range(first, last + 1, eff_interval))
        candidates.extend(near_end)
    for n in candidates:
        if n < min_tokens:
            continue
        n = adjust(n)
        if min_tokens <= n < final:
            lengths.add(n)
    if interior_stride > 0:
        step = ((interior_stride + block_size - 1) // block_size) * block_size
        span = min(near_end) if near_end else final
        if interior_max > 0:
            while step > 0 and (span - 1) // step > interior_max:
                step *= 2
        if step > 0:
            for raw in range(step, span, step):
                if raw < min_tokens:
                    continue
                n = adjust(raw)
                if not (min_tokens <= n < final):
                    continue
                if eff_interval > 0 and any(abs(n - k) < eff_interval for k in lengths):
                    continue
                lengths.add(n)
    return sorted(lengths)


def shared_prefix_len(prompt: list[int], prefixes: Iterable[list[int]]) -> list[int]:
    """How far each of ``prefixes`` agrees with ``prompt``, token for token
    (the caller's renders can tokenize differently at their cut)."""
    out = []
    for prefix in prefixes:
        n = 0
        for a, b in zip(prefix, prompt):
            if a != b:
                break
            n += 1
        out.append(n)
    return out


def refresh_snapshots(apc_manager, prompt: list[int], boundaries: Iterable[int],
                      extra_hash: int) -> None:
    """Mark the snapshots at ``boundaries`` of this prompt as most recently used."""
    from .prefix_cache import PrefixCacheStore

    if isinstance(apc_manager, PrefixCacheStore):
        apc_manager.touch(prompt, list(boundaries), extra_hash=extra_hash)
        return
    b1_cache = getattr(apc_manager, "_heylook_b1_cache", None)
    if b1_cache is not None:
        b1_cache.touch(prompt, list(boundaries), extra_hash=extra_hash)


_MEDIA_TOKEN_ID_ATTRS = (
    "image_token_id",
    "image_token_index",
    "video_token_id",
    "video_token_index",
    "audio_token_id",
    "audio_token_index",
)
_IMAGE_TOKEN_ID_ATTRS = ("image_token_id", "image_token_index")
_VIDEO_TOKEN_ID_ATTRS = ("video_token_id", "video_token_index")
_START_MEDIA_DELIM_ATTRS = (
    "vision_start_token_id",
    "boi_token_id",
    "image_start_token_id",
    "video_start_token_id",
)
_END_MEDIA_DELIM_ATTRS = (
    "vision_end_token_id",
    "eoi_token_id",
    "image_end_token_id",
    "video_end_token_id",
)
_START_MEDIA_DELIM_STR_ATTRS = (
    "image_start_token",
    "vision_start_token",
    "vid_start_token",
    "video_start_token",
)
_END_MEDIA_DELIM_STR_ATTRS = (
    "image_end_token",
    "vision_end_token",
    "vid_end_token",
    "video_end_token",
)


def _is_mock_or_none(obj: Any) -> bool:
    return obj is None or "unittest.mock" in type(obj).__module__


def _collect_token_id_attrs(
    model: Any, processor: Any, attrs: tuple[str, ...]
) -> set[int]:
    lm = None if _is_mock_or_none(model) else getattr(model, "language_model", None)
    model_cfg = None if _is_mock_or_none(model) else getattr(model, "config", None)
    lm_cfg = None if _is_mock_or_none(lm) else getattr(lm, "config", None)
    ids: set[int] = set()
    for holder in (model_cfg, lm_cfg, processor):
        if _is_mock_or_none(holder):
            continue
        for attr in attrs:
            val = getattr(holder, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                ids.add(val)
    return ids


def image_token_ids(model: Any, processor: Any = None) -> set[int]:
    """Image placeholder token IDs across outer VLM, inner LM, and processor."""
    return _collect_token_id_attrs(model, processor, _IMAGE_TOKEN_ID_ATTRS)


def video_token_ids(model: Any, processor: Any = None) -> set[int]:
    """Video placeholder token IDs across outer VLM, inner LM, and processor."""
    return _collect_token_id_attrs(model, processor, _VIDEO_TOKEN_ID_ATTRS)


def find_logical_video_spans(
    token_ids: Sequence[int],
    video_ids: Iterable[int],
    video_grid_thw: Any,
) -> Optional[tuple[tuple[int, int], ...]]:
    """Group per-temporal-chunk video placeholder runs into one logical span per video.

    Qwen3-VL / Qwen4 emit ``grid_t`` separate ``<t.t seconds><|vision_start|><|video_pad|>...<|vision_end|>``
    groups per video; grouping those ``grid_t`` runs into ``(first_start, last_end)``
    keeps one logical span per video aligned with ``video_grid_thw`` and prevents
    prefix-cache checkpoints from splitting inside a multi-group video.
    """
    if not isinstance(video_grid_thw, mx.array) or video_grid_thw.ndim != 2 or int(video_grid_thw.shape[1]) != 3:
        return None
    grid_rows = [[int(x) for x in row] for row in video_grid_thw.tolist()]
    if not grid_rows or any(t <= 0 or h <= 0 or w <= 0 for t, h, w in grid_rows):
        return None
    raw_spans = find_media_spans(token_ids, video_ids)
    if not raw_spans:
        return None
    if len(raw_spans) == len(grid_rows):
        return raw_spans
    total_t = sum(t for t, _, _ in grid_rows)
    if len(raw_spans) == total_t:
        logical: list[tuple[int, int]] = []
        off = 0
        for t, _, _ in grid_rows:
            logical.append((raw_spans[off][0], raw_spans[off + t - 1][1]))
            off += t
        return tuple(logical)
    return None


def _collect_string_token_ids(processor: Any, attrs: tuple[str, ...]) -> set[int]:
    if _is_mock_or_none(processor):
        return set()
    tokenizer = getattr(processor, "tokenizer", None)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if _is_mock_or_none(tokenizer) or not callable(convert):
        return set()
    unk_id = getattr(tokenizer, "unk_token_id", None)
    ids: set[int] = set()
    for attr in attrs:
        tok_str = getattr(processor, attr, None)
        if not isinstance(tok_str, str) or not tok_str:
            continue
        try:
            tok_id = convert(tok_str)
        except Exception:
            continue
        if (
            isinstance(tok_id, int)
            and not isinstance(tok_id, bool)
            and tok_id >= 0
            and tok_id != unk_id
        ):
            ids.add(tok_id)
    return ids


def media_delimiter_token_ids(
    model: Any, processor: Any = None
) -> tuple[set[int], set[int]]:
    """Return ``(start_delims, end_delims)`` surrounding image spans."""
    starts = _collect_token_id_attrs(model, processor, _START_MEDIA_DELIM_ATTRS)
    ends = _collect_token_id_attrs(model, processor, _END_MEDIA_DELIM_ATTRS)
    starts.update(_collect_string_token_ids(processor, _START_MEDIA_DELIM_STR_ATTRS))
    ends.update(_collect_string_token_ids(processor, _END_MEDIA_DELIM_STR_ATTRS))
    return starts, ends


def find_media_spans(
    token_ids: Sequence[int], media_ids: Iterable[int]
) -> tuple[tuple[int, int], ...]:
    """Return contiguous media placeholder spans as half-open ``(start, end)`` ranges."""
    id_set = {int(t) for t in media_ids}
    if not id_set:
        return ()
    spans: list[tuple[int, int]] = []
    start: Optional[int] = None
    for idx, tok in enumerate(token_ids):
        if int(tok) in id_set:
            if start is None:
                start = idx
        elif start is not None:
            spans.append((start, idx))
            start = None
    if start is not None:
        spans.append((start, len(token_ids)))
    return tuple(spans)


def adjust_prefix_outside_media_spans(
    desired_prefix_len: int,
    spans: Sequence[tuple[int, int]],
    *,
    max_prefix_tokens: int,
) -> int:
    """Keep ``desired_prefix_len`` unless it splits inside a media span.

    When ``s < m < e``, advances to ``e`` (or falls back to ``s`` if ``e``
    exceeds ``max_prefix_tokens``). Unlike ``adjust_prefix_to_text_suffix_boundary``,
    this allows checkpoints BEFORE later images so prefix-scoped APC can reuse
    system prompts and earlier pinned images when a new webcam frame arrives.
    """
    m = int(desired_prefix_len)
    if m <= 0 or max_prefix_tokens <= 0:
        return 0
    for s, e in spans:
        if s < m < e:
            if e <= max_prefix_tokens:
                m = e
            elif s > 0:
                m = s
            else:
                return 0
            break
    return m if 0 < m <= max_prefix_tokens else 0


def media_span_boundaries(
    prompt_list: Sequence[int],
    spans: Sequence[tuple[int, int]],
    start_delims: set[int],
    end_delims: set[int],
    *,
    max_prefix_tokens: int,
) -> list[int]:
    """Candidate checkpoint lengths right before and after image spans.

    Placing a checkpoint right BEFORE a span's opening delimiter (e.g.
    ``<|vision_start|>``) lets recurrent models (DeltaNet) restore cleanly when
    a later turn strips or replaces that image; placing one right AFTER the
    closing delimiter caches pinned reference images (like a Turn-0 avatar).
    """
    if not spans or max_prefix_tokens <= 0:
        return []
    selected = spans if len(spans) <= 4 else (spans[0], spans[-1])
    out: list[int] = []
    seen: set[int] = set()
    n = len(prompt_list)
    for s, e in selected:
        pre = s - 1 if (s > 0 and int(prompt_list[s - 1]) in start_delims) else s
        post = e + 1 if (e < n and int(prompt_list[e]) in end_delims) else e
        for cand in (pre, post):
            if (
                0 < cand <= max_prefix_tokens
                and cand not in seen
                and not any(sp_s < cand < sp_e for sp_s, sp_e in spans)
            ):
                seen.add(cand)
                out.append(cand)
    return out


def _stable_int_hash(*values: int) -> int:
    h = hashlib.sha256()
    for value in values:
        h.update(int(value & ((1 << 64) - 1)).to_bytes(8, "little"))
    return int.from_bytes(h.digest()[:8], "little", signed=True)


def _tenant_scoped_hash(tenant: Optional[str], payload_hash: int = 0) -> int:
    if not tenant:
        return int(payload_hash)
    tenant_bytes = str(tenant).encode("utf-8")
    h = hashlib.sha256()
    h.update(len(tenant_bytes).to_bytes(4, "little"))
    h.update(tenant_bytes)
    h.update(int(payload_hash & ((1 << 64) - 1)).to_bytes(8, "little"))
    return int.from_bytes(h.digest()[:8], "little", signed=True)


def _tensor_content_hash(t: Any) -> int:
    """Lossless content hash of a tensor: canonical shape + NumPy dtype + exact bytes.

    Normalizes ``mx.array`` and ``np.ndarray`` identically (via ``raw.dtype.str``)
    so a single stacked image tensor and an item inside a ragged list of NumPy
    arrays hash to the exact same 64-bit digest.
    """
    import numpy as np

    if isinstance(t, mx.array):
        mx.eval(t)
        try:
            raw = np.ascontiguousarray(np.asarray(t))
        except Exception:
            raw = np.ascontiguousarray(np.asarray(t.astype(mx.float32)))
    else:
        raw = np.ascontiguousarray(np.asarray(t))
    h = hashlib.sha256()
    h.update(repr(tuple(raw.shape)).encode("utf-8"))
    h.update(raw.dtype.str.encode("utf-8"))
    h.update(raw.tobytes())
    return int.from_bytes(h.digest()[:8], "little", signed=True)


def _hash_payload(payload: Any) -> Optional[int]:
    if payload is None:
        return None
    if isinstance(payload, (list, tuple)):
        folded = _SEED_PARENT_HASH
        seen = False
        for item in payload:
            sub = _hash_payload(item)
            if sub is not None:
                folded = _stable_int_hash(folded, sub)
                seen = True
        return folded if seen else None
    import numpy as np

    if isinstance(payload, (mx.array, np.ndarray)):
        return _tensor_content_hash(payload)
    return hash_image_payload(image_ref=payload)


def _unique_uncacheable_salt() -> int:
    """Return a non-zero random 64-bit signed int so failed media/dep hashes never collide."""
    return int.from_bytes(os.urandom(8), "little", signed=True) or 1


def hash_image_payload(
    pixel_values: Any = None,
    image_ref: Any = None,
) -> int:
    """Stable 64-bit content hash of an image tensor, list of tensors, or ref."""
    if pixel_values is not None:
        try:
            if isinstance(pixel_values, (list, tuple)):
                folded = _hash_payload(pixel_values)
                if folded is not None:
                    return folded
            return _tensor_content_hash(pixel_values)
        except Exception as exc:
            logging.warning(
                "hash_image_payload: failed to hash pixel_values (%s); using unique non-reusable salt",
                type(exc).__name__,
                exc_info=True,
            )
            if image_ref is None:
                return _unique_uncacheable_salt()
    if image_ref is None:
        return 0
    if isinstance(image_ref, (list, tuple)):
        h = _SEED_PARENT_HASH
        for it in image_ref:
            h = _stable_int_hash(h, hash_image_payload(image_ref=it))
        return h
    if isinstance(image_ref, str):
        digest = hashlib.sha256(image_ref.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little", signed=True)
    if isinstance(image_ref, bytes):
        return int.from_bytes(
            hashlib.sha256(image_ref).digest()[:8], "little", signed=True
        )
    digest = hashlib.sha256(repr(image_ref).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=True)


def model_key_dependencies(model: Any = None, processor: Any = None) -> tuple[int, ...]:
    """Fold any model/processor-declared ``apc_key_dependencies()`` into salts."""
    deps: list[int] = []
    for obj in (model, processor):
        if obj is None:
            continue
        hook = getattr(obj, "apc_key_dependencies", None)
        if not callable(hook):
            continue
        try:
            for dep in hook() or ():
                sub = _hash_payload(dep)
                if sub is not None:
                    deps.append(sub)
        except Exception as exc:
            logging.warning(
                "model_key_dependencies: apc_key_dependencies failed on %s (%s); "
                "folding unique non-reusable salt",
                type(obj).__name__,
                type(exc).__name__,
                exc_info=True,
            )
            deps.append(_unique_uncacheable_salt())
    return tuple(deps)


def semantic_extra_hash(
    *,
    tenant: Optional[str] = None,
    image_hash: int = 0,
    media: Optional[dict[str, Any]] = None,
    model: Any = None,
    processor: Any = None,
) -> int:
    """Complete prefix-cache salt from image, non-token media, and model deps."""
    folded = int(image_hash)
    if media:
        for key in sorted(media):
            sub = _hash_payload(media[key])
            if sub is not None:
                folded = _stable_int_hash(folded, _hash_payload(key) or 0, sub)
    for dep in model_key_dependencies(model, processor):
        folded = _stable_int_hash(folded, dep)
    return _tenant_scoped_hash(tenant, folded)


def multimodal_token_ids_from_config(config: Any) -> set[int]:
    """Return token IDs that represent media placeholders on a model config."""
    ids: set[int] = set()
    for attr in (
        "image_token_id",
        "image_token_index",
        "video_token_id",
        "video_token_index",
    ):
        token_id = getattr(config, attr, None)
        if token_id is not None and not isinstance(token_id, bool):
            ids.add(int(token_id))
    if (
        getattr(config, "model_type", None) == "deepseek_v4"
        and int(getattr(config, "vision_n_layers", 0) or 0) > 0
    ):
        vocab_size = int(getattr(config, "vocab_size"))
        ids.update(range(vocab_size, vocab_size + 5))
    return ids


def adjust_prefix_to_text_suffix_boundary(
    token_ids: Sequence[int],
    desired_prefix_len: int,
    media_token_ids: Iterable[int],
    *,
    max_prefix_tokens: Optional[int] = None,
) -> int:
    """Move a prefix boundary forward until its suffix contains no media tokens."""
    max_len = len(token_ids) - 1 if max_prefix_tokens is None else int(max_prefix_tokens)
    if max_len <= 0 or int(desired_prefix_len) <= 0:
        return 0
    spans = find_media_spans(token_ids, media_token_ids)
    safe_min = max((end for _start, end in spans), default=0)
    prefix_len = max(int(desired_prefix_len), safe_min)
    if prefix_len > max_len:
        return 0
    return prefix_len


def multimodal_token_ids(model: Any, processor: Any = None) -> set[int]:
    """Collect media placeholder token IDs across outer VLM, inner LM, and processor."""
    lm = None if _is_mock_or_none(model) else getattr(model, "language_model", None)
    model_cfg = None if _is_mock_or_none(model) else getattr(model, "config", None)
    lm_cfg = None if _is_mock_or_none(lm) else getattr(lm, "config", None)

    ids: set[int] = set()
    for cfg in (model_cfg, lm_cfg):
        if not _is_mock_or_none(cfg):
            ids.update(multimodal_token_ids_from_config(cfg))
    for holder in (model_cfg, lm_cfg, processor):
        if _is_mock_or_none(holder):
            continue
        for attr in _MEDIA_TOKEN_ID_ATTRS:
            val = getattr(holder, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                ids.add(val)
    return ids


def apc_is_empty(apc_manager) -> bool:
    """True when the model's prefix cache currently holds zero snapshots."""
    if apc_manager is None:
        return False
    is_empty = getattr(apc_manager, "is_empty", None)
    if callable(is_empty):
        return bool(is_empty())
    b1_cache = getattr(apc_manager, "_heylook_b1_cache", None)
    if b1_cache is not None:
        return bool(b1_cache.is_empty())
    return False


def semantic_hash(raw_inputs: dict, model, processor) -> int:
    """Content-addressed salt for image, audio, video, and model/processor identity."""
    pixel_values = raw_inputs.get("pixel_values")
    image_hash = (
        hash_image_payload(pixel_values=pixel_values)
        if pixel_values is not None
        else 0
    )
    return semantic_extra_hash(
        image_hash=image_hash,
        media={
            "audio": raw_inputs.get("input_features"),
            "video": raw_inputs.get("pixel_values_videos"),
        },
        model=model.language_model,
        processor=processor,
    )


def _fold_media_salt(parent_salt: int, item_hash: int) -> int:
    digest = hashlib.sha256(
        f"heylook_prefix_media_v1:{int(parent_salt)}:{int(item_hash)}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little", signed=True)


def _extract_per_image_hashes(
    raw_inputs: dict[str, Any],
    spans: Sequence[tuple[int, int]],
    per_image_keys: Optional[Sequence[str]] = None,
) -> Optional[tuple[int, ...]]:
    """Derive one stable 64-bit content hash per image span in prompt order."""
    n_images = len(spans)
    if n_images <= 0:
        return ()
    pixel_values = raw_inputs.get("pixel_values")
    if pixel_values is None:
        return None

    # Layout 1: Qwen3.5 / Qwen4 / Qwen3VL (patch rows partitioned by image_grid_thw).
    image_grid_thw = raw_inputs.get("image_grid_thw")
    if isinstance(image_grid_thw, mx.array) and isinstance(pixel_values, mx.array):
        if image_grid_thw.ndim == 2 and int(image_grid_thw.shape[0]) == n_images and int(image_grid_thw.shape[1]) == 3:
            grid_rows = [[int(x) for x in row] for row in image_grid_thw.tolist()]
            patch_counts = [t * h * w for t, h, w in grid_rows]
            if sum(patch_counts) == int(pixel_values.shape[0]) and all(p > 0 for p in patch_counts):
                hashes: list[int] = []
                off = 0
                for (t, h, w), p in zip(grid_rows, patch_counts):
                    pv_hash = hash_image_payload(pixel_values=pixel_values[off : off + p])
                    grid_digest = int.from_bytes(
                        hashlib.sha256(f"{t}x{h}x{w}".encode("ascii")).digest()[:8],
                        "little",
                        signed=True,
                    )
                    hashes.append(_fold_media_salt(pv_hash, grid_digest))
                    off += p
                return tuple(hashes)

    # Layout 2: List/tuple of per-image pixel arrays (e.g. Gemma 4 variable-size list).
    image_pos = raw_inputs.get("image_position_ids")
    if isinstance(pixel_values, (list, tuple)) and len(pixel_values) == n_images:
        pos_list = (
            image_pos
            if isinstance(image_pos, (list, tuple)) and len(image_pos) == n_images
            else None
        )
        hashes = []
        for idx, pv_i in enumerate(pixel_values):
            pos_i = pos_list[idx] if pos_list is not None else None
            # Squeeze redundant leading batch-1 axis so Layout 2 matches Layout 3 slices.
            if getattr(pv_i, "ndim", 0) == 4 and int(pv_i.shape[0]) == 1:
                pv_i = pv_i[0]
            if pos_i is not None:
                if getattr(pv_i, "ndim", 0) == 3 and int(pv_i.shape[0]) == 1:
                    pv_i = pv_i[0]
                if getattr(pos_i, "ndim", 0) == 3 and int(pos_i.shape[0]) == 1:
                    pos_i = pos_i[0]
                if (
                    getattr(pv_i, "ndim", 0) == 2
                    and getattr(pos_i, "ndim", 0) == 2
                    and int(pos_i.shape[0]) == int(pv_i.shape[0])
                ):
                    import numpy as np

                    pos_arr = (
                        np.asarray(pos_i)
                        if not isinstance(pos_i, mx.array)
                        else None
                    )
                    if pos_arr is not None:
                        valid = int(np.sum(np.all(pos_arr != -1, axis=-1)))
                    else:
                        valid = int(mx.sum(mx.all(pos_i != -1, axis=-1)).item())
                    if 0 < valid < int(pos_i.shape[0]):
                        pv_i = pv_i[:valid, :]
                        pos_i = pos_i[:valid, :]
            h_i = hash_image_payload(pixel_values=pv_i)
            if pos_i is not None:
                h_i = _fold_media_salt(h_i, hash_image_payload(pixel_values=pos_i))
            hashes.append(h_i)
        return tuple(hashes)

    # Layout 3: Batched array [N_images, ...] (Gemma 4 padded 3D patches or 4D images).
    if isinstance(pixel_values, mx.array) and pixel_values.ndim >= 3 and int(pixel_values.shape[0]) == n_images:
        has_pos = (
            isinstance(image_pos, mx.array)
            and image_pos.ndim == 3
            and int(image_pos.shape[0]) == n_images
            and pixel_values.ndim == 3
            and int(image_pos.shape[1]) == int(pixel_values.shape[1])
        )
        hashes = []
        for idx in range(n_images):
            pv_i = pixel_values[idx]
            pos_i = image_pos[idx] if has_pos else None
            if pos_i is not None:
                # Trim trailing -1 batch padding so an image hashes identically
                # whether sent alone or alongside a larger image in the same batch.
                valid = int(mx.sum(mx.all(pos_i != -1, axis=-1)).item())
                if 0 < valid < int(pos_i.shape[0]):
                    pv_i = pv_i[:valid, :]
                    pos_i = pos_i[:valid, :]
            h_i = hash_image_payload(pixel_values=pv_i)
            if pos_i is not None:
                h_i = _fold_media_salt(h_i, hash_image_payload(pixel_values=pos_i))
            hashes.append(h_i)
        return tuple(hashes)

    # Layout 4: Fallback to per-image PIL content keys + span token length.
    if per_image_keys is not None and len(per_image_keys) == n_images:
        hashes = []
        for key_i, (s, e) in zip(per_image_keys, spans):
            digest = hashlib.sha256(f"{key_i}:{e - s}".encode("utf-8")).digest()
            hashes.append(int.from_bytes(digest[:8], "little", signed=True))
        return tuple(hashes)

    return None


def _extract_per_video_hashes(
    raw_inputs: dict[str, Any],
    spans: Sequence[tuple[int, int]],
    per_video_keys: Optional[Sequence[str]] = None,
) -> Optional[tuple[int, ...]]:
    """Derive one stable 64-bit content hash per logical video span in prompt order."""
    n_videos = len(spans)
    if n_videos <= 0:
        return ()
    pv_videos = raw_inputs.get("pixel_values_videos")
    video_grid_thw = raw_inputs.get("video_grid_thw")
    if pv_videos is None:
        return None

    if (
        isinstance(video_grid_thw, mx.array)
        and isinstance(pv_videos, mx.array)
        and video_grid_thw.ndim == 2
        and int(video_grid_thw.shape[0]) == n_videos
        and int(video_grid_thw.shape[1]) == 3
    ):
        grid_rows = [[int(x) for x in row] for row in video_grid_thw.tolist()]
        patch_counts = [t * h * w for t, h, w in grid_rows]
        if sum(patch_counts) == int(pv_videos.shape[0]) and all(p > 0 for p in patch_counts):
            hashes: list[int] = []
            off = 0
            for (t, h, w), p in zip(grid_rows, patch_counts):
                pv_hash = hash_image_payload(pixel_values=pv_videos[off : off + p])
                grid_digest = int.from_bytes(
                    hashlib.sha256(f"vid:{t}x{h}x{w}".encode("ascii")).digest()[:8],
                    "little",
                    signed=True,
                )
                hashes.append(_fold_media_salt(pv_hash, grid_digest))
                off += p
            return tuple(hashes)

    if per_video_keys is not None and len(per_video_keys) == n_videos:
        hashes = []
        for key_i, (s, e) in zip(per_video_keys, spans):
            digest = hashlib.sha256(f"vid:{key_i}:{e - s}".encode("utf-8")).digest()
            hashes.append(int.from_bytes(digest[:8], "little", signed=True))
        return tuple(hashes)
    return None


@dataclass(frozen=True)
class PrefixMediaSalt:
    """Prefix-scoped APC media salt for ``PrefixCacheStore`` and ``b1_runner``.

    Maps any prefix length ``m`` to the cumulative salt of ONLY the media spans
    that end at or before ``m``. Callable so it plugs straight into
    ``PrefixCacheStore.lookup_full(..., extra_hash_fn=salt_plan)`` with O(1)
    hash-set and length-range pruning.
    """

    base_salt: int
    spans: tuple[tuple[int, int], ...]
    chain_hashes: tuple[int, ...]
    per_image_hashes: tuple[int, ...]
    fallback_salt: Optional[int] = None

    @property
    def allows_media_suffix(self) -> bool:
        return self.fallback_salt is None

    @property
    def full_salt(self) -> int:
        if self.fallback_salt is not None:
            return self.fallback_salt
        return self.chain_hashes[-1]

    @property
    def valid_hashes(self) -> frozenset[int]:
        if self.fallback_salt is not None:
            return frozenset((self.fallback_salt,))
        return frozenset(self.chain_hashes)

    def salt_for_len(self, prefix_len: int) -> int:
        if self.fallback_salt is not None:
            return self.fallback_salt
        if not self.spans:
            return self.chain_hashes[0]
        ends = tuple(e for _, e in self.spans)
        count = bisect_right(ends, int(prefix_len))
        return self.chain_hashes[count]

    def __call__(self, prefix_len: int) -> int:
        return self.salt_for_len(prefix_len)

    def is_valid_boundary(self, prefix_len: int) -> bool:
        m = int(prefix_len)
        return not any(s < m < e for s, e in self.spans)

    def length_range_for_hash(
        self, entry_hash: int
    ) -> Optional[tuple[int, Optional[int]]]:
        """Inclusive ``(min_len, max_len_or_none)`` where ``salt_for_len(m) == entry_hash``."""
        if self.fallback_salt is not None:
            return (0, None) if entry_hash == self.fallback_salt else None
        if not self.spans:
            return (0, None) if entry_hash == self.chain_hashes[0] else None
        lo_best: Optional[int] = None
        hi_best: Optional[int] = None
        unbounded = False
        n_spans = len(self.spans)
        for idx, h in enumerate(self.chain_hashes):
            if h != entry_hash:
                continue
            seg_lo = 0 if idx == 0 else self.spans[idx - 1][1]
            seg_hi = None if idx == n_spans else self.spans[idx][0]
            lo_best = seg_lo if lo_best is None else min(lo_best, seg_lo)
            if seg_hi is None:
                unbounded = True
            elif not unbounded:
                hi_best = seg_hi if hi_best is None else max(hi_best, seg_hi)
        if lo_best is None:
            return None
        return (lo_best, None if unbounded else hi_best)


def build_prefix_media_salt(
    prompt_list: Sequence[int],
    raw_inputs: dict[str, Any],
    model: Any,
    processor: Any,
    *,
    media_ids: Optional[set[int]] = None,
    per_image_keys: Optional[Sequence[str]] = None,
    per_video_keys: Optional[Sequence[str]] = None,
    salt_mixer: Optional[Callable[[int], int]] = None,
) -> PrefixMediaSalt:
    """Build a prefix-scoped media salt plan for ``prompt_list`` and ``raw_inputs``.

    Text-only prefixes (lengths before the first image/video) use the exact same
    salt as a text-only request, so an image or video turn reuses text-only and
    pinned-image system/history checkpoints. Falls back fail-closed to the
    legacy whole-request salt for unsplit media (audio or misaligned layouts).
    """
    mix = salt_mixer if salt_mixer is not None else (lambda h: h)
    has_audio_media = any(
        raw_inputs.get(k) is not None
        for k in ("input_features", "audio_features")
    )
    if has_audio_media:
        legacy = int(mix(semantic_hash(raw_inputs, model, processor)))
        all_spans = find_media_spans(prompt_list, media_ids or ())
        return PrefixMediaSalt(
            base_salt=legacy,
            spans=all_spans,
            chain_hashes=(legacy,),
            per_image_hashes=(),
            fallback_salt=legacy,
        )

    has_images = raw_inputs.get("pixel_values") is not None
    has_videos = raw_inputs.get("pixel_values_videos") is not None
    if not has_images and not has_videos:
        base = int(mix(semantic_hash(raw_inputs, model, processor)))
        return PrefixMediaSalt(
            base_salt=base,
            spans=(),
            chain_hashes=(base,),
            per_image_hashes=(),
        )

    combined: list[tuple[tuple[int, int], int]] = []
    aligned = True

    if has_images:
        img_ids = image_token_ids(model, processor)
        if not img_ids and media_ids and not has_videos:
            img_ids = set(media_ids)
        img_spans = find_media_spans(prompt_list, img_ids)
        per_img_hashes = _extract_per_image_hashes(
            raw_inputs, img_spans, per_image_keys=per_image_keys
        )
        if img_spans and per_img_hashes is not None and len(per_img_hashes) == len(img_spans):
            combined.extend(zip(img_spans, per_img_hashes))
        else:
            aligned = False

    if aligned and has_videos:
        vid_ids = video_token_ids(model, processor)
        vid_spans = find_logical_video_spans(
            prompt_list, vid_ids, raw_inputs.get("video_grid_thw")
        )
        per_vid_hashes = (
            _extract_per_video_hashes(raw_inputs, vid_spans, per_video_keys=per_video_keys)
            if vid_spans
            else None
        )
        if vid_spans and per_vid_hashes is not None and len(per_vid_hashes) == len(vid_spans):
            combined.extend(zip(vid_spans, per_vid_hashes))
        else:
            aligned = False

    if aligned and combined:
        combined.sort(key=lambda pair: pair[0][0])
        ordered_spans = tuple(sp for sp, _ in combined)
        ordered_hashes = tuple(h for _, h in combined)
        base_raw = {
            k: v
            for k, v in raw_inputs.items()
            if k not in ("pixel_values", "pixel_values_videos", "input_features", "audio_features")
        }
        raw_base = semantic_hash(base_raw, model, processor)
        raw_chain = [raw_base]
        for mh in ordered_hashes:
            raw_chain.append(_fold_media_salt(raw_chain[-1], mh))
        mixed_chain = tuple(int(mix(h)) for h in raw_chain)
        return PrefixMediaSalt(
            base_salt=mixed_chain[0],
            spans=ordered_spans,
            chain_hashes=mixed_chain,
            per_image_hashes=ordered_hashes,
        )

    legacy = int(mix(semantic_hash(raw_inputs, model, processor)))
    fallback_spans = find_media_spans(prompt_list, media_ids or ())
    return PrefixMediaSalt(
        base_salt=legacy,
        spans=fallback_spans,
        chain_hashes=(legacy,),
        per_image_hashes=(),
        fallback_salt=legacy,
    )


def apc_memory_pressure(apc_manager, *, consume: bool = True) -> Optional[str]:
    """Why this model's prefix cache is holding back for memory, or None.

    Reads ``memory_evictions`` since the last request plus current Metal
    headroom against ``memory_reserve_bytes``. Pass ``consume=False`` on a
    cache hit so prior evictions stay visible to the next miss. Never raises.
    """
    try:
        count = int(apc_manager.stats_snapshot().get("memory_evictions") or 0)
        b1_cache = getattr(apc_manager, "_heylook_b1_cache", None)
        if b1_cache is not None and b1_cache is not apc_manager:
            count += int(b1_cache.stats_snapshot().get("memory_evictions") or 0)
        seen = int(getattr(apc_manager, "_heylook_evictions_seen", 0) or 0)
        if seen > count:
            seen = 0
        if consume:
            setattr(apc_manager, "_heylook_evictions_seen", count)
        headroom_fn = getattr(apc_manager, "memory_headroom_bytes", None)
        if not callable(headroom_fn):
            headroom_fn = getattr(apc_manager, "_memory_headroom", None)
        headroom = headroom_fn() if callable(headroom_fn) else None
        reserve = int(getattr(apc_manager, "memory_reserve_bytes", 0) or 0)
    except Exception:  # noqa: BLE001 - a report detail, never a failure
        return None
    if count > seen:
        return (f"the prefix cache evicted {count - seen} entries for lack of memory "
                f"headroom since this model's last request")
    if headroom is not None and reserve > 0 and int(headroom) < reserve:
        return (f"the prefix cache stores nothing: memory headroom {int(headroom) / 2**30:.1f} GiB "
                f"is below its {reserve / 2**30:.1f} GiB reserve (something else holds the memory)")
    return None


def cache_report(
    prompt_tokens: int,
    cached_tokens: Optional[int],
    *,
    cold: bool = False,
    has_media: bool = False,
    memory: Optional[str] = None,
    vision_cached_images: Optional[int] = None,
    vision_total_images: Optional[int] = None,
    vision_feature_hits: Optional[int] = None,
    vision_prefix_skipped: Optional[int] = None,
    miss_reason: Optional[str] = None,
    best_rejected_len: int = 0,
    best_rejected_reason: Optional[str] = None,
) -> Optional[CacheReport]:
    """The request's CacheReport from APC's cached count (whole-prompt
    normalized like every engine). None when APC reported nothing.

    A miss says why when the engine can know: ``memory`` (APC is holding
    back for lack of memory headroom, :func:`apc_memory_pressure`; it wins,
    because it is also why the cache is cold or has lost the matching
    prefix), ``cold`` (the model's prefix cache held nothing when the request
    started), granular store diagnostics (``bos_mismatch``, ``rank_evicted``,
    ``rotating_min_match_len``, ``recurrent_no_exact_match``,
    ``boundary_rejected``, ``prompt_too_short``, ``salt_mismatch``,
    ``no_common_prefix``), or ``new_image_set`` (media salt mismatch or
    legacy media miss with no store diagnostic)."""
    if cached_tokens is None:
        return None
    cached = max(0, min(int(cached_tokens), prompt_tokens))
    vis_kw: dict[str, Any] = {}
    if vision_total_images is not None:
        vis_kw["vision_cached_images"] = vision_cached_images
        vis_kw["vision_total_images"] = vision_total_images
        if vision_feature_hits is not None:
            vis_kw["vision_feature_hits"] = vision_feature_hits
        if vision_prefix_skipped is not None:
            vis_kw["vision_prefix_skipped"] = vision_prefix_skipped
    if cached:
        reason = None
        if best_rejected_len > cached and best_rejected_reason:
            reason = (
                f"stopped at {cached} tokens (longer {best_rejected_len}-token prefix "
                f"skipped: {best_rejected_reason})"
            )
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached,
            outcome="reused",
            reason=reason,
            **vis_kw,
        )
    if memory:
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="memory",
            reason=memory,
            **vis_kw,
        )
    if cold or miss_reason == "empty":
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="cold",
            reason="this model's prefix cache was empty",
            **vis_kw,
        )
    if miss_reason == "rank_evicted":
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="rank_evicted",
            reason="pipeline worker rank evicted the matching prefix snapshot",
            **vis_kw,
        )
    if miss_reason == "bos_mismatch":
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="bos_mismatch",
            reason="leading BOS token differed from stored prefix entries",
            **vis_kw,
        )
    if miss_reason == "prompt_too_short":
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="prompt_too_short",
            reason="prompt is too short for prefix reuse",
            **vis_kw,
        )
    if miss_reason == "rotating_min_match_len":
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="rotating_min_match_len",
            reason=(
                f"shared prefix ({best_rejected_len} tokens) is shorter than "
                "the rotating window reuse floor"
            ),
            **vis_kw,
        )
    if miss_reason == "recurrent_no_exact_match":
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="recurrent_no_exact_match",
            reason=(
                "recurrent cache layers require an exact checkpoint match "
                f"(longest shared prefix was {best_rejected_len} tokens)"
            ),
            **vis_kw,
        )
    if miss_reason == "boundary_rejected":
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="boundary_rejected",
            reason=(
                f"shared prefix ({best_rejected_len} tokens) fell inside a media "
                "span or disallowed suffix boundary"
            ),
            **vis_kw,
        )
    if miss_reason == "salt_mismatch":
        if has_media:
            return CacheReport(
                prompt_tokens=prompt_tokens,
                cached_tokens=0,
                outcome="miss",
                cause="new_image_set",
                reason=(
                    "no stored prefix matched before or including this "
                    "request's media salt"
                ),
                **vis_kw,
            )
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="salt_mismatch",
            reason="stored prefix cache salt did not match this request",
            **vis_kw,
        )
    if miss_reason == "no_common_prefix":
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="no_common_prefix",
            reason="no stored prefix shared leading tokens with this prompt",
            **vis_kw,
        )
    if has_media:
        return CacheReport(
            prompt_tokens=prompt_tokens,
            cached_tokens=0,
            outcome="miss",
            cause="new_image_set",
            reason=(
                "no stored prefix matched before or including this "
                "request's images"
            ),
            **vis_kw,
        )
    return CacheReport(
        prompt_tokens=prompt_tokens,
        cached_tokens=0,
        outcome="miss",
        reason="no stored prefix matched this prompt",
        **vis_kw,
    )


def drafting_blocker_info(
    processors: list,
    *,
    draft_kind: Optional[str] = None,
    prompt_tokens: int = 0,
    draft_max_context: Optional[int] = None,
    loop_contrast: Optional[float] = None,
    layer_contrast: Optional[float] = None,
    b1_dflash_penalties: bool = True,
    pipeline_parallel: bool = False,
) -> Optional[tuple[str, str]]:
    """Return ``(code, reason)`` for why this request cannot draft, or ``None`` when it can.

    Stateless generated-token penalty processors tagged ``_heylook_mtp_safe``
    (``presence_penalty``, ``repetition_penalty``) draft on ``b1_runner`` for
    both ``mtp`` and ``dflash``, executing per verification position inside
    ``speculative_verify.verify_speculative_round``. Stateful/untagged
    processors (structured output, custom logit bias), ``draft_max_context``
    overruns, and ``loop_contrast > 0`` / ``layer_contrast > 0`` disable
    drafting for the request.
    """
    if pipeline_parallel:
        return (
            "pipeline_parallel",
            "distributed pipeline mode runs undrafted (B=1)",
        )
    if loop_contrast is not None and float(loop_contrast) > 0.0:
        return (
            "loop_contrast",
            f"loop_contrast decoding is active (loop_contrast={float(loop_contrast):g})",
        )
    if layer_contrast is not None and float(layer_contrast) > 0.0:
        return (
            "layer_contrast",
            f"layer_contrast decoding is active (layer_contrast={float(layer_contrast):g})",
        )
    if processors:
        penalty_supported = b1_dflash_penalties and draft_kind in ("mtp", "dflash")
        if not (
            penalty_supported
            and all(getattr(p, "_heylook_mtp_safe", False) for p in processors)
        ):
            return (
                "logits_processor",
                "a logits processor (structured output, logit bias or non-MTP drafter)",
            )
    if draft_max_context is not None and prompt_tokens > draft_max_context:
        return (
            "max_context",
            f"prompt length ({prompt_tokens}) exceeds draft_max_context ({draft_max_context})",
        )
    return None


def drafting_blocker(
    processors: list,
    *,
    draft_kind: Optional[str] = None,
    prompt_tokens: int = 0,
    draft_max_context: Optional[int] = None,
    loop_contrast: Optional[float] = None,
    layer_contrast: Optional[float] = None,
    b1_dflash_penalties: bool = True,
    pipeline_parallel: bool = False,
) -> Optional[str]:
    """Why this request cannot draft, as a sentence, or None when it can."""
    info = drafting_blocker_info(
        processors,
        draft_kind=draft_kind,
        prompt_tokens=prompt_tokens,
        draft_max_context=draft_max_context,
        loop_contrast=loop_contrast,
        layer_contrast=layer_contrast,
        b1_dflash_penalties=b1_dflash_penalties,
        pipeline_parallel=pipeline_parallel,
    )
    return info[1] if info is not None else None


def build_decoding_report(
    *,
    model: Any = None,
    layer_contrast: Optional[float] = None,
    loop_contrast: Optional[float] = None,
    draft_blocked: Optional[str] = None,
    thinking_loop_guard: Optional[str] = None,
) -> Optional[DecodingReport]:
    """Build a content-free ``DecodingReport`` for this request, or None if nothing is active."""
    from . import layer_cd as _layer_cd

    lc = (
        float(layer_contrast)
        if layer_contrast is not None and float(layer_contrast) > 0.0
        else None
    )
    ref_layer = (
        _layer_cd.resolve_ref_layer(model)
        if lc is not None and model is not None
        else None
    )
    loop_c = (
        float(loop_contrast)
        if loop_contrast is not None and float(loop_contrast) > 0.0
        else None
    )
    loop_g = (
        thinking_loop_guard
        if thinking_loop_guard in ("standard", "strict")
        else None
    )

    rep = DecodingReport(
        layer_contrast=lc,
        layer_contrast_ref_layer=ref_layer,
        loop_contrast=loop_c,
        draft_blocked=draft_blocked,
        thinking_loop_guard=loop_g,
    )
    return rep if rep.has_any else None


def finalize_decoding_report(
    base: Optional[DecodingReport],
    criteria: Any,
) -> Optional[DecodingReport]:
    """Attach end-of-generation loop-breaker status from ``criteria`` onto ``DecodingReport``."""
    triggered = bool(getattr(criteria, "loop_triggered", False))
    if not triggered:
        return base
    broken_at = getattr(criteria, "loop_trigger_token", None)
    guard_mode = getattr(criteria, "loop_guard", None)
    if base is None:
        rep = DecodingReport(
            thinking_loop_guard=guard_mode,
            thinking_loop_broken_at=broken_at,
        )
        return rep if rep.has_any else None
    return DecodingReport(
        layer_contrast=base.layer_contrast,
        layer_contrast_ref_layer=base.layer_contrast_ref_layer,
        loop_contrast=base.loop_contrast,
        draft_blocked=base.draft_blocked,
        thinking_loop_guard=base.thinking_loop_guard or guard_mode,
        thinking_loop_broken_at=broken_at,
    )


def generate(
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
    """Run one autoregressive MLX request via ``b1_runner.generate_b1``."""
    from . import b1_runner

    yield from b1_runner.generate_b1(
        model=model,
        processor=processor,
        apc_manager=apc_manager,
        input_ids=input_ids,
        raw_inputs=raw_inputs,
        sampler=sampler,
        embed_extras=embed_extras,
        detokenizer=detokenizer,
        processors=processors,
        stop_tokens=stop_tokens,
        max_tokens=max_tokens,
        greedy=greedy,
        abort_event=abort_event,
        continuing=continuing,
        context_length=context_length,
        prefill_step_size=prefill_step_size,
        model_id=model_id,
        reset_peak=reset_peak,
        thinking_budget=thinking_budget,
        end_thinking_criteria=end_thinking_criteria,
        shared_prefixes=shared_prefixes,
        draft=draft,
        draft_block_size=draft_block_size,
        draft_max_context=draft_max_context,
        loop_contrast=loop_contrast,
        layer_contrast=layer_contrast,
        template_info=template_info,
        thinking_enabled=thinking_enabled,
        resumes_thinking=resumes_thinking,
        post_tool_response=post_tool_response,
        cache_prompt=cache_prompt,
    )
