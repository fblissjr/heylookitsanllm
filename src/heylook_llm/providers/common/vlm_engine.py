# src/heylook_llm/providers/common/vlm_engine.py
"""One MLX request through mlx-vlm's own engine (plan W10, outcome A2).

heylook drives every MLX model with mlx-vlm's ``BatchGenerator``, one request
per generator, with mlx-vlm's automatic prefix cache (APC) held per model.
That is how mlx-vlm's own server serves requests, and it is what gives
heylook, with no upstream hooks:

- prefill progress: the prompt batch's processed-column count, read after
  every ``next()`` (private fields, the ones mlx-vlm's server reads; pinned
  by ``TestVlmEngineSurface``);
- mid-prefill cancel: ``remove(uid)`` between prefill chunks;
- cross-request reuse on every model class, restored at checkpoints taken
  during prefill (hybrid and sliding-window models) or from hashed blocks
  (plain KV models).

Everything else heylook owns stays heylook's: the sampler and the
generated-only processors (``samplers.build`` + ``generated_only``), the stop
set (checked in this loop; nothing is added to the shared tokenizer's stop
list), detokenization, timing and the per-request reports.

Rules the W10 spike established (internal/claude/w10/spike_results.md):
- The APC salt is computed the way mlx-vlm's server computes it, from the
  request's media only. Left to the generator, the salt folds in the whole
  prompt's embeddings and no two different prompts can share anything.
- Checkpoint models need a short checkpoint interval and at least three
  captures near the prompt end, or a follow-up finds nothing to restore
  (``APC_CHECKPOINT_INTERVAL_TOKENS`` / ``APC_CHECKPOINT_CAPTURES``, measured
  in the spike). The store size is a separate constant
  (``APC_CHECKPOINT_ENTRIES``; see ``install_capture_policy``).
- The APC disk tier stays off: it would write prompt- and image-derived cache
  state to disk.
- A generator is closed on the thread that created it (its stream is
  thread-local), in this generator's ``finally``.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import inspect
import logging
import os
import time
from typing import Any, Callable, Generator, Iterable, Optional, Sequence

import mlx.core as mx

from ..base import CacheReport, DecodingReport, GenerationChunk, InvalidGenerationRequest, SpecReport
from . import mlx_vlm_patches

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
# it. Under APC_MEMORY_SHARE = 0.25 on 31B, 16 entries bound at roughly half
# the byte budget (~4 conversations); 32 keeps ~8+ conversations and multiple
# system prompts warm while still bounded by APC_MEMORY_SHARE and live headroom.
APC_CHECKPOINT_ENTRIES = 32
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


def make_apc_manager():
    """A per-model, in-memory-only APC store."""
    from mlx_vlm import apc as _apc

    overrides: dict[str, Any] = {
        "checkpoint_interval_tokens": APC_CHECKPOINT_INTERVAL_TOKENS,
        "checkpoint_entries": APC_CHECKPOINT_ENTRIES,
    }
    budget = apc_memory_budget_gb(_metal_working_set_bytes())
    if budget is not None:
        overrides["memory_max_gb"] = budget
    return _apc.APCManager(disk=None, overrides=overrides)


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
    """Mark the snapshots at ``boundaries`` of this prompt as just used.

    A request restores from the latest snapshot that matches, so a
    conversation's later turns restore from the previous turn's end and never
    touch the snapshot at the end of its system prompt. That one was stored
    first, so it is the store's oldest entry and ages out after a few turns,
    and the next new conversation with the same system prompt misses. Moving
    it to the recent end whenever a prompt still contains it keeps it for as
    long as the system prompt is in use. The key is mlx-vlm's own
    (``APCManager.store_exact_cache``: the prefix's tokens and the salt,
    pinned in TestVlmEngineSurface). A snapshot that is not there is left
    alone."""
    store = getattr(apc_manager, "_exact_cache", None)
    if store is not None:
        from mlx_vlm.apc import _sequence_hash

        with apc_manager.lock:
            for n in boundaries:
                key = _sequence_hash(tuple(prompt[:n]), extra_hash, apc_manager.block_size)
                if key in store:
                    store.move_to_end(key)
    b1_cache = getattr(apc_manager, "_heylook_b1_cache", None)
    if b1_cache is not None:
        b1_cache.touch(prompt, boundaries, extra_hash=extra_hash)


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
_START_MEDIA_DELIM_ATTRS = ("vision_start_token_id", "boi_token_id", "image_start_token_id")
_END_MEDIA_DELIM_ATTRS = ("vision_end_token_id", "eoi_token_id", "image_end_token_id")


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


def media_delimiter_token_ids(
    model: Any, processor: Any = None
) -> tuple[set[int], set[int]]:
    """Return ``(start_delims, end_delims)`` surrounding image spans."""
    return (
        _collect_token_id_attrs(model, processor, _START_MEDIA_DELIM_ATTRS),
        _collect_token_id_attrs(model, processor, _END_MEDIA_DELIM_ATTRS),
    )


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


def multimodal_token_ids(model: Any, processor: Any = None) -> set[int]:
    """Collect media placeholder token IDs across outer VLM, inner LM, and processor.

    ``BatchGenerator`` receives ``model.language_model``, whose inner ``TextConfig``
    can omit outer VLM attributes (e.g. Gemma 4 ``image_token_id``/``audio_token_id``).
    """
    from mlx_vlm.apc import multimodal_token_ids_from_config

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


def install_media_token_ids(bg: Any, model: Any, processor: Any = None) -> bool:
    """Bind outer VLM + processor media token IDs onto ``bg._apc_media_token_ids``."""
    if _is_mock_or_none(bg):
        return False
    upstream = getattr(bg, "_apc_media_token_ids", None)
    if not callable(upstream):
        return False
    try:
        params = tuple(inspect.signature(upstream).parameters)
    except (TypeError, ValueError):
        return False
    if params != ():
        logging.warning(
            "install_media_token_ids stood down: _apc_media_token_ids signature changed"
        )
        return False
    extra_ids = frozenset(multimodal_token_ids(model, processor))
    if not extra_ids:
        return False
    bg._apc_media_token_ids = lambda: set(upstream()) | extra_ids
    return True


def _longest_cached_prefix_leq(apc_manager, token_ids, extra_hash: int, limit: int) -> int:
    """Length of the longest stored exact-cache prefix <= ``limit`` matching ``token_ids``."""
    store = getattr(apc_manager, "_exact_cache", None)
    if not store or limit <= 0:
        return 0
    tokens = tuple(int(t) for t in token_ids[:limit])
    lock = getattr(apc_manager, "lock", None)

    def _scan() -> int:
        best = 0
        for entry in store.values():
            if getattr(entry, "extra_hash", None) != extra_hash:
                continue
            stored = getattr(entry, "token_ids", ())
            m = len(stored)
            if best < m <= limit and tokens[:m] == stored:
                best = m
        return best

    if lock is not None:
        with lock:
            return _scan()
    return _scan()


def install_capture_policy(bg, boundaries: Iterable[int]) -> None:
    """Replace this generator's checkpoint capture rule with heylook's
    (``capture_lengths``). The coordinator is built per generator
    (``BatchGenerator.apc``), so this binds one request only. Plain KV models
    (block mode) have no checkpoints and are left alone."""
    coord = getattr(bg, "apc", None)
    if coord is None or not coord.enabled or not coord.is_checkpoint:
        return
    from mlx_vlm.apc import adjust_prefix_to_text_suffix_boundary

    bounds = tuple(boundaries)

    def lengths(token_ids, media_token_ids, *, extra_hash: int = 0, stable_prefix_len: int = 0):
        final = coord.checkpoint_len(token_ids, media_token_ids)
        if final <= 0:
            return []
        mgr = coord.manager
        adjust_fn = lambda n: adjust_prefix_to_text_suffix_boundary(
            token_ids, n, media_token_ids, max_prefix_tokens=final)
        base_bounds = [b for b in (*bounds, stable_prefix_len) if b > 0]
        base_lengths = capture_lengths(
            final, interval=mgr.checkpoint_interval_tokens, block_size=mgr.block_size,
            captures=APC_CHECKPOINT_CAPTURES, min_tokens=mgr.exact_cache_min_tokens,
            boundaries=base_bounds, adjust=adjust_fn,
            interior_stride=APC_INTERIOR_STRIDE_TOKENS,
            interior_max=APC_INTERIOR_MAX_CAPTURES,
        )
        stable = mgr.checkpoint_prefix_length(token_ids, extra_hash=extra_hash)
        if stable >= mgr.exact_cache_min_tokens:
            adj_stable = adjust_fn(stable)
            if mgr.exact_cache_min_tokens <= adj_stable < final:
                eff_interval = (
                    ((mgr.checkpoint_interval_tokens + mgr.block_size - 1) // mgr.block_size) * mgr.block_size
                    if mgr.checkpoint_interval_tokens > 0
                    else 0
                )
                prev_planned = max((k for k in base_lengths if k <= adj_stable), default=0)
                prev_cached = _longest_cached_prefix_leq(mgr, token_ids, extra_hash, adj_stable)
                prev = max(prev_planned, prev_cached)
                if eff_interval <= 0 or prev == 0 or (adj_stable - prev) >= eff_interval:
                    return sorted({*base_lengths, adj_stable})
        return base_lengths

    coord.checkpoint_lengths = lengths


def apc_is_empty(apc_manager) -> bool:
    """Did the model's prefix cache hold nothing (the ``cold`` miss cause)?
    No snapshot and no hashed block, asked of the two stores directly:
    ``stats_snapshot()`` re-counts every retained array's bytes, a cost every
    request paid for one bool. A store that is missing reads as not empty,
    so a renamed attribute never mislabels a miss as cold (the names are
    pinned in TestVlmEngineSurface)."""
    if apc_manager is None:
        return False
    b1_cache = getattr(apc_manager, "_heylook_b1_cache", None)
    if b1_cache is not None and not b1_cache.is_empty():
        return False
    return not (getattr(apc_manager, "_exact_cache", True) or getattr(apc_manager, "hash_table", True))


def semantic_hash(raw_inputs: dict, model, processor) -> int:
    """The APC salt, exactly as mlx-vlm's server computes it: the request's
    image, audio and video payloads plus the model/processor identity --
    never the token embeddings."""
    from mlx_vlm import apc as _apc

    pixel_values = raw_inputs.get("pixel_values")
    image_hash = _apc.hash_image_payload(pixel_values=pixel_values) if pixel_values is not None else 0
    return _apc.semantic_extra_hash(
        image_hash=image_hash,
        media={"audio": raw_inputs.get("input_features"),
               "video": raw_inputs.get("pixel_values_videos")},
        model=model.language_model, processor=processor)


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
    from mlx_vlm import apc as _apc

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
                    pv_hash = _apc.hash_image_payload(pixel_values=pixel_values[off : off + p])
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
            h_i = _apc.hash_image_payload(pixel_values=pv_i)
            if pos_list is not None and pos_list[idx] is not None:
                h_i = _fold_media_salt(h_i, _apc.hash_image_payload(pixel_values=pos_list[idx]))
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
            h_i = _apc.hash_image_payload(pixel_values=pv_i)
            if pos_i is not None:
                h_i = _fold_media_salt(h_i, _apc.hash_image_payload(pixel_values=pos_i))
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
    from mlx_vlm import apc as _apc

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
                pv_hash = _apc.hash_image_payload(pixel_values=pv_videos[off : off + p])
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


# memory_evictions APC had reported as of each manager's last request, so a
# request can tell evictions since then from ones already accounted for.
_MEMORY_EVICTIONS_SEEN: dict = {}


def apc_memory_pressure(apc_manager) -> Optional[str]:
    """Why this model's prefix cache is holding back for memory, or None.

    APC sizes itself to live headroom -- the smaller of the Metal working set
    minus active memory, and free RAM plus MLX's allocator cache -- and when
    that is below its reserve it evicts everything and stores nothing
    (mlx_vlm/apc.py ``_make_room``; deliberate upstream, it never risks an
    OOM). So a big model elsewhere on the machine (a resident llama-server,
    another server) silences it, and the miss that follows looks like any
    other. Two signals, both read here: memory evictions since this manager's
    last request (public ``stats_snapshot``), and headroom below the reserve
    now (private, pinned by TestVlmEngineSurface), which is the case where the
    cache was already empty and so evicts nothing. Never raises."""
    try:
        count = int(apc_manager.stats_snapshot().get("memory_evictions") or 0)
        b1_cache = getattr(apc_manager, "_heylook_b1_cache", None)
        if b1_cache is not None:
            count += int(b1_cache.stats_snapshot().get("memory_evictions") or 0)
        seen = _MEMORY_EVICTIONS_SEEN.get(id(apc_manager), 0)
        if seen > count:  # a new manager reusing a dead one's id
            seen = 0
        _MEMORY_EVICTIONS_SEEN[id(apc_manager)] = count
        headroom = int(apc_manager._memory_headroom())
        reserve = int(apc_manager.memory_reserve_bytes)
    except Exception:  # noqa: BLE001 - a report detail, never a failure
        return None
    if count > seen:
        return (f"the prefix cache evicted {count - seen} entries for lack of memory "
                f"headroom since this model's last request")
    if headroom < reserve:
        return (f"the prefix cache stores nothing: memory headroom {headroom / 2**30:.1f} GiB "
                f"is below its {reserve / 2**30:.1f} GiB reserve (something else holds the memory)")
    return None


def cache_report(prompt_tokens: int, cached_tokens: Optional[int], *,
                 cold: bool = False, has_media: bool = False,
                 memory: Optional[str] = None,
                 vision_cached_images: Optional[int] = None,
                 vision_total_images: Optional[int] = None) -> Optional[CacheReport]:
    """The request's CacheReport from APC's cached count (whole-prompt
    normalized like every engine). None when APC reported nothing.

    A miss says why when the engine can know: ``memory`` (APC is holding
    back for lack of memory headroom, :func:`apc_memory_pressure`; it wins,
    because it is also why the cache is cold or has lost the matching
    prefix), ``cold`` (the model's prefix
    cache held nothing when the request started), or ``new_image_set`` (the
    request carries images and no stored prefix matched before or including
    those images)."""
    if cached_tokens is None:
        return None
    cached = max(0, min(int(cached_tokens), prompt_tokens))
    vis_kw = (
        {"vision_cached_images": vision_cached_images, "vision_total_images": vision_total_images}
        if vision_total_images is not None
        else {}
    )
    if cached:
        return CacheReport(prompt_tokens=prompt_tokens, cached_tokens=cached, outcome="reused", **vis_kw)
    if memory:
        return CacheReport(prompt_tokens=prompt_tokens, cached_tokens=0, outcome="miss",
                           cause="memory", reason=memory, **vis_kw)
    if cold:
        return CacheReport(prompt_tokens=prompt_tokens, cached_tokens=0, outcome="miss",
                           cause="cold", reason="this model's prefix cache was empty", **vis_kw)
    if has_media:
        return CacheReport(prompt_tokens=prompt_tokens, cached_tokens=0, outcome="miss",
                           cause="new_image_set",
                           reason=("no stored prefix matched before or including this "
                                   "request's images"),
                           **vis_kw)
    return CacheReport(prompt_tokens=prompt_tokens, cached_tokens=0, outcome="miss",
                       reason="no stored prefix matched this prompt", **vis_kw)


def prefill_progress(prompt_batch, prompt_tokens: int) -> Optional[tuple[int, int]]:
    """(done, total) of THIS request's prefill work, cached prefix excluded
    (the cross-engine meaning). ``done`` is the prompt batch's processed-column
    count, which counts the uncached tail only; ``total`` is the prompt's own
    length minus the batch's cached prefix (both private fields; None when
    absent). The cached count is read off the batch because the engine's
    prompt response, which also carries it, arrives only once prefill is
    over: a total without it left a mostly-cached follow-up stuck at a few
    percent. Never the batch's embeddings for the total -- it trims them as
    it consumes them, so a total read there shrinks between reports."""
    if prompt_batch is None:
        return None
    processed = getattr(prompt_batch, "_processed_prompt_columns", None)
    if processed is None:
        return None
    cached = max(getattr(prompt_batch, "_cached_tokens_per_row", None) or [0])
    total = max(0, prompt_tokens - int(cached))
    return min(int(processed), total), total


def release_prefill(bg) -> None:
    """Give back the prefix-cache blocks a request's prefill still holds.

    A prefix hit acquires the matched APC blocks (a reference count), and
    mlx-vlm releases them when the prompt batch finishes. ``remove()`` during
    prefill -- a cancel -- and an exception out of ``next()`` drop the batch
    without releasing, and a block with references is never evictable: every
    cancelled follow-up would pin its matched prefix in the model's cache
    until unload. Idempotent: the batch's metadata is emptied after release.
    """
    batch = getattr(bg, "_prompt_batch", None)
    if batch is None:
        return
    try:
        batch._release_apc_meta_blocks()
        batch._apc_meta = []
    except Exception as e:  # noqa: BLE001 - cleanup must never mask the cause
        logging.debug(f"APC block release skipped: {e}")


def drafting_blocker_info(
    processors: list,
    *,
    draft_kind: Optional[str] = None,
    prompt_tokens: int = 0,
    draft_max_context: Optional[int] = None,
    loop_contrast: Optional[float] = None,
    layer_contrast: Optional[float] = None,
) -> Optional[tuple[str, str]]:
    """Return ``(code, reason)`` for why this request cannot draft, or ``None`` when it can.

    mlx-vlm's speculative loop (``SpeculativeGenerationBatch``) takes no
    logits processors, so stateful or non-MTP-safe processors (structured
    output, custom logit bias, non-MTP drafters) run without the drafter
    rather than silently losing constraints. Stateless generated-token
    penalty processors tagged ``_heylook_mtp_safe`` (``presence_penalty``,
    ``repetition_penalty``) draft when ``draft_kind == "mtp"`` and execute
    per verification position inside ``PATCH_MTP_B1_WALK``. A thinking
    budget drafts directly (``mlx-vlm#2641``), non-greedy MTP sampling uses
    lossless rejection sampling or sequential per-position draws,
    ``draft_max_context`` skips drafting once the rendered prompt exceeds
    that token count, and ``loop_contrast > 0`` or ``layer_contrast > 0``
    disables drafting because the contrasted target distribution shifts away
    from the base drafter."""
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
        if not (
            draft_kind == "mtp"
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
) -> Optional[str]:
    """Why this request cannot draft, as a sentence, or None when it can."""
    info = drafting_blocker_info(
        processors,
        draft_kind=draft_kind,
        prompt_tokens=prompt_tokens,
        draft_max_context=draft_max_context,
        loop_contrast=loop_contrast,
        layer_contrast=layer_contrast,
    )
    return info[1] if info is not None else None


def drafting_blocker_code(
    processors: list,
    *,
    draft_kind: Optional[str] = None,
    prompt_tokens: int = 0,
    draft_max_context: Optional[int] = None,
    loop_contrast: Optional[float] = None,
    layer_contrast: Optional[float] = None,
) -> Optional[str]:
    """Machine-readable code for why this request cannot draft, or None."""
    info = drafting_blocker_info(
        processors,
        draft_kind=draft_kind,
        prompt_tokens=prompt_tokens,
        draft_max_context=draft_max_context,
        loop_contrast=loop_contrast,
        layer_contrast=layer_contrast,
    )
    return info[0] if info is not None else None


def build_decoding_report(
    *,
    model: Any = None,
    layer_contrast: Optional[float] = None,
    loop_contrast: Optional[float] = None,
    cot_thermostat: Any = None,
    ct_session: Any = None,
    weight_patch: Any = None,
    steering: Optional[dict[str, float]] = None,
    draft_blocked: Optional[str] = None,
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

    ct_scale: Optional[float] = None
    if (
        cot_thermostat is not None
        and float(getattr(cot_thermostat, "scale", 0.0) or 0.0) > 0.0
        and ct_session is not None
        and bool(getattr(ct_session, "enabled", False))
    ):
        ct_scale = float(cot_thermostat.scale)

    wp_scale: Optional[float] = None
    if weight_patch is not None:
        raw_wp = float(getattr(weight_patch, "scale", 0.0) or 0.0)
        if raw_wp > 0.0 and int(getattr(weight_patch, "applied_tensors", 1) or 0) > 0:
            wp_scale = raw_wp

    rep = DecodingReport(
        layer_contrast=lc,
        layer_contrast_ref_layer=ref_layer,
        loop_contrast=loop_c,
        cot_thermostat_scale=ct_scale,
        weight_patch_scale=wp_scale,
        steering=dict(steering) if steering else None,
        draft_blocked=draft_blocked,
    )
    return rep if rep.has_any else None


def _token_int(t) -> int:
    return int(t.item()) if hasattr(t, "item") else int(t)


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
    cot_thermostat: Any = None,
    steering_axes: Any = None,
    steering_weights: Optional[dict[str, float]] = None,
    weight_patch: Any = None,
) -> Generator[GenerationChunk, None, None]:
    """One request, start to finish, yielding GenerationChunks.

    ``input_ids`` (shape (1, n)) is the rendered prompt's tokens; for a
    vision request ``raw_inputs`` is ``mlx_vlm.utils.prepare_inputs``'s
    output (pixel_values and the model's extra tensors), else just the ids.
    ``detokenizer``: a reset streaming detokenizer to use (the caller's,
    so the continuation seam and per-token streaming are the caller's
    choice); None takes mlx-vlm's. mlx-vlm's BPE detokenizer holds ALL text
    until finalize when no token starts with a space (a count, code, CJK) --
    the answer then arrives in one lump at the end.
    ``thinking_budget``: mlx-vlm's ``ThinkingBudgetCriteria`` for this
    request (plan W7), or None. The engine forces the thinking block shut
    once it is passed; the forced tokens stream like any other.
    ``shared_prefixes``: token lists other requests will start with (the
    system prompt as the template renders it); on a checkpoint model the
    engine snapshots where each agrees with this prompt, so the next
    conversation restores it (``install_capture_policy``).
    ``draft``: the loaded model's ``(drafter, kind)`` or None. It drafts
    only when ``drafting_blocker`` finds nothing; the final chunk then
    carries a ``SpecReport`` (accepted and emitted, counted per round here:
    each ``next()`` returns one whole round, its drafts plus one target token).
    ``embed_extras`` reach ``get_input_embeddings`` only, never the
    generator's prompt kwargs (heylook's ``cached_image_features``; mlx-vlm's
    server strips its own vision-cache kwargs the same way).
    Runs entirely on the calling thread (the pinned MLX executor).
    """
    from mlx_vlm.generate.ar import BatchGenerator

    from . import b1_runner
    from .generation_core import generated_only

    prompt_list = input_ids.squeeze(0).tolist()
    n = len(prompt_list)
    if context_length and n > context_length:
        raise InvalidGenerationRequest(
            f"Prompt is {n} tokens; {model_id or 'this model'} has a "
            f"context of {context_length} tokens. Shorten the conversation or the "
            f"system prompt.")

    stop = set(int(t) for t in stop_tokens)
    active = generated_only(processors) or []
    drafting = False
    draft_blocked: Optional[str] = None
    if draft is not None:
        blocker_info = drafting_blocker_info(
            active,
            draft_kind=draft[1],
            prompt_tokens=n,
            draft_max_context=draft_max_context,
            loop_contrast=loop_contrast,
            layer_contrast=layer_contrast,
        )
        if blocker_info is None:
            drafting = True
        else:
            draft_blocked, blocker = blocker_info
            logging.debug(f"{model_id}: not drafting this request: {blocker}")

    if b1_runner.can_use_b1_runner(
        model=model,
        apc_manager=apc_manager,
        draft=draft if drafting else None,
    ):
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
            cot_thermostat=cot_thermostat,
            steering_axes=steering_axes,
            steering_weights=steering_weights,
            weight_patch=weight_patch,
        )
        return

    if reset_peak:
        mx.reset_peak_memory()
    started = time.perf_counter()

    data = {k: v for k, v in raw_inputs.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")}
    warm_only = max_tokens <= 0
    bg_kwargs: dict[str, Any] = {
        "sampler": sampler, "compute_logprobs": False,
        "apc_manager": apc_manager, "greedy_sampling": greedy,
        "max_tokens": 1 if warm_only else max_tokens,
    }
    if prefill_step_size:
        bg_kwargs["prefill_step_size"] = prefill_step_size
    if drafting:
        bg_kwargs.update(draft_model=draft[0], draft_kind=draft[1],
                         draft_block_size=draft_block_size)
    mtp_gen_tokens: Optional[list[int]] = None
    if drafting and active:
        mtp_gen_tokens = []
        raw_procs = [getattr(p, "_heylook_raw_processor", p) for p in active]
        sampler._heylook_mtp_penalties = (raw_procs, mtp_gen_tokens)
        bg_kwargs["greedy_sampling"] = False
    from contextlib import nullcontext
    from . import cot_thermostat as _cot_thermostat
    from . import layer_cd as _layer_cd
    from . import loop_cd as _loop_cd
    ct_session: Any = None
    bg_lm = _loop_cd.wrap_language_model(
        model.language_model, strength=loop_contrast, processor=processor
    )
    bg_lm = _layer_cd.wrap_language_model(
        bg_lm,
        strength=layer_contrast,
        processor=processor,
        in_thinking_fn=lambda: bool(
            ct_session is not None
            and ct_session.in_thinking
            and (
                thinking_budget is None
                or bool(getattr(thinking_budget, "in_thinking", True))
            )
        ),
    )
    bg = BatchGenerator(bg_lm, processor, **bg_kwargs)
    detok = None
    salt, boundaries = None, []
    phase_criteria = thinking_budget or end_thinking_criteria
    if cot_thermostat is not None:
        ct_ctx = cot_thermostat.session_from_criteria(phase_criteria)
    elif (
        phase_criteria is not None
        and layer_contrast is not None
        and float(layer_contrast) > 0.0
    ):
        ct_ctx = nullcontext(_cot_thermostat.make_phase_session(phase_criteria))
    elif steering_axes is not None and steering_weights:
        ct_ctx = nullcontext(_cot_thermostat.make_phase_session(phase_criteria))
    else:
        ct_ctx = nullcontext(None)
    ct_session = ct_ctx.__enter__()
    st_ctx = (
        steering_axes.request_session(
            steering_weights,
            phase_session=ct_session,
            model_id=model_id or "",
        )
        if (steering_axes is not None and steering_weights and not warm_only)
        else nullcontext({})
    )
    active_steering = st_ctx.__enter__()
    decoding_rep = build_decoding_report(
        model=model,
        layer_contrast=layer_contrast,
        loop_contrast=loop_contrast,
        cot_thermostat=cot_thermostat,
        ct_session=ct_session,
        weight_patch=weight_patch,
        steering=active_steering or None,
        draft_blocked=draft_blocked,
    )
    try:
        boundaries = shared_prefix_len(prompt_list, shared_prefixes)
        install_media_token_ids(bg, model, processor)
        install_capture_policy(bg, boundaries)
        mlx_vlm_patches.apply_to(bg)
        cold = apc_is_empty(apc_manager)
        has_media = raw_inputs.get("pixel_values") is not None
        if bg.apc is not None:
            bg.apc.prepare_prefill(n, prefill_step_size=bg.prefill_step_size)
        clean_embed_extras = dict(embed_extras or {})
        per_image_keys = clean_embed_extras.pop("_per_image_keys", None)
        per_video_keys = clean_embed_extras.pop("_per_video_keys", None)
        vision_cached_images: Optional[int] = None
        vision_total_images: Optional[int] = None
        if (
            has_media
            and (per_image_keys or per_video_keys)
            and "cached_image_features" not in clean_embed_extras
            and clean_embed_extras.get("vision_cache") is not None
        ):
            from .vision_feature_cache import prepare_per_image_vision_features

            img_spans = (
                find_media_spans(
                    prompt_list,
                    image_token_ids(model, processor) or multimodal_token_ids(model, processor),
                )
                if raw_inputs.get("pixel_values") is not None
                else ()
            )
            vid_spans = (
                find_logical_video_spans(
                    prompt_list,
                    video_token_ids(model, processor),
                    raw_inputs.get("video_grid_thw"),
                )
                or ()
                if raw_inputs.get("pixel_values_videos") is not None
                else ()
            )
            assembled_vis, vis_hits, vis_total = prepare_per_image_vision_features(
                model,
                raw_inputs,
                vision_cache=clean_embed_extras.get("vision_cache"),
                per_image_keys=per_image_keys or (),
                per_video_keys=per_video_keys or (),
                image_spans=img_spans,
                video_spans=vid_spans,
            )
            if assembled_vis is not None:
                clean_embed_extras["cached_image_features"] = assembled_vis
                vision_cached_images = vis_hits
                vision_total_images = vis_total
        embed = model.get_input_embeddings(
            input_ids, raw_inputs.get("pixel_values"),
            mask=raw_inputs.get("attention_mask"), **data, **clean_embed_extras)
        gen_kwargs = {**data, **{k: v for k, v in embed.to_dict().items() if v is not None}}
        if apc_manager is not None:
            salt = _cot_thermostat.mix_thermostat_salt(
                semantic_hash(raw_inputs, model, processor),
                cot_thermostat,
                ct_session,
            )
            gen_kwargs["_apc_semantic_hash"] = salt
        insert_processors = [[]] if mtp_gen_tokens is not None else [active]
        (uid,) = bg.insert([prompt_list], max_tokens=1 if warm_only else max_tokens, prompt_kwargs=[gen_kwargs],
                           logits_processors=insert_processors,
                           thinking_budget_criteria=[thinking_budget])

        if detokenizer is not None:
            detok = detokenizer
        else:
            from mlx_vlm.tokenizer_utils import make_streaming_detokenizer
            detok = make_streaming_detokenizer(processor)
        report_progress = getattr(abort_event, "set_prefill_progress", None)
        cached = 0
        cache_rep = None
        prefill_done_at = None
        generated = 0
        accepted = 0
        seen_token = False
        first = True
        last_progress = None
        while True:
            if abort_event is not None and abort_event.is_set():
                release_prefill(bg)
                bg.remove(uid)
                logging.info("Generation aborted")
                return
            prompt_responses, responses = bg.next()
            for pr in prompt_responses:
                if pr.uid == uid:
                    cached = int(getattr(pr, "cached_tokens", 0) or 0)
                    memory = (apc_memory_pressure(apc_manager)
                              if apc_manager is not None else None)
                    cache_rep = cache_report(
                        n, cached, cold=cold, has_media=has_media, memory=memory,
                        vision_cached_images=vision_cached_images,
                        vision_total_images=vision_total_images,
                    )
                    prefill_done_at = time.perf_counter()
                    if ct_session is not None:
                        ct_session.phase = "decode"
            if warm_only and prefill_done_at is not None:
                bg.remove(uid)
                yield GenerationChunk(
                    text="",
                    token=None,
                    finish_reason="length",
                    prompt_tokens=n,
                    generation_tokens=0,
                    prompt_tps=(n - cached) / max(prefill_done_at - started, 1e-9),
                    generation_tps=0.0,
                    peak_memory=mx.get_peak_memory() / 1e9,
                    cache=cache_rep,
                    decoding=decoding_rep,
                )
                return
            if prefill_done_at is None and report_progress is not None:
                progress = prefill_progress(getattr(bg, "_prompt_batch", None), n)
                if progress is not None and progress != last_progress:
                    last_progress = progress
                    report_progress(*progress)
            finish = None
            toks = []
            delivered = 0
            for r in responses:
                if r.uid != uid:
                    continue
                if finish is not None:
                    # A drafting round delivers several tokens at once; nothing
                    # after a stop is reply text, including a stop only
                    # heylook's set holds (mlx-vlm keeps going past it).
                    break
                if r.token is not None:
                    delivered += 1
                    tok = _token_int(r.token)
                    # Either stop set ends the reply, and neither's token is
                    # text. mlx-vlm stops on its own list (config.json eos,
                    # the tokenizer's, the processor's extras), which can
                    # hold an id heylook's set lacks; treating that token as
                    # content streamed its text ("<end_of_utterance>") and
                    # counted it.
                    if tok in stop or r.finish_reason == "stop":
                        finish = "stop"
                    else:
                        toks.append(tok)
                        if ct_session is not None:
                            ct_session.observe_token(tok)
                        if end_thinking_criteria is not None and end_thinking_criteria is not thinking_budget:
                            if (not end_thinking_criteria.in_thinking
                                    and getattr(end_thinking_criteria, "thinking_start_token_id", None) is not None
                                    and tok == end_thinking_criteria.thinking_start_token_id):
                                end_thinking_criteria.in_thinking = True
                            elif (end_thinking_criteria.in_thinking
                                    and tok == getattr(end_thinking_criteria, "thinking_end_token_id", None)):
                                end_thinking_criteria.in_thinking = False
                if r.finish_reason is not None and finish is None:
                    finish = "stop" if r.finish_reason == "stop" else "length"
            pop_end_reasoning = getattr(abort_event, "pop_end_reasoning", None)
            if pop_end_reasoning is not None and pop_end_reasoning():
                crit = thinking_budget or end_thinking_criteria
                if crit is not None and getattr(crit, "in_thinking", False) and not getattr(crit, "budget_exceeded", False):
                    crit.thinking_budget = 0
                    crit.budget_exceeded = True
                    gen_batch = getattr(bg, "_generation_batch", None)
                    if gen_batch is not None and getattr(gen_batch, "thinking_budget_criteria", None):
                        gen_batch.thinking_budget_criteria[0] = crit
                        seq = getattr(crit, "_forced_sequence", None) or []
                        idx = int(getattr(crit, "_forced_index", 0) or 0)
                        if idx < len(seq) and getattr(gen_batch, "_next_tokens", None) is not None:
                            forced_tok = seq[idx]
                            crit._forced_index = idx + 1
                            gen_batch._next_tokens = mx.array(
                                [forced_tok], dtype=gen_batch._next_tokens.dtype
                            )
            if drafting and delivered:
                # Every call after the first token's is one round: its drafts
                # the target kept, plus the target's own token.
                if seen_token:
                    accepted += delivered - 1
                seen_token = True
            if not toks and finish is None:
                continue
            if mtp_gen_tokens is not None and toks:
                mtp_gen_tokens.extend(toks)
            if finish == "stop" and generated + len(toks) < max_tokens:
                bg.remove(uid)
            # One chunk per token, a drafting round included: a chunk's
            # `token` is one id, and readers count and align on it.
            steps = toks or [None]
            for i, tok in enumerate(steps):
                last = i == len(steps) - 1
                text = ""
                if tok is not None:
                    generated += 1
                    detok.add_token(tok)
                    text = detok.last_segment
                if last and finish is not None:
                    detok.finalize()
                    text += detok.last_segment
                now = time.perf_counter()
                prefill_end = prefill_done_at or now
                chunk = GenerationChunk(
                    text=text, token=tok, finish_reason=finish if last else None,
                    prompt_tokens=n, generation_tokens=generated,
                    prompt_tps=(n - cached) / max(prefill_end - started, 1e-9),
                    generation_tps=generated / max(now - prefill_end, 1e-9) if generated else 0.0,
                    peak_memory=mx.get_peak_memory() / 1e9,
                )
                if drafting and last and finish is not None:
                    chunk.spec = SpecReport(accepted=accepted, emitted=generated)
                if first:
                    # A fresh turn's first token carries the artifact space after
                    # the role marker; a continuation's first token completes
                    # prefilled text and its space is real.
                    if not continuing and chunk.text.startswith(" "):
                        chunk.text = chunk.text.lstrip()
                    chunk.cache = cache_rep
                    chunk.decoding = decoding_rep
                    first = False
                yield chunk
            if finish is not None:
                return
    finally:
        st_ctx.__exit__(None, None, None)
        ct_ctx.__exit__(None, None, None)
        if hasattr(sampler, "_heylook_mtp_penalties"):
            sampler._heylook_mtp_penalties = None
        if salt is not None and boundaries:
            refresh_snapshots(apc_manager, prompt_list, boundaries, salt)
        release_prefill(bg)
        try:
            bg.close()
        except Exception as e:  # noqa: BLE001 - closed off its thread (GC)
            logging.debug(f"BatchGenerator close skipped: {e}")
