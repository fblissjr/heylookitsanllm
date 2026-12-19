# src/heylook_llm/providers/common/vision_feature_cache.py
"""
LRU cache for VLM vision encoder outputs.

Caches projected image features keyed by the CONTENT of a request's images, so
multi-turn conversations discussing the same image skip the vision tower.

The key is ``image_content_key(images)``: a hash of each loaded image's pixels,
joined in order. Content, not the URL: a web link keeps its URL when the file
behind it changes, and a URL key then serves the old picture's features. The
key still covers the request's whole image list, so a turn that adds an image
misses (a per-image key is open in plan W10).

Follows the same pattern as mlx-vlm's VisionFeatureCache (vision_cache.py),
and answers the ``get(key)`` / ``put(key, features)`` calls a model makes when
handed the cache as mlx-vlm's ``vision_cache`` kwarg:
- LRU eviction when max_entries exceeded
- Cleared on model unload

Thread-safe via lock for concurrent request handling.
"""

import hashlib
import inspect
import logging
import math
import os
import threading
from collections import OrderedDict
from typing import Any, Optional, Sequence

import mlx.core as mx

from heylook_llm.models._primitives.protocol import (
    model_runtime_capabilities,
    module_compute_dtype,
)

from .prefix_cache import detach_for_cache

VISION_CACHE_MAX_ENV = "HEYLOOK_VISION_CACHE_MAX_GB"
_VISION_CACHE_WORKING_SET_SHARE = 0.05
_VISION_CACHE_MIN_BYTES = 256 * (1 << 20)  # 256 MiB
_VISION_CACHE_MAX_BYTES = 4 * (1 << 30)  # 4 GiB
_VISION_CACHE_FALLBACK_BYTES = 1 * (1 << 30)  # 1 GiB


def default_vision_cache_max_bytes(working_set_bytes: Optional[int] = None) -> int:
    """Derive a RAM-headroom-aware byte ceiling for ``VisionFeatureCache``."""
    raw = os.environ.get(VISION_CACHE_MAX_ENV)
    if raw is not None:
        try:
            gb = float(raw)
            if math.isfinite(gb) and gb > 0:
                return int(gb * (1 << 30))
        except ValueError:
            pass
    ws = working_set_bytes
    if ws is None:
        try:
            from . import vlm_engine

            ws = vlm_engine._metal_working_set_bytes()
        except Exception:
            ws = None
    if isinstance(ws, int) and ws > 0:
        return min(
            _VISION_CACHE_MAX_BYTES,
            max(_VISION_CACHE_MIN_BYTES, int(ws * _VISION_CACHE_WORKING_SET_SHARE)),
        )
    return _VISION_CACHE_FALLBACK_BYTES


def _feature_nbytes(obj: Any, *, _seen: Optional[set[int]] = None) -> int:
    """Recursively sum ``nbytes`` across nested containers holding MLX/NumPy arrays."""
    if obj is None or isinstance(obj, (str, bytes, bytearray, int, float, bool)):
        return 0
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return 0
    _seen.add(oid)
    raw_nbytes = getattr(obj, "nbytes", None)
    if isinstance(raw_nbytes, int) and not isinstance(raw_nbytes, bool):
        return max(0, int(raw_nbytes))
    if isinstance(obj, dict):
        return sum(_feature_nbytes(v, _seen=_seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(_feature_nbytes(item, _seen=_seen) for item in obj)
    inst_dict = getattr(obj, "__dict__", None)
    if isinstance(inst_dict, dict):
        return sum(_feature_nbytes(v, _seen=_seen) for v in inst_dict.values())
    return 0


def per_image_content_keys(images) -> tuple[str, ...]:
    """One content hash per loaded PIL image, in prompt order.

    Hashes each image's mode, size and pixels, so the same picture keys the
    same whether it arrived as a data URL or a web link, and a changed file
    behind an unchanged link keys differently.
    """
    parts = []
    for im in images:
        h = hashlib.sha256(f"{im.mode}:{im.size}:".encode())
        h.update(im.tobytes())
        parts.append(h.hexdigest()[:32])
    return tuple(parts)


def image_content_key(images) -> str:
    """The cache key for a request's loaded images (PIL), in order."""
    return "|".join(per_image_content_keys(images))


class VisionFeatureCache:
    """LRU cache for vision encoder outputs.

    Stores projected image features (mx.array after vision_tower + projector)
    keyed by ``image_content_key``. Thread-safe via lock.

    Evicts on BOTH caps:
    - count cap (``max_entries``) protects against unbounded growth with tiny features
    - byte cap (``max_bytes``) protects against a few large-image entries consuming
      multiple GB (the documented leak vector the entry-count cap alone left open)

    Args:
        max_entries: Maximum number of cached image features. Default 20.
        max_bytes: Hard byte ceiling across all cached entries. Default 8 GB.
            Reading ``feature.nbytes`` at insert time is safe because the caller
            materializes the array first (the model's own ``mx.eval`` before
            its ``put``).
    """

    def __init__(self, max_entries: int = 20, max_bytes: Optional[int] = None):
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._entry_bytes: dict[str, int] = {}
        self._max_entries = max_entries
        self._max_bytes = (
            default_vision_cache_max_bytes() if max_bytes is None else max(0, int(max_bytes))
        )
        self._n_bytes = 0
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> mx.array | None:
        """Look up cached features. Returns None on a miss or an empty key."""
        if not key:
            return None

        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._hits += 1
                logging.debug(f"Vision feature cache HIT (total hits={self._hits})")
                return self._cache[key]
            self._misses += 1
            return None

    def put(self, key: str, features) -> None:
        """Store computed features, evicting LRU entries until both caps hold."""
        if not key:
            return

        # A model may store one array, a list/tuple of arrays, or a nested
        # dict/ModelOutput container; detach lazy graphs and recursively sum bytes.
        try:
            detach_for_cache(features)
        except (RuntimeError, TypeError, ValueError) as exc:
            logging.warning(f"Vision feature cache detach failed for key {key[:16]}: {exc}")
        new_bytes = _feature_nbytes(features)

        with self._lock:
            if self._max_bytes > 0 and new_bytes > self._max_bytes:
                if key in self._cache:
                    self._n_bytes -= self._entry_bytes.pop(key, 0)
                    self._cache.pop(key, None)
                logging.debug(
                    f"Vision feature cache: skipping entry ({new_bytes} bytes > cap {self._max_bytes})"
                )
                return
            if key in self._cache:
                # Replace: subtract the old entry's bytes, then overwrite.
                self._n_bytes -= self._entry_bytes.get(key, 0)
                self._cache.move_to_end(key)
            self._cache[key] = features
            self._entry_bytes[key] = new_bytes
            self._n_bytes += new_bytes
            self._evict_until_within_caps_locked()

    def _evict_until_within_caps_locked(self) -> None:
        """Evict oldest entries until both count and byte caps hold.

        Assumes ``self._lock`` is already held.
        """
        while self._cache and (
            len(self._cache) > self._max_entries or self._n_bytes > self._max_bytes
        ):
            evicted_key, _ = self._cache.popitem(last=False)
            evicted_bytes = self._entry_bytes.pop(evicted_key, 0)
            self._n_bytes -= evicted_bytes
            logging.debug(
                f"Vision feature cache: evicted LRU entry ({evicted_bytes} bytes)"
            )

    def clear(self) -> None:
        """Clear all cached features."""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            self._entry_bytes.clear()
            self._n_bytes = 0
            if count > 0:
                logging.debug(f"Vision feature cache: cleared {count} entries")

    def stats(self) -> dict:
        """Return cache statistics."""
        with self._lock:
            total = self._hits + self._misses
            return {
                "entries": len(self._cache),
                "max_entries": self._max_entries,
                "bytes": self._n_bytes,
                "max_bytes": self._max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / total if total > 0 else 0.0,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


_CACHED_FEATURES_SUPPORT: dict[type, bool] = {}


def _model_accepts_cached_image_features(model: Any) -> bool:
    """True when ``model`` exposes per-item vision caching or consumes ``cached_image_features``."""
    caps = model_runtime_capabilities(model)
    if caps.supports_cached_image_features:
        return True
    override = getattr(model, "_heylook_supports_cached_image_features", None)
    if override is not None:
        return bool(override)
    cls = type(model)
    cached = _CACHED_FEATURES_SUPPORT.get(cls)
    if cached is not None:
        return cached
    fn = getattr(model, "get_input_embeddings", None)
    supported = False
    if callable(fn):
        try:
            src = inspect.getsource(fn)
            supported = "cached_image_features" in src
        except (OSError, TypeError):
            supported = False
    _CACHED_FEATURES_SUPPORT[cls] = supported
    return supported


def _infer_lm_hidden_size(model: Any) -> Optional[int]:
    cfg = getattr(model, "config", None)
    vision_cfg = getattr(cfg, "vision_config", None)
    for holder, attr in (
        (vision_cfg, "out_hidden_size"),
        (getattr(cfg, "text_config", None), "hidden_size"),
        (cfg, "hidden_size"),
    ):
        val = getattr(holder, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    lm = getattr(model, "language_model", None)
    emb = getattr(getattr(lm, "model", None), "embed_tokens", None)
    weight = getattr(emb, "weight", None)
    if isinstance(weight, mx.array) and weight.ndim == 2:
        return int(weight.shape[-1])
    return None


def _trim_gemma4_single_image(
    pv_i: mx.array, pos_i: Optional[mx.array]
) -> tuple[mx.array, Optional[mx.array]]:
    """Trim trailing ``-1`` padding patches on one Gemma 4 image slice."""
    if (
        isinstance(pos_i, mx.array)
        and isinstance(pv_i, mx.array)
        and pos_i.ndim == 3
        and pv_i.ndim == 3
        and pos_i.shape[0] == 1
        and pv_i.shape[0] == 1
        and pos_i.shape[1] == pv_i.shape[1]
    ):
        valid = int(mx.sum(mx.all(pos_i != -1, axis=-1)).item())
        if 0 < valid < pos_i.shape[1]:
            return pv_i[:, :valid, :], pos_i[:, :valid, :]
    return pv_i, pos_i


def _prepare_protocol_vision_features(
    model: Any,
    raw_inputs: dict[str, Any],
    *,
    vision_cache: VisionFeatureCache,
    per_image_keys: Sequence[str],
    per_video_keys: Sequence[str],
    cached_prefix_len: int,
    image_spans: Sequence[tuple[int, int]],
    video_spans: Sequence[tuple[int, int]],
    breakdown: Optional[dict[str, int]] = None,
) -> tuple[Optional[mx.array], int, int]:
    pixel_values = raw_inputs.get("pixel_values")
    pixel_values_videos = raw_inputs.get("pixel_values_videos")
    total_images = len(per_image_keys) if pixel_values is not None else 0
    total_videos = len(per_video_keys) if pixel_values_videos is not None else 0
    total = total_images + total_videos

    items = model.plan_vision_cache_items(
        raw_inputs,
        per_image_keys=per_image_keys if pixel_values is not None else (),
        per_video_keys=per_video_keys if pixel_values_videos is not None else (),
        image_spans=image_spans if (pixel_values is not None and len(image_spans) == total_images) else (),
        video_spans=video_spans if (pixel_values_videos is not None and len(video_spans) == total_videos) else (),
    )
    if not items:
        return None, 0, total

    hidden_dim_hint = getattr(model, "vision_hidden_size", None)
    if not isinstance(hidden_dim_hint, int) or hidden_dim_hint <= 0:
        hidden_dim_hint = _infer_lm_hidden_size(model)
    default_dtype = getattr(model, "vision_feature_dtype", None) or mx.bfloat16

    results: list[Optional[mx.array]] = [None] * len(items)
    miss_indices: list[int] = []
    skipped_indices: list[int] = []
    feature_hits = 0

    for idx, item in enumerate(items):
        cached_feat = vision_cache.get(item.cache_key)
        expected = item.expected_tokens
        if (
            isinstance(cached_feat, mx.array)
            and cached_feat.ndim == 2
            and (expected is None or int(cached_feat.shape[0]) == expected)
        ):
            results[idx] = cached_feat
            feature_hits += 1
        elif (
            cached_prefix_len > 0
            and item.span is not None
            and expected is not None
            and item.span[1] <= cached_prefix_len
            and hidden_dim_hint is not None
        ):
            skipped_indices.append(idx)
        else:
            miss_indices.append(idx)

    for i in miss_indices:
        item = items[i]
        hidden = model.encode_vision_item(item.payload)
        if not isinstance(hidden, mx.array):
            return None, 0, total
        if hidden.ndim == 3 and int(hidden.shape[0]) == 1:
            hidden = hidden[0]
        if hidden.ndim != 2:
            return None, 0, total
        if item.expected_tokens is not None and int(hidden.shape[0]) != item.expected_tokens:
            return None, 0, total
        feat_i = mx.contiguous(hidden)
        vision_cache.put(item.cache_key, feat_i)
        results[i] = feat_i

    if skipped_indices:
        ref = next((r for r in results if r is not None), None)
        hidden_dim = int(ref.shape[-1]) if ref is not None else int(hidden_dim_hint)
        feat_dtype = ref.dtype if ref is not None else default_dtype
        for i in skipped_indices:
            tok_cnt = items[i].expected_tokens
            if tok_cnt is None:
                return None, 0, total
            results[i] = mx.zeros((tok_cnt, hidden_dim), dtype=feat_dtype)

    prefix_skipped = len(skipped_indices)
    hits = feature_hits + prefix_skipped
    if breakdown is not None:
        breakdown["feature_hits"] = feature_hits
        breakdown["prefix_skipped"] = prefix_skipped

    assembled = model.assemble_vision_features(results)
    return assembled, hits, len(items)


def prepare_per_image_vision_features(
    model: Any,
    raw_inputs: dict[str, Any],
    *,
    vision_cache: Optional[VisionFeatureCache],
    per_image_keys: Sequence[str] = (),
    per_video_keys: Sequence[str] = (),
    cached_prefix_len: int = 0,
    image_spans: Sequence[tuple[int, int]] = (),
    video_spans: Sequence[tuple[int, int]] = (),
    breakdown: Optional[dict[str, int]] = None,
) -> tuple[Optional[mx.array], int, int]:
    """Assemble ``cached_image_features`` per image/video, skipping cached/prefix ViT work.

    Returns ``(features_or_none, cached_or_skipped_count, total_items)``.
    Stands down cleanly (returning ``(None, 0, total)``) for any model family
    or tensor layout it cannot verify, letting upstream ``get_input_embeddings``
    run unchanged. On Qwen3.5 / Qwen4 (non-deepstack), handles images-only,
    videos-only, and mixed image+video requests in exact left-to-right prompt
    order so pinned avatar images and live video bursts coexist cleanly.
    """
    pixel_values = raw_inputs.get("pixel_values")
    pixel_values_videos = raw_inputs.get("pixel_values_videos")
    total_images = len(per_image_keys) if pixel_values is not None else 0
    total_videos = len(per_video_keys) if pixel_values_videos is not None else 0
    total = total_images + total_videos
    if (
        (pixel_values is None and pixel_values_videos is None)
        or total == 0
        or vision_cache is None
        or not _model_accepts_cached_image_features(model)
    ):
        return None, 0, total

    # Stand down when audio tensors are present so we never interfere with
    # combined audio embedding paths.
    if any(
        raw_inputs.get(k) is not None
        for k in ("audio_features", "input_features")
    ):
        return None, 0, total

    if (
        callable(getattr(model, "plan_vision_cache_items", None))
        and callable(getattr(model, "encode_vision_item", None))
        and callable(getattr(model, "assemble_vision_features", None))
    ):
        return _prepare_protocol_vision_features(
            model,
            raw_inputs,
            vision_cache=vision_cache,
            per_image_keys=per_image_keys,
            per_video_keys=per_video_keys,
            cached_prefix_len=cached_prefix_len,
            image_spans=image_spans,
            video_spans=video_spans,
            breakdown=breakdown,
        )

    image_grid_thw = raw_inputs.get("image_grid_thw")
    video_grid_thw = raw_inputs.get("video_grid_thw")

    # Path A: Qwen3.5 / Qwen4 / Qwen4Exp (images, videos, or mixed image+video)
    # and grid-based encode_image VLMs (e.g. Muse-Glimmer).
    has_qwen_img = pixel_values is not None and isinstance(image_grid_thw, mx.array)
    has_qwen_vid = pixel_values_videos is not None and isinstance(video_grid_thw, mx.array)
    if (
        (has_qwen_img or pixel_values is None)
        and (has_qwen_vid or pixel_values_videos is None)
        and (has_qwen_img or has_qwen_vid)
    ):
        vision_tower = getattr(model, "vision_tower", None)
        has_qwen_patch_proj = (
            getattr(getattr(vision_tower, "patch_embed", None), "proj", None) is not None
        )
        if (
            has_qwen_img
            and not has_qwen_vid
            and not has_qwen_patch_proj
            and callable(getattr(model, "encode_image", None))
        ):
            return _prepare_grid_encode_image_features(
                model,
                pixel_values,
                image_grid_thw,
                vision_cache=vision_cache,
                per_image_keys=per_image_keys,
                cached_prefix_len=cached_prefix_len,
                image_spans=image_spans if len(image_spans) == total_images else (),
                breakdown=breakdown,
            )
        return _prepare_qwen_per_media_features(
            model,
            pixel_values if has_qwen_img else None,
            image_grid_thw if has_qwen_img else None,
            pixel_values_videos if has_qwen_vid else None,
            video_grid_thw if has_qwen_vid else None,
            vision_cache=vision_cache,
            per_image_keys=per_image_keys if has_qwen_img else (),
            per_video_keys=per_video_keys if has_qwen_vid else (),
            cached_prefix_len=cached_prefix_len,
            image_spans=image_spans if (has_qwen_img and len(image_spans) == total_images) else (),
            video_spans=video_spans if (has_qwen_vid and len(video_spans) == total_videos) else (),
            breakdown=breakdown,
        )

    # Path B: Gemma 4 (per-image encode_image with optional image_position_ids; images only).
    if pixel_values is not None and pixel_values_videos is None and callable(getattr(model, "encode_image", None)):
        return _prepare_gemma4_per_image_features(
            model,
            pixel_values,
            raw_inputs.get("image_position_ids"),
            vision_cache=vision_cache,
            per_image_keys=per_image_keys,
            cached_prefix_len=cached_prefix_len,
            image_spans=image_spans if len(image_spans) == total_images else (),
            breakdown=breakdown,
        )

    return None, 0, total


def _prepare_qwen_per_media_features(
    model: Any,
    pixel_values: Optional[mx.array],
    image_grid_thw: Optional[mx.array],
    pixel_values_videos: Optional[mx.array],
    video_grid_thw: Optional[mx.array],
    *,
    vision_cache: VisionFeatureCache,
    per_image_keys: Sequence[str],
    per_video_keys: Sequence[str],
    cached_prefix_len: int,
    image_spans: Sequence[tuple[int, int]],
    video_spans: Sequence[tuple[int, int]],
    breakdown: Optional[dict[str, int]] = None,
) -> tuple[Optional[mx.array], int, int]:
    n_images = len(per_image_keys) if pixel_values is not None else 0
    n_videos = len(per_video_keys) if pixel_values_videos is not None else 0
    total = n_images + n_videos
    if total == 0:
        return None, 0, 0

    vision_tower = getattr(model, "vision_tower", None)
    if not callable(vision_tower):
        return None, 0, total

    vision_cfg = getattr(getattr(model, "config", None), "vision_config", None)
    # Models with deepstack intermediate visual features need the model's own
    # deepstack scatter path rather than cached_image_features alone.
    if getattr(vision_cfg, "deepstack_visual_indexes", None):
        return None, 0, total

    proj_mod = getattr(getattr(vision_tower, "patch_embed", None), "proj", None)
    proj_weight = getattr(proj_mod, "weight", None)
    if proj_weight is None:
        return None, 0, total
    proj_dtype = module_compute_dtype(proj_mod, fallback=mx.bfloat16)

    merge_size = int(
        getattr(vision_cfg, "spatial_merge_size", None)
        or getattr(vision_tower, "spatial_merge_size", 2)
        or 2
    )
    merge_sq = merge_size * merge_size

    # Build normalized list of (sort_pos, entry_key, pv_slice, thw_row, tok_cnt, span_or_none)
    # in exact left-to-right prompt order. For mixed image+video requests, spans MUST be
    # aligned so we interleave image and video features in exact input_ids order.
    if n_images > 0 and n_videos > 0 and (len(image_spans) != n_images or len(video_spans) != n_videos):
        return None, 0, total

    items: list[tuple[int, str, mx.array, list[int], int, Optional[tuple[int, int]]]] = []
    grid_dtype = None

    if n_images > 0:
        if (
            not isinstance(pixel_values, mx.array)
            or not isinstance(image_grid_thw, mx.array)
            or image_grid_thw.ndim != 2
            or int(image_grid_thw.shape[0]) != n_images
            or int(image_grid_thw.shape[1]) != 3
        ):
            return None, 0, total
        grid_dtype = image_grid_thw.dtype
        img_grid_rows = [[int(x) for x in row] for row in image_grid_thw.tolist()]
        img_patch_counts = [t * h * w for t, h, w in img_grid_rows]
        if sum(img_patch_counts) != int(pixel_values.shape[0]) or any(
            p <= 0 or (p % merge_sq) != 0 for p in img_patch_counts
        ):
            return None, 0, total
        img_tok_counts = [p // merge_sq for p in img_patch_counts]
        if image_spans and any(
            (e - s) != tok_cnt for (s, e), tok_cnt in zip(image_spans, img_tok_counts)
        ):
            return None, 0, total
        cur = 0
        for idx in range(n_images):
            t, h, w = img_grid_rows[idx]
            p = img_patch_counts[idx]
            sp = image_spans[idx] if image_spans else None
            sort_pos = sp[0] if sp is not None else idx
            items.append((
                sort_pos,
                f"qwen_img:{per_image_keys[idx]}:{t}x{h}x{w}",
                pixel_values[cur : cur + p],
                [t, h, w],
                img_tok_counts[idx],
                sp,
            ))
            cur += p

    if n_videos > 0:
        if (
            not isinstance(pixel_values_videos, mx.array)
            or not isinstance(video_grid_thw, mx.array)
            or video_grid_thw.ndim != 2
            or int(video_grid_thw.shape[0]) != n_videos
            or int(video_grid_thw.shape[1]) != 3
        ):
            return None, 0, total
        if grid_dtype is None:
            grid_dtype = video_grid_thw.dtype
        vid_grid_rows = [[int(x) for x in row] for row in video_grid_thw.tolist()]
        vid_patch_counts = [t * h * w for t, h, w in vid_grid_rows]
        if sum(vid_patch_counts) != int(pixel_values_videos.shape[0]) or any(
            p <= 0 or (p % merge_sq) != 0 for p in vid_patch_counts
        ):
            return None, 0, total
        vid_tok_counts = [p // merge_sq for p in vid_patch_counts]
        cur = 0
        for idx in range(n_videos):
            t, h, w = vid_grid_rows[idx]
            p = vid_patch_counts[idx]
            sp = video_spans[idx] if video_spans else None
            sort_pos = sp[0] if sp is not None else (n_images + idx)
            items.append((
                sort_pos,
                f"qwen_vid:{per_video_keys[idx]}:{t}x{h}x{w}",
                pixel_values_videos[cur : cur + p],
                [t, h, w],
                vid_tok_counts[idx],
                sp,
            ))
            cur += p

    # Interleave images and videos in exact left-to-right prompt order.
    items.sort(key=lambda entry: entry[0])

    hidden_dim_hint = _infer_lm_hidden_size(model)
    results: list[Optional[mx.array]] = [None] * total
    miss_indices: list[int] = []
    skipped_indices: list[int] = []
    feature_hits = 0

    for idx, (_pos, entry_key, _pv, _thw, tok_cnt, sp) in enumerate(items):
        cached_feat = vision_cache.get(entry_key)
        if (
            isinstance(cached_feat, mx.array)
            and cached_feat.ndim == 2
            and int(cached_feat.shape[0]) == tok_cnt
        ):
            results[idx] = cached_feat
            feature_hits += 1
        elif (
            cached_prefix_len > 0
            and sp is not None
            and sp[1] <= cached_prefix_len
            and hidden_dim_hint is not None
        ):
            # Tokens for this image/video fall entirely inside the restored KV
            # prefix and are sliced off before prefill; skip the vision tower.
            skipped_indices.append(idx)
        else:
            miss_indices.append(idx)

    # Encode each missed image/video individually so every VisionFeatureCache
    # entry is batch-invariant: an item's BF16 ViT features are bit-for-bit
    # identical whether first encoded alone (e.g. system warm) or alongside
    # other images/videos in a cold multi-media prompt.
    for i in miss_indices:
        miss_pixels = items[i][2].astype(proj_dtype)
        miss_grid = mx.array([items[i][3]], dtype=grid_dtype)
        out = vision_tower(miss_pixels, miss_grid)
        hidden = out[0] if isinstance(out, tuple) else out
        mx.eval(hidden)
        cnt = items[i][4]
        if not isinstance(hidden, mx.array) or hidden.ndim != 2 or int(hidden.shape[0]) != cnt:
            return None, 0, total
        feat_i = mx.contiguous(hidden)
        vision_cache.put(items[i][1], feat_i)
        results[i] = feat_i

    if skipped_indices:
        ref = next((r for r in results if r is not None), None)
        hidden_dim = int(ref.shape[-1]) if ref is not None else int(hidden_dim_hint)
        feat_dtype = ref.dtype if ref is not None else proj_dtype
        for i in skipped_indices:
            results[i] = mx.zeros((items[i][4], hidden_dim), dtype=feat_dtype)

    prefix_skipped = len(skipped_indices)
    hits = feature_hits + prefix_skipped
    if breakdown is not None:
        breakdown["feature_hits"] = feature_hits
        breakdown["prefix_skipped"] = prefix_skipped

    assembled = (
        results[0] if len(results) == 1 else mx.concatenate(results, axis=0)
    )
    return assembled, hits, total


def _prepare_gemma4_per_image_features(
    model: Any,
    pixel_values: Any,
    image_position_ids: Any,
    *,
    vision_cache: VisionFeatureCache,
    per_image_keys: Sequence[str],
    cached_prefix_len: int,
    image_spans: Sequence[tuple[int, int]],
    breakdown: Optional[dict[str, int]] = None,
) -> tuple[Optional[mx.array], int, int]:
    total = len(per_image_keys)
    is_list = isinstance(pixel_values, (list, tuple))
    if is_list:
        if len(pixel_values) != total:
            return None, 0, total
    elif isinstance(pixel_values, mx.array):
        if pixel_values.ndim < 3 or int(pixel_values.shape[0]) != total:
            return None, 0, total
    else:
        return None, 0, total

    pos_is_list = isinstance(image_position_ids, (list, tuple))
    if image_position_ids is not None:
        if pos_is_list and len(image_position_ids) != total:
            return None, 0, total
        if isinstance(image_position_ids, mx.array) and (
            image_position_ids.ndim < 2 or int(image_position_ids.shape[0]) != total
        ):
            return None, 0, total

    hidden_dim_hint = _infer_lm_hidden_size(model)
    lm = getattr(model, "language_model", None)
    emb_mod = getattr(getattr(lm, "model", None), "embed_tokens", None)
    default_dtype = module_compute_dtype(emb_mod, fallback=mx.bfloat16)

    results: list[Optional[mx.array]] = [None] * total
    skipped_indices: list[int] = []
    feature_hits = 0

    for idx in range(total):
        expected_tokens = (
            image_spans[idx][1] - image_spans[idx][0] if image_spans else None
        )
        tok_tag = str(expected_tokens) if expected_tokens is not None else "auto"
        entry_key = f"gemma4_img:{per_image_keys[idx]}:{tok_tag}"
        cached_feat = vision_cache.get(entry_key)
        if (
            isinstance(cached_feat, mx.array)
            and cached_feat.ndim == 2
            and (expected_tokens is None or int(cached_feat.shape[0]) == expected_tokens)
        ):
            results[idx] = cached_feat
            feature_hits += 1
            continue

        if (
            cached_prefix_len > 0
            and image_spans
            and expected_tokens is not None
            and image_spans[idx][1] <= cached_prefix_len
            and hidden_dim_hint is not None
        ):
            skipped_indices.append(idx)
            continue

        if is_list:
            pv_i = pixel_values[idx]
            if not isinstance(pv_i, mx.array):
                pv_i = mx.array(pv_i)
            pos_i = image_position_ids[idx] if pos_is_list else None
            if pos_i is not None and not isinstance(pos_i, mx.array):
                pos_i = mx.array(pos_i)
            if pos_i is not None and pv_i.ndim == 2:
                pv_i = pv_i[None]
            if pos_i is not None and pos_i.ndim == 2:
                pos_i = pos_i[None]
            if pos_i is None and pv_i.ndim == 3:
                pv_i = pv_i[None]
        else:
            pv_i = pixel_values[idx : idx + 1]
            pos_i = (
                image_position_ids[idx : idx + 1]
                if isinstance(image_position_ids, mx.array)
                else None
            )

        pv_i, pos_i = _trim_gemma4_single_image(pv_i, pos_i)
        enc = (
            model.encode_image(pv_i, pos_i)
            if pos_i is not None
            else model.encode_image(pv_i)
        )
        mx.eval(enc)
        if not isinstance(enc, mx.array) or enc.ndim != 3 or int(enc.shape[0]) != 1:
            return None, 0, total
        feat_i = mx.contiguous(enc[0])
        if expected_tokens is not None and int(feat_i.shape[0]) != expected_tokens:
            return None, 0, total
        vision_cache.put(entry_key, feat_i)
        results[idx] = feat_i

    if skipped_indices:
        ref = next((r for r in results if r is not None), None)
        hidden_dim = int(ref.shape[-1]) if ref is not None else int(hidden_dim_hint)
        feat_dtype = ref.dtype if ref is not None else default_dtype
        for i in skipped_indices:
            tok_cnt = image_spans[i][1] - image_spans[i][0]
            results[i] = mx.zeros((tok_cnt, hidden_dim), dtype=feat_dtype)

    prefix_skipped = len(skipped_indices)
    hits = feature_hits + prefix_skipped
    if breakdown is not None:
        breakdown["feature_hits"] = feature_hits
        breakdown["prefix_skipped"] = prefix_skipped

    assembled = (
        results[0][None]
        if len(results) == 1
        else mx.concatenate(results, axis=0)[None]
    )
    return assembled, hits, total


def _prepare_grid_encode_image_features(
    model: Any,
    pixel_values: mx.array,
    image_grid_thw: mx.array,
    *,
    vision_cache: VisionFeatureCache,
    per_image_keys: Sequence[str],
    cached_prefix_len: int,
    image_spans: Sequence[tuple[int, int]],
    breakdown: Optional[dict[str, int]] = None,
) -> tuple[Optional[mx.array], int, int]:
    total = len(per_image_keys)
    if (
        total == 0
        or not isinstance(pixel_values, mx.array)
        or not isinstance(image_grid_thw, mx.array)
        or image_grid_thw.ndim != 2
        or int(image_grid_thw.shape[0]) != total
        or int(image_grid_thw.shape[1]) != 3
    ):
        return None, 0, total

    vision_cfg = getattr(getattr(model, "config", None), "vision_config", None)
    merge_size = int(
        getattr(vision_cfg, "merge_size", None)
        or getattr(vision_cfg, "spatial_merge_size", 2)
        or 2
    )
    merge_sq = merge_size * merge_size
    grid_dtype = image_grid_thw.dtype
    grid_rows = [[int(x) for x in row] for row in image_grid_thw.tolist()]
    patch_counts = [t * h * w for t, h, w in grid_rows]
    if sum(patch_counts) != int(pixel_values.shape[0]) or any(
        p <= 0 or (p % merge_sq) != 0 for p in patch_counts
    ):
        return None, 0, total
    tok_counts = [p // merge_sq for p in patch_counts]
    if image_spans and any(
        (e - s) != tok_cnt for (s, e), tok_cnt in zip(image_spans, tok_counts)
    ):
        return None, 0, total

    hidden_dim_hint = _infer_lm_hidden_size(model)
    lm = getattr(model, "language_model", None)
    emb_mod = getattr(getattr(lm, "model", None), "embed_tokens", None)
    default_dtype = module_compute_dtype(emb_mod, fallback=mx.bfloat16)

    results: list[Optional[mx.array]] = [None] * total
    skipped_indices: list[int] = []
    feature_hits = 0
    cur = 0
    for idx in range(total):
        t, h, w = grid_rows[idx]
        p = patch_counts[idx]
        tok_cnt = tok_counts[idx]
        sp = image_spans[idx] if image_spans else None
        pv_slice = pixel_values[cur : cur + p]
        cur += p
        entry_key = f"grid_img:{per_image_keys[idx]}:{t}x{h}x{w}"
        cached_feat = vision_cache.get(entry_key)
        if (
            isinstance(cached_feat, mx.array)
            and cached_feat.ndim == 2
            and int(cached_feat.shape[0]) == tok_cnt
        ):
            results[idx] = cached_feat
            feature_hits += 1
            continue
        if (
            cached_prefix_len > 0
            and sp is not None
            and sp[1] <= cached_prefix_len
            and hidden_dim_hint is not None
        ):
            skipped_indices.append(idx)
            continue

        grid_i = mx.array([[t, h, w]], dtype=grid_dtype)
        enc = model.encode_image(pv_slice, image_grid_thw=grid_i)
        if isinstance(enc, tuple):
            enc = enc[0]
        mx.eval(enc)
        if not isinstance(enc, mx.array):
            return None, 0, total
        if enc.ndim == 3 and int(enc.shape[0]) == 1:
            enc = enc[0]
        if enc.ndim != 2 or int(enc.shape[0]) != tok_cnt:
            return None, 0, total
        feat_i = mx.contiguous(enc)
        vision_cache.put(entry_key, feat_i)
        results[idx] = feat_i

    if skipped_indices:
        ref = next((r for r in results if r is not None), None)
        hidden_dim = int(ref.shape[-1]) if ref is not None else int(hidden_dim_hint)
        feat_dtype = ref.dtype if ref is not None else default_dtype
        for i in skipped_indices:
            results[i] = mx.zeros((tok_counts[i], hidden_dim), dtype=feat_dtype)

    prefix_skipped = len(skipped_indices)
    hits = feature_hits + prefix_skipped
    if breakdown is not None:
        breakdown["feature_hits"] = feature_hits
        breakdown["prefix_skipped"] = prefix_skipped

    assembled = (
        results[0] if len(results) == 1 else mx.concatenate(results, axis=0)
    )
    return assembled, hits, total
