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
import threading
from collections import OrderedDict
from typing import Any, Optional, Sequence

import mlx.core as mx

from .prefix_cache import detach_for_cache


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

    def __init__(self, max_entries: int = 20, max_bytes: int = 8_000_000_000):
        self._cache: OrderedDict[str, mx.array] = OrderedDict()
        self._entry_bytes: dict[str, int] = {}
        self._max_entries = max_entries
        self._max_bytes = max_bytes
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

        # A model may store one array or a list of per-image arrays
        # (deepseek_v4); both count against the byte cap.
        try:
            detach_for_cache(features)
            parts = features if isinstance(features, (list, tuple)) else [features]
            new_bytes = sum(int(f.nbytes) for f in parts)
        except Exception:
            new_bytes = 0

        with self._lock:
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
    """True when ``model.get_input_embeddings`` consumes ``cached_image_features``."""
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


def prepare_per_image_vision_features(
    model: Any,
    raw_inputs: dict[str, Any],
    *,
    vision_cache: Optional[VisionFeatureCache],
    per_image_keys: Sequence[str],
    cached_prefix_len: int = 0,
    image_spans: Sequence[tuple[int, int]] = (),
) -> tuple[Optional[mx.array], int, int]:
    """Assemble ``cached_image_features`` per image, skipping cached/prefix ViT work.

    Returns ``(features_or_none, cached_or_skipped_count, total_images)``.
    Stands down cleanly (returning ``(None, 0, total)``) for any model family
    or tensor layout it cannot verify, letting upstream ``get_input_embeddings``
    run unchanged.
    """
    total = len(per_image_keys)
    pixel_values = raw_inputs.get("pixel_values")
    if (
        pixel_values is None
        or total == 0
        or vision_cache is None
        or not _model_accepts_cached_image_features(model)
    ):
        return None, 0, total

    # Stand down when mixed non-image media tensors are present so we never
    # interfere with combined video/audio embedding paths.
    if any(
        raw_inputs.get(k) is not None
        for k in ("pixel_values_videos", "audio_features", "input_features")
    ):
        return None, 0, total

    spans_aligned = len(image_spans) == total
    image_grid_thw = raw_inputs.get("image_grid_thw")

    # Path A: Qwen3.5 / Qwen4 / Qwen4Exp (patch rows partitioned by image_grid_thw).
    if isinstance(image_grid_thw, mx.array):
        return _prepare_qwen_per_image_features(
            model,
            pixel_values,
            image_grid_thw,
            vision_cache=vision_cache,
            per_image_keys=per_image_keys,
            cached_prefix_len=cached_prefix_len,
            image_spans=image_spans if spans_aligned else (),
        )

    # Path B: Gemma 4 (per-image encode_image with optional image_position_ids).
    if callable(getattr(model, "encode_image", None)):
        return _prepare_gemma4_per_image_features(
            model,
            pixel_values,
            raw_inputs.get("image_position_ids"),
            vision_cache=vision_cache,
            per_image_keys=per_image_keys,
            cached_prefix_len=cached_prefix_len,
            image_spans=image_spans if spans_aligned else (),
        )

    return None, 0, total


def _prepare_qwen_per_image_features(
    model: Any,
    pixel_values: Any,
    image_grid_thw: mx.array,
    *,
    vision_cache: VisionFeatureCache,
    per_image_keys: Sequence[str],
    cached_prefix_len: int,
    image_spans: Sequence[tuple[int, int]],
) -> tuple[Optional[mx.array], int, int]:
    total = len(per_image_keys)
    if (
        not isinstance(pixel_values, mx.array)
        or image_grid_thw.ndim != 2
        or int(image_grid_thw.shape[0]) != total
        or int(image_grid_thw.shape[1]) != 3
    ):
        return None, 0, total

    vision_tower = getattr(model, "vision_tower", None)
    if not callable(vision_tower):
        return None, 0, total

    vision_cfg = getattr(getattr(model, "config", None), "vision_config", None)
    # Models with deepstack intermediate visual features need the model's own
    # deepstack scatter path rather than cached_image_features alone.
    if getattr(vision_cfg, "deepstack_visual_indexes", None):
        return None, 0, total

    proj_weight = getattr(
        getattr(getattr(vision_tower, "patch_embed", None), "proj", None),
        "weight",
        None,
    )
    proj_dtype = getattr(proj_weight, "dtype", None)
    if proj_dtype is None:
        return None, 0, total

    merge_size = int(
        getattr(vision_cfg, "spatial_merge_size", None)
        or getattr(vision_tower, "spatial_merge_size", 2)
        or 2
    )
    merge_sq = merge_size * merge_size
    grid_rows = [[int(x) for x in row] for row in image_grid_thw.tolist()]
    patch_counts = [t * h * w for t, h, w in grid_rows]
    if sum(patch_counts) != int(pixel_values.shape[0]) or any(
        p <= 0 or (p % merge_sq) != 0 for p in patch_counts
    ):
        return None, 0, total

    token_counts = [p // merge_sq for p in patch_counts]
    if image_spans and any(
        (e - s) != tok_cnt for (s, e), tok_cnt in zip(image_spans, token_counts)
    ):
        return None, 0, total

    patch_offsets = []
    cur = 0
    for p in patch_counts:
        patch_offsets.append((cur, cur + p))
        cur += p

    hidden_dim_hint = _infer_lm_hidden_size(model)
    results: list[Optional[mx.array]] = [None] * total
    miss_indices: list[int] = []
    skipped_indices: list[int] = []
    entry_keys: list[str] = []
    hits = 0

    for idx in range(total):
        t, h, w = grid_rows[idx]
        entry_key = f"qwen_img:{per_image_keys[idx]}:{t}x{h}x{w}"
        entry_keys.append(entry_key)
        cached_feat = vision_cache.get(entry_key)
        if (
            isinstance(cached_feat, mx.array)
            and cached_feat.ndim == 2
            and int(cached_feat.shape[0]) == token_counts[idx]
        ):
            results[idx] = cached_feat
            hits += 1
        elif (
            cached_prefix_len > 0
            and image_spans
            and image_spans[idx][1] <= cached_prefix_len
            and hidden_dim_hint is not None
        ):
            # Tokens for this image fall entirely inside the restored KV prefix
            # and are sliced off before prefill; skip running the vision tower.
            skipped_indices.append(idx)
            hits += 1
        else:
            miss_indices.append(idx)

    if miss_indices:
        miss_slices = [
            pixel_values[patch_offsets[i][0] : patch_offsets[i][1]]
            for i in miss_indices
        ]
        miss_pixels = (
            miss_slices[0]
            if len(miss_slices) == 1
            else mx.concatenate(miss_slices, axis=0)
        ).astype(proj_dtype)
        miss_grid = mx.array(
            [grid_rows[i] for i in miss_indices], dtype=image_grid_thw.dtype
        )
        out = vision_tower(miss_pixels, miss_grid)
        hidden = out[0] if isinstance(out, tuple) else out
        mx.eval(hidden)
        expected_miss_tokens = sum(token_counts[i] for i in miss_indices)
        if not isinstance(hidden, mx.array) or hidden.ndim != 2 or int(hidden.shape[0]) != expected_miss_tokens:
            return None, 0, total
        off = 0
        for i in miss_indices:
            cnt = token_counts[i]
            feat_i = mx.contiguous(hidden[off : off + cnt])
            vision_cache.put(entry_keys[i], feat_i)
            results[i] = feat_i
            off += cnt

    if skipped_indices:
        ref = next((r for r in results if r is not None), None)
        hidden_dim = int(ref.shape[-1]) if ref is not None else int(hidden_dim_hint)
        feat_dtype = ref.dtype if ref is not None else proj_dtype
        for i in skipped_indices:
            results[i] = mx.zeros((token_counts[i], hidden_dim), dtype=feat_dtype)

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
    emb_weight = getattr(getattr(getattr(lm, "model", None), "embed_tokens", None), "weight", None)
    default_dtype = getattr(emb_weight, "dtype", mx.bfloat16)

    results: list[Optional[mx.array]] = [None] * total
    skipped_indices: list[int] = []
    hits = 0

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
            hits += 1
            continue

        if (
            cached_prefix_len > 0
            and image_spans
            and expected_tokens is not None
            and image_spans[idx][1] <= cached_prefix_len
            and hidden_dim_hint is not None
        ):
            skipped_indices.append(idx)
            hits += 1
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

    assembled = (
        results[0][None]
        if len(results) == 1
        else mx.concatenate(results, axis=0)[None]
    )
    return assembled, hits, total
