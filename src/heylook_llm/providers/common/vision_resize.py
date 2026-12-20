# src/heylook_llm/providers/common/vision_resize.py
"""Vision image geometry helpers and zero-resample MLX processor fast path.

Two responsibilities shared by the MLX provider and ``POST /v1/models/{id}/image-plan``:

1. ``bind_zero_resample_fast_path(processor)``:
   HuggingFace's ``Qwen2VLImageProcessorPil`` / ``Qwen2VLImageProcessor`` call
   ``smart_resize()`` and then invoke ``super().resize(...)`` unconditionally —
   converting numpy CHW -> PIL -> copy -> numpy -> transpose even when
   ``(resized_height, resized_width) == (height, width)``. Binding an exact-size
   short-circuit on the loaded processor instance eliminates redundant CPU copies
   and resampling for already patch-aligned inputs (matching ``mlx_vlm``'s own
   ``Qwen3VLImageProcessor`` and ``Gemma4ImageProcessor``, which already short-circuit).

2. ``solve_aligned_size_for_budget(...)``:
   Pure aspect-ratio-preserving solver snapping ``(width, height)`` to exact
   multiples of ``patch_align_px`` within a target vision token budget and the
   model's ``min_pixels`` / ``max_pixels`` / ``max_soft_tokens`` bounds.
"""

from __future__ import annotations

import inspect
import logging
import math
from functools import wraps
from typing import Any, Sequence

logger = logging.getLogger(__name__)

_QWEN_HF_PROCESSOR_CLASSES = frozenset({
    "Qwen2VLImageProcessorPil",
    "Qwen2VLImageProcessor",
    "Qwen2VLImageProcessorFast",
})


def bind_zero_resample_fast_path(processor: Any) -> bool:
    """Attach a per-instance exact-size no-op guard to HF Qwen2VL image processors.

    Returns True when a wrapper was bound (or already bound), False when the
    processor already skips exact-size resizes or is unsupported.
    """
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return False
    if getattr(image_processor, "_heylook_zero_resample_bound", False):
        return True

    cls_name = type(image_processor).__name__
    orig_resize = getattr(image_processor, "resize", None)
    if cls_name not in _QWEN_HF_PROCESSOR_CLASSES or not callable(orig_resize):
        return False

    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    except Exception:
        try:
            from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize
        except Exception:
            return False

    @wraps(orig_resize)
    def _zero_resample_resize(*args, **kwargs):
        # Supports both Qwen2VLImageProcessorPil(image, size, resample, factor)
        # and Qwen2VLImageProcessor(images, size, resample, factor).
        img = kwargs.get("image")
        if img is None:
            img = kwargs.get("images")
        if img is None and args:
            img = args[0]

        size = kwargs.get("size")
        if size is None and len(args) > 1:
            size = args[1]

        factor = kwargs.get("factor")
        if factor is None and len(args) > 3:
            factor = args[3]

        shape = getattr(img, "shape", None)
        shortest = getattr(size, "shortest_edge", None) if size is not None else None
        longest = getattr(size, "longest_edge", None) if size is not None else None
        if (
            shape is not None
            and len(shape) >= 2
            and isinstance(factor, int)
            and factor > 0
            and shortest
            and longest
        ):
            height, width = int(shape[-2]), int(shape[-1])
            try:
                rh, rw = smart_resize(
                    height,
                    width,
                    factor=factor,
                    min_pixels=int(shortest),
                    max_pixels=int(longest),
                )
            except Exception:
                rh, rw = -1, -1
            if rh == height and rw == width:
                image_processor._heylook_zero_resample_hits = (
                    getattr(image_processor, "_heylook_zero_resample_hits", 0) + 1
                )
                return img

        return orig_resize(*args, **kwargs)

    try:
        image_processor.resize = _zero_resample_resize
        image_processor._heylook_zero_resample_bound = True
        image_processor._heylook_zero_resample_hits = 0
        logger.debug("vision_resize: bound zero-resample fast path on %s", cls_name)
        return True
    except Exception:
        return False


def solve_aligned_size_for_budget(
    width: int,
    height: int,
    *,
    max_tokens: int,
    patch_align_px: int,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    max_soft_tokens: int | None = None,
    supported_soft_tokens: Sequence[int] | None = None,
) -> tuple[int, int]:
    """Compute the sharpest aspect-preserving ``(w, h)`` snapped to ``patch_align_px``.

    - Keeps ``(w // patch_align_px) * (h // patch_align_px) <= effective_tokens``
      whenever ``effective_tokens >= 1``.
    - Never upscales past the source's aligned size unless the source falls below
      ``min_pixels`` (where the vision processor would upscale anyway).
    - Clamps to ``max_pixels`` and either ``max(supported_soft_tokens)`` (snapping
      the budget to the largest supported discrete tier <= ``max_tokens``) or
      ``max_soft_tokens`` when ``supported_soft_tokens`` is unset.
    """
    align = max(1, int(patch_align_px))
    w = max(1, int(width))
    h = max(1, int(height))

    tiers = (
        sorted({int(t) for t in supported_soft_tokens if int(t) > 0})
        if supported_soft_tokens
        else []
    )
    soft_ceiling = tiers[-1] if tiers else (
        int(max_soft_tokens) if (max_soft_tokens is not None and max_soft_tokens > 0) else None
    )

    eff_tokens = max(1, int(max_tokens))
    if tiers:
        eff_tokens = min(eff_tokens, soft_ceiling)  # type: ignore[arg-type]
        eff_tokens = max((t for t in tiers if t <= eff_tokens), default=tiers[0])
    elif soft_ceiling is not None:
        eff_tokens = min(eff_tokens, soft_ceiling)

    token_px = align * align
    budget_px = eff_tokens * token_px
    if max_pixels is not None and max_pixels > 0:
        budget_px = min(budget_px, int(max_pixels))
        eff_tokens = max(1, min(eff_tokens, budget_px // token_px))

    min_px = max(token_px, int(min_pixels or 0))
    if max_pixels is not None and max_pixels > 0:
        min_px = min(min_px, int(max_pixels))
    # Never recommend below the model's own min_pixels floor, otherwise the
    # vision processor will upscale and resample the image anyway.
    if budget_px < min_px:
        budget_px = min_px
        eff_tokens = max(eff_tokens, math.ceil(min_px / token_px))
    src_px = w * h

    if src_px > budget_px:
        scale = math.sqrt(budget_px / src_px)
    elif src_px < min_px:
        scale = math.sqrt(min_px / src_px)
    else:
        scale = 1.0

    gw = max(1, round((w * scale) / align))
    gh = max(1, round((h * scale) / align))
    aspect = w / h

    # Step down while over the token/pixel budget, picking the axis whose
    # decrement stays closest to the original aspect ratio.
    while gw * gh > eff_tokens and (gw > 1 or gh > 1):
        if gw == 1:
            gh -= 1
        elif gh == 1:
            gw -= 1
        else:
            err_w = abs(((gw - 1) / gh) - aspect)
            err_h = abs((gw / (gh - 1)) - aspect)
            if err_w <= err_h:
                gw -= 1
            else:
                gh -= 1

    # Respect min_pixels: first prefer candidates within eff_tokens, then
    # allow crossing eff_tokens (up to hard max_pixels/max_soft_tokens) so a
    # non-square aspect near min_pixels (e.g. 9x7=63 vs min 64) still clears
    # the processor's own upscale floor.
    hard_max_tokens = eff_tokens
    if max_pixels is not None and max_pixels > 0:
        hard_max_tokens = max(hard_max_tokens, int(max_pixels) // token_px)
    else:
        hard_max_tokens = max(hard_max_tokens, math.ceil(min_px / token_px) + gw + gh)
    if soft_ceiling is not None:
        hard_max_tokens = min(hard_max_tokens, soft_ceiling)

    while gw * gh * token_px < min_px:
        cand_w = (gw + 1, gh) if (gw + 1) * gh <= eff_tokens else None
        cand_h = (gw, gh + 1) if gw * (gh + 1) <= eff_tokens else None
        if cand_w is None and cand_h is None:
            cand_w = (gw + 1, gh) if (gw + 1) * gh <= hard_max_tokens else None
            cand_h = (gw, gh + 1) if gw * (gh + 1) <= hard_max_tokens else None
        if cand_w is None and cand_h is None:
            break
        if cand_w is not None and cand_h is not None:
            err_w = abs((cand_w[0] / cand_w[1]) - aspect)
            err_h = abs((cand_h[0] / cand_h[1]) - aspect)
            gw, gh = cand_w if err_w <= err_h else cand_h
        else:
            gw, gh = cand_w or cand_h  # type: ignore[misc]

    return gw * align, gh * align


def image_budget_processor_kwargs(
    processor: Any, image_max_tokens: int | None
) -> dict[str, Any]:
    """Map ``image_max_tokens`` to the loaded native VLM processor's real resize kwarg."""
    if image_max_tokens is None or isinstance(image_max_tokens, bool):
        return {}
    budget = int(image_max_tokens)
    if budget <= 0:
        return {}
    ip = getattr(processor, "image_processor", None)
    tiers = getattr(ip, "supported_soft_tokens", None)
    if isinstance(tiers, (list, tuple)) and tiers:
        norm = sorted({int(t) for t in tiers if isinstance(t, int) and not isinstance(t, bool) and t > 0})
        if norm:
            capped = min(budget, norm[-1])
            tier = max((t for t in norm if t <= capped), default=norm[0])
            return {"max_soft_tokens": tier}
    call_fn = getattr(processor, "__call__", None)
    try:
        params = inspect.signature(call_fn).parameters if callable(call_fn) else {}
    except (TypeError, ValueError):
        params = {}
    if "max_image_tokens" in params:
        return {"max_image_tokens": budget}
    if ip is not None and (
        getattr(ip, "min_pixels", None) is not None
        or getattr(ip, "max_pixels", None) is not None
    ):
        ps = getattr(ip, "patch_size", None)
        merge = (
            getattr(ip, "merge_size", None)
            or getattr(ip, "spatial_merge_size", None)
            or getattr(ip, "pooling_kernel_size", None)
            or 1
        )
        if isinstance(ps, int) and ps > 0:
            align = ps * int(merge)
            floor_px = int(getattr(ip, "min_pixels", 0) or (align * align))
            return {"max_pixels": max(floor_px, budget * align * align)}
    return {}
