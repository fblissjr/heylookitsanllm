# src/heylook_llm/image_plan.py
"""What an image of a given size costs a RESIDENT model (plan W4).

Derived from the engine itself, never from a copy of its resize rules:

- MLX: the loaded model's own processor, through the same
  `prepare_inputs` heylook's vision path calls, on a synthetic image of each
  size. `tokens` is what the image adds to the prompt (placeholders plus any
  start/end markers); `target` is the size the processor resized to, where
  it says (a Qwen grid, Gemma 4 position ids, or a 4-D pixel tensor).
- gguf: the running llama-server's own counter
  (`/v1/chat/completions/input_tokens`, which runs no vision encode), an
  image request minus the same request without it. llama.cpp does not say
  what size it resized to, so `target` is null.

Optional ``max_tokens`` budget solving (Phase 3): when ``max_tokens`` is given,
each row also computes a patch-aligned, aspect-preserving ``recommended`` size
using the model's derived vision geometry (``patch_align_px``, ``min_pixels``,
``max_pixels``, ``max_soft_tokens``) and verifies its exact token cost on the
loaded engine (backing off once if wrapper/delimiter tokens push it past
``max_tokens``).

Resident only, like the prompt preview: planning must never load a model.
The plan's replica-and-rule-name design (a hand copy of each family's resize
arithmetic) was dropped for this: the engine's own answer cannot drift from
the engine.
"""
from __future__ import annotations

import base64
import io
import json
import math
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .providers.base import InvalidGenerationRequest
from .providers.common.vision_resize import (
    apply_image_budgets,
    image_budget_processor_kwargs,
    size_within_budget,
    snap_to_tier,
    solve_aligned_size_for_budget,
)


class UnloadedPlanUnavailable(InvalidGenerationRequest):
    """Raised when an unloaded model lacks static vision geometry on disk."""

# A bound on one call, reasoned: planning is interactive (staging an image),
# and each size runs the processor once.
MAX_SIZES = 16
MAX_SIDE_PX = 16384


def _synthetic(w: int, h: int):
    from PIL import Image

    return Image.new("RGB", (w, h), (128, 128, 128))


def _check(sizes: list) -> list[tuple[int, int]]:
    if not sizes or len(sizes) > MAX_SIZES:
        raise InvalidGenerationRequest(f"give 1 to {MAX_SIZES} sizes")
    out = []
    for s in sizes:
        w, h = int(s[0]), int(s[1])
        if not (1 <= w <= MAX_SIDE_PX and 1 <= h <= MAX_SIDE_PX):
            raise InvalidGenerationRequest(f"size {w}x{h} is outside 1..{MAX_SIDE_PX} px")
        out.append((w, h))
    return out


def _pos_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _soft_token_tiers(value: Any) -> list[int] | None:
    if not isinstance(value, (list, tuple)):
        return None
    tiers = sorted({int(t) for t in value if isinstance(t, int) and not isinstance(t, bool) and t > 0})
    return tiers or None


def _provider_vision_geometry(provider: Any) -> dict[str, Any]:
    """Read patch-grid geometry from the loaded provider's files/processor."""
    geom: dict[str, Any] = {
        "patch_align_px": None,
        "min_pixels": None,
        "max_pixels": None,
        "max_soft_tokens": None,
        "supported_soft_tokens": None,
    }
    cfg = getattr(provider, "config", None) or {}
    if getattr(provider, "provider_name", "") == "gguf":
        mmproj = cfg.get("mmproj_path")
        if mmproj:
            try:
                from . import gguf_metadata

                raw = gguf_metadata.vision_geometry(Path(str(mmproj)).expanduser())
                geom["patch_align_px"] = _pos_int(raw.get("patch_align_px"))
                geom["min_pixels"] = _pos_int(raw.get("min_pixels"))
                geom["max_pixels"] = _pos_int(raw.get("max_pixels"))
            except Exception:
                pass
        return geom

    # MLX: prefer static describe over model_path, falling back to live image_processor attrs.
    if cfg.get("model_path"):
        try:
            from .providers import mlx_describe

            vision = mlx_describe._vision(getattr(provider, "model_id", ""), cfg)
            if isinstance(vision, dict):
                for key in ("patch_align_px", "min_pixels", "max_pixels", "max_soft_tokens"):
                    fact = vision.get(key)
                    val = getattr(fact, "value", fact) if fact is not None else None
                    geom[key] = _pos_int(val)
                sst = vision.get("supported_soft_tokens")
                geom["supported_soft_tokens"] = _soft_token_tiers(getattr(sst, "value", sst))
        except Exception:
            pass

    proc = getattr(provider, "processor", None)
    ip = getattr(proc, "image_processor", None)
    if ip is not None:
        if geom["patch_align_px"] is None:
            ps = _pos_int(getattr(ip, "patch_size", None))
            merge = (
                _pos_int(getattr(ip, "merge_size", None))
                or _pos_int(getattr(ip, "spatial_merge_size", None))
                or _pos_int(getattr(ip, "pooling_kernel_size", None))
                or 1
            )
            if ps is not None:
                geom["patch_align_px"] = ps * merge
        if geom["min_pixels"] is None:
            geom["min_pixels"] = _pos_int(getattr(ip, "min_pixels", None))
        if geom["max_pixels"] is None:
            geom["max_pixels"] = _pos_int(getattr(ip, "max_pixels", None))
        if geom["max_soft_tokens"] is None:
            geom["max_soft_tokens"] = _pos_int(getattr(ip, "max_soft_tokens", None))
        if geom["supported_soft_tokens"] is None:
            geom["supported_soft_tokens"] = _soft_token_tiers(
                getattr(ip, "supported_soft_tokens", None)
            )
        size = getattr(ip, "size", None)
        if isinstance(size, dict):
            if geom["min_pixels"] is None:
                se = _pos_int(size.get("shortest_edge"))
                if se is not None and se >= 4096:
                    geom["min_pixels"] = se
            if geom["max_pixels"] is None:
                le = _pos_int(size.get("longest_edge"))
                if le is not None and le >= 4096:
                    geom["max_pixels"] = le
    return geom


def _recommend_for_budget(
    w: int,
    h: int,
    *,
    max_tokens: int,
    geom: dict[str, Any],
    price_fn: Callable[..., tuple[int, list[int] | None]],
    cache: dict[Any, tuple[int, list[int] | None]],
) -> tuple[list[int], int] | None:
    """Solve a patch-aligned size under ``max_tokens`` and verify via ``price_fn``."""
    align = geom.get("patch_align_px")
    if not align:
        return None
    tiers = geom.get("supported_soft_tokens")
    snapped_tier = snap_to_tier(max_tokens, tiers)

    def _priced(cw: int, ch: int) -> tuple[int, list[int] | None]:
        key = (cw, ch, snapped_tier)
        if key not in cache:
            if snapped_tier is not None:
                cache[key] = price_fn(cw, ch, soft_tokens=snapped_tier)
            else:
                cache[key] = price_fn(cw, ch)
        return cache[key]

    rw, rh = solve_aligned_size_for_budget(
        w,
        h,
        max_tokens=max_tokens,
        patch_align_px=align,
        min_pixels=geom.get("min_pixels"),
        max_pixels=geom.get("max_pixels"),
        max_soft_tokens=geom.get("max_soft_tokens"),
        supported_soft_tokens=tiers,
    )
    tokens, _ = _priced(rw, rh)
    # Delimiter/framing tokens (e.g. <|vision_start|> + <|vision_end|>) can push
    # an exact-grid solve 1..4 tokens above max_tokens on continuous pixel-budget
    # models; re-solve once with that exact overhead subtracted so
    # recommended_tokens <= max_tokens whenever feasible. Skip on stepped models
    # (`tiers` set, e.g. Gemma 4): subtracting 2 framing tokens from an exact tier
    # (1120 -> 1118) would snap all the way down to the next lower tier (560).
    if tokens > max_tokens and not tiers:
        overhead = tokens - (rw // align) * (rh // align)
        if overhead > 0 and max_tokens - overhead >= 1:
            rw2, rh2 = solve_aligned_size_for_budget(
                w,
                h,
                max_tokens=max_tokens - overhead,
                patch_align_px=align,
                min_pixels=geom.get("min_pixels"),
                max_pixels=geom.get("max_pixels"),
                max_soft_tokens=geom.get("max_soft_tokens"),
                supported_soft_tokens=tiers,
            )
            if (rw2, rh2) != (rw, rh):
                tokens2, _ = _priced(rw2, rh2)
                if tokens2 <= tokens:
                    rw, rh, tokens = rw2, rh2, tokens2
    return [rw, rh], tokens


def _static_vision_geometry_from_config(
    model_id: str, config: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Derive static vision patch-grid geometry from checkpoint files without loading."""
    geom: dict[str, Any] = {
        "patch_align_px": None,
        "min_pixels": None,
        "max_pixels": None,
        "max_soft_tokens": None,
        "supported_soft_tokens": None,
    }
    provider_kind = str(config.get("provider") or "").strip().lower()
    if provider_kind == "gguf" or (not provider_kind and config.get("mmproj_path")):
        mmproj = config.get("mmproj_path")
        if not mmproj:
            return "llama.cpp", geom
        try:
            from . import gguf_metadata

            raw = gguf_metadata.vision_geometry(Path(str(mmproj)).expanduser())
            geom["patch_align_px"] = _pos_int(raw.get("patch_align_px"))
            geom["min_pixels"] = _pos_int(raw.get("min_pixels"))
            geom["max_pixels"] = _pos_int(raw.get("max_pixels"))
        except Exception:
            pass
        return "llama.cpp", geom

    if config.get("vision") is False:
        return "mlx", geom

    if config.get("model_path"):
        try:
            from .providers import mlx_describe

            vision = mlx_describe._vision(model_id, config)
            if isinstance(vision, dict):
                for key in ("patch_align_px", "min_pixels", "max_pixels", "max_soft_tokens"):
                    fact = vision.get(key)
                    val = getattr(fact, "value", fact) if fact is not None else None
                    geom[key] = _pos_int(val)
                sst = vision.get("supported_soft_tokens")
                geom["supported_soft_tokens"] = _soft_token_tiers(getattr(sst, "value", sst))
        except Exception:
            pass
    return "mlx", geom


def _check_budgets(budgets: list | None, sizes: list) -> list[int | None]:
    if budgets is None:
        return [None] * len(sizes)
    if len(budgets) != len(sizes):
        raise InvalidGenerationRequest("give one budget (or null) per size")
    return budgets


def _static_grid_price(
    w: int, h: int, geom: dict[str, Any], budget: int | None = None
) -> tuple[int, list[int]]:
    """Estimate patch-aligned target dimensions & vision token count from static geometry."""
    align = int(geom["patch_align_px"] or 1)
    tiers = geom.get("supported_soft_tokens")
    if tiers:
        # Gemma 4 resizes every picture, larger or smaller, to fill its step.
        from .models.gemma4.processor import fills_step, get_aspect_ratio_preserving_size

        step = snap_to_tier(budget, tiers) if budget else geom.get("max_soft_tokens") or max(tiers)
        th, tw = h, w
        if not (budget and fills_step(h, w, align, step)):
            th, tw = get_aspect_ratio_preserving_size(h, w, align, step, 1)
        return (tw // align) * (th // align), [tw, th]
    if budget:
        w, h = size_within_budget(w, h, budget, patch_align_px=align,
                                  min_pixels=geom.get("min_pixels"))
    min_px = geom.get("min_pixels")
    max_px = geom.get("max_pixels")
    max_soft = geom.get("max_soft_tokens")
    if max_soft:
        soft_px = int(max_soft) * align * align
        max_px = min(max_px, soft_px) if max_px else soft_px

    cur_px = w * h
    scale = 1.0
    if max_px and cur_px > max_px:
        scale = math.sqrt(max_px / cur_px)
    elif min_px and cur_px < min_px:
        scale = math.sqrt(min_px / cur_px)

    sw = max(align, round((w * scale) / align) * align)
    sh = max(align, round((h * scale) / align) * align)
    if max_px and sw * sh > max_px:
        if sw >= sh and sw - align >= align:
            sw -= align
        elif sh - align >= align:
            sh -= align
    tokens = max(1, (sw // align) * (sh // align))
    return tokens, [sw, sh]


def plan_unloaded(
    model_id: str,
    config: dict[str, Any],
    sizes: list,
    *,
    max_tokens: int | None = None,
    budgets: list | None = None,
) -> dict:
    """Plan image token costs for an UNLOADED vision model using static checkpoint geometry.

    Never loads weights or spawns a subprocess. Raises ``InvalidGenerationRequest``
    for text-only models and ``UnloadedPlanUnavailable`` when static patch geometry
    cannot be read from disk (so callers can truthfully return 409).
    """
    sizes = _check(sizes)
    budgets = _check_budgets(budgets, sizes)
    if max_tokens is not None:
        max_tokens = int(max_tokens)
        if max_tokens < 16 or max_tokens > 16384:
            raise InvalidGenerationRequest("max_tokens must be between 16 and 16384")

    cfg = config or {}
    provider_kind = str(cfg.get("provider") or "").strip().lower()
    if provider_kind == "gguf":
        if not cfg.get("mmproj_path"):
            raise InvalidGenerationRequest(
                f"{model_id} is served as text; image planning does not apply"
            )
    elif provider_kind in ("", "mlx"):
        mods = cfg.get("modalities")
        if cfg.get("vision") is False or (
            isinstance(mods, (list, tuple)) and mods and "vision" not in mods
        ):
            raise InvalidGenerationRequest(
                f"{model_id} is served as text; image planning does not apply"
            )
        if mods is not None or "vision" in cfg:
            from .providers.common.loader_routing import serves_vision_for_config

            if serves_vision_for_config("mlx", cfg) is False:
                raise InvalidGenerationRequest(
                    f"{model_id} is served as text; image planning does not apply"
                )

    engine, geom = _static_vision_geometry_from_config(model_id, cfg)
    align = geom.get("patch_align_px")
    if not align:
        raise UnloadedPlanUnavailable(
            f"{model_id} is not loaded and has no static vision patch geometry -- "
            "load it to plan image sizes; planning never loads a model"
        )

    rows = []
    for (w, h), budget in zip(sizes, budgets):
        tokens, target = _static_grid_price(w, h, geom, budget)
        row: dict[str, Any] = {"size": [w, h], "tokens": tokens, "target": target}
        if max_tokens is not None:
            rw, rh = solve_aligned_size_for_budget(
                w,
                h,
                max_tokens=max_tokens,
                patch_align_px=align,
                min_pixels=geom.get("min_pixels"),
                max_pixels=geom.get("max_pixels"),
                max_soft_tokens=geom.get("max_soft_tokens"),
                supported_soft_tokens=geom.get("supported_soft_tokens"),
            )
            row["recommended"] = [rw, rh]
            row["recommended_tokens"] = max(1, (rw // align) * (rh // align))
        rows.append(row)

    out: dict[str, Any] = {
        "engine": engine,
        "images": rows,
        "estimated": True,
        "source": "static vision geometry from checkpoint config (model unloaded)",
    }
    if max_tokens is not None:
        out["max_tokens"] = max_tokens
    return out


def plan(provider: Any, sizes: list, *, max_tokens: int | None = None,
         budgets: list | None = None) -> dict:
    """{engine, images: [{size, tokens, target, recommended?, recommended_tokens?}], source}."""
    sizes = _check(sizes)
    budgets = _check_budgets(budgets, sizes)
    if max_tokens is not None:
        max_tokens = int(max_tokens)
        if max_tokens < 16 or max_tokens > 16384:
            raise InvalidGenerationRequest("max_tokens must be between 16 and 16384")
    if getattr(provider, "provider_name", "") == "gguf":
        return _plan_gguf(provider, sizes, max_tokens=max_tokens)
    return _plan_mlx(provider, sizes, max_tokens=max_tokens, budgets=budgets)


def _extract_mlx_target(out: dict, patch: int | None) -> list[int] | None:
    grid = out.get("image_grid_thw")
    if grid is not None and patch:
        _, gh, gw = [int(x) for x in grid.tolist()[0]]
        return [gw * int(patch), gh * int(patch)]
    pos = out.get("image_position_ids")
    if pos is not None and patch:
        try:
            coords = pos.tolist()
            if coords and isinstance(coords[0], list):
                pts = coords[0]
                valid = [p for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2 and p[0] >= 0 and p[1] >= 0]
                if valid:
                    max_x = max(int(p[0]) for p in valid)
                    max_y = max(int(p[1]) for p in valid)
                    return [(max_x + 1) * int(patch), (max_y + 1) * int(patch)]
        except Exception:
            pass
    pixels = out.get("pixel_values")
    if pixels is not None and getattr(pixels, "ndim", 0) == 4:
        return [int(pixels.shape[-1]), int(pixels.shape[-2])]
    return None


def _plan_mlx(provider, sizes, *, max_tokens: int | None = None, budgets: list) -> dict:
    if not getattr(provider, "is_vlm", False):
        raise InvalidGenerationRequest(f"{provider.model_id} is served as text; it takes no images")
    import mlx.core as mx
    from .providers.common.mlx_stream import generation_stream

    from .providers.common.vlm_inputs import vlm_apply_chat_template, vlm_prepare_inputs
    from .streaming_utils import _executor_pool

    model, processor = provider.model, provider.processor
    config = model.config
    token_id = getattr(config, "image_token_id", None) or getattr(config, "image_token_index", None)
    messages = [{"role": "user", "content": "x"}]
    patch = getattr(getattr(processor, "image_processor", None), "patch_size", None)
    geom = _provider_vision_geometry(provider) if max_tokens is not None else {}
    # The model's own default, as a request gets it.
    default_budget = image_budget_processor_kwargs(
        processor, (getattr(provider, "config", None) or {}).get("image_max_tokens"))

    def work():
        # On a pinned MLX thread in the generation stream: prepare_inputs
        # builds MLX arrays, and MLX work belongs where the server runs it.
        with mx.stream(generation_stream):
            text_prompt = vlm_apply_chat_template(processor, config, messages, num_images=0,
                                                  enable_thinking=False)
            base = vlm_prepare_inputs(processor, prompts=text_prompt)["input_ids"].shape[-1]
            prompt = vlm_apply_chat_template(processor, config, messages, num_images=1,
                                             enable_thinking=False)
            cache: dict[Any, tuple[int, list[int] | None]] = {}

            def price_one(
                pw: int, ph: int, *, soft_tokens: int | None = None, budget: int | None = None
            ) -> tuple[int, list[int] | None]:
                key = (pw, ph, soft_tokens, budget) if budget else (pw, ph, soft_tokens)
                if key not in cache:
                    extra = (
                        {"max_soft_tokens": int(soft_tokens)}
                        if soft_tokens is not None
                        else default_budget
                    )
                    out = vlm_prepare_inputs(
                        processor,
                        images=apply_image_budgets([_synthetic(pw, ph)], [budget], processor),
                        prompts=prompt,
                        image_token_index=token_id,
                        **extra,
                    )
                    n = int(out["input_ids"].shape[-1])
                    cache[key] = (n - base, _extract_mlx_target(out, patch))
                return cache[key]

            rows = []
            for (w, h), budget in zip(sizes, budgets):
                tokens, target = price_one(w, h, budget=budget)
                row: dict[str, Any] = {"size": [w, h], "tokens": tokens, "target": target}
                if max_tokens is not None:
                    rec = _recommend_for_budget(
                        w, h, max_tokens=max_tokens, geom=geom, price_fn=price_one, cache=cache,
                    )
                    if rec is not None:
                        row["recommended"], row["recommended_tokens"] = rec
                rows.append(row)
            return rows

    executor = _executor_pool.acquire()
    try:
        rows = executor.submit(work).result()
    finally:
        _executor_pool.release(executor)
    out: dict[str, Any] = {
        "engine": "mlx",
        "images": rows,
        "source": "the loaded model's own processor (prepare_inputs), per size",
    }
    if max_tokens is not None:
        out["max_tokens"] = max_tokens
    return out


def _plan_gguf(provider, sizes, *, max_tokens: int | None = None) -> dict:
    if not (provider.config.get("mmproj_path") or getattr(provider, "is_vlm", False)):
        raise InvalidGenerationRequest(f"{provider.model_id} is served with no projector; it takes no images")
    base_url = getattr(provider, "_base_url", None)
    if not base_url:
        raise InvalidGenerationRequest(f"{provider.model_id} has no running llama-server")
    geom = _provider_vision_geometry(provider) if max_tokens is not None else {}

    def count(content) -> int:
        body = json.dumps({"messages": [{"role": "user", "content": content}]}).encode()
        req = urllib.request.Request(base_url + "/v1/chat/completions/input_tokens", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return int(json.loads(resp.read())["input_tokens"])

    base = count([{"type": "text", "text": "x"}])
    cache: dict[tuple[int, int], tuple[int, list[int] | None]] = {}

    def price_one(pw: int, ph: int) -> tuple[int, list[int] | None]:
        key = (pw, ph)
        if key not in cache:
            buf = io.BytesIO()
            _synthetic(pw, ph).save(buf, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            n = count([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "x"}])
            cache[key] = (n - base, None)
        return cache[key]

    rows = []
    for w, h in sizes:
        tokens, target = price_one(w, h)
        row: dict[str, Any] = {"size": [w, h], "tokens": tokens, "target": target}
        if max_tokens is not None:
            rec = _recommend_for_budget(
                w, h, max_tokens=max_tokens, geom=geom, price_fn=price_one, cache=cache,
            )
            if rec is not None:
                row["recommended"], row["recommended_tokens"] = rec
        rows.append(row)
    out: dict[str, Any] = {
        "engine": "llama.cpp",
        "images": rows,
        "source": "the running llama-server's own token count (no vision encode)",
    }
    if max_tokens is not None:
        out["max_tokens"] = max_tokens
    return out
