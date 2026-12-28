"""Runtime MLX & Apple Silicon capability probes for native ``B=1`` models.

Zero ``mlx_vlm`` or ``providers/`` imports: every model family and runtime helper
can query Metal features (native SDPA ``window_size``, native ``gated_delta_update``,
``MLX_SDPA_D512_MIN_KL``, NAX support, and build metadata) from one canonical home.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any, Optional

_SDPA_WINDOW_SUPPORT_CACHE: Optional[tuple[int, bool]] = None
_NATIVE_GDN_CAPS: Optional[tuple[bool, bool, bool]] = None
_DEVICE_IS_NAX_CACHE: Optional[tuple[str, bool]] = None
_APPLE_GPU_GENERATION: Optional[int] = None
_APPLE_GPU_IS_ULTRA: Optional[bool] = None
_BATCHED_GDN_SUPPORTED: Optional[bool] = None
_MLX_HAS_BM64_AFFINE_QMM_T: Optional[bool] = None


def env_enabled(name: str, default: bool = True) -> bool:
    """Parse a boolean toggle env var (returns ``default`` when unset)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "off", "false", "no", "disabled")


def mlx_sdpa_supports_window_size() -> bool:
    """True when the loaded MLX build accepts ``window_size`` on SDPA."""
    global _SDPA_WINDOW_SUPPORT_CACHE
    try:
        import mlx.core as mx
    except Exception:
        return False

    sdpa = getattr(getattr(mx, "fast", None), "scaled_dot_product_attention", None)
    if not callable(sdpa):
        return False
    cached = _SDPA_WINDOW_SUPPORT_CACHE
    if cached is not None and cached[0] == id(sdpa):
        return cached[1]

    supported = False
    try:
        params = inspect.signature(sdpa).parameters
    except (TypeError, ValueError):
        params = {}
    if "window_size" in params:
        supported = True
    else:
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if not params or has_varkw:
            # nanobind extensions report (*args, **kwargs) in inspect.signature;
            # confirm window_size on a 1-element CPU tensor once per process.
            try:
                probe = mx.zeros((1, 1, 1, 8), dtype=mx.float32)
                mx.eval(
                    sdpa(probe, probe, probe, scale=1.0, window_size=-1, stream=mx.cpu)
                )
                supported = True
            except (TypeError, ValueError):
                supported = False
    _SDPA_WINDOW_SUPPORT_CACHE = (id(sdpa), supported)
    return supported


def native_gdn_enabled() -> bool:
    """True unless ``HEYLOOK_NATIVE_GDN`` is explicitly turned off."""
    return env_enabled("HEYLOOK_NATIVE_GDN", default=True)


def reset_native_gdn_caps_cache() -> None:
    """Clear the cached ``mx.fast.gated_delta_update`` probe (for unit tests)."""
    global _NATIVE_GDN_CAPS, _BATCHED_GDN_SUPPORTED
    _NATIVE_GDN_CAPS = None
    _BATCHED_GDN_SUPPORTED = None


def native_gdn_caps() -> tuple[bool, bool, bool]:
    """Return ``(available, supports_mask, supports_intermediate_states)`` for ``mx.fast.gated_delta_update``."""
    global _NATIVE_GDN_CAPS
    if _NATIVE_GDN_CAPS is not None:
        return _NATIVE_GDN_CAPS
    try:
        import mlx.core as mx
    except Exception:
        _NATIVE_GDN_CAPS = (False, False, False)
        return _NATIVE_GDN_CAPS

    fn = getattr(getattr(mx, "fast", None), "gated_delta_update", None)
    if not callable(fn) or not mx.metal.is_available():
        _NATIVE_GDN_CAPS = (False, False, False)
        return _NATIVE_GDN_CAPS

    q = mx.zeros((1, 2, 1, 32), dtype=mx.float32)
    k = mx.zeros((1, 2, 1, 32), dtype=mx.float32)
    v = mx.zeros((1, 2, 1, 32), dtype=mx.float32)
    g = mx.ones((1, 2, 1), dtype=mx.float32)
    beta = mx.zeros((1, 2, 1), dtype=mx.float32)
    h0 = mx.zeros((1, 1, 32, 32), dtype=mx.float32)

    try:
        out, st = fn(q, k, v, g, beta, initial_state=h0)
        mx.eval(out, st)
    except Exception:
        _NATIVE_GDN_CAPS = (False, False, False)
        return _NATIVE_GDN_CAPS

    supports_mask = False
    try:
        m = mx.ones((1, 2), dtype=mx.bool_)
        out_m, st_m = fn(q, k, v, g, beta, initial_state=h0, mask=m)
        mx.eval(out_m, st_m)
        supports_mask = True
    except Exception:
        supports_mask = False

    supports_inter = False
    try:
        out_i, st_i = fn(
            q, k, v, g, beta, initial_state=h0, intermediate_states=True
        )
        mx.eval(out_i, st_i)
        supports_inter = tuple(st_i.shape) == (2, 1, 1, 32, 32)
    except Exception:
        supports_inter = False

    _NATIVE_GDN_CAPS = (True, supports_mask, supports_inter)
    return _NATIVE_GDN_CAPS


def mlx_has_native_gdn() -> bool:
    """True when ``mx.fast.gated_delta_update`` is usable on the active GPU."""
    return bool(native_gdn_enabled() and native_gdn_caps()[0])


def supports_batched_gated_delta_update() -> bool:
    """True when ``mx.fast.gated_delta_update`` executes ``B > 1, T = 1`` cleanly."""
    global _BATCHED_GDN_SUPPORTED
    if _BATCHED_GDN_SUPPORTED is not None:
        return _BATCHED_GDN_SUPPORTED
    if not native_gdn_enabled() or not native_gdn_caps()[0]:
        _BATCHED_GDN_SUPPORTED = False
        return False
    try:
        import mlx.core as mx

        fn = getattr(getattr(mx, "fast", None), "gated_delta_update", None)
        if not callable(fn) or not mx.metal.is_available():
            _BATCHED_GDN_SUPPORTED = False
            return False
        q = mx.zeros((2, 1, 2, 32), dtype=mx.float32)
        k = mx.zeros((2, 1, 2, 32), dtype=mx.float32)
        v = mx.zeros((2, 1, 2, 32), dtype=mx.float32)
        g = mx.ones((2, 1, 2), dtype=mx.float32)
        beta = mx.zeros((2, 1, 2), dtype=mx.float32)
        h0 = mx.zeros((2, 2, 32, 32), dtype=mx.float32)
        out, st = fn(q, k, v, g, beta, initial_state=h0)
        mx.eval(out, st)
        ok = (
            tuple(out.shape) == (2, 1, 2, 32)
            and tuple(st.shape) == (2, 2, 32, 32)
            and bool(mx.all(mx.isfinite(out)).item())
        )
    except Exception:
        ok = False
    _BATCHED_GDN_SUPPORTED = ok
    return ok


def mlx_d512_sdpa_min_kl() -> Optional[int]:
    """Return explicit ``MLX_SDPA_D512_MIN_KL`` env threshold if set, else ``None``."""
    raw = os.environ.get("MLX_SDPA_D512_MIN_KL")
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def device_is_nax() -> bool:
    """Best-effort check whether the Metal GPU supports Apple Neural Accelerators (M5+ / GPU10+)."""
    global _DEVICE_IS_NAX_CACHE
    try:
        import mlx.core as mx
    except Exception:
        return False
    if not mx.metal.is_available():
        return False
    try:
        info = mx.device_info()
    except Exception:
        return False
    arch = str(info.get("architecture") or "")
    dev_name = str(info.get("device_name") or "")
    cache_key = f"{arch}|{dev_name}"
    if _DEVICE_IS_NAX_CACHE is not None and _DEVICE_IS_NAX_CACHE[0] == cache_key:
        return _DEVICE_IS_NAX_CACHE[1]

    # Apple10+ / M5+ GPUs carry NAX matmul accelerators.
    is_nax = False
    low_arch = arch.lower()
    if low_arch.startswith("applegpu_g"):
        suffix = low_arch[len("applegpu_g") :]
        digits = ""
        for ch in suffix:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits and int(digits) >= 17:
            is_nax = True
    elif "m5" in dev_name.lower() or "m6" in dev_name.lower():
        is_nax = True

    _DEVICE_IS_NAX_CACHE = (cache_key, is_nax)
    return is_nax


def apple_gpu_generation() -> int:
    """Apple GPU family from MLX's architecture string: 13 (M1), 14 (M2), 15 (M3), 16 (M4), 17 (M5).

    Returns 0 when Metal or the architecture string is unavailable.
    """
    global _APPLE_GPU_GENERATION
    if _APPLE_GPU_GENERATION is not None:
        return _APPLE_GPU_GENERATION
    generation = 0
    try:
        import mlx.core as mx

        if mx.metal.is_available():
            arch = str(mx.device_info().get("architecture") or "").lower()
            if arch.startswith("applegpu_g"):
                digits = ""
                for ch in arch[len("applegpu_g") :]:
                    if not ch.isdigit():
                        break
                    digits += ch
                generation = int(digits) if digits else 0
    except Exception:
        generation = 0
    _APPLE_GPU_GENERATION = generation
    return generation


def apple_gpu_is_ultra() -> bool:
    """True on Ultra-class Apple Silicon GPUs (architecture suffix ``d``, e.g. ``applegpu_g14d``)."""
    global _APPLE_GPU_IS_ULTRA
    if _APPLE_GPU_IS_ULTRA is not None:
        return _APPLE_GPU_IS_ULTRA
    is_ultra = False
    try:
        import mlx.core as mx

        if mx.metal.is_available():
            arch = str(mx.device_info().get("architecture") or "").lower()
            is_ultra = arch.startswith("applegpu_g") and arch.endswith("d")
    except Exception:
        is_ultra = False
    _APPLE_GPU_IS_ULTRA = is_ultra
    return is_ultra


def qmv_mma_min_rows(bits: int, mode: str = "affine") -> int:
    """Minimum row count ``M = B * T`` where MLX Metal dispatches ``qmv_mma``.

    Mirrors ``mlx/backend/metal/quantized.cpp`` (``use_qmv_mma``):
    - non-NAX affine: ``3`` on non-Ultra GPU gen 13/14, ``4`` on Ultra (``d``),
      gen >= 15, or unknown GPU generation (0);
    - NAX affine 4-bit: ``4``;
    - NAX non-4-bit (e.g. 8-bit) or non-affine modes: ``6``.
    """
    norm_mode = str(mode or "affine").lower()
    if norm_mode == "affine" and not device_is_nax():
        gen = apple_gpu_generation()
        return 4 if (gen == 0 or gen >= 15 or apple_gpu_is_ultra()) else 3
    if norm_mode == "affine" and int(bits) == 4:
        return 4
    return 6


def mlx_has_bm64_affine_qmm_t() -> bool:
    """True when ``mlx.metallib`` contains the 64-row ``affine_qmm_t`` kernel (``mlx#5249``)."""
    global _MLX_HAS_BM64_AFFINE_QMM_T
    if _MLX_HAS_BM64_AFFINE_QMM_T is not None:
        return _MLX_HAS_BM64_AFFINE_QMM_T
    found = False
    try:
        import mlx.core as mx

        mx_file = getattr(mx, "__file__", None)
        if mx_file:
            metallib = Path(mx_file).resolve().parent / "lib" / "mlx.metallib"
            if metallib.is_file():
                found = b"_bm_64_bn_32" in metallib.read_bytes()
    except Exception:
        found = False
    _MLX_HAS_BM64_AFFINE_QMM_T = found
    return found


def mlx_build_info() -> dict[str, Any]:
    """Summarize MLX version and runtime Metal capabilities without failing on CPU hosts."""
    info: dict[str, Any] = {
        "version": None,
        "metal": False,
        "sdpa_window_size": False,
        "bm64_affine_qmm_t": False,
        "native_gdn": False,
        "native_gdn_mask": False,
        "native_gdn_intermediate": False,
        "d512_min_kl": mlx_d512_sdpa_min_kl(),
        "nax": False,
        "device_name": None,
        "architecture": None,
    }
    try:
        import mlx.core as mx
    except Exception:
        return info

    info["version"] = getattr(mx, "__version__", None)
    metal_ok = bool(mx.metal.is_available())
    info["metal"] = metal_ok
    info["sdpa_window_size"] = mlx_sdpa_supports_window_size()
    info["bm64_affine_qmm_t"] = mlx_has_bm64_affine_qmm_t()
    avail, has_mask, has_inter = native_gdn_caps()
    info["native_gdn"] = bool(avail and native_gdn_enabled())
    info["native_gdn_mask"] = bool(has_mask)
    info["native_gdn_intermediate"] = bool(has_inter)
    info["nax"] = device_is_nax()
    if metal_ok:
        try:
            dev = mx.device_info()
            info["device_name"] = dev.get("device_name")
            info["architecture"] = dev.get("architecture")
        except Exception:
            pass
    return info


__all__ = [
    "apple_gpu_generation",
    "apple_gpu_is_ultra",
    "device_is_nax",
    "env_enabled",
    "mlx_build_info",
    "mlx_d512_sdpa_min_kl",
    "mlx_has_bm64_affine_qmm_t",
    "mlx_has_native_gdn",
    "mlx_sdpa_supports_window_size",
    "native_gdn_caps",
    "native_gdn_enabled",
    "qmv_mma_min_rows",
    "reset_native_gdn_caps_cache",
    "supports_batched_gated_delta_update",
]
