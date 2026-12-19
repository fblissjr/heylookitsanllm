# src/heylook_llm/providers/common/cache_policy.py
"""Pure-Python prefix-cache and vision-cache policy constants and sizing math.

Zero ``mlx`` imports so unloaded model description (``mlx_describe.py``) and
capability probes can read canonical policy values without loading Metal.
"""

from __future__ import annotations

import math
import os
from typing import Any, Optional

# The spike's settings (2026-09-23, measured): near-end states one request
# snapshots (the prompt end plus aligned boundaries before it) so a follow-up
# that diverges at the previous reply hits a cached prefix.
APC_CHECKPOINT_INTERVAL_TOKENS = 64
APC_CHECKPOINT_CAPTURES = 3
# Snapshots kept across requests. Bounded by both entry count and byte budget
# (APC_MEMORY_SHARE) plus live Metal headroom.
APC_CHECKPOINT_ENTRIES = 64
# Coarse interior checkpoints so long user_only prompts or shared user-side
# preambles (without a system boundary) hit on the second request.
APC_INTERIOR_STRIDE_TOKENS = 1024
APC_INTERIOR_MAX_CAPTURES = 4
# Byte budget as a share of the Metal working set.
APC_MEMORY_SHARE = 0.25
# Operator override; when set, heylook leaves the budget to it.
APC_MEMORY_ENV = "APC_MEMORY_MAX_GB"
APC_MEMORY_SOURCE = (
    f"vlm_engine.APC_MEMORY_SHARE ({APC_MEMORY_SHARE:g}) of the Metal "
    f"working set; {APC_MEMORY_ENV} in the environment overrides it"
)
APC_MEMORY_RESERVE_ENV = "APC_MEMORY_RESERVE_GB"
APC_DEFAULT_BLOCK_SIZE = 16
APC_EXACT_MIN_TOKENS = 16

VISION_CACHE_MAX_ENV = "HEYLOOK_VISION_CACHE_MAX_GB"
_VISION_CACHE_WORKING_SET_SHARE = 0.05
_VISION_CACHE_MIN_BYTES = 256 * (1 << 20)  # 256 MiB
_VISION_CACHE_MAX_BYTES = 4 * (1 << 30)  # 4 GiB
_VISION_CACHE_FALLBACK_BYTES = 1 * (1 << 30)  # 1 GiB
VISION_CACHE_BUDGET_SOURCE = (
    "per-image VisionFeatureCache byte ceiling "
    f"(5% of Metal working set clamped 256 MiB..4 GiB; {VISION_CACHE_MAX_ENV} overrides)"
)


def apc_memory_budget_gb(working_set_bytes: Any) -> Optional[float]:
    """Byte budget for a model's prefix cache in GiB, or None if overridden/unknown."""
    if os.environ.get(APC_MEMORY_ENV) is not None:
        return None
    if not isinstance(working_set_bytes, int) or working_set_bytes <= 0:
        return None
    return working_set_bytes * APC_MEMORY_SHARE / 2**30


def vision_cache_env_override_bytes() -> Optional[int]:
    """Return the parsed ``HEYLOOK_VISION_CACHE_MAX_GB`` ceiling in bytes, or None."""
    raw = os.environ.get(VISION_CACHE_MAX_ENV)
    if raw is None:
        return None
    try:
        gb = float(raw)
        if math.isfinite(gb) and gb > 0:
            return int(gb * (1 << 30))
    except ValueError:
        pass
    return None


def compute_vision_cache_max_bytes(working_set_bytes: Optional[int] = None) -> int:
    """Derive a RAM-headroom-aware byte ceiling for ``VisionFeatureCache``."""
    override = vision_cache_env_override_bytes()
    if override is not None:
        return override
    if isinstance(working_set_bytes, int) and working_set_bytes > 0:
        return min(
            _VISION_CACHE_MAX_BYTES,
            max(_VISION_CACHE_MIN_BYTES, int(working_set_bytes * _VISION_CACHE_WORKING_SET_SHARE)),
        )
    return _VISION_CACHE_FALLBACK_BYTES
