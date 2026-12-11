# src/heylook_llm/json_codec.py
"""The one JSON encoder for the store, the SSE wire and the JSONL logs.

Stdlib ``json`` only. orjson was dropped on 2026-12-11 (owner decision, after
unpatched parse-side key-cache poisoning and serialize-side code execution were
disclosed with no patched release; see CHANGELOG 2.0.390).

``dumps`` keeps the output shape orjson gave, so stored rows, SSE frames and log
lines did not change with the swap:

- compact separators (no spaces after ``,`` and ``:``);
- UTF-8 text as-is, no ``\\uXXXX`` escapes;
- non-finite floats (NaN, Infinity) written as ``null``. Stdlib would write the
  bare token ``NaN``, which is not JSON and breaks the browser's
  ``JSON.parse`` mid-stream.

Dict keys must be strings. Stdlib writes an int key as its string, so
``{1: ..., "1": ...}`` encodes a duplicate key (orjson raised instead). Nothing
here builds such a dict, and guarding it would walk every payload.

Decoding needs no wrapper: call ``json.loads`` directly (it takes str or bytes).
"""

from __future__ import annotations

import json
import math
from typing import Any

_SEPARATORS = (",", ":")


def _finite(obj: Any) -> Any:
    """Copy of ``obj`` with every non-finite float replaced by None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def dumps(obj: Any) -> str:
    """Encode ``obj`` as compact JSON text. Raises TypeError for a value JSON
    cannot represent (a set, an arbitrary object)."""
    try:
        return json.dumps(obj, separators=_SEPARATORS, ensure_ascii=False, allow_nan=False)
    except ValueError as exc:
        if "ircular" in str(exc):  # a cycle, not a NaN: walking it would recurse forever
            raise
        # allow_nan=False raised on a NaN/Infinity somewhere inside: the rare
        # path pays for one walk instead of every call paying for it.
        return json.dumps(_finite(obj), separators=_SEPARATORS, ensure_ascii=False,
                          allow_nan=False)


def dumpb(obj: Any) -> bytes:
    """``dumps`` encoded as UTF-8, for byte sinks (JSONL appends, Response bodies)."""
    return dumps(obj).encode("utf-8")
