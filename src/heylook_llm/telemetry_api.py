# src/heylook_llm/telemetry_api.py
"""Frontend telemetry ingestion: POST /v1/telemetry/events.

v3's js/telemetry.js batches client events (JS errors, fetch failures, stream
stalls, UX events) and POSTs them here; each is appended to the events stream
via the observability spine with source='frontend-v3', so backend + frontend
telemetry share one queryable surface (correlate by request_id).

Content-safety: clients must send metadata only -- never prompts/responses. The
endpoint bounds batch size and per-field string length as a backstop, but the
primary guarantee is the client's discipline (same as the backend content
invariant). Level-gated like everything else: at `off` nothing is recorded.
"""

import logging

from fastapi import APIRouter, Body, HTTPException

from heylook_llm import observability

logger = logging.getLogger(__name__)

telemetry_router = APIRouter(prefix="/v1/telemetry", tags=["Telemetry"])

_MAX_BATCH = 100
_MAX_FIELD_CHARS = 2000
_MAX_DEPTH = 4
_MAX_LIST_ITEMS = 32
_MAX_DICT_KEYS = 32
# client-event severity -> spine verbosity gate. Shared with diagnostic_logger
# via the spine so a new severity cannot be added to only one of them.
_RESERVED = {"type", "level"}


def _sanitize_value(v, *, depth: int = 0):
    """Recursively bound strings and container sizes/depth."""
    if isinstance(v, str):
        return v[:_MAX_FIELD_CHARS] if len(v) > _MAX_FIELD_CHARS else v
    if depth >= _MAX_DEPTH:
        if isinstance(v, (dict, list, tuple)):
            return str(v)[:_MAX_FIELD_CHARS]
        return v
    if isinstance(v, dict):
        out = {}
        for idx, (dk, dv) in enumerate(v.items()):
            if idx >= _MAX_DICT_KEYS:
                break
            out[str(dk)[:128]] = _sanitize_value(dv, depth=depth + 1)
        return out
    if isinstance(v, (list, tuple)):
        return [_sanitize_value(item, depth=depth + 1) for item in v[:_MAX_LIST_ITEMS]]
    return v


def _sanitize_fields(ev: dict) -> dict:
    """Drop reserved keys; bound accidental large string/container fields (backstop)."""
    out = {}
    for k, v in ev.items():
        if k in _RESERVED:
            continue
        if len(out) >= _MAX_DICT_KEYS:
            break
        out[str(k)[:128]] = _sanitize_value(v, depth=0)
    return out


@telemetry_router.post(
    "/events",
    summary="Ingest Client Telemetry",
    description="Append a batch of frontend client events to the observability events "
                "stream (source=frontend-v3). Body: {events: [{type, level?, ...}]}. "
                "Metadata only -- never prompts/responses. Best-effort; returns the count accepted.",
)
async def ingest_events(payload: dict = Body(...)):
    events = payload.get("events")
    if not isinstance(events, list):
        return {"accepted": 0, "error": "body must be {events: [...]}"}
    accepted = 0
    for ev in events[:_MAX_BATCH]:
        if not isinstance(ev, dict) or "type" not in ev:
            continue
        ev_type = ev["type"]
        if not isinstance(ev_type, str):
            raise HTTPException(
                status_code=422,
                detail="Telemetry event 'type' must be a string",
            )
        level = ev.get("level", "info")
        if not isinstance(level, str):
            raise HTTPException(
                status_code=422,
                detail="Telemetry event 'level' must be a string",
            )
        fields = _sanitize_fields(ev)
        fields["level"] = level[:128]  # severity carried as a field
        observability.record_event(
            ev_type[:128],
            tier="events",
            min_level=observability.SEVERITY_MIN_LEVEL.get(level, "standard"),
            source="frontend-v3",
            fields=fields,
        )
        accepted += 1
    return {"accepted": accepted}
