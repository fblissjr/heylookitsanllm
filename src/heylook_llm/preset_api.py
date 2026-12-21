# src/heylook_llm/preset_api.py
"""User preset API endpoints.

CRUD for named system_prompt + sampler-params bundles, backed by the SQLite
store (db.py). These are UI-authored and expanded client-side into explicit
request fields. They are now the ONLY named-bundle system: the bundled TOML
sampler registry that used to sit beside them, server-side and request-scoped
via ``ChatRequest.preset``, was removed in v2.0.30.
Wire contract: docs/api_contract.md.
"""

import asyncio
import base64
from dataclasses import dataclass, field as dc_field
import hashlib
import io
import logging
import os
from pathlib import Path
from typing import Any, Literal
import uuid

from fastapi import APIRouter, File, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel, Field

from heylook_llm import db, preset_io, preset_snapshots, preset_sync
from heylook_llm.busy_response import model_busy_response
from heylook_llm.capabilities import derived_model_facts
from heylook_llm.conversation_api import serve_media_blob_response
from heylook_llm.db import get_db as _get_db
from heylook_llm.providers.abort import AbortEvent
from heylook_llm.providers.common.generation_gate import GenerationCancelled, ModelBusyError
from heylook_llm.providers.contract import thinking_controls
from heylook_llm.request_registry import resolve_request_id, track_request
from heylook_llm.samplers import (
    PRESET_CHANNELS,
    REQUEST_SAMPLER_FIELDS,
    SAMPLER_FIELD_SPECS,
    build_sampler_schema,
    thinking_runs,
)
from heylook_llm.schema.sampler_params import SamplerParams
from heylook_llm.thinking_controls import check_depth

logger = logging.getLogger(__name__)

preset_router = APIRouter(
    prefix="/v1/presets",
    tags=["Presets"],
)

PromptMode = Literal["replace", "prepend", "append"]
PresetKind = Literal["base", "addon", "media", "sampler", "bundle", "recipe"]
assert frozenset(PresetKind.__args__) == db.VALID_PRESET_KINDS
MAX_COMPOSITION_DEPTH = 4
MAX_EXPANDED_PRESETS = 64
_SNAPSHOT_THINKING_KEYS = frozenset({"enable_thinking", "reasoning_effort"})
_PRESET_SNAPSHOT_EPOCH: dict[str, int] = {}


def _bump_snapshot_epoch(preset_id: str) -> None:
    _PRESET_SNAPSHOT_EPOCH[preset_id] = _PRESET_SNAPSHOT_EPOCH.get(preset_id, 0) + 1


# `params` uses the INTERNAL sampler spellings, the same ones the conversation
# generate route's `overrides` takes -- `enable_thinking`, not `thinking`.
# That is deliberate and not a drift: `/v1/messages` is the odd one out
# because it is Anthropic-conformant, and the rename happens at that boundary
# the same way `stop_reason` does. The consequence for a client is real
# though, and it is stated on every one of these models rather than only on
# the read one: a preset's params forwarded VERBATIM to /v1/messages is a 422
# on `enable_thinking` (v2.0.50 -- before that it was silently dropped and the
# request answered with the cascade default). Use POST /v1/presets/resolve to
# obtain a directly sendable /v1/messages payload.
_PARAMS_DOC = (
    "Sampler knobs the preset pins, in the INTERNAL spellings (`enable_thinking`, "
    "not `thinking`). They go verbatim into the conversation generate route's "
    "`overrides`; for /v1/messages, either translate `enable_thinking` / "
    "`thinking_budget_tokens` into `thinking` or call POST /v1/presets/resolve. "
    "Absent keys stay unset."
)


class PresetCreate(BaseModel):
    name: str
    description: str | None = Field(
        default=None,
        description="Optional short user-facing description shown on preset cards and pickers.",
    )
    system_prompt: str | None = None
    system_media: list[dict] | None = Field(
        default=None,
        description="Optional list of system-prompt image blocks stored with the preset.",
    )
    params: SamplerParams = Field(default_factory=dict, description=_PARAMS_DOC)
    external_key: str | None = Field(
        default=None,
        description="Optional stable external identifier (unique when non-null) for rename-safe sync and lookup.",
    )
    seeded_sha256: str | None = Field(
        default=None,
        description="Optional SHA-256 of the upstream system_prompt when seeded; enables 3-way auto_update.",
    )
    prompt_mode: PromptMode = Field(
        default="replace",
        description="How this preset's system_prompt composes when chained: replace, prepend, or append.",
    )
    composition: list[str] | None = Field(
        default=None,
        description=(
            "Optional ordered list of preset references (id, external_key, or exact name) "
            "expanded recursively left-to-right by POST /v1/presets/resolve."
        ),
    )
    tags: list[str] | None = Field(
        default=None,
        description="Optional list of lowercase tags (e.g. output-contract markers or user grouping).",
    )


class PresetUpdate(BaseModel):
    name: str | None = None
    description: str | None = Field(
        default=None,
        description="Set or clear (`null` / empty string) the preset's description.",
    )
    system_prompt: str | None = None
    system_media: list[dict] | None = Field(
        default=None,
        description="Replace preset system media when provided (`[]` clears). Omitting preserves existing media.",
    )
    params: SamplerParams | None = Field(default=None, description=_PARAMS_DOC)
    external_key: str | None = Field(
        default=None,
        description="Set or clear the external_key (unique when non-null).",
    )
    seeded_sha256: str | None = Field(
        default=None,
        description="Set or clear the seeded_sha256 digest.",
    )
    prompt_mode: PromptMode | None = Field(
        default=None,
        description="How this preset's system_prompt composes when chained: replace, prepend, or append.",
    )
    composition: list[str] | None = Field(
        default=None,
        description="Set or clear (`[]` / `null`) the preset's reference composition list.",
    )
    tags: list[str] | None = Field(
        default=None,
        description="Set or clear (`[]` / `null`) the preset's tag list.",
    )


class Preset(BaseModel):
    """A stored preset. Mirrors db._preset_row_to_dict."""
    id: str
    name: str
    description: str | None = Field(
        default=None,
        description="Optional short user-facing description of when to use this preset.",
    )
    system_prompt: str | None = Field(
        default=None,
        description="Null or empty means the preset carries no prompt: applying it "
                    "leaves the document's prompt alone rather than blanking it.",
    )
    system_media: list[dict] = Field(
        default_factory=list,
        description="Optional system-prompt image blocks attached to this preset.",
    )
    params: dict = Field(default_factory=dict, description=_PARAMS_DOC)
    external_key: str | None = Field(
        default=None,
        description="Optional stable external identifier (unique when non-null).",
    )
    seeded_sha256: str | None = Field(
        default=None,
        description="SHA-256 of the upstream system_prompt when last seeded/synced.",
    )
    prompt_mode: PromptMode = Field(
        default="replace",
        description="How this preset's system_prompt composes when chained: replace, prepend, or append.",
    )
    composition: list[str] | None = Field(
        default=None,
        description="Optional ordered list of preset references expanded by /v1/presets/resolve.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Normalized lowercase tags attached to this preset.",
    )
    kind: PresetKind = Field(
        default="base",
        description="Server-derived preset display label: base, addon, media, sampler, bundle, or recipe.",
    )
    channels: list[str] = Field(
        default_factory=list,
        description="Server-derived orthogonal channels populated on this preset (composition, text, media, params, tags).",
    )
    namespace: str | None = Field(
        default=None,
        description="Server-derived app namespace from external_key prefix before ':' or '/', or null for personal presets.",
    )
    prompt_sha256: str | None = Field(
        default=None,
        description="Server-computed SHA-256 hex digest of normalized system_prompt, or null when empty.",
    )
    created_at: str = Field(description="ISO-8601 UTC timestamp")
    updated_at: str = Field(description="ISO-8601 UTC timestamp")


class PresetList(BaseModel):
    presets: list[Preset]
    total: int


class PresetDeleted(BaseModel):
    status: Literal["deleted"]
    id: str


class PresetSyncItem(BaseModel):
    external_key: str | None = Field(
        default=None,
        description="Optional stable external identifier for rename-safe matching.",
    )
    name: str = Field(min_length=1, description="Preset display name.")
    description: str | None = Field(
        default=None,
        description="Optional short user-facing description (preserved on update when omitted; empty/null clears).",
    )
    system_prompt: str | None = Field(
        default=None,
        description="System prompt text, or null for settings-only preset.",
    )
    params: SamplerParams | None = Field(
        default=None,
        description="Optional sampler parameters (validated via SamplerParams).",
    )
    system_media: list[dict] | None = Field(
        default=None,
        description="Optional system-prompt image blocks.",
    )
    prompt_mode: PromptMode | None = Field(
        default=None,
        description="Prompt composition mode (defaults to 'replace' on create; preserved on update when omitted).",
    )
    composition: list[str] | None = Field(
        default=None,
        description="Optional ordered preset reference list for recipes (preserved on update when omitted; [] clears).",
    )
    tags: list[str] | None = Field(
        default=None,
        description="Optional tag list (preserved on update when omitted; [] clears).",
    )


class PresetSyncRequest(BaseModel):
    presets: list[PresetSyncItem] = Field(
        default_factory=list,
        description="Incoming presets to plan or apply.",
    )
    mode: Literal["dry_run", "apply"] = Field(
        default="dry_run",
        description="dry_run plans actions without writing; apply mutates SQLite.",
    )
    overwrite: bool = Field(
        default=False,
        description="Overwrite changed existing presets unconditionally.",
    )
    auto_update: bool = Field(
        default=False,
        description="3-way safe auto-update: update changed existing presets only when "
                    "remote.seeded_sha256 is set and equals remote.prompt_sha256.",
    )
    sync_params: bool = Field(
        default=False,
        description="When updating an existing preset, also sync explicitly supplied params.",
    )
    reset_params: bool = Field(
        default=False,
        description="When updating an existing preset, replace remote params even when omitted/empty.",
    )


class PresetSyncParamDiff(BaseModel):
    key: str
    kind: Literal["added", "removed", "changed"]
    before: Any = Field(default=None)
    after: Any = Field(default=None)


class PresetSyncActionItem(BaseModel):
    external_key: str | None = Field(default=None)
    name: str
    preset_id: str | None = Field(default=None)
    action: Literal["create", "update", "skip_existing", "unchanged"]
    prompt_changed: bool
    prompt_sha256: str | None = Field(default=None)
    seeded_sha256: str | None = Field(default=None)
    remote_system_prompt: str | None = Field(default=None)
    param_diffs: list[PresetSyncParamDiff] = Field(default_factory=list)
    prompt_diff: list[str] = Field(default_factory=list)


class PresetSyncCounts(BaseModel):
    create: int = Field(default=0)
    update: int = Field(default=0)
    skip_existing: int = Field(default=0)
    unchanged: int = Field(default=0)
    total: int = Field(default=0)


class PresetSyncResponse(BaseModel):
    mode: Literal["dry_run", "apply"]
    actions: list[PresetSyncActionItem]
    counts: PresetSyncCounts


class PresetResolveRequest(BaseModel):
    presets: list[str] = Field(
        default_factory=list,
        description="Ordered list of preset references (id, external_key, or exact name) chained left-to-right.",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional target model ID to statically fit capabilities against (never loads an unloaded model). "
            "When omitted, returns the pure unfitted composition with messages_payload=null."
        ),
    )
    system: str | None = Field(
        default=None,
        description="Optional caller base system prompt entering the chain before presets are applied.",
    )
    system_override: str | None = Field(
        default=None,
        description="Optional final system prompt replacing the composed prompt text.",
    )
    params: SamplerParams = Field(
        default_factory=dict,
        description="Optional caller sampler overrides applied last (win over all presets).",
    )
    inline_media: bool = Field(
        default=True,
        description=(
            "When true (default), inline stored system_media blobs as base64 so messages_payload "
            "can POST directly to stateless /v1/messages. Set false to keep compact blob URL refs."
        ),
    )


class ResolvedPresetRef(BaseModel):
    id: str
    name: str
    external_key: str | None = Field(default=None)
    prompt_mode: PromptMode
    kind: PresetKind = Field(default="base")
    channels: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    namespace: str | None = Field(default=None)


class SystemSegment(BaseModel):
    preset_id: str | None = Field(default=None, description="Contributing preset ID, or null for caller/override text.")
    preset_name: str | None = Field(default=None, description="Contributing preset name, or null for caller/override text.")
    mode: Literal["caller", "replace", "prepend", "append", "override"]
    text: str


class ShadowedItem(BaseModel):
    preset_id: str = Field(description="Preset ID whose value was superseded or overwritten.")
    preset_name: str | None = Field(default=None)
    channel: Literal["text", "params"]
    key: str | None = Field(default=None, description="Overwritten parameter key (for channel='params').")
    by_preset_id: str | None = Field(default=None, description="Winning preset ID, or null when overwritten by caller.")
    by_preset_name: str | None = Field(default=None)


class DroppedResolutionItem(BaseModel):
    key: str
    reason: str


class PresetSchemaResponse(BaseModel):
    channels: list[dict[str, str]]
    prompt_modes: list[str]
    kinds: list[str]
    sampler_fields: dict[str, dict[str, Any]]


class PresetResolveResponse(BaseModel):
    model: str | None = Field(default=None)
    messages_payload: dict[str, Any] | None = Field(
        default=None,
        description="Directly sendable /v1/messages payload fragment (null when resolved without a model).",
    )
    resolved_system_prompt: str | None = Field(
        default=None,
        description="Final composed system prompt text after applying all presets and overrides.",
    )
    system_segments: list[SystemSegment] = Field(
        default_factory=list,
        description="Contributing system prompt segments in final rendered order (joined with '\\n\\n' == resolved_system_prompt).",
    )
    resolved_system_media: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Final composed system_media image blocks (empty if dropped for model capability).",
    )
    system_media_placement: Literal["native", "first_user", "dropped"] | None = Field(
        default=None,
        description=(
            "Where resolved_system_media is placed for this model: 'native' (inside "
            "messages_payload['system'] when model has system_media), 'first_user' "
            "(vision model without native system_media — messages_payload['system'] "
            "stays plain text and callers/conversation generate hoist resolved_system_media "
            "to the start of the first user turn), 'dropped' (model lacks vision), or null "
            "when no system media is present or no model was specified."
        ),
    )
    resolved_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Sampler parameters in internal SamplerParams spellings (model-filtered when model is set).",
    )
    resolved_tags: list[str] = Field(
        default_factory=list,
        description="Ordered union of normalized tags across all expanded presets.",
    )
    param_sources: dict[str, str] = Field(
        default_factory=dict,
        description="Provenance map: sampler key -> winning preset ID (or 'caller' for caller overrides).",
    )
    shadowed: list[ShadowedItem] = Field(
        default_factory=list,
        description="Trace of preset text segments displaced by a later replace/override or param keys overwritten by a later layer.",
    )
    resolved_presets: list[ResolvedPresetRef]
    dropped: list[DroppedResolutionItem]


class PresetSnapshotRequest(BaseModel):
    model_id: str = Field(description="ID of the currently loaded MLX model to warm or load for.")


class PresetSnapshotInfo(BaseModel):
    preset_id: str
    model_id: str
    filename: str
    tokens: int
    layers: int
    file_bytes: int
    prompt_sha256: str | None = Field(default=None)
    backend: str = Field(default="cow_prefix")
    cartridge: bool = Field(default=False)
    source_tokens: int | None = Field(default=None)
    compression_ratio: float | None = Field(default=None)


class PresetSnapshotList(BaseModel):
    snapshots: list[PresetSnapshotInfo]


class PresetSnapshotLoadResponse(BaseModel):
    status: Literal["loaded"]
    preset_id: str
    model_id: str
    filename: str
    tokens: int
    backend: str
    stored: bool


class PresetSnapshotDeleted(BaseModel):
    status: Literal["deleted"]
    preset_id: str
    removed: int


_Responses = dict[int | str, dict[str, Any]]
_ERR_400: _Responses = {400: {"description": "Blank name, invalid metadata, `params` not an object, or no fields to update"}}
_ERR_404: _Responses = {404: {"description": "Preset or model not found"}}
_ERR_409: _Responses = {409: {"description": "Preset name or external_key already exists"}}


async def _expand_preset_refs(
    conn: db.Store,
    refs: list[str],
) -> list[dict[str, Any]]:
    """Expand an ordered list of preset references left-to-right, recursively
    expanding recipe ``composition`` stacks.

    Fails loud (404) on any missing reference and 400 on cycles, excessive depth,
    or expanded fanout beyond ``MAX_EXPANDED_PRESETS``.
    """
    cache: dict[str, dict[str, Any]] = {}

    async def _fetch(ref: str, *, parent_name: str | None = None) -> dict[str, Any]:
        if ref in cache:
            return cache[ref]
        preset = await db.get_preset_by_ref(conn, ref)
        if preset is None:
            if parent_name:
                raise HTTPException(
                    status_code=404,
                    detail=f"Preset not found: {ref} (referenced in composition of '{parent_name}')",
                )
            raise HTTPException(status_code=404, detail=f"Preset not found: {ref}")
        cache[ref] = preset
        cache[str(preset["id"])] = preset
        if preset.get("external_key"):
            cache[str(preset["external_key"])] = preset
        return preset

    expanded: list[dict[str, Any]] = []

    def _append_expanded(preset: dict[str, Any]) -> None:
        if len(expanded) >= MAX_EXPANDED_PRESETS:
            raise HTTPException(
                status_code=400,
                detail=f"Preset composition exceeds maximum expanded preset count ({MAX_EXPANDED_PRESETS})",
            )
        expanded.append(preset)

    async def _walk(
        cur_refs: list[str],
        *,
        depth: int,
        visiting_ids: set[str],
        visiting_labels: list[str],
        parent_name: str | None = None,
    ) -> None:
        if depth > MAX_COMPOSITION_DEPTH:
            raise HTTPException(
                status_code=400,
                detail=f"Preset composition exceeds maximum nesting depth ({MAX_COMPOSITION_DEPTH})",
            )
        for ref in cur_refs:
            preset = await _fetch(ref, parent_name=parent_name)
            pid = str(preset["id"])
            label = str(preset.get("external_key") or preset["name"])
            if pid in visiting_ids:
                cycle_path = " -> ".join([*visiting_labels, label])
                raise HTTPException(
                    status_code=400,
                    detail=f"Preset composition cycle detected: {cycle_path}",
                )
            comp = preset.get("composition") or []
            if comp:
                visiting_ids.add(pid)
                visiting_labels.append(label)
                try:
                    await _walk(
                        comp,
                        depth=depth + 1,
                        visiting_ids=visiting_ids,
                        visiting_labels=visiting_labels,
                        parent_name=str(preset["name"]),
                    )
                finally:
                    visiting_ids.remove(pid)
                    visiting_labels.pop()
                # If the recipe itself also carries prompt/media/params overrides,
                # apply it right after its expanded children.
                has_own = bool(
                    db.normalize_preset_prompt(preset.get("system_prompt")) is not None
                    or preset.get("system_media")
                    or any(v is not None for v in (preset.get("params") or {}).values())
                    or preset.get("tags")
                )
                if has_own:
                    _append_expanded(preset)
            else:
                _append_expanded(preset)

    await _walk(refs, depth=0, visiting_ids=set(), visiting_labels=[])
    return expanded


@dataclass
class ComposedPresets:
    """Pure, model-agnostic composition output across all orthogonal channels."""
    system_prompt: str | None
    system_segments: list[SystemSegment]
    media_entries: list[tuple[str, dict[str, Any]]]
    params: dict[str, Any]
    tags: list[str]
    param_sources: dict[str, str]
    shadowed: list[ShadowedItem]


@dataclass
class FittedPresets:
    """Model-fitted composition ready for wire formatting."""
    system_prompt: str | None
    system_segments: list[SystemSegment]
    system_media_placement: Literal["native", "first_user", "dropped"] | None
    resolved_params: dict[str, Any]
    wire_thinking_type: str | None
    wire_budget: int | None
    wire_depth: str | None
    tags: list[str]
    param_sources: dict[str, str]
    shadowed: list[ShadowedItem]
    dropped: list[DroppedResolutionItem] = dc_field(default_factory=list)
    wire_prefix: str | None = None


def compose_preset_layers(
    presets: list[dict[str, Any]],
    *,
    base_system: str | None = None,
    system_override: str | None = None,
    caller_params: dict[str, Any] | None = None,
) -> ComposedPresets:
    """Stage 1 (pure, zero model, zero I/O): compose orthogonal preset channels left-to-right."""
    segments: list[SystemSegment] = []
    shadowed: list[ShadowedItem] = []

    if base_system is not None and base_system.strip():
        segments.append(SystemSegment(preset_id=None, preset_name=None, mode="caller", text=base_system))

    # 1. Text channel: ordered fold by prompt_mode, keeping segments in final rendered order.
    for preset in presets:
        p_text = preset.get("system_prompt")
        if p_text is None or not str(p_text).strip():
            continue
        pid = str(preset["id"])
        pname = str(preset.get("name") or pid)
        mode: Literal["replace", "prepend", "append"] = preset.get("prompt_mode") or "replace"
        if mode == "replace":
            for prev in segments:
                if prev.preset_id is not None and prev.preset_id != pid:
                    shadowed.append(
                        ShadowedItem(
                            preset_id=prev.preset_id,
                            preset_name=prev.preset_name,
                            channel="text",
                            by_preset_id=pid,
                            by_preset_name=pname,
                        )
                    )
            segments = [SystemSegment(preset_id=pid, preset_name=pname, mode="replace", text=p_text)]
        elif mode == "prepend":
            segments.insert(0, SystemSegment(preset_id=pid, preset_name=pname, mode="prepend", text=p_text))
        else:
            segments.append(SystemSegment(preset_id=pid, preset_name=pname, mode="append", text=p_text))

    if system_override is not None:
        for prev in segments:
            if prev.preset_id is not None:
                shadowed.append(
                    ShadowedItem(
                        preset_id=prev.preset_id,
                        preset_name=prev.preset_name,
                        channel="text",
                        by_preset_id=None,
                        by_preset_name="caller",
                    )
                )
        segments = (
            [SystemSegment(preset_id=None, preset_name=None, mode="override", text=system_override)]
            if system_override.strip()
            else []
        )

    composed_prompt: str | None = "\n\n".join(s.text for s in segments) if segments else None

    # 2. Media channel: ordered union, deduplicated by content/blob identity.
    raw_media_entries: list[tuple[str, dict[str, Any]]] = []
    seen_media_keys: set[str] = set()
    for preset in presets:
        pid = str(preset["id"])
        for block in preset.get("system_media") or []:
            if not isinstance(block, dict) or block.get("type") != "image":
                continue
            src = block.get("source") or {}
            dedup_key = (
                f"blob:{src['media_id']}"
                if src.get("media_id")
                else f"url:{src.get('url', '')}"
                if src.get("type") == "url"
                else f"b64:{hashlib.sha256(str(src.get('data', '')).encode('utf-8')).hexdigest()}"
            )
            if dedup_key in seen_media_keys:
                continue
            seen_media_keys.add(dedup_key)
            raw_media_entries.append((pid, block))

    # 3. Params channel: sparse per-key merge, last wins, recording provenance and overrides.
    merged: dict[str, Any] = {}
    param_sources: dict[str, str] = {}
    source_names: dict[str, str | None] = {}
    for preset in presets:
        pid = str(preset["id"])
        pname = str(preset.get("name") or pid)
        for k, v in (preset.get("params") or {}).items():
            if v is None:
                continue
            if k in param_sources and param_sources[k] != pid:
                shadowed.append(
                    ShadowedItem(
                        preset_id=param_sources[k],
                        preset_name=source_names.get(k),
                        channel="params",
                        key=k,
                        by_preset_id=pid,
                        by_preset_name=pname,
                    )
                )
            merged[k] = v
            param_sources[k] = pid
            source_names[k] = pname
    for k, v in (caller_params or {}).items():
        if v is None:
            continue
        if k in param_sources and param_sources[k] != "caller":
            shadowed.append(
                ShadowedItem(
                    preset_id=param_sources[k],
                    preset_name=source_names.get(k),
                    channel="params",
                    key=k,
                    by_preset_id=None,
                    by_preset_name="caller",
                )
            )
        merged[k] = v
        param_sources[k] = "caller"
        source_names[k] = "caller"

    # 4. Tags channel: ordered union of normalized lowercase tags.
    resolved_tags: list[str] = []
    seen_tags: set[str] = set()
    for preset in presets:
        for tag in preset.get("tags") or []:
            t = str(tag).strip().lower()
            if t and t not in seen_tags:
                seen_tags.add(t)
                resolved_tags.append(t)

    return ComposedPresets(
        system_prompt=composed_prompt,
        system_segments=segments,
        media_entries=raw_media_entries,
        params=merged,
        tags=resolved_tags,
        param_sources=param_sources,
        shadowed=shadowed,
    )


def fit_composed_to_model(
    composed: ComposedPresets,
    *,
    model_id: str,
    provider: str,
    caps: set[str],
    thinking_default: bool,
    controls: dict | None,
    default_depth: str | None = None,
) -> FittedPresets:
    """Stage 2 (pure): gate composed channels against static model capabilities using SAMPLER_FIELD_SPECS."""
    dropped: list[DroppedResolutionItem] = []

    # Media placement
    system_media_placement: Literal["native", "first_user", "dropped"] | None = None
    if composed.media_entries:
        if "system_media" in caps:
            system_media_placement = "native"
        elif "vision" in caps:
            system_media_placement = "first_user"
        else:
            system_media_placement = "dropped"
            dropped.append(
                DroppedResolutionItem(
                    key="system_media",
                    reason=f"model '{model_id}' lacks vision capability",
                )
            )

    merged = dict(composed.params)
    resolved_params: dict[str, Any] = {}
    filtered_sources: dict[str, str] = {}

    # Thinking switch (drives dependency checks for thinking_budget_tokens & reasoning_effort).
    wire_thinking_type: str | None = None
    req_enable = merged.pop("enable_thinking", None)
    if req_enable is not None:
        cap_needed = SAMPLER_FIELD_SPECS["enable_thinking"]["capability"]
        if cap_needed and cap_needed not in caps:
            dropped.append(
                DroppedResolutionItem(
                    key="enable_thinking",
                    reason=f"model '{model_id}' lacks {cap_needed} capability",
                )
            )
            effective_enable = False
        else:
            effective_enable = bool(req_enable)
            wire_thinking_type = "enabled" if effective_enable else "disabled"
            resolved_params["enable_thinking"] = effective_enable
            if "enable_thinking" in composed.param_sources:
                filtered_sources["enable_thinking"] = composed.param_sources["enable_thinking"]
    else:
        effective_enable = bool(thinking_default)

    # Remaining known sampler keys driven directly by ChatRequest sampler metadata
    # (providers, capability, depends_on) with bespoke check_depth & wire capture.
    wire_budget: int | None = None
    wire_depth: str | None = None
    wire_prefix: str | None = None
    for key in REQUEST_SAMPLER_FIELDS:
        if key == "enable_thinking" or key not in merged:
            continue
        val = merged.pop(key)
        spec = SAMPLER_FIELD_SPECS[key]
        allowed_providers = spec.get("providers")
        if allowed_providers and provider not in allowed_providers:
            prov_label = "/".join(p.upper() for p in allowed_providers)
            dropped.append(
                DroppedResolutionItem(
                    key=key,
                    reason=f"'{key}' is {prov_label}-only (model '{model_id}' uses provider '{provider}')",
                )
            )
            continue
        cap_needed = spec.get("capability")
        if cap_needed and cap_needed not in caps:
            dropped.append(
                DroppedResolutionItem(
                    key=key,
                    reason=f"model '{model_id}' lacks {cap_needed} capability",
                )
            )
            continue
        depends_on = spec.get("depends_on")
        if depends_on:
            dep_state = {"enable_thinking": effective_enable, **resolved_params}
            dep_failed: str | None = None
            for dep_k, dep_v in depends_on.items():
                if dep_state.get(dep_k) != dep_v:
                    dep_failed = (
                        "thinking is disabled"
                        if dep_k == "enable_thinking" and dep_v is True
                        else f"requires {dep_k}={dep_v}"
                    )
                    break
            if dep_failed is not None:
                dropped.append(DroppedResolutionItem(key=key, reason=dep_failed))
                continue
        if key == "reasoning_effort":
            why = check_depth(val, controls, enable_thinking=effective_enable)
            if why:
                dropped.append(DroppedResolutionItem(key=key, reason=why))
                continue
            val = str(val)
            wire_depth = val
        elif key == "thinking_budget_tokens":
            val = int(val)
            wire_budget = val
        elif key == "thinking_prefix":
            wire_prefix = str(val)
        resolved_params[key] = val
        if key in composed.param_sources:
            filtered_sources[key] = composed.param_sources[key]

    # An opener goes out only when the resolved request thinks: the question
    # Chat's generate route asks too (samplers.thinking_runs). The switch is
    # settled above (depends_on); what is left is an off depth, the preset's
    # own or the model's default, which the opener would otherwise reopen.
    if wire_prefix is not None and not thinking_runs(
            resolved_params.get("enable_thinking"), wire_depth, thinking=controls,
            default_on=thinking_default, default_depth=default_depth):
        wire_prefix = None
        resolved_params.pop("thinking_prefix", None)
        filtered_sources.pop("thinking_prefix", None)
        dropped.append(DroppedResolutionItem(
            key="thinking_prefix",
            reason=(f"reasoning_effort={wire_depth!r} turns thinking off"
                    if wire_depth is not None
                    else f"thinking is off at the default depth of model '{model_id}'"),
        ))

    # Loudly report any legacy/unknown key that survived in an older DB row.
    for unknown_key in sorted(merged.keys()):
        dropped.append(
            DroppedResolutionItem(
                key=unknown_key,
                reason=f"unknown sampler key '{unknown_key}'",
            )
        )

    return FittedPresets(
        system_prompt=composed.system_prompt,
        system_segments=composed.system_segments,
        system_media_placement=system_media_placement,
        resolved_params=resolved_params,
        wire_thinking_type=wire_thinking_type,
        wire_budget=wire_budget,
        wire_depth=wire_depth,
        wire_prefix=wire_prefix,
        tags=composed.tags,
        param_sources=filtered_sources,
        shadowed=composed.shadowed,
        dropped=dropped,
    )


def to_messages_payload(
    fitted: FittedPresets,
    *,
    model_id: str,
    resolved_media_blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Stage 3 (pure): format a fitted preset resolution into /v1/messages wire fields."""
    payload: dict[str, Any] = {"model": model_id}
    if resolved_media_blocks and fitted.system_media_placement == "native":
        sys_blocks: list[dict[str, Any]] = []
        if fitted.system_prompt is not None:
            sys_blocks.append({"type": "text", "text": fitted.system_prompt})
        sys_blocks.extend(resolved_media_blocks)
        payload["system"] = sys_blocks
    elif fitted.system_prompt is not None:
        payload["system"] = fitted.system_prompt

    if (fitted.wire_thinking_type is not None or fitted.wire_budget is not None
            or fitted.wire_prefix is not None):
        thinking_obj: dict[str, Any] = {}
        if fitted.wire_thinking_type is not None:
            thinking_obj["type"] = fitted.wire_thinking_type
        if fitted.wire_budget is not None:
            thinking_obj["budget_tokens"] = fitted.wire_budget
        if fitted.wire_prefix is not None:
            thinking_obj["prefix"] = fitted.wire_prefix
        payload["thinking"] = thinking_obj

    if fitted.wire_depth is not None:
        payload["reasoning_effort"] = fitted.wire_depth

    for key, val in fitted.resolved_params.items():
        if key in ("enable_thinking", "thinking_budget_tokens", "thinking_prefix", "reasoning_effort"):
            continue
        payload[key] = val

    return payload


async def _hydrate_media_entries(
    conn: db.Store,
    media_entries: list[tuple[str, dict[str, Any]]],
    *,
    inline_media: bool,
) -> list[dict[str, Any]]:
    """Fetch stored system_media blobs as base64 (inline_media=True) or compact URL refs."""
    if not media_entries:
        return []
    blobs_by_preset: dict[str, dict[str, tuple[str, bytes]]] = {}
    needed_by_preset: dict[str, list[str]] = {}
    for pid, block in media_entries:
        src = block.get("source") or {}
        if src.get("type") == "url" and src.get("media_id"):
            needed_by_preset.setdefault(pid, []).append(str(src["media_id"]))
    for pid, media_ids in needed_by_preset.items():
        blobs_by_preset[pid] = await db.get_system_media_blobs(
            conn, "preset", pid, list(dict.fromkeys(media_ids))
        )
    resolved_media_blocks: list[dict[str, Any]] = []
    for pid, block in media_entries:
        src = block.get("source") or {}
        if src.get("type") == "url" and src.get("media_id"):
            entry = blobs_by_preset.get(pid, {}).get(str(src["media_id"]))
            if entry is None:
                raise HTTPException(
                    status_code=500,
                    detail=f"Preset system_media blob '{src['media_id']}' is missing",
                )
            media_type, raw_bytes = entry
            if inline_media:
                resolved_media_blocks.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": base64.b64encode(raw_bytes).decode("ascii"),
                    },
                })
            else:
                resolved_media_blocks.append({
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": src["url"],
                        "media_type": media_type,
                        "media_id": str(src["media_id"]),
                    },
                })
        elif src.get("type") == "url" and src.get("url"):
            clean_src: dict[str, Any] = {"type": "url", "url": src["url"]}
            if src.get("media_type"):
                clean_src["media_type"] = src["media_type"]
            resolved_media_blocks.append({"type": "image", "source": clean_src})
        elif src.get("type") == "base64" and src.get("data"):
            resolved_media_blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": src.get("media_type") or "image/png",
                    "data": src["data"],
                },
            })
    return resolved_media_blocks


async def _resolve_presets_for_model(
    *,
    conn: db.Store,
    request: Request,
    presets: list[dict[str, Any]],
    model_id: str | None,
    base_system: str | None,
    system_override: str | None,
    caller_params: dict[str, Any],
    inline_media: bool = True,
) -> PresetResolveResponse:
    composed = compose_preset_layers(
        presets,
        base_system=base_system,
        system_override=system_override,
        caller_params=caller_params,
    )
    resolved_refs = [
        ResolvedPresetRef(
            id=str(p["id"]),
            name=str(p["name"]),
            external_key=p.get("external_key"),
            prompt_mode=p.get("prompt_mode") or "replace",
            kind=p.get("kind") or db.derive_preset_kind(p),
            channels=p.get("channels") or db.derive_preset_channels(p),
            tags=list(p.get("tags") or []),
            namespace=p.get("namespace"),
        )
        for p in presets
    ]

    if model_id is None:
        resolved_media_blocks = await _hydrate_media_entries(
            conn, composed.media_entries, inline_media=inline_media
        )
        return PresetResolveResponse(
            model=None,
            messages_payload=None,
            resolved_system_prompt=composed.system_prompt,
            system_segments=composed.system_segments,
            resolved_system_media=resolved_media_blocks,
            system_media_placement=None,
            resolved_params=composed.params,
            resolved_tags=composed.tags,
            param_sources=composed.param_sources,
            shadowed=composed.shadowed,
            resolved_presets=resolved_refs,
            dropped=[],
        )

    router = getattr(request.app.state, "router_instance", None)
    if router is None:
        raise HTTPException(status_code=503, detail="Model router not initialized")
    model_cfg = next(
        (m for m in router.app_config.models if m.id == model_id),
        None,
    )
    if model_cfg is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    # Static derivation only -- never calls router.get_provider() / never loads weights.
    def _static_facts():
        return derived_model_facts(model_cfg, router=router), thinking_controls(model_cfg)

    facts, controls = await asyncio.to_thread(_static_facts)
    fitted = fit_composed_to_model(
        composed,
        model_id=model_id,
        provider=str(model_cfg.provider),
        caps=set(facts.capabilities),
        thinking_default=bool(facts.thinking_default),
        controls=controls,
        default_depth=facts.sampler_defaults.get("reasoning_effort"),
    )
    resolved_media_blocks = (
        await _hydrate_media_entries(conn, composed.media_entries, inline_media=inline_media)
        if fitted.system_media_placement in ("native", "first_user")
        else []
    )
    payload = to_messages_payload(
        fitted, model_id=model_id, resolved_media_blocks=resolved_media_blocks
    )
    return PresetResolveResponse(
        model=model_id,
        messages_payload=payload,
        resolved_system_prompt=fitted.system_prompt,
        system_segments=fitted.system_segments,
        resolved_system_media=resolved_media_blocks,
        system_media_placement=fitted.system_media_placement,
        resolved_params=fitted.resolved_params,
        resolved_tags=fitted.tags,
        param_sources=fitted.param_sources,
        shadowed=fitted.shadowed,
        resolved_presets=resolved_refs,
        dropped=fitted.dropped,
    )


@preset_router.get(
    "/schema",
    summary="Inspect Preset Channels and Sampler Schema",
    description=(
        "Return the canonical orthogonal preset channels, valid prompt modes, derived "
        "display kinds, and data-driven sampler field specifications derived from ChatRequest."
    ),
    response_model=PresetSchemaResponse,
)
async def get_preset_schema():
    return PresetSchemaResponse(
        channels=[dict(c) for c in PRESET_CHANNELS],
        prompt_modes=sorted(db.VALID_PROMPT_MODES),
        kinds=list(PresetKind.__args__),
        sampler_fields=build_sampler_schema(),
    )


@preset_router.get(
    "/snapshots",
    summary="List Preset Prefix Snapshots",
    description="List managed disk prefix snapshots cached for presets (reads safetensors headers only).",
    response_model=PresetSnapshotList,
)
async def list_preset_snapshots():
    items = await asyncio.to_thread(preset_snapshots.list_preset_snapshots)
    return {"snapshots": items}


async def _run_preset_sync(
    conn: db.Store,
    entries: list[preset_sync.SyncPresetEntry],
    *,
    mode: Literal["dry_run", "apply"],
    overwrite: bool,
    auto_update: bool,
    sync_params: bool,
    reset_params: bool,
) -> PresetSyncResponse:
    remote_presets = await db.list_presets(conn)
    remote_by_id = {str(p["id"]): p for p in remote_presets}
    try:
        planned = preset_sync.plan_preset_sync(
            entries,
            remote_presets,
            overwrite=overwrite,
            auto_update=auto_update,
            sync_params=sync_params,
            reset_params=reset_params,
        )
    except preset_sync.SyncConflictError as e:
        raise HTTPException(status_code=409, detail=str(e))

    out_actions: list[PresetSyncActionItem] = []
    counts = {"create": 0, "update": 0, "skip_existing": 0, "unchanged": 0}

    batch_ops: list[dict[str, Any]] = []
    batch_indices: list[int] = []
    snapshots_to_delete: list[str] = []

    for idx, act in enumerate(planned):
        counts[act.action] += 1
        remote = remote_by_id.get(act.remote_id) if act.remote_id else None
        preset_id = act.remote_id
        out_name = act.effective_name or act.entry.target_name
        out_ext_key = (
            act.stamp_external_key
            or (remote.get("external_key") if remote else None)
            or act.entry.external_key
        )
        out_sha = act.new_prompt_sha256 if act.action in ("create", "update") else act.remote_prompt_sha256
        out_seeded = act.remote_seeded_sha256

        if mode == "apply":
            if act.action == "create":
                batch_ops.append({
                    "op": "create",
                    "kwargs": {
                        "name": out_name,
                        "description": act.new_description,
                        "system_prompt": act.new_system_prompt,
                        "system_media": list(act.entry.system_media) if act.entry.system_media is not None else None,
                        "params": act.new_params,
                        "external_key": act.stamp_external_key,
                        "seeded_sha256": act.new_prompt_sha256,
                        "prompt_mode": act.new_prompt_mode,
                        "composition": list(act.new_composition) if act.new_composition else None,
                        "tags": list(act.new_tags) if act.new_tags else None,
                    },
                })
                batch_indices.append(idx)
            elif act.action == "update" and act.remote_id:
                update_kwargs: dict[str, Any] = {
                    "seeded_sha256": act.new_prompt_sha256,
                }
                if act.prompt_changed:
                    update_kwargs["system_prompt"] = act.new_system_prompt
                if act.stamp_external_key is not None:
                    update_kwargs["external_key"] = act.stamp_external_key
                if act.update_params:
                    update_kwargs["params"] = act.new_params
                if act.update_prompt_mode:
                    update_kwargs["prompt_mode"] = act.new_prompt_mode
                if act.update_composition:
                    update_kwargs["composition"] = list(act.new_composition) if act.new_composition else None
                if act.update_tags:
                    update_kwargs["tags"] = list(act.new_tags) if act.new_tags else []
                if act.update_description:
                    update_kwargs["description"] = act.new_description
                if act.update_media and act.entry.system_media is not None:
                    update_kwargs["system_media"] = list(act.entry.system_media)
                batch_ops.append({
                    "op": "update",
                    "preset_id": act.remote_id,
                    "kwargs": update_kwargs,
                })
                batch_indices.append(idx)
                thinking_changed = bool(
                    act.update_params
                    and any(
                        (act.old_params or {}).get(k) != (act.new_params or {}).get(k)
                        for k in _SNAPSHOT_THINKING_KEYS
                    )
                )
                if act.prompt_changed or act.update_media or act.update_composition or thinking_changed:
                    snapshots_to_delete.append(act.remote_id)

        out_actions.append(
            PresetSyncActionItem(
                external_key=out_ext_key,
                name=out_name,
                preset_id=preset_id,
                action=act.action,
                prompt_changed=act.prompt_changed,
                prompt_sha256=out_sha,
                seeded_sha256=out_seeded,
                remote_system_prompt=act.old_system_prompt if act.action == "skip_existing" else None,
                param_diffs=[
                    PresetSyncParamDiff(
                        key=d.key,
                        kind=d.kind,  # type: ignore[arg-type]
                        before=d.before,
                        after=d.after,
                    )
                    for d in act.param_diffs
                ],
                prompt_diff=list(act.prompt_diff),
            )
        )

    if mode == "apply" and batch_ops:
        try:
            applied_rows = await db.apply_preset_sync_batch(conn, batch_ops)
        except (db.PresetNameTaken, db.PresetExternalKeyTaken, LookupError) as e:
            raise HTTPException(status_code=409, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        for action_idx, saved in zip(batch_indices, applied_rows):
            item = out_actions[action_idx]
            out_actions[action_idx] = item.model_copy(
                update={
                    "preset_id": saved["id"],
                    "name": saved["name"],
                    "external_key": saved["external_key"],
                    "prompt_sha256": saved["prompt_sha256"],
                    "seeded_sha256": saved["seeded_sha256"],
                }
            )

        # Unlink invalidated disk snapshots only AFTER the SQLite transaction commits.
        for pid in dict.fromkeys(snapshots_to_delete):
            _bump_snapshot_epoch(pid)
            await asyncio.to_thread(preset_snapshots.delete_preset_snapshots, pid)

    return PresetSyncResponse(
        mode=mode,
        actions=out_actions,
        counts=PresetSyncCounts(**counts, total=len(out_actions)),
    )


async def _hydrate_preset_for_json_export(conn: db.Store, preset: dict[str, Any]) -> dict[str, Any]:
    media = preset.get("system_media") or []
    if not media:
        return preset
    hydrated = await _hydrate_media_entries(
        conn, [(str(preset["id"]), b) for b in media], inline_media=True
    )
    return {**preset, "system_media": hydrated}


class PresetImportResponse(BaseModel):
    mode: Literal["dry_run", "apply"]
    presets: list[dict[str, Any]]
    actions: list[PresetSyncActionItem]
    counts: PresetSyncCounts


@preset_router.get(
    "/export",
    summary="Export Presets (JSON, Markdown, or ZIP)",
    description=(
        "Export one preset (via `?id=`) or all presets as JSON, Markdown, or a safe ZIP archive, "
        "inlining stored `system_media` blobs as portable base64 for JSON exports."
    ),
    responses={**_ERR_404},
)
async def export_presets(
    request: Request,
    format: Literal["json", "md"] = Query(default="json", description="Export format: 'json' or 'md'."),
    id: str | None = Query(default=None, description="Optional single preset id or external_key to export."),
):
    conn = _get_db(request)
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}

    if id is not None:
        preset = await db.get_preset_by_ref(conn, id)
        if preset is None:
            raise HTTPException(status_code=404, detail="Preset not found")
        slug = preset_io.slugify_preset_name(preset["name"])
        if format == "md":
            content = preset_io.serialize_preset_markdown(preset).encode("utf-8")
            headers["Content-Disposition"] = f'attachment; filename="{slug}.md"'
            return Response(content=content, media_type="text/markdown; charset=utf-8", headers=headers)
        portable = await _hydrate_preset_for_json_export(conn, preset)
        content = preset_io.serialize_preset_json(portable).encode("utf-8")
        headers["Content-Disposition"] = f'attachment; filename="{slug}.json"'
        return Response(content=content, media_type="application/json; charset=utf-8", headers=headers)

    presets = await db.list_presets(conn)
    if not presets:
        raise HTTPException(status_code=404, detail="No presets to export")
    if len(presets) == 1:
        p = presets[0]
        slug = preset_io.slugify_preset_name(p["name"])
        if format == "md":
            content = preset_io.serialize_preset_markdown(p).encode("utf-8")
            headers["Content-Disposition"] = f'attachment; filename="{slug}.md"'
            return Response(content=content, media_type="text/markdown; charset=utf-8", headers=headers)
        portable = await _hydrate_preset_for_json_export(conn, p)
        content = preset_io.serialize_preset_json(portable).encode("utf-8")
        headers["Content-Disposition"] = f'attachment; filename="{slug}.json"'
        return Response(content=content, media_type="application/json; charset=utf-8", headers=headers)

    export_rows = (
        [await _hydrate_preset_for_json_export(conn, p) for p in presets]
        if format == "json"
        else presets
    )
    zip_bytes = preset_io.build_presets_zip(export_rows, fmt=format)
    zip_name = "heylook-presets-json.zip" if format == "json" else "heylook-presets-markdown.zip"
    headers["Content-Disposition"] = f'attachment; filename="{zip_name}"'
    return Response(content=zip_bytes, media_type="application/zip", headers=headers)


MAX_IMPORT_FILES = 100
MAX_IMPORT_SINGLE_TEXT_BYTES = preset_io.MAX_ZIP_ENTRY_BYTES
_UPLOAD_READ_CHUNK_BYTES = 64 * 1024


async def _read_upload_bounded(
    upload: UploadFile,
    *,
    file_limit: int,
    total_remaining: int,
    filename: str,
) -> bytes:
    """Stream-read an uploaded file in chunks, enforcing per-file and cumulative caps."""
    cap = min(file_limit, total_remaining)
    buf = bytearray()
    while True:
        chunk = await upload.read(_UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        if len(buf) + len(chunk) > cap:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded preset payload '{filename or 'upload'}' exceeds maximum allowed size",
            )
        buf.extend(chunk)
    return bytes(buf)


@preset_router.post(
    "/import",
    summary="Import Presets from JSON, Markdown, or ZIP Files",
    description=(
        "Parse one or more uploaded `.json`, `.md`/`.markdown`, or `.zip` preset files via "
        "`preset_io.py`. Defaults to `dry_run=true` (returns normalized presets + planned sync actions "
        "without writing); `dry_run=false` applies through the shared preset sync engine."
    ),
    response_model=PresetImportResponse,
    responses={**_ERR_400, **_ERR_409},
)
async def import_presets(
    request: Request,
    files: list[UploadFile] = File(...),
    dry_run: bool = Query(default=True, description="When true (default), validate and plan without writing."),
    overwrite: bool = Query(default=False, description="When dry_run=false, overwrite changed existing presets."),
):
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one .json, .md, or .zip preset file")
    if len(files) > MAX_IMPORT_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many uploaded files (max {MAX_IMPORT_FILES})",
        )
    cl_raw = request.headers.get("content-length")
    if cl_raw is not None:
        try:
            if int(cl_raw) > preset_io.MAX_ZIP_ARCHIVE_BYTES + 1024 * 1024:
                raise HTTPException(
                    status_code=413,
                    detail="Uploaded preset payload exceeds maximum size limit",
                )
        except ValueError:
            pass

    conn = _get_db(request)
    records: list[preset_io.PresetRecord] = []
    seen_names: set[str] = set()
    total_bytes = 0
    total_uncompressed_zip_bytes = 0

    for upload in files:
        filename = (upload.filename or "").strip()
        lower = filename.lower()
        if lower.endswith(".zip"):
            file_limit = preset_io.MAX_ZIP_ARCHIVE_BYTES
        elif lower.endswith((".json", ".md", ".markdown")):
            file_limit = MAX_IMPORT_SINGLE_TEXT_BYTES
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported preset file '{filename or '(unnamed)'}' (expected .json, .md, or .zip)",
            )
        remaining = preset_io.MAX_ZIP_ARCHIVE_BYTES - total_bytes
        raw = await _read_upload_bounded(
            upload,
            file_limit=file_limit,
            total_remaining=remaining,
            filename=filename,
        )
        total_bytes += len(raw)
        try:
            if lower.endswith(".zip"):
                import zipfile

                remaining_uncompressed = preset_io.MAX_ZIP_TOTAL_BYTES - total_uncompressed_zip_bytes
                if remaining_uncompressed <= 0:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Combined ZIP uncompressed size exceeds limit ({preset_io.MAX_ZIP_TOTAL_BYTES} bytes)",
                    )
                parsed = await asyncio.to_thread(
                    preset_io.parse_presets_zip,
                    raw,
                    archive_name=filename or "upload.zip",
                    max_total_bytes=remaining_uncompressed,
                )
                try:
                    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                        total_uncompressed_zip_bytes += sum(
                            max(0, int(info.file_size)) for info in zf.infolist()
                        )
                except Exception:
                    total_uncompressed_zip_bytes += len(raw)
                if total_uncompressed_zip_bytes > preset_io.MAX_ZIP_TOTAL_BYTES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Combined ZIP uncompressed size exceeds limit ({preset_io.MAX_ZIP_TOTAL_BYTES} bytes)",
                    )
            elif lower.endswith(".json"):
                parsed = [preset_io.parse_preset_json(raw.decode("utf-8"))]
            else:
                parsed = [preset_io.parse_preset_markdown(raw.decode("utf-8"), fallback_name=Path(filename).stem)]
        except HTTPException:
            raise
        except (preset_io.PresetFormatError, UnicodeDecodeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"{filename or 'upload'}: {e}")

        if len(records) + len(parsed) > preset_io.MAX_ZIP_ENTRIES:
            raise HTTPException(
                status_code=400,
                detail=f"Too many imported presets across uploads (max {preset_io.MAX_ZIP_ENTRIES})",
            )

        for rec in parsed:
            if rec.name in seen_names:
                raise HTTPException(
                    status_code=400,
                    detail=f"Duplicate preset name '{rec.name}' in uploaded files",
                )
            seen_names.add(rec.name)
            records.append(rec)

    if not records:
        raise HTTPException(status_code=400, detail="No presets found in uploaded files")

    incoming_dicts = [rec.to_export_dict() for rec in records]
    entries = [
        preset_sync.SyncPresetEntry(
            name=rec.name,
            target_name=rec.name,
            system_prompt=rec.system_prompt,
            params=dict(rec.params),
            description=rec.description or "",
            source_label=rec.external_key or rec.name,
            has_explicit_params=True,
            external_key=rec.external_key,
            prompt_mode=rec.prompt_mode,
            system_media=rec.system_media,
            composition=rec.composition,
            tags=rec.tags,
        )
        for rec in records
    ]
    sync_res = await _run_preset_sync(
        conn,
        entries,
        mode="dry_run" if dry_run else "apply",
        overwrite=overwrite,
        auto_update=False,
        sync_params=True,
        reset_params=False,
    )
    return PresetImportResponse(
        mode=sync_res.mode,
        presets=incoming_dicts,
        actions=sync_res.actions,
        counts=sync_res.counts,
    )


@preset_router.post(
    "/sync",
    summary="Batch Sync Presets",
    description=(
        "Idempotent server-side preset sync with dry_run/apply modes, external_key "
        "rename-safe matching, and 3-way auto_update via seeded_sha256."
    ),
    response_model=PresetSyncResponse,
    responses={**_ERR_400, **_ERR_409},
)
async def sync_presets(request: Request, body: PresetSyncRequest):
    conn = _get_db(request)
    entries: list[preset_sync.SyncPresetEntry] = []
    for item in body.presets:
        clean_name = item.name.strip()
        if not clean_name:
            raise HTTPException(status_code=400, detail="Preset 'name' must be a non-empty string")
        norm_media: tuple[dict[str, Any], ...] | None = None
        if item.system_media is not None:
            try:
                norm_media = tuple(db.normalize_system_media(item.system_media))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        has_explicit_params = "params" in item.model_fields_set and item.params is not None
        ext_key = (
            item.external_key.strip()
            if isinstance(item.external_key, str) and item.external_key.strip()
            else None
        )
        p_mode = (
            item.prompt_mode
            if "prompt_mode" in item.model_fields_set and item.prompt_mode is not None
            else None
        )
        has_explicit_comp = "composition" in item.model_fields_set
        norm_comp: tuple[str, ...] | None = None
        if has_explicit_comp:
            try:
                comp_list = db.normalize_preset_composition(item.composition)
                norm_comp = tuple(comp_list) if comp_list is not None else ()
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        has_explicit_tags = "tags" in item.model_fields_set
        norm_tags: tuple[str, ...] | None = None
        if has_explicit_tags:
            try:
                norm_tags = tuple(db.normalize_preset_tags(item.tags))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        entries.append(
            preset_sync.SyncPresetEntry(
                name=clean_name,
                target_name=clean_name,
                system_prompt=item.system_prompt,
                params=dict(item.params) if item.params is not None else {},
                description=(item.description or "").strip(),
                source_label=ext_key or clean_name,
                has_explicit_params=has_explicit_params,
                external_key=ext_key,
                prompt_mode=p_mode,
                system_media=norm_media,
                composition=norm_comp,
                tags=norm_tags,
            )
        )

    return await _run_preset_sync(
        conn,
        entries,
        mode=body.mode,
        overwrite=body.overwrite,
        auto_update=body.auto_update,
        sync_params=body.sync_params,
        reset_params=body.reset_params,
    )


@preset_router.post(
    "/resolve",
    summary="Resolve Presets for Model",
    description=(
        "Chain one or more stored presets (by id, external_key, or exact name) against "
        "a target model, recursively expanding recipe compositions, and return a directly "
        "sendable /v1/messages payload fragment plus internal SamplerParams and any dropped "
        "incompatible keys. Statically inspects model capabilities and never loads an unloaded model."
    ),
    response_model=PresetResolveResponse,
    responses={**_ERR_400, **_ERR_404},
)
async def resolve_presets(request: Request, body: PresetResolveRequest):
    conn = _get_db(request)
    resolved = await _expand_preset_refs(conn, body.presets)
    return await _resolve_presets_for_model(
        conn=conn,
        request=request,
        presets=resolved,
        model_id=body.model,
        base_system=body.system,
        system_override=body.system_override,
        caller_params=body.params,
        inline_media=body.inline_media,
    )


@preset_router.get(
    "",
    summary="List Presets",
    description=(
        "List saved presets ordered by name, with optional server-derived `kind` "
        "(`base`, `addon`, `media`, `sampler`, `bundle`, `recipe`), `namespace` "
        "(pass `namespace=` empty string for personal presets), and `tag` filters."
    ),
    response_model=PresetList,
)
async def list_presets(
    request: Request,
    kind: PresetKind | None = Query(
        default=None,
        description="Optional filter by server-derived preset kind.",
    ),
    namespace: str | None = Query(
        default=None,
        description="Optional filter by external_key namespace prefix (empty string matches personal presets).",
    ),
    tag: str | None = Query(
        default=None,
        description="Optional filter by normalized lowercase preset tag.",
    ),
):
    conn = _get_db(request)
    presets = await db.list_presets(conn)
    if kind is not None:
        presets = [p for p in presets if p.get("kind") == kind]
    if namespace is not None:
        if namespace == "":
            presets = [p for p in presets if p.get("namespace") is None]
        else:
            presets = [p for p in presets if p.get("namespace") == namespace]
    if tag is not None:
        norm_tag = tag.strip().lower()
        if norm_tag:
            presets = [p for p in presets if norm_tag in (p.get("tags") or [])]
    return {"presets": presets, "total": len(presets)}


@preset_router.post(
    "",
    summary="Create Preset",
    description="Create a named preset. Names and non-null external_keys are unique.",
    status_code=201,
    response_model=Preset,
    responses={**_ERR_400, **_ERR_409},
)
async def create_preset(request: Request, body: PresetCreate):
    conn = _get_db(request)
    try:
        return await db.create_preset(
            conn,
            name=body.name,
            description=body.description,
            system_prompt=body.system_prompt,
            system_media=body.system_media,
            params=body.params,
            external_key=body.external_key,
            seeded_sha256=body.seeded_sha256,
            prompt_mode=body.prompt_mode,
            composition=body.composition,
            tags=body.tags,
        )
    except (db.PresetNameTaken, db.PresetExternalKeyTaken) as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@preset_router.get(
    "/{preset_id}/system-media/{media_id}",
    summary="Get Preset System Media Blob",
    description="Serve one system-prompt media blob attached to this preset.",
)
async def get_preset_system_media(preset_id: str, media_id: str, request: Request):
    conn = _get_db(request)
    blob = await db.get_system_media_blob(conn, "preset", preset_id, media_id)
    return serve_media_blob_response(blob)


@preset_router.get(
    "/{id_or_key:path}/resolve",
    summary="Resolve Single Preset for Model",
    description=(
        "Convenience GET wrapper around POST /v1/presets/resolve for one preset "
        "(looked up by id first, then external_key), including recursive recipe "
        "composition expansion. Statically inspects model capabilities without loading an unloaded model."
    ),
    response_model=PresetResolveResponse,
    responses={**_ERR_400, **_ERR_404},
)
async def resolve_single_preset(
    id_or_key: str,
    request: Request,
    model: str | None = Query(default=None, min_length=1, description="Optional target model ID to fit against."),
    system: str | None = Query(default=None, description="Optional caller base system prompt."),
    system_override: str | None = Query(default=None, description="Optional final system prompt override."),
    inline_media: bool = Query(default=True, description="Inline stored system_media blobs as base64."),
):
    conn = _get_db(request)
    preset = await db.get_preset(conn, id_or_key)
    if preset is None:
        raise HTTPException(status_code=404, detail="Preset not found")
    expanded = await _expand_preset_refs(conn, [str(preset["id"])])
    return await _resolve_presets_for_model(
        conn=conn,
        request=request,
        presets=expanded,
        model_id=model,
        base_system=system,
        system_override=system_override,
        caller_params={},
        inline_media=inline_media,
    )


@preset_router.get(
    "/{id_or_key:path}",
    summary="Get Preset",
    description="Fetch a single preset by internal id first, falling back to external_key.",
    response_model=Preset,
    responses=_ERR_404,
)
async def get_preset(id_or_key: str, request: Request):
    conn = _get_db(request)
    preset = await db.get_preset(conn, id_or_key)
    if preset is None:
        raise HTTPException(status_code=404, detail="Preset not found")
    return preset


@preset_router.post(
    "/{preset_id:path}/snapshot/load",
    summary="Load Preset Prefix Snapshot Into Loaded Model",
    description=(
        "Load an existing managed prefix snapshot for `(preset_id, model_id)` into "
        "the currently loaded MLX model's prefix cache. Returns 404 if none exists "
        "and 409 if the model is not loaded or the preset prompt changed."
    ),
    response_model=PresetSnapshotLoadResponse,
)
async def load_preset_snapshot(
    preset_id: str, request: Request, body: PresetSnapshotRequest
):
    conn = _get_db(request)
    preset = await db.get_preset(conn, preset_id)
    if preset is None:
        raise HTTPException(status_code=404, detail="Preset not found")
    sys_prompt = preset.get("system_prompt") or ""
    if not sys_prompt.strip():
        raise HTTPException(status_code=404, detail="Preset has no cached prefix snapshot")

    canonical_id = preset["id"]
    snap_path = preset_snapshots.snapshot_path_for(canonical_id, body.model_id)
    info = await asyncio.to_thread(preset_snapshots.inspect_preset_snapshot, snap_path)
    if info is None:
        raise HTTPException(
            status_code=404,
            detail=f"No cached prefix snapshot for preset '{canonical_id}' on '{body.model_id}'",
        )
    if info.get("prompt_sha256") and info["prompt_sha256"] != preset_snapshots.prompt_sha256(sys_prompt):
        raise HTTPException(
            status_code=409,
            detail="Cached prefix snapshot is stale (preset system prompt changed); re-cache it.",
        )

    router = request.app.state.router_instance
    model_cfg = next(
        (m for m in router.app_config.models if m.id == body.model_id), None
    )
    if model_cfg is None:
        raise HTTPException(status_code=404, detail=f"Model '{body.model_id}' not found")
    if model_cfg.provider != "mlx":
        raise HTTPException(
            status_code=400,
            detail="Preset prefix snapshots are only supported on MLX models",
        )
    provider = router.get_loaded_models().get(body.model_id)
    if provider is None:
        raise HTTPException(
            status_code=409,
            detail=f"Model '{body.model_id}' is not loaded",
        )
    try:
        if hasattr(provider, "check_capacity"):
            provider.check_capacity()
    except ModelBusyError as e:
        return model_busy_response(e, provider)

    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="snap")
    abort_event = AbortEvent()
    from heylook_llm.streaming_utils import run_on_pinned_worker

    try:
        with track_request(request_id, abort_event):
            imp = await run_on_pinned_worker(lambda: provider.import_prefix_snapshot(snap_path))
    except ModelBusyError as e:
        return model_busy_response(e, provider)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Snapshot file not found")

    return PresetSnapshotLoadResponse(
        status="loaded",
        preset_id=canonical_id,
        model_id=body.model_id,
        filename=imp["filename"],
        tokens=int(imp["tokens"]),
        backend=str(imp.get("backend", "cow_prefix")),
        stored=bool(imp.get("stored", False)),
    )


@preset_router.post(
    "/{preset_id:path}/snapshot",
    summary="Warm and Save Preset Prefix Snapshot",
    description=(
        "Prefill only this preset's system prompt on the currently loaded MLX model "
        "and save it to the managed preset snapshot directory. Never loads an idle model (409)."
    ),
    response_model=PresetSnapshotInfo,
)
async def create_preset_snapshot(
    preset_id: str, request: Request, body: PresetSnapshotRequest
):
    conn = _get_db(request)
    preset = await db.get_preset(conn, preset_id)
    if preset is None:
        raise HTTPException(status_code=404, detail="Preset not found")
    sys_prompt = preset.get("system_prompt") or ""
    if not sys_prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Preset has no system prompt to cache",
        )

    router = request.app.state.router_instance
    model_cfg = next(
        (m for m in router.app_config.models if m.id == body.model_id), None
    )
    if model_cfg is None:
        raise HTTPException(status_code=404, detail=f"Model '{body.model_id}' not found")
    if model_cfg.provider != "mlx":
        raise HTTPException(
            status_code=400,
            detail="Preset prefix snapshots are only supported on MLX models",
        )
    provider = router.get_loaded_models().get(body.model_id)
    if provider is None:
        raise HTTPException(
            status_code=409,
            detail=f"Model '{body.model_id}' is not loaded; load it first",
        )
    try:
        if hasattr(provider, "check_capacity"):
            provider.check_capacity()
    except ModelBusyError as e:
        return model_busy_response(e, provider)

    canonical_id = preset["id"]
    out_path = preset_snapshots.snapshot_path_for(canonical_id, body.model_id)
    p_hash = preset_snapshots.prompt_sha256(sys_prompt)
    start_epoch = _PRESET_SNAPSHOT_EPOCH.get(canonical_id, 0)
    params = preset.get("params") or {}
    request_id = resolve_request_id(request.headers.get("X-Request-ID"), prefix="snap")
    tmp_path = out_path.with_name(f".{out_path.stem[:180]}.{uuid.uuid4().hex[:12]}.tmp.safetensors")
    abort_event = AbortEvent()
    from heylook_llm.streaming_utils import run_on_pinned_worker

    def _run_warm():
        try:
            return provider.warm_and_export_prefix_snapshot(
                tmp_path,
                system_prompt=sys_prompt,
                reasoning_effort=params.get("reasoning_effort"),
                enable_thinking=params.get("enable_thinking"),
                preset_id=canonical_id,
                prompt_sha256=p_hash,
                abort_event=abort_event,
            )
        except TypeError as exc:
            if "abort_event" not in str(exc):
                raise
            return provider.warm_and_export_prefix_snapshot(
                tmp_path,
                system_prompt=sys_prompt,
                reasoning_effort=params.get("reasoning_effort"),
                enable_thinking=params.get("enable_thinking"),
                preset_id=canonical_id,
                prompt_sha256=p_hash,
            )

    try:
        try:
            with track_request(request_id, abort_event):
                exported = await run_on_pinned_worker(_run_warm, abort_event=abort_event)
        except ModelBusyError as e:
            return model_busy_response(e, provider)
        except GenerationCancelled:
            raise HTTPException(status_code=499, detail="Prefix snapshot warm cancelled")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except KeyError as e:
            raise HTTPException(status_code=409, detail=str(e))

        # Guard warm-vs-delete/update TOCTOU: if the preset or its snapshots were
        # modified or deleted while warming, discard only our temp file and report 409
        # without clobbering any newer warmup's committed snapshot.
        latest = await db.get_preset(conn, canonical_id)
        if (
            latest is None
            or _PRESET_SNAPSHOT_EPOCH.get(canonical_id, 0) != start_epoch
            or preset_snapshots.prompt_sha256(latest.get("system_prompt") or "") != p_hash
        ):
            raise HTTPException(
                status_code=409,
                detail="Preset or snapshot was modified or deleted during warmup",
            )
        if tmp_path.exists():
            os.replace(tmp_path, out_path)
    finally:
        await asyncio.to_thread(tmp_path.unlink, missing_ok=True)

    return PresetSnapshotInfo(
        preset_id=canonical_id,
        model_id=body.model_id,
        filename=out_path.name,
        tokens=int(exported["tokens"]),
        layers=int(exported["layers"]),
        file_bytes=int(exported["file_bytes"]),
        prompt_sha256=p_hash,
        backend=str(exported.get("backend", "cow_prefix")),
    )


@preset_router.delete(
    "/{preset_id:path}/snapshot",
    summary="Delete Preset Prefix Snapshot(s)",
    description="Delete managed disk prefix snapshot(s) belonging to this preset.",
    response_model=PresetSnapshotDeleted,
)
async def delete_preset_snapshot(
    preset_id: str, request: Request, model_id: str | None = None
):
    conn = _get_db(request)
    preset = await db.get_preset(conn, preset_id)
    canonical_id = preset["id"] if preset is not None else preset_id
    _bump_snapshot_epoch(canonical_id)
    removed = await asyncio.to_thread(
        preset_snapshots.delete_preset_snapshots, canonical_id, model_id=model_id
    )
    return {"status": "deleted", "preset_id": canonical_id, "removed": removed}


@preset_router.put(
    "/{preset_id:path}",
    summary="Update Preset",
    description="Update preset fields (name, system prompt, params, external_key, prompt_mode). "
                "Only set fields are patched; a sent `params` REPLACES the stored object, it is not merged.",
    response_model=Preset,
    responses={**_ERR_400, **_ERR_404, **_ERR_409},
)
async def update_preset(preset_id: str, request: Request, body: PresetUpdate):
    conn = _get_db(request)
    # PresetUpdate's fields ARE the updatable set -- db.update_preset
    # re-filters against _UPDATABLE_PRESET_FIELDS and 400s on empty.
    kwargs = {k: getattr(body, k) for k in body.model_fields_set}
    existing = await db.get_preset(conn, preset_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Preset not found")
    canonical_id = existing["id"]
    prev_params = (existing.get("params") or {}) if "params" in kwargs else None
    try:
        preset = await db.update_preset(conn, canonical_id, **kwargs)
    except (db.PresetNameTaken, db.PresetExternalKeyTaken) as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:  # no/invalid fields
        raise HTTPException(status_code=400, detail=str(e))
    if preset is None:
        raise HTTPException(status_code=404, detail="Preset not found")
    new_params = preset.get("params") or {}
    thinking_changed = prev_params is not None and any(
        prev_params.get(k) != new_params.get(k) for k in _SNAPSHOT_THINKING_KEYS
    )
    if "system_prompt" in kwargs or "system_media" in kwargs or "composition" in kwargs or thinking_changed:
        _bump_snapshot_epoch(preset["id"])
        await asyncio.to_thread(preset_snapshots.delete_preset_snapshots, preset["id"])
    return preset


@preset_router.delete(
    "/{preset_id:path}",
    summary="Delete Preset",
    description="Delete a preset.",
    response_model=PresetDeleted,
    responses=_ERR_404,
)
async def delete_preset(preset_id: str, request: Request):
    conn = _get_db(request)
    preset = await db.get_preset(conn, preset_id)
    canonical_id = preset["id"] if preset is not None else preset_id
    deleted = await db.delete_preset(conn, canonical_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Preset not found")
    _bump_snapshot_epoch(canonical_id)
    await asyncio.to_thread(preset_snapshots.delete_preset_snapshots, canonical_id)
    return {"status": "deleted", "id": canonical_id}
