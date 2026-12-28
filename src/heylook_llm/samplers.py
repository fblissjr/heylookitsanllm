"""The sampler cascade: what decode settings a request actually runs with.

ONE function does the work -- ``resolve_effective_sampling`` -- and its whole
job is to answer "the request said nothing, so what?" in a defined order.

The answer is, in order: the model's OWN published settings, then anything
heylook.toml says about that model, then whatever the request states outright.
Only where all three are silent does a hardcoded fallback apply, and that
fallback is two numbers.

The bundled sampler REGISTRY that used to sit here -- five TOMLs under
``data/samplers/`` loaded by a ``SamplerRegistry``, reachable as
``ChatRequest.sampler`` and heylook.toml ``default_sampler`` -- was removed in
v2.0.30. It shipped generic guesses that applied the same values to every
model, which is the opposite of what the vendor layer does; three of its five
entries had no consumer at all, and the frontend never touched any of it.
Named bundles that a USER wants still exist, as the SQLite ``/v1/presets``
system, which is editable and is what v3's preset bar drives.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


# THE FLOOR IS TWO OPINIONS, A SAFETY STOP, AND FOUR OFF-SWITCHES -- kept
# apart because they are not the same kind of thing and rot differently.
#
# Only these two are a judgement about how to sample, and they apply ONLY
# where the model's own metadata is silent. The vendor layer below overlays a
# model's published values, and that is the answer that should normally win:
# a per-model number the author chose beats a global number we chose.
# Owner ruling 2026-09-01 (v1.79.60) -- a narrowed distribution flattens
# generative prose, and low temperature was judged worse on real output. The
# 0.7/1.0 before it was a chat-sane guess; the 0.1/512 before that made freshly
# imported models near-greedy and truncated long answers mid-sentence.
FALLBACK_TEMPERATURE = 1.0
FALLBACK_TOP_P = 0.95

# NOT taste. llama-server's own `n_predict` default is UNLIMITED, so a request
# naming no cap generates until the context runs out. A stop, not a preference.
DEFAULT_MAX_TOKENS = 16384

# Each of these means "this knob is OFF", not "we prefer this value" -- and
# they are load-bearing for a reason that is easy to miss: the ENGINE's own
# defaults are not neutral. llama.cpp ships `top_k = 40` (common/common.h) and
# applies it to any request that omits the key. Dropping these would hand each
# engine its own taste back and let the two diverge on identical input.
KNOBS_OFF = {
    'top_k': 0,
    'min_p': 0.0,
    'top_n_sigma': 0.0,
    'xtc_probability': 0.0,
    'xtc_threshold': 0.10,
    'repetition_penalty': 1.0,
    'presence_penalty': 0.0,
}

VALID_HELP_BADGES: frozenset[str] = frozenset({
    'drafting_lossless',
    'drafting_verify_hook',
    'drafting_disables',
    'cache_preserved',
    'cache_changes_prefix',
    'reply_only',
    'mlx_only',
    'gguf_prompt_tail',
    'mlx_det_gguf_coin',
})

GLOBAL_SAMPLER_FLOOR = {
    'temperature': FALLBACK_TEMPERATURE,
    'top_p': FALLBACK_TOP_P,
    'max_tokens': DEFAULT_MAX_TOKENS,
    **KNOBS_OFF,
}


VENDOR_SAMPLING_KEYS = ('temperature', 'top_p', 'top_k')


# Model-config / request keys the cascade resolves. Providers whose config
# class lacks a key simply never contribute it; unknown keys in the result
# are ignored by the consumer (gguf's payload map picks only what
# llama-server understands).
# Canonical orthogonal preset channels and their merge rules. Every preset
# payload writes to one or more channels; `kind` is a display label derived
# from which channels are populated.
PRESET_CHANNELS: tuple[dict[str, str], ...] = (
    {
        'name': 'text',
        'merge': 'ordered fold by prompt_mode (replace / prepend / append)',
    },
    {
        'name': 'media',
        'merge': 'ordered union, deduplicated by content/blob identity',
    },
    {
        'name': 'params',
        'merge': 'sparse per-key merge, last wins',
    },
    {
        'name': 'tags',
        'merge': 'ordered union, normalized lowercase',
    },
)


def _derive_sampler_registry() -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    dict[str, dict[str, Any]],
    frozenset[str],
    frozenset[str],
]:
    """Derive all sampler key lists and declarative rules directly from
    ``ChatRequest.model_fields`` ``json_schema_extra["sampler"]`` (single source
    of truth — zero hand-copied key tables)."""
    from heylook_llm.config import ChatRequest

    effective: list[str] = []
    request_only: list[str] = []
    specs: dict[str, dict[str, Any]] = {}
    mlx_only: list[str] = []
    content: list[str] = []

    for name, field_info in ChatRequest.model_fields.items():
        extra = field_info.json_schema_extra
        if not isinstance(extra, dict) or 'sampler' not in extra:
            continue
        raw = extra['sampler']
        providers_raw = raw.get('providers')
        providers = tuple(providers_raw) if providers_raw else None
        raw_help = raw.get('help')
        help_copy = None
        if isinstance(raw_help, dict):
            help_copy = {
                **raw_help,
                'sweet_spot': dict(raw_help['sweet_spot']) if isinstance(raw_help.get('sweet_spot'), dict) else {},
                'badges': list(raw_help.get('badges') or ()),
            }
        spec = {
            'capability': raw.get('capability'),
            'providers': providers,
            'wire_target': raw.get('wire_target', name),
            'depends_on': dict(raw['depends_on']) if raw.get('depends_on') else None,
            'help': help_copy,
        }
        specs[name] = spec
        if raw.get('request_only'):
            request_only.append(name)
        else:
            effective.append(name)
        if providers == ('mlx',):
            mlx_only.append(name)
        if raw.get('content'):
            content.append(name)

    eff_tuple = tuple(effective)
    req_tuple = eff_tuple + tuple(request_only)
    return eff_tuple, req_tuple, specs, frozenset(mlx_only), frozenset(content)


# CONTENT_SAMPLER_FIELDS: stored and sent like any setting, but the value is
# prompt text (thinking_prefix), so it never enters the effective-sampling
# values that `performance.sampling` reports and message_stats persists.
(
    EFFECTIVE_SAMPLER_KEYS, REQUEST_SAMPLER_FIELDS, SAMPLER_FIELD_SPECS,
    MLX_ONLY_SAMPLER_KEYS, CONTENT_SAMPLER_FIELDS,
) = _derive_sampler_registry()


def _annotation_type_name(annotation: Any) -> str:
    """Return a concise JSON-friendly type name for a ChatRequest field annotation."""
    import types
    import typing

    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        args = typing.get_args(annotation)
        if args:
            return _annotation_type_name(args[0])
    if origin is typing.Literal:
        args = typing.get_args(annotation)
        if args:
            return _annotation_type_name(type(args[0]))
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _annotation_type_name(args[0])
    if annotation is bool:
        return 'boolean'
    if annotation is int:
        return 'integer'
    if annotation is float:
        return 'number'
    if annotation is str:
        return 'string'
    return str(getattr(annotation, '__name__', annotation))


def build_sampler_schema() -> dict[str, dict[str, Any]]:
    """Build client-consumable sampler field metadata derived from ChatRequest + SAMPLER_FIELD_SPECS."""
    from heylook_llm.config import ChatRequest

    out: dict[str, dict[str, Any]] = {}
    for key in REQUEST_SAMPLER_FIELDS:
        spec = SAMPLER_FIELD_SPECS[key]
        field = ChatRequest.model_fields[key]
        bounds: dict[str, Any] = {}
        for meta in getattr(field, 'metadata', ()) or ():
            for attr, out_name in (
                ('ge', 'min'),
                ('gt', 'exclusive_min'),
                ('le', 'max'),
                ('lt', 'exclusive_max'),
                ('max_length', 'max_length'),
            ):
                val = getattr(meta, attr, None)
                if val is not None:
                    bounds[out_name] = val
        entry: dict[str, Any] = {
            'type': _annotation_type_name(field.annotation),
            'capability': spec['capability'],
            'providers': list(spec['providers']) if spec['providers'] else None,
            'wire_target': spec['wire_target'],
            'depends_on': dict(spec['depends_on']) if spec['depends_on'] else None,
            'description': field.description or '',
        }
        if spec.get('help') is not None:
            raw_help = spec['help']
            entry['help'] = {
                **raw_help,
                'sweet_spot': dict(raw_help['sweet_spot']),
                'badges': list(raw_help['badges']),
            }
        entry.update(bounds)
        out[key] = entry
    return out


@dataclass(slots=True, frozen=True)
class SamplingTrace:
    """Single-pass result of :func:`resolve_effective_sampling_trace`.

    ``values`` is the effective sampler map, ``sources`` records the winning
    layer per key (``"default"`` | ``"vendor"`` | ``"model"`` | ``"request"``),
    and ``dropped`` lists non-fatal cascade drops (stored defaults suppressed
    because thinking is off or the model lacks a capability; explicit invalid
    request fields still raise ``InvalidGenerationRequest`` -> HTTP 400).
    """

    values: dict[str, Any]
    sources: dict[str, str]
    dropped: tuple[dict[str, str], ...] = ()


def resolve_effective_sampling_trace(
    request: Any,
    model_config: dict,
    vendor: dict | None = None,
    *,
    thinking_capable: bool = False,
    thinking: dict | None = None,
    thinking_budget_capable: bool | None = None,
) -> SamplingTrace:
    """THE effective-request cascade with layer provenance and non-fatal drops."""
    merged = dict(GLOBAL_SAMPLER_FLOOR)
    sources: dict[str, str] = {k: "default" for k in merged}
    dropped: list[dict[str, str]] = []

    if vendor:
        for k, v in vendor.items():
            merged[k] = v
            sources[k] = "vendor"

    request_thinking = getattr(request, 'enable_thinking', None)
    request_depth = getattr(request, 'reasoning_effort', None)
    config_thinking = model_config.get('enable_thinking')
    thinking_active = bool(
        request_thinking if request_thinking is not None
        else config_thinking if config_thinking is not None
        else thinking_capable
    )
    merged['enable_thinking'] = thinking_active
    sources['enable_thinking'] = (
        "request" if request_thinking is not None
        else "model" if config_thinking is not None
        else "default"
    )

    for k, v in model_config.items():
        if k in EFFECTIVE_SAMPLER_KEYS and v is not None:
            merged[k] = v
            sources[k] = "model"

    for field in REQUEST_SAMPLER_FIELDS:
        if field in CONTENT_SAMPLER_FIELDS:
            continue
        value = getattr(request, field, None)
        if value is not None:
            merged[field] = value
            sources[field] = "request"

    if request_thinking is None and thinking is not None and request_depth is not None:
        from heylook_llm.thinking_controls import is_off_depth

        if is_off_depth(request_depth, thinking):
            thinking_active = False
            merged['enable_thinking'] = False
            sources['enable_thinking'] = "request"

    # Explicit request thinking_budget_tokens == 0 is the uncap sentinel:
    # override any model-level default and remove the key so neither engine
    # sees 0 (llama-server treats reasoning_budget_tokens=0 as disable).
    # Inherited model-level thinking_budget_tokens is silently dropped when
    # thinking is off or the model lacks thinking_budget capability; an
    # explicit positive request value stays so provider 400 guards still fire.
    inject_fn = getattr(request, "starts_with_thinking_injection", None)
    resumes_fn = getattr(request, "resumes_thinking", None)
    thinking_effective = bool(thinking_active) or (
        callable(inject_fn) and bool(inject_fn())
    ) or (callable(resumes_fn) and bool(resumes_fn()))

    def _probe_budget_capable() -> bool | None:
        if thinking_budget_capable is not None:
            return thinking_budget_capable
        mp = model_config.get('model_path')
        if mp:
            p = Path(str(mp)).expanduser()
            if p.is_dir():
                try:
                    from heylook_llm.providers.common.template_info import (
                        cached_template_info,
                        mlx_supports_thinking_budget,
                    )
                    info = cached_template_info(
                        p, model_config.get('chat_template_source')
                    )
                    if info.chat_template:
                        return mlx_supports_thinking_budget(info)
                except Exception:
                    pass
        return None

    request_budget = getattr(request, 'thinking_budget_tokens', None)
    if request_budget == 0:
        merged.pop('thinking_budget_tokens', None)
        sources.pop('thinking_budget_tokens', None)
    elif request_budget is None and merged.get('thinking_budget_tokens') is not None:
        if not thinking_effective:
            prev_source = sources.pop('thinking_budget_tokens', 'model')
            merged.pop('thinking_budget_tokens', None)
            dropped.append({
                "key": "thinking_budget_tokens",
                "source": prev_source,
                "reason": "thinking_disabled",
            })
        elif merged.get('thinking_budget_tokens') == 0:
            merged.pop('thinking_budget_tokens', None)
            sources.pop('thinking_budget_tokens', None)
        else:
            if _probe_budget_capable() is False:
                import logging
                logging.warning(
                    "stored thinking_budget_tokens not sent: model does not support thinking_budget"
                )
                prev_source = sources.pop('thinking_budget_tokens', 'model')
                merged.pop('thinking_budget_tokens', None)
                dropped.append({
                    "key": "thinking_budget_tokens",
                    "source": prev_source,
                    "reason": "unsupported_capability",
                })

    request_loop_guard = getattr(request, 'thinking_loop_guard', None)
    if (
        request_loop_guard is None
        and merged.get('thinking_loop_guard') in ('standard', 'strict')
    ):
        if not thinking_effective:
            prev_source = sources.pop('thinking_loop_guard', 'model')
            merged.pop('thinking_loop_guard', None)
            dropped.append({
                "key": "thinking_loop_guard",
                "source": prev_source,
                "reason": "thinking_disabled",
            })
        elif _probe_budget_capable() is False:
            prev_source = sources.pop('thinking_loop_guard', 'model')
            merged.pop('thinking_loop_guard', None)
            dropped.append({
                "key": "thinking_loop_guard",
                "source": prev_source,
                "reason": "unsupported_capability",
            })

    if thinking is not None and merged.get('reasoning_effort') is not None:
        from heylook_llm.thinking_controls import check_depth

        why = check_depth(
            merged['reasoning_effort'], thinking, enable_thinking=thinking_active
        )
        if why:
            if getattr(request, 'reasoning_effort', None) is not None:
                from heylook_llm.providers.base import InvalidGenerationRequest
                raise InvalidGenerationRequest(why)
            import logging
            if check_depth(merged['reasoning_effort'], thinking) is None:
                logging.debug("stored reasoning_effort not sent: %s", why)
                drop_reason = "thinking_disabled"
            else:
                logging.warning("stored reasoning_effort not sent: %s", why)
                drop_reason = "unsupported_depth"
            prev_source = sources.pop('reasoning_effort', 'model')
            merged.pop('reasoning_effort')
            dropped.append({
                "key": "reasoning_effort",
                "source": prev_source,
                "reason": drop_reason,
            })
    if (
        thinking is not None
        and not thinking.get("preserve_thinking")
        and getattr(request, "preserve_thinking", None) is None
        and "preserve_thinking" in merged
    ):
        drop_sampling_key(merged, sources, dropped, "preserve_thinking", "unsupported_capability")
    return SamplingTrace(values=merged, sources=sources, dropped=tuple(dropped))


def drop_sampling_key(
    values: dict[str, Any],
    sources: dict[str, str],
    dropped: list[dict[str, str]],
    key: str,
    reason: str,
    *,
    record_sources: tuple[str, ...] | None = None,
) -> None:
    """Remove ``key`` from resolved sampling dicts and record one dropped receipt.

    Shared by MLX and GGUF so capability-based drops produce identical
    ``SamplingReport`` entries across engines.
    """
    if key not in values:
        return
    prev_source = sources.pop(key, "request")
    values.pop(key, None)
    if record_sources is not None and prev_source not in record_sources:
        return
    if any(d.get("key") == key and d.get("reason") == reason for d in dropped):
        return
    dropped.append({
        "key": key,
        "source": prev_source,
        "reason": reason,
    })


def resolve_effective_sampling(request: Any, model_config: dict,
                               vendor: dict | None = None, *,
                               thinking_capable: bool = False,
                               thinking: dict | None = None,
                               thinking_budget_capable: bool | None = None) -> dict[str, Any]:
    """THE effective-request cascade, shared by every provider.

    Thin wrapper over :func:`resolve_effective_sampling_trace` returning the
    resolved values dict.
    """
    return resolve_effective_sampling_trace(
        request,
        model_config,
        vendor,
        thinking_capable=thinking_capable,
        thinking=thinking,
        thinking_budget_capable=thinking_budget_capable,
    ).values



class _NoRequest:
    """The empty request: every cascade field absent (getattr -> None)."""

    def __getattr__(self, name):  # pragma: no cover - trivial
        return None


def thinking_default(model_config: dict, *, thinking_capable: bool) -> bool:
    """What thinking resolves to when a request says NOTHING about it.

    The cascade's own answer for an empty request -- the heylook.toml
    `enable_thinking` flag and the capability fallback both count, exactly as
    they do at generation time. Reported on the admin row (`thinking_default`) so a UI can label
    its "model default" choice with the value it actually means instead of
    leaving the user to find out by generating.
    """
    return thinking_unset(model_config, thinking_capable=thinking_capable)[0]


def thinking_unset(model_config: dict, *, thinking_capable: bool,
                   thinking: dict | None = None) -> tuple[bool, str | None]:
    """``thinking_default`` plus the depth an empty request resolves to, from
    ONE cascade pass. ``thinking`` (the template's controls) lets the cascade
    drop a stored depth the template does not offer, exactly as generation
    does, so the depth returned is the one that would really be sent."""
    resolved = resolve_effective_sampling(
        _NoRequest(), model_config, thinking_capable=thinking_capable, thinking=thinking)
    return bool(resolved.get('enable_thinking')), resolved.get('reasoning_effort')


def thinking_runs(enable_thinking: bool | None, reasoning_effort: str | None, *,
                  thinking: dict | None, default_on: bool,
                  default_depth: str | None = None) -> bool:
    """Whether a generation thinks, from what it sets and the model's defaults.

    The server twin of the page's ``isThinkingOff`` (frontend/js/settings.js):
    an explicit switch or depth decides; otherwise the model's default switch
    does, and an off default depth (a stored ``reasoning_effort``, else the
    template's own default) turns it off. Chat's generate route and
    ``/v1/presets/resolve`` ask it before sending a stored thinking opener, so
    neither sends an opener the page hides because thinking is off; an opener
    sent anyway would reopen the thinking the model had off."""
    from heylook_llm.thinking_controls import is_off_depth

    if enable_thinking is False or is_off_depth(reasoning_effort, thinking):
        return False
    if enable_thinking is True or reasoning_effort is not None:
        return True
    depth = (thinking or {}).get("depth") or {}
    return default_on and not is_off_depth(default_depth or depth.get("default"), thinking)


def sampler_defaults_and_sources(
    model_config: dict,
    *,
    thinking_capable: bool,
    vendor: dict | None = None,
    thinking: dict | None = None,
    thinking_budget_capable: bool | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Every sampler key's unset answer AND its winning cascade layer, from ONE pass."""
    trace = resolve_effective_sampling_trace(
        _NoRequest(),
        model_config,
        vendor,
        thinking_capable=thinking_capable,
        thinking=thinking,
        thinking_budget_capable=thinking_budget_capable,
    )
    defaults = {k: trace.values[k] for k in REQUEST_SAMPLER_FIELDS if k in trace.values}
    sources = {k: trace.sources[k] for k in defaults if k in trace.sources}
    return defaults, sources


def sampler_defaults(model_config: dict, *, thinking_capable: bool,
                     vendor: dict | None = None,
                     thinking: dict | None = None,
                     thinking_budget_capable: bool | None = None) -> dict[str, Any]:
    """What EVERY sampler key resolves to when a request says nothing."""
    defaults, _ = sampler_defaults_and_sources(
        model_config,
        thinking_capable=thinking_capable,
        vendor=vendor,
        thinking=thinking,
        thinking_budget_capable=thinking_budget_capable,
    )
    return defaults


def load_vendor_sampling(model_path: str) -> dict[str, Any]:
    """Sampling defaults from ``<model_path>/generation_config.json``.

    Best-effort by design: a missing file, malformed JSON, or non-numeric
    values yield {}/are dropped -- a broken vendor file must never block a
    model load.
    """
    try:
        with open(Path(model_path) / 'generation_config.json', 'rb') as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in VENDOR_SAMPLING_KEYS:
        value = raw.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = value
    return out
