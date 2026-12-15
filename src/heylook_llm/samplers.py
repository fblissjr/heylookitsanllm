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
    'repetition_penalty': 1.0,
    'presence_penalty': 0.0,
}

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
EFFECTIVE_SAMPLER_KEYS = (
    'temperature', 'top_p', 'top_k', 'min_p', 'max_tokens',
    'repetition_penalty', 'repetition_context_size', 'presence_penalty',
    'enable_thinking', 'reasoning_effort', 'thinking_budget_tokens',
    'loop_contrast', 'layer_contrast',
)
# Request-only: no model or vendor layer supplies these.
REQUEST_SAMPLER_FIELDS = EFFECTIVE_SAMPLER_KEYS + ('seed',)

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

# Single declarative registry of per-key sampler rules (capability gate,
# provider restriction, wire target on /v1/messages, and dependencies).
# Value types and numeric bounds are derived dynamically from ChatRequest.
SAMPLER_FIELD_SPECS: dict[str, dict[str, Any]] = {
    'temperature': {'capability': None, 'providers': None, 'wire_target': 'temperature', 'depends_on': None},
    'top_p': {'capability': None, 'providers': None, 'wire_target': 'top_p', 'depends_on': None},
    'top_k': {'capability': None, 'providers': None, 'wire_target': 'top_k', 'depends_on': None},
    'min_p': {'capability': None, 'providers': None, 'wire_target': 'min_p', 'depends_on': None},
    'max_tokens': {'capability': None, 'providers': None, 'wire_target': 'max_tokens', 'depends_on': None},
    'repetition_penalty': {'capability': None, 'providers': None, 'wire_target': 'repetition_penalty', 'depends_on': None},
    'repetition_context_size': {'capability': None, 'providers': None, 'wire_target': 'repetition_context_size', 'depends_on': None},
    'presence_penalty': {'capability': None, 'providers': None, 'wire_target': 'presence_penalty', 'depends_on': None},
    'enable_thinking': {'capability': 'thinking', 'providers': None, 'wire_target': 'thinking.type', 'depends_on': None},
    'reasoning_effort': {'capability': 'reasoning_effort', 'providers': None, 'wire_target': 'reasoning_effort', 'depends_on': None},
    'thinking_budget_tokens': {
        'capability': 'thinking_budget',
        'providers': None,
        'wire_target': 'thinking.budget_tokens',
        'depends_on': {'enable_thinking': True},
    },
    'loop_contrast': {'capability': 'loop_contrast', 'providers': ('mlx',), 'wire_target': 'loop_contrast', 'depends_on': None},
    'layer_contrast': {'capability': 'layer_contrast', 'providers': ('mlx',), 'wire_target': 'layer_contrast', 'depends_on': None},
    'seed': {'capability': None, 'providers': None, 'wire_target': 'seed', 'depends_on': None},
}

# MLX-only sampler keys (derived from SAMPLER_FIELD_SPECS; gguf refuses non-zero values).
MLX_ONLY_SAMPLER_KEYS: frozenset[str] = frozenset(
    k for k, spec in SAMPLER_FIELD_SPECS.items()
    if spec.get('providers') == ('mlx',)
)


def _annotation_type_name(annotation: Any) -> str:
    """Return a concise JSON-friendly type name for a ChatRequest field annotation."""
    import typing

    origin = typing.get_origin(annotation)
    if origin is typing.Union or str(origin) == 'types.UnionType':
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
        entry.update(bounds)
        out[key] = entry
    return out


def resolve_effective_sampling(request: Any, model_config: dict,
                               vendor: dict | None = None, *,
                               thinking_capable: bool = False,
                               thinking: dict | None = None,
                               thinking_budget_capable: bool | None = None) -> dict[str, Any]:
    """THE effective-request cascade, shared by every provider.

    ``thinking_capable`` is whether the MODEL can think at all (the same
    answer as the served ``thinking`` capability: gguf's ``supports_thinking``,
    MLX's template probe). It is the LAST fallback for the thinking switch --
    see the resolution order at ``thinking_active`` below -- and the caller
    passes it because the cascade has no file or template access of its own.

    Layers, later overriding earlier (each only for fields it sets):
      1.  Global floor (``GLOBAL_SAMPLER_FLOOR``).
      1b. Vendor layer -- the model's own generation_config.json values,
          passed by the caller: MLX from generation_config.json
          (``load_vendor_sampling``), gguf from the GGUF header's
          ``general.sampling.*`` (``gguf_metadata.vendor_sampling``, v2.0.22).
      2.  Model sampler fields from heylook.toml.
      3.  Request explicit fields -- always win.

    The layers are the ones enumerated above and no others. The named-sampler
    layers went with the bundled registry (v2.0.30); the thinking anti-loop
    overlay went in v2.0.32. `enable_thinking` is still RESOLVED here -- both
    engines must read the same bool -- it just no longer drags a sampler change
    with it. (No count here on purpose: the same cascade was described with two
    different totals in two files on the day the layers were removed, which is
    the drift the enumeration above cannot have.)

    Nothing is applied now that the model did not ask for: the values come
    from the model's own files, its heylook.toml entry, or the request.

    ``thinking`` is the model's detected thinking controls
    (``thinking_controls.detect``; plan W2), passed by the provider that
    holds the template. The thinking DEPTH is checked against the model's own
    values here, the one place both providers pass through: a requested value
    the template does not offer raises ``InvalidGenerationRequest`` (a 400
    instead of llama-server's 500, or of a value a template silently
    ignores); a stored heylook.toml default it does not offer is dropped with
    a warning, never a failure.
    """
    merged = dict(GLOBAL_SAMPLER_FLOOR)
    if vendor:
        merged.update(vendor)

    # The thinking switch, resolved in ONE order: the request's explicit
    # value, else the model's heylook.toml `enable_thinking`, else whether the
    # model CAN think. That last fallback is v1.79.62: from v1.50.0 unset
    # meant OFF on both engines, chosen because the two engines disagreed on
    # unset (gguf omitted the kwarg and got the template's own default,
    # thinking-ON for gemma-4/Qwen3.6; MLX resolved it to False) and because
    # the UI could send only true-or-absent, so "unset = off" was the only
    # way to have an off switch at all. The UI now sends an explicit false,
    # so that reason is gone -- and a thinking model that silently does not
    # think unless someone finds the heylook.toml flag was the standing
    # complaint (2026-09-04). A model that cannot think still resolves to
    # OFF, so the thinking sampler overlay below never fires on one.
    #
    # Materialized ALWAYS, not only when the overlay fires: gguf's payload
    # builder only sends chat_template_kwargs for a non-None value, so an
    # absent key is not "no opinion" downstream -- both engines must read the
    # same resolved bool, and `thinking_default()` reports this same answer.
    request_thinking = getattr(request, 'enable_thinking', None)
    config_thinking = model_config.get('enable_thinking')
    thinking_active = bool(
        request_thinking if request_thinking is not None
        else config_thinking if config_thinking is not None
        else thinking_capable
    )
    merged['enable_thinking'] = thinking_active

    merged.update({k: v for k, v in model_config.items()
                   if k in EFFECTIVE_SAMPLER_KEYS and v is not None})

    for field in REQUEST_SAMPLER_FIELDS:
        value = getattr(request, field, None)
        if value is not None:
            merged[field] = value

    # Explicit request thinking_budget_tokens == 0 is the uncap sentinel:
    # override any model-level default and remove the key so neither engine
    # sees 0 (llama-server treats reasoning_budget_tokens=0 as disable).
    # Inherited model-level thinking_budget_tokens is silently dropped when
    # thinking is off or the model lacks thinking_budget capability; an
    # explicit positive request value stays so provider 400 guards still fire.
    request_budget = getattr(request, 'thinking_budget_tokens', None)
    if request_budget == 0:
        merged.pop('thinking_budget_tokens', None)
    elif request_budget is None and merged.get('thinking_budget_tokens') is not None:
        if not thinking_active or merged.get('thinking_budget_tokens') == 0:
            merged.pop('thinking_budget_tokens', None)
        else:
            budget_ok = thinking_budget_capable
            if budget_ok is None:
                mp = model_config.get('model_path')
                if mp:
                    p = Path(str(mp)).expanduser()
                    if p.is_dir():
                        try:
                            from heylook_llm.providers.common.template_info import (
                                cached_template_info,
                                thinking_budget_markers,
                            )
                            info = cached_template_info(
                                p, model_config.get('chat_template_source')
                            )
                            if info.chat_template:
                                budget_ok = thinking_budget_markers(info) is not None
                        except Exception:
                            pass
            if budget_ok is False:
                import logging
                logging.warning(
                    "stored thinking_budget_tokens not sent: model does not support thinking_budget"
                )
                merged.pop('thinking_budget_tokens', None)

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
            # A stored default the template offers, held back only because
            # thinking is off this turn (Qwen4's template raises on depth with
            # enable_thinking=false), is the normal thinking-off path: no
            # warning. A stored value the template does not offer at all is a
            # config mistake worth one.
            if check_depth(merged['reasoning_effort'], thinking) is None:
                logging.debug("stored reasoning_effort not sent: %s", why)
            else:
                logging.warning("stored reasoning_effort not sent: %s", why)
            merged.pop('reasoning_effort')
    return merged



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
    return bool(resolve_effective_sampling(
        _NoRequest(), model_config, thinking_capable=thinking_capable,
    ).get('enable_thinking'))


def sampler_defaults(model_config: dict, *, thinking_capable: bool,
                     vendor: dict | None = None,
                     thinking_budget_capable: bool | None = None) -> dict[str, Any]:
    """What EVERY sampler key resolves to when a request says nothing.

    Sibling of :func:`thinking_default` and bound by the same rule: this is
    the cascade's own answer, run for real, never a re-derivation. Reported
    on the admin row and ``/v1/models`` so the settings panel can show a
    blank field's actual value instead of the word "auto" -- a user who has
    to generate to find out what temperature they are running is the
    complaint this closes.

    ONE bag since v2.0.33. It was ``{"off": {...}, "on": {...}}`` while the
    anti-loop overlay moved ``presence_penalty`` off the thinking switch and
    the panel's thinking control could therefore disagree with the numbers
    shown. That overlay went in v2.0.32 and the two halves became identical
    in every key but ``enable_thinking`` itself, so the shape was reporting a
    distinction the cascade no longer makes.

    The switch still resolves INSIDE this call, through the documented order,
    which is why the returned ``enable_thinking`` equals
    :func:`thinking_default` by construction rather than by a second code
    path that could drift from it.

    ``vendor`` must be passed exactly as the model's own PROVIDER passes it
    at generation time -- MLX from the model dir's generation_config.json
    (``load_vendor_sampling``), gguf from the GGUF header's
    ``general.sampling.*`` (``gguf_metadata.vendor_sampling``, v2.0.23).
    temperature/top_p/top_k are precisely the vendor keys, so omitting it for
    an engine that has one reports the global floor for every model that
    overrides it -- the models where the number matters most.
    ``capabilities._vendor_sampling_pairs`` is the one entry point for that
    pairing, dispatching to each engine describer's ``vendor_sampling``; it
    drifted once already, within a commit.
    """
    merged = resolve_effective_sampling(
        _NoRequest(), model_config, vendor,
        thinking_capable=thinking_capable,
        thinking_budget_capable=thinking_budget_capable,
    )
    return {k: merged[k] for k in REQUEST_SAMPLER_FIELDS if k in merged}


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
