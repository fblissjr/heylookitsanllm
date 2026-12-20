# tests/unit/test_thinking_controls.py
"""Thinking controls detected from real templates (plan W2).

The fixtures are the in-force templates of served models, copied verbatim
(tests/fixtures/chat_templates/). The expected rows are the audit's by-hand
reading of the same templates (docs/testing/gguf_runtime_audit_2026-09-23.md
§6), an independent source: detection renders, the audit read.
"""
from pathlib import Path

import pytest

from heylook_llm.thinking_controls import check_depth, detect

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "chat_templates"

# name -> (switch, variable, values, default, unknown)
EXPECTED = {
    "qwen3_8_official": ("enable_thinking", "reasoning_effort", ["xhigh", "medium", "low"], "xhigh", "raises"),
    "qwen3_8_unsloth_embedded": ("enable_thinking", "reasoning_effort", ["xhigh", "medium", "low"], "xhigh", "raises"),
    "deepseek_v4_unsloth": ("enable_thinking", "reasoning_effort", ["high", "max"], None, "ignored"),
    "deepseek_v4_ggml_org": ("enable_thinking", "reasoning_effort", ["max"], None, "ignored"),
    "minimax_m3": (None, "thinking_mode", ["enabled", "disabled", "adaptive"], "adaptive", "fallback"),
    "muse_glimmer": (None, "reasoning_strength", ["high"], "high", "verbatim"),
    "gpt_oss": (None, "reasoning_effort", ["medium"], "medium", "verbatim"),
    "qwen3_5": ("enable_thinking", None, None, None, None),
    # Read by hand 2026-09-25, not in the audit. The group a template spells
    # by the word it normalizes to (`_initial_effort = 'low'`), and a word
    # used earlier for something else (`enable_thinking != 'false'`) names no
    # depth; a default the template assigns itself is a level even where an
    # unknown word also falls to it.
    "qwen3_8_jcoletti_sidecar": ("enable_thinking", "reasoning_effort",
                                   ["medium", "none", "low", "xhigh"], "medium", "ignored"),
    "qwen3_8_unsloth_override": ("enable_thinking", "reasoning_effort",
                                 ["auto", "none", "xhigh", "high", "low"], "auto", "raises"),
    # Read by hand 2026-11-30: effort_map's keys, with max and xhigh both 0.99
    # (one value), the 0.9 default (high), and raise_exception on an unknown
    # word. No switch: every level still opens a thinking message. Wraps its
    # assistant turns in {% generation %}, which the render environment must
    # parse or nothing is detected.
    "inkling2_mini": (None, "reasoning_effort",
                      ["none", "minimal", "low", "medium", "high", "xhigh"], "high", "raises"),
}


# The values that render the same prompt as the switch set to false: a client
# folds them into its "Off" (the single thinking control, 2026-09-25).
OFF = {"qwen3_8_jcoletti_sidecar": ["none"], "qwen3_8_unsloth_override": ["none"]}


def _controls(name):
    return detect((FIXTURES / f"{name}.jinja").read_text())


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_detection_matches_the_audit(name):
    switch, variable, values, default, unknown = EXPECTED[name]
    controls = _controls(name)
    assert controls["switch"] == switch
    depth = controls["depth"]
    if variable is None:
        assert depth is None
        return
    assert (depth["variable"], depth["values"], depth["default"], depth["unknown"]) == \
        (variable, values, default, unknown)
    assert depth["off"] == OFF.get(name, [])


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_only_a_models_own_values_pass(name):
    """Every detected value and alias passes; a value only ANOTHER model
    offers, and a made-up one, are refused -- except where the template
    pastes any word in verbatim, which takes anything. A model with no depth
    control refuses any value."""
    controls = _controls(name)
    depth = controls["depth"]
    others = {v for n in EXPECTED if n != name
              for v in (_controls(n)["depth"] or {}).get("values", [])}
    if depth is None:
        assert check_depth("low", controls)
        return
    for value in [*depth["values"], *depth["aliases"]]:
        assert check_depth(value, controls) is None
    foreign = sorted(others - set(depth["values"]) - set(depth["aliases"])) + ["zzz-made-up"]
    for value in foreign:
        refused = check_depth(value, controls)
        assert (refused is None) == (depth["unknown"] == "verbatim"), value


@pytest.mark.unit
def test_no_template_means_unknown_not_none():
    """No body to judge is unknown: nothing is refused on it."""
    assert detect(None) is None
    assert check_depth("anything", None) is None


_QWEN4_STRICT_TEMPLATE = """
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort') -}}
{%- endif -%}
{%- if enable_thinking is false -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort) -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- else -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- endif -%}
Effort: {{ effort }}
{%- for m in messages %}{{ m.role }}: {{ m.content }}{% endfor -%}
"""


@pytest.mark.unit
def test_off_rejects_depth_detected_and_enforced_in_cascade():
    from types import SimpleNamespace
    from heylook_llm.providers.base import InvalidGenerationRequest
    from heylook_llm.samplers import resolve_effective_sampling

    controls = detect(_QWEN4_STRICT_TEMPLATE)
    assert controls is not None
    assert controls["switch"] == "enable_thinking"
    assert controls["depth"]["values"] == ["xhigh", "high", "low"]
    assert controls["depth"]["off_rejects_depth"] is True

    # Explicit conflict refused; thinking enabled or omitted allowed
    assert check_depth("low", controls, enable_thinking=True) is None
    assert check_depth("low", controls, enable_thinking=None) is None
    why = check_depth("low", controls, enable_thinking=False)
    assert why and "conflicting thinking settings" in why

    # Stored model.heylook.toml reasoning_effort is dropped cleanly when caller disables thinking
    merged = resolve_effective_sampling(
        SimpleNamespace(enable_thinking=False, reasoning_effort=None),
        {"reasoning_effort": "low"},
        thinking_capable=True,
        thinking=controls,
    )
    assert merged["enable_thinking"] is False
    assert "reasoning_effort" not in merged

    # Explicit request conflict raises InvalidGenerationRequest
    with pytest.raises(InvalidGenerationRequest, match="conflicting thinking settings"):
        resolve_effective_sampling(
            SimpleNamespace(enable_thinking=False, reasoning_effort="low"),
            {},
            thinking_capable=True,
            thinking=controls,
        )


@pytest.mark.unit
def test_preserve_thinking_detection_and_cascade():
    from types import SimpleNamespace
    from heylook_llm.samplers import resolve_effective_sampling, resolve_effective_sampling_trace

    plain_on = (
        "{%- set preserve_thinking = true if (preserve_thinking is undefined or preserve_thinking is none) else preserve_thinking -%}"
        "{%- for m in messages -%}"
        "{%- if m.role == 'assistant' and m.reasoning_content and preserve_thinking %}<think>{{ m.reasoning_content }}</think>{% endif -%}"
        "{{ m.role }}: {{ m.content }}\n"
        "{%- endfor -%}"
    )
    plain_off = plain_on.replace("true if (preserve_thinking", "false if (preserve_thinking")
    tool_only = (
        "{%- set preserve_thinking = false if (preserve_thinking is undefined or preserve_thinking is none) else preserve_thinking -%}"
        "{%- for m in messages -%}"
        "{%- if m.role == 'assistant' and m.reasoning_content and m.tool_calls and preserve_thinking %}<think>{{ m.reasoning_content }}</think>{% endif -%}"
        "{{ m.role }}: {{ m.content }}\n"
        "{%- endfor -%}"
    )
    none_tpl = "{%- for m in messages %}{{ m.role }}: {{ m.content }}{% endfor -%}"

    assert detect(plain_on)["preserve_thinking"] == {
        "variable": "preserve_thinking", "default": True, "scope": "all",
    }
    assert detect(plain_off)["preserve_thinking"] == {
        "variable": "preserve_thinking", "default": False, "scope": "all",
    }
    assert detect(tool_only)["preserve_thinking"] == {
        "variable": "preserve_thinking", "default": False, "scope": "tool_calls",
    }
    assert detect(none_tpl)["preserve_thinking"] is None

    # Unset stays absent (never materializes a fallback constant)
    unset = resolve_effective_sampling(
        SimpleNamespace(enable_thinking=None, preserve_thinking=None),
        {},
        thinking_capable=True,
        thinking=detect(plain_on),
    )
    assert "preserve_thinking" not in unset

    # Explicit request value wins when supported
    kept = resolve_effective_sampling(
        SimpleNamespace(enable_thinking=None, preserve_thinking=False),
        {"preserve_thinking": True},
        thinking_capable=True,
        thinking=detect(plain_on),
    )
    assert kept["preserve_thinking"] is False

    # Stored default is dropped cleanly when template lacks preserve_thinking
    trace = resolve_effective_sampling_trace(
        SimpleNamespace(enable_thinking=None, preserve_thinking=None),
        {"preserve_thinking": False},
        thinking_capable=True,
        thinking=detect(none_tpl),
    )
    assert "preserve_thinking" not in trace.values
    assert any(d["key"] == "preserve_thinking" and d["reason"] == "unsupported_capability" for d in trace.dropped)
