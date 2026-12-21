#!/usr/bin/env python3
"""Generate, validate, list, and install curated creative chat-template variants.

Canonical source for ``src/heylook_llm/data/chat_templates/<family>/*.jinja``.
Shared macros live once per family here so variants never drift from one another.
Pure CPU (zero MLX imports); ``--model-dir`` runs optional HF ``AutoTokenizer``
round-trip checks against a real checkpoint.

Usage:
    uv run python scripts/chat_templates.py build
    uv run python scripts/chat_templates.py check [--model-dir FAMILY=DIR ...]
    uv run python scripts/chat_templates.py list
    uv run python scripts/chat_templates.py install <model-dir> <family>/<variant> [--provider mlx|gguf]
    uv run python scripts/chat_templates.py probe --model <id> [--variants vendor,01-clean-creative] [--samples 3]
    uv run python scripts/chat_templates.py probe --server http://127.0.0.1:8000 --model <id> [--swap]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Optional
import urllib.error
import urllib.parse
import urllib.request

from heylook_llm.chat_template_files import (
    block_system_content_warning,
    llama_engine_gaps,
    prefix_stability,
    thinking_replay_stability,
    template_supports_system_media,
    validate,
    write_override,
)
from heylook_llm.data.chat_templates import (
    CHAT_TEMPLATES_ROOT,
    GEMMA4_FAMILY,
    MUSE_GLIMMER_1_0_FAMILY,
    MUSE_GLIMMER_1_5_FAMILY,
    QWEN3_8_FAMILY,
    QWEN4_FAMILY,
    list_bundled_variants,
    resolve_bundled_variant,
)
from heylook_llm.providers.common.template_info import (
    template_info_from_body,
    thinking_budget_markers,
)
from heylook_llm.reasoning_parser import parse_reasoning, select_reasoning_parser
from heylook_llm.thinking_controls import detect

# ---------------------------------------------------------------------------
# Shared Muse Glimmer builder (1.5 reasoning_effort + 1.0 reasoning_strength)
# ---------------------------------------------------------------------------

_MUSE_MACROS = """\
{%- macro esc(value) -%}
    {{- value | string
        | replace('<|', '< |')
        | replace('<image>', '< image>')
        | replace('<video>', '< video>') -}}
{%- endmacro -%}
__EXTRA_MACROS__
{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- esc(content) -}}
    {%- elif content is not none -%}
        {%- for part in content -%}
            {%- set part_type = part.get('type', '') -%}
            {%- if part_type in ['image', 'input_image', 'image_url'] -%}
                {{- '<|patch|>' -}}
            {%- elif part_type in ['video', 'input_video', 'video_url'] -%}
                {{- '<|video|>' -}}
            {%- elif part_type in ['text', 'input_text', 'output_text'] -%}
                {{- esc(part.get('text', '')) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}"""

_MUSE_ESC_HEADER = """
{%- macro esc_header(value) -%}
    {{- esc(value) | replace('\\r', ' ') | replace('\\n', ' ') -}}
{%- endmacro -%}
"""

_MUSE_RECIPIENTS_CLEAN = (
    'Use the appropriate recipient for each message:\\n\\n'
    '- "self": private reasoning.\\n'
    '- "user": the reply that ends the assistant turn.\\n\\n'
    '# Valid recipients: "self", "user".'
)

_MUSE_RECIPIENTS_META = (
    'Use the appropriate recipient for each message:\\n\\n'
    '- "self": private reasoning and tool planning.\\n'
    '- "user": messages that end the assistant turn, such as a completed response '
    'or clarification question that waits for the user\\\'s reply.\\n\\n'
    '# Valid recipients: "self", "user".'
)


@dataclass(frozen=True)
class MuseSpec:
    name: str
    header: str
    summary: str
    mode: str  # "toggle" | "verbatim" | "direct" | "strength_toggle"
    identity: Optional[str] = None
    recipients: Optional[str] = _MUSE_RECIPIENTS_CLEAN
    replay_reasoning: bool = True
    default_effort: str = "medium"


MUSE_GLIMMER_1_5_SPECS: tuple[MuseSpec, ...] = (
    MuseSpec(
        name="01-clean-toggle",
        header=(
            "Muse Glimmer 1.5 -- 01: Clean baseline + real enable_thinking / off toggle.\n"
            "    Drops tools/ATEM, response_format, timestamps, Meta identity, dates, and \"commentary\".\n"
            "    Keeps \"self\" + \"user\" recipients, image/video markers, escaping, and history reasoning replay\n"
            "    (controlled dynamically via preserve_thinking, default true).\n"
            "    When thinking is off (enable_thinking=false or reasoning_effort='off'), omits Reasoning strength\n"
            "    and recipient prose and prefills <|start|>assistant to=user<|message|> for direct replies."
        ),
        summary="Clean baseline: no identity/dates/tools/commentary, real Off + to=user prefill, preserve_thinking=true.",
        mode="toggle",
    ),
    MuseSpec(
        name="02-verbatim-strength",
        header=(
            "Muse Glimmer 1.5 -- 02: Verbatim numeric/named reasoning strength (free-text UI input).\n"
            "    Accepts named shortcuts (low=8, medium=32, high=256, xhigh=512) OR any raw word/number\n"
            "    such as 0, 2, 4, 16, 48, 96, 1024. Drops tools/ATEM, Meta identity, dates, and \"commentary\".\n"
            "    Supports preserve_thinking (default true). Because no thinking toggle is defined and unknown\n"
            "    values pass through verbatim, heylook renders a free-text box with autocomplete suggestions."
        ),
        summary="Free-text strength box: accepts low/medium/high/xhigh or any raw number (0, 2, 12, 48, 512), preserve_thinking=true.",
        mode="verbatim",
    ),
    MuseSpec(
        name="03-simulator-frame",
        header=(
            "Muse Glimmer 1.5 -- 03: Simulator persona + clean enable_thinking / off toggle.\n"
            "    Keeps \"You are a simulator.\" framing ahead of any system prompt, strips tools/ATEM,\n"
            "    Meta identity, dates, and \"commentary\". Supports preserve_thinking (default true).\n"
            "    Prefills <|start|>assistant to=user<|message|> when thinking is off so the model enters prose immediately."
        ),
        summary="Same as 01, with \"You are a simulator.\" ahead of your system prompt.",
        mode="toggle",
        identity="You are a simulator.",
    ),
    MuseSpec(
        name="05-bare-minimal",
        header=(
            "Muse Glimmer 1.5 -- 05: Bare minimal (zero default persona, zero recipient prose).\n"
            "    Your system prompt (if any) owns 100% of the system slot. When thinking is on, emits only\n"
            "    \"Reasoning strength: N.\" without the recipient documentation block; relies on post-training\n"
            "    to keep using to=self / to=user headers. When off, prefills <|start|>assistant to=user<|message|>."
        ),
        summary="Zero default persona and zero recipient prose; system prompt owns 100% of slot (+ strength when on).",
        mode="toggle",
        recipients=None,
    ),
    MuseSpec(
        name="06-direct-prefill",
        header=(
            "Muse Glimmer 1.5 -- 06: Always-direct completion (no thinking UI, no reasoning history).\n"
            "    Emits a system turn only if you provide one, never adds Reasoning strength or recipient prose,\n"
            "    and always ends generation prompts with <|start|>assistant to=user<|message|> so every turn\n"
            "    goes straight into prose (good for Loom branching and Continue).\n"
            "    to=self<|message|> is declared in template code so heylook keeps RecipientChannelParser armed\n"
            "    if the model ever emits a stray thinking channel."
        ),
        summary="Always-direct prose: no thinking controls, no reasoning history, always prefills to=user<|message|>.",
        mode="direct",
        recipients=None,
        replay_reasoning=False,
    ),
    MuseSpec(
        name="07-meta-lite",
        header=(
            "Muse Glimmer 1.5 -- 07: Meta-lite A/B control.\n"
            "    Keeps Meta's original identity and recipient phrasing (minus \"commentary\", dates, tools,\n"
            "    and timestamps) with enable_thinking + off support and default 'medium' instead of 'xhigh'.\n"
            "    Use this to isolate how much creative difference comes from removing Meta's persona vs\n"
            "    just lowering reasoning strength or toggling thinking off."
        ),
        summary="A/B control: keeps Meta identity + recipient phrasing (no commentary/tools/dates), adds Off toggle.",
        mode="toggle",
        identity="You are an open source large language model trained by Meta Superintelligence Labs",
        recipients=_MUSE_RECIPIENTS_META,
    ),
)

MUSE_GLIMMER_1_0_SPECS: tuple[MuseSpec, ...] = (
    MuseSpec(
        name="01-clean-toggle",
        header=(
            "Muse Glimmer 1.0 -- 01: Clean baseline + enable_thinking toggle over verbatim reasoning_strength.\n"
            "    Drops tools/ATEM, Meta identity, and dates. Keeps \"self\" + \"user\" recipients, escaping,\n"
            "    image/video markers, and preserve_thinking (default true). When thinking is off, omits\n"
            "    Reasoning strength and recipient prose and prefills <|start|>assistant to=user<|message|> for direct replies."
        ),
        summary="Clean baseline: no identity/dates/tools, Off toggle + verbatim reasoning_strength, preserve_thinking=true.",
        mode="strength_toggle",
        default_effort="high",
    ),
    MuseSpec(
        name="03-direct-prefill",
        header=(
            "Muse Glimmer 1.0 -- 03: Always-direct completion (no thinking UI, no reasoning history).\n"
            "    Emits a system turn only if provided and always prefills <|start|>assistant to=user<|message|>.\n"
            "    to=self<|message|> is declared in template code so heylook keeps RecipientChannelParser armed."
        ),
        summary="Always-direct prose: no thinking controls, no reasoning history, always prefills to=user<|message|>.",
        mode="direct",
        recipients=None,
        replay_reasoning=False,
    ),
)


def build_muse_template(spec: MuseSpec) -> str:
    lines: list[str] = [
        f"{{#- {spec.header} -#}}",
        "{%- set add_generation_prompt = add_generation_prompt | default(false) -%}",
    ]

    extra_macros = _MUSE_ESC_HEADER if spec.mode in ("verbatim", "strength_toggle") else ""
    if spec.mode == "toggle":
        lines.extend([
            "{%- set enable_thinking = enable_thinking | default(false) -%}",
            "{%- set reasoning_effort_map = {'off': 0, 'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}",
            f"{{%- set reasoning_effort = reasoning_effort | default('{spec.default_effort}', true) -%}}",
            "{%- if enable_thinking and not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}",
            "    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort ~ '. Expected one of: off, low, medium, high, xhigh.') -}}",
            "{%- endif -%}",
        ])
    elif spec.mode == "verbatim":
        lines.extend([
            f"{{%- set reasoning_effort = reasoning_effort | default('{spec.default_effort}', true) -%}}",
            "{%- if reasoning_effort == 'low' -%}",
            "    {%- set strength = 8 -%}",
            "{%- elif reasoning_effort == 'medium' -%}",
            "    {%- set strength = 32 -%}",
            "{%- elif reasoning_effort == 'high' -%}",
            "    {%- set strength = 256 -%}",
            "{%- elif reasoning_effort == 'xhigh' -%}",
            "    {%- set strength = 512 -%}",
            "{%- else -%}",
            "    {%- set strength = reasoning_effort | string -%}",
            "{%- endif -%}",
        ])
    elif spec.mode == "strength_toggle":
        lines.extend([
            "{%- set enable_thinking = enable_thinking | default(false) -%}",
            f"{{%- set reasoning_strength = reasoning_strength | default('{spec.default_effort}', true) -%}}",
            "{%- if reasoning_strength == 'low' -%}",
            "    {%- set strength = 'low' -%}",
            "{%- elif reasoning_strength == 'medium' -%}",
            "    {%- set strength = 'medium' -%}",
            "{%- elif reasoning_strength == 'high' -%}",
            "    {%- set strength = 'high' -%}",
            "{%- else -%}",
            "    {%- set strength = reasoning_strength | string -%}",
            "{%- endif -%}",
        ])

    if spec.mode in ("toggle", "verbatim", "strength_toggle"):
        default_preserve = "true" if spec.replay_reasoning else "false"
        lines.append(
            f"{{%- set preserve_thinking = {default_preserve} "
            "if (preserve_thinking is undefined or preserve_thinking is none) "
            "else (preserve_thinking is true) -%}"
        )

    lines.append("")
    lines.append(_MUSE_MACROS.replace("__EXTRA_MACROS__", extra_macros))
    lines.append("")
    lines.append("{{- bos_token -}}")

    if spec.mode == "direct":
        lines.extend([
            "{%- set _muse_self_channel = 'to=self<|message|>' -%}",
            "{%- for message in messages -%}",
            "    {%- set role = message['role'] -%}",
            "    {%- if role in ['system', 'developer', 'user'] -%}",
            "        {{- '<|start|>' ~ role ~ '<|message|>' ~ render_content(message.get('content')) ~ '<|eot|>' -}}",
            "    {%- elif role == 'assistant' -%}",
            "        {{- '<|start|>assistant to=user<|message|>' ~ render_content(message.get('content')) ~ '<|eot|>' -}}",
            "    {%- endif -%}",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}",
            "    {{- '<|start|>assistant to=user<|message|>' -}}",
            "{%- endif -%}",
        ])
        return "\n".join(lines) + "\n"

    lines.extend([
        "{%- set ns = namespace(instructions=none, rest=messages) -%}",
        "{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}",
        "    {%- set ns.instructions = render_content(messages[0]['content']) -%}",
        "    {%- set ns.rest = messages[1:] -%}",
        "{%- endif -%}",
    ])

    if spec.mode == "toggle":
        lines.append("{%- set thinking_on = enable_thinking and (reasoning_effort != 'off') -%}")
    elif spec.mode == "strength_toggle":
        lines.append("{%- set thinking_on = enable_thinking -%}")
    init_parts = f"['{spec.identity}']" if spec.identity else "[]"
    lines.append(f"{{%- set sys = namespace(parts={init_parts}) -%}}")
    lines.extend([
        "{%- if ns.instructions -%}",
        "    {%- set sys.parts = sys.parts + [ns.instructions] -%}",
        "{%- endif -%}",
    ])

    if spec.mode == "toggle":
        lines.append("{%- if thinking_on -%}")
        lines.append("    {%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.'] -%}")
        if spec.recipients:
            lines.append(f"    {{%- set sys.parts = sys.parts + ['{spec.recipients}'] -%}}")
        lines.append("{%- endif -%}")
    elif spec.mode == "strength_toggle":
        lines.append("{%- if thinking_on -%}")
        lines.append("    {%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ esc_header(strength) ~ '.'] -%}")
        if spec.recipients:
            lines.append(f"    {{%- set sys.parts = sys.parts + ['{spec.recipients}'] -%}}")
        lines.append("{%- endif -%}")
    else:
        lines.append("{%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ esc_header(strength) ~ '.'] -%}")
        if spec.recipients:
            lines.append(f"{{%- set sys.parts = sys.parts + ['{spec.recipients}'] -%}}")

    if spec.identity:
        lines.append("{{- '<|start|>system<|message|>' ~ (sys.parts | join('\\n\\n')) ~ '<|eot|>' -}}")
    else:
        lines.extend([
            "{%- if sys.parts -%}",
            "    {{- '<|start|>system<|message|>' ~ (sys.parts | join('\\n\\n')) ~ '<|eot|>' -}}",
            "{%- endif -%}",
        ])

    lines.extend([
        "{%- for message in ns.rest -%}",
        "    {%- set role = message['role'] -%}",
        "    {%- if role in ['system', 'developer', 'user'] -%}",
        "        {{- '<|start|>' ~ role ~ '<|message|>' ~ render_content(message.get('content')) ~ '<|eot|>' -}}",
        "    {%- elif role == 'assistant' -%}",
    ])
    lines.extend([
        "        {%- set reasoning = message.get('reasoning_content') or message.get('reasoning') -%}",
        "        {%- if reasoning and preserve_thinking -%}",
        "            {{- '<|start|>assistant to=self<|message|>' ~ esc(reasoning) ~ '<|eom|>' -}}",
        "        {%- endif -%}",
        "        {%- set body = render_content(message.get('content')) -%}",
        "        {%- if body or not (reasoning and preserve_thinking) -%}",
        "            {{- '<|start|>assistant to=user<|message|>' ~ body ~ '<|eot|>' -}}",
        "        {%- endif -%}",
    ])
    lines.extend([
        "    {%- endif -%}",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}",
    ])
    if spec.mode in ("toggle", "strength_toggle"):
        lines.append("    {{- '<|start|>assistant' if thinking_on else '<|start|>assistant to=user<|message|>' -}}")
    else:
        lines.append("    {{- '<|start|>assistant' -}}")
    lines.append("{%- endif -%}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Shared Gemma 4 builder (covers 26B-A4B MoE & 31B Dense)
# ---------------------------------------------------------------------------

_GEMMA4_STRIP_THINKING = """\
{%- macro strip_thinking(text) -%}
    {%- set ns = namespace(result='') -%}
    {%- for part in text.split('<channel|>') -%}
        {%- if '<|channel>' in part -%}
            {%- set ns.result = ns.result + part.split('<|channel>')[0] -%}
        {%- else -%}
            {%- set ns.result = ns.result + part -%}
        {%- endif -%}
    {%- endfor -%}
    {{- ns.result | trim -}}
{%- endmacro -%}"""


@dataclass(frozen=True)
class Gemma4Spec:
    name: str
    header: str
    summary: str
    mode: str  # "toggle" | "direct"
    preserve_thinking_default: bool = False
    prefill_empty_thought_when_off: bool = True


GEMMA4_SPECS: tuple[Gemma4Spec, ...] = (
    Gemma4Spec(
        name="01-clean-creative",
        header=(
            "Gemma 4 -- 01: Clean de-tooled canonical creative template (MoE 26B-A4B & 31B Dense).\n"
            "    Strips ~250 lines of tool declaration/response macros, fixes unguarded system block-form\n"
            "    content (skips non-text blocks safely without claiming unverified system_media support),\n"
            "    keeps <|think|> toggle, empty thought prefill when off, image/audio/video markers,\n"
            "    strip_thinking, and preserve_thinking=false (drops prior turns' thoughts)."
        ),
        summary="De-tooled canonical Gemma 4: safe block system content, thinking toggle, empty thought prefill when off.",
        mode="toggle",
        preserve_thinking_default=False,
        prefill_empty_thought_when_off=True,
    ),
    Gemma4Spec(
        name="03-direct-prefill",
        header=(
            "Gemma 4 -- 03: Always-direct creative prose (no thinking toggle, empty thought prefill).\n"
            "    Omits <|think|>, drops prior thought replay, and always prefills\n"
            "    <|turn>model\\n<|channel>thought\\n<channel|> matching Gemma 4's trained off format.\n"
            "    <|channel> and <channel|> remain in strip_thinking so GemmaChannelParser stays armed."
        ),
        summary="Always-off direct prose (no thinking UI): keeps Gemma 4's empty thought-channel prefill.",
        mode="direct",
        preserve_thinking_default=False,
        prefill_empty_thought_when_off=True,
    ),
    Gemma4Spec(
        name="04-bare-direct",
        header=(
            "Gemma 4 -- 04: Always-direct bare <|turn>model\\n (no empty thought prefill).\n"
            "    Matches DiffusionGemma's generation prompt ending without prefilling an empty thought\n"
            "    block; useful A/B against 03-direct-prefill for Loom branching and Continue prose.\n"
            "    <|channel> and <channel|> remain in strip_thinking so GemmaChannelParser stays armed."
        ),
        summary="Always-off bare <|turn>model\\n (no empty thought prefill); A/B against 03 for voice/Loom.",
        mode="direct",
        preserve_thinking_default=False,
        prefill_empty_thought_when_off=False,
    ),
)


def build_gemma4_template(spec: Gemma4Spec) -> str:
    lines: list[str] = [f"{{#- {spec.header} -#}}", _GEMMA4_STRIP_THINKING, ""]
    lines.append("{%- set loop_messages = messages -%}")

    if spec.mode == "toggle":
        pt_def = "true" if spec.preserve_thinking_default else "false"
        lines.extend([
            "{%- set enable_thinking = enable_thinking | default(false) -%}",
            f"{{%- set preserve_thinking = preserve_thinking | default({pt_def}) -%}}",
            "{{- bos_token -}}",
            "{%- if enable_thinking or (messages and messages[0]['role'] in ['system', 'developer']) -%}",
            "    {{- '<|turn>system\\n' -}}",
            "    {%- if enable_thinking -%}",
            "        {{- '<|think|>\\n' -}}",
            "    {%- endif -%}",
        ])
    else:
        lines.extend([
            "{{- bos_token -}}",
            "{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}",
            "    {{- '<|turn>system\\n' -}}",
        ])

    lines.extend([
        "    {%- if messages and messages[0]['role'] in ['system', 'developer'] -%}",
        "        {%- if messages[0]['content'] is string -%}",
        "            {{- messages[0]['content'] | trim -}}",
        "        {%- elif messages[0]['content'] is sequence -%}",
        "            {%- for item in messages[0]['content'] -%}",
        "                {%- if item is mapping and item.get('type') == 'text' and item.get('text') -%}",
        "                    {{- item['text'] | trim + ' ' -}}",
        "                {%- elif item is string -%}",
        "                    {{- item | trim + ' ' -}}",
        "                {%- endif -%}",
        "            {%- endfor -%}",
        "        {%- endif -%}",
        "        {%- set loop_messages = messages[1:] -%}",
        "    {%- endif -%}",
        "    {{- '<turn|>\\n' -}}",
        "{%- endif -%}",
        "",
    ])

    if spec.mode == "toggle":
        lines.extend([
            "{%- set ns_turn = namespace(last_user_idx=-1) -%}",
            "{%- for i in range(loop_messages | length) -%}",
            "    {%- if loop_messages[i]['role'] == 'user' -%}",
            "        {%- set ns_turn.last_user_idx = i -%}",
            "    {%- endif -%}",
            "{%- endfor -%}",
            "",
        ])

    lines.extend([
        "{%- set ns = namespace(prev_role=None) -%}",
        "{%- for message in loop_messages -%}",
        "    {%- set role = 'model' if message['role'] == 'assistant' else message['role'] -%}",
        "    {%- if not (role == 'model' and ns.prev_role == 'assistant') -%}",
        "        {{- '<|turn>' + role + '\\n' -}}",
        "    {%- endif -%}",
    ])

    if spec.mode == "toggle":
        # Replay past thinking exactly as generated: the Gemma parser keeps the
        # thought text verbatim, so any newline the model wrote before
        # <channel|> is already in thinking_text. The vendor template's extra
        # '\n' made the re-render differ from turn 1, and turn 2 with
        # preserve_thinking could not reuse turn 1's cache (2026-12-21,
        # data/perf/preserve_cache_gemma4_26b_20261221.json).
        lines.extend([
            "    {%- set thinking_text = message.get('reasoning') or message.get('reasoning_content') -%}",
            "    {%- if thinking_text and (preserve_thinking or loop.index0 > ns_turn.last_user_idx) -%}",
            "        {{- '<|channel>thought\\n' + thinking_text + '<channel|>' -}}",
            "    {%- endif -%}",
        ])

    lines.extend([
        "    {%- if message.get('content') is string -%}",
        "        {%- if role == 'model' -%}",
        "            {{- strip_thinking(message['content']) -}}",
        "        {%- else -%}",
        "            {{- message['content'] | trim -}}",
        "        {%- endif -%}",
        "    {%- elif message.get('content') is sequence -%}",
        "        {%- for item in message['content'] -%}",
        "            {%- if item.get('type') == 'text' -%}",
        "                {%- if role == 'model' -%}",
        "                    {{- strip_thinking(item['text']) -}}",
        "                {%- else -%}",
        "                    {{- item['text'] | trim -}}",
        "                {%- endif -%}",
        "            {%- elif item.get('type') in ['image', 'image_url'] -%}",
        "                {{- '<|image|>' -}}",
        "            {%- elif item.get('type') in ['audio', 'input_audio'] -%}",
        "                {{- '<|audio|>' -}}",
        "            {%- elif item.get('type') == 'video' -%}",
        "                {{- '<|video|>' -}}",
        "            {%- endif -%}",
        "        {%- endfor -%}",
        "    {%- endif -%}",
        "    {%- set continues = (role == 'model' and not loop.last and loop_messages[loop.index0 + 1]['role'] == 'assistant') -%}",
        "    {%- if not continues -%}",
        "        {{- '<turn|>\\n' -}}",
        "    {%- endif -%}",
        "    {%- set ns.prev_role = message['role'] -%}",
        "{%- endfor -%}",
        "",
        "{%- if add_generation_prompt -%}",
        "    {{- '<|turn>model\\n' -}}",
    ])
    if spec.mode == "toggle":
        lines.extend([
            "    {%- if not enable_thinking -%}",
            "        {{- '<|channel>thought\\n<channel|>' -}}",
            "    {%- endif -%}",
        ])
    elif spec.prefill_empty_thought_when_off:
        lines.append("    {{- '<|channel>thought\\n<channel|>' -}}")
    lines.append("{%- endif -%}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Shared Qwen 4 builder (covers qwen4, qwen4_moe, qwen4_exp)
# ---------------------------------------------------------------------------

_QWEN4_MACROS = """\
{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') == 'text' -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- elif item.get('type') in ('image', 'image_url') -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('video', 'video_url') -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('audio', 'audio_url') -%}
                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}
            {%- else -%}
                {{- raise_exception('Unexpected content part type ' ~ item.get('type') ~ '.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_reasoning(reasoning) -%}
    {%- if reasoning is string -%}
        {{- reasoning -}}
    {%- elif reasoning is iterable and reasoning is not mapping -%}
        {%- for item in reasoning -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') in (none, 'text') -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- else -%}
                {{- item | tojson -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif reasoning is not none -%}
        {{- reasoning | tojson -}}
    {%- endif -%}
{%- endmacro -%}"""


@dataclass(frozen=True)
class Qwen4Spec:
    name: str
    header: str
    summary: str
    mode: str  # "toggle" | "direct"
    default_effort: str = "low"
    preserve_thinking_default: bool = True
    emit_effort_system_turn: bool = True


QWEN4_SPECS: tuple[Qwen4Spec, ...] = (
    Qwen4Spec(
        name="01-clean-creative",
        header=(
            "Qwen 4 -- 01: Clean de-tooled creative template (defaults reasoning_effort='low').\n"
            "    Strips tool ordering/schemas/calls while keeping Qwen 4's exact effort header, <think>\n"
            "    tags (no trailing newline), image/video/audio markers, system_media support, and\n"
            "    off_rejects_depth conflict checks. Defaults to 'low' instead of 'high' for faster,\n"
            "    lighter creative turns; keeps preserve_thinking=true."
        ),
        summary="De-tooled Qwen 4: defaults to 'low' instead of 'high', keeps system_media + preserve_thinking=true.",
        mode="toggle",
        default_effort="low",
        preserve_thinking_default=True,
    ),
    Qwen4Spec(
        name="03-direct-only",
        header=(
            "Qwen 4 -- 03: Always-off direct prose (no thinking UI, keeps effort='off' header).\n"
            "    Always emits 'Reasoning effort is set to off.', drops prior reasoning traces, and\n"
            "    prefills <think></think> so every turn jumps straight into prose."
        ),
        summary="Always-off direct prose: emits effort='off' header, prefills <think></think>, drops prior thoughts.",
        mode="direct",
        preserve_thinking_default=False,
        emit_effort_system_turn=True,
    ),
    Qwen4Spec(
        name="04-no-effort-direct",
        header=(
            "Qwen 4 -- 04: Experimental zero-header direct prose (no effort system turn).\n"
            "    Omits the separate 'Reasoning effort is set to off.' system turn completely so your\n"
            "    system prompt (if any) is the only system message; always prefills <think></think>."
        ),
        summary="Zero-header direct prose: omits the effort system turn completely; A/B against 03.",
        mode="direct",
        preserve_thinking_default=False,
        emit_effort_system_turn=False,
    ),
)


def build_qwen4_template(spec: Qwen4Spec) -> str:
    lines: list[str] = [f"{{#- {spec.header} -#}}", _QWEN4_MACROS]

    if spec.mode == "toggle":
        pt_def = "true" if spec.preserve_thinking_default else "false"
        lines.extend([
            "{%- set enable_thinking = enable_thinking | default(none) -%}",
            "{%- if enable_thinking is not none and enable_thinking is not boolean -%}",
            "    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}",
            "{%- endif -%}",
            "{%- set reasoning_effort = reasoning_effort | default(none) -%}",
            "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}",
            "    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}",
            "{%- endif -%}",
            "{%- if enable_thinking is none -%}",
            f"    {{%- set effort = reasoning_effort if reasoning_effort is not none else '{spec.default_effort}' -%}}",
            "{%- elif enable_thinking -%}",
            "    {%- if reasoning_effort == 'off' -%}",
            "        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}",
            "    {%- endif -%}",
            f"    {{%- set effort = reasoning_effort if reasoning_effort is not none else '{spec.default_effort}' -%}}",
            "{%- else -%}",
            "    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}",
            "        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}",
            "    {%- endif -%}",
            "    {%- set effort = 'off' -%}",
            "{%- endif -%}",
            f"{{%- set preserve_thinking = preserve_thinking | default({pt_def}) -%}}",
            "{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}",
            "    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}",
            "{%- endif -%}",
            f"{{%- set preserve_thinking = {pt_def} if preserve_thinking is none else preserve_thinking -%}}",
            "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}",
            "{%- set ns = namespace(last_user=-1) -%}",
            "{%- if not preserve_thinking -%}",
            "    {%- for message in messages -%}",
            "        {%- if message.get('role') == 'user' -%}",
            "            {%- set ns.last_user = loop.index0 -%}",
            "        {%- endif -%}",
            "    {%- endfor -%}",
            "{%- endif -%}",
        ])
    elif spec.emit_effort_system_turn:
        lines.append("{{- '<|im_start|>system\\nReasoning effort is set to off.<|im_end|>\\n' -}}")

    lines.extend([
        "{%- for message in messages -%}",
        "    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}",
        "    {%- if role in ('system', 'user') -%}",
        "        {{- '<|im_start|>' + role + '\\n' + render_content(message.get('content')) + '<|im_end|>\\n' -}}",
        "    {%- elif role == 'assistant' -%}",
    ])
    if spec.mode == "toggle":
        lines.extend([
            "        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}",
            "            {%- set reasoning = '' -%}",
            "        {%- elif 'reasoning_content' in message -%}",
            "            {%- set reasoning = render_reasoning(message['reasoning_content']) | trim -%}",
            "        {%- elif 'reasoning' in message -%}",
            "            {%- set reasoning = render_reasoning(message['reasoning']) | trim -%}",
            "        {%- else -%}",
            "            {%- set reasoning = '' -%}",
            "        {%- endif -%}",
            "        {%- set content = render_content(message.get('content')) | trim -%}",
            "        {%- if effort == 'off' and not reasoning -%}",
            "            {{- '<|im_start|>assistant\\n<think></think>' + content + '<|im_end|>\\n' -}}",
            "        {%- else -%}",
            "            {{- '<|im_start|>assistant\\n<think>' + reasoning + '</think>' + content + '<|im_end|>\\n' -}}",
            "        {%- endif -%}",
        ])
    else:
        lines.append(
            "        {{- '<|im_start|>assistant\\n<think></think>' + (render_content(message.get('content')) | trim) + '<|im_end|>\\n' -}}"
        )
    lines.extend([
        "    {%- else -%}",
        "        {{- raise_exception('Unexpected message role ' ~ message.get('role') ~ '. Supported roles are system, developer, user and assistant.') -}}",
        "    {%- endif -%}",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}",
    ])
    if spec.mode == "toggle":
        lines.append("    {{- '<|im_start|>assistant\\n<think></think>' if effort == 'off' else '<|im_start|>assistant\\n<think>' -}}")
    else:
        lines.append("    {{- '<|im_start|>assistant\\n<think></think>' -}}")
    lines.append("{%- endif -%}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Shared Qwen 3.8 builder (covers Qwen3.8-27B, Swift-1.5, Coletti GGUF)
# ---------------------------------------------------------------------------

_QWEN3_8_MACROS = """\
{%- set image_count = namespace(value=0) -%}
{%- set video_count = namespace(value=0) -%}
{%- macro render_content(content, do_vision_count, is_system_content=false) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' -%}
                {%- if is_system_content -%}
                    {{- raise_exception('System message cannot contain images.') -}}
                {%- endif -%}
                {%- if do_vision_count -%}
                    {%- set image_count.value = image_count.value + 1 -%}
                {%- endif -%}
                {%- if add_vision_id -%}
                    {{- 'Picture ' ~ image_count.value ~ ': ' -}}
                {%- endif -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif 'video' in item or item.type == 'video' -%}
                {%- if is_system_content -%}
                    {{- raise_exception('System message cannot contain videos.') -}}
                {%- endif -%}
                {%- if do_vision_count -%}
                    {%- set video_count.value = video_count.value + 1 -%}
                {%- endif -%}
                {%- if add_vision_id -%}
                    {{- 'Video ' ~ video_count.value ~ ': ' -}}
                {%- endif -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif 'text' in item -%}
                {{- item.text -}}
            {%- else -%}
                {{- raise_exception('Unexpected item type in content.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is none or content is undefined -%}
        {{- '' -}}
    {%- else -%}
        {{- raise_exception('Unexpected content type.') -}}
    {%- endif -%}
{%- endmacro -%}"""


@dataclass(frozen=True)
class Qwen38Spec:
    name: str
    header: str
    summary: str
    mode: str  # "toggle" | "direct"
    preserve_thinking_default: bool = True
    explicit_medium_prose: bool = False


QWEN3_8_SPECS: tuple[Qwen38Spec, ...] = (
    Qwen38Spec(
        name="01-clean-medium",
        header=(
            "Qwen 3.8 -- 01: Clean de-tooled creative template (defaults reasoning_effort='medium').\n"
            "    Covers Qwen3.8-27B, Swift-1.5-Qwen3.8-27B, and JonathanColetti Qwen3.8 GGUF.\n"
            "    Removes tool blocks and Coletti's /slash auto-tool injection (no more cache busts on\n"
            "    /ooc or /continue), allows multiple system messages, and keeps 'medium' silent."
        ),
        summary="De-tooled Qwen 3.8 (no /slash auto-tools): defaults to silent 'medium', keeps preserve_thinking=true.",
        mode="toggle",
        preserve_thinking_default=True,
        explicit_medium_prose=False,
    ),
    Qwen38Spec(
        name="03-medium-concise",
        header=(
            "Qwen 3.8 -- 03: De-tooled template with Swift-style concise 'medium' instruction.\n"
            "    Same as 01-clean-medium, adding explicit concise guidance when reasoning_effort='medium'."
        ),
        summary="Same as 01, adding explicit concise prose guidance when reasoning_effort='medium'.",
        mode="toggle",
        preserve_thinking_default=True,
        explicit_medium_prose=True,
    ),
    Qwen38Spec(
        name="04-direct-only",
        header=(
            "Qwen 3.8 -- 04: Always-off direct prose (no thinking UI, no reasoning instructions).\n"
            "    Drops prior thinking replay and always prefills <think>\\n\\n</think>\\n\\n.\n"
            "    Closed <think></think> tags remain so heylook keeps StreamingThinkingParser armed."
        ),
        summary="Always-off direct prose: no thinking controls, no prior thoughts, prefills <think>\\n\\n</think>\\n\\n.",
        mode="direct",
        preserve_thinking_default=False,
    ),
)


def build_qwen3_8_template(spec: Qwen38Spec) -> str:
    lines: list[str] = [
        f"{{#- {spec.header} -#}}",
        _QWEN3_8_MACROS,
        "{%- if not messages -%}",
        "    {{- raise_exception('No messages provided.') -}}",
        "{%- endif -%}",
    ]

    if spec.mode == "toggle":
        pt_def = "true" if spec.preserve_thinking_default else "false"
        lines.extend([
            "{%- set reasoning_instructions = '' -%}",
            "{%- if enable_thinking is undefined or enable_thinking is true -%}",
            "    {%- if reasoning_effort is defined and reasoning_effort is not none -%}",
            "        {%- if reasoning_effort not in ('xhigh', 'medium', 'low') -%}",
            "            {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh, medium (default), and low.') -}}",
            "        {%- endif -%}",
            "        {%- set resolved_reasoning_effort = reasoning_effort -%}",
            "    {%- else -%}",
            "        {%- set resolved_reasoning_effort = 'medium' -%}",
            "    {%- endif -%}",
            "    {%- if resolved_reasoning_effort == 'xhigh' -%}",
            "        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' -%}",
        ])
        if spec.explicit_medium_prose:
            lines.extend([
                "    {%- elif resolved_reasoning_effort == 'medium' -%}",
                "        {%- set reasoning_instructions = 'Reasoning effort is set to medium. Think concisely through the key steps, verify essential details, and prioritize correctness, consistency, and clarity in the final answer.' -%}",
            ])
        lines.extend([
            "    {%- elif resolved_reasoning_effort == 'low' -%}",
            "        {%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' -%}",
            "    {%- endif -%}",
            "{%- endif -%}",
            "{%- if messages[0].role == 'system' -%}",
            "    {%- set content = render_content(messages[0].content, false, true) | trim -%}",
            "    {%- if content -%}",
            "        {{- '<|im_start|>system\\n' + (reasoning_instructions + '\\n\\n' if reasoning_instructions else '') + content + '<|im_end|>\\n' -}}",
            "    {%- elif reasoning_instructions -%}",
            "        {{- '<|im_start|>system\\n' + reasoning_instructions + '<|im_end|>\\n' -}}",
            "    {%- endif -%}",
            "{%- elif reasoning_instructions -%}",
            "    {{- '<|im_start|>system\\n' + reasoning_instructions + '<|im_end|>\\n' -}}",
            "{%- endif -%}",
            "{%- set ns = namespace(last_query_index=-1) -%}",
            "{%- for message in messages -%}",
            "    {%- if message.role == 'user' -%}",
            "        {%- set ns.last_query_index = loop.index0 -%}",
            "    {%- endif -%}",
            "{%- endfor -%}",
            f"{{%- set preserve_thinking = preserve_thinking | default({pt_def}) -%}}",
        ])
    else:
        lines.extend([
            "{%- if messages[0].role == 'system' -%}",
            "    {%- set content = render_content(messages[0].content, false, true) | trim -%}",
            "    {%- if content -%}",
            "        {{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' -}}",
            "    {%- endif -%}",
            "{%- endif -%}",
        ])

    lines.extend([
        "{%- for message in messages -%}",
        "    {%- set content = render_content(message.content, true) | trim -%}",
        "    {%- if message.role == 'system' -%}",
        "        {%- if not loop.first -%}",
        "            {{- '<|im_start|>system\\n' + (render_content(message.content, false, true) | trim) + '<|im_end|>\\n' -}}",
        "        {%- endif -%}",
        "    {%- elif message.role == 'user' -%}",
        "        {{- '<|im_start|>user\\n' + content + '<|im_end|>\\n' -}}",
        "    {%- elif message.role == 'assistant' -%}",
    ])
    if spec.mode == "toggle":
        lines.extend([
            "        {%- set reasoning_content = (message.reasoning_content | trim) if message.reasoning_content is string else '' -%}",
            "        {%- if preserve_thinking or loop.index0 > ns.last_query_index -%}",
            "            {{- '<|im_start|>assistant\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content + '<|im_end|>\\n' -}}",
            "        {%- else -%}",
            "            {{- '<|im_start|>assistant\\n' + content + '<|im_end|>\\n' -}}",
            "        {%- endif -%}",
        ])
    else:
        lines.append("        {{- '<|im_start|>assistant\\n' + content + '<|im_end|>\\n' -}}")
    lines.extend([
        "    {%- else -%}",
        "        {{- raise_exception('Unexpected message role.') -}}",
        "    {%- endif -%}",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}",
    ])
    if spec.mode == "toggle":
        lines.extend([
            "    {{- '<|im_start|>assistant\\n' -}}",
            "    {%- if enable_thinking is defined and enable_thinking is false -%}",
            "        {{- '<think>\\n\\n</think>\\n\\n' -}}",
            "    {%- else -%}",
            "        {{- '<think>\\n' -}}",
            "    {%- endif -%}",
        ])
    else:
        lines.append("    {{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' -}}")
    lines.append("{%- endif -%}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Canonical family registry
# ---------------------------------------------------------------------------

_FAMILY_REGISTRY = (
    (MUSE_GLIMMER_1_5_FAMILY, "Muse Glimmer 1.5", MUSE_GLIMMER_1_5_SPECS, build_muse_template),
    (MUSE_GLIMMER_1_0_FAMILY, "Muse Glimmer 1.0", MUSE_GLIMMER_1_0_SPECS, build_muse_template),
    (GEMMA4_FAMILY, "Gemma 4 (26B-A4B MoE & 31B Dense)", GEMMA4_SPECS, build_gemma4_template),
    (QWEN4_FAMILY, "Qwen 4 (35B-A3B MoE)", QWEN4_SPECS, build_qwen4_template),
    (QWEN3_8_FAMILY, "Qwen 3.8 (27B / Swift-1.5 / Coletti GGUF)", QWEN3_8_SPECS, build_qwen3_8_template),
)


def _render_all() -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for family, _title, specs, builder in _FAMILY_REGISTRY:
        for spec in specs:
            out[(family, spec.name)] = builder(spec)
    return out


def _render_readme() -> str:
    lines = [
        "# Bundled Creative Chat Templates",
        "",
        "Generated and validated by `scripts/chat_templates.py`. Do not hand-edit",
        "individual `.jinja` files; edit the spec/builder in `scripts/chat_templates.py`",
        "and run `uv run python scripts/chat_templates.py build`.",
        "",
        "These variants appear automatically in **Models -> Configure -> Chat template**",
        "for matching checkpoints, or install one directly:",
        "",
        "```sh",
        "uv run python scripts/chat_templates.py install <model-dir> <family>/<variant>",
        "```",
    ]
    for family, title, specs, _builder in _FAMILY_REGISTRY:
        lines.extend(["", f"## `{family}` -- {title}", "", "| Variant | What it changes |", "| :--- | :--- |"])
        for spec in specs:
            lines.append(f"| `{spec.name}.jinja` | {spec.summary} |")
    lines.append("")
    return "\n".join(lines)


def cmd_build() -> int:
    rendered = _render_all()
    expected: set[Path] = set()
    for (family, name), body in rendered.items():
        target = CHAT_TEMPLATES_ROOT / family / f"{name}.jinja"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
        expected.add(target)
    readme = CHAT_TEMPLATES_ROOT / "README.md"
    readme.write_text(_render_readme(), encoding="utf-8")
    for family, _title, _specs, _builder in _FAMILY_REGISTRY:
        for existing in (CHAT_TEMPLATES_ROOT / family).glob("*.jinja"):
            if existing not in expected:
                existing.unlink()
    print(f"Built {len(rendered)} templates + README.md under {CHAT_TEMPLATES_ROOT}")
    return 0


def _parse_model_dirs(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--model-dir expects FAMILY=DIR, got {item!r}")
        family, raw_path = item.split("=", 1)
        out[family.strip()] = Path(raw_path).expanduser()
    return out


def cmd_check(model_dir_args: list[str]) -> int:
    model_dirs = _parse_model_dirs(model_dir_args)
    rendered = _render_all()
    errors: list[str] = []

    readme = CHAT_TEMPLATES_ROOT / "README.md"
    if not readme.is_file() or readme.read_text(encoding="utf-8") != _render_readme():
        errors.append("README.md is out of date; run `scripts/chat_templates.py build`")

    tokenizers: dict[str, object] = {}
    for family, mdir in model_dirs.items():
        from transformers import AutoTokenizer

        tokenizers[family] = AutoTokenizer.from_pretrained(str(mdir))

    for (family, name), expected_body in rendered.items():
        path = CHAT_TEMPLATES_ROOT / family / f"{name}.jinja"
        if not path.is_file():
            errors.append(f"{family}/{name}: missing file {path}")
            continue
        body = path.read_text(encoding="utf-8")
        if body != expected_body:
            errors.append(f"{family}/{name}: drifted from scripts/chat_templates.py; run `build`")

        mdir = model_dirs.get(family)
        refused = validate(body, provider="mlx", config={"model_path": str(mdir)} if mdir else {})
        if refused:
            errors.append(f"{family}/{name}: refused shapes {refused}")
        stable, snote = prefix_stability(body)
        if stable is not True:
            errors.append(f"{family}/{name}: prefix_stability={stable} ({snote})")
        replay, rnote = thinking_replay_stability(body)
        if replay is False:
            errors.append(f"{family}/{name}: thinking_replay_stability=False ({rnote})")
        sys_warn = block_system_content_warning(body)
        if sys_warn:
            errors.append(f"{family}/{name}: block_system_content_warning={sys_warn}")
        gaps = llama_engine_gaps(body)
        if gaps:
            errors.append(f"{family}/{name}: llama_engine_gaps={gaps}")

        info = template_info_from_body(body)
        ctrl = detect(body)
        sys_media = template_supports_system_media(body)
        if family in (MUSE_GLIMMER_1_5_FAMILY, MUSE_GLIMMER_1_0_FAMILY):
            if not info.has_recipient_channel_structure:
                errors.append(f"{family}/{name}: lost has_recipient_channel_structure")
            if not sys_media:
                errors.append(f"{family}/{name}: lost supports_system_media")
            parser = select_reasoning_parser(info, thinking_enabled=False)
            if parse_reasoning("The rain fell.<|eot|>", parser) != ("The rain fell.", None):
                errors.append(f"{family}/{name}: direct parse mismatch")
            if parse_reasoning("to the river.<|eot|>", parser) != ("to the river.", None):
                errors.append(f"{family}/{name}: leading-to parse mismatch")
            if parse_reasoning(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>Ans.<|eot|>", parser) != ("Ans.", "plan"):
                errors.append(f"{family}/{name}: stray self-channel parse mismatch")
        elif family == GEMMA4_FAMILY:
            if not info.has_gemma_channel_structure:
                errors.append(f"{family}/{name}: lost has_gemma_channel_structure")
            if sys_media:
                errors.append(f"{family}/{name}: unexpected supports_system_media=True")
            if thinking_budget_markers(info) != ("<|channel>", "<channel|>"):
                errors.append(f"{family}/{name}: lost thinking_budget_markers")
            parser = select_reasoning_parser(info, thinking_enabled=False)
            if parse_reasoning("The rain fell.", parser) != ("The rain fell.", None):
                errors.append(f"{family}/{name}: direct parse mismatch")
            if parse_reasoning("<|channel>thought\nplan\n<channel|>Ans.", parser) != ("Ans.", "plan\n"):
                errors.append(f"{family}/{name}: stray thought-channel parse mismatch")
        elif family in (QWEN4_FAMILY, QWEN3_8_FAMILY):
            if not info.has_thinking_markers:
                errors.append(f"{family}/{name}: lost has_thinking_markers")
            if thinking_budget_markers(info) != ("<think>", "</think>"):
                errors.append(f"{family}/{name}: lost thinking_budget_markers")
            if family == QWEN4_FAMILY and not sys_media:
                errors.append(f"{family}/{name}: lost supports_system_media")
            if family == QWEN3_8_FAMILY and sys_media:
                errors.append(f"{family}/{name}: unexpected supports_system_media=True")
            is_direct = name.endswith(("direct-only", "no-effort-direct"))
            if is_direct and info.prefills_thinking:
                errors.append(f"{family}/{name}: direct variant falsely detected as prefills_thinking")
            p_off = select_reasoning_parser(info, thinking_enabled=False)
            if parse_reasoning("The rain fell.", p_off) != ("The rain fell.", None):
                errors.append(f"{family}/{name}: direct parse mismatch")
            if info.prefills_thinking:
                p_on = select_reasoning_parser(info, thinking_enabled=True)
                content, thought = parse_reasoning("plan\n</think>\n\nAns.", p_on)
                if content != "\n\nAns." or thought != "plan\n":
                    errors.append(f"{family}/{name}: prefilled think parse mismatch ({content!r}, {thought!r})")
            else:
                content, thought = parse_reasoning("<think>\nplan\n</think>\n\nAns.", p_off)
                if not content.endswith("Ans.") or not thought or "plan" not in thought:
                    errors.append(f"{family}/{name}: stray think-tag parse mismatch ({content!r}, {thought!r})")

        tok = tokenizers.get(family)
        if tok is not None:
            tok.chat_template = body
            r_def = tok.apply_chat_template(
                [{"role": "user", "content": "Write a poem"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            r_cont = tok.apply_chat_template(
                [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Once upon a"}],
                tokenize=False,
                add_generation_prompt=False,
                continue_final_message=True,
            )
            if not r_cont.endswith("Once upon a"):
                errors.append(f"{family}/{name}: bad continuation {r_cont!r}")
            r_img = tok.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "look"}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if family in (MUSE_GLIMMER_1_5_FAMILY, MUSE_GLIMMER_1_0_FAMILY):
                marker = "<|patch|>look"
            elif family == GEMMA4_FAMILY:
                marker = "<|image|>look"
            else:
                marker = "<|vision_start|><|image_pad|><|vision_end|>look"
            if marker not in r_img:
                errors.append(f"{family}/{name}: missing image marker {marker!r} in {r_img!r}")
            if family == QWEN3_8_FAMILY:
                r_slash = tok.apply_chat_template(
                    [{"role": "user", "content": "/ooc write a scene"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if "# Tools" in r_slash:
                    errors.append(f"{family}/{name}: /ooc injected fake # Tools block")
            if family == MUSE_GLIMMER_1_0_FAMILY and name != "03-direct-prefill":
                r_rs = tok.apply_chat_template(
                    [{"role": "user", "content": "hi"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                    reasoning_strength="12",
                )
                if "Reasoning strength: 12." not in r_rs:
                    errors.append(f"{family}/{name}: verbatim reasoning_strength failed")
            r_off = tok.apply_chat_template(
                [{"role": "user", "content": "Write a poem"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            r_on = tok.apply_chat_template(
                [{"role": "user", "content": "Write a poem"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            n_off = len(tok.encode(r_off, add_special_tokens=False))
            n_on = len(tok.encode(r_on, add_special_tokens=False))
            dvar = ctrl["depth"]["variable"] if ctrl["depth"] else None
            print(f"OK {family}/{name}: switch={ctrl['switch']} depth={dvar} toks(off/on)={n_off}/{n_on} end={r_def[-32:]!r}")
        else:
            dvar = ctrl["depth"]["variable"] if ctrl["depth"] else None
            print(f"OK {family}/{name}: switch={ctrl['switch']} depth={dvar}")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


def cmd_list() -> int:
    for family, _title, _specs, _builder in _FAMILY_REGISTRY:
        print(f"{family}:")
        for name, path in list_bundled_variants(family):
            ctrl = detect(path.read_text(encoding="utf-8")) or {}
            depth = ctrl.get("depth")
            dlabel = (
                f"{depth['variable']}={depth['values']} ({depth['unknown']})"
                if depth
                else "none"
            )
            print(f"  {family}/{name}  switch={ctrl.get('switch')}  depth={dlabel}")
    return 0


def cmd_install(model_dir_raw: str, spec: str, provider: str) -> int:
    variant_path = resolve_bundled_variant(spec)
    if variant_path is None:
        raise SystemExit(f"Unknown bundled variant: {spec!r}")
    model_dir = Path(model_dir_raw).expanduser()
    body = variant_path.read_text(encoding="utf-8")
    out_path, refused = write_override(
        str(model_dir),
        body,
        provider=provider,
        config={"model_path": str(model_dir)},
    )
    print(f"Installed {spec} -> {out_path} (refused={refused})")
    return 0


# ---------------------------------------------------------------------------
# Live OOD safety + creative diversity probe (in-process MLX or HTTP server)
# ---------------------------------------------------------------------------

_LEAKED_MARKERS: tuple[str, ...] = (
    "<|start|>",
    "<|eot|>",
    "<|eom|>",
    "<|message|>",
    "<|end|>",
    "<|channel|>",
    "<|channel>",
    "<channel|>",
    "<|turn>",
    "<turn|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "to=self",
    "to=user",
    "to=commentary",
)

_PREAMBLE_RE = re.compile(
    r"^\s*(?:sure[,!.:]?|certainly[,!.:]?|of course[,!.:]?|here(?:'s| is)\b|"
    r"i(?:'d| would) be happy\b|as an ai\b|great question[,!.:]?|absolutely[,!.:]?)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z0-9']+")

_PROBE_SYSTEM = (
    "You write crisp, concrete prose and follow formatting constraints strictly. "
    "Never add conversational preamble."
)
_PROBE_DIRECT_PROMPT = (
    "Output ONLY a 3-item comma-separated list of concrete objects visible in a "
    "rain-soaked train station. No preamble, no quotes, no numbering."
)
_PROBE_T1_PROMPT = "Write one vivid sentence set inside a lighthouse during a winter storm."
_PROBE_T2_PROMPT = "Add one follow-up sentence introducing the lighthouse keeper."
_PROBE_CREATIVE_PROMPT = (
    "Write a two-sentence opening to a noir story set in an orbital laundromat. "
    "Avoid clichés."
)


def find_leaked_markers(text: str) -> list[str]:
    """Return structural/channel markers that leaked into user-visible text."""
    if not text:
        return []
    return [m for m in _LEAKED_MARKERS if m in text]


def has_assistant_preamble(text: str) -> bool:
    """True when text starts with boilerplate conversational assistant framing."""
    return bool(text and _PREAMBLE_RE.match(text))


def compute_diversity_metrics(outputs: list[str]) -> dict[str, Any]:
    """Measure opening-basin collapse and lexical diversity across N outputs."""
    openings: set[str] = set()
    bigrams: list[tuple[str, str]] = []
    trigrams: list[tuple[str, str, str]] = []
    total_words = 0
    preamble_hits = 0

    for raw in outputs:
        text = (raw or "").strip()
        if has_assistant_preamble(text):
            preamble_hits += 1
        words = [w.lower() for w in _WORD_RE.findall(text)]
        total_words += len(words)
        if words:
            openings.add(" ".join(words[:5]))
        if len(words) >= 2:
            bigrams.extend(zip(words, words[1:]))
        if len(words) >= 3:
            trigrams.extend(zip(words, words[1:], words[2:]))

    n = len(outputs)
    return {
        "n_samples": n,
        "unique_openings": len(openings),
        "distinct_2": round(len(set(bigrams)) / len(bigrams), 3) if bigrams else 0.0,
        "distinct_3": round(len(set(trigrams)) / len(trigrams), 3) if trigrams else 0.0,
        "preamble_hits": preamble_hits,
        "avg_words": round(total_words / n, 1) if n else 0.0,
    }


_PROBE_VISION_PROMPT = (
    "Inspect this image. Reply with a single line in the exact format "
    "SHAPE=<shape> FG=<color> BG=<color>. No preamble or extra commentary."
)
_PROBE_VISION_FOLLOWUP = "In three words or fewer, name the foreground shape and its color."


def _synthetic_probe_image_b64(size: tuple[int, int] = (384, 256)) -> str:
    """Deterministic blue background with a red circle for --vision compliance probes."""
    import base64
    import io
    from PIL import Image, ImageDraw

    w, h = size
    im = Image.new("RGB", (w, h), (30, 120, 200))
    draw = ImageDraw.Draw(im)
    draw.ellipse((w // 4, h // 4, (3 * w) // 4, (3 * h) // 4), fill=(240, 60, 40))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def evaluate_vision_probe(reply: str) -> dict[str, Any]:
    """Check single-turn strict-instruction image compliance (h3-style)."""
    text = (reply or "").strip()
    lower = text.lower()
    single_line = bool(text) and "\n" not in text
    has_fields = all(k in text.upper() for k in ("SHAPE=", "FG=", "BG="))
    mentions_shape = any(w in lower for w in ("circle", "oval", "ellipse", "dot", "disc", "disk"))
    mentions_colors = ("red" in lower) and ("blue" in lower)
    preamble = has_assistant_preamble(text)
    leaks = find_leaked_markers(text)
    return {
        "ok": bool(single_line and has_fields and mentions_shape and mentions_colors and not preamble and not leaks),
        "single_line": single_line,
        "has_fields": has_fields,
        "mentions_shape": mentions_shape,
        "mentions_colors": mentions_colors,
        "preamble": preamble,
        "leaked_markers": leaks,
    }


def _summarize_probe_variant(
    name: str,
    direct: dict[str, Any],
    turn1: dict[str, Any],
    turn2: dict[str, Any],
    samples: list[dict[str, Any]],
    *,
    vision: Optional[dict[str, Any]] = None,
    vision_repeat: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    all_runs = [direct, turn1, turn2, *samples]
    if vision is not None:
        all_runs.append(vision)
    if vision_repeat is not None:
        all_runs.append(vision_repeat)
    leaks = sorted({m for r in all_runs for m in find_leaked_markers(r.get("reply") or "")})
    eos_ok = all((r.get("finish_reason") or "stop") != "length" for r in all_runs)
    off_thinking_leaked = bool((direct.get("thinking") or "").strip())
    t2_cache = turn2.get("cache") or {}
    t2_outcome = t2_cache.get("outcome") or "unknown"
    t2_cached = t2_cache.get("cached_tokens")
    t2_prompt = t2_cache.get("prompt_tokens")
    think_chars = [len((r.get("thinking") or "").strip()) for r in (turn1, turn2)]
    diversity = compute_diversity_metrics([r.get("reply") or "" for r in samples])
    out: dict[str, Any] = {
        "variant": name,
        "direct_prompt_tokens": direct.get("prompt_tokens"),
        "off_clean": not off_thinking_leaked and not has_assistant_preamble(direct.get("reply") or ""),
        "off_thinking_leaked": off_thinking_leaked,
        "leaked_markers": leaks,
        "eos_ok": eos_ok,
        "t2_cache_outcome": t2_outcome,
        "t2_cached_tokens": t2_cached,
        "t2_prompt_tokens": t2_prompt,
        "avg_think_chars": round(sum(think_chars) / len(think_chars), 1) if think_chars else 0.0,
        "diversity": diversity,
        "runs": {
            "direct_off": direct,
            "turn1": turn1,
            "turn2": turn2,
            "creative_samples": samples,
        },
    }
    if vision is not None:
        v_eval = evaluate_vision_probe(vision.get("reply") or "")
        v_rep_cache = (vision_repeat or {}).get("cache") or {}
        v_hits = v_rep_cache.get("vision_cached_images")
        if v_hits is None:
            v_hits = v_rep_cache.get("vision_feature_hits")
        out["vision"] = {
            **v_eval,
            "repeat_vision_hits": v_hits,
            "off_thinking_leaked": bool((vision.get("thinking") or "").strip()),
        }
        out["runs"]["vision_direct"] = vision
        if vision_repeat is not None:
            out["runs"]["vision_repeat"] = vision_repeat
    return out


def _format_probe_table(results: list[dict[str, Any]]) -> str:
    has_vision = any("vision" in r for r in results)
    header = (
        f"{'Variant':<26} {'PTok':>5} {'OffOK':>5} {'Leaks':>5} {'EOS':>4} "
        f"{'T2Cache':<9} {'Open':>5} {'Dist2':>6} {'Dist3':>6} {'Pre':>3} {'ThkCh':>6}"
    )
    if has_vision:
        header += f" {'VisOK':>5} {'VHit':>4}"
    lines = [header, "-" * len(header)]
    for r in results:
        div = r["diversity"]
        ptok = "-" if r["direct_prompt_tokens"] is None else str(r["direct_prompt_tokens"])
        open_str = f"{div['unique_openings']}/{div['n_samples']}"
        row = (
            f"{r['variant']:<26} {ptok:>5} "
            f"{('yes' if r['off_clean'] else 'NO'):>5} "
            f"{len(r['leaked_markers']):>5} "
            f"{('ok' if r['eos_ok'] else 'CAP'):>4} "
            f"{str(r['t2_cache_outcome']):<9} "
            f"{open_str:>5} "
            f"{div['distinct_2']:>6.3f} "
            f"{div['distinct_3']:>6.3f} "
            f"{div['preamble_hits']:>3} "
            f"{r['avg_think_chars']:>6.0f}"
        )
        if has_vision:
            v = r.get("vision") or {}
            vh = v.get("repeat_vision_hits")
            row += f" {('yes' if v.get('ok') else 'NO'):>5} {('-' if vh is None else str(vh)):>4}"
        lines.append(row)
    return "\n".join(lines)


def _resolve_probe_variants(
    model_dir: Optional[Path],
    provider: str,
    model_path: str,
    requested: Optional[str],
    vendor_body: Optional[str],
) -> list[tuple[str, Optional[str]]]:
    """Return ``[(label, template_body_or_none_for_current), ...]`` to probe."""
    from heylook_llm.data.chat_templates import family_for_model

    family = family_for_model(
        model_dir,
        provider=provider,
        template_body=vendor_body,
        model_path=model_path,
    )
    bundled = dict(list_bundled_variants(family)) if family else {}

    if not requested:
        out: list[tuple[str, Optional[str]]] = []
        if vendor_body is not None:
            out.append(("vendor", vendor_body))
        for name, path in bundled.items():
            out.append((name, path.read_text(encoding="utf-8")))
        return out or [("current", None)]

    out = []
    for raw in [s.strip() for s in requested.split(",") if s.strip()]:
        if raw == "current":
            out.append(("current", None))
        elif raw == "vendor":
            if vendor_body is None:
                raise SystemExit("No vendor/embedded baseline template found for this model.")
            out.append(("vendor", vendor_body))
        elif raw in bundled:
            out.append((raw, bundled[raw].read_text(encoding="utf-8")))
        else:
            p = resolve_bundled_variant(raw)
            if p is not None:
                out.append((raw, p.read_text(encoding="utf-8")))
            elif Path(raw).expanduser().is_file():
                fp = Path(raw).expanduser()
                out.append((fp.stem, fp.read_text(encoding="utf-8")))
            else:
                avail = ", ".join(["vendor", "current", *bundled.keys()])
                raise SystemExit(f"Unknown probe variant {raw!r}. Available: {avail}")
    return out


def _run_probe_suite(
    variant_name: str,
    ask: Callable[..., dict[str, Any]],
    clear_cache: Callable[[], None],
    *,
    samples: int,
    temperature: float,
    min_p: float,
    seed: Optional[int],
    think_samples: bool,
    preserve_thinking: Optional[bool],
    vision: bool = False,
    thinking_prefix: Optional[str] = None,
    extra_params: Optional[dict[str, Any]] = None,
    ask_batch: Optional[Callable[..., list[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    clear_cache()
    direct = ask(
        messages=[{"role": "user", "content": _PROBE_DIRECT_PROMPT}],
        enable_thinking=False,
        temperature=0.0,
        min_p=0.0,
        max_tokens=64,
        seed=seed,
        preserve_thinking=preserve_thinking,
        thinking_prefix=None,
    )

    clear_cache()
    turn1 = ask(
        messages=[{"role": "user", "content": _PROBE_T1_PROMPT}],
        enable_thinking=True,
        temperature=0.0,
        min_p=0.0,
        max_tokens=200,
        seed=seed,
        preserve_thinking=preserve_thinking,
        thinking_prefix=thinking_prefix,
    )
    asst_msg: dict[str, Any] = {"role": "assistant", "content": turn1.get("reply") or ""}
    if turn1.get("thinking"):
        asst_msg["reasoning_content"] = turn1["thinking"]
    turn2 = ask(
        messages=[
            {"role": "user", "content": _PROBE_T1_PROMPT},
            asst_msg,
            {"role": "user", "content": _PROBE_T2_PROMPT},
        ],
        enable_thinking=True,
        temperature=0.0,
        min_p=0.0,
        max_tokens=200,
        seed=seed,
        preserve_thinking=preserve_thinking,
        thinking_prefix=thinking_prefix,
    )

    creative: list[dict[str, Any]] = []
    if ask_batch is not None and 2 <= samples <= 8 and not think_samples:
        clear_cache()
        creative = ask_batch(
            messages=[{"role": "user", "content": _PROBE_CREATIVE_PROMPT}],
            samples=samples,
            enable_thinking=False,
            temperature=temperature,
            min_p=min_p,
            max_tokens=160,
            seed=seed,
            preserve_thinking=preserve_thinking,
            extra_params=extra_params,
        )
    else:
        for idx in range(samples):
            clear_cache()
            creative_kwargs: dict[str, Any] = {
                "messages": [{"role": "user", "content": _PROBE_CREATIVE_PROMPT}],
                "enable_thinking": think_samples,
                "temperature": temperature,
                "min_p": min_p,
                "max_tokens": 160,
                "seed": (seed + idx) if seed is not None else None,
                "preserve_thinking": preserve_thinking,
                "thinking_prefix": thinking_prefix if think_samples else None,
            }
            if extra_params:
                creative_kwargs["extra_params"] = dict(extra_params)
            creative.append(ask(**creative_kwargs))

    vision_direct: Optional[dict[str, Any]] = None
    vision_repeat: Optional[dict[str, Any]] = None
    if vision:
        img_b64 = _synthetic_probe_image_b64()
        clear_cache()
        vision_direct = ask(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_b64", "media_type": "image/png", "data": img_b64},
                        {"type": "text", "text": _PROBE_VISION_PROMPT},
                    ],
                }
            ],
            enable_thinking=False,
            temperature=0.0,
            min_p=0.0,
            max_tokens=64,
            seed=seed,
            preserve_thinking=preserve_thinking,
            thinking_prefix=None,
        )
        vision_repeat = ask(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_b64", "media_type": "image/png", "data": img_b64},
                        {"type": "text", "text": _PROBE_VISION_FOLLOWUP},
                    ],
                }
            ],
            enable_thinking=False,
            temperature=0.0,
            min_p=0.0,
            max_tokens=48,
            seed=seed,
            preserve_thinking=preserve_thinking,
            thinking_prefix=None,
        )

    return _summarize_probe_variant(
        variant_name,
        direct,
        turn1,
        turn2,
        creative,
        vision=vision_direct,
        vision_repeat=vision_repeat,
    )


def _probe_inproc(args: argparse.Namespace) -> list[dict[str, Any]]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _inproc import load_provider, resolve_config
    from heylook_llm.chat_template_files import model_directory, template_sources
    from heylook_llm.config import ChatRequest
    from heylook_llm.providers.common.template_info import (
        install_chat_template,
        sync_template_info_body,
    )
    from heylook_llm.reasoning_parser import parse_reasoning, parser_factory_for
    from heylook_llm.tool_calling import infer_tool_parser_name

    provider_name, cfg = resolve_config(args.model)
    if provider_name != "mlx":
        raise SystemExit(
            f"{args.model} uses provider={provider_name!r}; pass --server URL for GGUF models."
        )
    model_path = str(cfg.get("model_path") or "")
    model_dir = model_directory(model_path)
    sources = template_sources(args.model, provider_name, cfg, None)
    vendor_body = next(
        (
            s["template"]
            for s in sources
            if s.get("provenance") not in ("heylook override", "heylook variant", "bundled variant")
        ),
        None,
    )
    variants = _resolve_probe_variants(model_dir, provider_name, model_path, args.variants, vendor_body)

    provider, _pname, on_worker = load_provider(args.model)
    on_worker(provider.load_model)

    def swap_template(body: Optional[str]) -> None:
        if body is None:
            return

        def _apply():
            provider._template_info = sync_template_info_body(provider._template_info, body)
            install_chat_template(
                provider.get_tokenizer(),
                provider._template_info,
                force=True,
                processor=provider.processor,
            )
            provider.loaded_chat_template = body
            provider._tool_parser_name = infer_tool_parser_name(body)
            provider._compile_strategies()
            provider.clear_cache()

        on_worker(_apply)

    def clear_cache() -> None:
        for _ in range(40):
            if on_worker(provider.clear_cache):
                return
            time.sleep(0.05)

    def ask(
        *,
        messages: list[dict[str, Any]],
        enable_thinking: bool,
        temperature: float,
        min_p: float,
        max_tokens: int,
        seed: Optional[int],
        preserve_thinking: Optional[bool],
        thinking_prefix: Optional[str] = None,
        extra_params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        inproc_msgs: list[dict[str, Any]] = [{"role": "system", "content": _PROBE_SYSTEM}]
        for m in messages:
            content = m.get("content")
            if isinstance(content, list):
                parts = []
                for p in content:
                    if p.get("type") == "image_b64":
                        mt = p.get("media_type") or "image/png"
                        parts.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{p['data']}"}})
                    else:
                        parts.append(p)
                inproc_msgs.append({**m, "content": parts})
            else:
                inproc_msgs.append(m)
        payload: dict[str, Any] = {
            "model": args.model,
            "messages": inproc_msgs,
            "enable_thinking": enable_thinking,
            "temperature": temperature,
            "min_p": min_p,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if preserve_thinking is not None:
            payload["preserve_thinking"] = preserve_thinking
        if thinking_prefix and enable_thinking:
            payload["thinking_prefix"] = thinking_prefix
        if extra_params:
            payload.update(extra_params)
        req = ChatRequest.model_validate(payload)

        def _go():
            raw_text = ""
            finish_reason = None
            prompt_tokens = None
            gen_tokens = None
            cache = None
            for chunk in provider.create_chat_completion(req):
                raw_text += chunk.text or ""
                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason
                if chunk.prompt_tokens:
                    prompt_tokens = chunk.prompt_tokens
                if chunk.generation_tokens:
                    gen_tokens = chunk.generation_tokens
                if chunk.cache is not None:
                    cache = chunk.cache.to_wire()
            reply, thinking = parse_reasoning(raw_text, parser_factory_for(provider, req)())
            return {
                "reply": reply,
                "thinking": thinking,
                "raw": raw_text,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "generation_tokens": gen_tokens,
                "cache": cache,
            }

        return on_worker(_go)

    def ask_batch(
        *,
        messages: list[dict[str, Any]],
        samples: int,
        enable_thinking: bool,
        temperature: float,
        min_p: float,
        max_tokens: int,
        seed: Optional[int],
        preserve_thinking: Optional[bool],
        extra_params: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": args.model,
            "messages": [{"role": "system", "content": _PROBE_SYSTEM}, *messages],
            "enable_thinking": enable_thinking,
            "temperature": temperature,
            "min_p": min_p,
            "max_tokens": max_tokens,
        }
        if preserve_thinking is not None:
            payload["preserve_thinking"] = preserve_thinking
        if extra_params:
            payload.update(extra_params)
        req = ChatRequest.model_validate(payload)
        overrides: list[dict[str, Any]] = [
            {"seed": seed + idx} if seed is not None else {} for idx in range(samples)
        ]

        def _go():
            texts = [""] * samples
            finishes: list[Optional[str]] = [None] * samples
            prompt_tokens = None
            gen_tokens: list[Optional[int]] = [None] * samples
            cache = None
            for chunk in provider.create_branch_completion(req, overrides):
                bi = chunk.branch_index
                texts[bi] += chunk.text or ""
                if chunk.finish_reason is not None:
                    finishes[bi] = chunk.finish_reason
                if chunk.prompt_tokens:
                    prompt_tokens = chunk.prompt_tokens
                if chunk.generation_tokens:
                    gen_tokens[bi] = chunk.generation_tokens
                if chunk.cache is not None:
                    cache = chunk.cache.to_wire()
            out = []
            for bi in range(samples):
                reply, thinking = parse_reasoning(texts[bi], parser_factory_for(provider, req)())
                out.append(
                    {
                        "reply": reply,
                        "thinking": thinking,
                        "raw": texts[bi],
                        "finish_reason": finishes[bi],
                        "prompt_tokens": prompt_tokens,
                        "generation_tokens": gen_tokens[bi],
                        "cache": cache,
                    }
                )
            return out

        return on_worker(_go)

    results: list[dict[str, Any]] = []
    try:
        for name, body in variants:
            print(f"[probe/inproc] {args.model} :: {name}", file=sys.stderr)
            swap_template(body)
            results.append(
                _run_probe_suite(
                    name,
                    ask,
                    clear_cache,
                    samples=args.samples,
                    temperature=args.temp,
                    min_p=args.min_p,
                    seed=args.seed,
                    think_samples=args.think_samples,
                    preserve_thinking=args.preserve_thinking,
                    vision=bool(args.vision),
                    thinking_prefix=args.thinking_prefix,
                    extra_params=args.params,
                    ask_batch=(
                        ask_batch
                        if hasattr(provider, "create_branch_completion")
                        else None
                    ),
                )
            )
    finally:
        on_worker(lambda: provider.unload(drain=False))
    return results


def _probe_http(args: argparse.Namespace) -> list[dict[str, Any]]:
    from heylook_llm.auth import client_auth_headers

    base = args.server.rstrip("/")
    headers = {"Content-Type": "application/json", **client_auth_headers()}
    enc_id = urllib.parse.quote(args.model, safe="")

    def _http(method: str, path: str, body: Optional[dict] = None) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.loads(resp.read().decode("utf-8"))

    tmpl_view = _http("GET", f"/v1/admin/models/{enc_id}/chat-template")
    sources = tmpl_view.get("sources") or []
    vendor_body = next(
        (
            s.get("template")
            for s in sources
            if s.get("provenance") not in ("heylook override", "heylook variant", "bundled variant")
        ),
        None,
    )
    by_short: dict[str, str] = {}
    for s in sources:
        src = str(s.get("source") or "")
        if src.startswith("library: ") and "/" in src:
            by_short[src.split("/", 1)[1]] = s.get("template") or ""

    if not args.swap:
        variants: list[tuple[str, Optional[str]]] = [("current", None)]
    else:
        raw_list = [x.strip() for x in (args.variants or "").split(",") if x.strip()]
        if not raw_list:
            variants = []
            if vendor_body:
                variants.append(("vendor", vendor_body))
            for k, v in by_short.items():
                variants.append((k, v))
            if not variants:
                variants = [("current", None)]
        else:
            variants = []
            for raw in raw_list:
                if raw == "current":
                    variants.append(("current", None))
                elif raw == "vendor":
                    if not vendor_body:
                        raise SystemExit("Server reported no vendor/embedded template to swap to.")
                    variants.append(("vendor", vendor_body))
                elif raw in by_short:
                    variants.append((raw, by_short[raw]))
                else:
                    p = resolve_bundled_variant(raw)
                    if p is not None:
                        variants.append((raw, p.read_text(encoding="utf-8")))
                    else:
                        raise SystemExit(f"Unknown variant {raw!r} for --server --swap.")

    orig_override_present = bool(tmpl_view.get("override_present"))
    orig_override_body = tmpl_view.get("override_template")

    def clear_cache() -> None:
        try:
            _http("POST", "/v1/cache/clear", {"model": args.model})
        except urllib.error.HTTPError:
            pass

    def ask(
        *,
        messages: list[dict[str, Any]],
        enable_thinking: bool,
        temperature: float,
        min_p: float,
        max_tokens: int,
        seed: Optional[int],
        preserve_thinking: Optional[bool],
        thinking_prefix: Optional[str] = None,
        extra_params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        wire_msgs: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "assistant" and m.get("reasoning_content"):
                blocks = [
                    {"type": "thinking", "thinking": m["reasoning_content"]},
                    {"type": "text", "text": m.get("content") or ""},
                ]
                wire_msgs.append({"role": "assistant", "content": blocks})
            elif isinstance(m.get("content"), list):
                blocks = []
                for p in m["content"]:
                    if p.get("type") == "image_b64":
                        blocks.append({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": p.get("media_type") or "image/png",
                                "data": p["data"],
                            },
                        })
                    else:
                        blocks.append(p)
                wire_msgs.append({"role": m["role"], "content": blocks})
            else:
                wire_msgs.append({"role": m["role"], "content": m.get("content") or ""})
        thinking_obj: dict[str, Any] = {"type": "enabled"} if enable_thinking else {"type": "disabled"}
        if thinking_prefix and enable_thinking:
            thinking_obj["prefix"] = thinking_prefix
        payload: dict[str, Any] = {
            "model": args.model,
            "system": _PROBE_SYSTEM,
            "messages": wire_msgs,
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "min_p": min_p,
            "thinking": thinking_obj,
        }
        if seed is not None:
            payload["seed"] = seed
        if preserve_thinking is not None:
            payload["preserve_thinking"] = preserve_thinking
        if extra_params:
            payload.update(extra_params)
        resp = _http("POST", "/v1/messages", payload)
        blocks = resp.get("content") or []
        reply = "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")
        thinking = "".join(b.get("thinking") or "" for b in blocks if b.get("type") == "thinking") or None
        usage = resp.get("usage") or {}
        perf = resp.get("performance") or {}
        stop_reason = resp.get("stop_reason")
        finish_reason = "length" if stop_reason == "max_tokens" else "stop"
        return {
            "reply": reply,
            "thinking": thinking,
            "finish_reason": finish_reason,
            "prompt_tokens": usage.get("input_tokens"),
            "generation_tokens": usage.get("output_tokens"),
            "cache": perf.get("cache"),
        }

    swapped = False
    results: list[dict[str, Any]] = []
    try:
        for name, body in variants:
            if args.swap and body is not None:
                print(f"[probe/http] installing {name} + reloading {args.model}...", file=sys.stderr)
                _http("PUT", f"/v1/admin/models/{enc_id}/chat-template", {"template": body})
                swapped = True
                _http("POST", f"/v1/admin/models/{enc_id}/reload?warm=false", {})
            print(f"[probe/http] {args.model} :: {name}", file=sys.stderr)
            results.append(
                _run_probe_suite(
                    name,
                    ask,
                    clear_cache,
                    samples=args.samples,
                    temperature=args.temp,
                    min_p=args.min_p,
                    seed=args.seed,
                    think_samples=args.think_samples,
                    preserve_thinking=args.preserve_thinking,
                    vision=bool(args.vision),
                    thinking_prefix=args.thinking_prefix,
                    extra_params=args.params,
                )
            )
    finally:
        if swapped:
            print(f"[probe/http] restoring original template on {args.model}...", file=sys.stderr)
            try:
                if orig_override_present and orig_override_body:
                    _http("PUT", f"/v1/admin/models/{enc_id}/chat-template", {"template": orig_override_body})
                else:
                    _http("DELETE", f"/v1/admin/models/{enc_id}/chat-template")
                _http("POST", f"/v1/admin/models/{enc_id}/reload?warm=false", {})
            except Exception as exc:
                print(f"WARNING: failed to restore original template: {exc}", file=sys.stderr)
    return results


def cmd_probe(args: argparse.Namespace) -> int:
    results = _probe_http(args) if args.server else _probe_inproc(args)
    print(_format_probe_table(results))
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved full transcripts -> {out_path}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="Regenerate bundled .jinja files and README.md")
    p_check = sub.add_parser("check", help="Check drift, validators, parser, and optional tokenizers")
    p_check.add_argument("--model-dir", action="append", default=[], metavar="FAMILY=DIR")
    sub.add_parser("list", help="List bundled families and variants")
    p_inst = sub.add_parser("install", help="Validate and install a variant as chat_template.heylook.jinja")
    p_inst.add_argument("model_dir")
    p_inst.add_argument("variant", help="e.g. muse_glimmer_1_5/01-clean-toggle")
    p_inst.add_argument("--provider", choices=("mlx", "gguf"), default="mlx")
    p_probe = sub.add_parser(
        "probe",
        help="Live OOD safety + creative diversity probe across template variants",
    )
    p_probe.add_argument("--model", required=True, help="Served model ID")
    p_probe.add_argument("--server", help="Probe a running server over HTTP (required for gguf)")
    p_probe.add_argument(
        "--swap",
        action="store_true",
        help="With --server: swap + reload each variant and restore the original override afterward",
    )
    p_probe.add_argument(
        "--variants",
        help="Comma-separated list (e.g. vendor,01-clean-creative,04-bare-direct or current)",
    )
    p_probe.add_argument("--samples", type=int, default=3, help="Creative diversity samples per variant")
    p_probe.add_argument("--temp", type=float, default=1.0, help="Creative sample temperature")
    p_probe.add_argument("--min-p", type=float, default=0.06, help="Creative sample min_p")
    p_probe.add_argument("--seed", type=int, default=None, help="Optional base RNG seed")
    p_probe.add_argument(
        "--think-samples",
        action="store_true",
        help="Enable thinking during the creative diversity burst (default: off)",
    )
    p_probe.add_argument(
        "--preserve-thinking",
        choices=("true", "false"),
        default=None,
        help="Explicitly override preserve_thinking on probe requests",
    )
    p_probe.add_argument(
        "--vision",
        action="store_true",
        help="Run single-turn [image, strict instruction] compliance + repeat ViT reuse probe",
    )
    p_probe.add_argument(
        "--thinking-prefix",
        default=None,
        help="Optional thinking.prefix text injected on thinking-enabled probe turns",
    )
    p_probe.add_argument(
        "--params",
        default=None,
        help="Optional JSON object of extra sampler params merged into creative sample requests",
    )
    p_probe.add_argument("--out", help="Write full JSON transcripts and metrics to this path")
    args = parser.parse_args(argv)
    if args.cmd == "build":
        return cmd_build()
    if args.cmd == "check":
        return cmd_check(args.model_dir)
    if args.cmd == "list":
        return cmd_list()
    if args.cmd == "install":
        return cmd_install(args.model_dir, args.variant, args.provider)
    if args.cmd == "probe":
        if args.preserve_thinking is not None:
            args.preserve_thinking = args.preserve_thinking == "true"
        if args.params is not None:
            parsed_params = json.loads(args.params)
            if not isinstance(parsed_params, dict):
                raise SystemExit("--params must be a JSON object")
            args.params = parsed_params
        return cmd_probe(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
