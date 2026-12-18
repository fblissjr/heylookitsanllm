"""Canonical Tekken v15 chat template for Mistral 5 (NemoChonk).

Pure Python (zero MLX imports) so ``template_info.py`` and capability probes
can inspect ``[THINK]``/``[/THINK]``, ``[TOOL_CALLS]``/``[ARGS]``, and
``reasoning_effort`` (``low`` / ``high`` / ``max``) without importing MLX.
"""

from __future__ import annotations

# Tekken v15 places model settings after the system turn, before the first
# instruction. The image processor expands each [IMG] into a patch grid.
MISTRAL5_CHAT_TEMPLATE = """
{%- macro content(parts) -%}
    {%- if parts is string -%}{{ parts }}
    {%- else -%}
        {%- for part in parts -%}
            {%- if part.type in ['image', 'image_url', 'input_image'] -%}[IMG]
            {%- elif part.type in ['text', 'input_text'] -%}{{ part.text }}
            {%- elif part.type == 'thinking' -%}[THINK]{{ part.thinking }}[/THINK]
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{{- bos_token -}}
{%- if messages[0].role == 'system' -%}
    [SYSTEM_PROMPT]{{ content(messages[0].content) }}[/SYSTEM_PROMPT]
    {%- set messages = messages[1:] -%}
{%- endif -%}
{%- if tools -%}
    {%- set available = namespace(items=[]) -%}
    {%- for tool in tools -%}
        {%- set f = tool.function -%}
        {%- set spec = dict(name=f.name, description=f.description or '', parameters=f.parameters or {}) -%}
        {%- set available.items = available.items + [dict(type='function', function=spec)] -%}
    {%- endfor -%}
    [AVAILABLE_TOOLS]{{ available.items | tojson }}[/AVAILABLE_TOOLS]
{%- endif -%}
{%- set effort = reasoning_effort or 'high' -%}
{%- if effort not in ['low', 'high', 'max'] -%}
    {{ raise_exception('reasoning_effort must be low, high or max') }}
{%- endif -%}
[MODEL_SETTINGS]{"reasoning_effort": "{{ effort }}"}[/MODEL_SETTINGS]
{%- for message in messages -%}
    {%- if message.role == 'user' -%}
        [INST]{{ content(message.content) }}[/INST]
    {%- elif message.role == 'assistant' -%}
        {{ content(message.content or '') }}
        {%- for call in message.tool_calls or [] -%}
            {%- set args = call.function.arguments -%}
            [TOOL_CALLS]{{ call.function.name }}[ARGS]{{ args if args is string else args | tojson }}
        {%- endfor -%}
        {{ eos_token }}
    {%- elif message.role == 'tool' -%}
        [TOOL_RESULTS]{{ content(message.content) }}[/TOOL_RESULTS]
    {%- else -%}
        {{ raise_exception('Unsupported Mistral 5 message role: ' + message.role) }}
    {%- endif -%}
{%- endfor -%}
"""
