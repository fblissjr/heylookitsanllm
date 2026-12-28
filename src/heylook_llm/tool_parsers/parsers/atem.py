"""Parse ATEM tool calls emitted by Muse models."""

import json
import re

tool_call_start = "<atem:function_calls>"
tool_call_end = "</atem:function_calls>"

_INVOKE_PATTERN = re.compile(
    r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">(?P<body>.*?)' r"</atem:invoke>",
    re.DOTALL,
)
_PARAMETER_PATTERN = re.compile(
    r'<atem:parameter\b[^>]*?\bname="(?P<name>[^"]+)"[^>]*?>'
    r"(?P<value>.*?)</atem:parameter>",
    re.DOTALL,
)


def _parse_value(value: str):
    """Parse JSON values while preserving ATEM's unquoted string form."""
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value


def _registered_tool_names(tools) -> set[str]:
    names: set[str] = set()
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _normalize_tool_name(name: str, registered: set[str]) -> str:
    if not registered or name in registered:
        return name
    head, sep, tail = name.partition(".")
    if not sep:
        return name
    if head == "functions" and tail in registered:
        return tail
    if head in registered and tail in ("", head):
        return head
    return name


def parse_tool_call(text: str, tools=None):
    """Return one or more ATEM invocations in the common parser shape."""
    registered = _registered_tool_names(tools)
    calls = []
    for invoke in _INVOKE_PATTERN.finditer(text):
        arguments = {
            parameter.group("name"): _parse_value(parameter.group("value"))
            for parameter in _PARAMETER_PATTERN.finditer(invoke.group("body"))
        }
        name = _normalize_tool_name(invoke.group("name").strip(), registered)
        calls.append({"name": name, "arguments": arguments})

    if not calls:
        raise ValueError("No ATEM function invocation found.")
    return calls[0] if len(calls) == 1 else calls
