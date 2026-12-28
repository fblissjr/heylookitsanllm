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


def _parse_value(value: str, param_schema=None, root_schema=None):
    """Parse JSON values using schema when present while preserving ATEM's unquoted string form."""
    from heylook_llm.tool_calling import SchemaParamCodec

    if root_schema is not None:
        return SchemaParamCodec.parse_param_value(value, param_schema, root_schema)
    try:
        return json.loads(
            value,
            parse_float=SchemaParamCodec.parse_finite_float,
            parse_constant=SchemaParamCodec.parse_finite_float,
        )
    except (json.JSONDecodeError, ValueError, TypeError):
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
    from heylook_llm.tool_calling import SchemaParamCodec

    registered = _registered_tool_names(tools)
    calls = []
    for invoke in _INVOKE_PATTERN.finditer(text):
        name = _normalize_tool_name(invoke.group("name").strip(), registered)
        fn = SchemaParamCodec.find_function(name, tools) if tools else None
        raw_params = fn.get("parameters") if isinstance(fn, dict) else None
        root_schema = raw_params if isinstance(raw_params, dict) else None
        props = SchemaParamCodec.schema_properties(root_schema) if root_schema is not None else {}
        arguments = {
            parameter.group("name"): _parse_value(
                parameter.group("value"),
                props.get(parameter.group("name")) if root_schema is not None else None,
                root_schema,
            )
            for parameter in _PARAMETER_PATTERN.finditer(invoke.group("body"))
        }
        calls.append({"name": name, "arguments": arguments})

    if not calls:
        raise ValueError("No ATEM function invocation found.")
    return calls[0] if len(calls) == 1 else calls
