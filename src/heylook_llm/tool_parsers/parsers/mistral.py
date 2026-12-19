"""Parse Mistral `[TOOL_CALLS]` v11 (`name[ARGS]{json}`) and classic JSON array calls."""

import json
import re
from typing import Any

# Matches a "name[ARGS]" header, ending where the JSON arguments start.
_tool_call_header_regex = re.compile(r"([\w-]+)\s*\[ARGS\]\s*")

tool_call_start = "[TOOL_CALLS]"
tool_call_end = ""


def _parse_json_calls(text: str) -> list[dict[str, Any]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    calls: list[dict[str, Any]] = []
    for call in payload:
        name = call.get("name") if isinstance(call, dict) else None
        arguments = call.get("arguments", {}) if isinstance(call, dict) else None
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = None
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError(f"Could not parse tool call from: {text}")
        parsed = dict(name=name, arguments=arguments)
        if isinstance(call.get("id"), str):
            parsed["id"] = call["id"]
        calls.append(parsed)
    return calls


def _parse_header_calls(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    pos = 0
    while (match := _tool_call_header_regex.search(text, pos)) is not None:
        pos = match.end()
        try:
            arguments, pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Could not parse tool call from: {text}") from exc
        calls.append(dict(name=match.group(1), arguments=arguments))
    return calls


def parse_tool_call(text: str, tools: Any | None = None):
    stripped = text.strip()
    header_calls = _parse_header_calls(stripped)
    if header_calls:
        return header_calls[0] if len(header_calls) == 1 else header_calls

    json_calls = _parse_json_calls(stripped)
    if json_calls:
        return json_calls

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse tool call from: {text}") from exc
    if isinstance(parsed, dict) and "name" in parsed:
        out = dict(name=parsed["name"], arguments=parsed.get("arguments", {}))
        if isinstance(parsed.get("id"), str):
            out["id"] = parsed["id"]
        return [out]
    raise ValueError(f"Could not parse tool call from: {text}")
