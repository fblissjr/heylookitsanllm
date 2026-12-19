"""Parse Mistral `[TOOL_CALLS]` v11 (`name[ARGS]{json}`) and classic JSON array calls."""

import json
import re
from typing import Any

_tool_call_regex = re.compile(r"\s*(\w+)\[ARGS\]\s*(\{.*\})", re.DOTALL)

tool_call_start = "[TOOL_CALLS]"
tool_call_end = ""


def parse_tool_call(text: str, tools: Any | None = None):
    match = _tool_call_regex.search(text)
    if match is not None:
        return dict(name=match.group(1), arguments=json.loads(match.group(2)))

    try:
        parsed = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse tool call from: {text}") from exc

    calls = parsed if isinstance(parsed, list) else [parsed]
    if calls and all(isinstance(c, dict) and "name" in c for c in calls):
        return [dict(name=c["name"], arguments=c.get("arguments", {})) for c in calls]
    raise ValueError(f"Could not parse tool call from: {text}")
