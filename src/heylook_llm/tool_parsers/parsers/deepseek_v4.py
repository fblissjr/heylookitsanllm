"""DeepSeek-V4 DSML tool calls."""

import ast
import json
import re
from typing import Any, List, Optional

DSML = "｜DSML｜"

tool_call_start = f"<{DSML}tool_calls>"
tool_call_end = f"</{DSML}tool_calls>"

_INVOKE_RE = re.compile(
    rf'<{DSML}invoke\s+name="([^"]+)"\s*>(.*?)</{DSML}invoke>', re.DOTALL
)
_PARAMETER_RE = re.compile(
    rf'<{DSML}parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>'
    rf"(.*?)</{DSML}parameter>",
    re.DOTALL,
)


def _decode_value(value: str, is_string: Optional[str]) -> Any:
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    if is_string == "true":
        return value
    try:
        return json.loads(value)
    except ValueError:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value


def parse_tool_call(text: str, tools: Any = None) -> List[dict]:
    calls = []
    for name, body in _INVOKE_RE.findall(text):
        arguments = {}
        for key, is_string, value in _PARAMETER_RE.findall(body):
            if key in arguments:
                raise ValueError(f"Duplicate DSML parameter: {key!r}")
            arguments[key] = _decode_value(value, is_string)
        calls.append(dict(name=name, arguments=arguments))
    if not calls:
        raise ValueError("No DSML tool invocation found.")
    return calls
