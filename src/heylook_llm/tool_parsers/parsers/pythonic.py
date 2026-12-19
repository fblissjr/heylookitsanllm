"""Tool parser for Pythonic function call formats (`<|tool_call_start|>[fn(k="v")]<|tool_call_end|>`)."""

import ast
import re
from typing import Any


def _parse_keyword_arguments(arguments_text: str) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    position = 0

    while position < len(arguments_text):
        keyword = re.match(r"\s*([A-Za-z_]\w*)\s*=", arguments_text[position:])
        if keyword is None:
            raise ValueError("Tool calls must use keyword arguments.")

        key = keyword.group(1)
        if key in arguments:
            raise ValueError(f"Duplicate tool argument: {key!r}.")

        value_start = position + keyword.end()
        value_end = _find_argument_end(arguments_text, value_start)
        value_text = arguments_text[value_start:value_end].strip()
        if not value_text:
            raise ValueError(f"Tool argument {key!r} is missing a value.")

        try:
            value = ast.literal_eval(value_text)
        except (ValueError, TypeError, SyntaxError) as exc:
            if (
                len(value_text) >= 2
                and value_text[0] in {'"', "'"}
                and value_text[-1] == value_text[0]
            ):
                value = value_text[1:-1]
            else:
                raise ValueError(
                    f"Tool argument {key!r} must be a literal value."
                ) from exc

        arguments[key] = value
        position = value_end
        if position < len(arguments_text):
            position += 1

    return arguments


def _find_argument_end(text: str, start: int) -> int:
    quote = None
    escaped = False
    nesting = 0

    for index in range(start, len(text)):
        character = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
            continue

        if character in {'"', "'"}:
            quote = character
        elif character in "([{":
            nesting += 1
        elif character in ")]}":
            nesting -= 1
            if nesting < 0:
                raise ValueError("Invalid Pythonic tool call.")
        elif character == "," and nesting == 0:
            remainder = text[index + 1 :]
            if re.match(r"\s*[A-Za-z_]\w*\s*=", remainder):
                return index

    if quote is not None or nesting != 0:
        raise ValueError("Invalid Pythonic tool call.")
    return len(text)


class _JSONLiterals(ast.NodeTransformer):
    """Map JSON true/false/null literals to Python constants inside AST arguments."""

    _values = {"true": True, "false": False, "null": None}

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id not in self._values:
            return node
        return ast.copy_location(ast.Constant(self._values[node.id]), node)


def _function_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parent = _function_name(func.value)
        return f"{parent}.{func.attr}" if parent else func.attr
    return None


def _strip_list_markers(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith(tool_list_start):
        stripped = stripped[len(tool_list_start) :]
    if stripped.endswith(tool_list_end):
        stripped = stripped[: -len(tool_list_end)]
    return stripped.strip()


def _parse_tolerant_tool_call(text: str) -> dict[str, Any]:
    match = re.fullmatch(
        r"\s*\[\s*([A-Za-z_][\w.]*)\s*\((.*)\)\s*\]\s*",
        _strip_list_markers(text),
        re.DOTALL,
    )
    if match is None:
        raise ValueError("Invalid Pythonic tool call.")

    return {
        "name": match.group(1),
        "arguments": _parse_keyword_arguments(match.group(2)),
    }


def _parse_call(call: ast.expr) -> dict[str, Any]:
    if not isinstance(call, ast.Call):
        raise TypeError("Expected a named function call.")
    func_name = _function_name(call.func)
    if func_name is None:
        raise TypeError("Expected a named function call.")
    if call.args:
        raise ValueError("Tool calls must use keyword arguments.")

    arguments = {}
    for keyword in call.keywords:
        if keyword.arg is None:
            raise ValueError("Tool calls do not support unpacked arguments.")
        if keyword.arg in arguments:
            raise ValueError(f"Duplicate tool argument: {keyword.arg!r}.")
        try:
            arguments[keyword.arg] = ast.literal_eval(
                _JSONLiterals().visit(keyword.value)
            )
        except (ValueError, TypeError, SyntaxError) as exc:
            raise ValueError(
                f"Tool argument {keyword.arg!r} must be a literal value."
            ) from exc

    return {"name": func_name, "arguments": arguments}


def parse_tool_call(text: str, tools: Any | None = None):
    cleaned = _strip_list_markers(text)
    try:
        expression = ast.parse(cleaned, mode="eval").body
    except SyntaxError as exc:
        try:
            return _parse_tolerant_tool_call(cleaned)
        except ValueError as fallback_exc:
            raise fallback_exc from exc

    if not isinstance(expression, ast.List) or not expression.elts:
        raise ValueError("Expected one or more tool calls inside a list.")

    calls = [_parse_call(call) for call in expression.elts]
    return calls[0] if len(calls) == 1 else calls


tool_call_start = "<|tool_call_start|>"
tool_call_end = "<|tool_call_end|>"
tool_list_start = "<|tool_list_start|>"
tool_list_end = "<|tool_list_end|>"
tool_call_markers = (
    (tool_call_start, tool_call_end),
    (tool_list_start, tool_list_end),
)
