# src/heylook_llm/tool_calling.py
"""Engine-neutral tool-calling helpers shared by schema, capabilities, and providers.

Kept strictly zero-MLX (pure Python stdlib) so capability probes, wire
converters, CLI, and unit tests run without importing MLX or Metal. At
generation time, MLXProvider delegates actual format parsing to
``mlx_vlm.tools`` (which owns the 16 model-family parsers), while GGUF
delegates to ``llama-server``'s native ``--jinja`` autoparser.
"""

from __future__ import annotations

import html
import json
import logging
import math
import re
import uuid
from typing import Any, Callable, Collection, NamedTuple, Optional, Sequence, Union

from heylook_llm import json_codec
from heylook_llm.providers.base import InvalidGenerationRequest

def _build_template_tool_specs() -> tuple[tuple[str, tuple[tuple[str, ...], ...]], ...]:
    from heylook_llm.tool_parsers.registry import SPECS

    qwen4_entry = (
        "qwen4",
        (
            ("<tool_call>\\n<function=", "Reasoning effort is set to "),
            ("<tool_call>\n<function=", "Reasoning effort is set to "),
            ("<tool_call>\\n<function={function-name}>",),
            ("<tool_call>\n<function={function-name}>",),
        ),
    )
    ordered: list[tuple[str, tuple[tuple[str, ...], ...]]] = []
    for spec in SPECS:
        if spec.name == "qwen3_coder":
            ordered.append(qwen4_entry)
        ordered.append((spec.name, spec.template_markers))
    return tuple(ordered)


_TEMPLATE_TOOL_SPECS = _build_template_tool_specs()


def _template_text(chat_template: Any) -> str:
    """Flatten str / dict / list multi-variant chat templates into searchable text."""
    if isinstance(chat_template, str):
        return chat_template
    if isinstance(chat_template, dict):
        return "\n".join(v for v in chat_template.values() if isinstance(v, str))
    if isinstance(chat_template, (list, tuple)):
        parts: list[str] = []
        for item in chat_template:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                tmpl = item.get("template")
                if isinstance(tmpl, str):
                    parts.append(tmpl)
        return "\n".join(parts)
    return ""


def infer_tool_parser_name(chat_template: Any) -> Optional[str]:
    """Return the tool-call format name for a chat template, or None.

    Pure-Python mirror of ``mlx_vlm.tools.registry._infer_tool_parser`` so
    capability discovery never forces an MLX import. Accepts str, dict, or
    list multi-variant templates.
    """
    text = _template_text(chat_template)
    if not text:
        return None
    for name, marker_groups in _TEMPLATE_TOOL_SPECS:
        if any(all(m in text for m in group) for group in marker_groups):
            return name
    return None


# Declared special tokens that belong to each tool-call wire format and must
# survive StripSpecials when a request passes ``tools`` so the downstream
# ToolCallStreamFilter / mlx_vlm.tools parser can see and consume them.
_TOOL_PRESERVE_TOKENS: dict[str, frozenset[str]] = {
    "ergo": frozenset({"<ctrl3>", "<ctrl4>"}),
    "gemma4": frozenset({"<|tool_call>", "<tool_call|>", '<|"|>'}),
    "cohere2_moe": frozenset({"<|START_ACTION|>", "<|END_ACTION|>"}),
    "deepseek_v4": frozenset({"<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"}),
    "harmony": frozenset({"<|call|>", "<|message|>", "<|channel|>"}),
    "pythonic": frozenset({
        "<|tool_call_start|>", "<|tool_call_end|>",
        "<|tool_list_start|>", "<|tool_list_end|>",
    }),
    "kimi_k2": frozenset({
        "<|tool_calls_section_begin|>", "<|tool_calls_section_end|>",
        "<|tool_call_begin|>", "<|tool_call_argument_begin|>", "<|tool_call_end|>",
    }),
    "mistral": frozenset({"[TOOL_CALLS]", "[ARGS]"}),
    # The whole message frame: mlx-vlm's inkling module starts a call at
    # <|message_model|> and ends it at <|end_message|>, and
    # reasoning_parser.MessageFrameParser hands a tool message on verbatim.
    "inkling": frozenset({"<|message_model|>", "<|content_invoke_tool_json|>", "<|end_message|>"}),
    "json_tools": frozenset({"<tool_call>", "</tool_call>"}),
    "qwen4": frozenset({"<tool_call>", "</tool_call>"}),
    "qwen3_coder": frozenset({"<tool_call>", "</tool_call>"}),
    "minimax_m2": frozenset({"<minimax:tool_call>", "</minimax:tool_call>"}),
    "minimax_m3": frozenset({"]<]minimax[>[<tool_call>", "]<]minimax[>[</tool_call>", "</tool_call>"}),
    "longcat": frozenset({"<longcat_tool_call>", "</longcat_tool_call>"}),
    "glm47": frozenset({
        "<tool_call>", "</tool_call>",
        "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
    }),
    "atem": frozenset({"<atem:function_calls>", "</atem:function_calls>"}),
}


def tool_preserve_tokens(parser_name: Optional[str]) -> frozenset[str]:
    """Special tokens that StripSpecials must preserve for ``parser_name``."""
    if not parser_name:
        return frozenset()
    return _TOOL_PRESERVE_TOKENS.get(parser_name, frozenset())


class ToolExitSpec(NamedTuple):
    """Tool-call open/close markers used to exit an unclosed ``<think>`` block."""

    open_marker: str
    close_marker: str
    head_kind: str

    def head_state(self, body: str) -> str:
        """Return ``'match'``, ``'pending'``, or ``'reject'`` for text right after ``open_marker``."""
        if self.head_kind == "xml_function":
            stripped = body.lstrip(" \t\r\n")
            if not stripped:
                return "pending"
            if stripped.startswith("<function="):
                return "match"
            if "<function=".startswith(stripped):
                return "pending"
            return "reject"
        if self.head_kind == "json_object":
            stripped = body.lstrip()
            if not stripped:
                return "pending"
            return "match" if stripped[0] in "{[" else "reject"
        stripped = body.lstrip()
        if not stripped:
            return "pending"
        return "reject" if stripped.startswith("</") else "match"


_TOOL_EXIT_SPECS: dict[str, ToolExitSpec] = {
    "qwen4": ToolExitSpec("<tool_call>", "</tool_call>", "xml_function"),
    "qwen3_coder": ToolExitSpec("<tool_call>", "</tool_call>", "xml_function"),
    "json_tools": ToolExitSpec("<tool_call>", "</tool_call>", "json_object"),
    "glm47": ToolExitSpec("<tool_call>", "</tool_call>", "non_empty"),
    "minimax_m2": ToolExitSpec("<minimax:tool_call>", "</minimax:tool_call>", "non_empty"),
    "longcat": ToolExitSpec("<longcat_tool_call>", "</longcat_tool_call>", "non_empty"),
}


def tool_exit_spec(parser_name: Optional[str]) -> Optional[ToolExitSpec]:
    """Return the unclosed-``<think>`` exit spec for ``parser_name``, or ``None``."""
    if not parser_name:
        return None
    return _TOOL_EXIT_SPECS.get(parser_name)


def anthropic_tools_to_openai(tools: Optional[Sequence[Any]]) -> Optional[list[dict[str, Any]]]:
    """Convert Anthropic ``ToolDefinition`` list to OpenAI function-tool dicts."""
    if not tools:
        return None
    out: list[dict[str, Any]] = []
    for tool in tools:
        d = tool.model_dump(exclude_none=True) if hasattr(tool, "model_dump") else dict(tool)
        fn: dict[str, Any] = {
            "name": d["name"],
            "parameters": d.get("input_schema") or {"type": "object", "properties": {}},
        }
        if d.get("description"):
            fn["description"] = d["description"]
        out.append({"type": "function", "function": fn})
    return out


def anthropic_tool_choice_to_openai(tool_choice: Any) -> Any:
    """Convert Anthropic ``tool_choice`` to OpenAI Chat Completions vocabulary."""
    if tool_choice is None:
        return None
    d = tool_choice.model_dump(exclude_none=True) if hasattr(tool_choice, "model_dump") else tool_choice
    if isinstance(d, str):
        return d
    if not isinstance(d, dict):
        return None
    kind = d.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool":
        name = d.get("name")
        if name:
            return {"type": "function", "function": {"name": name}}
    return None


def openai_tool_call_to_anthropic(call: dict[str, Any]) -> dict[str, Any]:
    """Convert one OpenAI-shaped tool_call dict into an Anthropic ``tool_use`` dict."""
    call_id = call.get("id") or f"toolu_{uuid.uuid4().hex[:16]}"
    if "function" in call and isinstance(call["function"], dict):
        fn = call["function"]
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments", {})
    else:
        name = str(call.get("name") or "").strip()
        raw_args = call.get("input", call.get("arguments", {}))

    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            parsed = {"_raw": raw_args}
    elif isinstance(raw_args, dict):
        parsed = raw_args
    else:
        parsed = {}

    if not isinstance(parsed, dict):
        parsed = {"value": parsed}

    return {
        "type": "tool_use",
        "id": str(call_id),
        "name": name,
        "input": parsed,
    }


def _canonicalize_json_value(value: Any) -> Any:
    """Recursively sort dict keys so replayed tool arguments preserve KV prefixes."""
    if isinstance(value, dict):
        return {k: _canonicalize_json_value(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_canonicalize_json_value(item) for item in value]
    return value


def normalize_tool_calls_for_jinja(tool_calls: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """Ensure ``tool_calls[].function.arguments`` are canonically sorted dicts for Jinja."""
    if not tool_calls:
        return tool_calls
    out: list[dict[str, Any]] = []
    for tc in tool_calls:
        tc_copy = dict(tc)
        fn = tc_copy.get("function")
        if isinstance(fn, dict):
            fn_copy = dict(fn)
            args = fn_copy.get("arguments", {})
            if isinstance(args, str):
                try:
                    parsed = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    parsed = {}
                fn_copy["arguments"] = _canonicalize_json_value(parsed)
            else:
                fn_copy["arguments"] = _canonicalize_json_value(args)
            tc_copy["function"] = fn_copy
        out.append(tc_copy)
    return out


def format_openai_tool_call(
    name: str,
    arguments: Any,
    index: int,
    *,
    call_id: Optional[str] = None,
) -> dict[str, Any]:
    """Canonical OpenAI-vocabulary ``tool_call`` dict encoded via ``json_codec``."""
    args_json = (
        arguments
        if isinstance(arguments, str)
        else json_codec.dumps(_canonicalize_json_value(arguments))
    )
    return {
        "id": call_id or f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "index": index,
        "function": {
            "name": name,
            "arguments": args_json,
        },
    }


def normalize_tool_calls_for_openai_wire(tool_calls: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """Ensure ``tool_calls[].function.arguments`` are canonical JSON strings for llama-server."""
    if not tool_calls:
        return tool_calls
    out: list[dict[str, Any]] = []
    for tc in tool_calls:
        tc_copy = dict(tc)
        fn = tc_copy.get("function")
        if isinstance(fn, dict):
            fn_copy = dict(fn)
            args = fn_copy.get("arguments", {})
            if not isinstance(args, str):
                fn_copy["arguments"] = json_codec.dumps(_canonicalize_json_value(args))
            else:
                try:
                    parsed = json.loads(args) if args.strip() else None
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    fn_copy["arguments"] = json_codec.dumps(_canonicalize_json_value(parsed))
            tc_copy["function"] = fn_copy
        out.append(tc_copy)
    return out


def validate_tool_choice(
    tools: Optional[Sequence[dict[str, Any]]],
    tool_choice: Any,
) -> Optional[list[dict[str, Any]]]:
    """Validate OpenAI-vocabulary ``tool_choice`` symmetrically across MLX and GGUF.

    Returns the effective tool subset (``None`` for ``tool_choice="none"`` or
    empty tools) or raises ``InvalidGenerationRequest`` (400).
    """
    available = list(tools or [])
    if tool_choice is None:
        return available or None
    if isinstance(tool_choice, str):
        if tool_choice == "none":
            return None
        if tool_choice == "auto":
            return available or None
        if tool_choice == "required":
            if not available:
                raise InvalidGenerationRequest(
                    "tool_choice 'any'/'required' requires at least one tool."
                )
            return available
        raise InvalidGenerationRequest(f"Invalid tool_choice: {tool_choice!r}")
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn = tool_choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name:
            raise InvalidGenerationRequest("Specific tool_choice requires function.name.")
        selected = [
            t for t in available
            if isinstance(t.get("function"), dict) and t["function"].get("name") == name
        ]
        if not selected:
            raise InvalidGenerationRequest(f"tool_choice references unknown tool {name!r}.")
        return selected
    raise InvalidGenerationRequest(f"Invalid tool_choice: {tool_choice!r}")


def validate_tools_request(
    model_id: str,
    template_body: Any,
    tools: Optional[Sequence[dict[str, Any]]],
    tool_choice: Any = None,
    *,
    template_caps: Optional[dict[str, Any]] = None,
    allow_caps_override: bool = False,
) -> Optional[str]:
    """Shared pre-generation tool support & ``tool_choice`` gate for MLX and GGUF.

    Returns the inferred parser name (or ``None`` when no tools are requested
    or when ``allow_caps_override`` trusts llama-server ``/props``). Raises
    ``InvalidGenerationRequest`` (HTTP 400) when the model template cannot
    serve tools or ``tool_choice`` is invalid.
    """
    if tool_choice is not None:
        validate_tool_choice(tools, tool_choice)
    if not tools:
        return None
    if isinstance(template_caps, dict) and template_caps.get("supports_tools") is False:
        raise InvalidGenerationRequest(
            f"Model '{model_id}' chat template does not support tool calling."
        )
    parser_name = infer_tool_parser_name(template_body)
    if parser_name is not None:
        return parser_name
    if allow_caps_override and isinstance(template_caps, dict) and template_caps.get("supports_tools") is True:
        return None
    if allow_caps_override and not _template_text(template_body):
        # Unit-test / degraded GGUF spawn where no template text was observable.
        return None
    raise InvalidGenerationRequest(
        f"Model '{model_id}' chat template does not support tool calling."
    )


def _with_tool_choice_instruction(messages: list[dict[str, Any]], instruction: str) -> list[dict[str, Any]]:
    copied = [dict(m) for m in messages]
    if copied and copied[0].get("role") == "system":
        sys_content = copied[0].get("content")
        if isinstance(sys_content, str):
            copied[0]["content"] = f"{sys_content}\n\n{instruction}".strip()
            return copied
        if isinstance(sys_content, list):
            copied[0]["content"] = [*sys_content, {"type": "text", "text": f"\n\n{instruction}"}]
            return copied
    copied.insert(0, {"role": "system", "content": instruction})
    return copied


def prepare_tool_choice_policy(
    messages: list[dict[str, Any]],
    tools: Optional[list[dict[str, Any]]],
    tool_choice: Any,
) -> tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]]]:
    """Enforce OpenAI-vocabulary ``tool_choice`` on MLX (mirrors mlx_vlm.tools.policy).

    Raises ``InvalidGenerationRequest`` (400) for invalid or mismatched choices.
    """
    selected = validate_tool_choice(tools, tool_choice)
    if tool_choice is None or tool_choice in ("none", "auto"):
        return messages, selected
    if tool_choice == "required":
        instruction = (
            "You must call one or more of the available functions to answer the "
            "user's request. Do not answer directly without calling a function."
        )
        return _with_tool_choice_instruction(messages, instruction), selected
    name = tool_choice["function"]["name"]
    instruction = (
        f"You must call the {name!r} function to answer the user's request. "
        "Do not call any other function and do not answer directly."
    )
    return _with_tool_choice_instruction(messages, instruction), selected


class ToolCallStreamFilter:
    """Buffers tool-call spans out of a token stream while streaming prose live.

    Once ``start_marker`` appears in the post-thinking stream, text is buffered
    until ``end_marker`` (or flush at EOF) and handed to ``extract_fn`` (which
    delegates to ``mlx_vlm.tools.extractor.process_tool_calls``). Thinking and
    non-tool prose stream with only ``len(start_marker) - 1`` chars of lookahead.
    """

    def __init__(
        self,
        start_marker: str,
        end_marker: str,
        extract_fn: Callable[[str], tuple[list[dict[str, Any]], str]],
    ):
        self.start_marker = start_marker
        self.end_marker = end_marker
        self.extract_fn = extract_fn
        self._hold = max(len(start_marker) - 1, 0)
        self._buf = ""
        self._in_tool = False
        self._prev_char = ""

    def feed(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        """Feed text; returns ``(safe_prose_to_emit, completed_tool_calls)``."""
        if not text:
            return "", []
        self._buf += text
        emit_parts: list[str] = []
        calls: list[dict[str, Any]] = []

        def _emit(chunk: str) -> None:
            if chunk:
                emit_parts.append(chunk)
                self._prev_char = chunk[-1]

        while self._buf:
            if not self._in_tool:
                idx = self._buf.find(self.start_marker)
                if idx >= 0:
                    before = self._buf[idx - 1] if idx > 0 else self._prev_char
                    if before in ("`", '"', "'"):
                        after_pos = idx + len(self.start_marker)
                        if after_pos >= len(self._buf):
                            if idx > 0:
                                _emit(self._buf[:idx])
                                self._buf = self._buf[idx:]
                            break
                        if self._buf[after_pos] == before:
                            _emit(self._buf[: after_pos + 1])
                            self._buf = self._buf[after_pos + 1 :]
                            continue
                    if idx > 0:
                        _emit(self._buf[:idx])
                    self._buf = self._buf[idx:]
                    self._in_tool = True
                    continue
                if self._hold and len(self._buf) > self._hold:
                    cut = len(self._buf) - self._hold
                    _emit(self._buf[:cut])
                    self._buf = self._buf[cut:]
                elif not self._hold:
                    _emit(self._buf)
                    self._buf = ""
                break
            else:
                if not self.end_marker:
                    # Line-delimited end marker: wait for newline or EOF.
                    nl = self._buf.find("\n", len(self.start_marker))
                    if nl < 0:
                        break
                    span = self._buf[: nl + 1]
                    self._buf = self._buf[nl + 1 :]
                else:
                    end_idx = self._buf.find(self.end_marker, len(self.start_marker))
                    if end_idx < 0:
                        break
                    span_end = end_idx + len(self.end_marker)
                    span = self._buf[:span_end]
                    self._buf = self._buf[span_end:]
                parsed_calls, rem = self.extract_fn(span)
                if parsed_calls:
                    calls.extend(parsed_calls)
                elif rem:
                    _emit(rem)
                self._in_tool = False

        return "".join(emit_parts), calls

    def flush(self) -> tuple[str, list[dict[str, Any]]]:
        """Flush buffered tail at end of generation."""
        if not self._buf:
            return "", []
        tail = self._buf
        self._buf = ""
        if self._in_tool or self.start_marker in tail:
            self._in_tool = False
            parsed_calls, rem = self.extract_fn(tail)
            if parsed_calls:
                return rem, parsed_calls
            return tail, []
        return tail, []


# ── Qwen4 XML tool-call parser (line-anchored, schema-aware, zero-MLX) ──────
# Mirrors SGLang's Qwen4Detector / checkpoint encoding_qwen4.py grammar:
#   <tool_call>
#   <function=NAME>
#   <parameter=KEY>
#   VALUE
#   </parameter>
#   </function>
#   </tool_call>
# Markers count only on their own line, avoiding premature splits when code or
# text parameter values contain literal XML tags, and avoiding cubic regex
# backtracking. Malformed or truncated calls are dropped rather than leaked
# into visible content.

_QWEN4_OPEN = "<tool_call>"
_QWEN4_CLOSE = "</tool_call>"
_QWEN4_FUNCTION_HEADERS = ("\n<function=", "\r\n<function=")
_QWEN4_MAX_HEADER_LEN = max(len(h) for h in _QWEN4_FUNCTION_HEADERS)
_QWEN4_CALL_END_RE = re.compile(rf"</function>\r?\n{re.escape(_QWEN4_CLOSE)}")
_QWEN4_CALL_END_OVERLAP = len("</function>\r\n") + len(_QWEN4_CLOSE) - 1
_QWEN4_PARAM_OPEN = "<parameter="
_QWEN4_PARAM_CLOSE = "</parameter>"
_QWEN4_STRING_ONLY = frozenset({"string"})
_QWEN4_JSON_TYPES = frozenset(
    {"string", "integer", "number", "boolean", "object", "array", "null"}
)
_QWEN4_REJECTED = object()


class _Qwen4ParseError(ValueError):
    """Internal parse error for one malformed Qwen4 tool-call block."""


class _Qwen4Block(NamedTuple):
    name_line: str
    body: Optional[str]


class _Qwen4Parameters(NamedTuple):
    values: dict[str, str]
    repaired: bool
    embedded: set[str]


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float literal: {token!r}")
    return value


def _qwen4_resolve_local_ref(ref: Any, root_schema: Optional[dict]) -> Any:
    if not isinstance(ref, str) or root_schema is None:
        return None
    if ref == "#":
        return root_schema
    if not ref.startswith("#/"):
        return None
    target: Any = root_schema
    for part in ref[2:].split("/"):
        if not isinstance(target, dict):
            return None
        target = target.get(part.replace("~1", "/").replace("~0", "~"))
    return target


def _qwen4_named_types(declared: Union[str, list]) -> Optional[frozenset[str]]:
    names = {
        str(name).lower()
        for name in ([declared] if isinstance(declared, str) else declared)
    }
    if not names <= _QWEN4_JSON_TYPES:
        return None
    if "number" in names:
        names.add("integer")
    return frozenset(names)


def _qwen4_value_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "object" if isinstance(value, dict) else "array"


def _qwen4_value_types(values: list) -> frozenset[str]:
    types = {_qwen4_value_type(v) for v in values}
    if "number" in types:
        types.add("integer")
    return frozenset(types)


def _qwen4_json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_qwen4_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_qwen4_json_equal(a[k], b[k]) for k in a)
    return a == b


def _qwen4_schema_types(
    schema: Any, root_schema: Optional[dict], open_refs: frozenset[str] = frozenset()
) -> Optional[frozenset[str]]:
    if not isinstance(schema, dict):
        return None
    constraints: list[Optional[frozenset[str]]] = []
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in open_refs:
        constraints.append(
            _qwen4_schema_types(
                _qwen4_resolve_local_ref(ref, root_schema),
                root_schema,
                open_refs | {ref},
            )
        )
    declared = schema.get("type")
    if isinstance(declared, str) or (isinstance(declared, list) and declared):
        constraints.append(_qwen4_named_types(declared))
    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if isinstance(branches, list) and branches:
            admitted = [
                _qwen4_schema_types(branch, root_schema, open_refs) for branch in branches
            ]
            if None not in admitted:
                constraints.append(frozenset().union(*admitted))
    branches = schema.get("allOf")
    if isinstance(branches, list):
        constraints.extend(
            _qwen4_schema_types(branch, root_schema, open_refs) for branch in branches
        )
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        constraints.append(_qwen4_value_types(schema["enum"]))
    if "const" in schema:
        constraints.append(_qwen4_value_types([schema["const"]]))
    filtered = [types for types in constraints if types is not None]
    if filtered:
        return frozenset.intersection(*filtered)
    return None


def _qwen4_matches_schema(
    value: Any,
    schema: Any,
    root_schema: Optional[dict],
    open_refs: frozenset[str] = frozenset(),
) -> bool:
    """Zero-dependency stdlib JSON Schema validator covering Qwen4 tool checks."""
    if schema is True or schema is None:
        return True
    if schema is False:
        return False
    if not isinstance(schema, dict):
        return True

    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in open_refs:
        target = _qwen4_resolve_local_ref(ref, root_schema)
        if target is not None and not _qwen4_matches_schema(
            value, target, root_schema, open_refs | {ref}
        ):
            return False

    declared = schema.get("type")
    if isinstance(declared, str) or (isinstance(declared, list) and declared):
        admitted = _qwen4_named_types(declared)
        if admitted is not None:
            vtype = _qwen4_value_type(value)
            if vtype not in admitted:
                if not (vtype == "number" and "integer" in admitted and value.is_integer()):
                    return False

    if "const" in schema and not _qwen4_json_equal(value, schema["const"]):
        return False
    if isinstance(schema.get("enum"), list):
        if not any(_qwen4_json_equal(value, item) for item in schema["enum"]):
            return False

    if isinstance(schema.get("allOf"), list):
        if not all(
            _qwen4_matches_schema(value, branch, root_schema, open_refs)
            for branch in schema["allOf"]
        ):
            return False
    if isinstance(schema.get("anyOf"), list):
        if not any(
            _qwen4_matches_schema(value, branch, root_schema, open_refs)
            for branch in schema["anyOf"]
        ):
            return False
    if isinstance(schema.get("oneOf"), list):
        hits = sum(
            1
            for branch in schema["oneOf"]
            if _qwen4_matches_schema(value, branch, root_schema, open_refs)
        )
        if hits != 1:
            return False
    if "not" in schema:
        if _qwen4_matches_schema(value, schema["not"], root_schema, open_refs):
            return False

    if isinstance(value, str):
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if isinstance(min_len, int) and len(value) < min_len:
            return False
        if isinstance(max_len, int) and len(value) > max_len:
            return False
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            try:
                if re.search(pattern, value) is None:
                    return False
            except re.error:
                pass
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        ex_min = schema.get("exclusiveMinimum")
        ex_max = schema.get("exclusiveMaximum")
        if isinstance(minimum, (int, float)) and value < minimum:
            return False
        if isinstance(maximum, (int, float)) and value > maximum:
            return False
        if isinstance(ex_min, (int, float)) and value <= ex_min:
            return False
        if isinstance(ex_max, (int, float)) and value >= ex_max:
            return False
    elif isinstance(value, list):
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(value) < min_items:
            return False
        if isinstance(max_items, int) and len(value) > max_items:
            return False
        items_schema = schema.get("items")
        if isinstance(items_schema, (dict, bool)):
            if not all(
                _qwen4_matches_schema(item, items_schema, root_schema, open_refs)
                for item in value
            ):
                return False
    elif isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for req_key in required:
                if isinstance(req_key, str) and req_key not in value:
                    return False
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        additional = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                if not _qwen4_matches_schema(v, props[k], root_schema, open_refs):
                    return False
            elif additional is False:
                return False
            elif isinstance(additional, dict):
                if not _qwen4_matches_schema(v, additional, root_schema, open_refs):
                    return False

    return True


def _qwen4_admitted_value(value: Any, types: frozenset[str]) -> Any:
    kind = _qwen4_value_type(value)
    if kind == "number":
        if "number" in types:
            return value
        return int(value) if "integer" in types and value.is_integer() else _QWEN4_REJECTED
    return value if kind in types else _QWEN4_REJECTED


def _qwen4_decode_python_literal(
    raw: str, types: frozenset[str], schema: dict, root_schema: Optional[dict]
) -> Any:
    stripped = raw.strip()
    lowered = stripped.lower()
    if lowered in ("true", "false") and "boolean" in types:
        candidate: Any = lowered == "true"
    elif stripped == "None" and "null" in types:
        candidate = None
    else:
        return raw
    if "string" in types:
        if _qwen4_matches_schema(raw, schema, root_schema) or not _qwen4_matches_schema(
            candidate, schema, root_schema
        ):
            return raw
        return candidate
    return candidate if _qwen4_matches_schema(candidate, schema, root_schema) else raw


def _qwen4_decode_value(raw: str, schema: Any, root_schema: Optional[dict]) -> Any:
    types = _qwen4_schema_types(schema, root_schema)
    if types == _QWEN4_STRING_ONLY:
        return raw
    try:
        value = json.loads(
            raw, parse_constant=_parse_finite_float, parse_float=_parse_finite_float
        )
    except (ValueError, RecursionError):
        if types is None:
            return raw
        return _qwen4_decode_python_literal(raw, types, schema, root_schema)
    if types is None:
        return value
    if "string" in types:
        if value is None or isinstance(value, str):
            if _qwen4_matches_schema(raw, schema, root_schema) or not _qwen4_matches_schema(
                value, schema, root_schema
            ):
                return raw
            return value
        value = _qwen4_admitted_value(value, types)
        if value is _QWEN4_REJECTED or not _qwen4_matches_schema(value, schema, root_schema):
            return raw
        return value
    if value is None:
        return None if "null" in types else raw
    value = _qwen4_admitted_value(value, types)
    return raw if value is _QWEN4_REJECTED else value


def _qwen4_required_keys(
    schema: Any, root_schema: Optional[dict], open_refs: frozenset[str] = frozenset()
) -> set[str]:
    if not isinstance(schema, dict):
        return set()
    required = schema.get("required")
    keys = (
        {key for key in required if isinstance(key, str)}
        if isinstance(required, list)
        else set()
    )
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in open_refs:
        keys |= _qwen4_required_keys(
            _qwen4_resolve_local_ref(ref, root_schema), root_schema, open_refs | {ref}
        )
    branches = schema.get("allOf")
    if isinstance(branches, list):
        for branch in branches:
            keys |= _qwen4_required_keys(branch, root_schema, open_refs)
    return keys


def _qwen4_schema_properties(root_schema: Optional[dict]) -> dict[str, Any]:
    if not isinstance(root_schema, dict):
        return {}
    props = root_schema.get("properties")
    return dict(props) if isinstance(props, dict) else {}


class SchemaParamCodec:
    """Format-neutral stdlib JSON Schema parameter decoder & validator.

    Shared by native tool-call parsers (Qwen4, ATEM, and future native parsers)
    to resolve local ``$ref`` pointers, reject non-finite floats (NaN/Inf),
    preserve string-only fields verbatim, and coerce typed parameter strings.
    """

    STRING_ONLY: frozenset[str] = _QWEN4_STRING_ONLY
    JSON_TYPES: frozenset[str] = _QWEN4_JSON_TYPES

    @staticmethod
    def parse_finite_float(token: str) -> float:
        return _parse_finite_float(token)

    @staticmethod
    def resolve_local_ref(ref: Any, root_schema: Optional[dict]) -> Any:
        return _qwen4_resolve_local_ref(ref, root_schema)

    @staticmethod
    def schema_types(
        schema: Any, root_schema: Optional[dict], open_refs: frozenset[str] = frozenset()
    ) -> Optional[frozenset[str]]:
        return _qwen4_schema_types(schema, root_schema, open_refs)

    @staticmethod
    def matches_schema(
        value: Any,
        schema: Any,
        root_schema: Optional[dict],
        open_refs: frozenset[str] = frozenset(),
    ) -> bool:
        return _qwen4_matches_schema(value, schema, root_schema, open_refs)

    @staticmethod
    def decode_value(raw: str, schema: Any, root_schema: Optional[dict]) -> Any:
        return _qwen4_decode_value(raw, schema, root_schema)

    @staticmethod
    def required_keys(
        schema: Any, root_schema: Optional[dict], open_refs: frozenset[str] = frozenset()
    ) -> set[str]:
        return _qwen4_required_keys(schema, root_schema, open_refs)

    @staticmethod
    def schema_properties(root_schema: Optional[dict]) -> dict[str, Any]:
        return _qwen4_schema_properties(root_schema)

    @staticmethod
    def find_function(
        name: str, tools: Optional[Sequence[dict[str, Any]]]
    ) -> Optional[dict[str, Any]]:
        return _qwen4_find_function(name, tools)

    @classmethod
    def parse_param_value(
        cls,
        raw_value: str,
        param_schema: Optional[Union[dict[str, Any], bool]],
        root_schema: Optional[dict[str, Any]],
    ) -> Any:
        if param_schema is False:
            return raw_value
        allowed = (
            cls.schema_types(param_schema, root_schema)
            if isinstance(param_schema, dict)
            else None
        )
        if allowed == cls.STRING_ONLY:
            return raw_value
        stripped = raw_value.strip()
        if not stripped:
            return raw_value
        try:
            parsed = json.loads(
                stripped,
                parse_float=cls.parse_finite_float,
                parse_constant=cls.parse_finite_float,
            )
        except (ValueError, json.JSONDecodeError):
            return raw_value
        if (
            param_schema is not None
            and root_schema is not None
            and not cls.matches_schema(parsed, param_schema, root_schema)
        ):
            return raw_value
        return parsed


def _qwen4_parameter_key(line: str) -> Optional[str]:
    if line.startswith(_QWEN4_PARAM_OPEN) and line.endswith(">"):
        return line[len(_QWEN4_PARAM_OPEN) : -1]
    return None


def _qwen4_parse_parameters(
    body: str, declared: Collection[str], *, repair: bool, split: bool = False
) -> _Qwen4Parameters:
    lines = body.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    def ends_parameter(index: int) -> bool:
        while index < len(lines) and not lines[index].strip():
            index += 1
        return index == len(lines) or _qwen4_parameter_key(lines[index]) is not None

    values: dict[str, str] = {}
    repaired = False
    embedded: set[str] = set()
    key: Optional[str] = None
    value_lines: list[str] = []

    def close_unterminated() -> None:
        if not repair:
            raise _Qwen4ParseError(f"parameter missing {_QWEN4_PARAM_CLOSE} line")
        if not value_lines:
            raise _Qwen4ParseError("parameter has no value and no closing line")
        if value_lines[-1].startswith("</"):
            raise _Qwen4ParseError(
                f"parameter ends with unexpected closing line instead of {_QWEN4_PARAM_CLOSE}"
            )
        assert key is not None
        values[key] = "\n".join(value_lines)

    for index, line in enumerate(lines):
        if key is None:
            key = _qwen4_parameter_key(line)
            if key is not None:
                value_lines = []
            elif line.strip():
                raise _Qwen4ParseError("text outside a parameter")
            continue
        if line == _QWEN4_PARAM_CLOSE:
            values[key] = "\n".join(value_lines)
            key = None
            continue
        if (
            repair
            and line.startswith(_QWEN4_PARAM_CLOSE[:-1])
            and ends_parameter(index + 1)
        ):
            if not value_lines:
                raise _Qwen4ParseError("parameter has no value")
            values[key] = "\n".join(value_lines)
            repaired = True
            key = None
            continue
        next_key = _qwen4_parameter_key(line)
        if (
            next_key is not None
            and next_key != key
            and next_key in declared
            and next_key not in values
        ):
            if split:
                close_unterminated()
                repaired = True
                key, value_lines = next_key, []
                continue
            embedded.add(next_key)
        value_lines.append(line)
    if key is not None:
        close_unterminated()
        repaired = True
    return _Qwen4Parameters(values, repaired, embedded - set(values))


def _qwen4_read_arguments(
    body: str, root_schema: Optional[dict]
) -> tuple[dict[str, Any], bool]:
    if not body or body.isspace():
        return {}, False
    properties = _qwen4_schema_properties(root_schema)
    additional = (root_schema or {}).get("additionalProperties")

    def read(declared: Collection[str], **mode: bool) -> tuple[dict[str, Any], _Qwen4Parameters]:
        parameters = _qwen4_parse_parameters(body, declared, **mode)
        arguments = {
            key: _qwen4_decode_value(
                value,
                properties[key] if key in properties else additional,
                root_schema,
            )
            for key, value in parameters.values.items()
        }
        return arguments, parameters

    reading = None
    error: Optional[_Qwen4ParseError] = None
    for repair in (False, True):
        try:
            reading = read(properties, repair=repair)
            break
        except _Qwen4ParseError as exc:
            error = exc
    if reading is None:
        try:
            arguments, parameters = read(properties, repair=True, split=True)
        except _Qwen4ParseError:
            assert error is not None
            raise error
        return arguments, parameters.repaired

    arguments, parameters = reading
    unopened = parameters.embedded & _qwen4_required_keys(root_schema, root_schema)
    if unopened:
        try:
            split_reading = read(unopened, repair=True, split=True)
        except _Qwen4ParseError:
            split_reading = None
        if split_reading is not None and _qwen4_matches_schema(
            split_reading[0], root_schema, root_schema
        ):
            return split_reading[0], split_reading[1].repaired
    return arguments, parameters.repaired


def _qwen4_find_function(name: str, tools: Optional[Sequence[dict[str, Any]]]) -> Optional[dict[str, Any]]:
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if tool.get("type") == "function" else tool
        if isinstance(fn, dict) and fn.get("name") == name:
            return fn
    return None


def _qwen4_decode_block(
    block: _Qwen4Block, tools: Optional[Sequence[dict[str, Any]]]
) -> tuple[dict[str, Any], bool]:
    assert block.body is not None
    name_line = block.name_line.removesuffix("\r")
    name = name_line[:-1].strip() if name_line.endswith(">") else ""
    if not name:
        raise _Qwen4ParseError("function line names no function")
    function = _qwen4_find_function(name, tools)
    parameters = function.get("parameters") if isinstance(function, dict) else None
    root_schema = parameters if isinstance(parameters, dict) else None
    arguments, repaired = _qwen4_read_arguments(block.body.replace("\r\n", "\n"), root_schema)
    if (
        isinstance(function, dict)
        and function.get("strict")
        and root_schema is not None
        and not _qwen4_matches_schema(arguments, root_schema, root_schema)
    ):
        raise _Qwen4ParseError("arguments do not match strict function schema")
    return {"name": name, "arguments": arguments}, repaired


class _Qwen4CallScanner:
    """Linear single-pass scanner for Qwen4 line-anchored `<tool_call>` blocks."""

    def __init__(self) -> None:
        self._held = ""
        self._parts: Optional[list[str]] = None
        self._name_line: Optional[str] = None

    @staticmethod
    def _function_name_start(data: str, start: int) -> Optional[int]:
        for header in _QWEN4_FUNCTION_HEADERS:
            if data.startswith(header, start):
                return start + len(header)
        if len(data) - start < _QWEN4_MAX_HEADER_LEN:
            rest = data[start:]
            if any(header.startswith(rest) for header in _QWEN4_FUNCTION_HEADERS):
                return None
        return -1

    @staticmethod
    def _partial_open_len(data: str, start: int) -> int:
        for size in range(min(len(_QWEN4_OPEN) - 1, len(data) - start), 0, -1):
            if data.endswith(_QWEN4_OPEN[:size]):
                return size
        return 0

    def feed(self, text: str) -> list[Union[str, _Qwen4Block]]:
        events: list[Union[str, _Qwen4Block]] = []
        data = self._held + text
        self._held = ""
        pos = 0
        while True:
            if self._parts is None:
                open_pos = data.find(_QWEN4_OPEN, pos)
                if open_pos < 0:
                    end = len(data) - self._partial_open_len(data, pos)
                    if end > pos:
                        events.append(data[pos:end])
                    self._held = data[end:]
                    return events
                if open_pos > pos:
                    events.append(data[pos:open_pos])
                name_start = self._function_name_start(data, open_pos + len(_QWEN4_OPEN))
                if name_start is None:
                    self._held = data[open_pos:]
                    return events
                if name_start < 0:
                    events.append(_QWEN4_OPEN)
                    pos = open_pos + len(_QWEN4_OPEN)
                    continue
                self._parts = []
                self._name_line = None
                pos = name_start
            if self._name_line is None:
                newline = data.find("\n", pos)
                if newline < 0:
                    self._parts.append(data[pos:])
                    return events
                self._parts.append(data[pos:newline])
                self._name_line = "".join(self._parts)
                self._parts = []
                pos = newline + 1
            call_end = _QWEN4_CALL_END_RE.search(data, pos)
            if call_end is None:
                settled = max(pos, len(data) - _QWEN4_CALL_END_OVERLAP)
                self._parts.append(data[pos:settled])
                self._held = data[settled:]
                return events
            self._parts.append(data[pos : call_end.start()])
            events.append(_Qwen4Block(self._name_line, "".join(self._parts)))
            self._parts = None
            pos = call_end.end()

    def finish(self) -> list[Union[str, _Qwen4Block]]:
        events: list[Union[str, _Qwen4Block]] = []
        if self._parts is not None or self._held.startswith(_QWEN4_OPEN):
            events.append(_Qwen4Block(self._name_line or "", None))
        elif self._held:
            events.append(self._held)
        self._held = ""
        self._parts = None
        return events


class Qwen4ToolStreamFilter:
    """Streaming tool-call filter for Qwen4's line-anchored XML call format.

    Drop-in ``feed()`` / ``flush()`` interface matching ``ToolCallStreamFilter``.
    """

    def __init__(self, tools: Optional[Sequence[dict[str, Any]]] = None) -> None:
        self._tools = list(tools or ())
        self._scanner = _Qwen4CallScanner()
        self._after_block = False
        self._held_space: list[str] = []
        self._call_index = 0
        self.repaired_count = 0
        self.dropped_count = 0
        self.parse_errors: list[str] = []

    def _emit_content(self, text: str) -> str:
        if not self._after_block:
            return text
        if not text or text.isspace():
            self._held_space.append(text)
            return ""
        joined = "".join(self._held_space) + text
        self._held_space = []
        self._after_block = False
        return joined

    def _decode_event(self, block: _Qwen4Block) -> Optional[dict[str, Any]]:
        self._after_block = True
        self._held_space = []
        if block.body is None:
            msg = "Incomplete Qwen4 tool call: output ended inside <tool_call>"
            self.dropped_count += 1
            self.parse_errors.append(msg)
            logging.debug("%s; dropping block", msg)
            return None
        try:
            call, repaired = _qwen4_decode_block(block, self._tools)
        except _Qwen4ParseError as exc:
            msg = f"Malformed Qwen4 tool call: {exc}"
            self.dropped_count += 1
            self.parse_errors.append(msg)
            logging.debug("%s; dropping block", msg)
            return None
        if repaired:
            self.repaired_count += 1
        idx = self._call_index
        self._call_index += 1
        return format_openai_tool_call(call["name"], call["arguments"], idx)

    def _consume(self, events: list[Union[str, _Qwen4Block]]) -> tuple[str, list[dict[str, Any]]]:
        emit_parts: list[str] = []
        calls: list[dict[str, Any]] = []
        for event in events:
            if isinstance(event, _Qwen4Block):
                call = self._decode_event(event)
                if call is not None:
                    calls.append(call)
            else:
                text = self._emit_content(event)
                if text:
                    emit_parts.append(text)
        return "".join(emit_parts), calls

    def feed(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        if not text:
            return "", []
        return self._consume(self._scanner.feed(text))

    def flush(self) -> tuple[str, list[dict[str, Any]]]:
        text, calls = self._consume(self._scanner.finish())
        self._held_space = []
        return text, calls


# ── ATEM XML tool-call parser (schema-aware, zero-MLX) ──────────────────────
# Matches Muse-Glimmer's format:
#   <atem:function_calls>
#   <atem:invoke name="tool_name">
#   <atem:parameter name="param_name">value</atem:parameter>
#   </atem:invoke>
#   </atem:function_calls>

_ATEM_OPEN = "<atem:function_calls>"
_ATEM_CLOSE = "</atem:function_calls>"
_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>',
    re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>',
    re.DOTALL,
)


def _normalize_atem_tool_name(
    name: str, tools: Optional[Sequence[dict[str, Any]]]
) -> str:
    """Normalize dotted bare tool names (e.g. ``functions.bash``, ``bash.bash``, ``bash.``)."""
    if not tools or SchemaParamCodec.find_function(name, tools) is not None:
        return name
    head, sep, tail = name.partition(".")
    if not sep:
        return name
    if (
        head == "functions"
        and tail
        and SchemaParamCodec.find_function(tail, tools) is not None
    ):
        return tail
    if (
        head
        and tail in ("", head)
        and SchemaParamCodec.find_function(head, tools) is not None
    ):
        return head
    return name


def _atem_parse_param_value(
    raw_value: str,
    param_schema: Optional[Union[dict[str, Any], bool]],
    root_schema: Optional[dict[str, Any]],
) -> Any:
    return SchemaParamCodec.parse_param_value(raw_value, param_schema, root_schema)


def parse_atem_tool_calls(
    text: str, tools: Optional[Sequence[dict[str, Any]]] = None
) -> tuple[list[dict[str, Any]], str]:
    """Extract ATEM tool calls while honoring JSON Schema parameter types."""
    calls: list[dict[str, Any]] = []
    block_start = text.find(_ATEM_OPEN)
    if block_start < 0:
        return calls, text
    block_end = text.find(_ATEM_CLOSE, block_start + len(_ATEM_OPEN))
    if block_end < 0:
        return calls, text

    inner = text[block_start + len(_ATEM_OPEN) : block_end]
    for inv_match in _ATEM_INVOKE_RE.finditer(inner):
        raw_name = html.unescape(inv_match.group(1)).strip()
        body = inv_match.group(2)
        if not raw_name:
            continue
        name = _normalize_atem_tool_name(raw_name, tools)
        function = SchemaParamCodec.find_function(name, tools)
        root_schema = (
            function.get("parameters")
            if isinstance(function, dict) and isinstance(function.get("parameters"), dict)
            else None
        )
        properties = SchemaParamCodec.schema_properties(root_schema)
        arguments: dict[str, Any] = {}
        for p_match in _ATEM_PARAM_RE.finditer(body):
            key = html.unescape(p_match.group(1))
            val = p_match.group(2)
            # Strip at most one leading/trailing formatting newline added around XML bodies
            if val.startswith("\r\n"):
                val = val[2:]
            elif val.startswith("\n"):
                val = val[1:]
            if val.endswith("\r\n"):
                val = val[:-2]
            elif val.endswith("\n"):
                val = val[:-1]
            raw_prop = properties.get(key)
            p_schema = raw_prop if isinstance(raw_prop, (dict, bool)) else None
            arguments[key] = SchemaParamCodec.parse_param_value(val, p_schema, root_schema)
        calls.append({"name": name, "arguments": arguments})

    if not calls:
        return [], text
    remaining = text[:block_start] + text[block_end + len(_ATEM_CLOSE) :]
    return calls, remaining


class AtemToolStreamFilter(ToolCallStreamFilter):
    """Streaming schema-aware filter for Muse-Glimmer ATEM tool calls."""

    def __init__(self, tools: Optional[Sequence[dict[str, Any]]] = None) -> None:
        self._tools = list(tools or ())
        self._call_index = 0

        def _extract(span: str) -> tuple[list[dict[str, Any]], str]:
            raw_calls, remaining = parse_atem_tool_calls(span, self._tools)
            formatted: list[dict[str, Any]] = []
            for call in raw_calls:
                idx = self._call_index
                self._call_index += 1
                formatted.append(
                    format_openai_tool_call(call["name"], call["arguments"], idx)
                )
            return formatted, remaining

        super().__init__(_ATEM_OPEN, _ATEM_CLOSE, _extract)
