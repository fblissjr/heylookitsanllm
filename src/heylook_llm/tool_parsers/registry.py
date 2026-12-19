"""Map a model's chat template to its native tool parser module."""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any, Optional, Tuple

logger = logging.getLogger("heylook_llm.tool_parsers")


@dataclass(frozen=True)
class ParserSpec:
    """Routing entry for one tool-call format.

    ``template_markers`` is an OR of AND-groups: the spec matches a chat
    template when every marker in any single group is present.
    """

    name: str
    template_markers: Tuple[Tuple[str, ...], ...]
    priority: int = 100

    def matches(self, chat_template: str) -> bool:
        return any(
            all(marker in chat_template for marker in group)
            for group in self.template_markers
        )


# Priority decides overlaps: json_tools is the generic `<tool_call>` JSON
# fallback at priority 0 so format-specific parsers sharing those markers win.
SPECS: Tuple[ParserSpec, ...] = (
    ParserSpec("atem", (("<atem:function_calls>", "<atem:invoke"),)),
    ParserSpec("gemma4", (("<|tool_call>",),)),
    ParserSpec("cohere2_moe", (("<|START_ACTION|>",),)),
    ParserSpec("deepseek_v4", (("<｜DSML｜tool_calls>",),)),
    ParserSpec("ergo", (("<ctrl3>", "<ctrl4>"),)),
    ParserSpec("minimax_m3", (("]<]minimax[>[<tool_call>",), ("<mm:think>",))),
    ParserSpec("minimax_m2", (("<minimax:tool_call>",),)),
    ParserSpec("minicpm5", (("<function name=", "<param name="),)),
    ParserSpec("longcat", (("<longcat_tool_call>",),)),
    ParserSpec("glm47", (("<arg_key>",),)),
    ParserSpec(
        "pythonic",
        (("<|tool_call_start|>", "<|tool_call_end|>"), ("<|tool_list_start|>",)),
    ),
    ParserSpec(
        "qwen3_coder",
        (("<tool_call>\\n<function=",), ("<tool_call>\n<function=",)),
    ),
    ParserSpec("kimi_k2", (("<|tool_calls_section_begin|>",),)),
    ParserSpec("mistral", (("[TOOL_CALLS]",),)),
    ParserSpec("harmony", (("<|channel|>commentary", "<|call|>"),)),
    ParserSpec("inkling", (("<|content_invoke_tool_json|>",),)),
    ParserSpec("json_tools", (("<tool_call>", "tool_call.name"), ("<tool_call>", "tools")), priority=0),
)

_BY_NAME = {spec.name: spec for spec in SPECS}


def _template_text(chat_template: Any) -> Optional[str]:
    """Resolve a tokenizer ``chat_template`` (str, dict, or list) to text."""
    if isinstance(chat_template, str):
        return chat_template
    if isinstance(chat_template, list):
        chat_template = {
            entry.get("name"): entry.get("template")
            for entry in chat_template
            if isinstance(entry, dict)
        }
    if isinstance(chat_template, dict):
        for key in ("tool_use", "default"):
            if isinstance(chat_template.get(key), str):
                return chat_template[key]
        return next((v for v in chat_template.values() if isinstance(v, str)), None)
    return None


def _infer_tool_parser(chat_template: Any, override: Optional[str] = None) -> Optional[str]:
    """Return the tool parser name for a chat template, or ``None``."""
    if override is not None:
        if override not in _BY_NAME:
            raise ValueError(f"Unknown tool parser override: {override!r}")
        return override

    text = _template_text(chat_template)
    if text is None:
        return None

    matches = [spec for spec in SPECS if spec.matches(text)]
    if not matches:
        logger.debug("No tool parser matched the chat template.")
        return None
    return max(matches, key=lambda spec: spec.priority).name


infer_tool_parser = _infer_tool_parser


def _infer_tool_parser_from_processor(
    processor: Any, override: Optional[str] = None
) -> Optional[str]:
    """Infer the tool parser name from a processor or tokenizer."""
    if override is not None:
        return _infer_tool_parser(None, override=override)

    declared = getattr(processor, "tool_parser_type", None)
    if isinstance(declared, str):
        return _infer_tool_parser(None, override=declared)

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if getattr(tokenizer, "chat_template", None):
        return _infer_tool_parser(tokenizer.chat_template)
    return None


def load_tool_module(tool_parser_type: str) -> Any:
    """Load a tool parser module from :mod:`heylook_llm.tool_parsers.parsers`."""
    if not isinstance(tool_parser_type, str) or tool_parser_type not in _BY_NAME:
        raise ValueError(f"Unknown tool parser type: {tool_parser_type!r}")
    module_name = f"{__package__}.parsers.{tool_parser_type}"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            raise ValueError(f"Unknown tool parser type: {tool_parser_type!r}") from exc
        raise
