"""Native pure-Python tool-call parsers for heylookitsanllm.

Format-specific parsers live in :mod:`heylook_llm.tool_parsers.parsers`;
:mod:`~heylook_llm.tool_parsers.registry` maps chat templates to parser modules;
and :mod:`~heylook_llm.tool_parsers.extractor` decodes delimited spans into
:class:`~heylook_llm.tool_parsers.types.ParseResult`. Zero ``mlx`` or
``mlx_vlm`` dependencies.
"""

from .base import ToolParser
from .extractor import process_tool_calls
from .registry import (
    SPECS,
    ParserSpec,
    _infer_tool_parser,
    _infer_tool_parser_from_processor,
    infer_tool_parser,
    load_tool_module,
)
from .types import ParseResult, ToolCallParseError

__all__ = [
    "ParseResult",
    "ParserSpec",
    "SPECS",
    "ToolCallParseError",
    "ToolParser",
    "infer_tool_parser",
    "load_tool_module",
    "process_tool_calls",
    "_infer_tool_parser",
    "_infer_tool_parser_from_processor",
]
