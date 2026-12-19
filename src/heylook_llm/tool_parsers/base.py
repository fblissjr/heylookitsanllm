"""Protocol contract satisfied by every tool parser module.

Parsers live under :mod:`heylook_llm.tool_parsers.parsers`; each exposes two
marker strings (``tool_call_start`` and ``tool_call_end``, where empty
``tool_call_end`` denotes newline-delimited calls) and a ``parse_tool_call``
callable driven by :mod:`heylook_llm.tool_parsers.extractor`.
"""

from __future__ import annotations

from typing import Any, List, Optional, Protocol, Union, runtime_checkable


@runtime_checkable
class ToolParser(Protocol):
    tool_call_start: str
    tool_call_end: str

    def parse_tool_call(
        self, text: str, tools: Optional[Any] = None
    ) -> Union[dict, List[dict]]: ...
