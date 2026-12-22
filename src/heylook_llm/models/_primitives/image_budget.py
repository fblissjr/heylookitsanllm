# src/heylook_llm/models/_primitives/image_budget.py
"""One picture's own vision-token budget, carried on the PIL image.

A budget belongs to a picture, not to a request: a request-wide one would
resize every earlier picture in the conversation and throw its cache away. It
rides in ``Image.info`` because that survives the RGB conversion between
loading and the processor. Set by ``vision_resize.apply_image_budgets``; read
by the Gemma 4 processor and by the vision and prefix cache keys.
"""

from __future__ import annotations

from typing import Any

_KEY = "heylook_max_tokens"


def set_image_budget(image: Any, tokens: int | None) -> None:
    image.info.pop(_KEY, None)  # a file's own metadata never sets one
    if tokens:
        image.info[_KEY] = int(tokens)


def image_budget(image: Any) -> int | None:
    info = getattr(image, "info", None)
    return info.get(_KEY) if isinstance(info, dict) else None
