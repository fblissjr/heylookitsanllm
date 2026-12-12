# src/heylook_llm/providers/common/turn_checkpoints.py
"""Next-turn and agent-step prefix cache checkpoint discovery.

Adapted from ``mlx_lm/server_v2/chat/rendering.py`` (``_next_turn_checkpoints`` and
``_checkpoint_position``).

On hybrid recurrent models (Qwen3.5, Qwen4) where ``ArraysCache`` cannot trim
backwards, turn T+1 often diverges from turn T a few tokens before the end of
turn T's prompt (e.g. when a chat template strips ``<think>...</think>`` or
rewrites the trailing generation header). Without an exact checkpoint right
before that divergence point, the next turn misses ``n - 1`` and falls back to
the previous 1,024-token interior stride.

Probing one synthetic next turn (and, on tool results, one synthetic next agent
step that preserves reasoning) finds the exact token boundary in a template-
agnostic way, then subtracts 1 so BPE token merges at the boundary cannot
invalidate the checkpoint.
"""
from __future__ import annotations

import itertools
import logging
import operator
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

# Non-empty placeholder turns (some templates like Ministral reject empty content).
_PLACEHOLDER_USER = {"role": "user", "content": "."}
_PLACEHOLDER_ASSISTANT = {"role": "assistant", "content": "."}


def common_prefix_length(a: Sequence[int], b: Sequence[int]) -> int:
    """Number of leading identical token IDs shared by ``a`` and ``b``."""
    return sum(itertools.takewhile(bool, map(operator.eq, a, b)))


def checkpoint_position(other_tokens: Sequence[int], tokens: Sequence[int]) -> int:
    """Shared prefix length minus 1 so a trailing BPE token merge cannot miss."""
    return common_prefix_length(other_tokens, tokens) - 1


def next_turn_checkpoint_positions(
    messages: Sequence[dict[str, Any]],
    tokens: Sequence[int],
    render_history: Callable[[list[dict[str, Any]]], Any],
    tokenize: Callable[[Any], Sequence[int]],
) -> list[int]:
    """Return sorted exact token positions where the next turn will stop sharing ``tokens``.

    Args:
        messages: Normalized chat messages in the shape the template expects.
        tokens: Tokenized prompt of the current request (with generation prompt).
        render_history: Callable accepting a message list and rendering it with
            ``add_generation_prompt=False`` and the request's active template kwargs.
        tokenize: Callable converting ``render_history``'s output to token IDs
            (identity if ``render_history`` already returns token IDs).

    Returns:
        Sorted unique positions strictly inside ``(0, len(tokens) - 1)``.
        Returns ``[]`` on empty/non-user/non-tool tails or if probing raises
        (a cache hint must never fail a request).
    """
    n = len(tokens)
    if n < 2 or not messages:
        return []
    last_role = messages[-1].get("role") if isinstance(messages[-1], dict) else None
    if last_role not in ("user", "tool"):
        return []

    candidates: list[list[dict[str, Any]]] = [
        [*messages, _PLACEHOLDER_ASSISTANT, _PLACEHOLDER_USER],
    ]
    if last_role == "tool":
        assistant_indices = [
            i
            for i, msg in enumerate(messages)
            if isinstance(msg, dict) and msg.get("role") == "assistant"
        ]
        if assistant_indices:
            # Next agent step after a tool result may retain reasoning in-turn.
            last_step = list(messages[assistant_indices[-1] :])
            candidates.append([*messages, *last_step])

    positions: set[int] = set()
    for turn_messages in candidates:
        try:
            rendered = render_history(turn_messages)
            turn_tokens = tokenize(rendered)
        except Exception as exc:  # noqa: BLE001 - cache hint must never fail requests
            logger.debug("next-turn checkpoint probe skipped: %s", exc)
            continue
        pos = checkpoint_position(turn_tokens, tokens)
        if 0 < pos < n - 1:
            positions.add(pos)

    return sorted(positions)
