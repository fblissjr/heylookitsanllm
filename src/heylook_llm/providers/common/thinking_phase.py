"""Per-request thinking phase tracking for reasoning-bypass decoding controls.

Tracks whether the active generation stream is currently inside a model's
internal reasoning span (e.g. ``<think>...</think>``, Gemma ``<|thought|>``,
Muse ``to=thought`` / ``to=user`` recipient channel hops, or Harmony
``analysis`` / ``final`` channels) so reply-only decoding modifiers such as
DoLa ``layer_contrast``, deterministic ``SS_XTC``, and channel-hop budget
guards stay strictly inactive during chain-of-thought reasoning.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Sequence
from typing import Any


class ThinkingPhaseSession:
    """Per-request thinking phase tracker for reasoning-bypass decoding controls."""

    def __init__(
        self,
        *,
        enabled: bool,
        starts_inside_thinking: bool,
        think_open_id: int | None,
        think_close_id: int | None,
        parser: Any = None,
        decode_fn: Callable[[list[int]], str] | None = None,
        requires_thought_channel: bool = False,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.starts_inside_thinking: bool = bool(starts_inside_thinking)
        self._parser: Any = parser
        self._decode_fn: Callable[[list[int]], str] | None = decode_fn
        self._requires_thought_channel: bool = bool(requires_thought_channel)
        self._awaiting_channel: bool = False
        if parser is not None and decode_fn is not None:
            self.in_thinking: bool = bool(
                enabled and getattr(parser, "in_thinking", starts_inside_thinking)
            )
        else:
            self.in_thinking = bool(enabled and starts_inside_thinking)
        self.phase: str = "prefill"
        self.think_open_id: int | None = (
            int(think_open_id) if isinstance(think_open_id, int) else None
        )
        self.think_close_id: int | None = (
            int(think_close_id) if isinstance(think_close_id, int) else None
        )

    def clone(self) -> ThinkingPhaseSession:
        """Return an independent snapshot for speculative multi-token lookahead."""
        cloned = ThinkingPhaseSession(
            enabled=self.enabled,
            starts_inside_thinking=self.starts_inside_thinking,
            think_open_id=self.think_open_id,
            think_close_id=self.think_close_id,
            parser=copy.deepcopy(self._parser) if self._parser is not None else None,
            decode_fn=self._decode_fn,
            requires_thought_channel=self._requires_thought_channel,
        )
        cloned.in_thinking = self.in_thinking
        cloned.phase = self.phase
        cloned._awaiting_channel = self._awaiting_channel
        return cloned

    def finish_prefill(self, first_tok: int | None = None) -> None:
        """Transition from prompt prefill into decode and observe ``first_tok``."""
        self.phase = "decode"
        if first_tok is not None:
            self.observe_token(first_tok)

    def observe_token(self, tok: int) -> None:
        """Update ``in_thinking`` after a generated token is committed."""
        if not self.enabled:
            return
        tok_i = int(tok)
        if self._parser is not None and self._decode_fn is not None:
            try:
                piece = self._decode_fn([tok_i])
            except Exception:
                piece = ""
            if isinstance(piece, str) and piece:
                self._parser.process_chunk(piece, token_id=tok_i)
            self.in_thinking = bool(getattr(self._parser, "in_thinking", self.in_thinking))
            return
        if self._awaiting_channel:
            self._awaiting_channel = False
            piece = ""
            if self._decode_fn is not None:
                try:
                    raw = self._decode_fn([tok_i])
                    piece = raw.strip().lower() if isinstance(raw, str) else ""
                except Exception:
                    piece = ""
            if piece == "thought" or piece.startswith("thought"):
                self.in_thinking = True
            elif self.think_open_id is not None and tok_i == self.think_open_id:
                self._awaiting_channel = True
            return
        if self.in_thinking:
            if self.think_close_id is not None and tok_i == self.think_close_id:
                self.in_thinking = False
        elif self.think_open_id is not None and tok_i == self.think_open_id:
            if self._requires_thought_channel:
                self._awaiting_channel = True
            else:
                self.in_thinking = True

    def observe_tokens(self, toks: Iterable[int]) -> None:
        """Observe a sequence of committed tokens in emission order."""
        if not self.enabled:
            return
        for tok in toks:
            self.observe_token(tok)

    def reply_mask_for_draft(self, draft_tokens: Sequence[int]) -> list[bool]:
        """Compute per-row ``not in_thinking`` flags for a speculative verify batch.

        A speculative verify step evaluates ``len(draft_tokens) + 1`` rows:
        row 0 predicts the token after the already-committed prefix (current
        state), and row ``i + 1`` predicts the token after ``draft_tokens[i]``.
        Does not mutate ``self``.
        """
        if not self.enabled:
            return [True] * (len(draft_tokens) + 1)
        snap = self.clone()
        mask = [not snap.in_thinking]
        for tok in draft_tokens:
            snap.observe_token(int(tok))
            mask.append(not snap.in_thinking)
        return mask


def make_phase_session(criteria: Any) -> ThinkingPhaseSession:
    """Build a standalone per-request thinking phase tracker from ``criteria``."""
    if criteria is None:
        return ThinkingPhaseSession(
            enabled=False,
            starts_inside_thinking=False,
            think_open_id=None,
            think_close_id=None,
        )
    inner_phase = getattr(criteria, "_phase_session", None)
    if isinstance(inner_phase, ThinkingPhaseSession):
        return inner_phase.clone()
    decode_fn = getattr(criteria, "_decode_fn", None)
    return ThinkingPhaseSession(
        enabled=bool(getattr(criteria, "enable_thinking", True)),
        starts_inside_thinking=bool(getattr(criteria, "in_thinking", False)),
        think_open_id=getattr(criteria, "thinking_start_token_id", None),
        think_close_id=getattr(criteria, "thinking_end_token_id", None),
        decode_fn=decode_fn if callable(decode_fn) else None,
        requires_thought_channel=bool(getattr(criteria, "_requires_thought_channel", False)),
    )


def make_phase_session_from_template(
    template_info: Any,
    tokenizer: Any,
    *,
    thinking_enabled: bool,
    continuing: bool = False,
    resumes_thinking: bool = False,
    post_tool_response: bool = False,
) -> ThinkingPhaseSession | None:
    """Build a parser-driven ``ThinkingPhaseSession`` for channel-hop models (Muse, Harmony)."""
    if template_info is None or tokenizer is None:
        return None
    always_channel_reasoning = bool(
        getattr(template_info, "has_recipient_channel_structure", False)
        or getattr(template_info, "has_harmony_structure", False)
    )
    if not thinking_enabled and not always_channel_reasoning:
        return None
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        return None
    from heylook_llm.reasoning_parser import (
        select_reasoning_parser as build_reasoning_parser,
        starts_inside_thinking,
    )

    parser = build_reasoning_parser(
        template_info,
        thinking_enabled=thinking_enabled,
        continuing=continuing,
        resumes_thinking=resumes_thinking,
        post_tool_response=post_tool_response,
        strip_specials=False,
    )
    if not hasattr(parser, "in_thinking"):
        return None
    initial = starts_inside_thinking(
        template_info,
        thinking_enabled=thinking_enabled,
        continuing=continuing,
        resumes_thinking=resumes_thinking,
        post_tool_response=post_tool_response,
    )
    return ThinkingPhaseSession(
        enabled=True,
        starts_inside_thinking=initial,
        think_open_id=None,
        think_close_id=None,
        parser=parser,
        decode_fn=decode_fn,
    )
