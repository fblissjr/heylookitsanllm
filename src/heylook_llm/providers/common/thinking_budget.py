"""Sentence- and paragraph-boundary thinking budget criteria for MLX.

Implements the same runtime contract as ``mlx_vlm.utils.ThinkingBudgetCriteria``
(used by ``b1_runner``, ``SpeculativeSession``, and ``BatchGenerator``), while
closing on a natural line break or sentence boundary once reasoning enters the
final 15% of ``thinking_budget`` instead of severing a thought mid-word.

Design invariants:
- Never exceeds ``thinking_budget``: if no natural boundary appears before the
  ceiling, hard fallback triggers identically to ``ThinkingBudgetCriteria``.
- Budgets below ``GRACEFUL_MIN_BUDGET`` (including ``0`` from mid-stream
  ``end_reasoning``) keep exact hard-ceiling behavior with zero decoding.
- Zero token decoding overhead for the first ~85% of the budget (only decodes
  a small rolling tail starting ``TAIL_LOOKBACK`` tokens before the soft window).
- Guards against false period closes on decimals (``3.14``), numbered lists
  (``1.``), ellipses (``...``), abbreviations (``e.g.``, ``Dr.``), single-letter
  initials (``U.S.``), inline backtick code, paths, and dotted code receivers
  (``self.x``, ``foo_bar.baz``, ``myVar.x``).
- Skips the redundant leading ``\\n`` in ``_forced_sequence`` when the closing
  token already ends with ``\\n``.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

GRACEFUL_MIN_BUDGET = 32
GRACEFUL_START_RATIO = 0.85
TAIL_LOOKBACK = 6
_MAX_TAIL_CHARS = 96

# Punctuation/delimiters that indicate an incomplete line when immediately
# preceding a single newline (not a blank paragraph break "\n\n").
_INCOMPLETE_LINE_ENDINGS = (",", ";", "(", "[", "{", "\\", "=")

# Closing quote / wrapper characters allowed immediately after sentence-terminal
# punctuation (e.g. `."`, `.)`, `.*`, `.**`).
_CLOSING_WRAPPERS = "\"')]*`”’"

# Always-safe non-period sentence terminators (ASCII + fullwidth CJK).
_STRONG_SENTENCE_ENDINGS = ("!", "?", "\u3002", "\uff01", "\uff1f")

# Lowercase abbreviations and common dotted code receivers that must NOT
# trigger a sentence close on a bare period.
_NON_SENTENCE_DOT_PREFIXES = frozenset(
    {
        # Common prose / academic abbreviations
        "e.g",
        "i.e",
        "etc",
        "vs",
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "jr",
        "sr",
        "fig",
        "eq",
        "no",
        "nos",
        "ref",
        "sec",
        "vol",
        "al",
        "approx",
        "dept",
        "inc",
        "ltd",
        "co",
        "corp",
        "est",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        # Common code receivers / module prefixes / URL & file-extension stems
        "self",
        "cls",
        "this",
        "super",
        "os",
        "sys",
        "re",
        "np",
        "mx",
        "nn",
        "pd",
        "tf",
        "torch",
        "json",
        "math",
        "path",
        "ctx",
        "req",
        "res",
        "resp",
        "df",
        "arr",
        "obj",
        "cfg",
        "config",
        "model",
        "cache",
        "layer",
        "tokenizer",
        "www",
        "http",
        "https",
    }
)

_TRAILING_WORD_RE = re.compile(r"([A-Za-z0-9_./\\@:-]+)$")
_CAMEL_CASE_RE = re.compile(r"[a-z][A-Z]")


def _is_clean_newline_boundary(tail_before: str, piece: str) -> bool:
    """True when ``piece`` finishes on a clean line or paragraph break."""
    stripped_h = piece.rstrip(" \t")
    if not stripped_h.endswith("\n"):
        return False
    combined = tail_before + stripped_h
    if combined.endswith("\n\n"):
        return True
    before_nl = combined[:-1].rstrip(" \t")
    if not before_nl:
        return False
    return before_nl[-1] not in _INCOMPLETE_LINE_ENDINGS


def _is_clean_sentence_boundary(tail_before: str, piece: str) -> bool:
    """True when ``piece`` finishes a sentence without splitting decimals/code."""
    stripped = piece.rstrip(" \t")
    if not stripped:
        return False

    # Peel trailing closing quotes / parens / markdown emphasis markers.
    core = stripped.rstrip(_CLOSING_WRAPPERS)
    if not core:
        return False
    last_ch = core[-1]

    if last_ch in _STRONG_SENTENCE_ENDINGS:
        combined = tail_before + core
        before_strong = combined[:-1]
        if not before_strong:
            return False
        prev = before_strong[-1]
        # Guard against unary `!flag` / ternary `x ? y` / leading punctuation.
        if prev.isspace() or prev in "([{\\/=<>&|+-*":
            return False
        return True

    if last_ch != ".":
        return False

    combined = tail_before + core
    # Guard against ellipses (`..`, `...`).
    if len(combined) >= 2 and combined[-2] == ".":
        return False

    before_dot = combined[:-1]
    if not before_dot:
        return False

    # Guard against inline backtick code spans (odd backtick count in rolling tail).
    if before_dot.count("`") % 2 == 1:
        return False

    # Guard against decimals (`3.14`), version numbers (`v2.0`), and numbered lists (`1.`).
    if before_dot[-1].isdigit():
        return False

    # Allow prose quotes/emphasis right before a period (`"done".`, `**done**.`),
    # while still refusing method-call chains (`foo().bar`).
    before_dot_word = before_dot.rstrip("\"'*”’")
    m = _TRAILING_WORD_RE.search(before_dot_word)
    if m is None:
        return False
    word = m.group(1)

    # Guard against single-character initials (`U.S.`, `A.`, `x.y`).
    if len(word) <= 1:
        return False

    # Guard against snake_case, dotted chains (`a.b.`), file paths, URLs, emails, camelCase.
    if any(ch in word for ch in ("_", ".", "/", "\\", "@", ":")):
        return False
    if _CAMEL_CASE_RE.search(word):
        return False

    # Guard against known abbreviations and code receivers (`self.x`, `e.g.`, `Dr.`).
    if word.lower() in _NON_SENTENCE_DOT_PREFIXES:
        return False

    return True


class GracefulThinkingBudgetCriteria:
    """Thinking budget criteria with sentence/paragraph-boundary close.

    Drop-in replacement for ``mlx_vlm.utils.ThinkingBudgetCriteria`` exposing
    all attributes and methods consumed by ``b1_runner``, ``SpeculativeSession``,
    ``BatchGenerator``, ``vlm_engine``, and ``cot_thermostat``.
    """

    def __init__(
        self,
        tokenizer: Any,
        thinking_budget: int,
        thinking_end_token: str = "</think>",
        thinking_start_token: Optional[str] = None,
        enable_thinking: bool = False,
        prompt_preopens_thinking: bool = False,
        *,
        graceful_start_ratio: float = GRACEFUL_START_RATIO,
        min_graceful_budget: int = GRACEFUL_MIN_BUDGET,
    ) -> None:
        self.tokenizer = tokenizer
        self.thinking_budget = int(thinking_budget)
        self.enable_thinking = bool(enable_thinking)
        self.prompt_preopens_thinking = bool(prompt_preopens_thinking)
        self._graceful_start_ratio = float(graceful_start_ratio)
        self._min_graceful_budget = int(min_graceful_budget)

        self.thinking_end_token_id = tokenizer.encode(
            thinking_end_token, add_special_tokens=False
        )[-1]
        self.thinking_start_token_id = (
            tokenizer.encode(thinking_start_token, add_special_tokens=False)[-1]
            if thinking_start_token is not None
            else None
        )

        self._forced_sequence: List[int] = []
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        self._newline_token_id: Optional[int] = (
            int(newline_ids[-1]) if newline_ids else None
        )
        if self._newline_token_id is not None:
            self._forced_sequence.append(self._newline_token_id)
        self._forced_sequence.append(int(self.thinking_end_token_id))
        self._forced_index = 0

        self.in_thinking = self.enable_thinking and self.prompt_preopens_thinking
        self.thinking_token_count = 0
        self.budget_exceeded = False
        self.forced_token_id: Optional[int] = None

        decode_fn = getattr(tokenizer, "decode", None)
        self._decode_fn = decode_fn if callable(decode_fn) else None
        self._tail_text = ""
        self.closed_gracefully = False

    @property
    def soft_threshold(self) -> Optional[int]:
        """Token count at which graceful boundary search begins, or None if disabled."""
        budget = int(self.thinking_budget)
        if budget < self._min_graceful_budget or self._decode_fn is None:
            return None
        thresh = int(budget * self._graceful_start_ratio)
        return max(1, min(thresh, budget - 1))

    def reset_thinking_state(self) -> None:
        """Reset thinking state between generations."""
        self.in_thinking = self.enable_thinking and self.prompt_preopens_thinking
        self.thinking_token_count = 0
        self.budget_exceeded = False
        self._forced_index = 0
        self.forced_token_id = None
        self._tail_text = ""
        self.closed_gracefully = False

    def _decode_piece(self, token_id: int) -> str:
        if self._decode_fn is None:
            return ""
        try:
            text = self._decode_fn([int(token_id)])
        except Exception:
            return ""
        return text if isinstance(text, str) else ""

    def _skip_leading_newline(self) -> None:
        if (
            self._forced_index == 0
            and self._newline_token_id is not None
            and len(self._forced_sequence) >= 2
            and self._forced_sequence[0] == self._newline_token_id
        ):
            self._forced_index = 1

    def __call__(self, token_id: int) -> Optional[int]:
        """Process a token and return a forced token ID if budget exceeded, else None."""
        if (
            self.enable_thinking
            and self.thinking_start_token_id is not None
            and token_id == self.thinking_start_token_id
        ):
            self.in_thinking = True
            self._tail_text = ""
            return None

        if token_id == self.thinking_end_token_id:
            self.in_thinking = False
            self.budget_exceeded = False
            self._forced_index = 0
            self.forced_token_id = None
            self._tail_text = ""
            return None

        if self.in_thinking and not self.budget_exceeded:
            self.thinking_token_count += 1
            soft = self.soft_threshold
            piece = ""
            if soft is not None and self.thinking_token_count >= max(1, soft - TAIL_LOOKBACK):
                piece = self._decode_piece(token_id)

            if self.thinking_token_count > self.thinking_budget:
                self.budget_exceeded = True
                if soft is not None and piece.rstrip(" \t").endswith("\n"):
                    self._skip_leading_newline()
            elif soft is not None and self.thinking_token_count >= soft and piece:
                if _is_clean_newline_boundary(self._tail_text, piece):
                    self.budget_exceeded = True
                    self.closed_gracefully = True
                    self._skip_leading_newline()
                elif _is_clean_sentence_boundary(self._tail_text, piece):
                    self.budget_exceeded = True
                    self.closed_gracefully = True

            if piece:
                combined = self._tail_text + piece
                self._tail_text = (
                    combined[-_MAX_TAIL_CHARS:]
                    if len(combined) > _MAX_TAIL_CHARS
                    else combined
                )

        if self.budget_exceeded and self._forced_index < len(self._forced_sequence):
            forced = self._forced_sequence[self._forced_index]
            self._forced_index += 1
            self.forced_token_id = forced
            return forced

        self.forced_token_id = None
        return None

    def pop_forced_token_id(self) -> Optional[int]:
        """Return and clear the pending forced token ID, if any."""
        if self.forced_token_id is None or not self.enable_thinking:
            return None

        forced_token_id = self.forced_token_id
        self.forced_token_id = None
        return forced_token_id
