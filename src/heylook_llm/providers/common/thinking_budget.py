"""Sentence- and paragraph-boundary thinking budget criteria for MLX.

Implements the same runtime contract as ``mlx_vlm.utils.ThinkingBudgetCriteria``
(used by ``b1_runner``, ``SpeculativeSession``, and ``BatchGenerator``), while
closing on a natural line break or sentence boundary once reasoning enters the
final 15% of ``thinking_budget`` instead of severing a thought mid-word.

Design invariants:
- At the ceiling it behaves exactly like upstream ``ThinkingBudgetCriteria``
  (same ``>`` test): the token that takes the count past ``thinking_budget`` is
  still emitted, so a hard close follows ``thinking_budget + 1`` thinking
  tokens. A graceful close ends at or before ``thinking_budget``.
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

from enum import Enum
import logging
import re
from typing import Any, List, Optional


class ThinkingState(str, Enum):
    """Explicit terminal state machine for thinking-budget enforcement."""

    BEFORE_THINK = "before_think"
    AWAITING_CHANNEL = "awaiting_channel"
    IN_THINK = "in_thinking"
    CLOSING = "closing"
    DONE = "done"


def _encode_single_token(tokenizer: Any, token_text: str) -> Optional[int]:
    """Return the single token ID for ``token_text``, or None if it splits into != 1 token."""
    try:
        ids = tokenizer.encode(token_text, add_special_tokens=False)
    except Exception:
        return None
    if isinstance(ids, (list, tuple)) and len(ids) == 1:
        return int(ids[0])
    return None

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


# Sensitivity profiles for the online `<think>` loop-breaker.
# `short_min_period = 3` avoids false-firing on markdown rules (`----`) or
# indentation; sustained single/2-token runs still trip the n-gram rule.
LOOP_GUARD_PROFILES: dict[str, dict[str, int]] = {
    "standard": {
        "warmup_tokens": 192,
        "window_tokens": 1536,
        "ngram_size": 16,
        "ngram_repeats": 4,
        "short_min_period": 3,
        "short_max_period": 12,
        "short_repeats": 8,
    },
    "strict": {
        "warmup_tokens": 128,
        "window_tokens": 1024,
        "ngram_size": 12,
        "ngram_repeats": 3,
        "short_min_period": 3,
        "short_max_period": 12,
        "short_repeats": 5,
    },
}


# A repeated n-gram only counts as a loop when the text BETWEEN its last two
# sightings also repeats: the span before them must agree position by position
# on at least this share of tokens. A verbatim loop agrees fully and a
# counting loop ("Step 7 ... / Step 8 ...") nearly so; code drafts that restate
# one signature over different bodies do not, and used to trip `standard` on
# the fourth draft (data/perf/loop_guard_false_trip_20261221.json).
_LOOP_SPAN_AGREEMENT = 0.85


class _RollingLoopDetector:
    """Pure-Python O(1)-amortized repeating-span detector over thinking token IDs."""

    def __init__(self, profile: dict[str, int]) -> None:
        self._warmup = int(profile["warmup_tokens"])
        self._window = int(profile["window_tokens"])
        self._ngram_size = int(profile["ngram_size"])
        self._ngram_repeats = int(profile["ngram_repeats"])
        self._short_min = int(profile["short_min_period"])
        self._short_max = int(profile["short_max_period"])
        self._short_repeats = int(profile["short_repeats"])
        self._buf: List[int] = []
        self._total = 0
        self._ngram_positions: dict[tuple[int, ...], List[int]] = {}

    def reset(self) -> None:
        self._buf.clear()
        self._total = 0
        self._ngram_positions.clear()

    def _spans_agree(self, prev: int, last: int) -> bool:
        """Whether the text before sighting `last` repeats the text before that.

        `prev` and `last` are the absolute positions of a repeated n-gram's two
        latest sightings, so `last - prev` is the loop's period P. Compares the P
        tokens ending at `last` with the P tokens before them, position by
        position (`buf[-2P:-P]` against `buf[-P:]` when `last` is the newest
        token). Runs only when an n-gram has reached its repeat count, and stops
        at the first mismatch over the limit. If the buffer no longer holds the
        earlier span, only its retained tail is compared; with none of it left,
        the n-gram count decides alone, as it did before this check existed.
        """
        period = last - prev
        buf = self._buf
        end = len(buf) - (self._total - 1 - last)  # buffer index just past `last`
        span = min(period, end - period)
        if span <= 0:
            return True
        limit = span * (1.0 - _LOOP_SPAN_AGREEMENT)
        mismatches = 0
        for i in range(end - span, end):
            if buf[i] != buf[i - period]:
                mismatches += 1
                if mismatches > limit:
                    return False
        return True

    def observe(self, token_id: int) -> bool:
        buf = self._buf
        buf.append(int(token_id))
        pos = self._total
        self._total = pos + 1

        if len(buf) > self._window * 2:
            del buf[:-self._window]

        window_floor = pos - self._window
        if len(buf) >= self._ngram_size:
            key = tuple(buf[-self._ngram_size:])
            occ = self._ngram_positions.get(key)
            if occ is None:
                self._ngram_positions[key] = [pos]
            else:
                if occ[0] < window_floor:
                    occ = [p for p in occ if p >= window_floor]
                    self._ngram_positions[key] = occ
                if not occ or pos - occ[-1] >= self._ngram_size:
                    occ.append(pos)
                if (
                    self._total >= self._warmup
                    and len(occ) >= self._ngram_repeats
                    and self._spans_agree(occ[-2], occ[-1])
                ):
                    return True

        if self._total % self._window == 0 and self._ngram_positions:
            stale_keys = [
                k for k, v in self._ngram_positions.items() if not v or v[-1] < window_floor
            ]
            for k in stale_keys:
                del self._ngram_positions[k]

        if self._total >= self._warmup:
            buf_len = len(buf)
            for p in range(self._short_min, self._short_max + 1):
                need = p * self._short_repeats
                if buf_len >= need:
                    unit = buf[-p:]
                    if len(set(unit)) >= 2 and buf[-need:] == unit * self._short_repeats:
                        return True

        return False


class GracefulThinkingBudgetCriteria:
    """Thinking budget criteria with sentence/paragraph-boundary close and optional loop-breaker.

    Drop-in replacement for ``mlx_vlm.utils.ThinkingBudgetCriteria`` exposing
    all attributes and methods consumed by ``b1_runner``, ``SpeculativeSession``,
    ``BatchGenerator``, ``vlm_engine``, and ``layer_cd``.
    """

    def __init__(
        self,
        tokenizer: Any,
        thinking_budget: Optional[int] = None,
        thinking_end_token: str = "</think>",
        thinking_start_token: Optional[str] = None,
        enable_thinking: bool = False,
        prompt_preopens_thinking: bool = False,
        *,
        graceful_start_ratio: float = GRACEFUL_START_RATIO,
        min_graceful_budget: int = GRACEFUL_MIN_BUDGET,
        loop_guard: Optional[str] = None,
        close_sequence: Optional[str] = None,
        phase_session: Any = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.thinking_budget: Optional[int] = (
            int(thinking_budget) if thinking_budget is not None else None
        )
        self.enable_thinking = bool(enable_thinking)
        self.prompt_preopens_thinking = bool(prompt_preopens_thinking)
        self._graceful_start_ratio = float(graceful_start_ratio)
        self._min_graceful_budget = int(min_graceful_budget)

        self.loop_guard: Optional[str] = (
            loop_guard if loop_guard in LOOP_GUARD_PROFILES else None
        )
        self._loop_detector: Optional[_RollingLoopDetector] = (
            _RollingLoopDetector(LOOP_GUARD_PROFILES[self.loop_guard])
            if self.loop_guard is not None
            else None
        )
        self.loop_triggered: bool = False
        self.loop_trigger_token: Optional[int] = None

        self._is_channel_hop: bool = close_sequence is not None
        self._phase_session: Any = phase_session
        self._initial_phase_session: Any = (
            phase_session.clone() if (phase_session is not None and callable(getattr(phase_session, "clone", None))) else None
        )

        self.disabled: bool = False
        self._forced_sequence: List[int] = []
        self._newline_token_id: Optional[int] = None
        self._forced_index = 0
        self.thinking_token_count = 0
        self.forced_token_id: Optional[int] = None

        decode_fn = getattr(tokenizer, "decode", None)
        self._decode_fn = decode_fn if callable(decode_fn) else None
        self._tail_text = ""

        if self._is_channel_hop:
            self.thinking_end_token_id: Optional[int] = None
            self.thinking_start_token_id: Optional[int] = None
            self._requires_thought_channel: bool = False
            seq_ids: List[int] = []
            try:
                raw_ids = tokenizer.encode(close_sequence, add_special_tokens=False)
                seq_ids = [int(t) for t in raw_ids] if raw_ids else []
            except Exception:
                seq_ids = []
            if not seq_ids or self._phase_session is None:
                logging.warning(
                    "GracefulThinkingBudgetCriteria disabled: channel-hop close_sequence %r "
                    "could not be encoded or phase_session is missing",
                    close_sequence,
                )
                self.disabled = True
                self.enable_thinking = False
                self.loop_guard = None
                self._loop_detector = None
                self._state: ThinkingState = ThinkingState.DONE
                return
            self._forced_sequence = seq_ids
            if self._phase_session.in_thinking:
                self.prompt_preopens_thinking = True
            self._state = self._initial_state()
            return

        self.thinking_end_token_id = _encode_single_token(
            tokenizer, thinking_end_token
        )
        self.thinking_start_token_id = (
            _encode_single_token(tokenizer, thinking_start_token)
            if thinking_start_token is not None
            else None
        )
        self._requires_thought_channel = thinking_start_token == "<|channel>"

        if self.thinking_end_token_id is None or (
            thinking_start_token is not None and self.thinking_start_token_id is None
        ):
            bad_marker = (
                thinking_end_token
                if self.thinking_end_token_id is None
                else thinking_start_token
            )
            logging.warning(
                "GracefulThinkingBudgetCriteria disabled: marker %r did not encode to a single token",
                bad_marker,
            )
            self.disabled = True
            self.enable_thinking = False
            self.loop_guard = None
            self._loop_detector = None
            self._state = ThinkingState.DONE
            return

        newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        self._newline_token_id = int(newline_ids[-1]) if newline_ids else None
        if self._newline_token_id is not None:
            self._forced_sequence.append(self._newline_token_id)
        self._forced_sequence.append(int(self.thinking_end_token_id))

        self._state = self._initial_state()

    def _initial_state(self) -> ThinkingState:
        if self.disabled or not self.enable_thinking:
            return ThinkingState.DONE
        if self.prompt_preopens_thinking:
            return ThinkingState.IN_THINK
        return ThinkingState.BEFORE_THINK

    @property
    def state(self) -> ThinkingState:
        return self._state

    @property
    def in_thinking(self) -> bool:
        return self._state in (ThinkingState.IN_THINK, ThinkingState.CLOSING)

    @in_thinking.setter
    def in_thinking(self, value: bool) -> None:
        if value:
            if not self.disabled:
                self._state = ThinkingState.IN_THINK
        elif self._state in (ThinkingState.IN_THINK, ThinkingState.CLOSING):
            self._state = ThinkingState.DONE

    @property
    def budget_exceeded(self) -> bool:
        return self._state == ThinkingState.CLOSING

    @budget_exceeded.setter
    def budget_exceeded(self, value: bool) -> None:
        if value and not self.disabled:
            self._state = ThinkingState.CLOSING
        elif not value and self._state == ThinkingState.CLOSING:
            self._state = ThinkingState.DONE

    def observe_standby_token(self, token_id: int) -> None:
        """Track thinking open/close transitions for standby ``end_thinking_criteria``.

        Never revives terminal ``DONE`` and respects Gemma 4's ``AWAITING_CHANNEL``
        gate, consecutive ``<|channel><|channel>thought`` tokens, and parser-driven
        recipient-channel transitions (Muse ``to=self<|message|>`` -> ``<|eom|>``).
        """
        if self.disabled or self._state == ThinkingState.DONE:
            return
        if self._phase_session is not None:
            self._phase_session.observe_token(token_id)
            if self._state == ThinkingState.BEFORE_THINK and self._phase_session.in_thinking:
                self._state = ThinkingState.IN_THINK
            elif self._state == ThinkingState.IN_THINK and not self._phase_session.in_thinking:
                self._enter_done()
            return
        if self._state == ThinkingState.BEFORE_THINK:
            if (
                self.thinking_start_token_id is not None
                and token_id == self.thinking_start_token_id
            ):
                if self._requires_thought_channel:
                    self._state = ThinkingState.AWAITING_CHANNEL
                else:
                    self._state = ThinkingState.IN_THINK
            elif not self._requires_thought_channel and token_id == self.thinking_end_token_id:
                self._enter_done()
        elif self._state == ThinkingState.AWAITING_CHANNEL:
            piece = self._decode_piece(token_id).strip().lower()
            if piece == "thought" or piece.startswith("thought"):
                self._state = ThinkingState.IN_THINK
            elif (
                self.thinking_start_token_id is not None
                and token_id == self.thinking_start_token_id
            ):
                self._state = ThinkingState.AWAITING_CHANNEL
            else:
                self._state = ThinkingState.BEFORE_THINK
        elif self._state == ThinkingState.IN_THINK:
            if token_id == self.thinking_end_token_id:
                self._enter_done()

    def force_close(self) -> Optional[int]:
        """Immediately transition ``IN_THINK -> CLOSING`` and return the next forced token ID."""
        if self.disabled or self._state != ThinkingState.IN_THINK:
            return None
        self.thinking_budget = 0
        self._state = ThinkingState.CLOSING
        if self._forced_index < len(self._forced_sequence):
            forced = self._forced_sequence[self._forced_index]
            self._forced_index += 1
            self.forced_token_id = None
            return int(forced)
        self._state = ThinkingState.DONE
        return None

    @property
    def soft_threshold(self) -> Optional[int]:
        """Token count at which graceful boundary search begins, or None if disabled."""
        if self.thinking_budget is None:
            return None
        budget = int(self.thinking_budget)
        if budget < self._min_graceful_budget or self._decode_fn is None:
            return None
        thresh = int(budget * self._graceful_start_ratio)
        return max(1, min(thresh, budget - 1))

    def reset_thinking_state(self) -> None:
        """Reset thinking state between generations."""
        if self._initial_phase_session is not None:
            self._phase_session = self._initial_phase_session.clone()
        self._state = self._initial_state()
        self.thinking_token_count = 0
        self._forced_index = 0
        self.forced_token_id = None
        self._tail_text = ""
        self.loop_triggered = False
        self.loop_trigger_token = None
        if self._loop_detector is not None:
            self._loop_detector.reset()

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

    def _enter_done(self) -> None:
        self._state = ThinkingState.DONE
        self._forced_index = 0
        self.forced_token_id = None
        self._tail_text = ""
        if self._loop_detector is not None:
            self._loop_detector.reset()

    def __call__(self, token_id: int) -> Optional[int]:
        """Process a token and return a forced token ID if budget/loop triggered, else None."""
        if self.disabled or not self.enable_thinking or self._state == ThinkingState.DONE:
            self.forced_token_id = None
            return None

        if self._state == ThinkingState.BEFORE_THINK:
            if self._phase_session is not None:
                self._phase_session.observe_token(token_id)
                if self._phase_session.in_thinking:
                    self._state = ThinkingState.IN_THINK
                    self._tail_text = ""
                    if self._loop_detector is not None:
                        self._loop_detector.reset()
                self.forced_token_id = None
                return None
            if (
                self.thinking_start_token_id is not None
                and token_id == self.thinking_start_token_id
            ):
                if self._requires_thought_channel:
                    self._state = ThinkingState.AWAITING_CHANNEL
                else:
                    self._state = ThinkingState.IN_THINK
                    self._tail_text = ""
                    if self._loop_detector is not None:
                        self._loop_detector.reset()
                self.forced_token_id = None
                return None
            if not self._requires_thought_channel and token_id == self.thinking_end_token_id:
                self._enter_done()
                return None
            self.forced_token_id = None
            return None

        if self._state == ThinkingState.AWAITING_CHANNEL:
            piece = self._decode_piece(token_id).strip().lower()
            if piece == "thought" or piece.startswith("thought"):
                self._state = ThinkingState.IN_THINK
                self._tail_text = ""
                if self._loop_detector is not None:
                    self._loop_detector.reset()
            elif (
                self.thinking_start_token_id is not None
                and token_id == self.thinking_start_token_id
            ):
                self._state = ThinkingState.AWAITING_CHANNEL
            else:
                self._state = ThinkingState.BEFORE_THINK
            self.forced_token_id = None
            return None

        if self._state == ThinkingState.IN_THINK:
            if self._phase_session is not None:
                self._phase_session.observe_token(token_id)
                if not self._phase_session.in_thinking:
                    self._enter_done()
                    return None
            elif token_id == self.thinking_end_token_id:
                self._enter_done()
                return None

            self.thinking_token_count += 1
            soft = self.soft_threshold
            piece = ""
            if soft is not None and self.thinking_token_count >= max(1, soft - TAIL_LOOKBACK):
                piece = self._decode_piece(token_id)

            triggered = False
            if self.thinking_budget is not None and self.thinking_token_count > self.thinking_budget:
                triggered = True
                if soft is not None and piece.rstrip(" \t").endswith("\n"):
                    self._skip_leading_newline()
            elif soft is not None and self.thinking_token_count >= soft and piece:
                if _is_clean_newline_boundary(self._tail_text, piece):
                    triggered = True
                    self._skip_leading_newline()
                elif _is_clean_sentence_boundary(self._tail_text, piece):
                    triggered = True

            if (
                not triggered
                and self._loop_detector is not None
                and self._loop_detector.observe(int(token_id))
            ):
                triggered = True
                self.loop_triggered = True
                self.loop_trigger_token = self.thinking_token_count
                trigger_piece = piece or self._decode_piece(token_id)
                if trigger_piece.rstrip(" \t").endswith("\n"):
                    self._skip_leading_newline()

            if piece:
                combined = self._tail_text + piece
                self._tail_text = (
                    combined[-_MAX_TAIL_CHARS:]
                    if len(combined) > _MAX_TAIL_CHARS
                    else combined
                )

            if triggered:
                self._state = ThinkingState.CLOSING
            else:
                self.forced_token_id = None
                return None

        # ThinkingState.CLOSING:
        # Once we have started emitting our forced close sequence (_forced_index > 0),
        # drain it unconditionally to the end (critical for multi-token channel hops
        # whose token 0 is <|eom|> and would otherwise look like a natural close).
        if self._forced_index == 0:
            if self._phase_session is None and token_id == self.thinking_end_token_id:
                self._enter_done()
                return None
        elif self._phase_session is not None:
            self._phase_session.observe_token(token_id)

        if self._forced_index < len(self._forced_sequence):
            forced = self._forced_sequence[self._forced_index]
            self._forced_index += 1
            self.forced_token_id = forced
            return forced

        self._enter_done()
        return None

    def pop_forced_token_id(self) -> Optional[int]:
        """Return and clear the pending forced token ID, if any."""
        if self.forced_token_id is None or not self.enable_thinking:
            return None

        forced_token_id = self.forced_token_id
        self.forced_token_id = None
        return forced_token_id
