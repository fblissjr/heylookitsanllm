"""Format-aware reasoning parser.

Reads format from the model's own ``chat_template`` + ``tokenizer_config.json``
(plus ``tokenizer.json``) via ``ModelTemplateInfo`` rather than probing the
tokenizer's runtime API. Some tokenizers mark control tokens
``"special": true`` in ``added_tokens_decoder`` but don't always advertise
them through ``tokenizer.all_special_tokens``, so the template + tokenizer
files on disk are the reliable source of truth.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from typing import Any, Protocol

ParserDelta = tuple[str, str]  # ("content" | "thinking", text)


class ReasoningParser(Protocol):
    def process_chunk(
        self, text: str, token_id: int | None = None
    ) -> list[ParserDelta]: ...
    def flush(self) -> list[ParserDelta]: ...
    def reset(self) -> None: ...


# Declared-specials stripping is ONE implementation for all four parsers:
# they route text, ``StripSpecials`` filters it (composed by
# ``select_reasoning_parser``). Design + history: docs/parser_strip_unification.md.
@lru_cache(maxsize=16)
def _compile_strip_pattern(strip_tokens: frozenset[str]) -> re.Pattern | None:
    """Alternation regex over the declared specials, sorted longest-first so
    ``<|endoftext|>`` wins over a substring match inside it. Returns None for
    the empty set -- callers check and skip the sub().

    Cached: parsers are instantiated per request, and for models like Mistral
    (~1000 reserved tokens) building this alternation isn't free. The compiled
    pattern is stateless, so sharing it across parser instances is safe --
    only parser BUFFERS must be per-request."""
    if not strip_tokens:
        return None
    ordered = sorted(strip_tokens, key=len, reverse=True)
    return re.compile("|".join(re.escape(t) for t in ordered))


@lru_cache(maxsize=16)
def _partial_prefixes(strip_tokens: frozenset[str]) -> tuple[frozenset[str], int]:
    """Every PROPER prefix of every declared special, plus the longest
    special's length -- the holdback's lookup table.

    A text tail that is a proper prefix of some special may still grow into
    that special on the next delta, so it must be held back rather than
    emitted. Membership in a precomputed set keeps the per-delta cost at
    ``O(max_token_len)`` lookups even for Mistral-sized token sets; cached
    for the same reason as the strip pattern (both are stateless)."""
    prefixes = {t[:i] for t in strip_tokens for i in range(1, len(t))}
    return frozenset(prefixes), max((len(t) for t in strip_tokens), default=0)


def _strip_specials(text: str, pattern: re.Pattern | None) -> str:
    if pattern is None or not text:
        return text
    return pattern.sub("", text)


class StripSpecials:
    """Declared-specials filter every routing parser composes.

    Wraps a ``ReasoningParser`` and removes ``strip_tokens`` from the text it
    routes -- the defense against fast-detokenizer leaks of control tokens
    into user-visible output. Stripping happens AFTER routing, so the inner
    parser sees the raw stream its state machine was written for.

    The rolling per-kind holdback is the reason this is a wrapper and not a
    per-parser ``sub()``: an inner parser's own buffering can emit
    ``<|reserved_2`` and ``00000|>`` in separate deltas, and a per-delta
    sub() misses both halves. The held-back tail is the longest suffix that
    is still a proper prefix of some declared special -- sized by the STRIP
    SET, so it is correct no matter how long a special is relative to the
    inner parser's own structural tokens.
    """

    def __init__(self, inner: ReasoningParser, strip_tokens: frozenset[str]):
        self.inner = inner
        self._pattern = _compile_strip_pattern(strip_tokens)
        self._prefixes, self._max_len = _partial_prefixes(strip_tokens)
        self._pend_kind: str | None = None
        self._pend = ""

    def process_chunk(
        self, text: str, token_id: int | None = None
    ) -> list[ParserDelta]:
        return self._clean(self.inner.process_chunk(text, token_id))

    def flush(self) -> list[ParserDelta]:
        return self._clean(self.inner.flush(), final=True)

    def reset(self) -> None:
        self.inner.reset()
        self._pend = ""
        self._pend_kind = None

    def _holdback_len(self, buf: str) -> int:
        """Length of the trailing run of ``buf`` that could still grow into a
        declared special (longest such suffix, 0 if none)."""
        for i in range(max(0, len(buf) - (self._max_len - 1)), len(buf)):
            if buf[i:] in self._prefixes:
                return len(buf) - i
        return 0

    def _flush_pend(self, out: list[ParserDelta]) -> None:
        if self._pend and self._pend_kind is not None:
            cleaned = _strip_specials(self._pend, self._pattern)
            if cleaned:
                out.append((self._pend_kind, cleaned))
        self._pend = ""
        self._pend_kind = None

    def _clean(
        self, deltas: list[ParserDelta], final: bool = False
    ) -> list[ParserDelta]:
        if self._pattern is None:
            return [d for d in deltas if d[1]]
        out: list[ParserDelta] = []
        for kind, text in deltas:
            # a pending tail belongs to the kind it was routed under: flush it
            # before the stream switches channels so ordering is preserved
            if self._pend_kind is not None and kind != self._pend_kind:
                self._flush_pend(out)
            self._pend_kind = kind
            # sub() removes only COMPLETE tokens, so carrying stripped text
            # forward is safe; partials survive into the held tail below
            buf = _strip_specials(self._pend + text, self._pattern)
            keep = self._holdback_len(buf)
            self._pend = buf[len(buf) - keep:] if keep else ""
            emit = buf[: len(buf) - keep] if keep else buf
            if emit:
                out.append((kind, emit))
        if final:
            self._flush_pend(out)
        return out


def _safe_prefix_len(buffer: str, max_token_len: int, final: bool) -> int:
    """How much of ``buffer`` can be emitted without splitting a STRUCTURAL
    control token (a different concern from declared-specials stripping:
    these tokens drive the state machine, so they may never be handed to a
    routing branch half-formed). Everything is safe on the final drain."""
    if final:
        return len(buffer)
    scan_start = max(0, len(buffer) - (max_token_len - 1))
    for i in range(scan_start, len(buffer)):
        if buffer[i] == "<":
            return i
    return len(buffer)


def _strip_partial_token(text: str, control_tokens: tuple[str, ...]) -> str:
    """Drop a trailing PARTIAL structural control token before a final drain.

    The final drain emits the whole buffer, so an abort landing mid-token
    would otherwise flush literal garbage (``<|chan`` for harmony, ``<chan``
    for gemma's close token). Membership-based rather than shape-based so it
    generalizes to any control-token set; a COMPLETE trailing token is left
    alone for the drain loop to consume.

    This is a GUESS about text the model never finished, so it is kept as
    narrow as possible: a bare trailing ``<`` is real output far more often
    than a control token truncated at exactly one character (comparisons,
    code, math), while ``<|`` and longer are essentially never natural text
    for these models. That two-character floor is what makes "text carrying
    no structural tokens survives intact" hold -- see TestParserInvariants."""
    idx = text.rfind("<")
    if idx == -1:
        return text
    tail = text[idx:]
    if tail in control_tokens:
        return text
    if len(tail) >= 2 and any(t.startswith(tail) for t in control_tokens):
        return text[:idx]
    return text


class _BufferedChannelParser:
    """Shared rolling-buffer base for structural channel reasoning parsers.

    Subclasses declare ``_control_tokens`` and ``_max_token_len``, override
    ``reset()`` and ``_drain_buffer(final)``, and inherit uniform chunk
    accumulation, partial-token stripping on final flush, and non-empty delta
    filtering.
    """

    _control_tokens: tuple[str, ...] = ()
    _max_token_len: int = 1

    def __init__(self) -> None:
        self._buffer = ""

    def process_chunk(
        self, text: str, token_id: int | None = None
    ) -> list[ParserDelta]:
        del token_id
        if not text:
            return []
        self._buffer += text
        return self._drain(final=False)

    def flush(self) -> list[ParserDelta]:
        return self._drain(final=True)

    def _safe_prefix(self, final: bool) -> int:
        return _safe_prefix_len(self._buffer, self._max_token_len, final)

    def _drain(self, final: bool) -> list[ParserDelta]:
        if final and self._control_tokens:
            # The drain loop emits the whole buffer when final -- drop a
            # trailing partial control token first so an abort mid-token never
            # flushes literal fragments like "<|chan" or "<chan".
            self._buffer = _strip_partial_token(self._buffer, self._control_tokens)
        return [d for d in self._drain_buffer(final=final) if d[1]]

    def _drain_buffer(self, final: bool) -> list[ParserDelta]:  # pragma: no cover
        raise NotImplementedError


class PassThroughParser:
    """No reasoning structure. Text -> content."""

    def process_chunk(
        self, text: str, token_id: int | None = None
    ) -> list[ParserDelta]:
        return [("content", text)] if text else []

    def flush(self) -> list[ParserDelta]:
        return []

    def reset(self) -> None:
        pass


# Structural control tokens for the OpenAI harmony multi-channel format.
# Presence of ``<|channel|>`` + ``<|message|>`` literals in the chat
# template triggers harmony parsing (see ``ModelTemplateInfo.has_harmony_structure``).
_HARMONY_CONTROL_TOKENS = (
    "<|start|>",
    "<|end|>",
    "<|channel|>",
    "<|message|>",
    "<|return|>",
    "<|call|>",
)
_HARMONY_MAX_TOKEN_LEN = max(len(t) for t in _HARMONY_CONTROL_TOKENS)
_HARMONY_CONTROL_PATTERN = re.compile(
    "|".join(re.escape(t) for t in _HARMONY_CONTROL_TOKENS)
)
_HARMONY_ANALYSIS_CHANNELS = frozenset({"analysis", "commentary"})


class HarmonyChannelParser(_BufferedChannelParser):
    """OpenAI harmony multi-channel parser.

    State machine over a rolling buffer. ``preamble`` exists separately from
    ``outside`` as a safety net for models that emit free text before the
    first ``<|start|>`` -- that text routes to content rather than being
    discarded. Non-structural specials leaking into a message payload are
    handled by ``StripSpecials``, not here.
    """

    _control_tokens = _HARMONY_CONTROL_TOKENS
    _max_token_len = _HARMONY_MAX_TOKEN_LEN

    def __init__(self, initial_thinking: bool = False):
        # ``initial_thinking``: the stream starts INSIDE the analysis channel
        # (v1.79.63) -- the provider re-opened ``<|channel|>analysis<|message|>``
        # and appended a partial trace to resume, so the first token is
        # reasoning, not preamble.
        self._initial_thinking = initial_thinking
        self.reset()

    def reset(self) -> None:
        self._buffer = ""
        self._channel_name_buf = ""
        if self._initial_thinking:
            self._state = "in_message"
            self._current_channel = "analysis"
        else:
            self._state = "preamble"
            self._current_channel = None

    def _drain_buffer(self, final: bool) -> list[ParserDelta]:
        out: list[ParserDelta] = []
        progress = True
        while progress:
            progress = False

            if self._state == "preamble" or self._state == "outside":
                idx, token = self._find_next_control_token()
                if idx is not None and token is not None:
                    if self._state == "preamble" and idx > 0:
                        out.append(("content", self._buffer[:idx]))
                    self._buffer = self._buffer[idx + len(token):]
                    self._consume_control_token(token)
                    progress = True
                else:
                    safe_len = self._safe_prefix(final)
                    if safe_len > 0:
                        if self._state == "preamble":
                            out.append(("content", self._buffer[:safe_len]))
                        self._buffer = self._buffer[safe_len:]
                        progress = True

            elif self._state == "in_channel":
                msg_idx = self._buffer.find("<|message|>")
                if msg_idx != -1:
                    self._channel_name_buf += self._buffer[:msg_idx]
                    self._current_channel = self._channel_name_buf.strip()
                    self._channel_name_buf = ""
                    self._buffer = self._buffer[msg_idx + len("<|message|>"):]
                    self._state = "in_message"
                    progress = True
                else:
                    safe_len = self._safe_prefix(final)
                    if safe_len > 0:
                        self._channel_name_buf += self._buffer[:safe_len]
                        self._buffer = self._buffer[safe_len:]
                        progress = True

            elif self._state == "in_message":
                idx, token = self._find_next_control_token()
                if idx is not None and token is not None:
                    if idx > 0:
                        out.append(self._route_text(self._buffer[:idx]))
                    self._buffer = self._buffer[idx + len(token):]
                    self._consume_control_token(token)
                    progress = True
                else:
                    safe_len = self._safe_prefix(final)
                    if safe_len > 0:
                        out.append(self._route_text(self._buffer[:safe_len]))
                        self._buffer = self._buffer[safe_len:]
                        progress = True

        # The buffer itself is always empty after a final drain (every state's
        # else-branch consumes buffer[:len(buffer)] when final). The channel
        # NAME buffer is not: a turn that ended between <|channel|> and
        # <|message|> left model text in it, and dropping that is text loss --
        # see GemmaChannelParser._drain_buffer for the live case that proved it.
        if final and self._state == "in_channel" and self._channel_name_buf:
            out.append(("content", self._channel_name_buf))
            self._channel_name_buf = ""

        return out

    @property
    def in_thinking(self) -> bool:
        return self._state == "in_message" and self._current_channel in _HARMONY_ANALYSIS_CHANNELS

    def _find_next_control_token(self) -> tuple[int | None, str | None]:
        m = _HARMONY_CONTROL_PATTERN.search(self._buffer)
        if m is None:
            return None, None
        return m.start(), m.group()

    def _consume_control_token(self, token: str) -> None:
        if token == "<|channel|>":
            self._channel_name_buf = ""
            self._state = "in_channel"
        elif token == "<|message|>":
            if self._current_channel is None:
                self._current_channel = "final"
            self._state = "in_message"
        else:  # <|start|>, <|end|>, <|return|>, <|call|>
            self._state = "outside"

    def _route_text(self, text: str) -> ParserDelta:
        if self._current_channel in _HARMONY_ANALYSIS_CHANNELS:
            return ("thinking", text)
        return ("content", text)


# Recipient channels (Muse): every assistant message is addressed in its
# header, ``<|start|>assistant to=RECIPIENT<|message|>BODY`` closed by
# ``<|eom|>`` (more messages follow) or ``<|eot|>`` (turn over). ``to=self`` is
# reasoning; ``to=user``, a tool recipient, or no recipient is content. The
# generation prompt ends at ``<|start|>assistant``, so a fresh stream opens
# with the rest of a header (`` to=self<|message|>``).
_RECIPIENT_CONTROL_TOKENS = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>")
_RECIPIENT_MAX_TOKEN_LEN = max(len(t) for t in _RECIPIENT_CONTROL_TOKENS)
_RECIPIENT_CONTROL_PATTERN = re.compile(
    "|".join(re.escape(t) for t in _RECIPIENT_CONTROL_TOKENS)
)
_RECIPIENT_PATTERN = re.compile(r"to=(\S+)")
# What the head of a fresh stream may hold while it can still be a header, and
# every prefix of it: a model that answers with no header at all must not have
# its text held back waiting for a ``<|message|>`` that never comes.
_RECIPIENT_LEAD_HEADER = re.compile(r"\s*(to=\S+)?\s*")
_RECIPIENT_LEAD_PREFIX = re.compile(r"\s*(t|to|to=\S*\s*)?")
_RECIPIENT_THINKING = "self"


class RecipientChannelParser(_BufferedChannelParser):
    """Recipient-addressed channel parser (Muse).

    ``lead`` is the head of a fresh stream, which continues the header the
    generation prompt opened; text there that cannot be a header is content.
    ``header`` follows a ``<|start|>`` the model emitted and is structural up
    to the next control token. ``outside`` is between a closed message and the
    next ``<|start|>``.
    """

    _control_tokens = _RECIPIENT_CONTROL_TOKENS
    _max_token_len = _RECIPIENT_MAX_TOKEN_LEN

    def __init__(self, initial_thinking: bool = False, continuing: bool = False):
        # ``initial_thinking``: the provider re-opened `` to=self<|message|>``
        # and appended a partial trace, so the first token is reasoning.
        # ``continuing``: no generation prompt was rendered; the stream starts
        # inside the final message's content.
        self._initial_thinking = initial_thinking
        self._continuing = continuing
        self.reset()

    def reset(self) -> None:
        self._buffer = ""
        self._header_buf = ""
        if self._initial_thinking:
            self._state, self._recipient = "in_message", _RECIPIENT_THINKING
        elif self._continuing:
            self._state, self._recipient = "in_message", None
        else:
            self._state, self._recipient = "lead", None

    def _drain_buffer(self, final: bool) -> list[ParserDelta]:
        out: list[ParserDelta] = []
        progress = True
        while progress:
            progress = False
            m = _RECIPIENT_CONTROL_PATTERN.search(self._buffer)
            safe_len = m.start() if m else self._safe_prefix(final)
            head = self._buffer[:safe_len]

            if self._state == "lead":
                if m is not None and _RECIPIENT_LEAD_HEADER.fullmatch(head):
                    self._consume(head, m.group())
                    progress = True
                elif m is not None or not _RECIPIENT_LEAD_PREFIX.fullmatch(head):
                    # not a header: the model answered without one
                    self._state, self._recipient = "in_message", None
                    progress = True
                elif final and head:
                    # header-shaped text and the stream ended: nothing is lost
                    out.append(("content", head))
                    self._buffer = ""

            elif self._state == "in_message":
                if head:
                    out.append(self._route_text(head))
                if m is not None:
                    self._consume(head, m.group(), header=False)
                    progress = True
                elif head:
                    self._buffer = self._buffer[safe_len:]
                    progress = True

            else:  # header, outside: structural up to the next control token
                if m is not None:
                    self._consume(head, m.group(), header=self._state == "header")
                    progress = True
                elif safe_len > 0:
                    if self._state == "header":
                        self._header_buf += head
                    self._buffer = self._buffer[safe_len:]
                    progress = True

        return out

    def _consume(self, head: str, token: str, header: bool = True) -> None:
        """Drop ``head`` and ``token`` from the buffer and move to the state
        ``token`` opens. ``header``: ``head`` is header text, read for its
        recipient when ``token`` is the ``<|message|>`` that ends it."""
        self._buffer = self._buffer[len(head) + len(token):]
        if token == "<|message|>":
            if header:
                found = _RECIPIENT_PATTERN.search(self._header_buf + head)
                self._recipient = found.group(1) if found else None
            self._state = "in_message"
        elif token == "<|start|>":
            self._state = "header"
        else:  # <|eom|>, <|eot|>
            self._state = "outside"
        self._header_buf = ""

    @property
    def in_thinking(self) -> bool:
        return self._state == "in_message" and self._recipient == _RECIPIENT_THINKING

    def _route_text(self, text: str) -> ParserDelta:
        if self._recipient == _RECIPIENT_THINKING:
            return ("thinking", text)
        return ("content", text)


# Message frames (Inkling 2): every output segment is its own message,
# ``<|message_model|>[recipient]<|content_KIND|>body<|end_message|>``. The
# ``thinking`` kind is reasoning, ``text`` is the reply, and
# ``invoke_tool_json`` is a tool call addressed to the function it names. The
# generation prompt opens nothing, so a fresh stream starts outside a message.
_FRAME_OPEN = "<|message_model|>"
_FRAME_END = "<|end_message|>"
_FRAME_THINKING = "thinking"
_FRAME_TOOL = "invoke_tool_json"
_FRAME_CONTROL_PATTERN = re.compile(
    re.escape(_FRAME_OPEN) + "|" + re.escape(_FRAME_END) + r"|<\|content_([a-z_]+)\|>"
)
# The kinds the template renders, for the partial-token strip at an abort.
_FRAME_CONTROL_TOKENS = (_FRAME_OPEN, _FRAME_END, "<|content_thinking|>",
                         "<|content_text|>", f"<|content_{_FRAME_TOOL}|>")
# Holdback for the ``<|content_KIND|>`` family, whose kinds are open-ended.
_FRAME_MAX_TOKEN_LEN = 40


class MessageFrameParser(_BufferedChannelParser):
    """Message-frame parser (Inkling 2).

    ``outside`` is between messages (and the head of a fresh stream): text
    there is content. ``header`` follows ``<|message_model|>`` and runs to the
    ``<|content_KIND|>`` that names the body. ``body`` routes by kind until
    ``<|end_message|>``.

    A tool-call message is passed through VERBATIM as content, frame and all:
    the tool extractor downstream (mlx-vlm's ``inkling`` module, whose
    ``tool_call_start``/``tool_call_end`` are this frame's open and end
    tokens) needs the whole message to find and parse it, and
    ``tool_calling._TOOL_PRESERVE_TOKENS`` keeps the frame tokens through the
    declared-specials strip when a request carries tools.
    """

    _control_tokens = _FRAME_CONTROL_TOKENS
    _max_token_len = _FRAME_MAX_TOKEN_LEN

    def __init__(self, initial_thinking: bool = False):
        # ``initial_thinking``: the provider re-opened a thinking message
        # (``thinking_resume_opener``) and appended a partial trace.
        self._initial_thinking = initial_thinking
        self.reset()

    @property
    def in_thinking(self) -> bool:
        return self._state == "body" and self._kind == _FRAME_THINKING

    def reset(self) -> None:
        self._buffer = ""
        self._header_buf = ""
        if self._initial_thinking:
            self._state, self._kind = "body", _FRAME_THINKING
        else:
            self._state, self._kind = "outside", None

    def _drain_buffer(self, final: bool) -> list[ParserDelta]:
        out: list[ParserDelta] = []
        progress = True
        while progress:
            progress = False
            m = _FRAME_CONTROL_PATTERN.search(self._buffer)
            safe_len = m.start() if m else self._safe_prefix(final)
            head = self._buffer[:safe_len]

            if self._state == "header":
                self._header_buf += head
            elif head:
                out.append(self._route_text(head))
            if m is None:
                if safe_len > 0:
                    self._buffer = self._buffer[safe_len:]
                    progress = True
                continue

            self._buffer = self._buffer[m.end():]
            progress = True
            token, kind = m.group(), m.group(1)
            if kind is not None:
                # a body opens, with or without a header before it
                if kind == _FRAME_TOOL:
                    out.append(("content", _FRAME_OPEN + self._header_buf + token))
                self._state, self._kind, self._header_buf = "body", kind, ""
                continue
            if self._state == "header" and self._header_buf:
                # a header the model never finished is not structure: keep it
                out.append(("content", self._header_buf))
            elif self._state == "body" and self._kind == _FRAME_TOOL:
                out.append(("content", _FRAME_END))
            self._header_buf = ""
            if token == _FRAME_OPEN:
                self._state, self._kind = "header", None
            else:  # <|end_message|>
                self._state, self._kind = "outside", None

        # Same lesson as gemma's spurious channel-open: header text left at the
        # end of the turn is the model's output, not structure. It goes to
        # content rather than being dropped.
        if final and self._state == "header" and self._header_buf:
            out.append(("content", self._header_buf))
            self._header_buf = ""

        return out

    def _route_text(self, text: str) -> ParserDelta:
        if self._kind == _FRAME_THINKING:
            return ("thinking", text)
        return ("content", text)


# Gemma-4 canonical channel format: `<|channel>NAME\n BODY <channel|>` emitted
# inline in the model turn. Single-token delimiters (no <|message|>); the
# `thought` channel is reasoning, text outside channels is content.
_GEMMA_CONTROL_TOKENS = ("<|channel>", "<channel|>")
_GEMMA_MAX_TOKEN_LEN = max(len(t) for t in _GEMMA_CONTROL_TOKENS)
_GEMMA_CONTROL_PATTERN = re.compile(
    "|".join(re.escape(t) for t in _GEMMA_CONTROL_TOKENS)
)
_GEMMA_THINKING_CHANNELS = frozenset({"thought"})


class GemmaChannelParser(_BufferedChannelParser):
    """Gemma-4 channel parser.

    Simpler state machine than harmony: content is the default state (the
    model turn starts as visible text unless the model opens a channel), the
    channel name runs from ``<|channel>`` to the first newline, and
    ``<channel|>`` returns to content. Only the leading ``thought`` block
    (before any non-whitespace visible content) routes to thinking; unknown
    channel bodies and any subsequent ``thought`` blocks route to content.
    """

    _control_tokens = _GEMMA_CONTROL_TOKENS
    _max_token_len = _GEMMA_MAX_TOKEN_LEN

    def __init__(self, initial_thinking: bool = False):
        # ``initial_thinking``: the stream starts INSIDE an open ``thought``
        # channel (v1.79.63) -- the provider rendered ``<|channel>thought\n``
        # plus a partial trace to resume it, so the first token is reasoning.
        self._initial_thinking = initial_thinking
        self.reset()

    @property
    def in_thinking(self) -> bool:
        return (
            self._state == "in_body"
            and self._allow_thought
            and self._current_channel in _GEMMA_THINKING_CHANNELS
        )

    def reset(self) -> None:
        self._buffer = ""
        self._channel_name_buf = ""
        self._allow_thought = True
        if self._initial_thinking:
            self._state = "in_body"
            self._current_channel = "thought"
        else:
            self._state = "content"
            self._current_channel = None

    def _emit_content(self, text: str) -> ParserDelta:
        if not text.isspace():
            self._allow_thought = False
        return ("content", text)

    def _close_channel(self) -> None:
        if self._allow_thought and self._current_channel in _GEMMA_THINKING_CHANNELS:
            self._allow_thought = False
        self._current_channel = None

    def _drain_buffer(self, final: bool) -> list[ParserDelta]:
        out: list[ParserDelta] = []
        progress = True
        while progress:
            progress = False

            if self._state == "content":
                m = _GEMMA_CONTROL_PATTERN.search(self._buffer)
                if m is not None:
                    if m.start() > 0:
                        out.append(self._emit_content(self._buffer[:m.start()]))
                    token = m.group()
                    self._buffer = self._buffer[m.end():]
                    if token == "<|channel>":
                        self._channel_name_buf = ""
                        self._state = "in_name"
                    # a stray <channel|> in content is dropped (structural noise)
                    progress = True
                else:
                    safe_len = self._safe_prefix(final)
                    if safe_len > 0:
                        out.append(self._emit_content(self._buffer[:safe_len]))
                        self._buffer = self._buffer[safe_len:]
                        progress = True

            elif self._state == "in_name":
                nl = self._buffer.find("\n")
                m = _GEMMA_CONTROL_PATTERN.search(self._buffer)
                if nl != -1 and (m is None or nl < m.start()):
                    self._channel_name_buf += self._buffer[:nl]
                    self._current_channel = self._channel_name_buf.strip()
                    self._buffer = self._buffer[nl + 1:]
                    self._state = "in_body"
                    progress = True
                elif m is not None:
                    # channel closed (or reopened) before any newline: empty body
                    self._channel_name_buf += self._buffer[:m.start()]
                    self._current_channel = self._channel_name_buf.strip()
                    token = m.group()
                    self._buffer = self._buffer[m.end():]
                    if token == "<|channel>":
                        self._channel_name_buf = ""
                    else:
                        self._state = "content"
                        self._close_channel()
                    progress = True
                else:
                    safe_len = self._safe_prefix(final)
                    if safe_len > 0:
                        self._channel_name_buf += self._buffer[:safe_len]
                        self._buffer = self._buffer[safe_len:]
                        progress = True

            elif self._state == "in_body":
                m = _GEMMA_CONTROL_PATTERN.search(self._buffer)
                if m is not None:
                    if m.start() > 0:
                        out.append(self._route_text(self._buffer[:m.start()]))
                    token = m.group()
                    self._buffer = self._buffer[m.end():]
                    if token == "<channel|>":
                        self._state = "content"
                        self._close_channel()
                    else:
                        self._close_channel()
                        self._channel_name_buf = ""
                        self._state = "in_name"
                    progress = True
                else:
                    safe_len = self._safe_prefix(final)
                    if safe_len > 0:
                        out.append(self._route_text(self._buffer[:safe_len]))
                        self._buffer = self._buffer[safe_len:]
                        progress = True

        # The buffer is always empty after a final drain, but the channel-NAME
        # buffer may not be, and it is NOT safe to treat as structural: gemma-4
        # sometimes emits a spurious `<|channel>` mid-answer and then just keeps
        # answering (live 2026-07-23: `['<|channel>', ' to', ' the', ' movies',
        # '!', '<turn|>']`). Everything after the open token landed here and was
        # dropped, so the user got an EMPTY reply on a normal 6-token stop --
        # the "immediate empty-EOS" long blamed on model behavior. At end of
        # turn, unrouted model text goes to content. The cost is that an abort
        # inside a LEGIT header surfaces a fragment ("thou"); losing a whole
        # answer is the worse failure.
        if final and self._state == "in_name" and self._channel_name_buf:
            out.append(self._emit_content(self._channel_name_buf))
            self._channel_name_buf = ""

        return out

    def _route_text(self, text: str) -> ParserDelta:
        if self._allow_thought and self._current_channel in _GEMMA_THINKING_CHANNELS:
            return ("thinking", text)
        return self._emit_content(text)


# NOTE (2026-08-07): `resolve_enable_thinking` / `effective_thinking_flag`
# used to live here -- a request-vs-config resolver whose whole job was to
# keep template application and parser arming from drifting. They drifted
# anyway, because the two callers stopped passing it the same input: the
# template side read the CASCADE OUTPUT while the parser side read the RAW
# request, so the entire sampler layer was missing from one of them.
#
# The answer is not a shared function, it is a single OWNER: the provider
# knows how it built the prompt, so `BaseProvider.effective_thinking(request)`
# is now the only source and nothing re-derives it. Both helpers were deleted
# rather than fixed -- with the flag resolved once from the cascade there is
# no absent case left to default, which is what made their absent-key
# fallback (an arbitrary True) unanswerable on its own terms.


def declared_specials(template_info: Any) -> frozenset[str]:
    """The strip set for a model, derived in ONE place.

    Both the streaming filter and any one-shot caller ask HERE rather than
    reaching into ``ModelTemplateInfo`` themselves -- a second spelling of this
    derivation is a place for the two to drift apart silently, which for a
    strip set means "no specials" and a filter that quietly does nothing."""
    return frozenset(getattr(template_info, "special_tokens", None) or ())


def specials_stripper(template_info: Any) -> Callable[[str], str] | None:
    """A one-shot ``str -> str`` strip for callers holding WHOLE text.

    ``StripSpecials`` is the STREAMING form (it owns a rolling holdback across
    deltas); a caller with the finished text -- the conversation surface
    cleaning replayed history, say -- needs the same filter without the state
    machine. Returns None when the model declares nothing, so such a caller can
    skip its walk instead of testing per item. Shares the compiled, cached
    pattern with the streaming path by construction, not by convention."""
    pattern = _compile_strip_pattern(declared_specials(template_info))
    if pattern is None:
        return None
    return lambda text: _strip_specials(text, pattern)


def starts_inside_thinking(template_info: Any, *, thinking_enabled: bool | None,
                           continuing: bool = False, resumes_thinking: bool = False,
                           post_tool_response: bool = False) -> bool:
    """Whether the model's output starts INSIDE an open thinking block.

    A resumed thought always does (every family). Gemma-4's canonical chat
    template leaves normal user turns outside the channel, but pre-fills
    ``<|channel>thought\\n`` directly after a tool response when thinking is on.
    Otherwise only a marker template that pre-fills an unclosed ``<think>``
    into the generation prompt (``prefills_thinking``) with thinking on, and
    never for a continuation, which renders no generation prompt. The reasoning
    parser and the MLX thinking budget both read this, so where the parser
    starts counting thinking and where the budget starts counting it cannot
    differ.
    """
    from heylook_llm.providers.common.template_info import reply_follows_channel_hop

    if resumes_thinking:
        return True
    if reply_follows_channel_hop(template_info):
        return False
    if getattr(template_info, "has_gemma_channel_structure", False):
        if post_tool_response and bool(thinking_enabled) and not continuing:
            tmpl = getattr(template_info, "chat_template", None) or ""
            return "tool_response" in tmpl and "<|channel>thought" in tmpl
        return False
    return (bool(thinking_enabled)
            and bool(getattr(template_info, "prefills_thinking", False))
            and not continuing)


def select_reasoning_parser(
    template_info: Any = None, *, thinking_enabled: bool | None = None,
    continuing: bool = False, strip_specials: bool = True,
    resumes_thinking: bool = False,
    preserve_tokens: frozenset[str] = frozenset(),
    post_tool_response: bool = False,
    tool_exit_spec: Any = None,
) -> ReasoningParser:
    """Pick a parser from ``ModelTemplateInfo``. ``None`` returns a
    pass-through so shutdown paths + unit tests don't need a full load.

    ``thinking_enabled`` is the request's EFFECTIVE thinking flag (request
    value falling back to the model-config default). It matters for
    templates that pre-fill an unclosed ``<think>`` into the generation
    prompt (``prefills_thinking``): the model's output then starts inside
    the block, so the parser must start in thinking state.

    ``continuing`` is the request's continuation resolution
    (``ChatRequest.is_continuation()``): a continuation has NO generation
    prompt, so a ``prefills_thinking`` template never opened a block -- the
    stream starts inside the final message's CONTENT, and a parser armed in
    thinking state would misfile the whole continuation as thinking.

    ``resumes_thinking`` is the one continuation that starts INSIDE the
    thinking block instead (v1.79.62): the final assistant message carries
    thinking and no content, so the provider re-opened the block and
    appended that thinking -- the model's first token continues the
    reasoning, and the parser must start in thinking state whatever the
    template's prefill habit is. All three routing parsers take it (the
    channel parsers since v1.79.63): harmony starts inside ``analysis``,
    gemma inside ``thought``, the marker parser inside ``<think>``.

    Declared specials are stripped by ONE wrapper (``StripSpecials``) that
    every routing parser composes -- a model that declares none gets the
    bare parser, since the wrapper exists only to strip.

    ``strip_specials=False`` composes no wrapper at all: the caller wants the
    specials the model actually emitted (v3's "Show special tokens" display
    pref, DESIGN.md §6 -- they are load-bearing signal about where in the turn
    the model is, and hiding them manufactures a class of bug). It is opt-IN
    per request so every route keeps stripping by default.
    ROUTING is unaffected either way: a routing parser still consumes its own
    structural tokens (``<think>``, harmony/gemma channel markers) because
    those are what it splits content from thinking WITH -- this switch governs
    only the declared-specials FILTER over the text it routes.
    """
    if template_info is None:
        return PassThroughParser()

    strip_tokens = declared_specials(template_info) - preserve_tokens

    initial = starts_inside_thinking(
        template_info, thinking_enabled=thinking_enabled,
        continuing=continuing, resumes_thinking=resumes_thinking,
        post_tool_response=post_tool_response)
    parser: ReasoningParser
    if getattr(template_info, "has_harmony_structure", False):
        parser = HarmonyChannelParser(initial_thinking=initial)
    elif getattr(template_info, "has_gemma_channel_structure", False):
        parser = GemmaChannelParser(initial_thinking=initial)
    elif getattr(template_info, "has_recipient_channel_structure", False):
        parser = RecipientChannelParser(
            initial_thinking=initial, continuing=continuing and not initial)
    elif getattr(template_info, "has_message_frame_structure", False):
        parser = MessageFrameParser(initial_thinking=initial)
    elif getattr(template_info, "has_thinking_markers", False):
        from heylook_llm.thinking_parser import StreamingThinkingParser

        prefills = bool(getattr(template_info, "prefills_thinking", False))
        # A prefilling template (Qwen3.5/Qwen3.8/Qwen4) already closed `<think></think>`
        # when thinking is off, and a non-resuming continuation starts inside content:
        # never reopen `<think>` mid-reply. When starting inside a freshly prefilled
        # `<think>`, strip a stray echoed `<think>` only at byte 0.
        prefilled_closed = prefills and (
            thinking_enabled is False or (continuing and not resumes_thinking)
        )
        parser = StreamingThinkingParser(
            initial_thinking=initial,
            allow_open=not prefilled_closed,
            strip_leading_open=bool(initial and prefills and not resumes_thinking),
            tool_exit_spec=tool_exit_spec,
            open_tag=getattr(template_info, "thinking_open_tag", "<think>") or "<think>",
            close_tag=getattr(template_info, "thinking_close_tag", "</think>") or "</think>",
        )
    else:
        parser = PassThroughParser()

    return StripSpecials(parser, strip_tokens) if (strip_tokens and strip_specials) else parser


def parser_factory_for(provider: Any, chat_request: Any):
    """A zero-argument parser factory for ONE request -- the only way a route
    gets a reasoning parser.

    Everything the selection depends on is a fact about the request the
    PROVIDER was handed, so it is read off that request here, once: the
    effective thinking flag (``provider.effective_thinking``, the provider
    being the only honest source for "was this prompt built with thinking on"),
    ``is_continuation()`` and ``resumes_thinking()``. Routes used to thread
    those as three separate kwargs through their handlers into four
    ``select_reasoning_parser`` calls, and one route simply left one out: until
    v2.0.52 ``/v1/messages`` never passed ``resumes_thinking``, so an MLX
    mid-thought resume came back as a text block with the closing marker
    showing, while the generate route -- same grammar, same translator -- was
    fine. The generate route, for its part, re-derived ``continuing`` from its
    DB row instead of asking the request.

    A FACTORY, not a parser: parsers are stateful, and the generate route needs
    two built identically (the streamed split, then a fresh one over the
    accumulated text for the row it persists).

    ``provider`` may be None (shutdown paths): pass-through, thinking off.
    """
    template_info = provider.template_info() if provider is not None else None
    thinking_enabled = (
        provider.effective_thinking(chat_request) if provider is not None else False)
    continuing = chat_request.is_continuation()
    resumes_fn = getattr(chat_request, "starts_with_thinking_injection", None)
    resumes_thinking = bool(resumes_fn()) if callable(resumes_fn) else chat_request.resumes_thinking()
    msgs = getattr(chat_request, "messages", None) or ()
    post_tool_response = bool(msgs and getattr(msgs[-1], "role", None) == "tool")
    preserve_tokens: frozenset[str] = frozenset()
    exit_spec = None
    if getattr(chat_request, "tools", None) and template_info is not None:
        from heylook_llm.tool_calling import (
            infer_tool_parser_name,
            tool_exit_spec as _tool_exit_spec,
            tool_preserve_tokens,
        )

        parser_name = infer_tool_parser_name(getattr(template_info, "chat_template", None))
        preserve_tokens = tool_preserve_tokens(parser_name)
        if getattr(chat_request, "tool_choice", None) != "none":
            exit_spec = _tool_exit_spec(parser_name)

    def make_parser() -> ReasoningParser:
        return select_reasoning_parser(
            template_info, thinking_enabled=thinking_enabled,
            continuing=continuing, resumes_thinking=resumes_thinking,
            strip_specials=True, preserve_tokens=preserve_tokens,
            post_tool_response=post_tool_response,
            tool_exit_spec=exit_spec)

    return make_parser


def parse_reasoning(
    text: str, parser: ReasoningParser
) -> tuple[str, str | None]:
    """Non-streaming wrapper: returns ``(content, thinking_or_None)``.
    ``thinking`` stays ``None`` when the parser emitted nothing to that
    channel -- the non-streaming API handlers rely on thinking staying
    ``None`` when absent."""
    parser.reset()
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    for kind, chunk in parser.process_chunk(text):
        (content_parts if kind == "content" else thinking_parts).append(chunk)
    for kind, chunk in parser.flush():
        (content_parts if kind == "content" else thinking_parts).append(chunk)
    content = "".join(content_parts)
    thinking = "".join(thinking_parts) if thinking_parts else None
    return content, thinking


def merge_presplit_thinking(
    pre_parts: list[str], parsed_thinking: str | None
) -> str | None:
    """Merge engine-PRE-SPLIT reasoning (GenerationChunk.thinking, e.g.
    llama-server's reasoning_content) ahead of anything the text parser
    extracted. In practice a provider pre-splits or it doesn't, so one side
    is empty -- but the ordering is pinned here, in ONE place, so the two
    non-streaming consume paths (chat + messages) can never drift."""
    if not pre_parts:
        return parsed_thinking
    return "".join(pre_parts) + (parsed_thinking or "")
