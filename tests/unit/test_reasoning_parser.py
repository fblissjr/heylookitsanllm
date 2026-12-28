"""Tests for the format-aware reasoning parser.

Covers the parser implementations + factory:

  PassThroughParser     -- no reasoning structure; text -> content
  HarmonyChannelParser  -- OpenAI harmony multi-channel format:
                           <|start|>ROLE<|channel|>NAME<|message|>CONTENT<|end|>
                           analysis/commentary -> thinking; final -> content;
                           control tokens stripped.
  GemmaChannelParser    -- gemma-4 inline channels: <|channel>NAME\\n BODY <channel|>
  StreamingThinkingParser -- <think>...</think> markers (from thinking_parser.py).
  StripSpecials         -- the ONE declared-specials filter + holdback, composed
                           over whichever of the above the factory picks.

Factory selects based on ``ModelTemplateInfo`` flags derived from the
model's chat template + tokenizer config.
"""

from __future__ import annotations

import random
from typing import NamedTuple

import pytest

from heylook_llm.reasoning_parser import (
    GemmaChannelParser,
    HarmonyChannelParser,
    MessageFrameParser,
    PassThroughParser,
    RecipientChannelParser,
    StripSpecials,
    select_reasoning_parser,
)
from heylook_llm.thinking_parser import StreamingThinkingParser


# Reference fixture representing an analysis-then-final harmony response.
# Analysis content is wrapped in control tokens; only the final-channel
# message should reach the user-visible content stream.
_HARMONY_REPRODUCER = (
    "<|channel|>analysis<|message|>"
    "User wants to change the man's shirt to red. Need to specify keep "
    "everything else same, keep face, lighting, composition, only change "
    "shirt color to red. Provide concise instruction 30-80 words, likely "
    "around 30-40."
    "<|end|>"
    "<|start|>assistant<|channel|>final<|message|>"
    "Replace the shirt worn by the man on the left with a solid red color, "
    "preserving its original texture, folds, and fit; keep his facial "
    "features, hair, skin tone, pose, lighting, background, and all other "
    "elements of the image unchanged."
)

_HARMONY_EXPECTED_CONTENT = (
    "Replace the shirt worn by the man on the left with a solid red color, "
    "preserving its original texture, folds, and fit; keep his facial "
    "features, hair, skin tone, pose, lighting, background, and all other "
    "elements of the image unchanged."
)

_HARMONY_EXPECTED_THINKING = (
    "User wants to change the man's shirt to red. Need to specify keep "
    "everything else same, keep face, lighting, composition, only change "
    "shirt color to red. Provide concise instruction 30-80 words, likely "
    "around 30-40."
)

# Gemma-4 canonical format: ``<|channel>NAME\n BODY <channel|>`` inline in
# the model turn; the ``thought`` channel is reasoning, text outside channels
# is content.
_GEMMA_REPRODUCER = (
    "<|channel>thought\nTopic: sky color. Constraint: two sentences.\n"
    "<channel|>The sky appears blue because of Rayleigh scattering."
)
_GEMMA_EXPECTED_THINKING = "Topic: sky color. Constraint: two sentences.\n"

# Muse: the generation prompt ends at ``<|start|>assistant``, so the stream
# opens with the rest of the reasoning header.
_RECIPIENT_REPRODUCER = (
    " to=self<|message|>plan it<|eom|>"
    "<|start|>assistant to=user<|message|>The answer.<|eot|>"
)
_GEMMA_EXPECTED_CONTENT = "The sky appears blue because of Rayleigh scattering."


# Inkling 2, as the model streamed it on 2026-11-30 (scratch raw_gen run): a
# thinking message, then the reply message. The generation prompt opens
# nothing; the end-of-turn token is a stop, so it never reaches the parser.
_FRAME_REPRODUCER = (
    "<|message_model|><|content_thinking|>2+2=4. One word: Four.<|end_message|>"
    "<|message_model|><|content_text|>Four<|end_message|>"
)
# The same run's tool call: the frame reaches content whole, for the extractor.
_FRAME_TOOL_CALL = ('<|message_model|>get_weather<|content_invoke_tool_json|>'
                    '{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>')


def _template(*, harmony=False, gemma=False, thinking=False, recipient=False, frame=False,
              specials=()):
    """ModelTemplateInfo stand-in for factory-driven tests."""
    from heylook_llm.providers.common.template_info import ModelTemplateInfo

    return ModelTemplateInfo(
        chat_template="",
        special_tokens=frozenset(specials),
        template_source="jinja",
        has_harmony_structure=harmony,
        has_gemma_channel_structure=gemma,
        has_thinking_markers=thinking,
        has_recipient_channel_structure=recipient,
        has_message_frame_structure=frame,
    )


def _collect(parser, text_chunks):
    """Helper: feed chunks one-at-a-time + flush; return joined (content, thinking)."""
    content_parts = []
    thinking_parts = []
    for chunk in text_chunks:
        for kind, text in parser.process_chunk(chunk):
            if kind == "content":
                content_parts.append(text)
            elif kind == "thinking":
                thinking_parts.append(text)
    for kind, text in parser.flush():
        if kind == "content":
            content_parts.append(text)
        elif kind == "thinking":
            thinking_parts.append(text)
    return "".join(content_parts), "".join(thinking_parts)


class _Pinned(NamedTuple):
    """A TestParserInvariants.CORPUS row whose split is pinned: the stream
    as these exact chunks must give (content, thinking), and so must the
    whole-input parse and every random split of the joined text."""

    chunks: tuple
    content: str
    thinking: str = ""


class TestHarmonyChannelParser:
    def test_reproducer_whole_input(self):
        """Full reproducer text fed as a single chunk."""
        parser = HarmonyChannelParser()
        content, thinking = _collect(parser, [_HARMONY_REPRODUCER])

        assert "<|" not in content, f"control tokens leaked into content: {content!r}"
        assert "<|" not in thinking, f"control tokens leaked into thinking: {thinking!r}"
        assert content == _HARMONY_EXPECTED_CONTENT
        assert thinking == _HARMONY_EXPECTED_THINKING

    def test_commentary_channel_routes_to_thinking(self):
        parser = HarmonyChannelParser()
        text = (
            "<|channel|>commentary<|message|>side note<|end|>"
            "<|channel|>final<|message|>main"
        )
        content, thinking = _collect(parser, [text])
        assert content == "main"
        assert thinking == "side note"

    def test_unknown_channel_routes_to_content(self):
        """An unexpected channel name must NOT silently vanish; route it to
        content so nothing important is lost if harmony adds new channels."""
        parser = HarmonyChannelParser()
        text = "<|channel|>novel_channel<|message|>payload<|end|>"
        content, thinking = _collect(parser, [text])
        assert content == "payload"
        assert thinking == ""


class TestGemmaChannelParser:
    """Gemma-4 canonical format (see ``_GEMMA_REPRODUCER``)."""

    def _parser(self):
        return GemmaChannelParser()

    def test_reproducer_whole_input(self):
        content, thinking = _collect(self._parser(), [_GEMMA_REPRODUCER])
        assert content == _GEMMA_EXPECTED_CONTENT
        assert thinking == _GEMMA_EXPECTED_THINKING

    def test_unknown_channel_routes_to_content(self):
        content, thinking = _collect(
            self._parser(), ["<|channel>notes\nremember this<channel|>done"]
        )
        assert content == "remember thisdone"
        assert thinking == ""

    def test_unclosed_thought_flushes_to_thinking(self):
        # aborted stream mid-thought: flush routes the partial body to thinking
        content, thinking = _collect(self._parser(), ["<|channel>thought\nhalf a plan"])
        assert content == ""
        assert thinking == "half a plan"

    def test_only_leading_thought_channel_routes_to_thinking(self):
        # Leading whitespace before the leading thought block still tags thought.
        content, thinking = _collect(
            self._parser(), ["  <|channel>thought\nplan<channel|>Answer."]
        )
        assert (content, thinking) == ("  Answer.", "plan")

        # Empty thought channel after visible text drops markers without reopening thinking.
        p_empty = self._parser()
        content, thinking = _collect(p_empty, ["Answer.<|channel>thought\n<channel|>"])
        assert (content, thinking) == ("Answer.", "")
        assert p_empty.in_thinking is False

        # Non-empty later thought channel after leading thought + visible text stays in content.
        content, thinking = _collect(
            self._parser(),
            [
                "<|channel>thought\nlead<channel|>Part 1."
                "<|channel>thought\ninline note<channel|> Part 2."
            ],
        )
        assert (content, thinking) == ("Part 1.inline note Part 2.", "lead")


class TestAbortMidControlToken:
    """The final flush emits the WHOLE buffer, so a trailing partial control
    token must be dropped BEFORE the drain: an abort landing inside a control
    token would otherwise flush literal garbage like ``<|en`` or ``<chan``.
    Gemma's close token starts "<c", which harmony's partial-strip does not
    know, so each family needs its own rows."""

    @pytest.mark.parametrize(
        "parser_cls, chunks, expected",
        [
            (HarmonyChannelParser, ["<|channel|>final<|message|>answer text<|en"],
             ("answer text", "")),
            (HarmonyChannelParser, ["free text<|st"], ("free text", "")),
            (GemmaChannelParser, ["<|channel>thought\nplan text\n<chan"],
             ("", "plan text\n")),
            (GemmaChannelParser, ["Answer text<|chann"], ("Answer text", "")),
            (RecipientChannelParser, [" to=self<|message|>plan text<|eo"], ("", "plan text")),
            (MessageFrameParser, ["<|message_model|><|content_thinking|>plan text<|end_mess"],
             ("", "plan text")),
        ],
        ids=["harmony-end", "harmony-preamble", "gemma-close", "gemma-open", "recipient-eom",
             "frame-end"],
    )
    def test_abort_mid_control_token_drops_partial(self, parser_cls, chunks, expected):
        assert _collect(parser_cls(), chunks) == expected


class TestImplicitThinkOpen:
    """Qwen3.5-style templates PRE-FILL `<think>\\n` into the generation
    prompt when thinking is enabled -- the model's output starts INSIDE the
    think block and never emits the opening tag. The parser must start in
    thinking state or everything routes to content and `</think>` leaks."""

    def _chunks(self):
        return ["I should ", "plan this.", "</think>", "The answer", " is 4."]

    def test_initial_thinking_splits_implicit_open(self):
        content, thinking = _collect(
            StreamingThinkingParser(initial_thinking=True), self._chunks()
        )
        assert thinking == "I should plan this."
        assert content == "The answer is 4."

    def test_reset_restores_initial_state(self):
        p = StreamingThinkingParser(initial_thinking=True)
        _collect(p, self._chunks())
        p.reset()
        content, thinking = _collect(p, self._chunks())
        assert thinking == "I should plan this."
        assert content == "The answer is 4."

    def test_factory_arms_initial_thinking_from_template_and_request(self):
        from heylook_llm.providers.common.template_info import ModelTemplateInfo

        info = ModelTemplateInfo(
            has_thinking_markers=True, prefills_thinking=True,
        )
        armed = select_reasoning_parser(info, thinking_enabled=True)
        content, thinking = _collect(armed, self._chunks())
        assert thinking == "I should plan this."

        # thinking off (or unknown): classic explicit mode
        off = select_reasoning_parser(info, thinking_enabled=False)
        content, thinking = _collect(off, ["plain answer"])
        assert content == "plain answer"
        assert thinking == ""

    def test_prefilled_thinking_off_never_reopens_think_mid_reply(self):
        """Qwen4/Qwen3.5 templates prefill `<think></think>` when thinking is off:
        literal `<think>` tags inside prose/code must stay in content."""
        from heylook_llm.providers.common.template_info import ModelTemplateInfo

        info = ModelTemplateInfo(
            has_thinking_markers=True, prefills_thinking=True,
        )
        text = "Use <think>tags</think> or unclosed <think> in your template."
        whole = _collect(select_reasoning_parser(info, thinking_enabled=False), [text])
        assert whole == (text, "")
        char_by_char = _collect(
            select_reasoning_parser(info, thinking_enabled=False), list(text)
        )
        assert char_by_char == whole

        # Non-resuming continuation also never reopens `<think>` mid-reply.
        cont = select_reasoning_parser(
            info, thinking_enabled=True, continuing=True, resumes_thinking=False
        )
        assert _collect(cont, [text]) == (text, "")

    def test_prefilled_thinking_on_strips_echoed_open_only_at_byte_zero(self):
        """Qwen4 prefilled `<think>` strips a stray echoed `<think>` only at byte 0,
        preserves inner `<think>` and `<tool_call>` inside reasoning, and is chunk-invariant."""
        from heylook_llm.providers.common.template_info import ModelTemplateInfo

        info = ModelTemplateInfo(
            has_thinking_markers=True, prefills_thinking=True,
        )
        echoed = "<think>Plan with <think> and <tool_call>\n</think>Final answer"
        expected = ("Final answer", "Plan with <think> and <tool_call>\n")
        assert _collect(select_reasoning_parser(info, thinking_enabled=True), [echoed]) == expected
        assert _collect(select_reasoning_parser(info, thinking_enabled=True), list(echoed)) == expected
        assert _collect(
            select_reasoning_parser(info, thinking_enabled=True),
            ["<th", "ink>Plan with <think> and <tool_call>\n</th", "ink>Final answer"],
        ) == expected

        # Partial `<thi` at byte 0 that never becomes `<think>` survives intact.
        partial = "<thin line</think>ok"
        assert _collect(select_reasoning_parser(info, thinking_enabled=True), [partial]) == (
            "ok", "<thin line"
        )
        assert _collect(select_reasoning_parser(info, thinking_enabled=True), list(partial)) == (
            "ok", "<thin line"
        )

        # Mid-thought resume does NOT strip a `<think>` at byte 0 (stream starts mid-thought).
        resumed = select_reasoning_parser(
            info, thinking_enabled=True, continuing=True, resumes_thinking=True
        )
        assert _collect(resumed, ["<think> literal</think>done"]) == ("done", "<think> literal")

        # reset() restores byte-0 strip and closed-thinking state.
        p = select_reasoning_parser(info, thinking_enabled=True)
        assert _collect(p, [echoed]) == expected
        p.reset()
        assert _collect(p, [echoed]) == expected


class TestReasoningParserFactory:
    """Template flags pick how a stream is split, read off what the selected
    parser outputs for a canonical stream of the template's family.

    Harmony is the most specific structure and wins over gemma channels and
    over ``<think>`` markers (a template with both is unusual): a harmony
    stream through a both-flags template must split as harmony. ``None``
    template info and a template with no structure pass text through, markers
    and all. The same families WITH declared specials (the composed filter)
    are TestParserInvariants' corpus, which also goes through the factory."""

    _HARMONY = (_HARMONY_REPRODUCER, _HARMONY_EXPECTED_CONTENT, _HARMONY_EXPECTED_THINKING)
    _GEMMA = (_GEMMA_REPRODUCER, _GEMMA_EXPECTED_CONTENT, _GEMMA_EXPECTED_THINKING)
    _THINK = "<think>plan</think>answer"
    _PASSED_THROUGH = (_THINK, _THINK, "")
    _RECIPIENT = (_RECIPIENT_REPRODUCER, "The answer.", "plan it")
    _FRAME = (_FRAME_REPRODUCER, "Four", "2+2=4. One word: Four.")

    @pytest.mark.parametrize(
        "info, stream",
        [
            (_template(gemma=True), _GEMMA),
            (_template(harmony=True), _HARMONY),
            (_template(harmony=True, gemma=True), _HARMONY),
            (_template(harmony=True, thinking=True), _HARMONY),
            (_template(thinking=True), (_THINK, "answer", "plan")),
            (_template(recipient=True), _RECIPIENT),
            (_template(frame=True), _FRAME),
            (_template(), _PASSED_THROUGH),
            (None, _PASSED_THROUGH),
        ],
        ids=[
            "gemma-channels", "harmony", "harmony-over-gemma", "harmony-over-thinking",
            "think-markers", "recipient-channels", "message-frames", "nothing-matches",
            "no-template-info",
        ],
    )
    def test_template_flags_pick_the_split(self, info, stream):
        text, content, thinking = stream
        assert _collect(select_reasoning_parser(template_info=info), [text]) == (content, thinking)


class TestParseFullText:
    """Non-streaming path: ``parse_reasoning(text, parser)`` -> (content, thinking).
    Pass-through reports no reasoning as ``None``, not ``""``."""

    @pytest.mark.parametrize(
        "text, parser_cls, expected",
        [
            (_HARMONY_REPRODUCER, HarmonyChannelParser,
             (_HARMONY_EXPECTED_CONTENT, _HARMONY_EXPECTED_THINKING)),
            ("just text", PassThroughParser, ("just text", None)),
        ],
        ids=["harmony", "pass-through"],
    )
    def test_full_text(self, text, parser_cls, expected):
        from heylook_llm.reasoning_parser import parse_reasoning

        assert parse_reasoning(text, parser_cls()) == expected


class TestStripTokensDefense:
    """EVERY selectable parser is composed under ``StripSpecials`` when the
    model declares specials, so any special token the detokenizer leaks (or
    the model emits mid-payload) is cleaned out before the delta reaches the
    user.

    Rows: the factory threads tokenizer-config-declared specials into the
    harmony parser so it strips ANY declared control token, not just the six
    structural harmony tokens (those are consumed by the state machine); the
    factory threads them to the hybrid parser too; and a hand-composed filter
    strips over hybrid, pass-through and a harmony message body."""

    _HARMONY_SPECIALS = [
        "<|channel|>", "<|message|>", "<|start|>", "<|end|>",
        "<|return|>", "<|call|>", "<|reserved_200000|>",
    ]

    @pytest.mark.parametrize(
        "build, specials, chunks, expected",
        [
            (lambda s: select_reasoning_parser(_template(harmony=True, specials=s)),
             _HARMONY_SPECIALS,
             ["<|channel|>final<|message|>hello <|reserved_200000|> world<|return|>"],
             ("hello  world", "")),
            (lambda s: StripSpecials(StreamingThinkingParser(), frozenset(s)),
             ["<|reserved_200000|>"],
             ["<think>", "plan <|reserved_200000|> here", "</think>",
              "answer <|reserved_200000|>"],
             ("answer ", "plan  here")),
            (lambda s: select_reasoning_parser(_template(thinking=True, specials=s)),
             ["<|im_end|>"], ["hello <|im_end|>"], ("hello ", "")),
            (lambda s: StripSpecials(PassThroughParser(), frozenset(s)),
             ["<|endoftext|>", "<|reserved_200000|>"],
             ["hello <|endoftext|> world <|reserved_200000|>"],
             ("hello  world ", "")),
            (lambda s: StripSpecials(HarmonyChannelParser(), frozenset(s)),
             ["<|reserved_200000|>"],
             ["<|channel|>final<|message|>hello <|reserved_200000|> world<|return|>"],
             ("hello  world", "")),
        ],
        ids=[
            "factory-harmony-non-structural", "hybrid", "factory-threads-to-hybrid",
            "pass-through", "harmony-message-body",
        ],
    )
    def test_declared_specials_never_reach_either_channel(
        self, build, specials, chunks, expected
    ):
        content, thinking = _collect(build(specials), chunks)
        assert (content, thinking) == expected
        for special in specials:
            assert special not in content and special not in thinking


class TestStripSpecialsOptOut:
    """``strip_specials=False`` composes no filter at all.

    NO PRODUCTION CALLER passes False since v2.0.38, which removed the
    `show_special_tokens` request field this served. The parser-level knob is
    kept deliberately and these pin it: it is the seam a correct version of
    that feature needs -- storing the model's output UNSTRIPPED and stripping
    at READ instead, so the toggle applies to replies that already exist
    (design + its three traps in docs/project/TODO.md). Delete the knob and
    these together if that design is ever abandoned."""

    def test_declared_specials_survive_when_not_stripping(self):
        from heylook_llm.reasoning_parser import select_reasoning_parser

        info = _template(thinking=True, specials=["<|im_end|>"])
        parser = select_reasoning_parser(info, strip_specials=False)
        out = parser.process_chunk("hello <|im_end|>") + parser.flush()
        assert "".join(t for _, t in out) == "hello <|im_end|>"

    def test_default_still_strips(self):
        """The opt-out is opt-IN: the same template with no flag strips, so a
        client that says nothing (every OpenAI-compat consumer) is unchanged."""
        from heylook_llm.reasoning_parser import select_reasoning_parser

        info = _template(thinking=True, specials=["<|im_end|>"])
        parser = select_reasoning_parser(info)
        out = parser.process_chunk("hello <|im_end|>") + parser.flush()
        assert "".join(t for _, t in out) == "hello "

    def test_routing_is_unaffected(self):
        """Structural tokens are NOT declared-specials handling: the parser
        consumes ``<think>`` to know what is thinking, and that must keep
        working with the filter off (otherwise "show specials" would silently
        dump the reasoning into the answer)."""
        from heylook_llm.reasoning_parser import select_reasoning_parser

        info = _template(thinking=True, specials=["<|im_end|>"])
        parser = select_reasoning_parser(info, strip_specials=False)
        out = []
        for ch in ["<think>", "plan <|im_end|>", "</think>", "answer <|im_end|>"]:
            out += parser.process_chunk(ch)
        out += parser.flush()
        thinking = "".join(t for k, t in out if k == "thinking")
        content = "".join(t for k, t in out if k == "content")
        assert thinking == "plan <|im_end|>"
        assert content == "answer <|im_end|>"

    def test_holdback_does_not_swallow_the_tail(self):
        """With the filter composed, a trailing prefix of a special is HELD
        pending; with it off there is no holdback at all, so a reply ending in
        a bare ``<`` must still arrive."""
        from heylook_llm.reasoning_parser import select_reasoning_parser

        info = _template(specials=["<|im_end|>"])
        parser = select_reasoning_parser(info, strip_specials=False)
        out = parser.process_chunk("done <") + parser.flush()
        assert "".join(t for _, t in out) == "done <"


class TestSharedStripHoldback:
    """One holdback for all four parsers, sized by the STRIP SET.

    Before the unification each parser sized (or skipped) its own holdback:
    harmony/gemma held back only enough for their own STRUCTURAL tokens
    (<= 10 chars), so a longer declared special straddling an emit boundary
    leaked; pass-through had no holdback at all. The shared filter holds
    back the longest tail that could still grow into a declared special.
    The straddling cases themselves are pinned rows of
    TestParserInvariants.CORPUS.
    """

    def test_held_tail_that_never_completes_is_emitted(self):
        """Holdback must not swallow text: a tail that looked like a partial
        special but never completes comes out at flush."""
        parser = select_reasoning_parser(_template(specials=["<|endoftext|>"]))
        content, _ = _collect(parser, ["price < ", "x <|end"])
        assert content == "price < x <|end"

    def test_reset_clears_held_tail(self):
        parser = select_reasoning_parser(_template(specials=["<|endoftext|>"]))
        parser.process_chunk("stale <|end")
        parser.reset()
        content, _ = _collect(parser, ["fresh"])
        assert content == "fresh"

    def test_kind_change_flushes_held_tail_in_order(self):
        parser = select_reasoning_parser(
            _template(thinking=True, specials=["<|endoftext|>"])
        )
        content, thinking = _collect(
            parser, ["<think>plan <|end", "</think>", "answer"]
        )
        assert thinking == "plan <|end"
        assert content == "answer"


class TestUnterminatedChannelHeaderIsNotSwallowed:
    """A channel opened but never named/closed must not eat the turn.

    Live find (2026-07-23): gemma-4 sometimes emits a spurious `<|channel>`
    mid-answer and then just keeps answering -- raw tokens
    ``['<|channel>', ' to', ' the', ' movies', '!', '<turn|>']``. Both channel
    parsers accumulated everything after the open token into the channel-NAME
    buffer and dropped it as structural at flush, so the user got an empty
    reply while the server reported a normal 6-token `stop`. That is the
    "immediate empty-EOS" long attributed to model behavior; it is text loss.

    Rule: at end of turn, unrouted model text goes to content. Never drop it.
    (The per-character stream of the spurious open, and the well-formed
    headers that must still be consumed, are pinned CORPUS rows.)
    """

    def test_gemma_spurious_channel_open_keeps_the_answer(self):
        content, thinking = _collect(
            GemmaChannelParser(), ["<|channel> to the movies!"]
        )
        assert content == " to the movies!"
        assert thinking == ""

    def test_gemma_abort_mid_channel_name_surfaces_the_fragment(self):
        """The trade-off, stated explicitly: an abort inside a LEGIT header
        now surfaces a short fragment instead of vanishing. Losing a whole
        answer is the worse failure."""
        content, _ = _collect(GemmaChannelParser(), ["<|channel>thou"])
        assert content == "thou"

    def test_harmony_unterminated_channel_header_keeps_the_text(self):
        content, thinking = _collect(
            HarmonyChannelParser(), ["<|channel|>analysis and then some answer"]
        )
        assert content == "analysis and then some answer"
        assert thinking == ""


class TestParserInvariants:
    """Two properties that hold for EVERY parser, checked over random inputs.

    These exist because both 2026-07-23 parser bugs were failures of an
    unstated invariant, not of a missing case. Example-based tests can only
    pin the boundaries someone thought to write down; a property says what
    must be true everywhere, and randomised splits explore the chunk
    boundaries that are exactly where streaming parsers break.

    A ``_Pinned`` row also pins one split and its exact output: the
    reproducers streamed per character, splits inside control tokens, and
    declared specials straddling an emit boundary (finding #1).
    """

    CORPUS = {
        "harmony": [
            "<|channel|>analysis<|message|>reasoning<|end|>"
            "<|start|>assistant<|channel|>final<|message|>the answer",
            "<|channel|>final<|message|>hi <|reserved_200000|> there<|return|>",
            "free preamble text with no tokens",
            "<|channel|>final<|message|>answer text<|en",
            "<|channel|>analysis and then it just keeps going",
            # the reproducer one character at a time: partial control tokens
            # buffered at every position
            _Pinned(tuple(_HARMONY_REPRODUCER),
                    _HARMONY_EXPECTED_CONTENT, _HARMONY_EXPECTED_THINKING),
            # broken at every awkward point inside <|channel|>, <|message|>, <|end|>
            _Pinned(("<|chan", "nel|>", "final", "<|mess", "age|>", "hi", "<|en", "d|>"),
                    "hi"),
            _Pinned(("<|channel|>analysis<|message|>reasoning stuff<|end|>"
                     "<|start|>assistant<|channel|>final<|message|>visible answer",),
                    "visible answer", "reasoning stuff"),
            # a long declared special straddling the emit boundary in a message
            _Pinned(("<|channel|>final<|message|>", "hello world padding<|reserved_2",
                     "00000|> tail"),
                    "hello world padding tail"),
            # a well-formed header is structural and must NOT leak as content
            _Pinned(("<|channel|>analysis<|message|>reasoning<|end|>"
                     "<|channel|>final<|message|>answer",),
                    "answer", "reasoning"),
        ],
        "gemma": [
            "<|channel>thought\nplanning\n<channel|>The answer.",
            "padding text<|reserved_200000|> tail",
            "<|channel> to the movies!",
            "Answer text<|chann",
            "<|channel>thought\nhalf a plan",
            _Pinned(tuple(_GEMMA_REPRODUCER),
                    _GEMMA_EXPECTED_CONTENT, _GEMMA_EXPECTED_THINKING),
            _Pinned(("<|chan", "nel>thought\nplan", "ning\n<chan", "nel|>Answer."),
                    "Answer.", "planning\n"),
            _Pinned(("padding text here<|reserved_2", "00000|> tail"),
                    "padding text here tail"),
            # the same straddle inside a thought
            _Pinned(("<|channel>thought\npadding text here<|reserved_2",
                     "00000|> more\n<channel|>Answer."),
                    "Answer.", "padding text here more\n"),
            # the 2026-07-23 spurious channel-open, streamed per character
            _Pinned(tuple("Hi<|channel> to the movies!"), "Hi to the movies!"),
            _Pinned(("<|channel>thought\nplanning<channel|>Answer.",),
                    "Answer.", "planning"),
            _Pinned(("  <|channel>thought\nlead<channel|>Visible<|channel>thought\n<channel|>",),
                    "  Visible", "lead"),
            _Pinned(("<|channel>thought\nlead<channel|>A<|channel>thought\nB<channel|>C",),
                    "ABC", "lead"),
        ],
        "recipient": [
            _RECIPIENT_REPRODUCER,
            " to=user<|message|>padding text<|reserved_200000|> tail<|eot|>",
            " to=self<|message|>half a plan and then <|star",
            "to=nothing follows this header",
            # the reproducer one character at a time: the header the
            # generation prompt opened, then every control token split
            _Pinned(tuple(_RECIPIENT_REPRODUCER), "The answer.", "plan it"),
            # the model skipped reasoning, or wrote no recipient at all
            _Pinned((" to=user<|mess", "age|>Just the answer."), "Just the answer."),
            _Pinned(("<|message|>No recipient.",), "No recipient."),
            # a tool recipient is content, never reasoning
            _Pinned((" to=self<|message|>t<|eom|><|start|>assistant to=web.search<|message|>call",),
                    "call", "t"),
        ],
        "frame": [
            _FRAME_REPRODUCER,
            "<|message_model|><|content_text|>padding text<|reserved_200000|> tail<|end_message|>",
            "<|message_model|><|content_thinking|>half a plan and then <|message_mo",
            # a header the model never finished is its text, not structure
            "<|message_model|>no content marker follows this",
            _Pinned(tuple(_FRAME_REPRODUCER), "Four", "2+2=4. One word: Four."),
            # the model skipped reasoning, or wrote a body with no frame open
            _Pinned(("<|message_mod", "el|><|content_te", "xt|>Just the answer."),
                    "Just the answer."),
            _Pinned(("<|content_text|>No frame open.",), "No frame open."),
            # a tool call is content, frame and all (the strip set here
            # declares none of the frame tokens)
            _Pinned(("<|message_model|><|content_thinking|>t<|end_message|>" + _FRAME_TOOL_CALL,),
                    _FRAME_TOOL_CALL, "t"),
        ],
        "think": [
            "<think>plan</think>answer",
            "<think>plan <|endoftext|> more</think>done [INST] x",
            "no markers at all",
            # the inner parser's own buffering splits a declared special
            # across deltas, so a per-delta sub() would miss both halves
            _Pinned(("<think>plan</think>done <|reserved_2", "00000|> now"),
                    "done  now", "plan"),
            # tags split across chunks
            _Pinned(("<thi", "nk>", "Thinking", "</th", "ink>", "Content"),
                    "Content", "Thinking"),
            _Pinned(("<think>internal reasoning</think>visible answer",),
                    "visible answer", "internal reasoning"),
            # explicit mode (no prefill) is the default
            _Pinned(("<think>", "plan", "</think>", "answer"), "answer", "plan"),
            _Pinned(("<think>", "Reasoning", "</think>", "Answer"), "Answer", "Reasoning"),
            _Pinned((f"<think>{'A' * 10000}</think>Short answer",),
                    "Short answer", "A" * 10000),
            # text mode: no token ids passed
            _Pinned(("<think>", "Thinking", "</think>", "Answer"), "Answer", "Thinking"),
        ],
        "plain": [
            "just some text",
            "text with <|endoftext|> a special",
            "mistral style [INST] marker",
            _Pinned(("bye <|end", "oftext|> now"), "bye  now"),
            # Mistral-family specials are [INST]-shaped: a holdback that only
            # scans for '<' leaks them across a chunk boundary
            _Pinned(("hi [IN", "ST] there"), "hi  there"),
            # empty chunks are ignored
            _Pinned(("", "x", ""), "x"),
        ],
    }

    # Text a model can legitimately produce that contains NO structural token
    # of any parser -- including the shapes that tempt a partial-token guess.
    TOKEN_FREE = [
        "The quick brown fox jumps over the lazy dog.",
        "5 < 3 is false, and 3 > 1 is true.",
        "A line\nwith newlines\nand   spacing.",
        "Trailing angle bracket <",
        "brackets [like these] and <these>",
        "generic<T> in code",
        "hello world",
        # a harmony model's free text before any <|channel|> is content
        "oops no tokens here",
        "Just a plain answer.",
        # a channel parser with no resume starts in content
        "plain text",
        "Hello world!",
        "Hello world",
        "Compare x<y and y>z in the expression",
        "<thin some random text with angle brackets",
    ]
    # Exact feeds of the tests these rows replaced, kept as-is.
    TOKEN_FREE_SPLITS = [
        ("hello ", "world"),
        ("Hello", " world", "!"),
        ("Hello", " world"),
    ]

    def _parser(self, kind):
        specials = ["<|reserved_200000|>", "<|endoftext|>", "[INST]", "<turn|>"]
        flags = {
            "harmony": dict(harmony=True), "gemma": dict(gemma=True),
            "recipient": dict(recipient=True), "frame": dict(frame=True),
            "think": dict(thinking=True), "plain": {},
        }[kind]
        return select_reasoning_parser(_template(specials=specials, **flags))

    def _splits(self, text, rng):
        """A random chopping of `text` into consecutive chunks."""
        cuts = sorted(rng.sample(range(1, len(text)), min(rng.randint(1, 6), len(text) - 1)))
        parts, prev = [], 0
        for cut in cuts:
            parts.append(text[prev:cut])
            prev = cut
        parts.append(text[prev:])
        return [p for p in parts if p]

    def test_output_is_invariant_to_chunking(self):
        """How the stream was chopped must not change what the user sees.

        This is the property finding #1 violated: harmony/gemma sized their
        holdback to their own structural tokens, so a longer declared special
        landing across an emit boundary leaked. Seeded, so a failure is
        reproducible rather than a heisenbug.
        """
        rng = random.Random(20260723)
        for kind, rows in self.CORPUS.items():
            for row in rows:
                text = row if isinstance(row, str) else "".join(row.chunks)
                whole = _collect(self._parser(kind), [text])
                if isinstance(row, _Pinned):
                    expected = (row.content, row.thinking)
                    assert whole == expected, f"[{kind}] {text[:60]!r}: {whole}"
                    assert _collect(self._parser(kind), row.chunks) == expected, (
                        f"[{kind}] pinned split changed the output: {row.chunks[:8]}"
                    )
                for _ in range(40):
                    chunks = self._splits(text, rng)
                    assert _collect(self._parser(kind), chunks) == whole, (
                        f"[{kind}] chunking changed the output for {text!r}: "
                        f"whole={whole} chunks={chunks}"
                    )

    def test_text_with_no_structural_tokens_survives_intact(self):
        """No silent loss: if the model emitted no structure, every character
        it produced reaches content.

        This is the property finding #2 violated (a spurious channel-open ate
        the turn), and the one that keeps `_strip_partial_token`'s guess
        honest -- a bare trailing '<' is content, not a truncated token.
        """
        rng = random.Random(20260724)
        for kind in self.CORPUS:
            for text in self.TOKEN_FREE:
                # whole (one chunk, as most replaced tests fed it) and chopped
                for feed in ([text], self._splits(text, rng)):
                    content, thinking = _collect(self._parser(kind), feed)
                    assert content == text, f"[{kind}] lost text: {feed!r} -> {content!r}"
                    assert thinking == ""
            for chunks in self.TOKEN_FREE_SPLITS:
                assert _collect(self._parser(kind), list(chunks)) == ("".join(chunks), ""), (
                    f"[{kind}] pinned split lost text: {chunks}")


class TestChannelParsersResumeInsideThinking:
    """v1.79.63: a mid-thought resume re-opens the channel in the PROMPT and
    appends the partial trace, so the stream's first token is reasoning.
    Both channel parsers take `initial_thinking` for it; reset() keeps it.
    (That a channel parser with no resume starts in content is a TOKEN_FREE
    row of TestParserInvariants.)"""

    def test_gemma_starts_inside_thought(self):
        parser = GemmaChannelParser(initial_thinking=True)
        content, thinking = _collect(parser, [" and so on.\n<channel|>The answer."])
        assert thinking == " and so on.\n"
        assert content == "The answer."
        parser.reset()
        content, thinking = _collect(parser, ["more<channel|>x"])
        assert (thinking, content) == ("more", "x")

    def test_harmony_starts_inside_analysis(self):
        parser = HarmonyChannelParser(initial_thinking=True)
        content, thinking = _collect(parser, [
            " keep reasoning<|end|><|start|>assistant<|channel|>final<|message|>Done.<|return|>"])
        assert thinking == " keep reasoning"
        assert content == "Done."

    def test_recipient_starts_inside_the_open_message(self):
        """A resume starts inside ``to=self``; a content continuation has no
        generation prompt, so its stream starts inside the reply."""
        resumed = select_reasoning_parser(_template(recipient=True), resumes_thinking=True,
                                          continuing=True)
        assert _collect(resumed, [
            " keep going<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>"
        ]) == ("Done.", " keep going")
        continued = select_reasoning_parser(_template(recipient=True), continuing=True)
        assert _collect(continued, [" and the rest.<|eot|>"]) == (" and the rest.", "")

    def test_frame_resume_starts_inside_the_thinking_message(self):
        resumed = select_reasoning_parser(_template(frame=True), resumes_thinking=True)
        assert _collect(resumed, [
            " keep going<|end_message|><|message_model|><|content_text|>Done.<|end_message|>"
        ]) == ("Done.", " keep going")

    def test_factory_arms_the_channel_parsers(self):
        class Gemma:
            has_harmony_structure = False
            has_gemma_channel_structure = True
            has_thinking_markers = False
            prefills_thinking = False
            special_tokens = frozenset()

        class Harmony(Gemma):
            has_harmony_structure = True
            has_gemma_channel_structure = False

        g = select_reasoning_parser(Gemma(), thinking_enabled=True, continuing=True,
                                    resumes_thinking=True)
        assert isinstance(g, GemmaChannelParser)
        assert _collect(g, ["t<channel|>c"]) == ("c", "t")
        h = select_reasoning_parser(Harmony(), thinking_enabled=True, continuing=True,
                                    resumes_thinking=True)
        assert isinstance(h, HarmonyChannelParser)
        assert _collect(h, ["t<|end|>"]) == ("", "t")
