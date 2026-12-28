# tests/unit/test_messages_api.py
"""
Unit tests for the /v1/messages endpoint converters and streaming translator.

Tests cover:
1. MessageCreateRequest -> ChatRequest conversion (via converters)
2. OpenAI response dict -> MessageResponse conversion
3. StreamingEventTranslator event sequencing
"""
import pathlib
from typing import get_args

import pytest
from pydantic import ValidationError

from heylook_llm.schema.responses import StopReason
from heylook_llm.schema.content_blocks import (
    ImageBlock,
    TextBlock,
    ThinkingBlock,
)
from heylook_llm.schema.converters import (
    from_openai_response_dict,
    to_chat_request,
)
from heylook_llm.schema.messages import Message, MessageCreateRequest


# ---------------------------------------------------------------------------
# Converter tests
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestToRequestConversion:
    def test_simple_text_message(self):
        req = MessageCreateRequest(
            model="test",
            messages=[Message(role="user", content="hello")],
        )
        chat_req = to_chat_request(req)
        assert chat_req.model == "test"
        assert len(chat_req.messages) == 1
        assert chat_req.messages[0].role == "user"
        assert chat_req.messages[0].content == "hello"

    def test_with_system_prompt(self):
        req = MessageCreateRequest(
            model="test",
            messages=[Message(role="user", content="hi")],
            system="You are helpful.",
        )
        chat_req = to_chat_request(req)
        # System prompt becomes the first message
        assert len(chat_req.messages) == 2
        assert chat_req.messages[0].role == "system"
        assert chat_req.messages[0].content == "You are helpful."

    def test_replayed_thinking_blocks_become_message_thinking(self):
        # v1.79.63: an Anthropic-shaped client replays the assistant's
        # thinking blocks in history (its own tool loop requires it); this
        # used to 422 on the first one. They become ChatMessage.thinking.
        from heylook_llm.schema.content_blocks import ThinkingBlock, TextBlock
        req = MessageCreateRequest(
            model="test",
            messages=[
                Message(role="user", content="q"),
                Message(role="assistant", content=[
                    ThinkingBlock(thinking="so far"), TextBlock(text="answer")]),
                Message(role="user", content="next"),
            ],
        )
        chat_req = to_chat_request(req)
        assistant = chat_req.messages[1]
        assert assistant.thinking == "so far"
        assert [p.type for p in assistant.content] == ["text"]
        # And from raw JSON, the way a client sends it (spelled `thinking`).
        raw = MessageCreateRequest.model_validate({
            "model": "test",
            "messages": [{"role": "user", "content": "q"},
                         {"role": "assistant", "content": [
                             {"type": "thinking", "thinking": "partial"}]}],
        })
        last = to_chat_request(raw).messages[-1]
        assert last.thinking == "partial" and last.content == []

    def test_with_thinking_enabled(self):
        req = MessageCreateRequest(
            model="test",
            messages=[Message(role="user", content="think")],
            thinking=True,
        )
        chat_req = to_chat_request(req)
        assert chat_req.enable_thinking is True

    @pytest.mark.parametrize("thinking,switch,budget", [
        (True, True, None), (False, False, None), (None, None, None),
        ({"type": "enabled", "budget_tokens": 256}, True, 256),
        ({"type": "disabled"}, False, None),
        # heylook relaxation: a budget without a switch keeps the model default
        ({"budget_tokens": 64}, None, 64),
    ])
    def test_thinking_wire_forms(self, thinking, switch, budget):
        """Both wire forms of `thinking` flatten onto the internal request
        (plan W7): the switch and the hard budget."""
        req = MessageCreateRequest.model_validate({
            "model": "test", "messages": [{"role": "user", "content": "hi"}],
            "thinking": thinking})
        chat_req = to_chat_request(req)
        assert (chat_req.enable_thinking, chat_req.thinking_budget_tokens) == (switch, budget)

    def test_sampler_params_forwarded(self):
        req = MessageCreateRequest(
            model="test",
            messages=[Message(role="user", content="hi")],
            temperature=0.7,
            top_p=0.9,
            max_tokens=512,
            seed=42,
        )
        chat_req = to_chat_request(req)
        assert chat_req.temperature == 0.7
        assert chat_req.top_p == 0.9
        assert chat_req.max_tokens == 512
        assert chat_req.seed == 42

    def test_stream_flag_forwarded(self):
        req = MessageCreateRequest(
            model="test",
            messages=[Message(role="user", content="hi")],
            stream=True,
        )
        chat_req = to_chat_request(req)
        assert chat_req.stream is True

    def test_with_image_blocks(self):
        req = MessageCreateRequest(
            model="test",
            messages=[
                Message(
                    role="user",
                    content=[
                        TextBlock(text="describe"),
                        ImageBlock(
                            source_type="base64",
                            media_type="image/png",
                            data="iVBORw0KGgo...",
                        ),
                    ],
                )
            ],
        )
        chat_req = to_chat_request(req)
        # Should have one message with list content
        assert len(chat_req.messages) == 1
        content = chat_req.messages[0].content
        assert isinstance(content, list)
        assert len(content) == 2

@pytest.mark.unit
class TestFromResponseConversion:
    def test_simple_text_response(self):
        d = {
            "model": "test-model",
            "choices": [
                {"message": {"role": "assistant", "content": "hello"}, "index": 0, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }
        resp = from_openai_response_dict(d)
        assert resp.model == "test-model"
        # Anthropic vocabulary, not the provider's OpenAI finish_reason.
        assert resp.stop_reason == "end_turn"
        assert resp.usage.input_tokens == 5
        assert resp.usage.output_tokens == 2
        # Content blocks should have a TextBlock
        assert len(resp.content) == 1
        assert isinstance(resp.content[0], TextBlock)
        assert resp.content[0].text == "hello"

    def test_response_with_thinking(self):
        d = {
            "model": "qwen3",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "42",
                        "thinking": "2+2=4, 4*10+2=42",
                    },
                    "index": 0,
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15},
        }
        resp = from_openai_response_dict(d)
        # Should have ThinkingBlock + TextBlock
        assert len(resp.content) == 2
        assert isinstance(resp.content[0], ThinkingBlock)
        assert resp.content[0].text == "2+2=4, 4*10+2=42"
        assert isinstance(resp.content[1], TextBlock)
        assert resp.content[1].text == "42"

    def test_response_length_stop_reason(self):
        d = {
            "model": "m",
            "choices": [{"message": {"content": "partial"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 50},
        }
        resp = from_openai_response_dict(d)
        assert resp.stop_reason == "max_tokens"

    def test_response_with_performance(self):
        d = {
            "model": "m",
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "performance": {
                "prompt_tps": 100.0,
                "generation_tps": 50.0,
                "total_duration_ms": 500,
            },
        }
        resp = from_openai_response_dict(d)
        assert resp.performance is not None
        assert resp.performance.generation_tps == 50.0

    def test_metadata_passthrough(self):
        d = {
            "model": "m",
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {},
        }
        resp = from_openai_response_dict(d, metadata={"session": "abc"})
        assert resp.metadata == {"session": "abc"}

    def test_empty_response(self):
        d = {
            "model": "m",
            "choices": [],
            "usage": {},
        }
        resp = from_openai_response_dict(d)
        assert resp.content == []
        assert resp.stop_reason == "end_turn"


# ---------------------------------------------------------------------------
# StreamingEventTranslator tests
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_json_codec_writes_non_finite_floats_as_null():
    """The store, SSE wire and logs share `json_codec`; a NaN or Infinity
    anywhere in a payload must come out as `null`. Stdlib writes a bare `NaN`
    token, which is not JSON and breaks the browser's `JSON.parse` mid-stream."""
    import json

    from heylook_llm import json_codec

    payload = {"a": float("nan"), "b": (1.5, float("inf"), {"c": float("-inf")}), "d": "é"}

    def _reject(token):
        raise AssertionError(f"non-JSON token {token!r} in output")

    out = json_codec.dumps(payload)
    assert json.loads(out, parse_constant=_reject) == {"a": None, "b": [1.5, None, {"c": None}], "d": "é"}
    assert json_codec.dumpb(payload) == out.encode("utf-8")


@pytest.mark.unit
class TestStreamingEventTranslator:
    @pytest.fixture
    def translator(self):
        from heylook_llm.messages_api import StreamingEventTranslator
        return StreamingEventTranslator("msg_test123", "test-model")

    def test_message_start_event(self, translator):
        event = translator.message_start_event()
        assert "event: message_start" in event
        # json_codec writes compact JSON (no spaces after colons)
        assert '"type":"message_start"' in event
        assert "test-model" in event

    def test_text_only_event_sequence(self, translator):
        """Text-only generation should produce: block_start(text), delta(s), block_stop."""
        events = translator.process_chunk("Hello world")
        events += translator.flush()

        event_text = "\n".join(events)
        assert "content_block_start" in event_text
        assert "text_delta" in event_text
        assert "content_block_stop" in event_text

    def test_thinking_then_text_sequence(self, translator):
        """Thinking + content should produce two blocks."""
        events = []
        events += translator.process_chunk("<think>")
        events += translator.process_chunk("reasoning")
        events += translator.process_chunk("</think>")
        events += translator.process_chunk("answer")
        events += translator.flush()

        # Count SSE event lines (not data payload occurrences)
        event_lines = [line for line in "\n".join(events).split("\n") if line.startswith("event: content_block_start")]
        assert len(event_lines) == 2
        event_text = "\n".join(events)
        assert "thinking_delta" in event_text
        assert "text_delta" in event_text

    def test_message_delta_event(self, translator):
        # Simulate some generation
        translator.process_chunk("hello")
        translator.content_tokens = 5

        event = translator.message_delta_event()
        assert "message_delta" in event
        assert '"stop_reason"' in event

    def test_message_stop_event(self, translator):
        event = translator.message_stop_event()
        assert "message_stop" in event
        # The translator's clock starts with the stream, so the span it can
        # always report is the GENERATION one. `total_duration_ms` was retired
        # in v1.79.58 for meaning request-arrival in the other mode.
        assert "generation_duration_ms" in event

    def test_block_index_increments(self, translator):
        """Each new block should get an incremented index."""
        import re

        # Force two blocks by simulating thinking then text
        events = []
        events += translator.process_chunk("<think>")
        events += translator.process_chunk("think")
        events += translator.process_chunk("</think>")
        events += translator.process_chunk("text")
        events += translator.flush()

        # Check that we see index 0 and index 1
        indices_seen = set()
        for e in events:
            if '"index"' in e:
                match = re.search(r'"index":\s*(\d+)', e)
                if match:
                    indices_seen.add(int(match.group(1)))

        assert 0 in indices_seen
        assert 1 in indices_seen

    def test_empty_chunks_ignored(self, translator):
        events = translator.process_chunk("")
        assert events == []

    def test_token_counting(self, translator):
        translator.process_chunk("<think>")
        translator.process_chunk("a")
        translator.process_chunk("b")
        translator.process_chunk("</think>")
        translator.process_chunk("c")
        translator.flush()

        # "a" and "b" are thinking tokens, "c" is content
        # The text parser may buffer, so check total >= expected
        assert translator.thinking_tokens >= 1
        assert translator.content_tokens >= 1


# ---------------------------------------------------------------------------
# Anthropic wire conformance (v1.79.39)
#
# /v1/messages advertises itself as Messages-shaped, and three payloads were
# not: the image block was flat where Anthropic nests it under `source`, the
# thinking block and its delta named the field `text` where Anthropic names
# it `thinking`, and `stop_reason` carried the provider's OpenAI
# finish_reason vocabulary ("stop"/"length") straight onto the wire.
# ---------------------------------------------------------------------------


class TestAnthropicImageBlockShape:
    """Both spellings are accepted and normalize to one internal shape."""

    ANTHROPIC = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"},
    }
    HEYLOOK = {
        "type": "image",
        "source_type": "base64",
        "media_type": "image/jpeg",
        "data": "AAAA",
    }

    def _req(self, block):
        return MessageCreateRequest(
            model="m", messages=[{"role": "user", "content": [block]}]
        )

    def test_anthropic_nested_source_is_accepted(self):
        # This was a 422 before v1.79.39 -- a correctly-formed Messages
        # request rejected by an endpoint claiming to speak Messages.
        block = self._req(self.ANTHROPIC).messages[0].content[0]
        assert block.source_type == "base64"
        assert block.media_type == "image/jpeg"
        assert block.data == "AAAA"

    def test_flat_spelling_still_accepted(self):
        block = self._req(self.HEYLOOK).messages[0].content[0]
        assert (block.source_type, block.data) == ("base64", "AAAA")

    def test_both_produce_identical_wire_parts(self):
        # The point of normalizing in the schema: nothing downstream needs to
        # know which spelling arrived.
        assert (
            to_chat_request(self._req(self.ANTHROPIC)).messages[0].content
            == to_chat_request(self._req(self.HEYLOOK)).messages[0].content
        )

    def test_nested_url_source(self):
        block = self._req({
            "type": "image", "source": {"type": "url", "url": "https://e/x.png"},
        }).messages[0].content[0]
        assert (block.source_type, block.url) == ("url", "https://e/x.png")

    def test_nested_audio_source(self):
        block = MessageCreateRequest(model="m", messages=[{"role": "user", "content": [
            {"type": "audio",
             "source": {"type": "base64", "media_type": "audio/wav", "data": "UklG"}},
        ]}]).messages[0].content[0]
        assert (block.source_type, block.media_type, block.data) == (
            "base64", "audio/wav", "UklG",
        )

    # A generated client serializes absent optionals as explicit nulls rather
    # than omitting them -- ordinary behaviour for the Java/Go/TS generators
    # and for pydantic's own model_dump() without exclude_none. Since
    # `source_type` is Optional in the published schema, that client sends
    # nulls BESIDE the nested object, which is the exact spelling
    # docs/api_integration.md tells integrators to prefer. Both the gate and
    # the assignment below it tested key PRESENCE, so the nulls survived and
    # the block 422'd. Two tests: one per mechanism, because fixing only the
    # gate leaves this passing at the discriminator and failing at the data.
    NULLED = {
        "type": "image",
        "source_type": None, "media_type": None, "data": None, "url": None,
        "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"},
    }

    def test_explicit_nulls_beside_a_nested_source_still_flatten(self):
        block = self._req(self.NULLED).messages[0].content[0]
        assert block.source_type == "base64", "the presence gate short-circuited"
        assert (block.media_type, block.data) == ("image/jpeg", "AAAA"), (
            "setdefault left the explicit nulls in place"
        )

    def test_nulled_nested_url_source_flattens(self):
        block = self._req({
            "type": "image", "source_type": None, "url": None, "data": None,
            "source": {"type": "url", "url": "https://e/x.png"},
        }).messages[0].content[0]
        assert (block.source_type, block.url) == ("url", "https://e/x.png")

    # "Absent" has THREE spellings and an earlier version of this test pinned
    # one of them, while reading as a guarantee about the class. The other two
    # were accepted and then silently dropped in conversion -- a 200, the text
    # parts intact, and a confident answer about an image the model never saw.
    # Parametrized so adding a spelling is one line rather than a new test that
    # nobody writes.
    @pytest.mark.parametrize("name,block", [
        ("no source in any spelling",
         {"type": "image", "source_type": None}),
        ("flat discriminator, no payload",
         {"type": "image", "source_type": "base64"}),
        ("flat url discriminator, no url",
         {"type": "image", "source_type": "url"}),
        ("nested type, no data",
         {"type": "image", "source_type": None,
          "source": {"type": "base64", "media_type": "image/jpeg"}}),
        ("nested type, no data, no nulls",
         {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg"}}),
        ("nested url type, no url",
         {"type": "image", "source": {"type": "url"}}),
    ])
    def test_a_block_that_would_be_dropped_is_rejected_instead(self, name, block):
        # converters.py requires `source_type == "base64" and data` else `url`,
        # and otherwise `continue`s -- so a block that validates without a
        # payload does not reach the model and nothing says so. A 422 naming
        # the missing field is strictly better on a vision request.
        with pytest.raises(ValidationError):
            self._req(block)

    def test_a_flat_discriminator_does_not_suppress_the_nested_payload(self):
        # The whole-block early return was the same presence-vs-value mistake
        # one level up: a client that sets `source_type` and leaves the payload
        # to `source` had the type resolved and the image dropped. Filling is
        # PER FIELD, which is what the spec §4 contract promises.
        block = self._req({
            "type": "image", "source_type": "base64", "data": None,
            "media_type": None,
            "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"},
        }).messages[0].content[0]
        assert (block.media_type, block.data) == ("image/jpeg", "AAAA")

    def test_flat_values_still_win_over_a_nested_source(self):
        # The one case the nested object is ignored wholesale: the two
        # spellings DISAGREE about the kind of source. Mixing a base64 payload
        # into a block declaring itself a url would build something the caller
        # never described, so the flat spelling wins and nothing is merged.
        block = self._req({
            "type": "image", "source_type": "url", "url": "https://flat/a.png",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": "ZZ"},
        }).messages[0].content[0]
        assert (block.source_type, block.url) == ("url", "https://flat/a.png")
        assert block.data is None

    def test_every_accepted_spelling_actually_reaches_the_wire(self):
        # The oracle the other tests lack: validation succeeding is not the
        # property anyone cares about -- the image ARRIVING is. Each spelling
        # must produce an image part, not just a valid block.
        spellings = [
            {"type": "image", "source": {"type": "base64",
                                         "media_type": "image/jpeg", "data": "AAAA"}},
            {"type": "image", "source_type": None, "media_type": None, "data": None,
             "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}},
            {"type": "image", "source_type": "base64",
             "media_type": "image/jpeg", "data": "AAAA"},
            {"type": "image", "source_type": None,
             "source": {"type": "url", "url": "https://e/x.png"}},
        ]
        for block in spellings:
            parts = to_chat_request(self._req(block)).messages[0].content
            kinds = [getattr(p, "type", None) for p in parts]
            assert "image_url" in kinds, f"{block} validated but never reached the wire"


class TestThinkingBlockCarriesBothFields:
    """Anthropic names it `thinking`; v3 reads `text`. Both are populated."""

    def test_constructed_from_text(self):
        b = ThinkingBlock(text="abc")
        assert b.thinking == "abc" and b.text == "abc"

    def test_constructed_from_thinking(self):
        b = ThinkingBlock(thinking="xyz")
        assert b.text == "xyz" and b.thinking == "xyz"

    def test_response_conversion_populates_both(self):
        resp = from_openai_response_dict({
            "model": "m",
            "choices": [{"finish_reason": "stop",
                         "message": {"content": "hi", "thinking": "hmm"}}],
            "usage": {},
        })
        block = resp.content[0]
        assert isinstance(block, ThinkingBlock)
        assert block.thinking == "hmm" and block.text == "hmm"


class TestStopReasonVocabulary:
    """The provider speaks OpenAI; the Messages wire must not."""

    @pytest.mark.parametrize("finish_reason,expected", [
        ("stop", "end_turn"),
        ("length", "max_tokens"),
        ("stop_sequence", "stop_sequence"),
        (None, "end_turn"),
        # An unrecognised provider value must not reach the wire verbatim --
        # that is the whole defect being fixed.
        ("something_new", "end_turn"),
        # Already-Anthropic values pass through unchanged.
        ("end_turn", "end_turn"),
        ("max_tokens", "max_tokens"),
    ])
    def test_mapping(self, finish_reason, expected):
        from heylook_llm.schema.converters import to_stop_reason
        assert to_stop_reason(finish_reason) == expected

    def test_no_openai_vocabulary_survives(self):
        from heylook_llm.schema.converters import STOP_REASON_FROM_FINISH_REASON
        assert "stop" not in STOP_REASON_FROM_FINISH_REASON.values()
        assert "length" not in STOP_REASON_FROM_FINISH_REASON.values()


class TestStreamingConformance:
    """The SSE payloads a Messages client actually reads."""

    def _events(self, text):
        from heylook_llm.messages_api import StreamingEventTranslator
        t = StreamingEventTranslator("msg_1", "m")
        out = t.process_chunk(text) + t.flush()
        return "".join(out)

    def test_thinking_delta_carries_thinking_field(self):
        blob = self._events("<think>reasoning</think>answer")
        assert '"thinking_delta"' in blob
        # Anthropic's field name must be present, and v3's must survive.
        assert '"thinking": "reasoning"' in blob or '"thinking":"reasoning"' in blob
        assert '"text": "reasoning"' in blob or '"text":"reasoning"' in blob

    def test_text_delta_unchanged(self):
        blob = self._events("plain answer")
        assert '"text_delta"' in blob
        assert '"thinking_delta"' not in blob

    def test_message_delta_uses_anthropic_stop_reason(self):
        from heylook_llm.messages_api import StreamingEventTranslator
        t = StreamingEventTranslator("msg_1", "m")
        # Default with no provider signal is a natural stop.
        assert '"end_turn"' in t.message_delta_event()


# Repo-root relative, not CWD relative: this file is
# tests/unit/test_messages_api.py, so parents[2] is the repo root. Resolving
# against the process CWD made the class below raise FileNotFoundError when
# pytest ran from anywhere else.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _messages_grammar_routes():
    """Every module that drives StreamingEventTranslator's stop_reason.

    DERIVED, not hand-listed. A literal two-entry list is the hand-copied
    constant AGENTS.md calls "a defect with a delay": the premise of the class
    below is "there are two routes on this grammar", so a third surface growing
    a Messages stream would go unwatched by the very test written to stop
    routes diverging. Driving the translator IS the membership rule.
    """
    src = _REPO_ROOT / "src" / "heylook_llm"
    found = []
    for p in sorted(src.rglob("*.py")):
        text = p.read_text()
        if "StreamingEventTranslator" in text and ".stop_reason" in text:
            found.append(str(p.relative_to(_REPO_ROOT)))
    assert found, (
        "found no module writing StreamingEventTranslator's stop_reason -- if "
        "it was renamed, fix this rule rather than pinning a list"
    )
    return found


MESSAGES_GRAMMAR_ROUTES = _messages_grammar_routes()


def test_every_messages_stream_runs_the_one_loop():
    """Since v2.0.153 both Messages-grammar routes drive ONE loop
    (messages_api.translate_stream); the per-route copies are what let
    stop_reason, cancellation and stop sequences drift apart. Any module that
    builds a translator must stream through it, and only the loop's own
    module may write stop_reason."""
    src = _REPO_ROOT / "src" / "heylook_llm"
    builders = [p for p in sorted(src.rglob("*.py"))
                if "StreamingEventTranslator(" in p.read_text()]
    assert len(builders) >= 2, f"expected both routes to build a translator, found {builders}"
    for p in builders:
        assert "translate_stream(" in p.read_text(), f"{p.name} streams outside the shared loop"
    assert MESSAGES_GRAMMAR_ROUTES == ["src/heylook_llm/messages_api.py"], MESSAGES_GRAMMAR_ROUTES


class TestStopReasonHasOneMapper:
    """Both Messages-grammar routes must rename the provider's vocabulary.

    This is the defect that actually shipped: /v1/messages and
    /v1/conversations/{id}/generate share StreamingEventTranslator, so the
    block deltas agree by construction -- but each assigned
    `translator.stop_reason` from the provider itself, and fixing one in
    v1.79.39 left the other emitting "length" for one more commit. Per-path
    behavioural tests cannot see a disagreement between paths; this asserts
    the shared mapper is the only writer.
    """

    def _source(self, path):
        return (_REPO_ROOT / path).read_text()

    def _stop_reason_writes(self, path):
        """Every expression written to a `stop_reason` field, as AST nodes.

        THIS PARSES RATHER THAN GREPS, and the reason is a measured false
        alarm rather than tidiness. The regex this replaces read only the
        text to the right of the `=`, so hoisting the mapped value into a
        variable --

            mapped = to_stop_reason(chunk_finish)
            translator.stop_reason = mapped

        -- turned the check RED on code that is correct and semantically
        identical to the form it accepts. Found 2026-09-08 by rewriting the
        line during a mutation audit and watching a passing test fail. A
        check that forbids a SHAPE rather than the defect costs its next
        reader a real debugging session and teaches them to route around it,
        which is worse than not having it.

        A bare name on the right is resolved to what that name was last
        assigned ABOVE it in the same file (three hops, then it gives up and
        reports the name). File order rather than true scope analysis is the
        approximation here; it is deliberately loose in the direction of
        asking for more, since an unresolvable name still fails.
        """
        import ast

        tree = ast.parse(self._source(path))
        assigns, writes = [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            for t in targets:
                name = t.attr if isinstance(t, ast.Attribute) else getattr(t, "id", None)
                if name == "stop_reason":
                    writes.append((node.lineno, value))
                elif isinstance(t, ast.Name):
                    assigns.append((node.lineno, t.id, value))

        def resolve(value, before, hops=3):
            if not (isinstance(value, ast.Name) and hops):
                return value
            prior = [(ln, v) for ln, n, v in assigns if n == value.id and ln < before]
            if not prior:
                return value
            ln, v = max(prior)
            return resolve(v, ln, hops - 1)

        return [(ln, resolve(v, ln)) for ln, v in writes]

    @pytest.mark.parametrize("path", MESSAGES_GRAMMAR_ROUTES)
    def test_every_stop_reason_write_goes_through_the_mapper(self, path):
        import ast

        writes = self._stop_reason_writes(path)
        assert writes, f"{path} no longer writes stop_reason -- update this test"

        def check(node, lineno):
            # A conditional writes two values; both have to be answerable.
            if isinstance(node, ast.IfExp):
                check(node.body, lineno)
                check(node.orelse, lineno)
                return
            # A literal from the shared vocabulary is fine (an explicit
            # end-state, e.g. an abort); a bare provider value is not.
            #
            # The literal must be IN that vocabulary, not merely be a literal.
            # Exempting every quoted string waved through the exact bug this
            # class exists to catch: `stop_reason = "length"` is OpenAI's
            # finish_reason vocabulary reaching the Messages wire verbatim, and
            # it passed -- it starts with a quote. Checking membership costs
            # nothing and closes the literal-shaped path back to the defect.
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value in get_args(StopReason), (
                    f"{path}:{lineno} assigns stop_reason = {node.value!r}, which is not "
                    f"in the Messages vocabulary {get_args(StopReason)} -- a "
                    "provider finish_reason spelled as a literal is still a "
                    "provider finish_reason on the wire"
                )
                return
            if isinstance(node, ast.Call):
                func = node.func
                fname = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if fname == "to_stop_reason":
                    return
            raise AssertionError(
                f"{path}:{lineno} assigns stop_reason from {ast.unparse(node)!r} "
                "without to_stop_reason() -- a provider finish_reason would "
                "reach the Messages wire verbatim"
            )

        for lineno, node in writes:
            check(node, lineno)

    @pytest.mark.parametrize("path", MESSAGES_GRAMMAR_ROUTES)
    def test_route_imports_the_shared_mapper(self, path):
        # Assert the IMPORT, not the mere presence of the name: the call site
        # guarantees the substring, so a substring check passed even with the
        # import deleted -- which is a NameError at runtime. A comment
        # mentioning the name satisfied it too.
        src = self._source(path)
        assert "from heylook_llm.schema.converters import" in src
        assert any(
            "to_stop_reason" in ln
            for ln in src.splitlines()
            if ln.startswith(("from ", "    to_stop_reason", "import "))
        ), f"{path} calls to_stop_reason without importing it"


class TestRoutesGetTheirParserFromOneFactory:
    """No route selects a reasoning parser by hand.

    Same class of defect as the stop-reason one above, and it shipped the same
    way: `/v1/messages` and the generate route each assembled
    `select_reasoning_parser`'s flags themselves, and until v2.0.52 the first
    left `resumes_thinking` out -- an MLX mid-thought resume came back as a
    text block with the closing marker showing, on one route only, with every
    per-route test green. `parser_factory_for` reads every input off the
    request the provider was handed, so a route cannot forget one.

    Parsed, not grepped, for the reason spelled out above: the defect is a
    CALL, and a comment or a docstring naming the function is not one.
    """

    def _calls(self, path):
        import ast
        tree = ast.parse(path.read_text())
        return {
            (node.func.id if isinstance(node.func, ast.Name) else node.func.attr)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
        }

    def test_no_route_module_calls_the_selector_directly(self):
        src = _REPO_ROOT / "src" / "heylook_llm"
        routes = sorted(src.glob("*_api.py"))
        assert routes, "no route modules found -- the glob is wrong, not the code"
        offenders = [p.name for p in routes if "select_reasoning_parser" in self._calls(p)]
        assert offenders == []

    def test_both_inference_routes_build_the_factory(self):
        src = _REPO_ROOT / "src" / "heylook_llm"
        for name in ("messages_api.py", "conversation_generate_api.py"):
            assert "parser_factory_for" in self._calls(src / name), name


@pytest.mark.unit
class TestWave1MessageValidationAndStopReason:
    @pytest.mark.asyncio
    async def test_translate_stream_preserves_stop_sequence_and_tool_use_over_trailing_stop(self):
        from types import SimpleNamespace
        from heylook_llm.messages_api import StreamOutcome, StreamingEventTranslator, translate_stream
        from heylook_llm.perf_collector import ChunkTelemetry

        async def _run(chunks, stop_sequences=None):
            tr = StreamingEventTranslator("msg_1", "m", stop_sequences=stop_sequences)
            frames = []
            async for frame in translate_stream(
                iter(chunks), tr, ChunkTelemetry(), StreamOutcome(),
                http_request=None, abort_event=None,
                abort_on_disconnect=False, log_prefix="[TEST]",
            ):
                frames.append(frame)
            return tr, frames

        # Stop sequence matched on chunk 1, followed by draining chunk with finish_reason="stop".
        tr_stop, _ = await _run(
            [
                SimpleNamespace(text="hello STOP world", finish_reason=None),
                SimpleNamespace(text="", finish_reason="stop"),
            ],
            stop_sequences=["STOP"],
        )
        assert tr_stop.stop_reason == "stop_sequence"

        # Tool call emitted on chunk 1, followed by final chunk with finish_reason="stop".
        tr_tool, _ = await _run(
            [
                SimpleNamespace(
                    text="",
                    finish_reason=None,
                    tool_calls=[{"id": "tc_1", "function": {"name": "ping", "arguments": "{}"}}],
                ),
                SimpleNamespace(text="", finish_reason="stop"),
            ],
        )
        assert tr_tool.stop_reason == "tool_use"

    @pytest.mark.asyncio
    async def test_lead_thinking_goes_out_with_the_first_real_chunk_only(self):
        """Chat's opener (a stored thinking.prefix) streams and is saved with
        the reply: it goes out just before the first chunk with output, and a
        run that produced nothing shows no thinking it did not do."""
        from types import SimpleNamespace
        from heylook_llm.messages_api import StreamOutcome, StreamingEventTranslator, translate_stream
        from heylook_llm.perf_collector import ChunkTelemetry

        async def _run(chunks):
            out = StreamOutcome()
            frames = [f async for f in translate_stream(
                iter(chunks), StreamingEventTranslator("msg_1", "m"), ChunkTelemetry(), out,
                http_request=None, abort_event=None, abort_on_disconnect=False,
                log_prefix="[TEST]", lead_thinking="Plan: ")]
            return out, "".join(frames)

        out, sse = await _run([SimpleNamespace(text="", thinking="first idea", finish_reason=None),
                               SimpleNamespace(text="", finish_reason="stop")])
        assert out.pre_thinking == ["Plan: ", "first idea"]
        assert sse.index("Plan: ") < sse.index("first idea")
        out, sse = await _run([SimpleNamespace(text="", finish_reason="stop")])
        assert out.pre_thinking == [] and "Plan: " not in sse

    def test_image_block_rejects_blank_data_and_missing_base64_media_type(self):
        from pydantic import ValidationError
        from heylook_llm.schema.content_blocks import ImageBlock

        with pytest.raises(ValidationError):
            ImageBlock(source_type="base64", media_type="image/png", data="   ")
        with pytest.raises(ValidationError):
            ImageBlock(source_type="url", url="")
        with pytest.raises(ValidationError, match="media_type"):
            ImageBlock(source_type="base64", data="AAAA")

    @pytest.mark.asyncio
    async def test_generation_failed_oom_maps_to_503_and_sse_overloaded_error(self):
        import time
        from fastapi import HTTPException
        from heylook_llm.messages_api import (
            StreamOutcome,
            StreamingEventTranslator,
            _non_stream_messages,
            translate_stream,
        )
        from heylook_llm.perf_collector import ChunkTelemetry
        from heylook_llm.providers.base import GenerationFailed
        from heylook_llm.schema.messages import MessageCreateRequest

        def _failing_gen(is_oom: bool):
            raise GenerationFailed("Metal OOM", is_oom=is_oom)
            yield  # pragma: no cover

        out_oom = StreamOutcome()
        frames_oom = [
            f
            async for f in translate_stream(
                _failing_gen(True),
                StreamingEventTranslator("msg_oom", "m"),
                ChunkTelemetry(),
                out_oom,
                http_request=None,
                abort_event=None,
                abort_on_disconnect=False,
                log_prefix="[TEST]",
            )
        ]
        assert out_oom.error == "oom"
        assert '"overloaded_error"' in "".join(frames_oom)

        out_gen = StreamOutcome()
        frames_gen = [
            f
            async for f in translate_stream(
                _failing_gen(False),
                StreamingEventTranslator("msg_gen", "m"),
                ChunkTelemetry(),
                out_gen,
                http_request=None,
                abort_event=None,
                abort_on_disconnect=False,
                log_prefix="[TEST]",
            )
        ]
        assert out_gen.error == "failed"
        assert '"api_error"' in "".join(frames_gen)

        msg_req = MessageCreateRequest(
            model="m",
            max_tokens=16,
            stream=False,
            messages=[{"role": "user", "content": "hi"}],
        )
        with pytest.raises(HTTPException) as exc_oom:
            await _non_stream_messages(_failing_gen(True), msg_req, "req_oom", time.time())
        assert exc_oom.value.status_code == 503

        with pytest.raises(HTTPException) as exc_gen:
            await _non_stream_messages(_failing_gen(False), msg_req, "req_gen", time.time())
        assert exc_gen.value.status_code == 500
