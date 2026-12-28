# tests/unit/test_tool_calling.py
"""Unit tests for engine-neutral Anthropic tool calling and `heylook presets assist`."""

from __future__ import annotations

import asyncio
import io
import json
from unittest.mock import patch

import pytest

from heylook_llm import cli
from heylook_llm.config import ChatMessage, ChatRequest
from heylook_llm.messages_api import StreamingEventTranslator, _non_stream_messages
from heylook_llm.perf_collector import PerfCollector
from heylook_llm.providers.base import GenerationChunk, InvalidGenerationRequest
from heylook_llm.providers.llama_server_provider import LlamaServerProvider
from heylook_llm.schema.content_blocks import TextBlock, ToolResultBlock, ToolUseBlock
from heylook_llm.schema.converters import from_openai_response_dict, to_chat_request, to_stop_reason
from heylook_llm.schema.messages import Message, MessageCreateRequest, ToolChoice, ToolDefinition
from heylook_llm.thinking_parser import StreamingThinkingParser
from heylook_llm.tool_calling import (
    Qwen4ToolStreamFilter,
    ToolCallStreamFilter,
    infer_tool_parser_name,
    normalize_tool_calls_for_jinja,
    normalize_tool_calls_for_openai_wire,
    prepare_tool_choice_policy,
)


def _sample_tool() -> ToolDefinition:
    return ToolDefinition(
        name="get_preset",
        description="Read a preset",
        input_schema={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    )


def _fake_qwen_extractor(span: str):
    body = span.removeprefix("<tool_call>").removesuffix("</tool_call>").strip()
    data = json.loads(body)
    return (
        [
            {
                "id": "call_test_1",
                "type": "function",
                "function": {"name": data["name"], "arguments": json.dumps(data.get("arguments", {}))},
            }
        ],
        "",
    )


@pytest.mark.unit
class TestToolSchemaAndConverters:
    def test_to_chat_request_converts_tools_tool_choice_and_history_blocks(self):
        req = MessageCreateRequest(
            model="m",
            system="You are helpful.",
            tools=[_sample_tool()],
            tool_choice=ToolChoice(type="tool", name="get_preset"),
            messages=[
                Message(role="user", content="Read Pirate"),
                Message(
                    role="assistant",
                    content=[
                        TextBlock(text="Checking."),
                        ToolUseBlock(id="toolu_1", name="get_preset", input={"name": "Pirate"}),
                    ],
                ),
                Message(
                    role="user",
                    content=[
                        ToolResultBlock(tool_use_id="toolu_1", content='{"name":"Pirate"}'),
                    ],
                ),
            ],
        )
        chat = to_chat_request(req)
        assert chat.tools == [
            {
                "type": "function",
                "function": {
                    "name": "get_preset",
                    "description": "Read a preset",
                    "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
                },
            }
        ]
        assert chat.tool_choice == {"type": "function", "function": {"name": "get_preset"}}
        assert [m.role for m in chat.messages] == ["system", "user", "assistant", "tool"]
        assert chat.messages[2].tool_calls[0]["function"]["name"] == "get_preset"
        assert chat.messages[3].tool_call_id == "toolu_1"
        assert chat.messages[3].content == '{"name":"Pirate"}'

    def test_tool_choice_requires_name_for_tool_type(self):
        with pytest.raises(ValueError, match="requires `name`"):
            ToolChoice(type="tool")

    def test_from_openai_response_dict_emits_tool_use_and_stop_reason(self):
        resp = from_openai_response_dict({
            "model": "m",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "thinking": "Need to check preset.",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_9",
                                "type": "function",
                                "function": {"name": "get_preset", "arguments": '{"name":"Pirate"}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"input_tokens": 10, "completion_tokens": 5},
        })
        assert resp.stop_reason == "tool_use"
        assert [b.type for b in resp.content] == ["thinking", "tool_use"]
        assert resp.content[1].id == "call_9"
        assert resp.content[1].name == "get_preset"
        assert resp.content[1].input == {"name": "Pirate"}
        assert to_stop_reason("tool_calls") == "tool_use"

    def test_infer_tool_parser_name_detects_major_families(self):
        assert infer_tool_parser_name("{% if tools %}<tool_call>{% endif %}") == "json_tools"
        assert infer_tool_parser_name("<tool_call>\n<function=foo>") == "qwen3_coder"
        assert infer_tool_parser_name("...<|tool_call>call:foo{}<tool_call|>...") == "gemma4"
        assert infer_tool_parser_name("plain chat template with no tool markers") is None

    def test_normalize_tool_call_arguments_between_jinja_and_openai(self):
        calls = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}]
        for_jinja = normalize_tool_calls_for_jinja(calls)
        assert for_jinja[0]["function"]["arguments"] == {"a": 1}
        back_wire = normalize_tool_calls_for_openai_wire(for_jinja)
        assert json.loads(back_wire[0]["function"]["arguments"]) == {"a": 1}

    def test_prepare_tool_choice_policy_enforces_modes(self):
        tools = [{"type": "function", "function": {"name": "a"}}, {"type": "function", "function": {"name": "b"}}]
        msgs = [{"role": "user", "content": "hi"}]
        m_none, t_none = prepare_tool_choice_policy(msgs, tools, "none")
        assert t_none is None and m_none == msgs

        m_req, t_req = prepare_tool_choice_policy(msgs, tools, "required")
        assert len(t_req) == 2 and m_req[0]["role"] == "system"

        m_one, t_one = prepare_tool_choice_policy(msgs, tools, {"type": "function", "function": {"name": "b"}})
        assert [t["function"]["name"] for t in t_one] == ["b"]
        assert "call the 'b' function" in m_one[0]["content"]

        with pytest.raises(InvalidGenerationRequest, match="unknown tool"):
            prepare_tool_choice_policy(msgs, tools, {"type": "function", "function": {"name": "missing"}})


@pytest.mark.unit
class TestToolStreamingAndExtraction:
    def test_stream_filter_isolates_thinking_and_streams_tool_use_sse(self):
        filt = ToolCallStreamFilter("<tool_call>", "</tool_call>", _fake_qwen_extractor)
        translator = StreamingEventTranslator(
            "msg_1", "m", thinking_parser=StreamingThinkingParser(), tool_filter=filt
        )

        # Notice <tool_call> inside <think> must stay in thinking, not trigger tool extraction!
        chunks = [
            "<think>Maybe use <tool_call> later</think>",
            "Checking now. <tool_",
            'call>{"name":"get_preset","arguments":{"name":"Pirate"}}</tool_call>',
        ]
        raw_events = []
        for c in chunks:
            raw_events.extend(translator.process_chunk(c))
        raw_events.extend(translator.flush())
        raw_events.append(translator.message_delta_event())

        parsed = [json.loads(ev.split("data: ", 1)[1]) for ev in raw_events]
        starts = [e["content_block"] for e in parsed if e["type"] == "content_block_start"]
        assert [b["type"] for b in starts] == ["thinking", "text", "tool_use"]
        assert starts[2]["name"] == "get_preset"

        json_deltas = [
            e["delta"]["partial_json"]
            for e in parsed
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta"
        ]
        assert json.loads("".join(json_deltas)) == {"name": "Pirate"}

        msg_delta = [e for e in parsed if e["type"] == "message_delta"][-1]
        assert msg_delta["delta"]["stop_reason"] == "tool_use"

    def test_non_streaming_extracts_inline_tool_call_after_thinking(self):
        filt = ToolCallStreamFilter("<tool_call>", "</tool_call>", _fake_qwen_extractor)
        req = MessageCreateRequest(
            model="m",
            messages=[Message(role="user", content="check")],
            tools=[_sample_tool()],
        )
        gen = (
            c for c in [
                GenerationChunk(text="<think>plan</think>"),
                GenerationChunk(text='<tool_call>{"name":"get_preset","arguments":{"name":"Pirate"}}</tool_call>', finish_reason="stop"),
            ]
        )
        with patch("heylook_llm.messages_api.get_perf_collector", return_value=PerfCollector()):
            resp = asyncio.run(
                _non_stream_messages(gen, req, "rid", 0.0, make_parser=StreamingThinkingParser, tool_filter=filt)
            )
        assert resp.stop_reason == "tool_use"
        assert [b.type for b in resp.content] == ["thinking", "tool_use"]
        assert resp.content[1].input == {"name": "Pirate"}


@pytest.mark.unit
class TestGGUFToolCalling:
    def test_build_payload_forwards_tools_and_refuses_when_caps_false(self):
        provider = LlamaServerProvider("g", {"model_path": "/fake.gguf"}, verbose=False)
        provider.chat_template_caps = {"supports_tools": True}
        req = ChatRequest(
            model="g",
            messages=[ChatMessage(role="user", content="hi")],
            tools=[{"type": "function", "function": {"name": "list_presets", "parameters": {"type": "object"}}}],
            tool_choice="auto",
        )
        payload = provider._build_payload(req)
        assert payload["tools"] == req.tools
        assert payload["tool_choice"] == "auto"

        provider.chat_template_caps = {"supports_tools": False}
        with pytest.raises(InvalidGenerationRequest, match="does not support tool calling"):
            provider._build_payload(req)

    def test_stream_chunks_accumulates_fragmented_delta_tool_calls(self):
        provider = LlamaServerProvider("g", {"model_path": "/fake.gguf"}, verbose=False)
        frames = [
            {"choices": [{"delta": {"reasoning_content": "thinking..."}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "get_preset", "arguments": '{"na'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'me":"Pirate"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 12, "completion_tokens": 8}},
        ]
        sse_lines = [f"data: {json.dumps(f)}\n".encode() for f in frames] + [b"data: [DONE]\n"]
        chunks = list(provider._stream_chunks(sse_lines, abort_event=None))
        tool_chunks = [c for c in chunks if c.tool_calls]
        assert len(tool_chunks) == 1
        assert tool_chunks[0].finish_reason == "tool_calls"
        assert tool_chunks[0].tool_calls == [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_preset", "arguments": '{"name":"Pirate"}'},
            }
        ]


class _FakePresetStore:
    def __init__(self, initial: list[dict]):
        self._items = [
            {
                "id": f"p-{i + 1}",
                "name": row["name"],
                "system_prompt": row.get("system_prompt"),
                "params": dict(row.get("params") or {}),
            }
            for i, row in enumerate(initial)
        ]

    def list_presets(self) -> list[dict]:
        return sorted(self._items, key=lambda p: p["name"])

    def create_preset(self, rec) -> dict:
        row = {"id": f"p-{len(self._items) + 1}", "name": rec.name, "system_prompt": rec.system_prompt, "params": dict(rec.params)}
        self._items.append(row)
        return row

    def update_preset(self, preset_id: str, rec) -> dict:
        for row in self._items:
            if row["id"] == preset_id:
                row["system_prompt"] = rec.system_prompt
                row["params"] = dict(rec.params)
                return row
        raise RuntimeError(f"Unknown preset id: {preset_id}")

    def by_name(self) -> dict[str, dict]:
        return {p["name"]: p for p in self._items}


@pytest.mark.unit
class TestHeylookCliPresetAssist:
    def test_assist_runs_tool_loop_shows_combined_diff_and_applies_on_confirm(self):
        store = _FakePresetStore([
            {"name": "Coder", "system_prompt": "Write clean Python.", "params": {"temperature": 0.2}},
            {"name": "Reviewer", "system_prompt": "Review code carefully.", "params": {"temperature": 0.3}},
        ])

        seen_payloads: list[dict] = []
        turn_responses = iter([
            {
                "stop_reason": "tool_use",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "list_presets", "input": {}},
                ],
            },
            {
                "stop_reason": "tool_use",
                "content": [
                    {"type": "tool_use", "id": "tu_2", "name": "get_preset", "input": {"name": "Coder"}},
                    {"type": "tool_use", "id": "tu_3", "name": "get_preset", "input": {"name": "Reviewer"}},
                ],
            },
            {
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_4",
                        "name": "propose_preset_update",
                        "input": {
                            "name": "Coder",
                            "system_prompt": "Write clean Python. Avoid em-dashes.",
                        },
                    },
                    {
                        "type": "tool_use",
                        "id": "tu_5",
                        "name": "propose_preset_update",
                        "input": {
                            "name": "Reviewer",
                            "system_prompt": "Review code carefully. Avoid em-dashes.",
                        },
                    },
                ],
            },
            {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Staged updates for Coder and Reviewer."}],
            },
        ])

        def fake_message(payload: dict) -> dict:
            seen_payloads.append(payload)
            return next(turn_responses)

        out = io.StringIO()
        err = io.StringIO()
        inputs = iter(["d", "a"])
        rc = cli.main(
            ["presets", "assist", "--model", "qwen3", "Weave in: avoid em-dashes"],
            store=store,
            message_fn=fake_message,
            out=out,
            err=err,
            input_fn=lambda _p: next(inputs),
        )
        assert rc == 0, err.getvalue()
        stdout = out.getvalue()
        assert "-> list_presets()" in stdout
        assert "-> propose_preset_update('Coder')" in stdout
        assert "Already exist (2):" in stdout
        assert "=== Coder (existing -> incoming) ===" in stdout
        assert "=== Reviewer (existing -> incoming) ===" in stdout
        assert "Import complete: 2 updated." in stdout

        # Verify params were preserved when model omitted `params`
        after = store.by_name()
        assert after["Coder"]["system_prompt"] == "Write clean Python. Avoid em-dashes."
        assert after["Coder"]["params"] == {"temperature": 0.2}
        assert after["Reviewer"]["system_prompt"] == "Review code carefully. Avoid em-dashes."
        assert after["Reviewer"]["params"] == {"temperature": 0.3}
        assert len(seen_payloads) == 4


@pytest.mark.unit
class TestGemma4AndDiffusionGuards:
    def test_strip_specials_preserves_gemma4_tool_delimiters_when_tools_active(self):
        from types import SimpleNamespace
        from heylook_llm.reasoning_parser import parse_reasoning, parser_factory_for

        info = SimpleNamespace(
            chat_template="...<|tool_call>...<tool_call|>...",
            has_gemma_channel_structure=True,
            has_harmony_structure=False,
            has_recipient_channel_structure=False,
            has_thinking_markers=False,
            prefills_thinking=False,
            special_tokens=frozenset({"<|tool_call>", "<tool_call|>", '<|"|>', "<turn|>"}),
        )

        class FakeProv:
            def template_info(self):
                return info

            def effective_thinking(self, req):
                return False

        raw = '<|tool_call>call:get_preset{name:<|"|>Coder<|"|>}<tool_call|><turn|>'
        req_with_tools = ChatRequest(
            model="gemma4",
            messages=[ChatMessage(role="user", content="hi")],
            tools=[{"type": "function", "function": {"name": "get_preset", "parameters": {}}}],
        )
        content_with, _ = parse_reasoning(raw, parser_factory_for(FakeProv(), req_with_tools)())
        assert content_with == '<|tool_call>call:get_preset{name:<|"|>Coder<|"|>}<tool_call|>'

        req_no_tools = ChatRequest(
            model="gemma4",
            messages=[ChatMessage(role="user", content="hi")],
        )
        content_without, _ = parse_reasoning(raw, parser_factory_for(FakeProv(), req_no_tools)())
        assert "<|tool_call>" not in content_without
        assert "<turn|>" not in content_without

    def test_inkling_tool_call_survives_the_frame_parser_to_the_extractor(self):
        """Inkling's tool call is a whole message frame. The frame parser hands
        it on as content, the strip keeps its frame when the request has tools,
        and mlx-vlm's inkling extractor (start/end = the frame tokens) parses
        it, through the same filter the provider builds."""
        from types import SimpleNamespace
        from heylook_llm.tool_parsers import load_tool_module, process_tool_calls
        from heylook_llm.reasoning_parser import parse_reasoning, parser_factory_for
        from heylook_llm.tool_calling import ToolCallStreamFilter

        frame = ("<|message_model|>", "<|end_message|>", "<|content_thinking|>",
                 "<|content_text|>", "<|content_invoke_tool_json|>")
        info = SimpleNamespace(
            chat_template="...<|content_thinking|>...<|content_invoke_tool_json|>...<|end_message|>",
            has_message_frame_structure=True, has_gemma_channel_structure=False,
            has_harmony_structure=False, has_recipient_channel_structure=False,
            has_thinking_markers=False, prefills_thinking=False,
            special_tokens=frozenset(frame + ("<|content_model_end_sampling|>",)),
        )

        class FakeProv:
            def template_info(self):
                return info

            def effective_thinking(self, req):
                return False

        tools = [{"type": "function", "function": {
            "name": "get_weather", "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}}}}}]
        raw = ("<|message_model|><|content_thinking|>Need the tool.<|end_message|>"
               "<|message_model|>get_weather<|content_invoke_tool_json|>"
               '{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>')
        req = ChatRequest(model="inkling", messages=[ChatMessage(role="user", content="hi")],
                          tools=tools)
        content, thinking = parse_reasoning(raw, parser_factory_for(FakeProv(), req)())
        assert thinking == "Need the tool."

        module = load_tool_module("inkling")
        filt = ToolCallStreamFilter(
            module.tool_call_start, module.tool_call_end,
            lambda span: (lambda r: (r.calls, r.remaining_text))(
                process_tool_calls(span, module, tools)))
        prose, calls = filt.feed(content)
        tail, more = filt.flush()
        calls += more
        assert (prose + tail).strip() == ""
        assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls] == [
            ("get_weather", {"city": "Paris"})]

    def test_gemma4_post_tool_response_starts_inside_thinking(self):
        from types import SimpleNamespace
        from heylook_llm.reasoning_parser import parse_reasoning, parser_factory_for

        info = SimpleNamespace(
            chat_template="{% elif ns.prev_message_type == 'tool_response' and enable_thinking %}<|channel>thought\n{% endif %}<|tool_call>",
            has_gemma_channel_structure=True,
            has_harmony_structure=False,
            has_recipient_channel_structure=False,
            has_thinking_markers=False,
            prefills_thinking=False,
            special_tokens=frozenset({"<|tool_call>", "<tool_call|>", '<|"|>', "<turn|>"}),
        )

        class FakeProv:
            def template_info(self):
                return info

            def effective_thinking(self, req):
                return True

        req = ChatRequest(
            model="gemma4",
            messages=[
                ChatMessage(role="user", content="Update Coder"),
                ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[{"id": "c1", "type": "function", "function": {"name": "list_presets", "arguments": "{}"}}],
                ),
                ChatMessage(role="tool", tool_call_id="c1", content='{"presets": []}'),
            ],
            tools=[{"type": "function", "function": {"name": "list_presets", "parameters": {}}}],
        )
        raw = "All presets have been staged.<channel|>Done! I staged updates for all 3 presets.<turn|>"
        content, thinking = parse_reasoning(raw, parser_factory_for(FakeProv(), req)())
        assert thinking == "All presets have been staged."
        assert content == "Done! I staged updates for all 3 presets."


@pytest.mark.unit
class TestQwen4ToolCalling:
    def _tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                            "count": {"type": "integer"},
                            "ratio": {"type": "number"},
                            "flag": {"type": "boolean"},
                            "meta": {"type": "object"},
                            "union_str_bool": {"type": ["string", "boolean"]},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "strict_fn",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": {"n": {"type": "integer", "minimum": 1}},
                        "required": ["n"],
                    },
                },
            },
        ]

    @staticmethod
    def _run(filt: Qwen4ToolStreamFilter, chunks: list[str]):
        prose_parts: list[str] = []
        calls: list[dict] = []
        for ch in chunks:
            p, c = filt.feed(ch)
            if p:
                prose_parts.append(p)
            calls.extend(c)
        p, c = filt.flush()
        if p:
            prose_parts.append(p)
        calls.extend(c)
        return "".join(prose_parts), [
            (call["function"]["name"], json.loads(call["function"]["arguments"]))
            for call in calls
        ]

    def test_infer_tool_parser_name_distinguishes_qwen4_from_qwen3_coder(self):
        qwen4_tmpl = (
            "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}"
            "{{- '<tool_call>\\n<function={function-name}>\\n</function>\\n</tool_call>' -}}"
        )
        assert infer_tool_parser_name(qwen4_tmpl) == "qwen4"
        assert infer_tool_parser_name("<tool_call>\n<function=foo>") == "qwen3_coder"

    def test_inline_xml_tags_inside_string_value_and_bare_prose_tag(self):
        text = (
            "Inline <tool_call> mention stays prose.\n"
            "<tool_call>\n"
            "<function=edit_file>\n"
            "<parameter=path>\n"
            "null\n"
            "</parameter>\n"
            "<parameter=content>\n"
            "line1 </parameter> still inside\n"
            "<tool_call> literal inline </tool_call>\n"
            "</parameter>\n"
            "<parameter=count>\n"
            "42\n"
            "</parameter>\n"
            "<parameter=ratio>\n"
            "NaN\n"
            "</parameter>\n"
            "<parameter=flag>\n"
            "True\n"
            "</parameter>\n"
            "<parameter=meta>\n"
            '{"a": [1, 2]}\n'
            "</parameter>\n"
            "<parameter=union_str_bool>\n"
            "True\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
        )
        whole = self._run(Qwen4ToolStreamFilter(self._tools()), [text])
        char_stream = self._run(Qwen4ToolStreamFilter(self._tools()), list(text))
        assert char_stream == whole

        prose, calls = whole
        assert prose == "Inline <tool_call> mention stays prose.\n"
        assert len(calls) == 1
        name, args = calls[0]
        assert name == "edit_file"
        assert args["path"] == "null"  # string-typed "null" stays string
        assert args["content"] == (
            "line1 </parameter> still inside\n"
            "<tool_call> literal inline </tool_call>"
        )
        assert args["count"] == 42
        assert args["ratio"] == "NaN"  # non-finite float rejected, stays raw string
        assert args["flag"] is True  # Python-cased bool decoded for boolean schema
        assert args["meta"] == {"a": [1, 2]}
        assert args["union_str_bool"] == "True"  # string union keeps raw text

    def test_three_stage_parameter_repair(self):
        # Missing </parameter> before required `content` and misspelled </parameter1> at end.
        text = (
            "<tool_call>\n"
            "<function=edit_file>\n"
            "<parameter=path>\n"
            "foo.py\n"
            "<parameter=content>\n"
            "print(1)\n"
            "</parameter1>\n"
            "</function>\n"
            "</tool_call>"
        )
        filt = Qwen4ToolStreamFilter(self._tools())
        prose, calls = self._run(filt, [text])
        assert prose == ""
        assert calls == [("edit_file", {"path": "foo.py", "content": "print(1)"})]
        assert filt.repaired_count == 1

    def test_incomplete_and_malformed_calls_are_suppressed_not_leaked(self):
        truncated = (
            "Checking.\n"
            "<tool_call>\n"
            "<function=edit_file>\n"
            "<parameter=path>\n"
            "foo.py"
        )
        filt = Qwen4ToolStreamFilter(self._tools())
        prose, calls = self._run(filt, list(truncated))
        assert prose == "Checking.\n"
        assert calls == []
        assert filt.dropped_count == 1

        bad_strict = (
            "<tool_call>\n"
            "<function=strict_fn>\n"
            "<parameter=n>\n"
            "0\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        filt2 = Qwen4ToolStreamFilter(self._tools())
        prose2, calls2 = self._run(filt2, [bad_strict])
        assert prose2 == ""
        assert calls2 == []
        assert filt2.dropped_count == 1

    def test_end_to_end_qwen4_prefilled_thinking_with_tool_call_sse(self):
        from heylook_llm.providers.common.template_info import ModelTemplateInfo
        from heylook_llm.reasoning_parser import select_reasoning_parser

        info = ModelTemplateInfo(
            has_thinking_markers=True,
            prefills_thinking=True,
            special_tokens=frozenset({"<|im_end|>", "<tool_call>", "</tool_call>"}),
        )
        parser = select_reasoning_parser(
            info,
            thinking_enabled=True,
            preserve_tokens=frozenset({"<tool_call>", "</tool_call>"}),
        )
        filt = Qwen4ToolStreamFilter(self._tools())
        translator = StreamingEventTranslator(
            "msg_q4", "qwen4", thinking_parser=parser, tool_filter=filt
        )
        chunks = [
            "<think>Maybe call <tool_call> edit_file</think>",
            "<tool_call>\n<function=edit_file>\n<parameter=path>\na.py\n</parameter>\n",
            "<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call><|im_end|>",
        ]
        raw_events = []
        for c in chunks:
            raw_events.extend(translator.process_chunk(c))
        raw_events.extend(translator.flush())
        raw_events.append(translator.message_delta_event())

        parsed = [json.loads(ev.split("data: ", 1)[1]) for ev in raw_events]
        starts = [e["content_block"] for e in parsed if e["type"] == "content_block_start"]
        assert [b["type"] for b in starts] == ["thinking", "tool_use"]
        assert starts[1]["name"] == "edit_file"
        thinking_text = "".join(
            e["delta"]["thinking"]
            for e in parsed
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "thinking_delta"
        )
        assert thinking_text == "Maybe call <tool_call> edit_file"
        json_deltas = "".join(
            e["delta"]["partial_json"]
            for e in parsed
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta"
        )
        assert json.loads(json_deltas) == {"path": "a.py", "content": "hello"}

    @pytest.mark.parametrize("quote", ["`", '"', "'"])
    @pytest.mark.parametrize("char_by_char", [False, True])
    def test_tool_call_stream_filter_guards_quoted_inline_mentions(self, quote, char_by_char):
        text = (
            f"Wrap calls in {quote}<tool_call>{quote} tags when invoking tools. "
            'Here is the real call: <tool_call>{"name": "get_preset", "arguments": {"name": "Pirate"}}</tool_call>'
        )
        filt = ToolCallStreamFilter("<tool_call>", "</tool_call>", _fake_qwen_extractor)
        chunks = list(text) if char_by_char else [text]
        prose_parts: list[str] = []
        calls: list[dict] = []
        saw_mention_before_real = False
        for ch in chunks:
            p, c = filt.feed(ch)
            if p:
                prose_parts.append(p)
            if c:
                calls.extend(c)
            if not calls and f"{quote}<tool_call>{quote}" in "".join(prose_parts):
                saw_mention_before_real = True
        p, c = filt.flush()
        if p:
            prose_parts.append(p)
        if c:
            calls.extend(c)

        prose = "".join(prose_parts)
        assert prose == f"Wrap calls in {quote}<tool_call>{quote} tags when invoking tools. Here is the real call: "
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "get_preset"
        if char_by_char:
            assert saw_mention_before_real

    def test_parser_factory_recovers_unclosed_think_tool_call_streaming_and_non_streaming(self):
        from heylook_llm.providers.common.template_info import ModelTemplateInfo
        from heylook_llm.reasoning_parser import parser_factory_for

        class _StubProvider:
            def __init__(self, info):
                self._info = info

            def template_info(self):
                return self._info

            def effective_thinking(self, _req):
                return True

        qwen4_tmpl = (
            "Reasoning effort is set to medium."
            "<tool_call>\n<function={function-name}>\n</function>\n</tool_call>"
        )
        info = ModelTemplateInfo(
            chat_template=qwen4_tmpl,
            has_thinking_markers=True,
            prefills_thinking=True,
            special_tokens=frozenset({"<|im_end|>", "<tool_call>", "</tool_call>"}),
        )
        provider = _StubProvider(info)
        tools = self._tools()
        chat_req = ChatRequest(
            model="qwen4",
            messages=[ChatMessage(role="user", content="Edit a.py")],
            tools=tools,
        )
        make_parser = parser_factory_for(provider, chat_req)

        # Streaming through StreamingEventTranslator
        translator = StreamingEventTranslator(
            "msg_unclosed", "qwen4", thinking_parser=make_parser(), tool_filter=Qwen4ToolStreamFilter(tools)
        )
        raw_stream = (
            "Need to edit a.py.\n"
            "<tool_call>\n<function=edit_file>\n<parameter=path>\na.py\n</parameter>\n"
            "<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>\n</think><|im_end|>"
        )
        raw_events = []
        for ch in list(raw_stream):
            raw_events.extend(translator.process_chunk(ch))
        raw_events.extend(translator.flush())
        raw_events.append(translator.message_delta_event())

        parsed = [json.loads(ev.split("data: ", 1)[1]) for ev in raw_events]
        starts = [e["content_block"] for e in parsed if e["type"] == "content_block_start"]
        assert [b["type"] for b in starts] == ["thinking", "tool_use"]
        assert starts[1]["name"] == "edit_file"
        thinking_text = "".join(
            e["delta"]["thinking"]
            for e in parsed
            if e["type"] == "content_block_delta" and e["delta"]["type"] == "thinking_delta"
        )
        assert thinking_text == "Need to edit a.py.\n"

        # Non-streaming through _non_stream_messages
        msg_req = MessageCreateRequest(
            model="qwen4",
            messages=[Message(role="user", content="Edit a.py")],
            tools=[_sample_tool()],
        )

        def _gen():
            yield GenerationChunk(text=raw_stream, finish_reason="stop", prompt_tokens=5, generation_tokens=20)

        resp = asyncio.run(
            _non_stream_messages(
                _gen(),
                msg_req,
                "req_unclosed",
                0.0,
                provider=provider,
                make_parser=make_parser,
                tool_filter=Qwen4ToolStreamFilter(tools),
            )
        )
        assert resp.stop_reason == "tool_use"
        assert [b.type for b in resp.content] == ["thinking", "tool_use"]
        assert resp.content[0].thinking == "Need to edit a.py.\n"
        assert resp.content[1].name == "edit_file"
        assert resp.content[1].input == {"path": "a.py", "content": "hello"}

        # tool_choice="none" keeps <tool_call> inside thinking
        chat_none = ChatRequest(
            model="qwen4",
            messages=[ChatMessage(role="user", content="Edit a.py")],
            tools=tools,
            tool_choice="none",
        )
        p_none = parser_factory_for(provider, chat_none)()
        out_none = p_none.process_chunk(raw_stream) + p_none.flush()
        assert "".join(t for k, t in out_none if k == "content") == ""
        assert "<function=edit_file>" in "".join(t for k, t in out_none if k == "thinking")


@pytest.mark.unit
def test_atem_normalizes_dotted_bare_tool_names_and_boolean_schemas():
    from heylook_llm.tool_calling import AtemToolStreamFilter, parse_atem_tool_calls
    from heylook_llm.tool_parsers.parsers import atem as atem_parser

    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": {"type": "string"},
                        "any_meta": True,
                        "forbidden": False,
                    },
                    "required": ["cmd"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web.search",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
            },
        },
    ]

    for emitted, expected_name in (
        ("functions.bash", "bash"),
        ("bash.bash", "bash"),
        ("bash.", "bash"),
        ("web.search", "web.search"),
        ("other.unknown", "other.unknown"),
    ):
        xml = (
            "Checking.\n<atem:function_calls>\n"
            f'<atem:invoke name="{emitted}">\n'
            '<atem:parameter name="cmd">ls -la</atem:parameter>\n'
            '<atem:parameter name="any_meta">{"ok": 1}</atem:parameter>\n'
            '<atem:parameter name="forbidden">123</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls>"
        )
        calls, rem = parse_atem_tool_calls(xml, tools)
        assert len(calls) == 1
        assert calls[0]["name"] == expected_name
        assert rem == "Checking.\n"
        if expected_name == "bash":
            # String param stays str, True schema parses JSON dict, False schema keeps raw string.
            assert calls[0]["arguments"] == {
                "cmd": "ls -la",
                "any_meta": {"ok": 1},
                "forbidden": "123",
            }
        parsed_mod = atem_parser.parse_tool_call(xml, tools=tools)
        assert parsed_mod["name"] == expected_name

    # Streaming AtemToolStreamFilter normalizes dotted bare names across chunk splits.
    filt = AtemToolStreamFilter(tools)
    sample = (
        'Done.<atem:function_calls><atem:invoke name="functions.bash">'
        '<atem:parameter name="cmd">pwd</atem:parameter>'
        "</atem:invoke></atem:function_calls>"
    )
    prose_parts = []
    out_calls = []
    for ch in sample:
        p_txt, c_list = filt.feed(ch)
        prose_parts.append(p_txt)
        out_calls.extend(c_list)
    p_tail, c_tail = filt.flush()
    prose_parts.append(p_tail)
    out_calls.extend(c_tail)
    assert "".join(prose_parts) == "Done."
    assert len(out_calls) == 1
    assert out_calls[0]["function"]["name"] == "bash"
    assert json.loads(out_calls[0]["function"]["arguments"]) == {"cmd": "pwd"}


@pytest.mark.unit
def test_schema_param_codec_rejects_float_overflow_to_inf():
    from heylook_llm.tool_calling import SchemaParamCodec

    root = {
        "type": "object",
        "properties": {"score": {"type": "number"}},
    }
    assert SchemaParamCodec.parse_param_value("1e400", {"type": "number"}, root) == "1e400"
    assert SchemaParamCodec.parse_param_value("-1e400", {"type": "number"}, root) == "-1e400"
    assert SchemaParamCodec.parse_param_value("NaN", {"type": "number"}, root) == "NaN"
    assert SchemaParamCodec.parse_param_value("Infinity", {"type": "number"}, root) == "Infinity"
    assert SchemaParamCodec.parse_param_value("3.25", {"type": "number"}, root) == 3.25
