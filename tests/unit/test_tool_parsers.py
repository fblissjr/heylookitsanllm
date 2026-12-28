"""Pure-Python unit tests for native `heylook_llm.tool_parsers` (all 17 formats)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from heylook_llm.tool_parsers import (
    SPECS,
    ParseResult,
    ToolCallParseError,
    ToolParser,
    _infer_tool_parser_from_processor,
    infer_tool_parser,
    load_tool_module,
    process_tool_calls,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PARSERS_DIR = REPO_ROOT / "src" / "heylook_llm" / "tool_parsers"

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    }
]


@pytest.mark.unit
def test_tool_parsers_package_has_zero_mlx_or_mlx_vlm_imports():
    """Every module in src/heylook_llm/tool_parsers/ must stay pure Python."""
    py_files = sorted(TOOL_PARSERS_DIR.rglob("*.py"))
    assert len(py_files) >= 22  # 5 core modules + parsers/__init__ + 17 parsers
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in ("mlx", "mlx_vlm", "regex"), (py_file, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in ("mlx", "mlx_vlm", "regex"), (py_file, node.module)


@pytest.mark.unit
def test_registry_loads_all_17_parsers_and_satisfies_protocol():
    expected = {
        "atem",
        "cohere2_moe",
        "deepseek_v4",
        "ergo",
        "gemma4",
        "glm47",
        "harmony",
        "inkling",
        "json_tools",
        "kimi_k2",
        "longcat",
        "minicpm5",
        "minimax_m2",
        "minimax_m3",
        "mistral",
        "pythonic",
        "qwen3_coder",
    }
    assert {spec.name for spec in SPECS} == expected
    for name in sorted(expected):
        mod = load_tool_module(name)
        assert isinstance(mod, ToolParser), f"{name} does not satisfy ToolParser protocol"
        assert isinstance(mod.tool_call_start, str) and mod.tool_call_start
        assert isinstance(mod.tool_call_end, str)

    with pytest.raises(ValueError, match="Unknown tool parser type"):
        load_tool_module("does_not_exist")
    with pytest.raises(ValueError, match="Unknown tool parser override"):
        infer_tool_parser("anything", override="does_not_exist")


@pytest.mark.unit
def test_registry_inference_priority_and_multivariant_templates():
    # Format-specific parser outranks generic json_tools sharing <tool_call>.
    assert (
        infer_tool_parser("<tool_call> tool_call.name <arg_key>city</arg_key>")
        == "glm47"
    )
    assert infer_tool_parser("<tool_call> {{ tool_call.name }} </tool_call>") == "json_tools"
    assert infer_tool_parser({"default": "{{ m }}", "tool_use": "<ctrl3>x<ctrl4>"}) == "ergo"
    assert (
        infer_tool_parser([{"name": "tool_use", "template": "<|tool_call>call:f{}<tool_call|>"}])
        == "gemma4"
    )
    assert infer_tool_parser(None) is None

    proc_declared = SimpleNamespace(tool_parser_type="deepseek_v4")
    assert _infer_tool_parser_from_processor(proc_declared) == "deepseek_v4"

    proc_tok = SimpleNamespace(tokenizer=SimpleNamespace(chat_template="[TOOL_CALLS]"))
    assert _infer_tool_parser_from_processor(proc_tok) == "mistral"
    assert _infer_tool_parser_from_processor(proc_tok, override="harmony") == "harmony"


@pytest.mark.unit
@pytest.mark.parametrize(
    "parser_name, raw_output, expected_calls, expected_remaining",
    [
        (
            "atem",
            'Checking <atem:function_calls><atem:invoke name="get_weather">'
            '<atem:parameter name="city">Paris</atem:parameter>'
            '<atem:parameter name="days">3</atem:parameter>'
            "</atem:invoke></atem:function_calls>",
            [("get_weather", {"city": "Paris", "days": 3})],
            "Checking",
        ),
        (
            "cohere2_moe",
            '<|START_ACTION|>[{"tool_name": "get_weather", "parameters": {"city": "café"}}]<|END_ACTION|>',
            [("get_weather", {"city": "café"})],
            "",
        ),
        (
            "deepseek_v4",
            '<｜DSML｜tool_calls><｜DSML｜invoke name="get_weather">'
            '<｜DSML｜parameter name="city" string="true">007</｜DSML｜parameter>'
            '<｜DSML｜parameter name="days" string="false">2</｜DSML｜parameter>'
            "</｜DSML｜invoke></｜DSML｜tool_calls>",
            [("get_weather", {"city": "007", "days": 2})],
            "",
        ),
        (
            "ergo",
            '<ctrl3>{"name": "get_weather", "arguments": {"city": "Lyon"}}<ctrl4>',
            [("get_weather", {"city": "Lyon"})],
            "",
        ),
        (
            "gemma4",
            'Sure <|tool_call>call:get_weather{city:<|"|>Paris<|"|>,days:4,tags:[<|"|>a<|"|>,<|"|>b<|"|>]}<tool_call|>',
            [("get_weather", {"city": "Paris", "days": 4, "tags": ["a", "b"]})],
            "Sure",
        ),
        (
            "glm47",
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>007</arg_value>"
            "<arg_key>days</arg_key><arg_value>5</arg_value></tool_call>",
            [("get_weather", {"city": "007", "days": 5})],
            "",
        ),
        (
            "harmony",
            '<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city":"Rome","days":1}<|call|>',
            [("get_weather", {"city": "Rome", "days": 1})],
            "",
        ),
        (
            "inkling",
            '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Berlin"}}<|end_message|>',
            [("get_weather", {"city": "Berlin"})],
            "",
        ),
        (
            "json_tools",
            'Hi <tool_call>{"name": "get_weather", "arguments": {"city": "Oslo"}}</tool_call>',
            [("get_weather", {"city": "Oslo"})],
            "Hi",
        ),
        (
            "kimi_k2",
            '<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0'
            '<|tool_call_argument_begin|>{"city": "Tokyo", "days": 2}<|tool_call_end|>'
            "<|tool_calls_section_end|>",
            [("get_weather", {"city": "Tokyo", "days": 2})],
            "",
        ),
        (
            "longcat",
            "<longcat_tool_call>get_weather<longcat_arg_key>city</longcat_arg_key>"
            "<longcat_arg_value>007</longcat_arg_value>"
            "<longcat_arg_key>days</longcat_arg_key><longcat_arg_value>3</longcat_arg_value>"
            "</longcat_tool_call>",
            [("get_weather", {"city": "007", "days": 3})],
            "",
        ),
        (
            "minicpm5",
            '<function name="get_weather"><param name="city">007</param>'
            '<param name="days">7</param></function>',
            [("get_weather", {"city": "007", "days": 7})],
            "",
        ),
        (
            "minimax_m2",
            '<minimax:tool_call><invoke name="get_weather">'
            '<parameter name="city">Madrid</parameter>'
            '<parameter name="days">3</parameter>'
            '<parameter name="metric">true</parameter>'
            "</invoke></minimax:tool_call>",
            [("get_weather", {"city": "Madrid", "days": 3, "metric": True})],
            "",
        ),
        (
            "minimax_m3",
            ']<]minimax[>[<tool_call>]<]minimax[>[<invoke name="get_weather">'
            "]<]minimax[>[<city>Zurich]<]minimax[>[</city>"
            "]<]minimax[>[<days>2]<]minimax[>[</days>"
            "]<]minimax[>[</invoke>]<]minimax[>[</tool_call>",
            [("get_weather", {"city": "Zurich", "days": 2})],
            "",
        ),
        (
            "mistral",
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Dublin", "days": 4}',
            [("get_weather", {"city": "Dublin", "days": 4})],
            "",
        ),
        (
            "pythonic",
            '<|tool_call_start|>[get_weather(city="Vienna", days=2)]<|tool_call_end|>',
            [("get_weather", {"city": "Vienna", "days": 2})],
            "",
        ),
        (
            "qwen3_coder",
            "<tool_call><function=get_weather><parameter=city>007</parameter>"
            "<parameter=days>6</parameter><parameter=metric>true</parameter>"
            "</function></tool_call>",
            [("get_weather", {"city": "007", "days": 6, "metric": True})],
            "",
        ),
    ],
)
def test_process_tool_calls_all_17_formats(
    parser_name, raw_output, expected_calls, expected_remaining
):
    mod = load_tool_module(parser_name)
    res = process_tool_calls(raw_output, mod, WEATHER_TOOLS)
    assert isinstance(res, ParseResult)
    assert res.errors == [], f"{parser_name} produced unexpected errors: {res.errors}"
    assert res.remaining_text == expected_remaining
    assert len(res.calls) == len(expected_calls)
    for idx, (call, (exp_name, exp_args)) in enumerate(zip(res.calls, expected_calls)):
        assert call["type"] == "function"
        assert call["index"] == idx
        assert call["id"]
        assert call["function"]["name"] == exp_name
        assert json.loads(call["function"]["arguments"]) == exp_args


@pytest.mark.unit
def test_extractor_unterminated_errors_and_inkling_non_tool_frames():
    json_mod = load_tool_module("json_tools")
    unterminated = process_tool_calls('<tool_call>{"name":"get_weather","arguments":{}}', json_mod, WEATHER_TOOLS)
    assert unterminated.calls == []
    assert unterminated.errors == ["Unterminated tool call."]
    with pytest.raises(ToolCallParseError):
        unterminated.raise_if_failed(finish_reason="stop")
    # Truncation by max_tokens must not raise ToolCallParseError.
    unterminated.raise_if_failed(finish_reason="length")

    # Inkling text/thinking frames share markers with tool calls and must not error.
    inkling_mod = load_tool_module("inkling")
    non_tool = process_tool_calls(
        "<|message_model|><|content_text|>Hello world<|end_message|>",
        inkling_mod,
        WEATHER_TOOLS,
    )
    assert non_tool.calls == []
    assert non_tool.errors == []

    # Mistral classic JSON array shape also works.
    mistral_mod = load_tool_module("mistral")
    classic = process_tool_calls(
        '[TOOL_CALLS][{"name":"get_weather","arguments":{"city":"A"}},{"name":"get_weather","arguments":{"city":"B"}}]',
        mistral_mod,
        WEATHER_TOOLS,
    )
    assert len(classic.calls) == 2
    assert [json.loads(c["function"]["arguments"])["city"] for c in classic.calls] == ["A", "B"]


@pytest.mark.unit
def test_atem_schema_aware_and_qwen3_coder_unions_and_oom_needles():
    from heylook_llm.providers.base import GenerationFailed
    from heylook_llm.providers.common.embedding import is_oom_error

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_item",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string"},
                        "count": {"type": ["integer", "null"]},
                        "score": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                        "meta": {"$ref": "#/$defs/meta"},
                    },
                    "$defs": {
                        "meta": {
                            "type": "object",
                            "properties": {"tag": {"type": "string"}},
                        }
                    },
                },
            },
        }
    ]

    atem_mod = load_tool_module("atem")
    parsed_atem = atem_mod.parse_tool_call(
        '<atem:function_calls><atem:invoke name="lookup_item">'
        '<atem:parameter name="item_id">007</atem:parameter>'
        '<atem:parameter name="count">42</atem:parameter>'
        '<atem:parameter name="score">NaN</atem:parameter>'
        "</atem:invoke></atem:function_calls>",
        tools,
    )
    assert parsed_atem["arguments"]["item_id"] == "007"
    assert parsed_atem["arguments"]["count"] == 42
    assert parsed_atem["arguments"]["score"] == "NaN"

    q3_mod = load_tool_module("qwen3_coder")
    parsed_q3 = q3_mod.parse_tool_call(
        "<function=lookup_item>\n"
        "<parameter=item_id>\n007\n</parameter>\n"
        "<parameter=count>\nnull\n</parameter>\n"
        "<parameter=score>\n3.5\n</parameter>\n"
        '<parameter=meta>\n{"tag": "ok"}\n</parameter>\n'
        "</function>\n</tool_call>",
        tools,
    )
    assert parsed_q3 == {
        "name": "lookup_item",
        "arguments": {"item_id": "007", "count": None, "score": 3.5, "meta": {"tag": "ok"}},
    }

    assert is_oom_error(RuntimeError("[metal::malloc] Resource limit (163840 MB) exceeded"))
    assert GenerationFailed("oom", is_oom=True).is_oom is True
    assert GenerationFailed("other").is_oom is False
