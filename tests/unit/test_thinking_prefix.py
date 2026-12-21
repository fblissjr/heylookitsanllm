"""Unit tests for ``ThinkingConfig.prefix`` (``thinking_prefix``) end-to-end."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from heylook_llm.config import ChatMessage, ChatRequest
from heylook_llm.providers.base import InvalidGenerationRequest
from heylook_llm.providers.common.template_info import template_info_from_body
from heylook_llm.providers.llama_server_provider import LlamaServerProvider
from heylook_llm.reasoning_parser import parse_reasoning, parser_factory_for
from heylook_llm.schema.converters import to_chat_request, warm_to_chat_request
from heylook_llm.schema.messages import CacheWarmRequest, MessageCreateRequest, ThinkingConfig


GEMMA4_TMPL = (
    "{% for m in messages %}<|turn>{{ m.role }}\n"
    "{% if m.thinking %}<|channel>thought\n{{ m.thinking }}<channel|>{% endif %}"
    "{{ m.content }}<turn|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|turn>model\n"
    "{% if enable_thinking %}<|channel>thought\n{% endif %}{% endif %}"
)

MUSE_TMPL = (
    "{% for m in messages %}<|start|>{{ m.role }}"
    "{% if m.thinking %} to=self<|message|>{{ m.thinking }}<|eom|><|start|>assistant{% endif %}"
    " to=user<|message|>{{ m.content }}<|eot|>{% endfor %}"
    "{% if add_generation_prompt %}<|start|>assistant{% endif %}"
)

QWEN4_TMPL = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)

PLAIN_TMPL = (
    "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)


class _FakeTokenizer:
    def __init__(self, template: str):
        self.chat_template = template

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=None,
        **kwargs,
    ):
        from jinja2 import Environment

        env = Environment()
        return env.from_string(self.chat_template).render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            **kwargs,
        )


@pytest.mark.unit
class TestThinkingPrefixSchemaAndConverters:
    def test_thinking_config_prefix_validation_and_blank_normalization(self):
        cfg = ThinkingConfig(prefix="Be concise and skip preamble. ")
        assert cfg.prefix == "Be concise and skip preamble. "

        blank = ThinkingConfig(prefix="   \n\t ")
        assert blank.prefix is None

        with pytest.raises(ValidationError, match="thinking.prefix"):
            ThinkingConfig(type="disabled", prefix="Direct answer.")

    def test_to_chat_request_and_warm_to_chat_request_carry_prefix_and_enable_thinking(self):
        msg_req = MessageCreateRequest(
            model="gemma4",
            messages=[{"role": "user", "content": "Describe this"}],
            thinking={"prefix": "Direct answer only. "},
        )
        chat_req = to_chat_request(msg_req)
        assert chat_req.enable_thinking is True
        assert chat_req.thinking_prefix == "Direct answer only. "
        assert chat_req.starts_with_thinking_injection() is True
        assert chat_req.resumes_thinking() is False

        warm_req = CacheWarmRequest(
            model="gemma4",
            messages=[{"role": "user", "content": "Describe this"}],
            thinking={"prefix": "Direct answer only. "},
        )
        warm_chat = warm_to_chat_request(warm_req)
        assert warm_chat.warm_only is True
        assert warm_chat.enable_thinking is True
        assert warm_chat.thinking_prefix == "Direct answer only. "


@pytest.mark.unit
class TestThinkingPrefixMLX:
    @pytest.mark.parametrize(
        "tmpl,expected_tail",
        [
            (GEMMA4_TMPL, "<|turn>model\n<|channel>thought\nConcise only. "),
            (MUSE_TMPL, "<|start|>assistant to=self<|message|>Concise only. "),
            (QWEN4_TMPL, "<|im_start|>assistant\n<think>\nConcise only. "),
        ],
    )
    def test_unified_text_strategy_appends_prefix_without_double_opener(self, tmpl, expected_tail):
        pytest.importorskip("mlx.core")
        from heylook_llm.providers.common.mlx_strategies import UnifiedTextStrategy

        info = template_info_from_body(tmpl)
        tok = _FakeTokenizer(tmpl)
        strat = UnifiedTextStrategy(is_vlm=False, template_info=info, model_id="m")
        req = ChatRequest(
            model="m",
            messages=[ChatMessage(role="user", content="Hi")],
            enable_thinking=True,
            thinking_prefix="Concise only. ",
        )
        prompt = strat.build_prompt(req, {"enable_thinking": True}, model=SimpleNamespace(config=SimpleNamespace()), processor=tok)
        assert prompt.endswith(expected_tail), repr(prompt)
        # User turn must NOT be dropped (unlike assistant resumes_thinking)
        assert "Hi" in prompt

        # Warm-only with open_final_user_turn=False warms the exact same prefix!
        warm_req = req.model_copy(update={"warm_only": True, "open_final_user_turn": False})
        warm_prompt = strat.build_prompt(
            warm_req, {"enable_thinking": True}, model=SimpleNamespace(config=SimpleNamespace()), processor=tok
        )
        assert warm_prompt == prompt

    def test_parser_factory_starts_inside_thinking_for_prefix_requests(self):
        for tmpl, closer in (
            (GEMMA4_TMPL, "<channel|>Final answer."),
            (MUSE_TMPL, "<|eom|><|start|>assistant to=user<|message|>Final answer."),
            (QWEN4_TMPL, "</think>Final answer."),
        ):
            info = template_info_from_body(tmpl)
            provider = SimpleNamespace(
                template_info=lambda info=info: info,
                effective_thinking=lambda _req: True,
            )
            req = ChatRequest(
                model="m",
                messages=[ChatMessage(role="user", content="Hi")],
                enable_thinking=True,
                thinking_prefix="Skip preamble. ",
            )
            parser = parser_factory_for(provider, req)()
            reply_text, thinking_text = parse_reasoning("Rest of thought." + closer, parser)
            assert thinking_text is not None and "Rest of thought." in thinking_text
            assert "Final answer." in reply_text

    def test_validate_request_refuses_invalid_thinking_prefix_combos(self):
        pytest.importorskip("mlx.core")
        from heylook_llm.providers.base import SamplingReport
        from heylook_llm.providers.common.mlx_strategies import validate_mlx_request_capabilities

        plain_info = template_info_from_body(PLAIN_TMPL)
        gemma_info = template_info_from_body(GEMMA4_TMPL)

        def _make_provider(info):
            return SimpleNamespace(
                model_id="m",
                model=SimpleNamespace(language_model=None),
                is_vlm=False,
                _template_info=info,
                loaded_chat_template=info.chat_template,
                _detect_images_optimized=lambda _m: False,
                _serves_video=lambda: False,
                _supports_system_media=lambda: False,
            )

        sr = SamplingReport(values={}, sources={}, dropped=())

        # Non-thinking template -> 400
        req_plain = ChatRequest(
            model="m",
            messages=[ChatMessage(role="user", content="Hi")],
            thinking_prefix="Direct. ",
        )
        with pytest.raises(InvalidGenerationRequest, match="thinking.prefix"):
            validate_mlx_request_capabilities(_make_provider(plain_info), req_plain, {}, sr)

        # Explicitly disabled thinking -> 400
        req_disabled = ChatRequest(
            model="m",
            messages=[ChatMessage(role="user", content="Hi")],
            enable_thinking=False,
            thinking_prefix="Direct. ",
        )
        with pytest.raises(InvalidGenerationRequest, match="thinking.prefix"):
            validate_mlx_request_capabilities(_make_provider(gemma_info), req_disabled, {}, sr)

        # Assistant continuation -> 400
        req_cont = ChatRequest(
            model="m",
            messages=[
                ChatMessage(role="user", content="Hi"),
                ChatMessage(role="assistant", content="Partial"),
            ],
            thinking_prefix="Direct. ",
        )
        with pytest.raises(InvalidGenerationRequest, match="thinking.prefix"):
            validate_mlx_request_capabilities(_make_provider(gemma_info), req_cont, {}, sr)

        # warm_only + open_final_user_turn -> 400
        req_warm_open = ChatRequest(
            model="m",
            messages=[ChatMessage(role="user", content="Hi")],
            warm_only=True,
            open_final_user_turn=True,
            thinking_prefix="Direct. ",
        )
        with pytest.raises(InvalidGenerationRequest, match="open_final_user_turn"):
            validate_mlx_request_capabilities(_make_provider(gemma_info), req_warm_open, {}, sr)


@pytest.mark.unit
class TestThinkingPrefixGGUF:
    def test_gguf_appends_reasoning_content_continuation_and_guards_unsupported(self):
        p = LlamaServerProvider(
            "gemma4-gguf",
            {"model_path": "/nonexistent.gguf", "supports_thinking": True},
            verbose=False,
        )
        req = ChatRequest(
            model="gemma4-gguf",
            messages=[ChatMessage(role="user", content="Hi")],
            thinking_prefix="Skip meta preamble. ",
        )
        payload = p._build_payload(req)
        assert payload["reasoning_control"] is True
        assert payload["chat_template_kwargs"]["enable_thinking"] is True
        assert payload["messages"][-1] == {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Skip meta preamble. ",
        }

        # Non-thinking GGUF model -> 400
        p_plain = LlamaServerProvider(
            "plain-gguf",
            {"model_path": "/nonexistent.gguf", "supports_thinking": False},
            verbose=False,
        )
        with pytest.raises(InvalidGenerationRequest, match="thinking.prefix"):
            p_plain._build_payload(req)


@pytest.mark.unit
class TestThinkingPrefixStoredSetting:
    """thinking_prefix as a stored setting (presets, conversation params): Chat's
    generate route sends it only on a fresh reply that thinks, and its text
    never enters the content-free sampling receipt."""

    _OFF_DEPTH = {"depth": {"variable": "reasoning_effort", "values": ["none", "high"],
                            "aliases": {"off": "none"}, "off": ["none"], "unknown": "refuse"}}
    _OFF_DEFAULT = {"depth": {**_OFF_DEPTH["depth"], "default": "none"}}
    _DEPTH_CAPS = ["chat", "thinking", "reasoning_effort"]

    @pytest.mark.parametrize("params, rows_end, continuing, defaults, thinking, caps, sent", [
        ({}, "user", False, (True, None), "off_depth", ["chat", "thinking"], True),         # model default on
        ({"enable_thinking": True}, "user", False, (False, None), "off_depth",
         ["chat", "thinking"], True),                                                     # explicit on beats default off
        ({}, "user", False, (False, None), "off_depth", ["chat", "thinking"], False),       # model default off
        ({"enable_thinking": False}, "user", False, (True, None), "off_depth",
         ["chat", "thinking"], False),
        ({"reasoning_effort": "none"}, "user", False, (True, None), "off_depth", _DEPTH_CAPS, False),
        ({"reasoning_effort": "off"}, "user", False, (True, None), "off_depth", _DEPTH_CAPS, False),  # alias
        ({}, "user", False, (True, "none"), "off_depth", _DEPTH_CAPS, False),    # heylook.toml default depth off
        ({}, "user", False, (True, None), "off_default", _DEPTH_CAPS, False),    # template default depth off
        ({"reasoning_effort": "high"}, "user", False, (True, None), "off_default",
         _DEPTH_CAPS, True),                                                      # explicit level beats it
        ({}, "assistant", True, (True, None), "off_depth", ["chat", "thinking"], False),     # continue
        ({}, "assistant", False, (True, None), "off_depth", ["chat", "thinking"], False),    # trailing assistant
        ({}, "user", False, (True, None), "off_depth", ["chat"], False),                     # no thinking capability
    ])
    def test_generate_route_sends_a_stored_prefix_only_on_fresh_thinking_replies(
            self, params, rows_end, continuing, defaults, thinking, caps, sent):
        from heylook_llm.conversation_generate_api import _build_chat_request

        rows = [{"role": "user", "content_blocks": [{"type": "text", "text": "hi"}]}]
        if rows_end == "assistant":
            rows.append({"role": "assistant", "content_blocks": [{"type": "text", "text": "Once"}]})
        conv = {"system_prompt": None, "params": {**params, "thinking_prefix": "Plan:\n"}}
        req = _build_chat_request(
            conv, rows, caps=caps, model_id="m", overrides={}, continuing=continuing,
            dropped={"images": 0, "audio": 0}, media={},
            thinking=self._OFF_DEFAULT if thinking == "off_default" else self._OFF_DEPTH,
            thinking_defaults=defaults,
        )
        assert req.thinking_prefix == ("Plan:\n" if sent else None)

    @pytest.mark.parametrize("kwargs, refused", [
        ({"enable_thinking": False}, "thinking: false"),
        ({"reasoning_effort": "none"}, "turns this model's thinking off"),
        ({"reasoning_effort": "off"}, "turns this model's thinking off"),   # alias of none
        ({"reasoning_effort": "high"}, None),
        ({}, None),                     # no depth named: the client asked for an opener only
    ])
    def test_both_engines_refuse_an_opener_the_request_itself_switches_off(self, kwargs, refused,
                                                                          monkeypatch):
        """ONE check (thinking_controls.thinking_prefix_refusal) for both
        engines; gguf is driven through its own guard to prove it is wired."""
        from heylook_llm.thinking_controls import thinking_prefix_refusal

        req = ChatRequest(model="m", messages=[ChatMessage(role="user", content="Hi")],
                          thinking_prefix="Plan: ", **kwargs)
        why = thinking_prefix_refusal(req, self._OFF_DEPTH)
        assert (why is None) if refused is None else (refused in why)

        monkeypatch.setattr(LlamaServerProvider, "thinking_controls",
                            property(lambda _self: {"switch": "enable_thinking", **self._OFF_DEPTH}))
        p = LlamaServerProvider("gguf", {"model_path": "/nonexistent.gguf"}, verbose=False)
        if refused is None:
            assert p._build_payload(req)["messages"][-1]["reasoning_content"] == "Plan: "
        else:
            with pytest.raises(InvalidGenerationRequest, match="thinking.prefix"):
                p._build_payload(req)

    def test_prefix_text_stays_out_of_the_sampling_receipt(self):
        from heylook_llm.samplers import CONTENT_SAMPLER_FIELDS, resolve_effective_sampling_trace

        assert CONTENT_SAMPLER_FIELDS == {"thinking_prefix"}
        req = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}],
                          enable_thinking=True, thinking_prefix="Plan:", seed=7)
        trace = resolve_effective_sampling_trace(req, {}, thinking_capable=True)
        assert "thinking_prefix" not in trace.values and "thinking_prefix" not in trace.sources
        assert trace.values["seed"] == 7

    def test_template_info_ignores_jinja_comments(self):
        tmpl = (
            "{# Direct-only variant: omits <think>...</think> and ignores enable_thinking #}\n"
            "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"
        )
        info = template_info_from_body(tmpl)
        assert info.has_thinking_markers is False
        assert info.supports_enable_thinking is False
        assert info.prefills_thinking is False
        assert info.chat_template == tmpl

    def test_all_bundled_templates_are_comment_invariant_and_muse_keeps_parser(self, monkeypatch):
        from dataclasses import replace

        from heylook_llm.chat_template_files import template_handles_media
        from heylook_llm.data.chat_templates import list_bundled_variants, list_families
        from heylook_llm.providers.common import template_info as ti

        def raw_info(body: str):
            with monkeypatch.context() as mp:
                mp.setattr(ti, "strip_jinja_comments", lambda s: s)
                return ti.template_info_from_body(body)

        # Negative meta-check: prove stripped vs raw comparison catches comment-only markers
        # (the exact Muse direct-prefill regression from 2e69e5d0).
        broken_muse = "{# to=self<|message|> #}{{ messages[0].content }}"
        assert ti.template_info_from_body(broken_muse).has_recipient_channel_structure is False
        assert raw_info(broken_muse).has_recipient_channel_structure is True

        checked = 0
        seen_muse_direct = set()
        for family in list_families():
            for name, path in list_bundled_variants(family):
                body = path.read_text(encoding="utf-8")
                stripped = ti.template_info_from_body(body)
                raw = raw_info(body)
                assert replace(stripped, chat_template="") == replace(
                    raw, chat_template=""
                ), (
                    f"{family}/{name} had a detection pattern match only in comments "
                    "(or differ when comments are stripped)"
                )
                if family == "gemma4":
                    assert stripped.has_gemma_channel_structure is True, f"{family}/{name}"
                elif family.startswith("muse_glimmer_"):
                    assert stripped.has_recipient_channel_structure is True, f"{family}/{name}"
                elif family.startswith("qwen"):
                    assert stripped.has_thinking_markers is True, f"{family}/{name}"
                key = f"{family}/{name}"
                if key in ("muse_glimmer_1_0/03-direct-prefill", "muse_glimmer_1_5/06-direct-prefill"):
                    seen_muse_direct.add(key)
                checked += 1
        assert checked >= 17
        assert seen_muse_direct == {
            "muse_glimmer_1_0/03-direct-prefill",
            "muse_glimmer_1_5/06-direct-prefill",
        }
        assert template_handles_media("{# omits <|image_pad|> #}{{ messages[0].content }}") is False

    def test_gemma4_clean_creative_does_not_inject_newline_before_channel_close(self):
        from jinja2 import Environment
        from heylook_llm.data.chat_templates import resolve_bundled_variant

        tmpl_path = resolve_bundled_variant("gemma4/01-clean-creative")
        assert tmpl_path is not None
        tmpl_text = tmpl_path.read_text(encoding="utf-8")
        rendered = Environment().from_string(tmpl_text).render(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "reasoning_content": "plan", "content": "Ans."},
                {"role": "user", "content": "again"},
            ],
            preserve_thinking=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        assert "<|channel>thought\nplan<channel|>Ans." in rendered
        assert "<|channel>thought\nplan\n<channel|>" not in rendered
