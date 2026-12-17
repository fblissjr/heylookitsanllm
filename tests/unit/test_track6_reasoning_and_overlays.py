"""Track 6 regression tests: Reasoning FSM, capabilities, receipts, layer_cd spans, and overlays."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest


class _StubTokenizer:
    def __init__(self, table: dict[str, list[int]]):
        self._table = table
        self._id_to_text = {ids[0]: text for text, ids in table.items() if len(ids) == 1}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:  # noqa: ARG002
        return list(self._table.get(text, [999]))

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_text.get(int(i), "") for i in ids)


def test_thinking_fsm_terminal_done_blocks_reentry_and_force_close():
    from heylook_llm.providers.common.thinking_budget import (
        GracefulThinkingBudgetCriteria,
        ThinkingState,
    )

    tok = _StubTokenizer({"<think>": [1], "</think>": [2], "\n": [3], "hello": [10]})
    crit = GracefulThinkingBudgetCriteria(
        tok,
        10,
        thinking_end_token="</think>",
        thinking_start_token="<think>",
        enable_thinking=True,
        prompt_preopens_thinking=False,
    )
    assert crit.state == ThinkingState.BEFORE_THINK
    assert crit(1) is None
    assert crit.state == ThinkingState.IN_THINK
    assert crit(10) is None
    assert crit.thinking_token_count == 1

    # Closing transitions to terminal DONE
    assert crit(2) is None
    assert crit.state == ThinkingState.DONE
    assert crit.in_thinking is False

    # A second <think> later in the reply MUST NOT re-enter IN_THINK
    assert crit(1) is None
    assert crit.state == ThinkingState.DONE
    assert crit.in_thinking is False
    assert crit(10) is None
    assert crit.thinking_token_count == 1

    # reset_thinking_state re-arms from initial state; force_close transitions IN_THINK -> CLOSING
    crit.reset_thinking_state()
    assert crit.state == ThinkingState.BEFORE_THINK
    crit(1)
    assert crit.state == ThinkingState.IN_THINK
    forced = crit.force_close()
    assert crit.state == ThinkingState.CLOSING
    assert forced == 3  # leading newline
    assert crit(3) == 2  # closer token
    assert crit(2) is None
    assert crit.state == ThinkingState.DONE


def test_thinking_fsm_gemma4_awaiting_channel_ignores_non_thought_channels():
    from heylook_llm.providers.common.thinking_budget import (
        GracefulThinkingBudgetCriteria,
        ThinkingState,
    )

    tok = _StubTokenizer(
        {
            "<|channel>": [1],
            "<channel|>": [2],
            "\n": [3],
            "call:": [20],
            "thought\n": [21],
            "word": [22],
        }
    )
    crit = GracefulThinkingBudgetCriteria(
        tok,
        2,
        thinking_end_token="<channel|>",
        thinking_start_token="<|channel>",
        enable_thinking=True,
        prompt_preopens_thinking=False,
    )
    # <|channel> followed by "call:" must NOT enter IN_THINK
    assert crit(1) is None
    assert crit.state == ThinkingState.AWAITING_CHANNEL
    assert crit(20) is None
    assert crit.state == ThinkingState.BEFORE_THINK
    assert crit.in_thinking is False

    # <|channel> followed by "thought\n" enters IN_THINK
    assert crit(1) is None
    assert crit.state == ThinkingState.AWAITING_CHANNEL
    assert crit(21) is None
    assert crit.state == ThinkingState.IN_THINK
    assert crit.in_thinking is True


def test_thinking_fsm_disables_cleanly_on_multitoken_marker():
    from heylook_llm.providers.common.thinking_budget import (
        GracefulThinkingBudgetCriteria,
        ThinkingState,
    )

    tok = _StubTokenizer({"<think>": [1], "</think>": [10, 11], "\n": [3]})
    crit = GracefulThinkingBudgetCriteria(
        tok,
        5,
        thinking_end_token="</think>",
        thinking_start_token="<think>",
        enable_thinking=True,
        prompt_preopens_thinking=True,
    )
    assert crit.disabled is True
    assert crit.state == ThinkingState.DONE
    assert crit.in_thinking is False
    assert crit(11) is None
    assert crit.pop_forced_token_id() is None


def test_diffusion_checkpoint_excluded_from_thinking_budget_and_loop_guard(tmp_path):
    from heylook_llm.capabilities import (
        _is_diffusion_checkpoint,
        infer_model_capabilities,
        template_supports_thinking_budget,
    )
    from heylook_llm.config import MLXModelConfig, ModelConfig

    diff_dir = tmp_path / "diff-think"
    diff_dir.mkdir()
    (diff_dir / "config.json").write_text(
        json.dumps({"model_type": "llada", "canvas_length": 1024}), encoding="utf-8"
    )
    (diff_dir / "chat_template.jinja").write_text(
        "{% if enable_thinking %}<think>{% endif %}{{ messages[-1].content }}</think>",
        encoding="utf-8",
    )
    _is_diffusion_checkpoint.cache_clear()

    assert template_supports_thinking_budget(str(diff_dir)) is False
    mc = ModelConfig(
        id="diff-think",
        provider="mlx",
        config=MLXModelConfig(model_path=str(diff_dir), enable_thinking=True),
    )
    caps = infer_model_capabilities(mc)
    assert "thinking_budget" not in caps
    assert "thinking_loop_guard" not in caps


def test_mlx_provider_sampling_receipt_resumes_thinking_and_dedupes_diffusion_drops():
    from heylook_llm.config import ChatMessage, ChatRequest
    from heylook_llm.providers.mlx_provider import MLXProvider

    p = MLXProvider.__new__(MLXProvider)
    p.model_id = "test-mlx"
    p.config = {"thinking_budget_tokens": 512, "enable_thinking": False}
    p.is_diffusion = False
    p._vendor_sampling = {}
    p._strategies = {}
    p._apc = None
    p._draft = None
    p._ensure_lifecycle()
    p._template_info = SimpleNamespace(
        supports_enable_thinking=True,
        has_thinking_markers=True,
        has_gemma_channel_structure=False,
        has_harmony_structure=False,
        has_recipient_channel_structure=False,
        has_message_frame_structure=False,
        chat_template="{% if enable_thinking %}<think>{% endif %}</think>",
    )

    # 1. Resuming thinking keeps thinking_budget_tokens even when enable_thinking=False
    req_resume = ChatRequest(
        model="test-mlx",
        messages=[
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="", thinking="partial thought"),
        ],
        enable_thinking=False,
        thinking_budget_tokens=256,
    )
    assert req_resume.resumes_thinking() is True
    _, report = p._apply_model_defaults_with_sampling(req_resume)
    assert report.values.get("thinking_budget_tokens") == 256
    assert not any(d["key"] == "thinking_budget_tokens" for d in report.dropped)

    # 2. Not resuming + enable_thinking=False drops thinking_budget_tokens with thinking_disabled
    req_off = ChatRequest(
        model="test-mlx",
        messages=[ChatMessage(role="user", content="Hi")],
        enable_thinking=False,
        thinking_budget_tokens=256,
    )
    _, report_off = p._apply_model_defaults_with_sampling(req_off)
    assert "thinking_budget_tokens" not in report_off.values
    assert any(
        d["key"] == "thinking_budget_tokens" and d["reason"] == "thinking_disabled"
        for d in report_off.dropped
    )


def test_layer_cd_phase_session_tracks_muse_and_inkling2_thinking_spans():
    from heylook_llm.providers.common.layer_cd import make_phase_session_from_template

    # Muse (RecipientChannelParser)
    muse_tok = _StubTokenizer(
        {
            "to=self": [1],
            "<|message|>": [2],
            "hmm": [3],
            "<|eom|>": [4],
            "<|start|>": [5],
            "assistant to=user": [6],
            "hi": [7],
        }
    )
    muse_info = SimpleNamespace(
        has_harmony_structure=False,
        has_gemma_channel_structure=False,
        has_recipient_channel_structure=True,
        has_message_frame_structure=False,
        has_thinking_markers=False,
        declared_specials=frozenset(),
        chat_template="",
    )
    sess = make_phase_session_from_template(muse_info, muse_tok, thinking_enabled=True)
    assert sess is not None
    assert sess.in_thinking is False
    sess.observe_tokens([1, 2])
    assert sess.in_thinking is True
    sess.observe_token(3)
    assert sess.in_thinking is True
    sess.observe_token(4)
    assert sess.in_thinking is False
    sess.observe_tokens([5, 6, 2, 7])
    assert sess.in_thinking is False

    # Inkling 2 (MessageFrameParser)
    ink_tok = _StubTokenizer(
        {
            "<|message_model|>": [1],
            "<|content_thinking|>": [2],
            "reasoning": [3],
            "<|end_message|>": [4],
            "<|content_text|>": [5],
            "answer": [6],
        }
    )
    ink_info = SimpleNamespace(
        has_harmony_structure=False,
        has_gemma_channel_structure=False,
        has_recipient_channel_structure=False,
        has_message_frame_structure=True,
        has_thinking_markers=False,
        declared_specials=frozenset(),
        chat_template="",
    )
    ink_sess = make_phase_session_from_template(ink_info, ink_tok, thinking_enabled=True)
    assert ink_sess is not None
    assert ink_sess.in_thinking is False
    ink_sess.observe_tokens([1, 2])
    assert ink_sess.in_thinking is True
    ink_sess.observe_token(3)
    assert ink_sess.in_thinking is True
    ink_sess.observe_token(4)
    assert ink_sess.in_thinking is False
    ink_sess.observe_tokens([1, 5, 6])
    assert ink_sess.in_thinking is False


def test_mlx_overlay_venv_isolation_and_pythonpath_shadow_warning(tmp_path, monkeypatch):
    from heylook_llm import mlx_overlay

    # Spoofed dist-info on sys.path outside .venv must NOT fool _installed_venv_version
    spoof_dir = tmp_path / "spoof_site"
    dist_info = spoof_dir / "mlx_vlm-99.9.9.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: mlx-vlm\nVersion: 99.9.9\n")

    monkeypatch.syspath_prepend(str(spoof_dir))
    ver = mlx_overlay._installed_venv_version("mlx-vlm")
    assert ver != "99.9.9"

    # Under HEYLOOK_OVERLAYS=0, a PYTHONPATH directory containing mlx/ or mlx_vlm/ emits a loud warning
    shadow = tmp_path / "shadow_pkg"
    (shadow / "mlx").mkdir(parents=True)
    (shadow / "mlx_vlm").mkdir(parents=True)

    env = {"HEYLOOK_OVERLAYS": "0", "PYTHONPATH": str(shadow)}
    dec_mlx = mlx_overlay.resolve_mlx_overlay(env, already_imported=False)
    assert dec_mlx.action == "disabled"
    assert dec_mlx.warning and "$PYTHONPATH" in dec_mlx.warning and str(shadow) in dec_mlx.warning

    dec_vlm = mlx_overlay.resolve_python_overlay("mlx-vlm", "mlx_vlm", env, already_imported=False)
    assert dec_vlm.action == "disabled"
    assert dec_vlm.warning and "$PYTHONPATH" in dec_vlm.warning and str(shadow) in dec_vlm.warning
