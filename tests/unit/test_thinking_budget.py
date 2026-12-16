"""Unit tests for GracefulThinkingBudgetCriteria and its MLX wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from heylook_llm.providers.common.thinking_budget import (
    GRACEFUL_MIN_BUDGET,
    GracefulThinkingBudgetCriteria,
)


class _WordTokenizer:
    """Minimal bidirectional token map for deterministic budget tests."""

    def __init__(self, pieces: list[str] | None = None):
        self._id_to_text: dict[int, str] = {
            1: "<think>",
            2: "</think>",
            3: "\n",
        }
        self._text_to_id: dict[str, int] = {v: k for k, v in self._id_to_text.items()}
        self._next_id = 10
        if pieces:
            for piece in pieces:
                self.intern(piece)

    def intern(self, piece: str) -> int:
        if piece not in self._text_to_id:
            tid = self._next_id
            self._next_id += 1
            self._text_to_id[piece] = tid
            self._id_to_text[tid] = piece
        return self._text_to_id[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:  # noqa: ARG002
        if text in self._text_to_id:
            return [self._text_to_id[text]]
        return [self.intern(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_text.get(int(i), "") for i in ids)


def _drive_undrafted(crit: GracefulThinkingBudgetCriteria, token_ids: list[int]) -> list[int]:
    """Simulate b1_runner's undrafted forced-token loop over ``token_ids``."""
    emitted: list[int] = []
    pending: int | None = None
    idx = 0
    while idx < len(token_ids) or pending is not None:
        if pending is not None:
            tok = pending
            pending = None
        else:
            tok = token_ids[idx]
            idx += 1
        emitted.append(tok)
        crit(tok)
        forced = crit.pop_forced_token_id()
        if forced is not None:
            pending = forced
    return emitted


@pytest.mark.unit
class TestGracefulThinkingBudgetCriteria:
    def test_does_not_close_before_soft_threshold(self):
        tok = _WordTokenizer()
        # budget=40 -> soft_threshold = int(40 * 0.85) = 34
        crit = GracefulThinkingBudgetCriteria(
            tok,
            40,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        assert crit.soft_threshold == 34

        # Feed 33 tokens containing multiple sentences and newlines; none may close early.
        stream = [tok.intern(p) for p in ["First", " sentence", ".", "\n"] * 8 + ["Next"]]
        assert len(stream) == 33
        for tid in stream:
            assert crit(tid) is None
            assert crit.pop_forced_token_id() is None
            assert crit.in_thinking is True
        assert crit.budget_exceeded is False

    def test_closes_gracefully_on_sentence_period_in_window(self):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            40,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        # 33 filler words, then " done" (34), "." (35 -> graceful close!), then answer tokens.
        prefix = [tok.intern(f" w{i}") for i in range(33)]
        tail = [tok.intern(" done"), tok.intern("."), tok.intern("Answer")]
        emitted = _drive_undrafted(crit, prefix + tail)

        nl_id = tok.encode("\n")[-1]
        close_id = tok.encode("</think>")[-1]
        assert crit.thinking_token_count <= crit.thinking_budget
        assert crit.in_thinking is False
        assert emitted[34] == tok.intern(".")
        assert emitted[35:37] == [nl_id, close_id]
        assert emitted[37] == tok.intern("Answer")

    def test_closes_gracefully_on_newline_without_duplicate_newline(self):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            40,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        # Token 34 is " ready", token 35 is "\n" -> skips leading \n in forced sequence.
        prefix = [tok.intern(f" w{i}") for i in range(33)]
        tail = [tok.intern(" ready"), tok.encode("\n")[-1], tok.intern("Answer")]
        emitted = _drive_undrafted(crit, prefix + tail)

        nl_id = tok.encode("\n")[-1]
        close_id = tok.encode("</think>")[-1]
        assert crit.thinking_token_count <= crit.thinking_budget
        assert emitted[34] == nl_id
        assert emitted[35] == close_id
        assert emitted[36] == tok.intern("Answer")

    def test_closes_on_strong_punctuation_and_quoted_period(self):
        for ending in ("?", "!", "\u3002", '."', ".)"):
            tok = _WordTokenizer()
            crit = GracefulThinkingBudgetCriteria(
                tok,
                40,
                thinking_end_token="</think>",
                thinking_start_token="<think>",
                enable_thinking=True,
                prompt_preopens_thinking=True,
            )
            prefix = [tok.intern(f" w{i}") for i in range(33)]
            stream = prefix + [tok.intern(" sure"), tok.intern(ending)]
            emitted = _drive_undrafted(crit, stream)
            assert crit.thinking_token_count <= crit.thinking_budget, f"failed to close on {ending!r}"
            assert emitted[-1] == tok.encode("</think>")[-1]

    @pytest.mark.parametrize(
        "prev_piece,dot_piece",
        [
            (" 3", "."),          # decimal 3.14
            (" 1", "."),          # numbered list 1.
            (" self", "."),       # Python receiver self.x
            (" cls", "."),        # class receiver cls.foo
            (" foo_bar", "."),    # snake_case identifier
            (" myVar", "."),      # camelCase identifier
            (" src/app", "."),    # path prefix
            (" e.g", "."),        # abbreviation e.g.
            (" Dr", "."),         # title abbreviation Dr.
            (" U", "."),          # single-letter initial U.S.
            (" `obj", "."),       # inside open inline backtick
            (" wait", "..."),     # ellipsis
            (" foo()", "."),      # method-call chain foo().bar
            (" (", "!"),          # unary negation (!flag)
            (" x ", "?"),         # ternary operator x ? y
        ],
    )
    def test_guards_against_false_boundaries_in_decimals_and_code(
        self, prev_piece: str, dot_piece: str
    ):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            40,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        prefix = [tok.intern(f" w{i}") for i in range(33)]
        for tid in prefix:
            assert crit(tid) is None
        assert crit(tok.intern(prev_piece)) is None
        assert crit(tok.intern(dot_piece)) is None
        assert crit.budget_exceeded is False

    def test_hard_ceiling_fallback_matches_upstream_budget_plus_one(self):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            40,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        # 42 plain words with zero punctuation or newlines -> hard fallback on token 41.
        stream = [tok.intern(f" word{i}") for i in range(42)]
        emitted = _drive_undrafted(crit, stream)

        nl_id = tok.encode("\n")[-1]
        close_id = tok.encode("</think>")[-1]
        # Upstream's `>` test: the token past the budget is emitted, then the close.
        assert crit.thinking_token_count == crit.thinking_budget + 1
        assert emitted[41:43] == [nl_id, close_id]

    def test_small_budget_disables_graceful_window(self):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            GRACEFUL_MIN_BUDGET - 1,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        assert crit.soft_threshold is None
        # Feed 31 tokens ending with periods/newlines; must stay open until token 32.
        for i in range(GRACEFUL_MIN_BUDGET - 1):
            piece = "." if i % 2 == 1 else " word"
            assert crit(tok.intern(piece)) is None
        assert crit.budget_exceeded is False
        assert crit(tok.intern(" overflow")) == tok.encode("\n")[-1]
        assert crit.budget_exceeded is True
        assert crit.thinking_token_count == crit.thinking_budget + 1

    def test_tokenizer_without_decode_degrades_to_hard_cap(self):
        ids = {"<think>": [1], "</think>": [2], "\n": [3]}
        minimal_tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: ids.get(s, [99]))
        crit = GracefulThinkingBudgetCriteria(
            minimal_tok,
            64,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        assert crit.soft_threshold is None
        for _ in range(64):
            assert crit(10) is None
        assert crit(10) == 3

    def test_reset_thinking_state_clears_graceful_state(self):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            40,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        prefix = [tok.intern(f" w{i}") for i in range(33)] + [
            tok.intern(" done"),
            tok.intern("."),
        ]
        _drive_undrafted(crit, prefix)
        assert crit.thinking_token_count <= crit.thinking_budget
        assert crit.in_thinking is False

        crit.reset_thinking_state()
        assert crit.in_thinking is True
        assert crit.thinking_token_count == 0
        assert crit.budget_exceeded is False
        assert crit.forced_token_id is None
        assert crit._forced_index == 0

    def test_mtp_apply_thinking_budget_single_compatibility(self, mock_mlx):  # noqa: ARG002
        from heylook_llm.providers.common.speculative_session import (
            _apply_thinking_budget_single,
        )

        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            40,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        nl_id = tok.encode("\n")[-1]
        close_id = tok.encode("</think>")[-1]

        # Advance 33 tokens inside thinking.
        for i in range(33):
            crit(tok.intern(f" w{i}"))

        # Speculative round proposes [" done", "\n", " extra1", " extra2"].
        # On "\n" (index 1, token 35 >= 34), graceful close triggers and skips \n,
        # forcing </think> on index 2 and clamping accepted to 2!
        round_toks = [
            tok.intern(" done"),
            nl_id,
            tok.intern(" extra1"),
            tok.intern(" extra2"),
        ]
        acc, constrained = _apply_thinking_budget_single(3, round_toks, crit)
        assert crit.thinking_token_count <= crit.thinking_budget
        assert crit.in_thinking is False
        assert acc == 2
        assert constrained == [tok.intern(" done"), nl_id, close_id]

    def test_mlx_provider_factory_returns_graceful_criteria(self, mock_mlx):  # noqa: ARG002
        from heylook_llm.config import ChatMessage, ChatRequest
        from heylook_llm.providers.common.template_info import ModelTemplateInfo
        from heylook_llm.providers.mlx_provider import (
            _end_thinking_criteria,
            _thinking_budget_criteria,
        )

        tok = _WordTokenizer()
        info = ModelTemplateInfo(has_thinking_markers=True)
        req = ChatRequest(messages=[ChatMessage(role="user", content="hi")])

        crit = _thinking_budget_criteria(
            req,
            {"thinking_budget_tokens": 256, "enable_thinking": True},
            info,
            tokenizer=tok,
        )
        assert isinstance(crit, GracefulThinkingBudgetCriteria)
        assert crit.thinking_budget == 256
        assert crit.soft_threshold == int(256 * 0.85)

        # Standby end_thinking_criteria is an immediate budget=0 GracefulThinkingBudgetCriteria.
        standby = _end_thinking_criteria(
            req,
            {"enable_thinking": True},
            info,
            tokenizer=tok,
        )
        assert isinstance(standby, GracefulThinkingBudgetCriteria)
        assert standby.thinking_budget == 0

    def test_end_reasoning_override_forces_immediate_close(self):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            256,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )
        for i in range(10):
            assert crit(tok.intern(f" w{i}")) is None
        # Mirror b1_runner / vlm_engine pop_end_reasoning() arming.
        crit.thinking_budget = 0
        crit.budget_exceeded = True
        assert crit(tok.intern(" mid")) == tok.encode("\n")[-1]
        assert crit.pop_forced_token_id() == tok.encode("\n")[-1]
        assert crit(tok.encode("\n")[-1]) == tok.encode("</think>")[-1]
        assert crit.pop_forced_token_id() == tok.encode("</think>")[-1]
        assert crit(tok.encode("</think>")[-1]) is None
        assert crit.in_thinking is False


@pytest.mark.unit
class TestThinkingLoopGuard:
    def test_strict_catches_ngram_loop_after_warmup_and_closes(self):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            thinking_budget=None,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
            loop_guard="strict",
        )
        assert crit.soft_threshold is None
        assert crit.loop_guard == "strict"

        # 260 varied warmup tokens: must not trip
        for i in range(260):
            assert crit(tok.intern(f" u{i}")) is None
        assert crit.loop_triggered is False

        # Repeat a 12-token phrase 3 times non-overlapping -> trips on 3rd occurrence
        phrase = [tok.intern(f" loop{j}") for j in range(12)]
        forced_seq = []
        for _ in range(4):
            for tid in phrase:
                f = crit(tid)
                if f is not None:
                    forced_seq.append(f)
                    break
            if forced_seq:
                break
        assert crit.loop_triggered is True
        assert crit.loop_trigger_token is not None and crit.loop_trigger_token >= 256
        assert forced_seq == [tok.encode("\n")[-1]]
        assert crit.pop_forced_token_id() == tok.encode("\n")[-1]
        assert crit(tok.encode("\n")[-1]) == tok.encode("</think>")[-1]
        assert crit.pop_forced_token_id() == tok.encode("</think>")[-1]
        assert crit(tok.encode("</think>")[-1]) is None
        assert crit.in_thinking is False

    def test_catches_short_periodic_cycle_but_ignores_markdown_rule(self):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            thinking_budget=None,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
            loop_guard="strict",
        )
        for i in range(256):
            assert crit(tok.intern(f" w{i}")) is None

        # Short 1-token markdown horizontal rule (20 dashes) must NOT trigger
        dash = tok.intern("-")
        for _ in range(20):
            assert crit(dash) is None
        assert crit.loop_triggered is False

        # 4-token periodic cycle repeated 5 times -> triggers
        cycle = [tok.intern(f" c{k}") for k in range(4)]
        hit = False
        for _ in range(5):
            for tid in cycle:
                if crit(tid) is not None:
                    hit = True
                    break
            if hit:
                break
        assert hit is True
        assert crit.loop_triggered is True

    def test_does_not_fire_before_warmup_and_resets_cleanly(self):
        tok = _WordTokenizer()
        crit = GracefulThinkingBudgetCriteria(
            tok,
            thinking_budget=None,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
            loop_guard="standard",
        )
        phrase = [tok.intern(f" p{j}") for j in range(16)]
        # 10 repeats = 160 tokens (< 512 warmup): must not fire yet
        for _ in range(10):
            for tid in phrase:
                assert crit(tid) is None
        assert crit.loop_triggered is False

        crit.reset_thinking_state()
        assert crit.loop_triggered is False
        assert crit.loop_trigger_token is None
        assert crit.thinking_token_count == 0

    def test_loop_guard_wire_cascade_capability_and_gguf_refusal(self, tmp_path):
        from heylook_llm.capabilities import infer_model_capabilities
        from heylook_llm.config import ChatMessage, ChatRequest, GGUFModelConfig, MLXModelConfig, ModelConfig
        from heylook_llm.conversation_generate_api import _CAP_GATED
        from heylook_llm.providers.base import DecodingReport, InvalidGenerationRequest
        from heylook_llm.providers.common.vlm_engine import finalize_decoding_report
        from heylook_llm.samplers import resolve_effective_sampling_trace
        from heylook_llm.schema.converters import to_chat_request
        from heylook_llm.schema.messages import Message, MessageCreateRequest
        from heylook_llm.schema.responses import DecodingInfo

        # Wire conversion + cap gate
        wire_req = MessageCreateRequest(
            model="qwen",
            messages=[Message(role="user", content="hi")],
            thinking_loop_guard="strict",
        )
        chat_req = to_chat_request(wire_req)
        assert chat_req.thinking_loop_guard == "strict"
        assert _CAP_GATED["thinking_loop_guard"] == "thinking_loop_guard"

        # Cascade drops inherited model default when thinking disabled or unsupported
        req_empty = ChatRequest(messages=[ChatMessage(role="user", content="hi")], enable_thinking=False)
        trace_off = resolve_effective_sampling_trace(
            req_empty,
            {"thinking_loop_guard": "standard"},
            thinking_capable=True,
            thinking_budget_capable=True,
        )
        assert "thinking_loop_guard" not in trace_off.values
        assert any(d["key"] == "thinking_loop_guard" and d["reason"] == "thinking_disabled" for d in trace_off.dropped)

        # Explicit request "off" overrides model default "standard"
        req_override = ChatRequest(
            messages=[ChatMessage(role="user", content="hi")],
            enable_thinking=True,
            thinking_loop_guard="off",
        )
        trace_ov = resolve_effective_sampling_trace(
            req_override,
            {"thinking_loop_guard": "standard"},
            thinking_capable=True,
            thinking_budget_capable=True,
        )
        assert trace_ov.values["thinking_loop_guard"] == "off"
        assert trace_ov.sources["thinking_loop_guard"] == "request"

        # Capabilities: emitted on MLX with thinking_budget, never on GGUF
        mdir = tmp_path / "qwen-mlx"
        mdir.mkdir()
        (mdir / "config.json").write_text('{"model_type": "qwen3"}')
        (mdir / "tokenizer_config.json").write_text(
            '{"chat_template": "{% if enable_thinking %}<think>{% endif %}</think>"}'
        )
        mlx_mc = ModelConfig(
            id="qwen-mlx",
            provider="mlx",
            config=MLXModelConfig(model_path=str(mdir)),
        )
        mlx_caps = infer_model_capabilities(mlx_mc, serves_vision=False)
        assert "thinking_budget" in mlx_caps
        assert "thinking_loop_guard" in mlx_caps

        gguf_mc = ModelConfig(
            id="qwen-gguf",
            provider="gguf",
            config=GGUFModelConfig(model_path=str(tmp_path / "m.gguf"), supports_thinking=True),
        )
        assert "thinking_loop_guard" not in infer_model_capabilities(gguf_mc, serves_vision=False)

        # GGUF provider refuses active values, allows off/None
        from heylook_llm.providers.llama_server_provider import LlamaServerProvider

        p = LlamaServerProvider("qwen-gguf", {"model_path": str(tmp_path / "m.gguf")}, verbose=False)
        with pytest.raises(InvalidGenerationRequest, match="thinking_loop_guard"):
            p._build_payload(ChatRequest(messages=[ChatMessage(role="user", content="hi")], thinking_loop_guard="standard"))
        payload = p._build_payload(ChatRequest(messages=[ChatMessage(role="user", content="hi")], thinking_loop_guard="off"))
        assert "thinking_loop_guard" not in payload

        # DecodingReport + finalize_decoding_report + DecodingInfo roundtrip
        crit = SimpleNamespace(loop_triggered=True, loop_trigger_token=1024, loop_guard="strict")
        final = finalize_decoding_report(DecodingReport(thinking_loop_guard="strict"), crit)
        assert final is not None
        wire = final.to_wire()
        assert wire == {"thinking_loop_guard": "strict", "thinking_loop_broken_at": 1024}
        parsed = DecodingInfo(**wire)
        assert parsed.thinking_loop_guard == "strict"
        assert parsed.thinking_loop_broken_at == 1024
