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

        # 130 varied warmup tokens (> 128 strict warmup): must not trip
        for i in range(130):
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
        assert crit.loop_trigger_token is not None and crit.loop_trigger_token >= 128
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
        for i in range(128):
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
        # 10 repeats = 160 tokens (< 192 standard warmup): must not fire yet
        for _ in range(10):
            for tid in phrase:
                assert crit(tid) is None
        assert crit.loop_triggered is False

        crit.reset_thinking_state()
        assert crit.loop_triggered is False
        assert crit.loop_trigger_token is None
        assert crit.thinking_token_count == 0

    def test_standard_fires_within_384_budget_and_catches_250_token_cycle(self):
        tok = _WordTokenizer()
        # 1. Under a 384-token budget (used by reasoned-concise & creative-storyteller-capped),
        #    standard (warmup 192) must fire before the budget closes.
        crit_capped = GracefulThinkingBudgetCriteria(
            tok,
            thinking_budget=384,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
            loop_guard="standard",
        )
        for i in range(192):
            assert crit_capped(tok.intern(f" init{i}")) is None
        phrase = [tok.intern(f" rep{j}") for j in range(16)]
        hit_capped = False
        for _ in range(5):
            for tid in phrase:
                if crit_capped(tid) is not None:
                    hit_capped = True
                    break
            if hit_capped:
                break
        assert hit_capped is True
        assert crit_capped.loop_triggered is True
        assert crit_capped.loop_trigger_token is not None and crit_capped.loop_trigger_token < 384

        # 2. A 250-token verbatim cycle (> 170 tokens) must trip standard (window 1536).
        crit_long = GracefulThinkingBudgetCriteria(
            tok,
            thinking_budget=None,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
            loop_guard="standard",
        )
        long_cycle = [tok.intern(f" seg{j}") for j in range(250)]
        hit_long = False
        for _ in range(5):
            for tid in long_cycle:
                if crit_long(tid) is not None:
                    hit_long = True
                    break
            if hit_long:
                break
        assert hit_long is True
        assert crit_long.loop_triggered is True

    @pytest.mark.parametrize("case", ["code_drafts", "verbatim_loop", "counter_loop"])
    def test_repeat_counts_as_loop_only_when_text_between_sightings_repeats(
        self, case, monkeypatch
    ):
        """A 20-token header seen 4 times trips `standard` only when what lies between
        sightings repeats too: code drafts restating one signature over different
        bodies stay quiet (data/perf/loop_guard_false_trip_20261221.json), while a
        verbatim loop and a "Step N" counting loop still trip within 4 cycles."""
        from heylook_llm.providers.common import thinking_budget as tb

        tok = _WordTokenizer()
        warmup = [tok.intern(f" w{i}") for i in range(200)]
        header = [tok.intern(f" sig{j}") for j in range(20)]
        if case == "code_drafts":
            cycles = [header + [tok.intern(f" body{d}_{j}") for j in range(40)] for d in range(4)]
        elif case == "verbatim_loop":
            cycles = [header] * 6
        else:
            cycles = [[tok.intern(" Step"), tok.intern(f" {n}")] + header for n in range(1, 7)]
        tokens = warmup + [t for cycle in cycles for t in cycle]
        within_four_cycles = len(warmup) + sum(len(c) for c in cycles[:4])

        def first_trip() -> int | None:
            det = tb._RollingLoopDetector(tb.LOOP_GUARD_PROFILES["standard"])
            return next((i for i, t in enumerate(tokens) if det.observe(t)), None)

        trip = first_trip()
        if case == "code_drafts":
            assert trip is None
            # Control: with the span check disabled the same passage trips on the
            # fourth header, so the check above is what keeps it quiet.
            monkeypatch.setattr(tb, "_LOOP_SPAN_AGREEMENT", 0.0)
            assert first_trip() is not None
        else:
            assert trip is not None and trip < within_four_cycles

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


class _MuseTokenizer:
    """Deterministic tokenizer mirroring Muse Glimmer 1.5's 6-token channel hop."""

    CLOSE_STR = "<|eom|><|start|>assistant to=user<|message|>"

    def __init__(self):
        self._id_to_text: dict[int, str] = {
            1: "<|eom|>",
            2: "<|start|>",
            3: "assistant",
            4: " to",
            5: "=self",
            6: "=user",
            7: "<|message|>",
            8: "\n",
        }
        self._text_to_id: dict[str, int] = {v: k for k, v in self._id_to_text.items()}
        self._next_id = 100

    def intern(self, piece: str) -> int:
        if piece not in self._text_to_id:
            tid = self._next_id
            self._next_id += 1
            self._text_to_id[piece] = tid
            self._id_to_text[tid] = piece
        return self._text_to_id[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:  # noqa: ARG002
        if text == self.CLOSE_STR:
            return [1, 2, 3, 4, 6, 7]
        if text in self._text_to_id:
            return [self._text_to_id[text]]
        return [self.intern(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_text.get(int(i), "") for i in ids)


_MUSE_TEMPLATE = (
    "{% for m in messages %}<|start|>{{ m.role }}"
    "{% if m.thinking %} to=self<|message|>{{ m.thinking }}<|eom|><|start|>assistant{% endif %}"
    " to=user<|message|>{{ m.content }}<|eot|>{% endfor %}"
    "{% if add_generation_prompt %}<|start|>assistant{% endif %}"
    "{%- set reasoning_effort = reasoning_effort | default('medium') -%}"
)


@pytest.mark.unit
class TestMuseChannelHopThinkingBudget:
    def test_hard_budget_drains_full_6_token_channel_hop_without_early_exit(self):
        from heylook_llm.config import ChatMessage, ChatRequest
        from heylook_llm.providers.common.template_info import template_info_from_body
        from heylook_llm.providers.common.vlm_inputs import _thinking_budget_criteria

        tok = _MuseTokenizer()
        info = template_info_from_body(_MUSE_TEMPLATE)
        req = ChatRequest(
            model="muse15",
            messages=[ChatMessage(role="user", content="Hi")],
            thinking_budget_tokens=4,
        )
        crit = _thinking_budget_criteria(req, {"thinking_budget_tokens": 4}, info, tok)
        assert crit is not None
        assert not crit.disabled
        assert crit._forced_sequence == [1, 2, 3, 4, 6, 7]

        # Model opens to=self<|message|>, thinks 6 tokens, then emits reply token
        words = [tok.intern(f" w{i}") for i in range(6)]
        reply_tok = tok.intern("Answer")
        stream = [4, 5, 7, *words, reply_tok]
        emitted = _drive_undrafted(crit, stream)

        # Must emit full 6-token hop [1, 2, 3, 4, 6, 7] after budget+1=5 thinking tokens
        hop = [1, 2, 3, 4, 6, 7]
        text = tok.decode(emitted)
        assert _MuseTokenizer.CLOSE_STR in text
        # Verify the exact 6-token hop appears contiguously right after w4
        w4_idx = emitted.index(words[4])
        assert emitted[w4_idx + 1 : w4_idx + 7] == hop
        assert crit.in_thinking is False

    def test_natural_eom_before_budget_does_not_force_tokens(self):
        from heylook_llm.config import ChatMessage, ChatRequest
        from heylook_llm.providers.common.template_info import template_info_from_body
        from heylook_llm.providers.common.vlm_inputs import _thinking_budget_criteria

        tok = _MuseTokenizer()
        info = template_info_from_body(_MUSE_TEMPLATE)
        req = ChatRequest(
            model="muse15",
            messages=[ChatMessage(role="user", content="Hi")],
            thinking_budget_tokens=20,
        )
        crit = _thinking_budget_criteria(req, {"thinking_budget_tokens": 20}, info, tok)
        assert crit is not None

        w0, w1 = tok.intern(" short"), tok.intern(" thought")
        ans = tok.intern("Hello")
        stream = [4, 5, 7, w0, w1, 1, 2, 3, 4, 6, 7, ans]
        emitted = _drive_undrafted(crit, stream)
        assert emitted == stream
        assert crit.thinking_token_count == 2
        assert crit.in_thinking is False

    def test_loop_guard_strict_forces_full_muse_channel_hop(self):
        from heylook_llm.config import ChatMessage, ChatRequest
        from heylook_llm.providers.common.template_info import template_info_from_body
        from heylook_llm.providers.common.vlm_inputs import _thinking_budget_criteria

        tok = _MuseTokenizer()
        info = template_info_from_body(_MUSE_TEMPLATE)
        req = ChatRequest(
            model="muse15",
            messages=[ChatMessage(role="user", content="Hi")],
            thinking_loop_guard="strict",
        )
        crit = _thinking_budget_criteria(req, {"thinking_loop_guard": "strict"}, info, tok)
        assert crit is not None

        warmup = [tok.intern(f" u{i}") for i in range(260)]
        phrase = [tok.intern(f" loop{i}") for i in range(12)]
        stream = [4, 5, 7] + warmup + phrase * 5 + [tok.intern("Done")]
        emitted = _drive_undrafted(crit, stream)
        assert crit.loop_triggered is True
        assert crit.loop_trigger_token is not None
        assert _MuseTokenizer.CLOSE_STR in tok.decode(emitted)

    def test_standby_end_thinking_and_thinking_prefix_and_phase_clone(self):
        from heylook_llm.config import ChatMessage, ChatRequest
        from heylook_llm.providers.common.template_info import template_info_from_body
        from heylook_llm.providers.common.thinking_phase import make_phase_session
        from heylook_llm.providers.common.vlm_inputs import _end_thinking_criteria, _thinking_budget_criteria

        tok = _MuseTokenizer()
        info = template_info_from_body(_MUSE_TEMPLATE)

        # thinking_prefix starts directly inside IN_THINK
        req_pfx = ChatRequest(
            model="muse15",
            messages=[ChatMessage(role="user", content="Hi")],
            thinking_prefix="Stay concise. ",
            thinking_budget_tokens=3,
        )
        crit = _thinking_budget_criteria(req_pfx, {"thinking_budget_tokens": 3}, info, tok)
        assert crit is not None
        assert crit.in_thinking is True

        # make_phase_session returns an independent parser-driven clone
        cloned = make_phase_session(crit)
        assert cloned.in_thinking is True
        cloned.observe_token(1)  # <|eom|>
        assert cloned.in_thinking is False
        assert crit.in_thinking is True

        # Standby criteria tracks to=self<|message|> entry and force_close drains full 6-token hop
        req_plain = ChatRequest(model="muse15", messages=[ChatMessage(role="user", content="Hi")])
        standby = _end_thinking_criteria(req_plain, {}, info, tok)
        assert standby is not None
        assert standby.in_thinking is False
        for tid in (4, 5, 7, tok.intern(" ponder")):
            standby.observe_standby_token(tid)
        assert standby.in_thinking is True
        first_forced = standby.force_close()
        assert first_forced == 1
        rest = _drive_undrafted(standby, [first_forced, tok.intern("Reply")])
        assert rest[:6] == [1, 2, 3, 4, 6, 7]

    def test_capabilities_unlock_mlx_muse_only_and_keep_gguf_and_harmony_gated(self, tmp_path):
        import json

        from heylook_llm.capabilities import infer_model_capabilities
        from heylook_llm.config import GGUFModelConfig, MLXModelConfig, ModelConfig
        from heylook_llm.providers.base import InvalidGenerationRequest
        from heylook_llm.providers.common.template_info import (
            template_info_from_body,
            validate_thinking_budget_support,
        )

        mdir = tmp_path / "muse15"
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
        (mdir / "chat_template.jinja").write_text(_MUSE_TEMPLATE)
        # MLX Muse with enable_thinking / thinking template advertises budget + loop guard
        mc_mlx = ModelConfig(
            id="muse15-mlx",
            provider="mlx",
            config=MLXModelConfig(model_path=str(mdir), enable_thinking=True),
        )
        caps_mlx = infer_model_capabilities(mc_mlx, serves_vision=False)
        assert "thinking_budget" in caps_mlx
        assert "thinking_loop_guard" in caps_mlx

        # GGUF Muse remains gated (llama-server cannot force multi-token channel hops)
        gguf_path = tmp_path / "muse15.gguf"
        gguf_path.write_bytes(b"")
        (tmp_path / "chat_template.heylook.jinja").write_text(_MUSE_TEMPLATE)
        mc_gguf = ModelConfig(
            id="muse15-gguf",
            provider="gguf",
            config=GGUFModelConfig(model_path=str(gguf_path), supports_thinking=True),
        )
        caps_gguf = infer_model_capabilities(mc_gguf, serves_vision=False)
        assert "thinking_budget" not in caps_gguf
        assert "thinking_loop_guard" not in caps_gguf

        muse_info = template_info_from_body(_MUSE_TEMPLATE)
        # Default (GGUF) still refuses Muse channel-hop
        with pytest.raises(InvalidGenerationRequest):
            validate_thinking_budget_support(muse_info, budget=64)
        # MLX (allow_channel_hop=True) accepts Muse
        assert validate_thinking_budget_support(muse_info, budget=64, allow_channel_hop=True) is None

        # Harmony still refused even with allow_channel_hop=True
        harmony_info = template_info_from_body("<|channel|>analysis<|message|>...<|end|>")
        with pytest.raises(InvalidGenerationRequest):
            validate_thinking_budget_support(harmony_info, budget=64, allow_channel_hop=True)
