# tests/unit/test_samplers.py
"""Tests for pure-MLX sampler utilities.

Covers the presence penalty processor.
"""

import mlx.core as mx
import pytest

from heylook_llm.providers.common.samplers import make_presence_penalty_processor


class TestPresencePenaltyProcessor:
    """make_presence_penalty_processor correctness."""

    @pytest.mark.parametrize(
        "penalty, tokens, vocab, base",
        [
            (0.0, [1, 2, 3], 100, 1.0),
            (1.5, [], 100, 1.0),
            (1.0, [5, 10, 15], 20, 0.0),
            # presence penalty = fixed per token, regardless of count
            # (token 5 lowered by 2.0, not 10.0)
            (2.0, [5, 5, 5, 5, 5], 20, 0.0),
            (0.5, [3], 10, 0.0),
        ],
        ids=["zero-penalty-is-noop", "empty-tokens-is-noop", "applied-to-seen-tokens",
             "duplicates-penalized-once", "value-scales"],
    )
    def test_each_seen_id_is_lowered_by_exactly_the_penalty(self, penalty, tokens, vocab, base):
        """1-D logits: every distinct seen id drops by the penalty, every other
        id is untouched; zero penalty or no tokens is the identity."""
        proc = make_presence_penalty_processor(penalty)
        result = proc(mx.array(tokens, dtype=mx.int32), mx.full(vocab, base)).tolist()
        seen = set(tokens)
        for i, value in enumerate(result):
            assert value == pytest.approx(base - penalty if i in seen else base), i

    def test_mlx_lm_logits_shape_is_penalized_on_the_vocab_axis(self):
        """mlx-lm hands processors ``logits[:, -1, :]`` -- shape (1, vocab).
        The scatter used to run along axis 0 (size 1), so every token id past
        0 was an out-of-bounds GPU write: memory corruption, then a Metal
        fault mid-generation, then a poisoned process (gemma-4-26B, 2026-09-04).
        The 1-D tests above never saw it. Pin the real shape."""
        proc = make_presence_penalty_processor(1.0)
        tokens = mx.array([5, 10])
        logits = mx.zeros((1, 20))
        result = proc(tokens, logits)
        assert result.shape == (1, 20)
        row = result.tolist()[0]
        assert row[5] == pytest.approx(-1.0) and row[10] == pytest.approx(-1.0)
        assert row[0] == pytest.approx(0.0) and row[19] == pytest.approx(0.0)
        # and the dtype the model produces survives the penalty
        half = proc(tokens, mx.zeros((1, 20), dtype=mx.float16))
        assert half.dtype == mx.float16


def test_knobs_off_build_no_processors():
    """Every OFF knob builds nothing: any logits processor makes the engine
    read the previous tokens back before each forward (a GPU sync that costs
    decode rate), so an identity processor is pure cost. The floor's values
    are the ones every request without an opinion carries."""
    from heylook_llm.providers.common.samplers import build
    from heylook_llm.samplers import GLOBAL_SAMPLER_FLOOR

    _, processors = build(dict(GLOBAL_SAMPLER_FLOOR))
    assert processors == []
    _, processors = build({**GLOBAL_SAMPLER_FLOOR, "repetition_penalty": 1.1})
    assert len(processors) == 1


class TestTemperatureBeforeTruncation:
    """Temperature scales logits before top_p / min_p / top_k truncation."""

    def test_high_temperature_opens_top_p_nucleus_on_peaked_logits(self):
        """At T=1.0 token 0 holds >0.95 mass, so truncating before temperature
        would collapse T=2.0 to argmax. Scaling first keeps the tail alive."""
        from heylook_llm.providers.common.samplers import build

        logits = mx.array([[4.5, 0.5, 0.0, -0.5]], dtype=mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        s_t1, _ = build({"temperature": 1.0, "top_p": 0.95, "min_p": 0.0, "top_k": 0})
        p_t1, _ = s_t1._heylook_spec_probs(lp, already_logprobs=True)
        assert p_t1[0, 0].item() == pytest.approx(1.0)
        assert p_t1[0, 1].item() == pytest.approx(0.0)

        s_t2, _ = build({"temperature": 2.0, "top_p": 0.95, "min_p": 0.0, "top_k": 0, "seed": 7})
        p_t2, _ = s_t2._heylook_spec_probs(lp, already_logprobs=True)
        probs = p_t2[0].tolist()
        assert sum(probs) == pytest.approx(1.0, abs=1e-5)
        assert probs[0] < 0.80
        assert probs[1] > 0.05

        draws = [int(s_t2(lp).item()) for _ in range(80)]
        assert any(tok != 0 for tok in draws)

    def test_low_temperature_sharpens_before_top_p_truncation(self):
        """Low temperature shrinks the nucleus rather than keeping T=1.0 tail tokens."""
        from heylook_llm.providers.common.samplers import build

        logits = mx.array([[2.0, 1.5, 1.0, 0.0]], dtype=mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        s_low, _ = build({"temperature": 0.3, "top_p": 0.95, "min_p": 0.0, "top_k": 0})
        p_low, _ = s_low._heylook_spec_probs(lp, already_logprobs=True)
        probs = p_low[0].tolist()
        assert probs[0] > 0.75
        assert probs[1] > 0.10
        assert probs[3] == pytest.approx(0.0)

    def test_temperature_scales_before_min_p(self):
        """Raising temperature rescues tokens that fall below min_p at T=1.0."""
        from heylook_llm.providers.common.samplers import build

        logits = mx.array([[4.0, 0.0, -1.0]], dtype=mx.float32)

        s_t1, _ = build({"temperature": 1.0, "top_p": 1.0, "min_p": 0.05, "top_k": 0})
        p_t1, _ = s_t1._heylook_spec_probs(logits, already_logprobs=False)
        assert p_t1[0, 1].item() == pytest.approx(0.0)

        s_t2, _ = build({"temperature": 2.0, "top_p": 1.0, "min_p": 0.05, "top_k": 0})
        p_t2, _ = s_t2._heylook_spec_probs(logits, already_logprobs=False)
        assert p_t2[0, 1].item() > 0.05

    @pytest.mark.parametrize("top_p", [0.95, 1.0], ids=["with-top-p", "untruncated"])
    def test_raw_logits_and_logprobs_are_shift_invariant_for_coupled_drafting(self, top_p):
        """DSpark passes raw logits while target verification passes logprobs;
        both must yield identical probabilities and identical seeded draws, even
        when raw logits exceed float32 exp() overflow."""
        from heylook_llm.providers.common.samplers import build

        raw = mx.array([[122.0, 121.0, 120.0, 118.5]], dtype=mx.float32)
        lp = raw - mx.logsumexp(raw, axis=-1, keepdims=True)

        sampler, _ = build({"temperature": 1.5, "top_p": top_p, "min_p": 0.0, "top_k": 0})
        p_raw, _ = sampler._heylook_spec_probs(raw, already_logprobs=False)
        p_lp, _ = sampler._heylook_spec_probs(lp, already_logprobs=True)
        assert p_raw[0].tolist() == pytest.approx(p_lp[0].tolist(), abs=1e-5)

        mx.random.seed(42)
        draws_raw = [int(sampler(raw).item()) for _ in range(32)]
        mx.random.seed(42)
        draws_lp = [int(sampler(lp).item()) for _ in range(32)]
        assert draws_raw == draws_lp

    def test_greedy_and_open_sampling_edges(self):
        """Greedy keeps _heylook_greedy without _heylook_spec_probs; top_k >= vocab
        is a no-op; open sampling (top_p=1, min_p=0, top_k=0) keeps all tokens."""
        from heylook_llm.providers.common.samplers import build

        logits = mx.array([[1.0, 3.0, 2.0, 0.5]], dtype=mx.float32)
        greedy, _ = build({"temperature": 0.0, "top_p": 0.95, "min_p": 0.1, "top_k": 1})
        assert greedy._heylook_greedy is True
        assert not hasattr(greedy, "_heylook_spec_probs")
        assert int(greedy(logits).item()) == 1

        open_s, _ = build({"temperature": 1.0, "top_p": 1.0, "min_p": 0.0, "top_k": 50})
        p_open, _ = open_s._heylook_spec_probs(logits, already_logprobs=False)
        assert all(v > 0.0 for v in p_open[0].tolist())


class TestSparseTopKSamplerAndLeviathan:
    """Exact sparse top-K truncation and O(K^2) Leviathan verification parity."""

    @pytest.mark.parametrize(
        "temp,top_p,min_p,top_k",
        [
            (1.0, 0.95, 0.0, 8),
            (1.0, 0.95, 0.05, 8),
            (1.4, 0.9, 0.02, 6),
            (0.4, 1.0, 0.0, 5),
            (1.0, 0.5, 0.0, 4),
        ],
    )
    def test_sparse_top_k_matches_full_vocab_truncation_exactly(
        self, temp, top_p, min_p, top_k
    ):
        from heylook_llm.providers.common.samplers import build

        def _ref_top_p(lp: mx.array, p: float) -> mx.array:
            probs = mx.exp(lp)
            order = mx.argsort(-probs, axis=-1)
            sorted_probs = mx.take_along_axis(probs, order, axis=-1)
            cumsum = mx.cumsum(sorted_probs, axis=-1)
            drop_sorted = (cumsum - sorted_probs) > p
            drop = mx.put_along_axis(mx.zeros_like(drop_sorted), order, drop_sorted, axis=-1)
            return mx.where(drop, mx.full(lp.shape, -mx.inf, dtype=lp.dtype), lp)

        def _ref_min_p(lp: mx.array, min_p: float) -> mx.array:
            log_max = mx.max(lp, axis=-1, keepdims=True)
            thresh = log_max + mx.log(mx.array(min_p, dtype=lp.dtype))
            return mx.where(lp < thresh, mx.full(lp.shape, -mx.inf, dtype=lp.dtype), lp)

        def _ref_top_k(lp: mx.array, k: int) -> mx.array:
            order = mx.argsort(-lp, axis=-1)
            keep_k = mx.arange(lp.shape[-1])[None, :] < k
            keep = mx.put_along_axis(mx.zeros_like(keep_k), order, mx.broadcast_to(keep_k, lp.shape), axis=-1)
            return mx.where(keep, lp, mx.full(lp.shape, -mx.inf, dtype=lp.dtype))

        mx.random.seed(99)
        logits = mx.random.normal((3, 64), dtype=mx.float32) * 2.5
        logits = logits.at[:, :4].add(mx.array([6.0, 5.5, 5.0, 4.5], dtype=mx.float32))
        mx.eval(logits)

        # Reference dense pipeline: temp -> logsumexp -> top_p -> min_p -> top_k
        ref = logits * (1.0 / temp)
        if 0.0 < top_p < 1.0:
            ref = ref - mx.logsumexp(ref, axis=-1, keepdims=True)
            ref = _ref_top_p(ref, top_p)
        if min_p != 0.0:
            ref = _ref_min_p(ref, min_p)
        ref = _ref_top_k(ref, top_k)
        ref_probs = mx.softmax(ref, axis=-1)

        sampler, _ = build(
            {"temperature": temp, "top_p": top_p, "min_p": min_p, "top_k": top_k}
        )
        assert callable(getattr(sampler, "_heylook_sparse_spec_probs", None))

        p_dense, _ = sampler._heylook_spec_probs(logits, already_logprobs=False)
        s_idx, s_probs, _ = sampler._heylook_sparse_spec_probs(
            logits, already_logprobs=False
        )
        reconstructed = mx.put_along_axis(
            mx.zeros_like(ref_probs), s_idx, s_probs, axis=-1
        )
        mx.eval(ref_probs, p_dense, reconstructed)

        assert float(mx.max(mx.abs(ref_probs - p_dense)).item()) < 1e-6
        assert float(mx.max(mx.abs(ref_probs - reconstructed)).item()) < 1e-6

    def test_leviathan_verify_sparse_matches_dense_accept_and_residual(self):
        from heylook_llm.providers.common.samplers import (
            SparseDraftProbs,
            build,
            leviathan_verify_sparse,
            stack_captured_q,
        )

        sampler, _ = build({"temperature": 1.0, "top_p": 0.95, "min_p": 0.0, "top_k": 4})
        # 2 draft steps + 1 bonus position, vocab=16
        mx.random.seed(7)
        d0 = mx.array([[5.0, 4.0, 3.0, 2.0] + [-5.0] * 12], dtype=mx.float32)
        d1 = mx.array([[-5.0] * 4 + [6.0, 4.0, 2.0, 1.0] + [-5.0] * 8], dtype=mx.float32)
        q_rows = []
        for row in (d0, d1):
            qi, qp, _ = sampler._heylook_sparse_spec_probs(row, already_logprobs=False)
            q_rows.append(SparseDraftProbs(qi, qp, 16))
        q_stacked = stack_captured_q(q_rows)
        assert isinstance(q_stacked, SparseDraftProbs)
        assert q_stacked.shape == (2, 16)

        # Target matches d0 on pos 0, disagrees completely on pos 1 (tokens 8..11)
        target_logits = mx.array(
            [
                [5.0, 4.0, 3.0, 2.0] + [-5.0] * 12,
                [-5.0] * 8 + [7.0, 6.0, 5.0, 4.0] + [-5.0] * 4,
                [-5.0] * 12 + [9.0, 1.0, 0.0, -1.0],
            ],
            dtype=mx.float32,
        )
        p_idx, p_val, _ = sampler._heylook_sparse_spec_probs(
            target_logits, already_logprobs=False
        )
        proposals = mx.array([0, 4], dtype=mx.int32)
        acc_idx, bonus = leviathan_verify_sparse(proposals, p_idx, p_val, q_stacked)
        mx.eval(acc_idx, bonus)
        # Pos 0 has p==q -> always accepted; pos 1 has p(4)==0 -> always rejected,
        # bonus must come from target pos 1 support {8, 9, 10, 11}.
        assert int(acc_idx.item()) == 1
        assert int(bonus.item()) in {8, 9, 10, 11}

        # When both draft tokens are accepted (identical distributions), bonus comes from row 2 ({12..15})
        target_agree = mx.concatenate([d0, d1, target_logits[2:3]], axis=0)
        p_idx2, p_val2, _ = sampler._heylook_sparse_spec_probs(
            target_agree, already_logprobs=False
        )
        acc2, bonus2 = leviathan_verify_sparse(proposals, p_idx2, p_val2, q_stacked)
        mx.eval(acc2, bonus2)
        assert int(acc2.item()) == 2
        assert int(bonus2.item()) in {12, 13, 14, 15}

        # Residual on overlapping supports, where `q_at_p` decides the answer.
        # Above, p and q either agree (no residual) or share no token (residual
        # == p), so a residual that ignored q would still pass. Here the draft
        # proposes a (p(a) = 0: always rejected); p = {b: .5, c: .5} and
        # q = {a: .5, b: .5}, so max(p - q, 0) = {c: .5} and the bonus is c on
        # every draw. Subtracting nothing would give b about half the time.
        a, b, c, d = 0, 1, 2, 3
        q_one = SparseDraftProbs(
            mx.array([[a, b]], dtype=mx.int32), mx.array([[0.5, 0.5]], dtype=mx.float32), 4
        )
        p_idx3 = mx.array([[b, c], [d, c]], dtype=mx.int32)
        p_val3 = mx.array([[0.5, 0.5], [1.0, 0.0]], dtype=mx.float32)
        for draw in range(16):
            mx.random.seed(100 + draw)
            acc3, bonus3 = leviathan_verify_sparse(mx.array([a], dtype=mx.int32), p_idx3, p_val3, q_one)
            mx.eval(acc3, bonus3)
            assert int(acc3.item()) == 0
            assert int(bonus3.item()) == c, f"draw {draw}: residual sampled {int(bonus3.item())}, only c has mass"


@pytest.mark.unit
class TestResolveEffectiveSamplingTrace:
    def test_tracks_all_four_cascade_layers_and_matches_sampler_defaults(self):
        from types import SimpleNamespace
        from heylook_llm.samplers import (
            resolve_effective_sampling_trace,
            sampler_defaults_and_sources,
        )

        model_cfg = {"top_p": 0.88, "repetition_penalty": 1.05}
        vendor = {"temperature": 0.65, "top_p": 0.92}
        req = SimpleNamespace(temperature=0.42, seed=1234, enable_thinking=None)

        trace = resolve_effective_sampling_trace(
            req,
            model_cfg,
            vendor=vendor,
            thinking_capable=True,
        )
        assert trace.values["temperature"] == 0.42
        assert trace.sources["temperature"] == "request"
        assert trace.values["top_p"] == 0.88
        assert trace.sources["top_p"] == "model"
        assert trace.values["max_tokens"] == 16384
        assert trace.sources["max_tokens"] == "default"
        assert trace.values["seed"] == 1234
        assert trace.sources["seed"] == "request"
        assert trace.values["enable_thinking"] is True
        assert trace.sources["enable_thinking"] == "default"
        assert trace.dropped == ()

        defaults, sources = sampler_defaults_and_sources(
            model_cfg,
            thinking_capable=True,
            vendor=vendor,
        )
        assert defaults["temperature"] == 0.65
        assert sources["temperature"] == "vendor"
        assert defaults["top_p"] == 0.88
        assert sources["top_p"] == "model"
        assert sources["max_tokens"] == "default"

    def test_records_non_fatal_stored_drops_while_explicit_request_still_raises_400(self):
        from types import SimpleNamespace
        from heylook_llm.providers.base import InvalidGenerationRequest
        from heylook_llm.samplers import resolve_effective_sampling_trace

        thinking_spec = {
            "switch": {"variable": "enable_thinking", "default": True},
            "depth": {
                "variable": "reasoning_effort",
                "values": ["low", "high"],
                "off": [],
                "aliases": {},
                "unknown": "reject",
                "off_rejects_depth": True,
            },
        }
        # Stored thinking_budget_tokens dropped when thinking is explicitly off;
        # stored unsupported reasoning_effort dropped non-fatally.
        trace = resolve_effective_sampling_trace(
            SimpleNamespace(enable_thinking=False),
            {"thinking_budget_tokens": 512, "reasoning_effort": "bogus"},
            thinking_capable=True,
            thinking=thinking_spec,
        )
        assert "thinking_budget_tokens" not in trace.values
        assert "thinking_budget_tokens" not in trace.sources
        assert "reasoning_effort" not in trace.values
        assert "reasoning_effort" not in trace.sources
        dropped_by_key = {d["key"]: d for d in trace.dropped}
        assert dropped_by_key["thinking_budget_tokens"] == {
            "key": "thinking_budget_tokens",
            "source": "model",
            "reason": "thinking_disabled",
        }
        assert dropped_by_key["reasoning_effort"]["source"] == "model"

        # Explicit invalid reasoning_effort still raises InvalidGenerationRequest (HTTP 400).
        with pytest.raises(InvalidGenerationRequest):
            resolve_effective_sampling_trace(
                SimpleNamespace(enable_thinking=True, reasoning_effort="bogus"),
                {},
                thinking_capable=True,
                thinking=thinking_spec,
            )

    def test_gguf_build_payload_with_sampling_omits_unsent_mlx_only_zeroes(self):
        from heylook_llm.config import ChatRequest
        from heylook_llm.providers.llama_server_provider import LlamaServerProvider

        p = LlamaServerProvider("test-gguf", {"model_path": "/nonexistent.gguf"}, verbose=False)
        req = ChatRequest.model_validate({
            "model": "test-gguf",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.42,
            "max_tokens": 32,
            "layer_contrast": 0.0,
        })
        payload, report = p._build_payload_with_sampling(req)
        assert payload["temperature"] == 0.42
        assert report.values["temperature"] == 0.42
        assert report.sources["temperature"] == "request"
        assert "layer_contrast" not in report.values
        assert "layer_contrast" not in report.sources

    def test_pass1_short_enum_drop_reasons_and_provider_receipt_truthfulness(self):
        from types import SimpleNamespace
        from heylook_llm.config import ChatRequest
        from heylook_llm.providers.llama_server_provider import LlamaServerProvider
        from heylook_llm.providers.mlx_provider import MLXProvider
        from heylook_llm.samplers import resolve_effective_sampling_trace, sampler_defaults_and_sources

        thinking_spec = {
            "switch": {"variable": "enable_thinking", "default": True},
            "depth": {
                "variable": "reasoning_effort",
                "values": ["low", "high"],
                "off": [],
                "aliases": {},
                "unknown": "reject",
                "off_rejects_depth": True,
            },
        }
        # Stored valid depth dropped because thinking is disabled -> "thinking_disabled"
        trace_off = resolve_effective_sampling_trace(
            SimpleNamespace(enable_thinking=False),
            {"reasoning_effort": "high"},
            thinking_capable=True,
            thinking=thinking_spec,
        )
        assert trace_off.dropped == ({
            "key": "reasoning_effort",
            "source": "model",
            "reason": "thinking_disabled",
        },)
        # Stored unknown depth -> "unsupported_depth"
        trace_bad = resolve_effective_sampling_trace(
            SimpleNamespace(enable_thinking=True),
            {"reasoning_effort": "bogus"},
            thinking_capable=True,
            thinking=thinking_spec,
        )
        assert trace_bad.dropped == ({
            "key": "reasoning_effort",
            "source": "model",
            "reason": "unsupported_depth",
        },)
        # sampler_defaults_and_sources forwards thinking= so invalid stored depth is dropped
        defaults, sources = sampler_defaults_and_sources(
            {"reasoning_effort": "bogus"},
            thinking_capable=True,
            thinking=thinking_spec,
        )
        assert "reasoning_effort" not in defaults
        assert "reasoning_effort" not in sources

        # GGUF strips inactive thinking_budget_tokens from payload + receipt and drops empty reasoning_effort
        gguf = LlamaServerProvider(
            "test-gguf",
            {"model_path": "/nonexistent.gguf", "supports_thinking": True, "reasoning_effort": ""},
            verbose=False,
        )
        req_gguf = ChatRequest.model_validate({
            "model": "test-gguf",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": False,
            "thinking_budget_tokens": 256,
        })
        payload, report = gguf._build_payload_with_sampling(req_gguf)
        assert "reasoning_budget_tokens" not in payload
        assert "thinking_budget_tokens" not in report.values
        assert "reasoning_effort" not in report.values
        assert any(
            d["key"] == "thinking_budget_tokens" and d["reason"] == "thinking_disabled"
            for d in report.dropped
        )

        # MLX AR drops inactive thinking_budget_tokens from receipt while keeping merged_config intact
        mlx = MLXProvider("ar-1", {"model_path": "", "top_p": 0.9}, verbose=False)
        mlx._vendor_sampling = {}
        mlx._template_info = SimpleNamespace(chat_template=None, supports_enable_thinking=False)
        mlx.config["enable_thinking"] = True
        req_mlx = ChatRequest.model_validate({
            "model": "diff-1",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": False,
            "thinking_budget_tokens": 128,
        })
        merged_mlx, mlx_report = mlx._apply_model_defaults_with_sampling(req_mlx)
        assert merged_mlx["thinking_budget_tokens"] == 128
        assert "thinking_budget_tokens" not in mlx_report.values
        assert any(
            d["key"] == "thinking_budget_tokens" and d["reason"] == "thinking_disabled"
            for d in mlx_report.dropped
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "token_lists, penalty",
    [
        pytest.param([[1, 5, 10, 5, 20, 1]], 1.5, id="penalty_lowers_seen_token_logits"),
        pytest.param([list(range(n)) for n in (5, 10, 50, 100)], 1.0, id="varying_batch_sizes"),
    ],
)
def test_presence_penalty_seen_ids_drop_by_exactly_penalty(token_lists, penalty):
    """Subtract (not assign) on nonzero random-normal 1-D logits across varying lengths."""
    from heylook_llm.providers.common.samplers import make_presence_penalty_processor

    processor = make_presence_penalty_processor(penalty)
    for toks in token_lists:
        logits = mx.random.normal((32000,))
        result = processor(mx.array(toks, dtype=mx.int32), mx.array(logits))
        mx.synchronize()
        assert result.shape == logits.shape
        seen = mx.array(sorted(set(toks)), dtype=mx.int32)
        assert mx.max(mx.abs(result[seen] - logits[seen] + penalty)).item() < 1e-5
        unseen = max(toks) + 1
        assert abs((result[unseen] - logits[unseen]).item()) < 1e-6


@pytest.mark.unit
def test_presence_penalty_respects_repetition_context_size():
    """MLX single-request presence_penalty honors repetition_context_size and defaults to 64."""
    from heylook_llm.providers.common.samplers import (
        DEFAULT_REPETITION_CONTEXT_SIZE,
        build,
        make_presence_penalty_processor,
    )
    from heylook_llm.samplers import GLOBAL_SAMPLER_FLOOR

    assert DEFAULT_REPETITION_CONTEXT_SIZE == 64

    proc = make_presence_penalty_processor(1.0, context_size=2)
    out = proc(mx.array([1, 2, 3, 4], dtype=mx.int32), mx.zeros((1, 10))).tolist()[0]
    assert out[1] == pytest.approx(0.0) and out[2] == pytest.approx(0.0)
    assert out[3] == pytest.approx(-1.0) and out[4] == pytest.approx(-1.0)

    _, procs = build({**GLOBAL_SAMPLER_FLOOR, "presence_penalty": 1.0, "repetition_context_size": 3})
    assert len(procs) == 1
    out_build = procs[0](mx.array([1, 2, 3, 4, 5], dtype=mx.int32), mx.zeros((1, 10))).tolist()[0]
    assert out_build[1] == pytest.approx(0.0) and out_build[2] == pytest.approx(0.0)
    assert out_build[3] == pytest.approx(-1.0) and out_build[4] == pytest.approx(-1.0) and out_build[5] == pytest.approx(-1.0)

    _, default_procs = build({**GLOBAL_SAMPLER_FLOOR, "presence_penalty": 1.0})
    assert len(default_procs) == 1
    toks_70 = mx.arange(70, dtype=mx.int32)
    out_default = default_procs[0](toks_70, mx.zeros((1, 80))).tolist()[0]
    # Tokens 0..5 fell outside the 64-token default window; 6..69 are penalized.
    assert out_default[0] == pytest.approx(0.0) and out_default[5] == pytest.approx(0.0)
    assert out_default[6] == pytest.approx(-1.0) and out_default[69] == pytest.approx(-1.0)
