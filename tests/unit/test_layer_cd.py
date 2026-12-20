"""Tests for Layer Contrastive Decoding (`layer_contrast`, DoLa) capability, guards, and runtime."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from heylook_llm.capabilities import infer_model_capabilities
from heylook_llm.config import ChatMessage, ChatRequest, GGUFModelConfig, MLXModelConfig, ModelConfig
from heylook_llm.conversation_generate_api import _build_chat_request
from heylook_llm.providers.base import InvalidGenerationRequest
from heylook_llm.providers.common.layer_cd import (
    _LayerContrastProxy,
    _resolve_default_ref_layer,
    checkpoint_supports_layer_contrast,
    default_ref_layer_index,
    model_supports_layer_contrast,
    wrap_language_model,
)
from heylook_llm.schema.converters import to_chat_request
from heylook_llm.schema.messages import MessageCreateRequest


def _write_config(tmp_path, payload: dict) -> str:
    (tmp_path / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return str(tmp_path)


def _qwen4_config(num_layers: int = 40) -> dict:
    return {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": num_layers,
        },
    }


def _gemma4_config(num_layers: int = 30) -> dict:
    return {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": num_layers,
        },
    }


def _inkling_loop_config(num_passes: int = 3) -> dict:
    return {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "num_hidden_layers": 24,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": num_passes,
            },
        },
    }


class _FakeInnerModel:
    def __init__(self, *, num_layers: int = 40, has_norm: bool = True, tied: bool = False):
        self.layers = [object()] * num_layers
        if has_norm:
            self.norm = lambda h: h
        if tied:
            self.embed_tokens = SimpleNamespace(as_linear=lambda h: h)

    def __call__(self, inputs, cache=None, capture_layer_ids=None, hidden_sink=None, **kwargs):
        return inputs


class _FakeLM:
    def __init__(
        self,
        *,
        num_layers: int = 40,
        has_norm: bool = True,
        tied: bool = False,
        has_lm_head: bool = True,
        supports_capture: bool = True,
    ):
        self.config = SimpleNamespace(num_hidden_layers=num_layers, vocab_size=8)
        if supports_capture:
            self.model = _FakeInnerModel(num_layers=num_layers, has_norm=has_norm, tied=tied)
        else:
            inner = SimpleNamespace(layers=[object()] * num_layers)
            inner.__call__ = lambda inputs: inputs  # no capture_layer_ids
            self.model = inner
        if has_lm_head:
            self.lm_head = lambda h: h

    def __call__(self, inputs=None, **kwargs):
        return inputs


@pytest.mark.unit
class TestLayerContrastDetection:
    def test_default_ref_layer_index(self):
        assert default_ref_layer_index(40) == 29
        assert default_ref_layer_index(30) == 21
        assert default_ref_layer_index(60) == 44
        assert default_ref_layer_index(32) == 23
        assert default_ref_layer_index(24) == 17
        assert default_ref_layer_index(4) == 2

    def test_resolve_default_ref_layer_snaps_hybrid_to_non_linear_attention(self):
        qwen4_hybrid = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(is_linear=(i % 4 != 3)) for i in range(40)]
            )
        )
        assert _resolve_default_ref_layer(qwen4_hybrid, 40) == 27

        qwen35_hybrid = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(is_linear=(i % 4 != 3)) for i in range(24)]
            )
        )
        assert _resolve_default_ref_layer(qwen35_hybrid, 24) == 15

        gemma4_plain = SimpleNamespace(
            model=SimpleNamespace(layers=[object() for _ in range(30)])
        )
        assert _resolve_default_ref_layer(gemma4_plain, 30) == 21

    def test_checkpoint_supports_known_native_families(self, tmp_path):
        for name, cfg in (
            ("qwen4", _qwen4_config(40)),
            ("gemma4", _gemma4_config(30)),
            ("qwen3_5", {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 24}}),
            ("muse_glimmer", {"model_type": "muse_glimmer", "text_config": {"model_type": "muse_glimmer_text", "num_hidden_layers": 40}}),
        ):
            d = tmp_path / name
            d.mkdir()
            assert checkpoint_supports_layer_contrast(_write_config(d, cfg)) is True, name

    def test_checkpoint_rejects_unsupported_tiny_unknown_or_missing(self, tmp_path):
        d1 = tmp_path / "inkling"
        d1.mkdir()
        assert checkpoint_supports_layer_contrast(_write_config(d1, _inkling_loop_config(3))) is False

        d2 = tmp_path / "tiny"
        d2.mkdir()
        assert checkpoint_supports_layer_contrast(_write_config(d2, {"model_type": "gemma4", "num_hidden_layers": 2})) is False

        d3 = tmp_path / "unknown"
        d3.mkdir()
        assert checkpoint_supports_layer_contrast(_write_config(d3, {"model_type": "mystery_arch", "num_hidden_layers": 32})) is False

        d4 = tmp_path / "mistral5"
        d4.mkdir()
        assert checkpoint_supports_layer_contrast(_write_config(d4, {"model_type": "mistral5", "num_hidden_layers": 32})) is False

        assert checkpoint_supports_layer_contrast(str(tmp_path / "missing")) is False
        assert checkpoint_supports_layer_contrast(None) is False

    def test_model_surface_guard(self):
        # Standard norm + lm_head
        assert model_supports_layer_contrast(SimpleNamespace(language_model=_FakeLM())) is True
        # Qwen4 style: no norm on inner model (hyper_connection_mixer normalizes), has lm_head
        assert model_supports_layer_contrast(SimpleNamespace(language_model=_FakeLM(has_norm=False, has_lm_head=True))) is True
        # Gemma4 style: norm + tied embed_tokens.as_linear, no lm_head
        assert model_supports_layer_contrast(SimpleNamespace(language_model=_FakeLM(has_norm=True, tied=True, has_lm_head=False))) is True

        # Rejects: too few layers, missing capture_layer_ids, missing projector, None
        assert model_supports_layer_contrast(SimpleNamespace(language_model=_FakeLM(num_layers=2))) is False
        assert model_supports_layer_contrast(SimpleNamespace(language_model=_FakeLM(supports_capture=False))) is False
        assert model_supports_layer_contrast(SimpleNamespace(language_model=_FakeLM(has_lm_head=False, tied=False))) is False
        assert model_supports_layer_contrast(None) is False


@pytest.mark.unit
class TestLayerContrastCapabilitiesAndGuards:
    def test_capabilities_advertises_layer_contrast_on_mlx_only(self, tmp_path):
        d_qwen = tmp_path / "qwen4"
        d_qwen.mkdir()
        _write_config(d_qwen, _qwen4_config(40))
        mc_qwen = ModelConfig(
            id="qwen4", provider="mlx", config=MLXModelConfig(model_path=str(d_qwen))
        )
        caps_qwen = infer_model_capabilities(mc_qwen, serves_vision=False)
        assert "layer_contrast" in caps_qwen

        gguf_mc = ModelConfig(
            id="qwen4-gguf", provider="gguf", config=GGUFModelConfig(model_path=str(tmp_path / "m.gguf"))
        )
        assert "layer_contrast" not in infer_model_capabilities(gguf_mc)

    def test_retired_loop_contrast_is_rejected_with_422(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="loop_contrast"):
            MessageCreateRequest(
                model="qwen4",
                max_tokens=32,
                messages=[{"role": "user", "content": "hi"}],
                loop_contrast=0.5,
            )

    def test_thinking_phase_clone_and_reply_mask_for_draft(self):
        from heylook_llm.providers.common.thinking_phase import ThinkingPhaseSession

        sess = ThinkingPhaseSession(
            enabled=True,
            starts_inside_thinking=True,
            think_open_id=10,
            think_close_id=11,
        )
        # Draft crosses think_close_id (11) at index 1:
        # row 0 (before draft[0]=5): in_thinking=True -> False
        # row 1 (after draft[0]=5): in_thinking=True -> False
        # row 2 (after draft[1]=11): in_thinking=False -> True
        # row 3 (after draft[2]=7): in_thinking=False -> True
        mask = sess.reply_mask_for_draft([5, 11, 7])
        assert mask == [False, False, True, True]
        # Original session must remain untouched
        assert sess.in_thinking is True

        cloned = sess.clone()
        cloned.observe_token(11)
        assert cloned.in_thinking is False
        assert sess.in_thinking is True

    def test_project_captured_hidden_prefers_logits_from_hidden_for_muse_output_multiplier(self):
        from heylook_llm.providers.common.layer_cd import _project_captured_hidden

        class FakeArray:
            ndim = 3

            def __init__(self, val):
                self.val = val

            def __getitem__(self, _idx):
                return self

        calls = []

        class MuseLikeLM:
            output_multiplier = 0.196116
            final_logit_softcapping = 30.0
            model = SimpleNamespace(norm=lambda h: FakeArray(h.val * 2.0))

            def lm_head(self, _h):
                raise AssertionError("should prefer logits_from_hidden over raw lm_head")

            def logits_from_hidden(self, h):
                calls.append(h.val)
                return FakeArray(h.val * self.output_multiplier)

        out = _project_captured_hidden(None, MuseLikeLM(), FakeArray(5.0))
        assert calls == [10.0]
        assert abs(out.val - (10.0 * 0.196116)) < 1e-6

    def test_drafting_blocker_disables_drafting_when_layer_contrast_active(self):
        from heylook_llm.providers.common.vlm_engine import (
            build_decoding_report,
            drafting_blocker_info,
        )
        from heylook_llm.providers.common.layer_cd import resolve_ref_layer

        assert drafting_blocker_info([], draft_kind="mtp", layer_contrast=None) is None
        assert drafting_blocker_info([], draft_kind="mtp", layer_contrast=0.0) is None
        info = drafting_blocker_info([], draft_kind="mtp", layer_contrast=0.75)
        assert info is not None and info[0] == "layer_contrast" and "layer_contrast" in info[1]
        assert drafting_blocker_info([object()], draft_kind="mtp")[0] == "logits_processor"
        assert drafting_blocker_info([], draft_kind="mtp", prompt_tokens=200, draft_max_context=100)[0] == "max_context"
        assert drafting_blocker_info([], draft_kind="mtp") is None

        fake_model = SimpleNamespace(language_model=_FakeLM(num_layers=40))
        assert resolve_ref_layer(fake_model) == 29
        assert resolve_ref_layer(fake_model, ref_layer=20) == 20

        # Empty report returns None
        assert build_decoding_report(model=fake_model) is None

        # Active DoLa
        rep = build_decoding_report(
            model=fake_model,
            layer_contrast=1.0,
            draft_blocked="layer_contrast",
        )
        assert rep is not None
        assert rep.to_wire() == {
            "layer_contrast": 1.0,
            "layer_contrast_ref_layer": 29,
            "draft_blocked": "layer_contrast",
        }

    def test_wrap_language_model_is_noop_when_off(self):
        lm = _FakeLM()
        assert wrap_language_model(lm, strength=None) is lm
        assert wrap_language_model(lm, strength=0.0) is lm
        proxy = wrap_language_model(lm, strength=0.8)
        assert isinstance(proxy, _LayerContrastProxy)
        assert proxy.config is lm.config

    def test_messages_wire_and_converter_carry_layer_contrast(self):
        msg_req = MessageCreateRequest(
            model="qwen4",
            max_tokens=32,
            messages=[{"role": "user", "content": "hi"}],
            layer_contrast=0.75,
        )
        chat_req = to_chat_request(msg_req)
        assert chat_req.layer_contrast == 0.75

        with pytest.raises(Exception):
            MessageCreateRequest(
                model="qwen4",
                max_tokens=32,
                messages=[{"role": "user", "content": "hi"}],
                layer_contrast=2.5,
            )

    def test_conversation_generate_cap_gates_layer_contrast(self):
        conv = {"system_prompt": None, "params": {"layer_contrast": 0.75}}
        rows = [{"role": "user", "content_blocks": [{"type": "text", "text": "hi"}]}]
        req_with = _build_chat_request(
            conv, rows, caps=["chat", "layer_contrast"], model_id="qwen4",
            overrides={}, continuing=False, dropped={"images": 0, "audio": 0}, media={},
        )
        assert req_with.layer_contrast == 0.75

        req_without = _build_chat_request(
            conv, rows, caps=["chat"], model_id="gguf-model",
            overrides={}, continuing=False, dropped={"images": 0, "audio": 0}, media={},
        )
        assert req_without.layer_contrast is None

    def test_mlx_provider_refuses_explicit_layer_contrast_on_unsupported_model(self, tmp_path):
        from heylook_llm.providers.mlx_provider import MLXProvider

        provider = MLXProvider("plain", {"model_path": str(tmp_path)}, False)
        provider.model = SimpleNamespace(language_model=_FakeLM(supports_capture=False))
        provider.processor = MagicMock()
        provider.is_vlm = False
        provider.is_vlm = False

        req = ChatRequest(
            model="plain",
            messages=[ChatMessage(role="user", content="hi")],
            layer_contrast=0.6,
        )
        with pytest.raises(InvalidGenerationRequest, match="layer_contrast"):
            list(provider.create_chat_completion(req))


@pytest.mark.unit
class TestLayerContrastRuntimeMLX:
    @staticmethod
    def _require_mlx():
        mx = pytest.importorskip("mlx.core")
        if not mx.metal.is_available():
            pytest.skip("Metal not available")
        return mx

    def test_standard_model_adaptive_alpha_plausibility_exempt_and_passthrough(self):
        mx = self._require_mlx()
        from heylook_llm.models._primitives.protocol import LanguageModelOutput
        from heylook_llm.providers.common.layer_cd import forward_layer_contrast

        # Construct a synthetic model where final layer prefers token 0 & 1 closely
        # while premature layer (layer 2) strongly prefers token 1 -> contrast boosts token 0.
        z_final_vec = mx.array([[[2.0, 1.9, -4.0, 1.5]]], dtype=mx.float32)  # (1, 1, 4)
        h_ref_vec = mx.array([[[0.5, 2.5, 0.0, 0.2]]], dtype=mx.float32)     # (1, 1, 4)
        captured_calls = []

        class SynthInner:
            layers = [object()] * 6

            @staticmethod
            def norm(h):
                return h * 2.0

            def __call__(self, inputs, cache=None, capture_layer_ids=None, hidden_sink=None, **kwargs):
                captured_calls.append(capture_layer_ids)
                if hidden_sink is not None and capture_layer_ids:
                    hidden_sink.append(h_ref_vec)
                return z_final_vec

        class SynthLM:
            config = SimpleNamespace(num_hidden_layers=6, vocab_size=4)
            model = SynthInner()

            @staticmethod
            def lm_head(h):
                return h

            def __call__(self, inputs=None, cache=None, capture_layer_ids=None, return_hidden=False, skip_logits=False, **kwargs):
                sink = [] if capture_layer_ids is not None else None
                out = self.model(inputs, cache=cache, capture_layer_ids=capture_layer_ids, hidden_sink=sink)
                return LanguageModelOutput(
                    logits=None if skip_logits else out,
                    hidden_states=sink if sink is not None else ([out] if return_hidden else None),
                )

        lm = SynthLM()
        inp = mx.array([[1]], dtype=mx.int32)

        # Contrast active (default ref layer for 6 layers = round(4.5)-1 = 3)
        out_cd = forward_layer_contrast(lm, inp, strength=1.0, alpha=0.05)
        mx.eval(out_cd.logits)
        assert captured_calls[-1] == [3]
        vals = out_cd.logits[0, 0].tolist()
        # Token 2 has prob << 0.05 * max_p -> masked to -1e9
        assert vals[2] < -1e8
        # Token 0 boosted relative to token 1 (since z_ref = 2 * h_ref favors token 1)
        assert vals[0] > vals[1]

        # Exempt control token (token 3): must keep exact z_final[3] = 1.5
        out_ex = forward_layer_contrast(lm, inp, strength=1.0, alpha=0.05, exempt_token_ids=[3])
        mx.eval(out_ex.logits)
        assert abs(out_ex.logits[0, 0, 3].item() - 1.5) < 1e-5
        assert abs(out_cd.logits[0, 0, 3].item() - 1.5) > 0.1

        # Passthrough cases: skip_logits, n_to_process, batch_size > 1, return_hidden
        out_skip = forward_layer_contrast(lm, inp, strength=1.0, skip_logits=True)
        assert out_skip.logits is None
        assert captured_calls[-1] is None

        out_prefill = forward_layer_contrast(lm, inp, strength=1.0, n_to_process=16)
        assert captured_calls[-1] is None
        assert out_prefill.logits is not None

        out_b2 = forward_layer_contrast(lm, mx.array([[1], [2]], dtype=mx.int32), strength=1.0)
        assert captured_calls[-1] is None
        assert out_b2.logits is not None

        out_rh = forward_layer_contrast(lm, inp, strength=1.0, return_hidden=True)
        assert captured_calls[-1] is None
        assert out_rh.hidden_states is not None

    def test_qwen4_style_bypasses_batch_invariant_decode_and_restores_on_error(self):
        mx = self._require_mlx()
        from heylook_llm.models._primitives.protocol import LanguageModelOutput
        from heylook_llm.providers.common.layer_cd import forward_layer_contrast

        events = []

        class Qwen4StyleInner:
            # No `norm` attribute — Qwen4ExpModel applies hyper_connection_mixer in capture_layer_ids.
            layers = [object()] * 8

            def __call__(self, inputs, cache=None, capture_layer_ids=None, hidden_sink=None, **kwargs):
                events.append(("model", capture_layer_ids))
                if hidden_sink is not None and capture_layer_ids:
                    hidden_sink.append(mx.array([[[0.2, 2.0, 0.1, 0.1]]], dtype=mx.float32))
                return mx.array([[[2.0, 1.8, 0.1, 0.1]]], dtype=mx.float32)

        class Qwen4StyleLM:
            config = SimpleNamespace(num_hidden_layers=8, vocab_size=4)
            model = Qwen4StyleInner()
            fail_next = False

            @staticmethod
            def lm_head(h):
                return h

            def _batch_invariant_decode(self, *args, **kwargs):
                events.append(("batch_invariant", None))
                raise AssertionError("_batch_invariant_decode must be bypassed during layer_contrast")

            def _supports_batch_invariant_decode(self):
                return True

            def __call__(self, inputs=None, cache=None, capture_layer_ids=None, **kwargs):
                if self.fail_next:
                    raise RuntimeError("boom")
                if inputs is not None and inputs.shape[1] == 1 and self._supports_batch_invariant_decode():
                    return self._batch_invariant_decode(inputs, cache=cache)
                sink = [] if capture_layer_ids is not None else None
                out = self.model(inputs, cache=cache, capture_layer_ids=capture_layer_ids, hidden_sink=sink)
                return LanguageModelOutput(logits=self.lm_head(out), hidden_states=sink)

        lm = Qwen4StyleLM()
        inp = mx.array([[5]], dtype=mx.int32)
        out = forward_layer_contrast(lm, inp, strength=1.0)
        mx.eval(out.logits)
        assert events == [("model", [5])]
        assert lm._supports_batch_invariant_decode() is True
        assert "_supports_batch_invariant_decode" not in lm.__dict__

        # Even if lm raises, _supports_batch_invariant_decode must be cleanly restored.
        lm.fail_next = True
        with pytest.raises(RuntimeError, match="boom"):
            forward_layer_contrast(lm, inp, strength=1.0)
        assert lm._supports_batch_invariant_decode() is True
        assert "_supports_batch_invariant_decode" not in lm.__dict__

    def test_gemma4_style_tied_embed_and_softcap(self):
        mx = self._require_mlx()
        from heylook_llm.models._primitives.protocol import LanguageModelOutput
        from heylook_llm.providers.common.layer_cd import _project_captured_hidden

        softcap = 30.0

        class Gemma4StyleInner:
            layers = [object()] * 8

            @staticmethod
            def norm(h):
                return h

            embed_tokens = SimpleNamespace(as_linear=lambda h: h * 100.0)

            def __call__(self, inputs, capture_layer_ids=None, **kwargs):
                return inputs

        class Gemma4StyleLM:
            config = SimpleNamespace(num_hidden_layers=8, vocab_size=4, final_logit_softcapping=softcap)
            final_logit_softcapping = softcap
            model = Gemma4StyleInner()

            def __call__(self, inputs=None, capture_layer_ids=None, **kwargs):
                return LanguageModelOutput(logits=inputs)

        lm = Gemma4StyleLM()
        raw = mx.array([[[0.3, -0.6, 0.0, 1.0]]], dtype=mx.float32)
        projected = _project_captured_hidden(mx, lm, raw)
        mx.eval(projected)
        expected = [softcap * math.tanh((v * 100.0) / softcap) for v in (0.3, -0.6, 0.0, 1.0)]
        for got, exp in zip(projected[0, 0].tolist(), expected):
            assert abs(got - exp) < 1e-4

    def test_in_thinking_gating_bypasses_dola_during_cot_and_activates_after_close(self):
        mx = self._require_mlx()
        from heylook_llm.models._primitives.protocol import LanguageModelOutput
        from heylook_llm.providers.common.layer_cd import make_phase_session, wrap_language_model

        events = []
        raw_logits = mx.array([[[1.8, 2.0, 0.1, 0.1]]], dtype=mx.float32)
        premature_hidden = mx.array([[[0.1, 3.0, 0.1, 0.1]]], dtype=mx.float32)

        class Qwen4PhaseInner:
            layers = [object()] * 8

            def __call__(self, inputs, cache=None, capture_layer_ids=None, hidden_sink=None, **kwargs):
                events.append(("model_capture", capture_layer_ids))
                if hidden_sink is not None and capture_layer_ids:
                    hidden_sink.append(premature_hidden)
                return raw_logits

        class Qwen4PhaseLM:
            config = SimpleNamespace(num_hidden_layers=8, vocab_size=4)
            model = Qwen4PhaseInner()

            @staticmethod
            def lm_head(h):
                return h

            def _supports_batch_invariant_decode(self):
                return True

            def _batch_invariant_decode(self, inputs, cache=None):
                events.append(("batch_invariant_fast", None))
                return LanguageModelOutput(logits=raw_logits, hidden_states=None)

            def __call__(self, inputs=None, cache=None, capture_layer_ids=None, **kwargs):
                if inputs is not None and inputs.shape[1] == 1 and self._supports_batch_invariant_decode():
                    return self._batch_invariant_decode(inputs, cache=cache)
                sink = [] if capture_layer_ids is not None else None
                out = self.model(inputs, cache=cache, capture_layer_ids=capture_layer_ids, hidden_sink=sink)
                return LanguageModelOutput(logits=self.lm_head(out), hidden_states=sink)

        lm = Qwen4PhaseLM()
        think_close_id = 248069
        criteria = SimpleNamespace(
            enable_thinking=True,
            in_thinking=True,
            thinking_start_token_id=248068,
            thinking_end_token_id=think_close_id,
        )
        phase = make_phase_session(criteria)
        proxy = wrap_language_model(
            lm,
            strength=1.0,
            alpha=0.05,
            exempt_token_ids=(),
            in_thinking_fn=lambda: phase.in_thinking,
        )

        inp = mx.array([[42]], dtype=mx.int32)

        # 1. Inside `<think>`: bypasses DoLa completely, preserves fast _batch_invariant_decode
        out_think = proxy(inp)
        mx.eval(out_think.logits)
        assert events[-1] == ("batch_invariant_fast", None)
        assert out_think.logits[0, 0].tolist() == pytest.approx([1.8, 2.0, 0.1, 0.1], abs=1e-5)

        # 2. Regular `<think>` token keeps DoLa bypassed
        phase.finish_prefill(101)
        assert phase.in_thinking is True
        out_think2 = proxy(inp)
        mx.eval(out_think2.logits)
        assert events[-1] == ("batch_invariant_fast", None)

        # 3. `</think>` committed -> flips in_thinking False -> very next step runs DoLa contrast!
        phase.observe_token(think_close_id)
        assert phase.in_thinking is False
        out_ans = proxy(inp)
        mx.eval(out_ans.logits)
        assert events[-1] == ("model_capture", [5])
        ans_vals = out_ans.logits[0, 0].tolist()
        # Premature layer favored token 1 (3.0 vs 0.1), so DoLa flips winner to token 0!
        assert ans_vals[0] > ans_vals[1]

        # 4. Thinking disabled (criteria=None, e.g. Qwen4 prefilled `<think></think>`): DoLa active at step 0
        phase_off = make_phase_session(None)
        assert phase_off.in_thinking is False
        proxy_off = wrap_language_model(
            lm,
            strength=1.0,
            alpha=0.05,
            exempt_token_ids=(),
            in_thinking_fn=lambda: phase_off.in_thinking,
        )
        out_off = proxy_off(inp)
        mx.eval(out_off.logits)
        assert events[-1] == ("model_capture", [5])
