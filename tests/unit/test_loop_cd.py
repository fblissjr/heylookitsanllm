"""Tests for Loop Contrastive Decoding (`loop_contrast`) capability, guards, and runtime."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from heylook_llm.capabilities import infer_model_capabilities
from heylook_llm.config import ChatMessage, ChatRequest, GGUFModelConfig, MLXModelConfig, ModelConfig
from heylook_llm.conversation_generate_api import _build_chat_request
from heylook_llm.providers.base import InvalidGenerationRequest
from heylook_llm.providers.common.loop_cd import (
    _LoopContrastProxy,
    checkpoint_supports_loop_contrast,
    collect_control_token_ids,
    model_supports_loop_contrast,
    wrap_language_model,
)
from heylook_llm.schema.converters import to_chat_request
from heylook_llm.schema.messages import MessageCreateRequest


def _write_config(tmp_path, payload: dict) -> str:
    (tmp_path / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return str(tmp_path)


def _inkling_config(num_passes: int = 3) -> dict:
    return {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "num_hidden_layers": 24,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": num_passes,
                "gate_rank": 64,
                "is_varloop": False,
            },
        },
    }


def _fake_looped_model(*, num_passes: int = 3, drop_attr: str | None = None):
    loop = SimpleNamespace(core_start=6, core_end=18, num_passes=num_passes)
    text_model = SimpleNamespace(
        loop=loop,
        embed=lambda x: x,
        layers=[object()] * 24,
        layer_indices=tuple(range(6)) + tuple(range(6, 18)) * num_passes + tuple(range(18, 24)),
        message_queries=object(),
        final_input=lambda blocks, x: x,
        norm=lambda x: x,
    )
    if drop_attr and hasattr(text_model, drop_attr):
        delattr(text_model, drop_attr)
    lm = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=24),
        model=text_model,
        _logits_from_norm=lambda h: h,
    )
    if drop_attr == "_logits_from_norm":
        delattr(lm, "_logits_from_norm")
    return SimpleNamespace(language_model=lm)


@pytest.mark.unit
class TestLoopContrastDetection:
    def test_checkpoint_supports_inkling2_loop(self, tmp_path):
        path = _write_config(tmp_path, _inkling_config(num_passes=3))
        assert checkpoint_supports_loop_contrast(path) is True

    def test_checkpoint_rejects_single_pass_or_non_looped_or_unknown_arch(self, tmp_path):
        d1 = tmp_path / "p1"
        d1.mkdir()
        assert checkpoint_supports_loop_contrast(_write_config(d1, _inkling_config(num_passes=1))) is False

        d2 = tmp_path / "qwen"
        d2.mkdir()
        assert checkpoint_supports_loop_contrast(_write_config(d2, {"model_type": "qwen3_5"})) is False

        d3 = tmp_path / "unknown_loop"
        d3.mkdir()
        unknown = _inkling_config(num_passes=3)
        unknown["model_type"] = "future_loop_arch"
        unknown["text_config"]["model_type"] = "future_loop_text"
        assert checkpoint_supports_loop_contrast(_write_config(d3, unknown)) is False

        assert checkpoint_supports_loop_contrast(str(tmp_path / "missing")) is False

    def test_model_surface_guard(self):
        assert model_supports_loop_contrast(_fake_looped_model()) is True
        assert model_supports_loop_contrast(_fake_looped_model(num_passes=1)) is False
        for missing in ("message_queries", "final_input", "norm", "_logits_from_norm"):
            assert model_supports_loop_contrast(_fake_looped_model(drop_attr=missing)) is False
        assert model_supports_loop_contrast(None) is False

    def test_capabilities_inferred_for_looped_mlx_only(self, tmp_path):
        path = _write_config(tmp_path, _inkling_config(num_passes=3))
        mlx_mc = ModelConfig(
            id="inkling-test",
            provider="mlx",
            config=MLXModelConfig(model_path=path),
        )
        assert "loop_contrast" in infer_model_capabilities(mlx_mc, serves_vision=False)

        plain_dir = tmp_path / "plain"
        plain_dir.mkdir()
        plain_mc = ModelConfig(
            id="plain-mlx",
            provider="mlx",
            config=MLXModelConfig(model_path=_write_config(plain_dir, {"model_type": "qwen3_5"})),
        )
        assert "loop_contrast" not in infer_model_capabilities(plain_mc, serves_vision=False)

        gguf_mc = ModelConfig(
            id="plain-gguf",
            provider="gguf",
            config=GGUFModelConfig(model_path="/fake/model.gguf"),
        )
        assert "loop_contrast" not in infer_model_capabilities(gguf_mc)


@pytest.mark.unit
class TestLoopContrastWiringAndGuards:
    def test_drafting_blocker_disables_spec_decode_when_positive(self):
        pytest.importorskip("mlx.core")
        from heylook_llm.providers.common.vlm_engine import drafting_blocker_info

        assert drafting_blocker_info([], draft_kind="mtp", loop_contrast=None) is None
        assert drafting_blocker_info([], draft_kind="mtp", loop_contrast=0.0) is None
        info = drafting_blocker_info([], draft_kind="mtp", loop_contrast=0.5)
        assert info is not None and info[0] == "loop_contrast" and "loop_contrast" in info[1]

    def test_wrap_language_model_identity_when_off_and_proxy_when_on(self):
        lm = MagicMock(name="lm")
        lm.custom_attr = 123
        assert wrap_language_model(lm, strength=None) is lm
        assert wrap_language_model(lm, strength=0.0) is lm

        proxy = wrap_language_model(lm, strength=0.5)
        assert isinstance(proxy, _LoopContrastProxy)
        assert proxy.custom_attr == 123
        # skip_logits=True delegates directly without touching MLX loop forward.
        proxy(inputs="tok", skip_logits=True)
        assert lm.call_count == 1
        assert lm.call_args.kwargs["skip_logits"] is True

        # BatchGenerator intermediate prefill passes `n_to_process` and discards
        # output -> must also bypass Pass-2 coda for zero prefill overhead.
        proxy(inputs="tok", n_to_process=512)
        assert lm.call_count == 2
        assert lm.call_args.kwargs["n_to_process"] == 512

        # Multi-position logits_to_keep > 1 falls through cleanly.
        proxy(inputs="tok", logits_to_keep=4)
        assert lm.call_count == 3
        assert lm.call_args.kwargs["logits_to_keep"] == 4

    def test_messages_wire_and_converter_carry_loop_contrast(self):
        msg_req = MessageCreateRequest(
            model="inkling",
            max_tokens=32,
            loop_contrast=0.5,
            messages=[{"role": "user", "content": "hi"}],
        )
        chat_req = to_chat_request(msg_req)
        assert chat_req.loop_contrast == 0.5

        with pytest.raises(Exception):
            MessageCreateRequest(
                model="inkling",
                max_tokens=32,
                loop_contrast=2.5,
                messages=[{"role": "user", "content": "hi"}],
            )

    def test_conversation_generate_cap_gates_loop_contrast(self):
        conv = {"system_prompt": None, "params": {"loop_contrast": 0.5}}
        rows = [{"role": "user", "content_blocks": [{"type": "text", "text": "hello"}]}]
        req_with = _build_chat_request(
            conv, rows, caps=["chat", "loop_contrast"], model_id="inkling",
            overrides={}, continuing=False, dropped={"images": 0, "audio": 0}, media={},
        )
        assert req_with.loop_contrast == 0.5

        req_without = _build_chat_request(
            conv, rows, caps=["chat"], model_id="plain",
            overrides={}, continuing=False, dropped={"images": 0, "audio": 0}, media={},
        )
        assert req_without.loop_contrast is None

    def test_mlx_provider_refuses_loop_contrast_on_non_looped_model(self):
        pytest.importorskip("mlx.core")
        from heylook_llm.providers.mlx_provider import MLXProvider

        provider = MLXProvider("plain-mlx", {"model_path": "/fake/plain"}, verbose=False)
        provider.is_vlm = False
        provider.is_vlm = False
        provider.model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(loop=None)))
        provider.processor = object()
        provider._vendor_sampling = {}
        provider._template_info = None
        provider._gen_gate = MagicMock()
        provider._gen_gate.acquire = MagicMock()
        provider._gen_gate.release = MagicMock()
        provider._detect_images_optimized = lambda msgs: False
        provider._strategies = {"text": MagicMock()}

        bad_req = ChatRequest(
            model="plain-mlx",
            messages=[ChatMessage(role="user", content="hi")],
            loop_contrast=0.5,
        )
        gen = provider.create_chat_completion(bad_req)
        with pytest.raises(InvalidGenerationRequest, match="loop_contrast"):
            next(gen)

    def test_forward_loop_contrast_adaptive_alpha_and_post_coda_math(self):
        """Exercise real MLX forward_loop_contrast on a synthetic 3-pass looped model."""
        mx = pytest.importorskip("mlx.core")
        from heylook_llm.models._primitives.protocol import LanguageModelOutput
        from heylook_llm.providers.common.loop_cd import forward_loop_contrast

        class _TinyLayer:
            def __init__(self, scale: float, add_bias: float = 0.0):
                self.scale = scale
                self.add_bias = add_bias

            def __call__(self, x, blocks, cache=None, messages=None, speculative_verify=False):
                if cache is not None:
                    cache.offset += int(x.shape[1])
                out = x * self.scale + self.add_bias
                if messages is not None:
                    out = out + 0.25 * messages[..., 0, :]
                blocks.append(x)
                return out

        class _RollbackCache:
            def __init__(self):
                self.offset = 0

            def trim(self, n):
                self.offset -= n
                return n

        class _TinyLM:
            def __init__(self):
                self.config = SimpleNamespace(num_hidden_layers=6)
                loop = SimpleNamespace(core_start=2, core_end=4, num_passes=3)
                # 6 layers: 0..1 prelude, 2..3 core (x3), 4..5 coda -> 10 visits
                self.model = SimpleNamespace(
                    loop=loop,
                    embed=lambda inp: mx.ones((1, int(inp.shape[1]), 4), dtype=mx.float32),
                    layers=[
                        _TinyLayer(1.0, 0.1),
                        _TinyLayer(1.0, 0.2),
                        _TinyLayer(1.1, 0.3),
                        _TinyLayer(1.05, -0.1),
                        _TinyLayer(1.0, 0.05),
                        _TinyLayer(1.0, 0.05),
                    ],
                    layer_indices=(0, 1, 2, 3, 2, 3, 2, 3, 4, 5),
                    message_queries=mx.ones((2, 4, 4), dtype=mx.float32) * 0.1,
                    final_input=lambda blocks, x: x[:, :, None, :],
                    norm=lambda h: h / (mx.sqrt(mx.mean(h * h, axis=-1, keepdims=True)) + 1e-6),
                )
                # 6-token vocab projection
                self._w = mx.array([
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.5, 0.5, -0.5, 0.5],
                    [-2.0, -2.0, -2.0, -2.0],
                ], dtype=mx.float32)
                self.head_calls: list[tuple[int, ...]] = []

            def _logits_from_norm(self, h):
                self.head_calls.append(tuple(h.shape))
                return h @ self._w.T

            def __call__(self, inputs=None, **kwargs):
                return LanguageModelOutput(logits=mx.zeros((1, 1, 6), dtype=mx.float32))

        lm = _TinyLM()
        caches = [_RollbackCache() for _ in range(10)]
        inp = mx.array([[1]], dtype=mx.int32)

        out_adapt = forward_loop_contrast(lm, inp, cache=caches, strength=1.0, mode="adaptive_alpha")
        mx.eval(out_adapt.logits)
        assert out_adapt.logits.shape == (1, 1, 6)
        # adaptive_alpha batches [h3_last, hr_last] into ONE lm_head call (T=2).
        assert lm.head_calls == [(1, 2, 4)]
        # Coda caches (visits 8, 9) must have advanced by EXACTLY 1 (P2 rollback worked!).
        assert [c.offset for c in caches] == [1] * 10
        # Token 5 has tiny probability under P3 -> masked by alpha=0.05 floor!
        assert float(out_adapt.logits[0, 0, 5].item()) <= -1e8

        lm.head_calls.clear()
        out_pc = forward_loop_contrast(lm, inp, cache=caches, strength=0.5, mode="post_coda")
        mx.eval(out_pc.logits)
        assert out_pc.logits.shape == (1, 1, 6)
        assert lm.head_calls == [(1, 1, 4)]
        assert [c.offset for c in caches] == [2] * 10

    def test_collect_control_token_ids_and_exempt_preserves_native_logits(self):
        tok = SimpleNamespace(
            all_special_ids=[200006, 200010],
            added_tokens_decoder={
                "199998": {"content": "<|unused|>", "special": True},
                "200004": SimpleNamespace(content="<|content_text|>", special=True),
                "42": {"content": "normal", "special": False},
            },
        )
        proc = SimpleNamespace(tokenizer=tok)
        lm_stub = SimpleNamespace(config=SimpleNamespace(eos_token_id=200006))
        ids = collect_control_token_ids(processor=proc, lm=lm_stub)
        assert ids == frozenset({199998, 200004, 200006, 200010})

        mx = pytest.importorskip("mlx.core")
        from heylook_llm.models._primitives.protocol import LanguageModelOutput
        from heylook_llm.providers.common.loop_cd import forward_loop_contrast

        class _DiffLM:
            """Synthetic looped LM where Pass 2 and Pass 3 disagree on token 4 (control)."""

            def __init__(self):
                self.config = SimpleNamespace(num_hidden_layers=6, vocab_size=6)
                loop = SimpleNamespace(core_start=2, core_end=4, num_passes=3)

                class _L:
                    def __init__(self, bias):
                        self.bias = bias

                    def __call__(self, x, blocks, cache=None, messages=None, speculative_verify=False):
                        if cache is not None:
                            cache.offset += int(x.shape[1])
                        blocks.append(x)
                        return x + self.bias

                self.model = SimpleNamespace(
                    loop=loop,
                    embed=lambda inp: mx.zeros((1, int(inp.shape[1]), 4), dtype=mx.float32),
                    layers=[_L(0.0), _L(0.0), _L(0.5), _L(0.5), _L(0.0), _L(0.0)],
                    layer_indices=(0, 1, 2, 3, 2, 3, 2, 3, 4, 5),
                    message_queries=mx.zeros((2, 4, 4), dtype=mx.float32),
                    final_input=lambda blocks, x: x[:, :, None, :],
                    norm=lambda h: h,
                )

            def _logits_from_norm(self, h):
                # h has shape (1, 2, 4): slot 0 = Pass 3, slot 1 = Pass 2.
                # Make Pass 3 and Pass 2 strongly disagree on plausible tokens 0, 1, 4.
                z3 = mx.array([[[2.0, 1.5, 0.5, 0.2, 1.8, -10.0]]], dtype=mx.float32)
                z2 = mx.array([[[0.5, 2.5, 0.5, 0.2, 4.0, -10.0]]], dtype=mx.float32)
                return mx.concatenate([z3, z2], axis=1)

            def __call__(self, inputs=None, **kwargs):
                return LanguageModelOutput(logits=mx.zeros((1, 1, 6), dtype=mx.float32))

        lm = _DiffLM()
        inp = mx.array([[1]], dtype=mx.int32)

        # Without exemption: token 4 (z3=1.8 < z2=4.0) gets suppressed below 1.8!
        out_raw = forward_loop_contrast(lm, inp, strength=1.0, mode="adaptive_alpha")
        mx.eval(out_raw.logits)
        raw_t4 = float(out_raw.logits[0, 0, 4].item())
        assert raw_t4 < 1.0

        # With token 4 exempted (both single/contiguous and non-contiguous set):
        # token 4 keeps exact native Pass-3 logit 1.8 while token 0 still gets contrasted (> 2.0),
        # and implausible token 5 (p << alpha * max_p) stays masked at -1e9.
        for exempt in ({4}, {2, 4}):
            out_ex = forward_loop_contrast(
                lm, inp, strength=1.0, mode="adaptive_alpha", exempt_token_ids=exempt
            )
            mx.eval(out_ex.logits)
            assert abs(float(out_ex.logits[0, 0, 4].item()) - 1.8) < 1e-5
            assert float(out_ex.logits[0, 0, 0].item()) > 2.2
            assert float(out_ex.logits[0, 0, 5].item()) <= -1e8

        # Explicit empty exempt_token_ids=() disables exemption even if lm has eos_token_id
        lm.config.eos_token_id = 4
        proxy_none = wrap_language_model(lm, strength=1.0, exempt_token_ids=())
        assert proxy_none._exempt_token_ids == frozenset()

        # Mismatched prebuilt _exempt_mask rebuilds for actual z3 vocab size
        stale_mask = mx.zeros((1, 1, 99), dtype=mx.bool_)
        out_rebuilt = forward_loop_contrast(
            lm, inp, strength=1.0, mode="adaptive_alpha", exempt_token_ids={4}, _exempt_mask=stale_mask
        )
        mx.eval(out_rebuilt.logits)
        assert abs(float(out_rebuilt.logits[0, 0, 4].item()) - 1.8) < 1e-5
