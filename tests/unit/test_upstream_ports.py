"""Unit and 4-bar kernel parity tests for upstream coderef & MLX 0.33.0 ports.

Covers:
- mlx-audio#1322: bfloat16 -> float32 audio promotion before NumPy conversion
- mlx-swift-lm#870: Qwen4TextConfig zero/negative divisor guards
- mlx-vlm#2978: GPU-only masked_scatter_mlx across Gemma4, Qwen3.5, Qwen4
- omlx#6581: Mistral 5 skip_vision wiring & vision weight stripping
- omlx#6585: ClientWriteStallMiddleware & fast-chunk disconnect check
- coreai-models#626: deterministic sorted-key tool-call argument canonicalization
- mlx#5066: nvfp4 global_scale forwarding in QuantizedSwitchLinear & MmapPLEEmbedding
- omlx#6580: GDP snapshot slice rollback bit-exactness vs serial decode
- mlx-lm#2027/#2046/#2112: indexed_attention, head_sum, blocked_topk, QSA & SparseMQA
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from helpers.metal import require_metal


# ---------------------------------------------------------------------------
# 1. mlx-audio#1322: bfloat16 -> float32 audio promotion
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAudioBfloat16Promotion:
    def test_duck_typed_bfloat16_promotes_without_importing_mlx(self) -> None:
        from heylook_llm.audio_runtime import _condition_speaker_embed_audio
        from heylook_llm.audio_worker import (
            as_float32_audio_array,
            encode_wav_bytes,
            float_to_pcm16_bytes,
        )

        class _FakeBfloat16Array:
            dtype = "mlx.core.bfloat16"

            def __init__(self, vals: np.ndarray) -> None:
                self._vals = vals.astype(np.float32)

            def astype(self, target) -> np.ndarray:
                assert target == np.float32
                return self._vals

            def __array__(self, dtype=None):
                raise TypeError("NumPy cannot directly read bfloat16 buffer")

        samples = np.linspace(-0.5, 0.5, 640, dtype=np.float32)
        fake = _FakeBfloat16Array(samples)

        arr = as_float32_audio_array(fake)
        assert arr.dtype == np.float32
        np.testing.assert_allclose(arr, samples)

        pcm = float_to_pcm16_bytes(fake)
        assert pcm == float_to_pcm16_bytes(samples)
        wav = encode_wav_bytes(fake, 16000)
        assert wav.startswith(b"RIFF")

        cond = _condition_speaker_embed_audio(fake, 16000)
        assert cond.dtype == np.float32 and cond.size == samples.size

    def test_mlx_bfloat16_array_promotes_cleanly(self) -> None:
        mx = require_metal()
        from heylook_llm.audio_runtime import _condition_speaker_embed_audio
        from heylook_llm.audio_worker import (
            as_float32_audio_array,
            float_to_pcm16_bytes,
        )

        bf16 = mx.array(np.linspace(-0.5, 0.5, 1600, dtype=np.float32), dtype=mx.bfloat16)
        f32 = bf16.astype(mx.float32)

        arr = as_float32_audio_array(bf16)
        assert arr.dtype == np.float32
        np.testing.assert_allclose(arr, np.asarray(f32, dtype=np.float32))
        assert float_to_pcm16_bytes(bf16) == float_to_pcm16_bytes(f32)
        np.testing.assert_allclose(
            _condition_speaker_embed_audio(bf16, 16000),
            _condition_speaker_embed_audio(f32, 16000),
        )


# ---------------------------------------------------------------------------
# 2. mlx-swift-lm#870: Qwen4TextConfig zero/negative divisor guards
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestQwen4ConfigGuards:
    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"num_hidden_layers": 0}, "num_hidden_layers"),
            ({"num_hidden_layers": -2}, "num_hidden_layers"),
            ({"num_attention_heads": 0}, "num_attention_heads"),
            ({"num_attention_heads": -1}, "num_attention_heads"),
            ({"full_attention_interval": 0, "layer_types": None}, "full_attention_interval"),
            ({"full_attention_interval": -4, "layer_types": None}, "full_attention_interval"),
            ({"indexer_compress_ratio": 0}, "indexer_compress_ratio"),
            ({"indexer_compress_ratio": -2}, "indexer_compress_ratio"),
            ({"indexer_budget": 0}, "indexer_budget"),
            ({"indexer_budget": -8}, "indexer_budget"),
        ],
    )
    def test_invalid_non_positive_fields_raise_value_error(
        self, kwargs: dict, match: str
    ) -> None:
        require_metal()
        from heylook_llm.models.qwen4.config import Qwen4TextConfig

        with pytest.raises(ValueError, match=match):
            Qwen4TextConfig(**kwargs)


# ---------------------------------------------------------------------------
# 3. coreai-models#626: deterministic sorted-key tool-call arguments
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCanonicalToolCallArguments:
    def test_normalize_tool_calls_sorts_nested_keys_for_jinja_and_wire(self) -> None:
        from heylook_llm.tool_calling import (
            normalize_tool_calls_for_jinja,
            normalize_tool_calls_for_openai_wire,
        )

        call_a = [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "search",
                    "arguments": '{"z": 1, "a": {"d": 4, "b": 2}, "m": [{"y": 9, "x": 8}]}',
                },
            }
        ]
        call_b = [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "search",
                    "arguments": {"m": [{"x": 8, "y": 9}], "a": {"b": 2, "d": 4}, "z": 1},
                },
            }
        ]

        jinja_a = normalize_tool_calls_for_jinja(call_a)
        jinja_b = normalize_tool_calls_for_jinja(call_b)
        assert list(jinja_a[0]["function"]["arguments"].keys()) == ["a", "m", "z"]
        assert list(jinja_a[0]["function"]["arguments"]["a"].keys()) == ["b", "d"]
        assert list(jinja_a[0]["function"]["arguments"]["m"][0].keys()) == ["x", "y"]
        assert json.dumps(jinja_a[0]["function"]["arguments"]) == json.dumps(
            jinja_b[0]["function"]["arguments"]
        )

        wire_a = normalize_tool_calls_for_openai_wire(call_a)
        wire_b = normalize_tool_calls_for_openai_wire(call_b)
        assert wire_a[0]["function"]["arguments"] == wire_b[0]["function"]["arguments"]
        assert wire_a[0]["function"]["arguments"].index('"a"') < wire_a[0]["function"]["arguments"].index('"z"')


# ---------------------------------------------------------------------------
# 4. omlx#6585: ClientWriteStallMiddleware + fast-chunk disconnect polling
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestClientWriteStallDisconnect:
    def test_write_stall_marks_receive_disconnected_and_aborts_fast_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from heylook_llm import streaming_utils
        from heylook_llm.streaming_utils import (
            ClientWriteStallMiddleware,
            async_generator_with_abort,
        )

        monkeypatch.setattr(streaming_utils, "CLIENT_WRITE_STALL_S", 0.05)

        unblock_send = asyncio.Event()
        receive_events: list[dict] = []
        sent_messages: list[dict] = []
        closed = {"flag": False}
        abort_ev = threading.Event()
        yielded: list[str] = []

        async def stalled_downstream_send(message):
            sent_messages.append(message)
            if message.get("type") == "http.response.body":
                await unblock_send.wait()

        async def never_disconnect_receive():
            await asyncio.Future()

        async def inner_app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})

            def fast_sync_gen():
                try:
                    for i in range(100):
                        yield f"chunk-{i}"
                finally:
                    closed["flag"] = True

            req = MagicMock()

            async def _is_disconnected():
                msg = await asyncio.wait_for(receive(), timeout=0.01)
                return msg.get("type") == "http.disconnect"

            async def _safe_is_disconnected():
                try:
                    return await _is_disconnected()
                except TimeoutError:
                    return False

            req.is_disconnected = _safe_is_disconnected

            async for chunk in async_generator_with_abort(
                fast_sync_gen(), req, abort_ev, abort_on_disconnect=True
            ):
                yielded.append(chunk)
                await send({"type": "http.response.body", "body": chunk.encode(), "more_body": True})

            receive_events.append(await receive())
            # Post-stall send must no-op immediately without blocking again.
            await send({"type": "http.response.body", "body": b"", "more_body": False})

        middleware = ClientWriteStallMiddleware(inner_app)
        asyncio.run(
            asyncio.wait_for(
                middleware({"type": "http"}, never_disconnect_receive, stalled_downstream_send),
                timeout=3.0,
            )
        )

        assert yielded == ["chunk-0"]
        assert abort_ev.is_set()
        assert closed["flag"] is True
        assert receive_events == [{"type": "http.disconnect"}]
        # Downstream send saw response.start + the single stalled body write, never the post-stall write.
        assert len(sent_messages) == 2

    def test_middleware_passes_through_non_http_scopes(self) -> None:
        from heylook_llm.streaming_utils import ClientWriteStallMiddleware

        seen: list[str] = []

        async def inner_app(scope, receive, send):
            seen.append(scope["type"])

        mw = ClientWriteStallMiddleware(inner_app)
        asyncio.run(mw({"type": "lifespan"}, None, None))
        assert seen == ["lifespan"]


# ---------------------------------------------------------------------------
# 5. mlx-vlm#2978: masked_scatter_mlx parity across Gemma4, Qwen3.5, Qwen4
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNativeVLMMaskedScatterMLX:
    def test_gemma4_qwen3_5_qwen4_merge_match_reference_and_validate_counts(self) -> None:
        mx = require_metal()
        from heylook_llm.models._primitives.protocol import masked_scatter
        from heylook_llm.models.gemma4.model import Gemma4ModelWrapper
        from heylook_llm.models.qwen3_5.model import Qwen3_5ModelWrapper
        from heylook_llm.models.qwen4.model import _merge_input_ids_with_image_features

        mx.random.seed(123)
        embeds = mx.random.normal((1, 10, 16), dtype=mx.float32).astype(mx.bfloat16)
        input_ids = mx.array([[1, 99, 99, 2, 3, 98, 99, 4, 5, 6]], dtype=mx.int32)
        feats_img_only = mx.random.normal((3, 16), dtype=mx.float32).astype(mx.bfloat16)
        feats_img_vid = mx.random.normal((4, 16), dtype=mx.float32).astype(mx.bfloat16)

        # Gemma4: single placeholder token_index=99 (3 occurrences)
        gemma_dummy = SimpleNamespace()
        got_gemma = Gemma4ModelWrapper._merge_multimodal_features(
            gemma_dummy, embeds, input_ids, feats_img_only, token_index=99
        )
        mask_99 = mx.broadcast_to((input_ids == 99)[..., None], embeds.shape)
        ref_gemma = masked_scatter(embeds, mask_99, feats_img_only)
        mx.eval(got_gemma, ref_gemma)
        assert float(mx.max(mx.abs(got_gemma - ref_gemma)).item()) == 0.0

        with pytest.raises(ValueError, match="do not match"):
            Gemma4ModelWrapper._merge_multimodal_features(
                gemma_dummy, embeds, input_ids, feats_img_only[:2], token_index=99
            )

        # Qwen3.5: image=99 + video=98 (4 occurrences)
        got_q35, exp_q35 = Qwen3_5ModelWrapper.merge_input_ids_with_image_features(
            feats_img_vid, embeds, input_ids, image_token_index=99, video_token_index=98
        )
        mask_both = mx.broadcast_to(
            ((input_ids == 99) | (input_ids == 98))[..., None], embeds.shape
        )
        ref_both = masked_scatter(embeds, mask_both, feats_img_vid)
        mx.eval(got_q35, exp_q35, ref_both)
        assert float(mx.max(mx.abs(got_q35 - ref_both)).item()) == 0.0
        assert tuple(exp_q35.shape) == tuple(embeds.shape)

        with pytest.raises(ValueError, match="do not match"):
            Qwen3_5ModelWrapper.merge_input_ids_with_image_features(
                feats_img_vid[:2], embeds, input_ids, image_token_index=99, video_token_index=98
            )

        # Qwen4: image=99 + video=98 (4 occurrences)
        got_q4, exp_q4 = _merge_input_ids_with_image_features(
            feats_img_vid, embeds, input_ids, image_token_index=99, video_token_index=98
        )
        mx.eval(got_q4, exp_q4)
        assert float(mx.max(mx.abs(got_q4 - ref_both)).item()) == 0.0
        assert tuple(exp_q4.shape) == tuple(embeds.shape)

        with pytest.raises(ValueError, match="do not match"):
            _merge_input_ids_with_image_features(
                feats_img_vid[:2], embeds, input_ids, image_token_index=99, video_token_index=98
            )


# ---------------------------------------------------------------------------
# 6. omlx#6581: Mistral 5 skip_vision wiring & vision weight stripping
# ---------------------------------------------------------------------------


def _tiny_mistral5_config(*, skip_vision: bool = False):
    from heylook_llm.models._primitives.vision_pixtral import PixtralVisionConfig
    from heylook_llm.models.mistral5.config import (
        Mistral5ModelConfig,
        Mistral5TextConfig,
    )

    text_cfg = Mistral5TextConfig(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        num_attention_heads=4,
        head_dim=32,
        hybrid_layer_pattern="M-*-",
        gdp={
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "num_householder": 3,
            "conv_kernel_size": 4,
            "decay": {"lower_bound": -10.0},
        },
        dsa={
            "topk": 8,
            "n_heads": 2,
            "head_dim": 32,
            "norm_eps": 1e-6,
            "fp8_indexer": False,
            "fp8_kv_cache": False,
        },
        moe={
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "router_bias_space": "logit",
        },
        num_residuals=4,
        max_forget=0.95,
    )
    vision_cfg = PixtralVisionConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        image_size=32,
        patch_size=16,
        skip_vision=skip_vision,
    )
    return Mistral5ModelConfig(text_config=text_cfg, vision_config=vision_cfg)


@pytest.mark.unit
class TestMistral5SkipVision:
    def test_skip_vision_flag_and_config_field_omit_tower_and_strip_weights(self) -> None:
        mx = require_metal()
        from heylook_llm.models.mistral5.model import Mistral5ModelWrapper

        # 1. Explicit skip_vision=True argument
        cfg = _tiny_mistral5_config(skip_vision=False)
        model = Mistral5ModelWrapper(cfg, skip_vision=True)
        assert model.vision_tower is None
        assert model.pre_mm_projector_norm is None
        assert model.patch_merger is None
        assert model.vision_language_adapter is None

        sanitized = model.sanitize(
            {
                "language_model.model.embed_tokens.weight": mx.zeros((256, 64)),
                "vision_tower.patch_conv.weight": mx.zeros((32, 16, 16, 3)),
                "multi_modal_projector.linear.weight": mx.zeros((64, 32)),
                "patch_merger.merging_layer.weight": mx.zeros((32, 128)),
                "vision_language_adapter.w_in.weight": mx.zeros((64, 32)),
                "pre_mm_projector_norm.weight": mx.ones((32,)),
            }
        )
        assert list(sanitized.keys()) == ["language_model.model.embed_tokens.weight"]

        with pytest.raises(RuntimeError, match="vision tower"):
            model.get_input_embeddings(
                input_ids=mx.array([[1, 10, 2]], dtype=mx.int32),
                pixel_values=mx.zeros((1, 3, 32, 32), dtype=mx.bfloat16),
            )

        # 2. vision_config.skip_vision=True inside config
        cfg_skip = _tiny_mistral5_config(skip_vision=True)
        model_cfg_skip = Mistral5ModelWrapper(cfg_skip)
        assert model_cfg_skip.vision_tower is None


# ---------------------------------------------------------------------------
# 7. mlx#5066: nvfp4 global_scale in QuantizedSwitchLinear & MmapPLEEmbedding
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNVFP4GlobalScale:
    def test_quantized_switch_linear_forwards_global_scale_and_split_preserves_it(self) -> None:
        mx = require_metal()
        from heylook_llm.models._primitives.moe import (
            SwitchLinear,
            split_expert_projection,
        )

        mx.random.seed(19)
        sw = SwitchLinear(input_dims=64, output_dims=32, num_experts=4, bias=False)
        sw.weight = mx.random.normal((4, 32, 64), dtype=mx.float32).astype(mx.bfloat16) * 2.5
        qsw = sw.to_quantized(group_size=16, bits=4, mode="nvfp4", global_scale=True)

        assert qsw.global_scale is not None
        assert tuple(qsw.global_scale.shape) == (4,)
        assert qsw.global_scale.dtype == mx.float32

        x = mx.random.normal((1, 3, 1, 1, 64), dtype=mx.float32).astype(mx.bfloat16)
        indices = mx.array([[[0, 2], [1, 3], [2, 0]]], dtype=mx.uint32)
        got = qsw(x, indices)
        # Dequantize per expert with its scalar global_scale in float32 for exact reference.
        deq_experts = mx.stack(
            [
                mx.dequantize(
                    qsw.weight[e],
                    qsw.scales[e],
                    group_size=16,
                    bits=4,
                    mode="nvfp4",
                    global_scale=qsw.global_scale[e],
                    dtype=mx.float32,
                )
                for e in range(4)
            ]
        )
        ref = mx.gather_mm(
            x.astype(mx.float32), deq_experts.swapaxes(-1, -2), rhs_indices=indices
        ).astype(mx.bfloat16)
        # Also verify omitting global_scale would differ substantially (test cannot pass vacuously).
        unscaled = mx.gather_qmm(
            x,
            qsw.weight,
            qsw.scales,
            None,
            rhs_indices=indices,
            transpose=True,
            group_size=16,
            bits=4,
            mode="nvfp4",
        )
        mx.eval(got, ref, unscaled)
        np.testing.assert_allclose(
            np.asarray(got.astype(mx.float32)),
            np.asarray(ref.astype(mx.float32)),
            rtol=2e-2,
            atol=5e-2,
        )
        unscaled_diff = float(
            mx.max(mx.abs(unscaled.astype(mx.float32) - ref.astype(mx.float32))).item()
        )
        assert unscaled_diff > 1.0, "expected unscaled nvfp4 output to diverge sharply"

        # split_expert_projection preserves 1-D (num_experts,) global_scale unchanged.
        weights = {
            "e.gate_up.weight": mx.zeros((4, 64, 8), dtype=mx.uint32),
            "e.gate_up.scales": mx.zeros((4, 64, 4), dtype=mx.uint8),
            "e.gate_up.global_scale": qsw.global_scale,
        }
        split_expert_projection(weights, "e.gate_up", ("e.gate", "e.up"))
        assert tuple(weights["e.gate.global_scale"].shape) == (4,)
        assert tuple(weights["e.up.global_scale"].shape) == (4,)

    def test_ple_storage_forwards_nvfp4_global_scale(self, tmp_path: Path) -> None:
        mx = require_metal()
        from heylook_llm.models.qwen4.ple_storage import QuantizedMMapNGramEmbedding

        mx.random.seed(23)
        raw = mx.random.normal((8, 64), dtype=mx.float32).astype(mx.bfloat16) * 3.0
        gs = mx.max(mx.abs(raw)).astype(mx.float32)
        packed, scales = mx.quantize(raw, group_size=16, bits=4, mode="nvfp4", global_scale=gs)
        ref = mx.dequantize(
            packed, scales, group_size=16, bits=4, mode="nvfp4", global_scale=gs, dtype=mx.bfloat16
        )
        mx.eval(packed, scales, ref, gs)

        packed_np = np.asarray(packed, dtype=np.uint32)
        scales_np = np.asarray(scales, dtype=np.uint8)
        interleaved = np.concatenate(
            [packed_np.view(np.uint8), scales_np.reshape(8, -1)], axis=1
        )
        data_file = tmp_path / "ple.bin"
        data_file.write_bytes(interleaved.tobytes())

        manifest = {
            "version": QuantizedMMapNGramEmbedding.MANIFEST_VERSION,
            "layout": "interleaved_q4",
            "source_root": ".",
            "data_file": "ple.bin",
            "row_count": 8,
            "row_width": 64,
            "row_stride": int(interleaved.shape[1]),
            "quantization": {
                "mode": "nvfp4",
                "bits": 4,
                "group_size": 16,
                "global_scale": float(gs.item()),
            },
        }
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        table = QuantizedMMapNGramEmbedding(manifest_path)
        got = table(np.array([[0, 3, 7]], dtype=np.int64))
        mx.eval(got)
        expected = ref[mx.array([[0, 3, 7]], dtype=mx.int32)]
        mx.eval(expected)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - expected.astype(mx.float32))).item()) == 0.0


# ---------------------------------------------------------------------------
# 8. omlx#6580: GDP snapshot slice rollback bit-exactness vs serial decode
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMistral5GDPSnapshotRollback:
    @pytest.mark.parametrize("accepted", [0, 1, 2, 3])
    def test_snapshot_rollback_matches_serial_decode_and_recompute(
        self, monkeypatch: pytest.MonkeyPatch, accepted: int
    ) -> None:
        mx = require_metal()
        from heylook_llm.models.mistral5.language import Mistral5LanguageModel

        cfg = _tiny_mistral5_config().text_config
        mx.random.seed(77)
        model = Mistral5LanguageModel(cfg)
        model.set_dtype(mx.bfloat16)
        model.eval()

        prompt = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
        block = mx.array([[6, 7, 8, 9]], dtype=mx.int32)
        followup = mx.array([[10]], dtype=mx.int32)
        keep = accepted + 1

        # 1. Serial single-token reference
        serial_cache = model.make_cache()
        _ = model(prompt, cache=serial_cache)
        for i in range(keep):
            _ = model(block[:, i : i + 1], cache=serial_cache)
        ref_out = model(followup, cache=serial_cache)
        mx.eval(ref_out.logits, *[c.state for c in serial_cache])

        # 2. Snapshot slice rollback (omlx#6580)
        monkeypatch.setenv("HEYLOOK_GDP_SNAPSHOT_ROLLBACK", "1")
        snap_cache = model.make_cache()
        _ = model(prompt, cache=snap_cache)
        _, _, snap_states = model.speculative_verify_hidden(block, snap_cache)
        assert len(snap_states) == 1 and snap_states[0][0] == "snapshot"
        model.rollback_speculative_cache(snap_cache, snap_states, accepted, block_size=4)
        snap_out = model(followup, cache=snap_cache)
        mx.eval(snap_out.logits, *[c.state for c in snap_cache])

        # Conv state and recurrent state must match serial decode bit-for-bit AND stay compact.
        assert tuple(snap_cache[0][0].shape) == tuple(serial_cache[0][0].shape)
        assert snap_cache[0][0].nbytes == snap_cache[0][0].size * snap_cache[0][0].dtype.size
        assert snap_cache[0][1].nbytes == snap_cache[0][1].size * snap_cache[0][1].dtype.size
        assert float(mx.max(mx.abs(snap_cache[0][0] - serial_cache[0][0])).item()) == 0.0
        assert float(mx.max(mx.abs(snap_cache[0][1] - serial_cache[0][1])).item()) == 0.0
        assert float(mx.max(mx.abs(snap_out.logits - ref_out.logits)).item()) == 0.0

        # 3. Recompute fallback off-switch (HEYLOOK_GDP_SNAPSHOT_ROLLBACK=0)
        monkeypatch.setenv("HEYLOOK_GDP_SNAPSHOT_ROLLBACK", "0")
        recomp_cache = model.make_cache()
        _ = model(prompt, cache=recomp_cache)
        _, _, recomp_states = model.speculative_verify_hidden(block, recomp_cache)
        assert len(recomp_states) == 1 and recomp_states[0][0] == "recompute"
        model.rollback_speculative_cache(recomp_cache, recomp_states, accepted, block_size=4)
        recomp_out = model(followup, cache=recomp_cache)
        mx.eval(recomp_out.logits)
        assert float(mx.max(mx.abs(recomp_out.logits - ref_out.logits)).item()) == 0.0


# ---------------------------------------------------------------------------
# 9. mlx-lm#2027/#2046/#2112: 4-bar tests for indexed_attention, QSA, SparseMQA
# ---------------------------------------------------------------------------


def _ref_indexed_attention_f32(mx, q, k, v, indices, scale):
    """Exact FP32 reference for indexed_attention over [H, L, D] and [KVH, N, D]."""
    heads, seq_len, dim = q.shape
    kv_heads = k.shape[0]
    gqa = heads // kv_heads
    n = k.shape[1]
    out_rows = []
    for qi in range(seq_len):
        idx = indices[qi]
        valid = (idx >= 0) & (idx < n)
        safe_idx = mx.where(valid, idx, 0)
        k_sel = k[:, safe_idx, :].astype(mx.float32)  # [KVH, K, D]
        v_sel = v[:, safe_idx, :].astype(mx.float32)
        k_exp = mx.repeat(k_sel, gqa, axis=0)
        v_exp = mx.repeat(v_sel, gqa, axis=0)
        q_row = q[:, qi : qi + 1, :].astype(mx.float32)  # [H, 1, D]
        scores = (q_row @ k_exp.swapaxes(-1, -2)) * scale  # [H, 1, K]
        scores = mx.where(valid[None, None, :], scores, -mx.inf)
        has_any = mx.any(valid)
        probs = mx.where(has_any, mx.softmax(scores, axis=-1), mx.zeros_like(scores))
        out_rows.append((probs @ v_exp).astype(q.dtype))
    return mx.concatenate(out_rows, axis=1)


@pytest.mark.unit
class TestFusedSparseAttention4Bar:
    @pytest.mark.parametrize(
        "heads, kv_heads, dim, dtype_name",
        [
            (16, 2, 256, "bfloat16"),  # Qwen4 GQA shape
            (32, 1, 128, "bfloat16"),  # Mistral 5 MQA shape
            (16, 2, 128, "float16"),   # FP16 coverage
        ],
    )
    def test_indexed_attention_ulp_parity_and_masked_edge_cases(
        self, heads: int, kv_heads: int, dim: int, dtype_name: str
    ) -> None:
        mx = require_metal()
        from heylook_llm.models._primitives.sparse_attention import indexed_attention

        dtype = getattr(mx, dtype_name)
        mx.random.seed(101)
        seq_len, kv_len, topk = 6, 300, 140  # non-multiple topk tests -1 padding!
        q = (mx.random.normal((heads, seq_len, dim), dtype=mx.float32) * 0.25).astype(dtype)
        k = (mx.random.normal((kv_heads, kv_len, dim), dtype=mx.float32) * 0.25).astype(dtype)
        v = (mx.random.normal((kv_heads, kv_len, dim), dtype=mx.float32) * 0.25).astype(dtype)

        # Row 0: normal picks; Row 1: mixed valid & -1; Row 2: ALL -1 (must yield zeros!)
        raw_idx = np.random.default_rng(7).integers(0, kv_len, size=(seq_len, topk), dtype=np.int32)
        raw_idx[1, 30:] = -1
        raw_idx[2, :] = -1
        indices = mx.array(raw_idx, dtype=mx.int32)
        scale = dim**-0.5

        got = indexed_attention(q, k, v, indices, scale)
        assert got is not None
        ref = _ref_indexed_attention_f32(mx, q, k, v, indices, scale)
        mx.eval(got, ref)

        assert float(mx.max(mx.abs(got[:, 2, :].astype(mx.float32))).item()) == 0.0
        tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
        max_diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert max_diff < tol, f"indexed_attention drift ({heads}/{kv_heads}/{dim}/{dtype_name}): {max_diff}"

    def test_qsa_sparse_attention_fused_vs_legacy_and_launch_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mx = require_metal()
        from heylook_llm.models._primitives import sparse_attention as sa_mod
        from heylook_llm.models.qwen4.qsa_kernel import qsa_sparse_attention

        mx.random.seed(202)
        q_heads, kv_heads, d_size = 16, 2, 256
        block_size, topk_blocks, key_len = 4, 8, 96

        launch_count = {"n": 0}
        orig_kernel_fn = sa_mod._indexed_attention_kernel

        def _counting_kernel(variant, separate_values):
            kern = orig_kernel_fn(variant, separate_values)

            def _wrapped(*args, **kwargs):
                launch_count["n"] += 1
                return kern(*args, **kwargs)

            return _wrapped

        monkeypatch.setattr(sa_mod, "_indexed_attention_kernel", _counting_kernel)

        for q_len, allow_decode, expect_fused_launches in ((24, False, 1), (1, True, 0)):
            q = (mx.random.normal((1, q_heads, q_len, d_size), dtype=mx.float32) * 0.2).astype(mx.bfloat16)
            k = (mx.random.normal((1, kv_heads, key_len, d_size), dtype=mx.float32) * 0.2).astype(mx.bfloat16)
            v = (mx.random.normal((1, kv_heads, key_len, d_size), dtype=mx.float32) * 0.2).astype(mx.bfloat16)

            q_ends_np = np.arange(key_len - q_len + 1, key_len + 1, dtype=np.int32)
            # Choose distinct complete blocks strictly < query_end // block_size
            rng = np.random.default_rng(33 + q_len)
            blocks_np = np.full((1, q_len, topk_blocks), -1, dtype=np.int32)
            for qi, q_end in enumerate(q_ends_np):
                n_complete = int(q_end) // block_size
                picked = rng.choice(n_complete, size=min(topk_blocks, n_complete), replace=False)
                blocks_np[0, qi, : len(picked)] = picked
            block_indices = mx.array(blocks_np, dtype=mx.int32)
            query_ends = mx.array(q_ends_np[None, :], dtype=mx.int32)
            scale = d_size**-0.5

            launch_count["n"] = 0
            monkeypatch.setenv("HEYLOOK_SPARSE_ATTN_KERNEL", "1")
            out_fused = qsa_sparse_attention(
                q, k, v, block_indices, query_ends,
                scale=scale, block_size=block_size, allow_sparse_decode=allow_decode,
            )
            assert launch_count["n"] == expect_fused_launches

            monkeypatch.setenv("HEYLOOK_SPARSE_ATTN_KERNEL", "0")
            out_legacy = qsa_sparse_attention(
                q, k, v, block_indices, query_ends,
                scale=scale, block_size=block_size, allow_sparse_decode=allow_decode,
            )
            mx.eval(out_fused, out_legacy)
            max_diff = float(
                mx.max(mx.abs(out_fused.astype(mx.float32) - out_legacy.astype(mx.float32))).item()
            )
            assert max_diff < 2e-2, f"QSA fused vs legacy drift (q_len={q_len}): {max_diff}"

    def test_dsa_blocked_topk_and_sparse_mqa_fused_verify_parity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mx = require_metal()
        from heylook_llm.models._primitives.caches import KVCache
        from heylook_llm.models._primitives.mxfp4 import ShortBlockExactLinear
        from heylook_llm.models._primitives.sparse_attention import (
            DSALightningIndexer,
            SparseMQAAttention,
        )

        mx.random.seed(55)
        # 1. Verify blocked_topk multi-block merge matches unblocked full scores
        indexer = DSALightningIndexer(hidden_size=64, n_heads=4, head_dim=32)
        indexer.set_dtype(mx.bfloat16)
        x_idx = mx.random.normal((1, 5, 64), dtype=mx.float32).astype(mx.bfloat16)
        k_idx = mx.random.normal((1, 1, 64, 32), dtype=mx.float32).astype(mx.bfloat16)
        visible = mx.arange(64)[None, None, :] <= mx.arange(59, 64)[None, :, None]

        full_scores = mx.where(visible, indexer(x_idx, k_idx), -mx.inf)
        blocked_ids, blocked_valid = indexer.blocked_topk(
            x_idx, k_idx, topk=12, visible=visible, block=16
        )
        mx.eval(full_scores, blocked_ids, blocked_valid)
        for qi in range(5):
            ref_top = set(np.argsort(-np.asarray(full_scores[0, qi]))[:12].tolist())
            got_top = set(np.asarray(blocked_ids[0, qi]).tolist())
            assert got_top == ref_top
            assert bool(np.all(np.asarray(blocked_valid[0, qi])))

        # 2. Verify SparseMQAAttention fused kernel matches gather fallback & keeps diff==0.0 verify parity
        attn = SparseMQAAttention(
            hidden_size=64,
            num_attention_heads=16,
            head_dim=64,
            dsa={
                "topk": 16,
                "n_heads": 4,
                "head_dim": 32,
                "norm_eps": 1e-6,
                "fp8_indexer": False,
                "fp8_kv_cache": False,
            },
            linear_cls=ShortBlockExactLinear,
        )
        attn.set_dtype(mx.bfloat16)
        attn.eval()

        prompt = mx.random.normal((1, 24, 64), dtype=mx.float32).astype(mx.bfloat16)
        block = mx.random.normal((1, 4, 64), dtype=mx.float32).astype(mx.bfloat16)

        monkeypatch.setenv("HEYLOOK_SPARSE_ATTN_KERNEL", "1")
        c_fused = KVCache()
        y_prefill_fused = attn(prompt, c_fused)
        y_block_fused = attn(block, c_fused)

        c_step_fused = KVCache()
        _ = attn(prompt, c_step_fused)
        y_steps_fused = mx.concatenate(
            [attn(block[:, i : i + 1], c_step_fused) for i in range(4)], axis=1
        )

        monkeypatch.setenv("HEYLOOK_SPARSE_ATTN_KERNEL", "0")
        c_gather = KVCache()
        y_prefill_gather = attn(prompt, c_gather)
        y_block_gather = attn(block, c_gather)
        mx.eval(y_prefill_fused, y_block_fused, y_steps_fused, y_prefill_gather, y_block_gather)

        verify_diff = float(
            mx.max(mx.abs(y_block_fused.astype(mx.float32) - y_steps_fused.astype(mx.float32))).item()
        )
        assert verify_diff == 0.0, f"SparseMQAAttention fused verify != step decode: {verify_diff}"

        prefill_diff = float(
            mx.max(mx.abs(y_prefill_fused.astype(mx.float32) - y_prefill_gather.astype(mx.float32))).item()
        )
        block_diff = float(
            mx.max(mx.abs(y_block_fused.astype(mx.float32) - y_block_gather.astype(mx.float32))).item()
        )
        assert prefill_diff < 2e-2, f"SparseMQAAttention prefill fused vs gather drift: {prefill_diff}"
        assert block_diff < 2e-2, f"SparseMQAAttention block fused vs gather drift: {block_diff}"

    def test_qsa_paired_query_heads_and_quantized_kv_gather_dequant(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        mx = require_metal()
        from heylook_llm.models.qwen4 import qsa_kernel as qk

        mx.random.seed(303)
        # 1. Paired-head QSA kernel (HEADS_PER_TG=2 at d=128/1024t and d=256/512t)
        #    matches single-head (HEYLOOK_QWEN4_QSA_PAIRED=0) bit-identically across B=1 and B=2!
        monkeypatch.setenv("HEYLOOK_SPARSE_ATTN_KERNEL", "0")
        for batch in (1, 2):
            for d_size in (128, 256):
                q_heads, kv_heads, q_len, key_len = 8, 2, 6, 64
                block_size, topk_blocks = 4, 4
                q = (mx.random.normal((batch, q_heads, q_len, d_size)) * 0.2).astype(mx.bfloat16)
                k = (mx.random.normal((batch, kv_heads, key_len, d_size)) * 0.2).astype(mx.bfloat16)
                v = (mx.random.normal((batch, kv_heads, key_len, d_size)) * 0.2).astype(mx.bfloat16)
                q_ends = mx.broadcast_to(
                    mx.arange(key_len - q_len + 1, key_len + 1, dtype=mx.int32)[None, :],
                    (batch, q_len),
                )
                blocks = mx.broadcast_to(
                    mx.array([[0, 2, 4, 6]], dtype=mx.int32)[:, None, :],
                    (batch, q_len, topk_blocks),
                )

                monkeypatch.setenv("HEYLOOK_QWEN4_QSA_PAIRED", "1")
                out_paired = qk.qsa_sparse_attention(
                    q, k, v, blocks, q_ends, scale=d_size**-0.5, block_size=block_size
                )
                monkeypatch.setenv("HEYLOOK_QWEN4_QSA_PAIRED", "0")
                out_single = qk.qsa_sparse_attention(
                    q, k, v, blocks, q_ends, scale=d_size**-0.5, block_size=block_size
                )
                mx.eval(out_paired, out_single)
                assert mx.array_equal(out_paired, out_single).item(), (batch, d_size)
        monkeypatch.delenv("HEYLOOK_QWEN4_QSA_PAIRED", raising=False)
        monkeypatch.delenv("HEYLOOK_SPARSE_ATTN_KERNEL", raising=False)

        # 2. 1-pass 4-bit and 8-bit group_size=64 gather-dequant matches take_along_axis + dequantize
        #    even on non-contiguous sliced KV buffers, and drives dispatch_qsa_attention on quantized caches!
        for bits in (4, 8):
            d_size = 256
            kv_heads, q_heads, key_len, cap_len = 2, 8, 96, 128
            raw_k = (mx.random.normal((1, kv_heads, cap_len, d_size)) * 0.25).astype(mx.bfloat16)
            raw_v = (mx.random.normal((1, kv_heads, cap_len, d_size)) * 0.25).astype(mx.bfloat16)
            kw_full, ks_full, kb_full = mx.quantize(raw_k, group_size=64, bits=bits, mode="affine")
            vw_full, vs_full, vb_full = mx.quantize(raw_v, group_size=64, bits=bits, mode="affine")
            # Slice to key_len < cap_len to exercise strided / pre-allocated QuantizedKVCache views.
            k_tuple = (kw_full[:, :, :key_len, :], ks_full[:, :, :key_len, :], kb_full[:, :, :key_len, :])
            v_tuple = (vw_full[:, :, :key_len, :], vs_full[:, :, :key_len, :], vb_full[:, :, :key_len, :])
            idx_3d = mx.array([[[0, 7, 19, 63], [3, 12, 44, 95]]], dtype=mx.int32)

            monkeypatch.setenv("HEYLOOK_QWEN4_QSA_QUANT_GATHER", "1")
            got_rows = qk.gather_dequant_affine_kv_rows(
                k_tuple, idx_3d, bits=bits, group_size=64, out_dtype=mx.bfloat16
            )
            monkeypatch.setenv("HEYLOOK_QWEN4_QSA_QUANT_GATHER", "0")
            ref_rows = qk.gather_dequant_affine_kv_rows(
                k_tuple, idx_3d, bits=bits, group_size=64, out_dtype=mx.bfloat16
            )
            mx.eval(got_rows, ref_rows)
            assert got_rows.shape == (1, 2, kv_heads, 4, d_size)
            assert mx.array_equal(got_rows, ref_rows).item(), f"gather_dequant {bits}-bit mismatch"
            monkeypatch.delenv("HEYLOOK_QWEN4_QSA_QUANT_GATHER", raising=False)

            # End-to-end dispatch_qsa_attention with quantized KV tuple vs dequantized reference
            q_step = (mx.random.normal((1, q_heads, 2, d_size)) * 0.2).astype(mx.bfloat16)
            blocks = mx.array([[[1, 3, 5, 7], [2, 4, 6, 8]]], dtype=mx.int32)
            q_ends = mx.array([[95, 96]], dtype=mx.int32)
            q_cache = SimpleNamespace(bits=bits, group_size=64, mode="affine")

            def _should_not_build_dense_mask():
                raise AssertionError("Quantized QSA dispatch fell back to dense mask_factory")

            out_q = qk.dispatch_qsa_attention(
                q_step,
                k_tuple,
                v_tuple,
                blocks,
                q_ends,
                cache=q_cache,
                scale=d_size**-0.5,
                block_size=4,
                causal=True,
                mask=None,
                mask_factory=_should_not_build_dense_mask,
                allow_sparse_decode=True,
            )
            k_deq = mx.dequantize(*k_tuple, group_size=64, bits=bits, mode="affine").astype(mx.bfloat16)
            v_deq = mx.dequantize(*v_tuple, group_size=64, bits=bits, mode="affine").astype(mx.bfloat16)
            out_ref = qk.qsa_sparse_attention(
                q_step,
                k_deq,
                v_deq,
                blocks,
                q_ends,
                scale=d_size**-0.5,
                block_size=4,
                allow_sparse_decode=True,
            )
            mx.eval(out_q, out_ref)
            diff = float(mx.max(mx.abs(out_q.astype(mx.float32) - out_ref.astype(mx.float32))).item())
            assert diff < 1e-2, f"Quantized QSA dispatch {bits}-bit drift: {diff}"
