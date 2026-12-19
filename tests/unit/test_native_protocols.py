"""Unit tests for Wave B2 native protocols and declarative model registry."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from heylook_llm.models import (
    NATIVE_DRAFTER_KIND_BY_MODEL_TYPE,
    NATIVE_DRAFTER_SPECS,
    NATIVE_MODEL_SPECS,
    NATIVE_MODEL_TYPES,
    NATIVE_MODEL_TYPE_ALIASES,
    NATIVE_TEXT_MODEL_TYPES,
    NATIVE_VLM_MODEL_TYPES,
    get_native_drafter_spec,
    get_native_model_spec,
)
from heylook_llm.models._primitives.protocol import (
    DFlashTargetProtocol,
    ModelRuntimeCapabilities,
    NativeDFlashDrafterProtocol,
    NativeLanguageModelProtocol,
    NativeMTPDrafterProtocol,
    NativeVLMProtocol,
    PrefixCacheableLayerProtocol,
    StatefulMTPDrafterProtocol,
    VisionCacheItem,
    VisionFeatureEncoderProtocol,
    is_native_drafter,
    is_native_model,
    model_runtime_capabilities,
    native_model_type,
)
from helpers.metal import require_metal


@pytest.mark.unit
def test_declarative_registry_specs_and_derived_collections():
    families = {spec.family for spec in NATIVE_MODEL_SPECS}
    assert families == {"gemma4", "qwen3_5", "qwen4", "mistral5", "muse_glimmer"}
    assert NATIVE_VLM_MODEL_TYPES == frozenset(
        mt for spec in NATIVE_MODEL_SPECS for mt in spec.vlm_types
    )
    assert NATIVE_TEXT_MODEL_TYPES == frozenset(
        mt for spec in NATIVE_MODEL_SPECS for mt in spec.text_types
    )
    assert NATIVE_MODEL_TYPE_ALIASES == {
        alias: target for spec in NATIVE_MODEL_SPECS for alias, target in spec.aliases
    }
    assert NATIVE_MODEL_TYPES == (
        NATIVE_VLM_MODEL_TYPES | NATIVE_TEXT_MODEL_TYPES | frozenset(NATIVE_MODEL_TYPE_ALIASES)
    )
    assert NATIVE_DRAFTER_KIND_BY_MODEL_TYPE == {
        mt: spec.kind for spec in NATIVE_DRAFTER_SPECS for mt in spec.model_types
    }
    assert get_native_model_spec("nemochonk").family == "mistral5"
    assert get_native_model_spec("qwen4_exp_text").family == "qwen4"
    assert get_native_model_spec("unknown_arch") is None
    assert get_native_drafter_spec("NEMOCHONK_MTP").kind == "mtp"
    assert get_native_drafter_spec("dflash2").kind == "dflash"
    assert get_native_drafter_spec("missing") is None


@pytest.mark.unit
def test_registry_import_does_not_import_mlx():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import heylook_llm.models.registry; assert 'mlx' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


@pytest.mark.unit
def test_runtime_capabilities_and_identity_helpers():
    declared = ModelRuntimeCapabilities(
        prefers_buffered_rotating=True,
        uses_sdpa_window_size=True,
        supports_dflash_verify=True,
    )
    native_obj = SimpleNamespace(
        is_native_model=True,
        native_model_type="muse_glimmer",
        runtime_capabilities=declared,
    )
    assert is_native_model(native_obj) is True
    assert native_model_type(native_obj) == "muse_glimmer"
    assert is_native_drafter(native_obj) is False
    assert model_runtime_capabilities(native_obj) is declared

    legacy_obj = SimpleNamespace(
        _heylook_native_model=True,
        _heylook_native_model_type="qwen4_moe",
        _heylook_native_drafter=True,
        _heylook_qwen4_suffix_embed=True,
        _heylook_supports_cached_image_features=True,
        _heylook_verify_dflash=lambda *a, **kw: None,
        shared_kv_from_cache=lambda _c: {},
    )
    assert is_native_model(legacy_obj) is True
    assert native_model_type(legacy_obj) == "qwen4_moe"
    assert is_native_drafter(legacy_obj) is True
    caps = model_runtime_capabilities(legacy_obj)
    assert caps.supports_mrope_suffix_embed is True
    assert caps.supports_cached_image_features is True
    assert caps.supports_dflash_verify is True
    assert caps.supports_shared_kv_drafter is True
    assert caps.prefers_buffered_rotating is False


@pytest.mark.unit
def test_b1_runner_layout_probe_does_not_mutate_lm_and_detects_span_safe():
    require_metal()
    from heylook_llm.providers.common import b1_runner

    class _FakeCache:
        def supports_prefix_snapshot(self) -> bool:
            return True

        def is_recurrent_cache(self) -> bool:
            return False

    class _FakeLM:
        def make_cache(self):
            return [_FakeCache()]

        def chunked_prefill_policy(self, *, span_safe_chunking: bool = False):
            return span_safe_chunking

    lm = _FakeLM()
    model = SimpleNamespace(language_model=lm)
    assert b1_runner.model_prefix_cache_supported(model) is True
    assert b1_runner.model_has_recurrent_cache(model) is False
    assert not hasattr(lm, "_heylook_b1_layout_ok")
    assert not hasattr(lm, "_heylook_b1_has_recurrent")
    assert b1_runner._chunk_policy_accepts_span_safe(lm.chunked_prefill_policy) is True
    assert b1_runner._chunk_policy_accepts_span_safe(lambda **kw: True) is True
    assert b1_runner._chunk_policy_accepts_span_safe(lambda prefill_kwargs=None: True) is False


@pytest.mark.unit
def test_prefix_cache_native_protocol_without_mlx_vlm_adapter():
    mx = require_metal()
    from heylook_llm.models._primitives.caches import (
        ArraysCache,
        BufferedRotatingKVCache,
        CacheList,
        KVCache,
        QSAKVCache,
        QuantizedKVCache,
        RotatingKVCache,
    )
    from heylook_llm.providers.common import b1_runner, mlx_vlm_adapter, prefix_cache

    kv = KVCache()
    qkv = QuantizedKVCache()
    qsa = QSAKVCache()
    rot = RotatingKVCache(max_size=8, keep=0)
    buf = BufferedRotatingKVCache(max_size=8, keep=0, buffer_size=4)
    arr = ArraysCache(2)
    clist = CacheList(KVCache(), RotatingKVCache(max_size=8, keep=0))

    for obj in (kv, qkv, qsa, rot, buf, arr, clist):
        assert isinstance(obj, PrefixCacheableLayerProtocol)

    assert qkv.supports_prefix_snapshot() is False
    assert prefix_cache.cache_layout_supported([kv, qsa, rot, buf, arr, clist]) is True
    assert prefix_cache.cache_has_recurrent([kv, qsa, rot, buf]) is False
    assert prefix_cache.cache_has_recurrent([kv, arr]) is True

    k = mx.ones((1, 2, 6, 4), dtype=mx.float16)
    v = mx.ones((1, 2, 6, 4), dtype=mx.float16)
    kv.update_and_fetch(k, v)
    rot.update_and_fetch(k, v)
    buf.update_and_fetch(k, v)
    qsa.update_and_fetch(k, v)
    mx.eval(kv.keys, rot.keys, buf.keys, qsa.keys)

    def _boom(*_a, **_kw):
        raise AssertionError("mlx_vlm_adapter.cache_classes must not be called for native caches")

    with patch.object(mlx_vlm_adapter, "cache_classes", _boom):
        assert prefix_cache.cache_layout_supported([kv, qsa, rot, buf]) is True
        assert prefix_cache.cache_has_recurrent([kv, qsa, rot, buf]) is False
        store = prefix_cache.PrefixCacheStore(max_entries=4, memory_max_bytes=64 * 1024 * 1024)
        tokens = [1, 2, 3, 4, 5, 6]
        assert store.store(tokens, [kv, rot, buf, qsa]) is True
        lookup = store.lookup_full(tokens, use_buffered_rotating=True, buffer_size=8)
        assert lookup.matched_tokens == 5
        assert lookup.layers is not None
        assert isinstance(lookup.layers[1], BufferedRotatingKVCache)
        assert lookup.layers[1].buffer_size == 8

        captured: dict[int, Any] = {}
        assert prefix_cache.capture_rotating_fallbacks_before_evict(
            [kv, rot, buf], target_len=6, incoming=4, captured=captured
        ) in (True, False)
        assert 1 in captured

        b1_runner._ensure_buffered_rotating_caches([rot, buf], 16)
        assert isinstance(buf, BufferedRotatingKVCache)
        assert buf.buffer_size == 16
        assert b1_runner._min_rotating_window([kv, rot]) == 8
        assert b1_runner._uniform_cache_offset([kv, rot, buf]) == 6


@pytest.mark.unit
def test_native_models_and_drafters_conform_to_protocols():
    mx = require_metal()
    from heylook_llm.models.gemma4 import (
        Gemma4ModelConfig,
        Gemma4ModelWrapper,
    )
    from heylook_llm.models.gemma4.assistant import (
        Gemma4AssistantConfig,
        Gemma4AssistantDraftModel,
    )
    from heylook_llm.models.mistral5 import (
        Mistral5ModelConfig,
        Mistral5ModelWrapper,
    )
    from heylook_llm.models.mistral5.mtp import (
        Mistral5MTPConfig,
        Mistral5MTPDraftModel,
    )
    from heylook_llm.models.muse_glimmer import (
        MuseGlimmerModelConfig,
        MuseGlimmerModelWrapper,
    )
    from heylook_llm.models.qwen3_5 import (
        Qwen3_5ModelConfig,
        Qwen3_5ModelWrapper,
    )
    from heylook_llm.models.qwen3_5.mtp import (
        Qwen3_5MTPConfig,
        Qwen3_5MTPDraftModel,
    )
    from heylook_llm.models.qwen4 import (
        Qwen4ModelConfig,
        Qwen4ModelWrapper,
    )
    from heylook_llm.models.qwen4.mtp import (
        Qwen4ExpMTPConfig,
        Qwen4ExpMTPDraftModel,
    )

    g4 = Gemma4ModelWrapper(
        Gemma4ModelConfig.from_dict(
            {
                "text_config": {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "vocab_size": 64,
                    "sliding_window": 4,
                    "num_kv_shared_layers": 0,
                    "layer_types": ["sliding_attention", "full_attention"],
                },
                "vision_config": {
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "patch_size": 2,
                    "pooling_kernel_size": 1,
                },
            }
        )
    )
    q35 = Qwen3_5ModelWrapper(
        Qwen3_5ModelConfig.from_dict(
            {
                "text_config": {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "vocab_size": 64,
                    "layer_types": ["full_attention", "full_attention"],
                },
                "vision_config": {
                    "depth": 1,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_heads": 2,
                    "in_channels": 3,
                    "patch_size": 2,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 1,
                    "out_hidden_size": 32,
                },
            }
        )
    )
    q4 = Qwen4ModelWrapper(
        Qwen4ModelConfig.from_dict(
            {
                "text_config": {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "vocab_size": 64,
                    "num_experts": 2,
                    "num_experts_per_tok": 1,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                    "layer_types": ["full_attention", "full_attention"],
                },
                "vision_config": {
                    "depth": 1,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_heads": 2,
                    "in_channels": 3,
                    "patch_size": 2,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 1,
                    "out_hidden_size": 32,
                },
            }
        )
    )
    m5_params = {
        "dim": 128,
        "hidden_dim": 128,
        "n_layers": 6,
        "n_heads": 4,
        "n_kv_heads": 1,
        "head_dim": 32,
        "vocab_size": 1256,
        "norm_eps": 1e-5,
        "max_position_embeddings": 1048576,
        "squared_relu_tanh_clamp_scale": 16.0,
        "hybrid_layer_pattern": "M-ME*E",
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "num_householder": 3,
            "conv_kernel_size": 4,
            "decay": {"lower_bound": -10.0},
        },
        "dsa": {
            "topk": 6,
            "n_heads": 2,
            "head_dim": 32,
            "norm_eps": 1e-6,
            "fp8_indexer": False,
            "fp8_kv_cache": False,
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_latent_dim": 64,
            "expert_hidden_dim": 64,
            "routed_scale": 1.0,
            "router_bias_space": "score",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
        "vision_encoder": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "patch_size": 16,
            "image_size": 64,
            "num_channels": 3,
            "rope_theta": 10000.0,
        },
    }
    m5_cfg = Mistral5ModelConfig.from_dict(m5_params)
    m5 = Mistral5ModelWrapper(m5_cfg)
    m5_skip = Mistral5ModelWrapper(m5_cfg, skip_vision=True)
    mg = MuseGlimmerModelWrapper(
        MuseGlimmerModelConfig.from_dict(
            {
                "text_config": {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "vocab_size": 64,
                    "sliding_window": 4,
                    "num_kv_shared_layers": 0,
                    "layer_types": ["sliding_attention", "full_attention"],
                },
                "vision_config": {
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "head_dim": 8,
                    "patch_size": 2,
                    "num_channels": 3,
                    "merge_size": 2,
                },
            }
        )
    )

    for wrapper in (g4, q35, q4, m5, mg):
        assert isinstance(wrapper, NativeVLMProtocol)
        assert hasattr(wrapper, "language_model")
        assert isinstance(wrapper, VisionFeatureEncoderProtocol)
        assert isinstance(wrapper.language_model, NativeLanguageModelProtocol)
        assert hasattr(wrapper.language_model, "model")
        assert is_native_model(wrapper) is True
        assert is_native_model(wrapper.language_model) is True
        assert wrapper.supports_cached_image_features is True

    assert m5_skip.supports_cached_image_features is False
    assert (
        m5_skip.plan_vision_cache_items(
            {"pixel_values": mx.zeros((1, 3, 16, 16))}, per_image_keys=("k1",)
        )
        is None
    )
    assert isinstance(q4.language_model, DFlashTargetProtocol)
    assert isinstance(mg.language_model, DFlashTargetProtocol)
    assert q4.language_model._heylook_verify_dflash == q4.language_model.verify_dflash
    assert mg.language_model._heylook_verify_dflash == mg.language_model.verify_dflash

    assert model_runtime_capabilities(g4.language_model).prefers_buffered_rotating is True
    assert model_runtime_capabilities(q35.language_model).supports_mrope_suffix_embed is True
    assert model_runtime_capabilities(q4.language_model).supports_mrope_suffix_embed is True
    assert model_runtime_capabilities(q4.language_model).supports_dflash_verify is True
    assert model_runtime_capabilities(mg.language_model).supports_dflash_verify is True
    assert model_runtime_capabilities(mg.language_model).prefers_buffered_rotating is True

    g4_asst = Gemma4AssistantDraftModel(
        Gemma4AssistantConfig.from_dict(
            {
                "text_config": {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "vocab_size": 64,
                    "sliding_window": 4,
                    "num_kv_shared_layers": 0,
                    "layer_types": ["sliding_attention"],
                }
            }
        )
    )
    assert isinstance(g4_asst, NativeMTPDrafterProtocol)
    assert is_native_drafter(g4_asst) is True
    sw = {
        "sliding_attention": (
            mx.zeros((1, 2, 4, 8)),
            mx.zeros((1, 2, 4, 8)),
        )
    }
    trimmed = g4_asst.prepare_shared_kv(sw, position=6)
    assert int(trimmed["sliding_attention"][0].shape[2]) == 3

    for drafter in (
        Qwen3_5MTPDraftModel(
            Qwen3_5MTPConfig.from_dict(
                {
                    "text_config": {
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 8,
                        "vocab_size": 64,
                        "layer_types": ["full_attention"],
                    }
                }
            )
        ),
        Qwen4ExpMTPDraftModel(
            Qwen4ExpMTPConfig.from_dict(
                {
                    "text_config": {
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 8,
                        "vocab_size": 64,
                        "layer_types": ["full_attention"],
                    }
                }
            )
        ),
        Mistral5MTPDraftModel(
            Mistral5MTPConfig.from_dict(m5_params)
        ),
    ):
        assert isinstance(drafter, NativeMTPDrafterProtocol)
        assert isinstance(drafter, StatefulMTPDrafterProtocol)
        assert is_native_drafter(drafter) is True
        assert drafter.restore_draft_cache(None, 0) is True
        assert drafter.restore_draft_cache(None, 1) is False
        assert drafter.snapshot_cache_state(None) == {}


@pytest.mark.unit
def test_protocol_vision_feature_cache_miss_hit_and_prefix_skip():
    mx = require_metal()
    from heylook_llm.providers.common.vision_feature_cache import (
        VisionFeatureCache,
        prepare_per_image_vision_features,
    )

    calls: list[str] = []

    class _FakeProtocolVLM:
        supports_cached_image_features = True
        vision_hidden_size = 8
        vision_feature_dtype = mx.float32

        def plan_vision_cache_items(
            self,
            raw_inputs,
            *,
            per_image_keys=(),
            per_video_keys=(),
            image_spans=(),
            video_spans=(),
        ):
            del raw_inputs, per_video_keys, video_spans
            return [
                VisionCacheItem(
                    sort_pos=image_spans[i][0] if image_spans else i,
                    cache_key=f"fake_img:{k}",
                    expected_tokens=2,
                    span=image_spans[i] if image_spans else None,
                    payload=(i, k),
                )
                for i, k in enumerate(per_image_keys)
            ]

        def encode_vision_item(self, payload):
            idx, key = payload
            calls.append(key)
            return mx.full((2, 8), float(idx + 1), dtype=mx.float32)

        def assemble_vision_features(self, items):
            return mx.concatenate(list(items), axis=0)

    model = _FakeProtocolVLM()
    cache = VisionFeatureCache(max_entries=8, max_bytes=1024 * 1024)
    raw = {"pixel_values": mx.zeros((2, 4))}

    feat1, hits1, total1 = prepare_per_image_vision_features(
        model,
        raw,
        vision_cache=cache,
        per_image_keys=("k1", "k2"),
        image_spans=((0, 2), (4, 6)),
    )
    assert total1 == 2 and hits1 == 0 and calls == ["k1", "k2"]
    assert feat1.shape == (4, 8)

    bd: dict[str, int] = {}
    feat2, hits2, total2 = prepare_per_image_vision_features(
        model,
        raw,
        vision_cache=cache,
        per_image_keys=("k1", "k3"),
        image_spans=((0, 2), (4, 6)),
        cached_prefix_len=3,
        breakdown=bd,
    )
    assert total2 == 2 and hits2 == 1 and bd["feature_hits"] == 1 and bd["prefix_skipped"] == 0
    assert calls == ["k1", "k2", "k3"]
    assert feat2.shape == (4, 8)

    bd_skip: dict[str, int] = {}
    feat3, hits3, total3 = prepare_per_image_vision_features(
        model,
        raw,
        vision_cache=cache,
        per_image_keys=("k4", "k3"),
        image_spans=((0, 2), (4, 6)),
        cached_prefix_len=3,
        breakdown=bd_skip,
    )
    assert total3 == 2 and hits3 == 2
    assert bd_skip["prefix_skipped"] == 1 and bd_skip["feature_hits"] == 1
    assert calls == ["k1", "k2", "k3"]
    assert mx.allclose(feat3[:2], mx.zeros((2, 8))).item()


@pytest.mark.unit
def test_dflash_protocol_conv_parity_and_dspark():
    mx = require_metal()
    from heylook_llm.models._primitives.dflash import (
        DFlash2Config,
        DFlash2DraftModel,
        DFlashConfig,
        DFlashDraftModel,
    )
    from heylook_llm.models.gemma4.dspark import (
        Gemma4DSparkConfig,
        Gemma4DSparkDraftModel,
    )
    from heylook_llm.providers.common import dflash_runtime

    d1 = DFlashDraftModel(
        DFlashConfig.from_dict(
            {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": 64,
                "target_layer_ids": [0],
                "num_target_layers": 1,
                "layer_types": ["full_attention"],
            }
        )
    )
    d2 = DFlash2DraftModel(
        DFlash2Config.from_dict(
            {
                "model_type": "qwen3",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": 64,
                "conv_kernel_size": 2,
                "conv_group_size": 8,
                "selector_rank": 4,
                "selector_top_k": 4,
                "dflash_config": {
                    "target_layer_ids": [0],
                    "num_target_layers": 1,
                    "block_size": 4,
                    "mask_token_id": 1,
                    "use_swa": True,
                },
                "sliding_window": 8,
            }
        )
    )
    ds = Gemma4DSparkDraftModel(
        Gemma4DSparkConfig.from_dict(
            {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": 64,
                "draft_vocab_size": 64,
                "block_size": 4,
                "mask_token_id": 1,
                "markov_rank": 4,
                "target_layer_ids": [0],
                "num_target_layers": 1,
                "layer_types": ["full_attention"],
            }
        )
    )
    for drafter in (d1, d2, ds):
        assert isinstance(drafter, NativeDFlashDrafterProtocol)
        assert is_native_drafter(drafter) is True
        drafter.embed_tokens = lambda ids: mx.ones((*ids.shape, 32), dtype=mx.float32) * 0.1
        caches = dflash_runtime._make_chronological_dflash_cache(drafter)
        inp = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
        out_ref = drafter.draft_block_hidden(inp, caches, use_conv_kernel=False)
        out_rt = dflash_runtime._dflash_draft_hidden(
            drafter, inp, caches, use_conv_kernel=True
        )
        mx.eval(out_ref, out_rt)
        assert mx.allclose(out_ref, out_rt, atol=1e-4, rtol=1e-4).item()
