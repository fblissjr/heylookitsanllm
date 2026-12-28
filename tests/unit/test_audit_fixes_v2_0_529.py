"""Regression tests for the v2.0.529 upstream MLX / coderef audit fixes.

CPU-only tests never import ``mlx`` at module import time; Metal tests use
``helpers.metal.require_metal`` so sandboxed pytest runs cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from helpers.metal import require_metal


@pytest.mark.unit
def test_mistral5_template_cpu_only_and_semantics():
    import sys

    from jinja2 import Environment

    from heylook_llm.models.mistral5.template import MISTRAL5_CHAT_TEMPLATE
    from heylook_llm.thinking_controls import detect as detect_thinking_controls

    assert "mlx" not in sys.modules or sys.modules.get("mlx") is not None
    env = Environment()
    tmpl = env.from_string(MISTRAL5_CHAT_TEMPLATE)

    # Empty messages must not raise UndefinedError.
    empty = tmpl.render(messages=[], bos_token="<s>", eos_token="</s>")
    assert '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]' in empty

    # enable_thinking=False maps to trained level 'low'.
    low = tmpl.render(
        messages=[{"role": "user", "content": "hi"}],
        bos_token="<s>",
        eos_token="</s>",
        enable_thinking=False,
    )
    assert '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]' in low

    # Mid-conversation system, thinking content part, and continue_final_message.
    mid = tmpl.render(
        messages=[
            {"role": "system", "content": "sys1"},
            {"role": "user", "content": "u1"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "r1"},
                    {"type": "text", "text": "a1"},
                ],
            },
            {"role": "system", "content": "sys2"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "partial"},
        ],
        bos_token="<s>",
        eos_token="</s>",
        continue_final_message=True,
    )
    assert "[SYSTEM_PROMPT]sys1[/SYSTEM_PROMPT]" in mid
    assert "[SYSTEM_PROMPT]sys2[/SYSTEM_PROMPT]" in mid
    assert "[THINK]r1[/THINK]a1</s>" in mid
    assert mid.endswith("partial")

    controls = detect_thinking_controls(MISTRAL5_CHAT_TEMPLATE)
    assert controls is not None and controls["depth"] is not None
    assert set(controls["depth"]["values"]) == {"low", "high", "max"}
    assert controls["depth"]["default"] == "high"
    assert controls["depth"]["unknown"] == "raises"


@pytest.mark.unit
def test_processor_forwards_add_special_tokens_and_accepts_tokenize():
    from heylook_llm.models._primitives.processor import (
        apply_chat_template,
        process_inputs,
    )

    seen: dict = {}

    def _var_kw_processor(text=None, images=None, padding=True, return_tensors="mlx", **kwargs):
        seen.update(kwargs)
        return {"input_ids": [1, 2]}

    process_inputs(
        _var_kw_processor,
        prompts="hi",
        images=["img"],
        add_special_tokens=False,
    )
    assert seen["add_special_tokens"] is False

    tok_seen: dict = {}

    class _FakeTok:
        chat_template = "{{ messages[0].content }}"

        def apply_chat_template(self, messages, **kwargs):
            tok_seen.update(kwargs)
            return messages[0]["content"]

    out = apply_chat_template(
        _FakeTok(),
        {"model_type": "gemma4"},
        "hello",
        tokenize=False,
    )
    assert out[0]["text"] == "hello"
    assert tok_seen["tokenize"] is False


@pytest.mark.unit
def test_resolve_loader_backend_does_not_misclassify_unknown_when_mlx_lm_present():
    from heylook_llm.models import registry

    with (
        patch.object(registry, "_mlx_lm_available", return_value=True),
        patch.object(registry, "_checkpoint_has_vision_config", return_value=False),
        patch.object(registry, "_mlx_lm_supports_model_type", return_value=False),
    ):
        assert registry.resolve_loader_backend("", model_type="not_a_real_arch") == (
            "unsupported",
            "not_a_real_arch",
        )
        assert registry.resolve_loader_backend("", model_type=None) == (
            "unsupported",
            None,
        )


@pytest.mark.unit
def test_tool_parsers_upstream_fixes_and_derived_registry():
    from heylook_llm.tool_calling import _TEMPLATE_TOOL_SPECS, tool_preserve_tokens
    from heylook_llm.tool_parsers.extractor import process_tool_calls
    from heylook_llm.tool_parsers.parsers import (
        deepseek_v4,
        mistral,
        pythonic,
        qwen3_coder,
    )
    from heylook_llm.tool_parsers.registry import SPECS

    # Single source of truth: every registry spec name is present in _TEMPLATE_TOOL_SPECS.
    spec_names = [s.name for s in SPECS]
    tc_names = [name for name, _ in _TEMPLATE_TOOL_SPECS]
    for name in spec_names:
        assert name in tc_names
    assert tc_names.index("qwen4") < tc_names.index("qwen3_coder")
    assert "]<]minimax[>[</tool_call>" in tool_preserve_tokens("minimax_m3")

    # Mistral multi-call + hyphenated tool names via raw_decode.
    m_calls = mistral.parse_tool_call(
        'my-tool[ARGS]{"a": 1}other-tool[ARGS]{"b": "x"}'
    )
    assert isinstance(m_calls, list) and len(m_calls) == 2
    assert m_calls[0] == {"name": "my-tool", "arguments": {"a": 1}}
    assert m_calls[1] == {"name": "other-tool", "arguments": {"b": "x"}}

    # Pythonic <|tool_list_start|> markers + dotted names + JSON literals.
    p_call = pythonic.parse_tool_call(
        '<|tool_list_start|>[ns.fetch(ok=true, empty=null, count=2)]<|tool_list_end|>'
    )
    assert p_call == {
        "name": "ns.fetch",
        "arguments": {"ok": True, "empty": None, "count": 2},
    }

    # qwen3_coder float-to-int exactness + unescaped newline JSON with strict=False.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {
                    "properties": {
                        "n": {"type": "integer"},
                        "obj": {"type": "object"},
                    }
                },
            },
        }
    ]
    q_call = qwen3_coder.parse_tool_call(
        '<function=f>\n<parameter=n>3.0</parameter>\n'
        '<parameter=obj>{"msg": "line1\nline2"}</parameter>\n</function>',
        tools=tools,
    )
    assert q_call["arguments"]["n"] == 3
    assert q_call["arguments"]["obj"] == {"msg": "line1\nline2"}

    # deepseek_v4 strips framing newlines and falls back to ast.literal_eval.
    d_calls = deepseek_v4.parse_tool_call(
        '<｜DSML｜invoke name="calc">\n'
        '<｜DSML｜parameter name="x">\n(1, 2)\n</｜DSML｜parameter>\n'
        '<｜DSML｜parameter name="s" string="true">\nhello\n</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>"
    )
    assert d_calls == [{"name": "calc", "arguments": {"x": (1, 2), "s": "hello"}}]

    # Extractor preserves model-emitted id (e.g. Kimi K2).
    class _FakeParser:
        tool_call_start = "<tc>"
        tool_call_end = "</tc>"

        @staticmethod
        def parse_tool_call(_text, _tools=None):
            return {"id": "functions.weather:0", "name": "weather", "arguments": {"city": "NYC"}}

    extracted = process_tool_calls("<tc>body</tc>", _FakeParser())
    assert extracted.calls[0]["id"] == "functions.weather:0"


@pytest.mark.unit
def test_gemma4_config_dict_per_layer_and_null_vision_rope():
    require_metal("gemma4 package import requires MLX Metal")
    from heylook_llm.models.gemma4.config import Gemma4TextConfig, Gemma4VisionConfig

    vc = Gemma4VisionConfig(rope_parameters=None)
    assert vc.rope_parameters == {"rope_theta": 100.0, "rope_type": "default"}

    tc = Gemma4TextConfig(
        num_hidden_layers=4,
        head_dim=64,
        num_key_value_heads=2,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        per_layer_config={"3": {"head_dim": 128, "num_key_value_heads": 1}},
    )
    assert tc.global_head_dim == 128
    assert tc.num_global_key_value_heads == 1


@pytest.mark.unit
def test_gemma4_processor_exact_audio_token_count():
    require_metal("gemma4 package import requires MLX Metal")
    from heylook_llm.models.gemma4.processor import Gemma4Processor

    fake = SimpleNamespace(
        feature_extractor=SimpleNamespace(frame_length=320, hop_length=160),
        audio_ms_per_token=40.0,
        audio_seq_length=750,
    )
    assert Gemma4Processor._compute_audio_num_tokens(fake, np.zeros(16001), 16000) == 25
    assert Gemma4Processor._compute_audio_num_tokens(fake, np.zeros(800), 16000) == 1


@pytest.mark.unit
def test_qwen4_text_config_defaults_and_mtp_prefixes():
    require_metal("qwen4/qwen3_5 package imports require MLX Metal")
    from heylook_llm.models.qwen3_5.mtp import MTP_PREFIXES as Q35_PREFIXES
    from heylook_llm.models.qwen4.config import Qwen4TextConfig
    from heylook_llm.models.qwen4.mtp import MTP_PREFIXES as Q4_PREFIXES

    cfg = Qwen4TextConfig(model_type="qwen4_exp_text", head_dim=128)
    assert cfg.output_gate_type == "sigmoid"
    assert cfg.indexer_head_dim == 128
    assert "language_model.model.mtp." in Q4_PREFIXES
    assert "model.language_model.mtp." in Q4_PREFIXES
    assert "language_model.model.mtp." in Q35_PREFIXES
    assert "model.language_model.mtp." in Q35_PREFIXES


@pytest.mark.unit
def test_clone_prompt_cache_qsa_buffered_rotating_and_arrays():
    mx = require_metal("Cache cloning requires MLX Metal")
    from heylook_llm.models._primitives.caches import (
        ArraysCache,
        BufferedRotatingKVCache,
        QSAKVCache,
        clone_prompt_cache,
    )

    qsa = QSAKVCache()
    qsa.keys = mx.ones((1, 2, 4, 8))
    qsa.values = mx.ones((1, 2, 4, 8))
    qsa.offset = 4
    qsa.index_keys = mx.ones((1, 4, 8))
    qsa.index_position_ids = mx.arange(4)[None]
    qsa.index_block_keys = mx.ones((1, 1, 1, 8))
    qsa.index_block_ratio = 4

    rot = BufferedRotatingKVCache(max_size=8, keep=0, buffer_size=4)
    rot.keys = mx.ones((1, 1, 8, 4))
    rot.values = mx.ones((1, 1, 8, 4))
    rot.offset = 12
    rot._idx = 8
    rot.start_position = 4

    arr = ArraysCache(1)
    arr.cache = [mx.ones((1, 2, 4))]
    arr.left_padding = mx.array([1], dtype=mx.int32)
    arr.lengths = mx.array([3], dtype=mx.int32)

    qsa_c, rot_c, arr_c = clone_prompt_cache([qsa, rot, arr])
    assert isinstance(qsa_c, QSAKVCache)
    assert not hasattr(qsa_c, "index_offset")
    assert qsa_c.index_block_ratio == 4
    assert qsa_c.index_position_ids is not None
    assert qsa_c.index_block_keys is not None
    assert rot_c.start_position == 4
    assert arr_c.lengths is not None and int(arr_c.lengths[0].item()) == 3
    # ArraysCache.make_mask ANDs left_padding and lengths.
    mask = arr.make_mask(5)
    assert mask is not None
    assert mask.tolist() == [[False, True, True, False, False]]
    # head_dim=8 is not divisible by group_size=64; to_quantized now targets QSAQuantizedKVCache.
    with pytest.raises(ValueError, match="divisible by the quantization group size"):
        qsa.to_quantized()


@pytest.mark.unit
def test_gemma4_audio_mask_inversion_ple_masking_and_mlp_guard():
    mx = require_metal("Gemma 4 tests require MLX Metal")
    import mlx.nn as nn

    from heylook_llm.models.gemma4.config import Gemma4ModelConfig, Gemma4TextConfig
    from heylook_llm.models.gemma4.language import (
        Gemma4Attention,
        Gemma4LanguageModel,
        Gemma4MLP,
    )
    from heylook_llm.models.gemma4.model import Gemma4ModelWrapper

    # Assistant-style config: num_kv_shared_layers == num_hidden_layers -> first_kv_shared == 0.
    tcfg = Gemma4TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_kv_shared_layers=2,
        head_dim=16,
        global_head_dim=32,
        vocab_size=64,
        hidden_size_per_layer_input=8,
        use_double_wide_mlp=True,
        tie_word_embeddings=False,
        layer_types=["sliding_attention", "full_attention"],
        per_layer_config={"1": {"head_dim": 32, "num_key_value_heads": 1}},
    )
    mlp = Gemma4MLP(tcfg, layer_idx=0)
    assert mlp.gate_proj.weight.shape[0] == 64

    from dataclasses import replace

    attn = Gemma4Attention(tcfg, layer_idx=1)
    assert attn.n_kv_heads == 1
    lm = Gemma4LanguageModel(replace(tcfg, num_kv_shared_layers=0))
    assert isinstance(lm.lm_head, nn.Linear)

    # Verify audio mask inversion and PLE masking on Gemma4ModelWrapper.
    mcfg = Gemma4ModelConfig(
        text_config=Gemma4TextConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_kv_shared_layers=0,
            head_dim=8,
            global_head_dim=8,
            vocab_size=64,
            hidden_size_per_layer_input=4,
            layer_types=["full_attention"],
        ),
        image_token_index=50,
        audio_token_id=51,
        video_token_index=52,
    )
    wrapper = Gemma4ModelWrapper(mcfg)
    seen_masks: list = []
    seen_ple_ids: list = []

    def _fake_audio_tower(feats, mask):
        seen_masks.append(mask.tolist())
        return mx.zeros((1, 2, 16)), mx.array([[False, False]])

    def _fake_ple(ids):
        seen_ple_ids.append(ids.tolist())
        return mx.zeros((1, ids.shape[1], 1, 4))

    wrapper.audio_tower = _fake_audio_tower
    wrapper.embed_audio = lambda x: x
    wrapper.language_model.model.get_per_layer_inputs = _fake_ple
    ids = mx.array([[5, 51, 51, 6]], dtype=mx.int32)
    wrapper.get_input_embeddings(
        ids,
        input_features=mx.zeros((1, 2, 4)),
        input_features_mask=mx.array([[True, False]]),
    )
    assert seen_masks == [[[False, True]]]
    assert seen_ple_ids == [[[5, 0, 0, 6]]]


@pytest.mark.unit
def test_qwen4_cast_predicate_mask_forward_and_nvfp4_no_fusion():
    mx = require_metal("Qwen4 tests require MLX Metal")
    import mlx.nn as nn

    from heylook_llm.models._primitives.kernels.linear_kernels import (
        fuse_quantized_linears,
    )
    from heylook_llm.models.qwen4.config import Qwen4TextConfig
    from heylook_llm.models.qwen4.language import Qwen4LanguageModel

    cfg = Qwen4TextConfig(
        model_type="qwen4_exp_text",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        indexer_head_dim=16,
        num_experts=0,
        hc_count=2,
        hc_lowrank=8,
        layer_types=["full_attention"],
        full_attention_interval=1,
        ple_layer_ids=[],
    )
    lm = Qwen4LanguageModel(cfg)
    assert lm.cast_predicate("layers.0.linear_attn.A_log") is False
    assert lm.cast_predicate("layers.0.self_attn.q_proj.weight") is True

    seen_mask: list = []
    orig_model = lm.model

    def _spy(inputs, mask=None, **kwargs):
        seen_mask.append(mask)
        return orig_model(inputs, mask=mask, **kwargs)

    lm.model = _spy
    marker = mx.ones((1, 2), dtype=mx.bool_)
    lm(mx.array([[1, 2]], dtype=mx.int32), attention_mask=marker, skip_logits=True)
    assert len(seen_mask) == 1 and seen_mask[0] is marker

    # NVFP4 QuantizedLinear carrying global_scale must not be fused.
    a = nn.QuantizedLinear.from_linear(nn.Linear(32, 32, bias=False), group_size=16, bits=4, mode="nvfp4")
    b = nn.QuantizedLinear.from_linear(nn.Linear(32, 32, bias=False), group_size=16, bits=4, mode="nvfp4")
    a.global_scale = mx.array(1.0)
    b.global_scale = mx.array(1.0)
    assert fuse_quantized_linears((a, b)) is None


@pytest.mark.unit
def test_qwen3_5_and_mistral5_sanitize_fixes():
    mx = require_metal("Sanitize tests require MLX Metal")

    from heylook_llm.models.mistral5.config import Mistral5TextConfig
    from heylook_llm.models.mistral5.model import sanitize_mistral5_weights
    from heylook_llm.models.qwen3_5.config import Qwen3_5TextConfig
    from heylook_llm.models.qwen3_5.model import _sanitize_qwen3_5_weights

    # Qwen3.5 strips .input_global_scale and does not double-shift mlx-lm text checkpoints.
    qcfg = Qwen3_5TextConfig(num_hidden_layers=1, hidden_size=16, intermediate_size=32)
    sanitized_q = _sanitize_qwen3_5_weights(
        {
            "model.layers.0.linear_attn.conv1d.weight": mx.ones((16, 4, 1)),
            "model.layers.0.input_layernorm.weight": mx.full((16,), 1.0),
            "model.layers.0.mlp.gate_proj.input_global_scale": mx.array(1.0),
        },
        qcfg,
        text_only=True,
    )
    assert not any(k.endswith(".input_global_scale") for k in sanitized_q)
    assert float(sanitized_q["language_model.model.layers.0.input_layernorm.weight"][0].item()) == 1.0

    # Mistral5 strips .qscale_act / .qscale_weight on pre-sanitized paths.
    mcfg = Mistral5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        head_dim=8,
        hybrid_layer_pattern="*-",
        gdp={"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 8, "num_householder": 1, "conv_kernel_size": 4},
        dsa={"n_heads": 2, "head_dim": 8, "topk": 4},
        moe={"num_experts": 1, "num_experts_per_tok": 1, "expert_hidden_dim": 32, "router_bias_space": "logit"},
        num_residuals=2,
        max_forget=0.9,
    )
    sanitized_m = sanitize_mistral5_weights(
        {
            "model.embed_tokens.weight": mx.zeros((32, 16)),
            "model.layers.0.attention.wq.qscale_act": mx.array(1.0),
            "model.layers.0.attention.wq.qscale_weight": mx.array(1.0),
        },
        mcfg,
        include_vision=False,
    )
    assert not any(k.endswith((".qscale_act", ".qscale_weight")) for k in sanitized_m)


@pytest.mark.unit
def test_embedding_gemma2_yuv_fallback_full_range_matches_kernel():
    mx = require_metal("YUV fallback test requires MLX Metal")
    from heylook_llm.models.embedding_gemma2 import _video_kernel

    y = np.full((8, 16), 128, dtype=np.uint8)
    u = np.full((4, 8), 200, dtype=np.uint8)
    v = np.full((4, 8), 80, dtype=np.uint8)
    meta = {
        "format": "yuvj420p",
        "colorspace": 1,
        "log2_chroma_w": 1,
        "log2_chroma_h": 1,
        "depth": 8,
    }
    fb = _video_kernel._yuv_to_rgb_fallback((y, u, v), meta)
    with patch.object(_video_kernel, "video_yuv_kernel_enabled", return_value=True):
        kern = _video_kernel.yuv_to_rgb((y, u, v), meta)
    mx.eval(fb, kern)
    diff = int(mx.max(mx.abs(fb.astype(mx.int32) - kern.astype(mx.int32))).item())
    assert diff <= 2


@pytest.mark.unit
def test_lora_per_layer_keys_remap_and_strict_validation(tmp_path: Path):
    mx = require_metal("LoRA tests require MLX Metal")
    import mlx.nn as nn

    from heylook_llm.models._primitives.lora import LoRALinear, apply_lora_layers

    class _Block(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)

    class _Inner(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.layers = [_Block(d), _Block(d)]

    class _LM(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.model = _Inner(d)

    class _VLM(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.config = {}
            self.language_model = _LM(d)

    # 1. Per-layer relative key ("q_proj") + prefix-remapped tensor keys.
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    (ok_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "num_layers": 1,
                "lora_parameters": {"rank": 4, "scale": 1.0, "dropout": 0.0, "keys": ["q_proj"]},
            }
        ),
        encoding="utf-8",
    )
    mx.save_safetensors(
        str(ok_dir / "adapters.safetensors"),
        {
            "model.layers.1.q_proj.lora_a": mx.ones((16, 4)) * 0.1,
            "model.layers.1.q_proj.lora_b": mx.ones((4, 16)) * 0.1,
        },
    )
    model = _VLM(16)
    apply_lora_layers(model, ok_dir)
    assert isinstance(model.language_model.model.layers[1].q_proj, LoRALinear)

    # 2. Unknown key raises ValueError instead of silently dropping.
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "num_layers": 1,
                "lora_parameters": {"rank": 4, "scale": 1.0, "dropout": 0.0, "keys": ["q_proj"]},
            }
        ),
        encoding="utf-8",
    )
    mx.save_safetensors(
        str(bad_dir / "adapters.safetensors"),
        {"model.layers.99.nope.lora_a": mx.ones((16, 4))},
    )
    with pytest.raises(ValueError, match="incompatible tensors"):
        apply_lora_layers(_VLM(16), bad_dir)
